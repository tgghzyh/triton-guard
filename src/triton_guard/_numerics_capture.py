"""Single-process entry points for independent, offline Qwen3 captures."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

from .sglang_service import LAYERS, OUTPUTS, PROMPTS
from .trace import unique_fields

VOCAB = 151936
BACKENDS = ("hf", "vllm", "sglang")
_Record = dict[str, Any]


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _model_id(model: Path) -> str:
    config = model / "config.json"
    data = json.loads(config.read_bytes(), object_pairs_hook=unique_fields)
    expected = dict(
        model_type="qwen3",
        hidden_size=1024,
        num_hidden_layers=LAYERS,
        num_key_value_heads=8,
        vocab_size=VOCAB,
    )
    if not isinstance(data, dict) or any(data.get(k) != v for k, v in expected.items()):
        raise ValueError("expected local Qwen3-0.6B weights")
    weights = sorted(model.glob("*.safetensors"))
    if not weights:
        raise ValueError("no local safetensors weights")
    index = model / "model.safetensors.index.json"
    digest = hashlib.sha256()
    for artifact in [config, *weights, *([index] if index.exists() else [])]:
        digest.update(artifact.name.encode() + b"\0" + bytes.fromhex(_hash(artifact)))
    return digest.hexdigest()


def _step(step: int, token: Any, logprob: Any) -> _Record:
    if type(token) is not int or not 0 <= token < VOCAB:
        raise ValueError(f"invalid generated token at step {step}")
    if type(logprob) is not float or not math.isfinite(logprob) or logprob > 0:
        raise ValueError(f"expected a finite nonpositive logprob at step {step}")
    return dict(step=step, token=token, logprob=logprob)


def _hf(model: Path, torch: Any, device: str) -> tuple[list[_Record], Any]:
    transformers = import_module("transformers")
    # No fused inference backend, weight quantization, TF32 or cache reuse.
    if device != "cpu":
        torch.set_float32_matmul_precision("highest")
    network = (
        transformers.AutoModelForCausalLM.from_pretrained(
            str(model),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            attn_implementation="eager",
            dtype=torch.float32,
        )
        .eval()
        .to(device)
    )
    if next(network.parameters()).dtype != torch.float32:
        raise ValueError("expected FP32 reference model")
    rows = []
    with torch.inference_mode():
        for prompt in PROMPTS:
            context = list(prompt)
            steps = []
            for i in range(OUTPUTS):
                ids = torch.tensor([context], dtype=torch.long, device=device)
                logits = network(input_ids=ids, use_cache=False).logits[0, -1]
                if (
                    logits.dtype != torch.float32
                    or not torch.isfinite(logits).all().item()
                ):
                    raise ValueError(f"invalid FP32 reference logits at step {i}")
                token = int(logits.argmax().item())
                logprob = float(logits.log_softmax(dim=-1)[token].item())
                steps.append(_step(i, token, logprob))
                context.append(token)
            rows.append(dict(prompt=list(prompt), steps=steps))
    return rows, import_module(type(network).__module__)


def _vllm_row(prompt: tuple[int, ...], request: Any) -> _Record:
    if list(request.prompt_token_ids) != list(prompt) or len(request.outputs) != 1:
        raise ValueError("vLLM request or number of completions changed")
    sample = request.outputs[0]
    if len(sample.token_ids) != OUTPUTS or sample.logprobs is None:
        raise ValueError("missing vLLM decode or logprobs")
    steps = []
    for i, (token, choices) in enumerate(
        zip(sample.token_ids, sample.logprobs, strict=True)
    ):
        if token not in choices:
            raise ValueError(f"vLLM omitted generated token at step {i}")
        steps.append(_step(i, token, choices[token].logprob))
    return dict(prompt=list(prompt), steps=steps)


def _vllm(model: Path, package: Any) -> tuple[list[_Record], Any]:
    llm = package.LLM(
        model=str(model),
        load_format="safetensors",
        dtype="float16",
        enforce_eager=True,
        enable_prefix_caching=False,
        tensor_parallel_size=1,
        max_model_len=128,
        max_num_seqs=1,
        max_num_batched_tokens=128,
        seed=7,
        skip_tokenizer_init=True,
        logprobs_mode="raw_logprobs",
        gpu_memory_utilization=0.15,
        kv_cache_memory_bytes=64 * 1024 * 1024,
    )
    params = package.SamplingParams(
        temperature=0.0,
        max_tokens=OUTPUTS,
        ignore_eos=True,
        logprobs=1,
        detokenize=False,
    )
    rows = []
    for prompt in PROMPTS:
        (request,) = llm.generate(
            [{"prompt_token_ids": list(prompt)}], params, use_tqdm=False
        )
        rows.append(_vllm_row(prompt, request))
    return rows, import_module(type(llm).__module__)


def _sglang_row(prompt: tuple[int, ...], response: _Record) -> _Record:
    info = response.get("meta_info")
    if (
        not isinstance(info, dict)
        or info.get("prompt_tokens") != len(prompt)
        or info.get("completion_tokens") != OUTPUTS
    ):
        raise ValueError("invalid SGLang request or completion length")
    tokens = response.get("output_ids")
    records = info.get("output_token_logprobs")
    if (
        not isinstance(tokens, list)
        or len(tokens) != OUTPUTS
        or not isinstance(records, list)
    ):
        raise ValueError("missing SGLang decode or logprobs")
    steps = []
    for i, (token, record) in enumerate(zip(tokens, records, strict=True)):
        if (
            not isinstance(record, (tuple, list))
            or len(record) != 3
            or type(record[1]) is not int
            or token != record[1]
        ):
            raise ValueError(f"SGLang logprob token mismatch at step {i}")
        steps.append(_step(i, token, record[0]))
    return dict(prompt=list(prompt), steps=steps)


def _sglang(model: Path) -> tuple[list[_Record], Any]:
    module = import_module("sglang.srt.entrypoints.engine")
    engine = module.Engine(
        model_path=str(model),
        host="127.0.0.1",
        dtype="float16",
        load_format="safetensors",
        context_length=128,
        page_size=1,
        max_running_requests=1,
        max_total_tokens=1024,
        mem_fraction_static=0.35,
        attention_backend="triton",
        sampling_backend="pytorch",
        disable_radix_cache=True,
        disable_cuda_graph=True,
        disable_overlap_schedule=True,
        chunked_prefill_size=-1,
        skip_tokenizer_init=True,
        skip_server_warmup=True,
    )
    rows = []
    try:
        for prompt in PROMPTS:
            response = engine.generate(
                input_ids=list(prompt),
                sampling_params=dict(
                    temperature=0, max_new_tokens=OUTPUTS, ignore_eos=True
                ),
                return_logprob=True,
                logprob_start_len=-1,
                stream=False,
            )
            rows.append(_sglang_row(prompt, response))
    finally:
        engine.shutdown()
    return rows, module


def capture(backend: str, model: Path, *, cpu: bool = False) -> _Record:
    """Run exactly one backend in a dedicated process with a local checkpoint."""
    if backend not in BACKENDS or (cpu and backend != "hf"):
        raise ValueError("--cpu is available only for the HF reference")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not cpu and (
        sys.platform != "linux"
        or not re.fullmatch(r"(?:[0-9]+|GPU-[0-9a-fA-F-]+|MIG-[0-9a-fA-F-]+)", visible)
    ):
        raise ValueError("select one isolated Linux GPU via CUDA_VISIBLE_DEVICES")
    os.environ["HF_HUB_OFFLINE"] = "1"
    if backend == "sglang":
        os.environ["SGLANG_RUST_SERVER"] = "0"
    if backend == "vllm":
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    model = model.resolve(strict=True)
    model_id = _model_id(model)
    torch = import_module("torch")
    if not cpu and torch.cuda.device_count() != 1:
        raise ValueError("expected exactly one visible CUDA device")
    transformers = import_module("transformers")
    package = transformers if backend == "hf" else import_module(backend)
    if backend == "vllm":
        rows, module = _vllm(model, package)
    elif backend == "sglang":
        rows, module = _sglang(model)
    else:
        rows, module = _hf(model, torch, "cpu" if cpu else "cuda:0")
    if not cpu:
        torch.cuda.synchronize()
    if _model_id(model) != model_id:
        raise ValueError("model changed during capture")
    return dict(
        schema=1,
        backend=backend,
        model_sha256=model_id,
        dtype="float32" if backend == "hf" else "float16",
        device="cpu" if cpu else torch.cuda.get_device_name(0),
        cuda="none" if cpu else str(torch.version.cuda),
        torch=str(torch.__version__),
        transformers=str(transformers.__version__),
        version=str(package.__version__),
        implementation_sha256=_hash(Path(module.__file__)),
        requests=rows,
    )
