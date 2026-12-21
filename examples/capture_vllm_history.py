"""Compare greedy vLLM outputs and verify the CPU schedule against prepared slots."""

import argparse
import json
import os
from pathlib import Path

from vllm_generate import case_prompts

from triton_guard.capture import capture_vllm_history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Local full-attention model directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", choices=["short", "boundary"], default="short")
    parser.add_argument("--antt", type=Path)
    parser.add_argument("--rattle", type=Path)
    parser.add_argument("--require-formal", action="store_true")
    args = parser.parse_args()
    if (args.antt is None) != (args.rattle is None):
        parser.error("supply both --antt and --rattle")
    if not args.model.is_dir() or args.out.exists():
        parser.error("expected a local model and a new output directory")
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import vllm

    if torch.cuda.device_count() != 1:
        parser.error("select one available GPU with CUDA_VISIBLE_DEVICES")
    llm = vllm.LLM(
        model=str(args.model.resolve()),
        enforce_eager=True,
        enable_prefix_caching=False,
        tensor_parallel_size=1,
        max_model_len=128,
        max_num_seqs=4,
        max_num_batched_tokens=128,
        dtype="float16",
        seed=7,
        gpu_memory_utilization=0.15,
        kv_cache_memory_bytes=64 * 1024 * 1024,
    )
    params = vllm.SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)

    def generate():
        responses = llm.generate(case_prompts(args.case), params, use_tqdm=False)
        torch.cuda.synchronize()
        return [tuple(item.outputs[0].token_ids) for item in responses]

    expected = generate()
    if len(expected) != 4 or any(len(seq) != 8 for seq in expected):
        raise RuntimeError("baseline did not generate the expected outputs")
    with capture_vllm_history(
        llm,
        args.out,
        antt=args.antt,
        rattle=args.rattle,
        require_formal=args.require_formal,
    ) as capture:
        if generate() != expected:
            raise RuntimeError("capture changed the generated token IDs")
    result = dict(
        vllm=vllm.__version__,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        case=args.case,
        matched_tokens=sum(map(len, expected)),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        proof=capture.report.as_dict(),
    )
    text = json.dumps(result, indent=2)
    (args.out / "results.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
