"""Launch two dedicated loopback servers and audit the observed worker."""

from __future__ import annotations

import argparse
import functools
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import Any

from triton_guard.sglang_service import (
    LAYERS,
    _encode,
    http_result,
    prepare_service,
    service_capacity,
    verify_service,
)
from triton_guard.trace import read_events, unique_fields

_HOST = "127.0.0.1"


def _serve(
    model: Path, root: Path, kind: str, port: int, name: str, *, reuse: bool = False
) -> None:
    # Imports stay inside this dedicated child. The replay CLI needs no GPU
    # libraries, model or running server.
    launch_server = import_module("sglang.srt.entrypoints.http_server").launch_server
    load_plugins = import_module("sglang.srt.plugins").load_plugins
    prepare_server_args = import_module("sglang.srt.server_args").prepare_server_args

    from triton_guard._sglang_worker import run_scheduler

    load_plugins()
    capacity = service_capacity(reuse)
    args = prepare_server_args(
        [
            "--model-path",
            str(model),
            "--served-model-name",
            name,
            "--host",
            _HOST,
            "--port",
            str(port),
            "--dtype",
            "float16",
            "--context-length",
            str(min(128, capacity)),
            "--page-size",
            "1",
            "--max-running-requests",
            "1",
            "--max-total-tokens",
            str(capacity),
            "--mem-fraction-static",
            "0.35",
            "--attention-backend",
            "triton",
            "--sampling-backend",
            "pytorch",
            "--disable-radix-cache",
            "--disable-cuda-graph",
            "--disable-overlap-schedule",
            "--chunked-prefill-size",
            "-1",
            "--skip-tokenizer-init",
            "--skip-server-warmup",
        ]
    )
    if hasattr(args, "resolve_once"):
        args.resolve_once()
    if kind == "baseline":
        launch_server(args)
    else:
        launch_server(
            args,
            run_scheduler_process_func=functools.partial(
                run_scheduler, capture=str(root), reuse=reuse
            ),
        )


def _http(port: int, request: dict[str, Any] | None = None) -> dict[str, Any]:
    # Direct loopback connection, with no proxy, URL override, or redirects.
    connection = http.client.HTTPConnection(
        _HOST, port, timeout=2 if request is None else 240
    )
    try:
        if request is None:
            connection.request("GET", "/model_info")
        else:
            connection.request(
                "POST",
                "/generate",
                _encode(request),
                {"Content-Type": "application/json"},
            )
        response = connection.getresponse()
        body = response.read(1_048_577)
        if response.status != 200 or len(body) > 1_048_576:
            raise RuntimeError(f"unexpected SGLang HTTP response ({response.status})")
        result = json.loads(body, object_pairs_hook=unique_fields)
        if not isinstance(result, dict):
            raise ValueError("SGLang response must be a JSON object")
        return result
    finally:
        connection.close()


def _ready(
    proc: subprocess.Popen[Any], port: int, name: str, timeout: int, log: Path
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"SGLang exited on startup, inspect {log}")
        try:
            info = _http(port)
        except (OSError, http.client.HTTPException):
            time.sleep(0.5)
            continue
        if (
            info.get("served_model_name") != name
            or info.get("is_generation") is not True
        ):
            raise RuntimeError("unexpected server identity on loopback port")
        return
    raise RuntimeError(f"SGLang startup timed out, inspect {log}")


def _responses(
    root: Path, kind: str, port: int, requests: list[dict[str, Any]]
) -> None:
    if kind == "observed":
        if not (root / "worker.jsonl").is_file():
            raise RuntimeError("SGLang scheduler hook was not installed")
        (root / "armed").touch(exist_ok=False)
    with (root / f"{kind}.jsonl").open("xb") as stream:
        for request in requests:
            row = http_result(request, _http(port, request))
            stream.write(_encode(row))
            stream.flush()
    if kind == "observed":
        # The last CPU release can trail the HTTP response. Wait only for
        # this worker's allocator. No missing release is inferred at EOF.
        for _ in range(100):
            if (root / "failed").exists():
                raise RuntimeError("SGLang worker rejected a callback")
            observations = list(read_events(root / "worker.jsonl"))
            if sum(e.get("op") == "release" for e in observations) >= len(requests):
                return
            time.sleep(0.1)
        raise RuntimeError("missing final allocator release")


def _trial(
    model: Path,
    root: Path,
    kind: str,
    requests: list[dict[str, Any]],
    timeout: int,
    *,
    reuse: bool = False,
) -> None:
    name = f"tg-{kind}-{requests[0]['rid']}"
    with socket.socket() as sock:
        sock.bind((_HOST, 0))
        port = sock.getsockname()[1]
    log = root / f"{kind}.log"
    print(
        f"Starting SGLang {kind} server on {_HOST}:{port} (log {log})",
        flush=True,
        file=sys.stderr,
    )
    with log.open("xb") as output:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                str(model),
                "--out",
                str(root),
                "--serve",
                kind,
                "--port",
                str(port),
                "--name",
                name,
                *(["--reuse"] if reuse else []),
            ],
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=dict(os.environ, HF_HUB_OFFLINE="1", SGLANG_RUST_SERVER="0"),
        )
        try:
            _ready(proc, port, name, timeout, log)
            _responses(root, kind, port, requests)
            if proc.poll() is not None:
                raise RuntimeError(
                    f"SGLang terminated before capture finished, inspect {log}"
                )
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    # Only this launcher's new process group can be targeted.
                    if (
                        sys.platform == "linux"
                        and proc.poll() is None
                        and os.getpgid(proc.pid) == proc.pid
                    ):
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=10)
                    raise RuntimeError(
                        f"SGLang shutdown timed out, inspect {log}"
                    ) from None


def _arguments(parser: argparse.ArgumentParser, *, internal: bool = False) -> None:
    parser.add_argument("model", type=Path, nargs="?")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--check", action="store_true", help="Recheck existing files offline"
    )
    parser.add_argument("--expected-sha256")
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Run or recheck ten requests in a 64-slot pool and require slot reuse",
    )
    parser.add_argument("--require-formal", action="store_true")
    parser.add_argument("--antt", type=Path)
    parser.add_argument("--rattle", type=Path)
    parser.add_argument("--startup-timeout", type=int, default=480)
    if internal:
        parser.add_argument(
            "--serve", choices=["baseline", "observed"], help=argparse.SUPPRESS
        )
        parser.add_argument("--port", type=int, help=argparse.SUPPRESS)
        parser.add_argument("--name", help=argparse.SUPPRESS)
    else:
        parser.set_defaults(serve=None)
    parser.set_defaults(_capture_parser=parser)


def register_sglang_capture(commands: Any) -> None:
    parser = commands.add_parser(
        "capture-sglang-service",
        help="Compare two isolated local SGLang servers on one GPU",
        description="Use a local Qwen3-0.6B directory and select one free GPU with CUDA_VISIBLE_DEVICES. Prints the trial digest and JSON report.",
    )
    _arguments(parser)


def run_sglang_capture(args: argparse.Namespace) -> int:
    parser: argparse.ArgumentParser = args._capture_parser
    try:
        _run(args, parser)
    except (
        OSError,
        RuntimeError,
        ValueError,
        ImportError,
        http.client.HTTPException,
    ) as exc:
        parser.error(f"SGLang capture failed: {exc}")
    return 0


def _run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    root: Path = args.out.absolute()
    if args.startup_timeout < 1:
        parser.error("--startup-timeout must be positive")
    if (args.antt is None) != (args.rattle is None):
        parser.error("supply both --antt and --rattle")
    if args.check:
        if args.model or args.serve:
            parser.error("--check does not use a model or service")
    else:
        if args.expected_sha256 or args.model is None or sys.platform != "linux":
            parser.error(
                "live capture needs Linux, a local Qwen3-0.6B directory and a new --out"
            )
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible.strip() or "," in visible or visible.strip() == "-1":
            parser.error("select one available CUDA device via CUDA_VISIBLE_DEVICES")
        model = args.model.resolve(strict=True)
        config = json.loads(
            (model / "config.json").read_bytes(), object_pairs_hook=unique_fields
        )
        if (
            config.get("model_type") != "qwen3"
            or config.get("num_hidden_layers") != LAYERS
            or config.get("hidden_size") != 1024
            or config.get("num_key_value_heads") != 8
        ):
            parser.error("expected the Qwen3-0.6B architecture")
        if args.serve:
            _serve(model, root, args.serve, args.port, args.name, reuse=args.reuse)
            return
        requests = prepare_service(root, reuse=args.reuse)
        for kind in ("baseline", "observed"):
            _trial(model, root, kind, requests, args.startup_timeout, reuse=args.reuse)
    result = verify_service(
        root,
        create=not args.check,
        reuse=args.reuse,
        expected_sha256=args.expected_sha256,
        require_formal=args.require_formal,
        antt=args.antt,
        rattle=args.rattle,
    )
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _arguments(parser, internal=True)
    run_sglang_capture(parser.parse_args())


if __name__ == "__main__":
    main()
