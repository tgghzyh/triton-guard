"""Describe local package metadata against recorded CUDA workloads without imports."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
from importlib import metadata
from typing import Any

from . import __version__

_Row = dict[str, Any]
_PACKAGES = ("torch", "triton", "vllm", "sglang", "transformers")
_TORCH = "2.14.0+cu130"
_TRITON = "3.8.0"
_VLLM = "0.35.0rc1.dev861+gcf8d44537"
# Compare only the components documented for each measurement. None of these
# are package requirements or assertions about the environment's runtime.
_RECORDED: dict[str, dict[str, str | None]] = {
    "triton": {"torch": _TORCH, "triton": _TRITON},
    "vllm": {"torch": _TORCH, "triton": _TRITON, "vllm": _VLLM},
    "sglang": {"torch": _TORCH, "triton": _TRITON, "sglang": None},
    "multinode": {"torch": _TORCH},
    "numerics": {"torch": _TORCH},
    "numerics-hf": {"torch": _TORCH, "transformers": "5.27.1"},
    "numerics-vllm": {"torch": _TORCH, "transformers": "5.27.1", "vllm": _VLLM},
    "numerics-sglang": {"torch": _TORCH, "transformers": "5.22.2", "sglang": "0.5.23"},
    "distributed-kv": {"torch": _TORCH},
}
_SCOPES = {
    "triton": "Triton cache scatter, widths 2, 6, 8 and 16",
    "vllm": "vLLM FP16/BF16 KV readback and Qwen3-0.6B worker histories",
    "sglang": "SGLang HTTP service on Qwen3-0.6B, installed distribution revision unconfirmed",
    "multinode": "Two-host NCCL SUM over sockets with 1, 3 or 6 ranks per host",
    "numerics": "Qwen3 on A10s, three captures using separate environments",
    "numerics-hf": "Qwen3 reference, FP32 full-prefix recomputation",
    "numerics-vllm": "vLLM FP16 Qwen3 selected-token log probabilities",
    "numerics-sglang": "SGLang FP16 Qwen3 selected-token log probabilities",
    "distributed-kv": "Sharded KV over two hosts with NCCL and CPU Gloo",
}
_NEXT = {
    "triton": "Try triton-guard replay-gpu triton-6-ok without CUDA.",
    "vllm": "Try triton-guard replay-gpu vllm-bf16 before capture-vllm-scatter.",
    "sglang": "Try triton-guard replay-gpu sglang-reuse and check the adapter against the local checkout.",
    "multinode": "Check the two-host launch requirements in docs/multinode.md.",
    "numerics": "Check numerics-hf, numerics-vllm and numerics-sglang in their own environments.",
    "numerics-hf": "Try triton-guard numerics capture hf --help.",
    "numerics-vllm": "Try triton-guard numerics capture vllm --help.",
    "numerics-sglang": "Compare the source revision before running triton-guard numerics capture sglang.",
    "distributed-kv": "Check launch and independent receipt requirements in docs/distributed-kv.md.",
}
_DEVICE = re.compile(r"[0-9]+|(?:GPU|MIG)-[0-9a-fA-F]+(?:-[0-9a-fA-F]+)*")


def _package(name: str) -> _Row:
    try:
        dist = metadata.distribution(name)
        version = dist.version
        direct = dist.read_text("direct_url.json")
        info = json.loads(direct) if direct is not None else {}
        if not isinstance(version, str) or not version or not isinstance(info, dict):
            raise ValueError("missing package version or invalid provenance")
        source = info.get("dir_info", {})
        vcs = info.get("vcs_info", {})
        if not isinstance(source, dict) or not isinstance(vcs, dict):
            raise ValueError("invalid source metadata")
        revision = vcs.get("commit_id")
        if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision):
            revision = None
        return dict(
            status="found",
            version=version,
            editable=bool(source.get("editable")),
            revision=revision,
        )
    except metadata.PackageNotFoundError:
        return dict(status="missing_metadata", version=None)
    except (OSError, KeyError, ValueError, RecursionError):
        return dict(status="unreadable_metadata", version=None)


def _selection() -> _Row:
    # Report the syntax and count only. UUIDs, local paths and environment
    # variables should never be copied into an issue report.
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return dict(state="unset", count=None)
    if raw in ("", "-1"):
        return dict(state="hidden", count=0)
    devices = raw.split(",")
    normalized = [
        (s.lstrip("0") or "0") if s.isdecimal() else s.lower() for s in devices
    ]
    if len(set(normalized)) != len(devices) or not all(
        _DEVICE.fullmatch(s) for s in devices
    ):
        return dict(state="ambiguous", count=None)
    return dict(state="selected", count=len(devices))


def _profile(
    name: str, packages: dict[str, _Row], system: str, count: int | None
) -> _Row:
    recorded = _RECORDED[name]
    missing = [p for p in recorded if packages[p]["status"] != "found"]
    changed = [
        p
        for p, wanted in recorded.items()
        if p not in missing and wanted is not None and packages[p]["version"] != wanted
    ]
    editable = any(packages[p].get("editable") for p in recorded)
    revision = packages["vllm"].get("revision")
    if (
        name in ("vllm", "numerics-vllm")
        and revision
        and not revision.startswith("cf8d44537")
        and "vllm" not in changed
    ):
        changed.append("vllm")
    if missing:
        status = "missing_metadata"
    elif name == "numerics":
        status = "separate_environments"
    elif changed:
        status = "unrecorded_combination"
    elif name in ("sglang", "numerics-sglang") or editable:
        status = "source_unverified"
    else:
        status = "recorded_versions_match"
    reasons = []
    if status != "recorded_versions_match":
        reasons.append(status)
    if system != "Linux":
        reasons.append("linux_required")
    allowed = (1, 3, 6) if name in ("multinode", "distributed-kv") else (1,)
    if count not in allowed:
        reasons.append(
            "select_1_3_or_6_devices" if len(allowed) > 1 else "select_one_device"
        )
    return dict(
        status=status,
        scope=_SCOPES[name],
        recorded_versions=recorded.copy(),
        missing=missing,
        different=changed,
        blockers=reasons,
        next_step=_NEXT[name],
    )


def compatibility(*, require: str | None = None) -> _Row:
    """Report evidence matches only. Never initialize CUDA or import an engine."""
    if require is not None and require not in _RECORDED:
        raise ValueError("unknown compatibility profile")
    system = platform.system()
    packages = {p: _package(p) for p in _PACKAGES}
    selection = _selection()
    profiles = {
        name: _profile(name, packages, system, selection["count"]) for name in _RECORDED
    }
    return dict(
        version=__version__,
        python=platform.python_version(),
        system=system,
        machine=platform.machine(),
        packages=packages,
        cuda_visible_devices=selection,
        gpu_probed=False,
        runtime_verified=False,
        profiles=profiles,
        evidence=dict(
            reference="docs/results/extended.md",
            devices=["NVIDIA A10", "NVIDIA GeForce RTX 3080"],
            cuda_build="13.0",
        ),
        require=require,
        requirement_met=None if require is None else not profiles[require]["blockers"],
    )


def register_compat(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    parser = commands.add_parser(
        "compatibility",
        help="Compare package metadata with recorded GPU runs, without loading CUDA",
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--require",
        choices=tuple(_RECORDED),
        help="Return 1 unless the selected CUDA profile matches the recorded versions and device selection policy",
    )


def run_compat(args: argparse.Namespace) -> int:
    report = compatibility(require=args.require)
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        devices = report["cuda_visible_devices"]
        print(
            f"Triton Guard {report['version']}  Python {report['python']}  {report['system']} {report['machine']}"
        )
        print(f"CUDA_VISIBLE_DEVICES {devices['state']}  count {devices['count']}")
        print("Metadata only. GPU availability and runtime behavior were not checked.")
        for name, pkg in report["packages"].items():
            note = " (editable)" if pkg.get("editable") else ""
            print(f"  {name} {pkg['version'] or pkg['status']}{note}")
        for name, profile in report["profiles"].items():
            print(f"{name}  {profile['status']}  {profile['scope']}")
            if profile["missing"]:
                print(
                    "  Missing distribution metadata for "
                    + ", ".join(profile["missing"])
                )
            if profile["different"]:
                labels = [
                    f"{pkg} {profile['recorded_versions'][pkg]}"
                    for pkg in profile["different"]
                ]
                print("  Recorded build  " + ", ".join(labels))
            if profile["blockers"]:
                print("  Profile gate  " + ", ".join(profile["blockers"]))
            print("  " + profile["next_step"])
    return int(report["requirement_met"] is False)
