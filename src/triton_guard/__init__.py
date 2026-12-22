"""Inspect inference cache traces and check kernel addressing contracts."""

# Hatch and the verifier installer read this before importing the public API.
__version__ = "3.2.0"

from .capture import capture_sglang, capture_vllm_history
from .collectives import check_collectives
from .continuity import ContinuityCheck, check_continuity
from .distributed_capture import AllReduceCapture
from .inspection import Inspection, inspect_trace
from .launch import GuardedKernel, LaunchError
from .layout import LayoutCheck, check_layout, check_tensor
from .layout_proof import verify_layout
from .lifetime import LifetimeCheck, LifetimeTrace, check_lifetime
from .paged import PagedKVCheck, check_paged_kv
from .perf import MetricComparison, PerformanceCheck, compare_performance
from .proof import ProofCheck, export_proof, verify_proof
from .proof_suite import TraceProof, TraceVerification, check_proof, prove_trace
from .repro import minimize
from .rollback import RollbackCheck, check_rollback, sglang_verify_events
from .run import RunCheck, audit_run
from .spec_decode import check_spec_decode
from .speculative import SpeculativeCheck, check_speculative
from .ticket_model import TicketTrace
from .trace import TraceCheck, TraceWriter, read_events, replay
from .verification import verify_trace
from .verify import BundleCheck, verify_bundle
from .vllm import capture_vllm, capture_vllm_batch, capture_vllm_llm
from .writes import WriteCheck, check_writes

__all__ = [
    "AllReduceCapture",
    "BundleCheck",
    "ContinuityCheck",
    "GuardedKernel",
    "Inspection",
    "LaunchError",
    "LayoutCheck",
    "LifetimeCheck",
    "LifetimeTrace",
    "MetricComparison",
    "PagedKVCheck",
    "PerformanceCheck",
    "ProofCheck",
    "RollbackCheck",
    "RunCheck",
    "SpeculativeCheck",
    "TicketTrace",
    "TraceCheck",
    "TraceProof",
    "TraceVerification",
    "TraceWriter",
    "WriteCheck",
    "audit_run",
    "capture_sglang",
    "capture_vllm",
    "capture_vllm_history",
    "capture_vllm_batch",
    "capture_vllm_llm",
    "check_collectives",
    "check_continuity",
    "check_layout",
    "check_lifetime",
    "check_paged_kv",
    "check_proof",
    "check_rollback",
    "check_spec_decode",
    "check_speculative",
    "check_tensor",
    "check_writes",
    "compare_performance",
    "export_proof",
    "inspect_trace",
    "minimize",
    "prove_trace",
    "read_events",
    "replay",
    "sglang_verify_events",
    "verify_bundle",
    "verify_layout",
    "verify_proof",
    "verify_trace",
]
