"""Check declared row offsets without launching a kernel."""

from .launch import GuardedKernel, LaunchError
from .layout import LayoutCheck, check_layout, check_tensor
from .lifetime import LifetimeCheck, LifetimeTrace, check_lifetime
from .paged import PagedKVCheck, check_paged_kv
from .perf import MetricComparison, PerformanceCheck, compare_performance
from .repro import minimize
from .rollback import RollbackCheck, check_rollback, sglang_verify_events
from .speculative import SpeculativeCheck, check_speculative
from .trace import TraceCheck, TraceWriter, read_events, replay
from .vllm import capture_vllm, capture_vllm_batch
from .writes import WriteCheck, check_writes

__version__ = "0.8.0"

__all__ = [
    "GuardedKernel",
    "LaunchError",
    "LayoutCheck",
    "LifetimeCheck",
    "LifetimeTrace",
    "MetricComparison",
    "PagedKVCheck",
    "PerformanceCheck",
    "RollbackCheck",
    "SpeculativeCheck",
    "TraceCheck",
    "TraceWriter",
    "WriteCheck",
    "capture_vllm",
    "capture_vllm_batch",
    "check_layout",
    "check_lifetime",
    "check_paged_kv",
    "check_rollback",
    "check_speculative",
    "check_tensor",
    "check_writes",
    "compare_performance",
    "minimize",
    "read_events",
    "replay",
    "sglang_verify_events",
]
