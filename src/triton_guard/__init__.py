"""Check declared row offsets without launching a kernel."""

from .launch import GuardedKernel, LaunchError
from .layout import LayoutCheck, check_layout, check_tensor
from .paged import PagedKVCheck, check_paged_kv
from .perf import MetricComparison, PerformanceCheck, compare_performance
from .speculative import SpeculativeCheck, check_speculative
from .trace import TraceCheck, TraceWriter, read_events, replay
from .vllm import capture_vllm, capture_vllm_batch
from .writes import WriteCheck, check_writes

__version__ = "0.5.0"

__all__ = [
    "GuardedKernel",
    "LaunchError",
    "LayoutCheck",
    "MetricComparison",
    "PagedKVCheck",
    "PerformanceCheck",
    "SpeculativeCheck",
    "TraceCheck",
    "TraceWriter",
    "WriteCheck",
    "capture_vllm",
    "capture_vllm_batch",
    "check_layout",
    "check_paged_kv",
    "check_speculative",
    "check_tensor",
    "check_writes",
    "compare_performance",
    "read_events",
    "replay",
]
