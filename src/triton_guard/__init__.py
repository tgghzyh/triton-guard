"""Check declared row offsets without launching a kernel."""

from .launch import GuardedKernel, LaunchError
from .layout import LayoutCheck, check_layout, check_tensor
from .paged import PagedKVCheck, check_paged_kv
from .speculative import SpeculativeCheck, check_speculative
from .writes import WriteCheck, check_writes

__version__ = "0.3.0"

__all__ = [
    "GuardedKernel",
    "LaunchError",
    "LayoutCheck",
    "PagedKVCheck",
    "SpeculativeCheck",
    "WriteCheck",
    "check_layout",
    "check_paged_kv",
    "check_speculative",
    "check_tensor",
    "check_writes",
]
