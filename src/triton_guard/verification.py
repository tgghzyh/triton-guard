"""Verify original histories in one call, with explicit or installed tools."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .proof_suite import TraceVerification, check_proof, prove_trace
from .tools import Toolchain, _install_command, verified_tools


@contextmanager
def formal_tools(
    antt: str | Path | None = None, rattle: str | Path | None = None
) -> Iterator[Toolchain]:
    """Select a trusted pair. Never mix an explicit path with an implicit one."""
    if antt is None and rattle is None:
        with ExitStack() as stack:
            try:
                tools = stack.enter_context(verified_tools())
            except (ValueError, OSError) as exc:
                message = str(exc).rstrip(".")
                command = _install_command()
                if command not in message:
                    message += f". Use '{command}'"
                raise ValueError(f"{message} or supply --antt and --rattle") from exc
            yield tools
        return
    if not antt or not rattle:
        raise ValueError("formal checks need both --antt and --rattle or neither")
    for tool in (Path(antt), Path(rattle)):
        if not tool.is_absolute() or not tool.is_file():
            raise ValueError(f"expected an absolute path to a trusted checker: {tool}")
    yield Toolchain(Path(antt), Path(rattle))


def verify_trace(
    recording: str | Path,
    *,
    model: str,
    coverage: str | Path | None = None,
    require_coverage: bool = False,
    expect: str = "ok",
    out: str | Path | None = None,
    antt: str | Path | None = None,
    rattle: str | Path | None = None,
) -> TraceVerification:
    """Run both checkers and require the expected outcome. Preserve proof if requested."""
    if require_coverage and coverage is None:
        raise ValueError("--require-coverage needs --coverage")
    with formal_tools(antt, rattle) as pair, TemporaryDirectory() as folder:
        proof = Path(out) if out is not None else Path(folder) / "proof"
        original = prove_trace(recording, proof, model=model, coverage=coverage)
        result = check_proof(
            proof,
            against=recording,
            model=model,
            expect=expect,
            coverage=coverage,
            require_coverage=require_coverage,
            antt=pair.antt,
            rattle=pair.rattle,
            require_formal=True,
        )
        if result.ok and (not result.full_check or result.report != original):
            raise ValueError(
                "incomplete check or recording changed during verification"
            )
        return result
