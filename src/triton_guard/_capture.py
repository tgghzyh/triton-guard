"""Common proof export and replay for opt-in framework captures."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .proof_suite import TraceVerification, check_proof, prove_trace
from .verification import formal_tools


class Capture:
    """Paths are available during capture. The report is ready after exit."""

    def __init__(self, out: Path, coverage: Path | None) -> None:
        self.trace = out / "trace.jsonl"
        self.proof = out / "proof"
        self.coverage = coverage
        self._report: TraceVerification | None = None

    @property
    def report(self) -> TraceVerification:
        if self._report is None:
            raise RuntimeError("capture has no completed verification")
        return self._report

    @contextmanager
    def _verification(
        self,
        model: str,
        expect: str,
        antt: str | Path | None,
        rattle: str | Path | None,
        require_formal: bool,
    ) -> Iterator[None]:
        with ExitStack() as stack:
            if require_formal or antt is not None or rattle is not None:
                pair = stack.enter_context(formal_tools(antt, rattle))
                antt, rattle = pair.antt, pair.rattle
            self.trace.parent.mkdir(mode=0o700)
            yield
            report = prove_trace(
                self.trace, self.proof, model=model, coverage=self.coverage
            )
            result = check_proof(
                self.proof,
                against=self.trace,
                model=model,
                expect=expect,
                coverage=self.coverage,
                require_coverage=self.coverage is not None,
                antt=antt,
                rattle=rattle,
                require_formal=require_formal or antt is not None,
            )
            self._report = result
            if (
                report != result.report
                or not result.ok
                or (antt is not None and not result.full_check)
            ):
                raise RuntimeError(str(result))
