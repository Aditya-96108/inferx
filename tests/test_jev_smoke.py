import sys
from typing import cast

import pytest

from experiments.jev_smoke import MAX_SMOKE_REQUESTS, SMOKE_INPUTS, JevEvaluator, main, run_smoke
from inferx.jev import JevDecision
from inferx.schemas import Complexity, Domain, Input


def test_live_smoke_has_a_fixed_five_request_cap() -> None:
    calls: list[Input] = []

    class _Provider:
        def evaluate(self, payload: Input) -> JevDecision:
            calls.append(payload)
            return JevDecision(
                domain=Domain.UNKNOWN,
                complexity=Complexity.UNKNOWN,
                ambiguous=True,
                agent=None,
                tool_recommended=False,
                model_id="typesafe-ai/jev-1.14.0",
                latency_ms=0.1,
            )

    results = run_smoke(cast(JevEvaluator, _Provider()))
    assert len(calls) == MAX_SMOKE_REQUESTS == len(SMOKE_INPUTS)
    assert len(results) == 5


def test_live_smoke_requires_explicit_execution_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["jev_smoke"])
    with pytest.raises(SystemExit):
        main()
