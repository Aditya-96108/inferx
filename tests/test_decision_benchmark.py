import sys
from pathlib import Path

import pytest

from experiments.benchmark_decisions import main, read_examples, run_arm
from experiments.evaluate import Example
from inferx.schemas import Domain


def _rows(count: int = 2) -> list[Example]:
    return [
        Example(
            id=f"case-{index}",
            group=f"group-{index}",
            message="Explain Python decorators.",
            label=Domain.CODING,
        )
        for index in range(count)
    ]


def test_paired_local_benchmark_records_provenance_and_metrics(tmp_path: Path) -> None:
    path = tmp_path / "pilot.jsonl"
    path.write_text("".join(row.model_dump_json() + "\n" for row in _rows()), encoding="utf-8")
    rows, digest = read_examples(path)
    result = run_arm("rules-v1", rows)
    assert len(digest) == 64
    assert result["sample_count"] == 2
    assert result["coverage"] == 1
    assert result["api_failures"] == 0
    assert result["successful_count"] == 2
    assert result["reported_cost_usd"] is None


def test_external_benchmark_is_explicit_and_hard_capped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "pilot.jsonl"
    path.write_text("".join(row.model_dump_json() + "\n" for row in _rows(6)), encoding="utf-8")
    argv = [
        "benchmark_decisions",
        "--dataset",
        str(path),
        "--arms",
        "jev-only",
        "hybrid",
        "--allow-external",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        main()


def test_dataset_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.jsonl"
    row = _rows(1)[0].model_dump_json()
    path.write_text(row + "\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="uniquely identified"):
        read_examples(path)
