from pathlib import Path
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from experiments import dataset_v3
from experiments.dataset_v3 import Row, clean, clinc_label, safe_cell, split_groups
from experiments.statistical_v3 import (
    calibrate,
    calibration,
    export,
    pipeline,
    risk_points,
    select_policy,
)
from inferx.api import configured_classifier, create_app
from inferx.classifiers_v2 import OUTCOMES
from inferx.schemas import Input
from inferx.statistical_v3 import StatisticalClassifier, confidence_score, probabilities

ID = UUID(int=1)


def test_source_ingestion_selects_text_and_persists_provenance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    raw = {
        "banking-train.csv": b"text,category\nExplain my bill,bill_due\n",
        "banking-test.csv": b"text,category\n",
        "gsm8k-train.jsonl": b'{"question":"What is two plus three?","answer":"5"}\n',
        "gsm8k-test.jsonl": b"",
        "mbpp-sanitized-mbpp.json": b'[{"task_id":9,"prompt":"Build a class","code":"ignored"}]',
        "clinc-domains.json": b'{"banking":[],"credit_cards":[]}',
        "clinc-data_full.json": b'{"train":[["Hello there","greeting"],["Know a song?","oos"]]}',
    }
    monkeypatch.setattr(dataset_v3, "source_bytes", raw.__getitem__)
    empty_challenges = tmp_path / "empty.jsonl"
    empty_challenges.write_bytes(b"")
    monkeypatch.setattr(dataset_v3, "REVIEW", empty_challenges)
    public = {item.source: item for item in dataset_v3.ingest() if item.source != "synthetic-v2"}
    assert public["banking"].group == "banking:bill_due"
    assert public["gsm8k"].message == "What is two plus three?"
    assert public["mbpp"].message == "Build a class"
    assert public["clinc"].original_label == "greeting"


def sample(id_: str, message: str, label: str = "coding", group: str | None = None) -> Row:
    return Row(
        id=id_,
        group=group or id_,
        source="fixture",
        original_label=label,
        label=label,
        message=message,
    )


def test_label_mapping_does_not_assume_upstream_ood() -> None:
    domains = {"banking": ["bill_due"], "credit_cards": []}
    assert clinc_label("bill_due", domains) == "finance"
    assert clinc_label("make_call", domains) == "ood"
    assert clinc_label("tell_joke", domains) == "general_assistance"
    assert clinc_label("oos", domains) is None
    with pytest.raises(ValueError, match="Unsupported outcome"):
        sample("1", "a request", "typo")
    assert safe_cell(" =1+1").startswith("'")


def test_clean_groups_and_conflicts() -> None:
    rows = [
        sample("a", "Summarize the ordering of packets recorded at site 14"),
        sample("b", "Summarize the ordering of packets recorded at site 24"),
        sample("c", "Summarize the ordering of packets recorded at site 14."),
        sample("d", "Conflicting text", "finance"),
        sample("e", "Conflicting text", "coding"),
    ]
    cleaned = clean(rows)
    assert cleaned.counts["exact_removed"] == 1
    assert cleaned.counts["conflicting_exact_removed"] == 2
    assert len(cleaned.groups) == 1


def test_group_split_is_reproducible() -> None:
    fixtures = [sample(str(i), f"fixture text {i}", group=f"g-{i // 2}") for i in range(30)]
    first = split_groups([[r for r in fixtures if r.group == f"g-{i}"] for i in range(15)])
    second = split_groups(
        [[r for r in reversed(fixtures) if r.group == f"g-{i}"] for i in reversed(range(15))]
    )
    assert first == second
    assert all(
        not {a.group for a in first[left]} & {b.group for b in first[right]}
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test"))
    )


def test_deduplication_preserves_group_aliases() -> None:
    cleaned = clean(
        [
            sample("a1", "A duplicate across groups", group="a"),
            sample("b1", "A duplicate across groups", group="b"),
            sample("a2", "An unrelated phrasing from A", group="a"),
            sample("b2", "Different wording from B", group="b"),
        ]
    )
    assert len(cleaned.groups) == 1
    assert len(cleaned.groups[0]) == 3


def test_training_export_and_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    texts = [f"{label} signal repeated" for label in OUTCOMES]
    model = pipeline("word-logreg", 1.0)
    model.fit(texts, list(OUTCOMES))
    artifact = export(model, "word-logreg")
    path = tmp_path / "statistical.json"
    path.write_text(artifact.model_dump_json(), encoding="utf-8")
    runtime = StatisticalClassifier.load(path)
    assert runtime.artifact.estimator == "word-logreg"
    assert runtime.classify(Input(message="completelynovel"), ID).abstention_reason == "no_features"
    monkeypatch.setenv("INFERX_CLASSIFIER", "statistical-v3")
    monkeypatch.setenv("INFERX_MODEL_PATH", str(path))
    with TestClient(create_app(classifier=configured_classifier())) as client:
        result = client.post("/v1/route", json={"message": "completelynovel"})
        assert result.status_code == 200
        assert result.json()["classification"]["classifier_id"] == "statistical-v3"
        assert result.json()["classification"]["out_of_domain"] is False
        assert result.json()["classification"]["abstention_reason"] == "no_features"
        assert result.json()["decision"]["action"] == "abstain"
    invalid = artifact.model_copy(update={"coefficients": ()})
    path.write_text(invalid.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="dimensions"):
        StatisticalClassifier.load(path)


def test_calibration_and_policy_metrics() -> None:
    assert confidence_score((0.75, 0.25), "margin") == 0.5
    assert confidence_score((0.5, 0.5), "entropy") == pytest.approx(0)
    assert sum(probabilities((100.0, 98.0), 1.0)) == pytest.approx(1)
    logits: list[tuple[float, ...] | None] = [(3.0, 0.0), (2.0, 1.0), None, (0.0, 5.0)]
    expected = ["coding", "ood", "ood", "ood"]
    labels = ("coding", "ood")
    t = calibrate(logits, expected, labels)
    fitted = calibration(logits, expected, labels, t)
    assert fitted["count"] == 3
    points = risk_points(logits, expected, labels, t, [False, True, False, False])
    choice = select_policy(points)
    assert choice["coverage"] >= 0.30
    assert choice["risk"] is not None
