import json
from pathlib import Path
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from experiments.dataset_v2 import DATA, check_disjoint, load_rows
from experiments.evaluate import Example
from experiments.train_classifier import fit
from inferx.api import configured_classifier, create_app
from inferx.classifier import RuleClassifier
from inferx.classifiers_v2 import (
    HEURISTIC_ID,
    LINEAR_ID,
    HeuristicClassifier,
    LinearArtifact,
    LinearClassifier,
    normalize,
    terms,
)
from inferx.schemas import Domain, Input

ID = UUID(int=1)


@pytest.fixture(scope="module")
def artifact() -> LinearArtifact:
    return fit(DATA / "train.jsonl")


def test_normalization_and_tokenization() -> None:
    assert terms(normalize(" Ｆｏｏ\tBAＲ! ")) == {"foo": 1, "bar": 1, "foo bar": 1}


def test_versioned_heuristic_keeps_rules_v1_separate() -> None:
    request = Input(message="Build an HTML form.")
    assert RuleClassifier().classify(request, ID).out_of_domain
    result = HeuristicClassifier().classify(request, ID)
    assert result.domain == Domain.CODING
    assert result.classifier_id == HEURISTIC_ID


def test_heuristic_abstains_on_conflict() -> None:
    result = HeuristicClassifier().classify(Input(message="Build a Java tool for bonds"), ID)
    assert result.ambiguous
    assert set(result.candidate_domains) == {Domain.CODING, Domain.FINANCE}


def test_validation_rejects_overlapping_groups_and_paraphrases() -> None:
    train = Example(
        id="one", group="first", label=Domain.CODING, message="Debug the HTML form on the website"
    )
    repeated_group = Example(
        id="two", group="first", label=Domain.CODING, message="Explain a backend module"
    )
    repeated_message = Example(
        id="three",
        group="second",
        label=Domain.CODING,
        message="Debug the HTML forms on the website",
    )
    with pytest.raises(ValueError, match="Group overlap"):
        check_disjoint([train], [repeated_group])
    with pytest.raises(ValueError, match="near duplicate"):
        check_disjoint([train], [repeated_message])


def test_dataset_is_balanced_and_disjoint() -> None:
    train, _ = load_rows(DATA / "train.jsonl")
    test, _ = load_rows(DATA / "holdout.jsonl")
    assert len(train) == 96
    assert len(test) == 64
    check_disjoint(train, test)


def test_artifact_roundtrip_and_empty_features(artifact: LinearArtifact, tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    path.write_text(artifact.model_dump_json(), encoding="utf-8")
    classifier = LinearClassifier.load(path)
    result = classifier.classify(Input(message="zzzzqqqq"), ID)
    assert result.out_of_domain and result.classifier_id == LINEAR_ID
    assert classifier.logits("write a Kotlin function") == LinearClassifier(artifact).logits(
        "write a Kotlin function"
    )
    malformed = json.loads(artifact.model_dump_json())
    malformed["idf"] = []
    path.write_text(json.dumps(malformed), encoding="utf-8")
    with pytest.raises(ValidationError, match="Incompatible"):
        LinearClassifier.load(path)


def test_api_selects_classifier_and_validates_model_configuration(
    artifact: LinearArtifact, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("INFERX_CLASSIFIER", raising=False)
    monkeypatch.delenv("INFERX_MODEL_PATH", raising=False)
    assert isinstance(configured_classifier(), RuleClassifier)
    monkeypatch.setenv("INFERX_CLASSIFIER", HEURISTIC_ID)
    assert isinstance(configured_classifier(), HeuristicClassifier)
    monkeypatch.setenv("INFERX_CLASSIFIER", LINEAR_ID)
    with pytest.raises(ValueError, match="INFERX_MODEL_PATH"):
        configured_classifier()
    path = tmp_path / "model.json"
    path.write_text(artifact.model_dump_json(), encoding="utf-8")
    monkeypatch.setenv("INFERX_MODEL_PATH", str(path))
    with TestClient(create_app(classifier=configured_classifier())) as client:
        response = client.post("/v1/classify", json={"message": "write a Kotlin function"})
        assert response.status_code == 200
        assert response.json()["classifier_id"] == LINEAR_ID
        route = client.post("/v1/route", json={"message": "zzzzqqqq"})
        assert route.status_code == 200
        assert route.json()["decision"]["action"] == "abstain"
