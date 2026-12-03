import logging
from urllib.request import Request
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from inferx.api import configured_classifier, create_app
from inferx.classifier import RuleClassifier
from inferx.config import Settings
from inferx.remote_classifier import RemoteClassifier, RemoteInferenceError
from inferx.schemas import (
    AgentsResponse,
    Classification,
    Complexity,
    Domain,
    ErrorResponse,
    Input,
    Intent,
    RouteResponse,
)


def test_health_readiness_and_listing() -> None:
    with TestClient(create_app()) as client:
        for endpoint, status in (("/health", "ok"), ("/ready", "ready")):
            response = client.get(endpoint)
            assert response.status_code == 200
            assert response.json()["status"] == status
            assert response.json()["request_id"] == response.headers["x-request-id"]
        response = client.get("/v1/agents")
        assert len(AgentsResponse.model_validate(response.json()).agents) == 6
        spec = client.get("/openapi.json").json()
        assert "/v1/classify" in spec["paths"]
        assert "/v1/chat/completions" not in spec["paths"]
        model = client.get("/v1/model").json()
        assert model == {"model_id": "rules-v1", "execution": "local"}
    with TestClient(create_app(settings=Settings(models=()))) as client:
        assert client.get("/ready").status_code == 503


def test_classify_and_route_contracts() -> None:
    with TestClient(create_app()) as client:
        response = client.post(
            "/v1/classify",
            json={"message": "Explain Python decorators.", "conversation_id": "test"},
        )
        assert response.status_code == 200
        result = Classification.model_validate(response.json())
        assert str(result.request_id) == response.headers["x-request-id"]
        assert result.candidate_agent == "coding"
        assert result.conversation_id == "test"
        response = client.post("/v1/route", json={"message": "Can you fix it?"})
        routed = RouteResponse.model_validate(response.json())
        assert routed.request_id == routed.classification.request_id
        assert routed.decision.action == "clarify"


def test_validation_and_body_limit() -> None:
    with TestClient(create_app(settings=Settings(max_body_bytes=64))) as client:
        for body, expected in (({"message": ""}, 422), ({"message": "x" * 100}, 413)):
            response = client.post("/v1/route", json=body)
            assert response.status_code == expected
            error = ErrorResponse.model_validate(response.json())
            assert str(error.request_id) == response.headers["x-request-id"]
        assert client.post("/v1/classify", content="{").status_code == 422


class BrokenClassifier:
    def classify(self, payload: Input, request_id: UUID) -> Classification:
        raise RuntimeError(payload.message)


def test_internal_error_is_correlated_and_redacted() -> None:
    with TestClient(create_app(classifier=BrokenClassifier())) as client:
        response = client.post("/v1/classify", json={"message": "private text"})
        assert response.status_code == 500
        assert "private text" not in response.text
        assert response.json()["request_id"] == response.headers["x-request-id"]


def test_decision_log_excludes_user_content(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="inferx.decisions")
    with TestClient(create_app()) as client:
        response = client.post(
            "/v1/route", json={"message": "Explain Python.", "conversation_id": "private-id"}
        )
        assert response.status_code == 200
    entry = next(item for item in caplog.records if item.name == "inferx.decisions")
    assert entry.getMessage() == "inferx_decision"
    assert entry.__dict__["request_id"] == response.headers["x-request-id"]
    assert "Explain Python" not in str(entry.__dict__)
    assert "private-id" not in str(entry.__dict__)


def test_remote_classifier_fallback_and_versioned_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERX_SERVICE_API_KEY", "test-service-key")
    classifier = RemoteClassifier(
        "https://inference.example/v1/classify", fallback=None, expected_model_id="mini-v7"
    )
    with TestClient(create_app(classifier=classifier)) as client:
        assert client.get("/v1/model").json() == {"model_id": "mini-v7", "execution": "remote"}

    fallback = RemoteClassifier("https://inference.example/v1/classify", fallback=RuleClassifier())

    class Unavailable:
        def open(self, request: Request, timeout: float) -> object:
            raise TimeoutError("must not be reflected to callers")

    monkeypatch.setattr("inferx.remote_classifier.build_opener", lambda *args: Unavailable())
    result = fallback.classify(Input(message="Explain Python."), UUID(int=42))
    assert result.classifier_id == "rules-v1"
    assert "local fallback" in result.explanation
    with pytest.raises(RemoteInferenceError, match="Remote classification unavailable"):
        classifier.classify(Input(message="Explain Python."), UUID(int=43))


def test_remote_classifier_requires_tls_and_bounds_timeout() -> None:
    with pytest.raises(ValueError, match="HTTPS"):
        RemoteClassifier("http://inference.example/v1/classify")
    with pytest.raises(ValueError, match="timeout"):
        RemoteClassifier("https://inference.example/v1/classify", timeout_seconds=60)
    with pytest.raises(ValueError, match="query"):
        RemoteClassifier("https://inference.example/v1/classify?token=unsafe")


def test_configured_remote_classifier_requires_environment_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INFERX_CLASSIFIER", "remote-transformer-v1")
    monkeypatch.setenv("INFERX_REMOTE_URL", "https://inference.example/v1/classify")
    monkeypatch.delenv("INFERX_REMOTE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="INFERX_REMOTE_API_KEY"):
        configured_classifier()
    monkeypatch.setenv("INFERX_REMOTE_API_KEY", "unit-test-secret")
    monkeypatch.setenv("INFERX_REMOTE_MODEL_VERSION", "mini-v7")
    classifier = configured_classifier()
    assert isinstance(classifier, RemoteClassifier)
    assert classifier.model_id == "mini-v7"


def test_remote_classifier_sends_bearer_and_preserves_request_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = Classification(
        request_id=UUID(int=1),
        conversation_id=None,
        domain=Domain.CODING,
        candidate_domains=(Domain.CODING,),
        intent=Intent.EXPLAIN,
        complexity=Complexity.BASIC,
        candidate_agent="coding",
        retrieval_required=False,
        potential_tools=(),
        ambiguous=False,
        out_of_domain=False,
        classifier_id="mini-v7",
        explanation="remote",
        latency_ms=1.0,
    )

    class Response:
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self, limit: int) -> bytes:
            assert limit > 0
            return payload.model_dump_json().encode()

    def respond(request: Request, timeout: float) -> Response:
        assert timeout == 1.0
        assert request.headers["Authorization"] == "Bearer test-secret"
        return Response()

    class Opener:
        def open(self, request: Request, timeout: float) -> Response:
            return respond(request, timeout)

    monkeypatch.setattr("inferx.remote_classifier.build_opener", lambda *args: Opener())
    classifier = RemoteClassifier(
        "https://inference.example/v1/classify",
        api_key="test-secret",
        timeout_seconds=1.0,
        expected_model_id="mini-v7",
    )
    result = classifier.classify(Input(message="Explain Python.", conversation_id="c"), UUID(int=9))
    assert result.request_id == UUID(int=9)
    assert result.conversation_id == "c"
    assert result.classifier_id == "mini-v7"
