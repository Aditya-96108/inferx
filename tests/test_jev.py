import json
from email.message import Message
from urllib.error import HTTPError
from urllib.request import Request
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from inferx.api import create_app
from inferx.classifier import RuleClassifier
from inferx.decision_provider import (
    ClassifierDecisionProvider,
    DecisionEnvelope,
    HybridDecisionProvider,
    JevDecisionProvider,
    configured_decision_provider,
)
from inferx.jev import JEV_ID, JevError, JevProvider
from inferx.schemas import Input


def _response(model: str = JEV_ID, score: float = 0.2) -> bytes:
    return json.dumps(
        {
            "model": model,
            "answers": {
                "domain": {"choice": "coding", "probabilities": {"coding": 0.9}},
                "ambiguous": {"probability": 0.05},
                "complexity": {"score": score},
                "agent": {"choice": "coding"},
                "calculator": {"probability": 0.1},
            },
            "usage": {"inputTokens": 22, "outputTokens": 8, "cost": 0.0001},
        }
    ).encode()


class _Response:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self, limit: int) -> bytes:
        assert limit > len(self.body)
        return self.body


def test_jev_native_typed_contract_and_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    def open_request(request: Request, timeout: float) -> _Response:
        assert request.full_url == "https://ai-gateway.vercel.sh/v1/evaluate"
        assert request.headers["Authorization"] == "Bearer synthetic-test-key"
        assert 0.2 <= timeout <= 10
        data = request.data
        assert isinstance(data, bytes)
        body = json.loads(data)
        assert body["model"] == JEV_ID
        assert body["state"] == '{"message":"Please fix the Python function.","recent_context":[]}'
        assert {value["type"] for value in body["questions"].values()} == {
            "choice",
            "boolean",
            "score",
        }
        return _Response(_response("typesafe-ai/jev-1.14.0"))

    class _Opener:
        def open(self, request: Request, timeout: float) -> _Response:
            return open_request(request, timeout)

    monkeypatch.setattr("inferx.jev.build_opener", lambda *args: _Opener())
    result = JevProvider("synthetic-test-key", max_attempts=1).evaluate(
        Input(message="Please fix the Python function.")
    )
    assert result.domain == "coding"
    assert result.complexity == "basic"
    assert result.ambiguous is False
    assert result.agent == "coding"
    assert result.tool_recommended is False
    assert result.provider_confidence == 0.9
    assert result.model_id == "typesafe-ai/jev-1.14.0"
    assert result.input_tokens == 22
    assert result.output_tokens == 8
    assert result.cost_usd == 0.0001


def test_jev_retries_only_bounded_provider_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = 0

    class _Opener:
        def open(self, request: Request, timeout: float) -> _Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise HTTPError(request.full_url, 429, "limited", Message(), None)
            return _Response(_response())

    monkeypatch.setattr("inferx.jev.build_opener", lambda *args: _Opener())
    assert (
        JevProvider("synthetic-test-key", max_attempts=2)
        .evaluate(Input(message="Classify this request"))
        .domain
        == "coding"
    )
    assert attempts == 2

    attempts = 0
    with pytest.raises(JevError, match="request failed"):
        JevProvider("synthetic-test-key", max_attempts=1).evaluate(
            Input(message="Classify this request")
        )
    assert attempts == 1


def test_jev_rejects_invalid_schema_and_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Opener:
        def open(self, request: Request, timeout: float) -> _Response:
            return _Response(b'{"answers":{}}')

    monkeypatch.setattr("inferx.jev.build_opener", lambda *args: _Opener())
    with pytest.raises(JevError, match="invalid decision"):
        JevProvider("synthetic-test-key", max_attempts=1).evaluate(Input(message="test"))
    with pytest.raises(ValueError, match="HTTPS"):
        JevProvider("synthetic-test-key", endpoint="http://ai-gateway.vercel.sh/v1/evaluate")
    with pytest.raises(ValueError, match="approved provider host"):
        JevProvider("synthetic-test-key", endpoint="https://attacker.example/v1/evaluate")
    with pytest.raises(ValueError, match="ATTEMPTS"):
        JevProvider("synthetic-test-key", max_attempts=3)


def test_jev_score_uses_the_declared_ordered_rubric(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Opener:
        def open(self, request: Request, timeout: float) -> _Response:
            return _Response(_response(score=1.2))

    monkeypatch.setattr("inferx.jev.build_opener", lambda *args: _Opener())
    assert (
        JevProvider("synthetic-test-key", max_attempts=1).evaluate(Input(message="test")).complexity
        == "complex"
    )


def test_jev_decision_and_auth_protection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERX_SERVICE_API_KEY", "service-test-key")

    class _Provider:
        is_external = True

        def decide(self, payload: Input, request_id: UUID) -> DecisionEnvelope:
            return JevDecisionProvider(JevProvider("synthetic-test-key", max_attempts=1)).decide(
                payload, request_id
            )

    class _Opener:
        def open(self, request: Request, timeout: float) -> _Response:
            return _Response(_response())

    monkeypatch.setattr("inferx.jev.build_opener", lambda *args: _Opener())
    with TestClient(create_app(decision_provider=_Provider())) as client:
        denied = client.post("/v1/decision", json={"message": "Please fix Python."})
        assert denied.status_code == 401
        allowed = client.post(
            "/v1/decision",
            headers={"X-InferX-Service-Key": "service-test-key"},
            json={"message": "Please fix Python."},
        )
    assert allowed.status_code == 200
    result = allowed.json()
    assert result["classification"]["classifier_id"] == JEV_ID
    assert result["trace"]["provider"] == "vercel-ai-gateway"
    assert result["trace"]["input_tokens"] == 22
    assert "synthetic-test-key" not in allowed.text


def test_hybrid_requires_explicit_validation_threshold_and_falls_back() -> None:
    local = ClassifierDecisionProvider(RuleClassifier())

    class _Remote:
        is_external = True

        def decide(self, payload: Input, request_id: UUID) -> DecisionEnvelope:
            raise JevError("offline")

    hybrid = HybridDecisionProvider(local, _Remote(), threshold=0.75)
    result = hybrid.decide(Input(message="Explain Python decorators."), UUID(int=9))
    assert result.classification.classifier_id == "rules-v1"
    assert result.trace.fallback is True
    assert result.trace.escalation_reason == "local confidence missing"


def test_routing_modes_are_opt_in_and_hybrid_requires_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("INFERX_ROUTING_MODE", raising=False)
    assert not configured_decision_provider().is_external
    monkeypatch.setenv("INFERX_ROUTING_MODE", "hybrid")
    with pytest.raises(ValueError, match="validation-selected"):
        configured_decision_provider()
    monkeypatch.setenv("AI_GATEWAY_API_KEY", "synthetic-test-key")
    monkeypatch.setenv("INFERX_HYBRID_THRESHOLD", "0.8")
    assert configured_decision_provider().is_external
