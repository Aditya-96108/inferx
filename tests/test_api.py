import logging
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from inferx.api import create_app
from inferx.config import Settings
from inferx.schemas import AgentsResponse, Classification, ErrorResponse, Input, RouteResponse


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
