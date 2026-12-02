import logging
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from inferx.classifier import RULES_VERSION, Classifier, RuleClassifier
from inferx.classifiers_v2 import HEURISTIC_ID, LINEAR_ID, HeuristicClassifier, LinearClassifier
from inferx.config import Settings
from inferx.registry import Registry
from inferx.remote_classifier import REMOTE_ID, RemoteClassifier
from inferx.routing import route
from inferx.schemas import (
    AgentsResponse,
    Classification,
    ErrorDetail,
    ErrorResponse,
    Input,
    ModelInfo,
    RouteResponse,
    ServiceStatus,
)
from inferx.statistical_v3 import STATISTICAL_ID, StatisticalClassifier
from inferx.traces import record

logger = logging.getLogger("inferx.api")
REQUEST_ID_HEADER = "X-Request-ID"


def error(request_id: UUID, status: int, code: str, message: str) -> JSONResponse:
    body = ErrorResponse(request_id=request_id, error=ErrorDetail(code=code, message=message))
    return JSONResponse(
        body.model_dump(mode="json"),
        status_code=status,
        headers={REQUEST_ID_HEADER: str(request_id)},
    )


class BodyLimit:
    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        body = bytearray()
        while True:
            chunk = await receive()
            if chunk["type"] == "http.disconnect":
                return
            if len(body) + len(chunk["body"]) > self.max_bytes:
                request_id = request_identifier(Request(scope))
                response = error(
                    request_id, 413, "body_too_large", "Request body exceeds the byte limit."
                )
                await response(scope, receive, send)
                return
            body.extend(chunk["body"])
            if not chunk.get("more_body", False):
                break

        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)


def request_identifier(request: Request) -> UUID:
    value: UUID = request.state.request_id
    return value


RequestID = Annotated[UUID, Depends(request_identifier)]


def create_app(settings: Settings | None = None, classifier: Classifier | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings()
    registry = Registry(settings)
    active_classifier = classifier if classifier is not None else RuleClassifier()
    app = FastAPI(title="InferX", version="0.1.0")
    app.add_middleware(BodyLimit, max_bytes=settings.max_body_bytes)

    @app.middleware("http")
    async def correlate(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = uuid4()
        request.state.request_id = request_id
        try:
            response = await call_next(request)
        except Exception as exc:
            logger.error(
                "inferx_request_failed",
                extra={"request_id": str(request_id), "error_type": type(exc).__name__},
            )
            return error(request_id, 500, "internal_error", "Request processing failed.")
        response.headers[REQUEST_ID_HEADER] = str(request_id)
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        return error(request_identifier(request), 422, "invalid_input", "Check the request schema.")

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        response = error(
            request_identifier(request), exc.status_code, "http_error", "Request failed."
        )
        if exc.headers:
            response.headers.update(exc.headers)
        return response

    def classify(payload: Input, request_id: UUID) -> Classification:
        result = active_classifier.classify(payload, request_id)
        agent = registry.agent_for(result.domain)
        result.candidate_agent = agent.id if agent else None
        return result

    @app.get("/health")
    def health(request_id: RequestID) -> ServiceStatus:
        return ServiceStatus(request_id=request_id, status="ok")

    @app.get("/ready", responses={503: {"model": ErrorResponse}})
    def ready(request_id: RequestID) -> ServiceStatus:
        if not registry.settings.agents or not registry.settings.models:
            raise HTTPException(status_code=503)
        return ServiceStatus(request_id=request_id, status="ready")

    @app.get("/v1/model")
    def model_info() -> ModelInfo:
        model_id = getattr(active_classifier, "model_id", None)
        if not isinstance(model_id, str):
            model_id = {
                RuleClassifier: RULES_VERSION,
                HeuristicClassifier: HEURISTIC_ID,
                LinearClassifier: LINEAR_ID,
                StatisticalClassifier: STATISTICAL_ID,
            }.get(type(active_classifier), type(active_classifier).__name__)
        execution = "remote" if isinstance(active_classifier, RemoteClassifier) else "local"
        return ModelInfo(model_id=model_id, execution=execution)

    @app.get("/v1/agents")
    def agents(request_id: RequestID) -> AgentsResponse:
        return AgentsResponse(request_id=request_id, agents=registry.settings.agents)

    errors: dict[int | str, dict[str, Any]] = {
        status: {"model": ErrorResponse} for status in (413, 422, 500)
    }

    @app.post("/v1/classify", responses=errors)
    def classify_request(payload: Input, request_id: RequestID) -> Classification:
        result = classify(payload, request_id)
        record(result)
        return result

    @app.post("/v1/route", responses=errors)
    def route_request(payload: Input, request_id: RequestID) -> RouteResponse:
        result = classify(payload, request_id)
        decision = route(result, registry)
        record(result, decision)
        return RouteResponse(request_id=request_id, classification=result, decision=decision)

    return app


def configured_classifier() -> Classifier:
    choice = os.getenv("INFERX_CLASSIFIER", "rules-v1")
    if choice == "rules-v1":
        return RuleClassifier()
    if choice == REMOTE_ID:
        return RemoteClassifier.from_env()
    if choice == HEURISTIC_ID:
        return HeuristicClassifier()
    if choice in (LINEAR_ID, STATISTICAL_ID):
        path = os.getenv("INFERX_MODEL_PATH")
        if not path:
            raise ValueError("Set INFERX_MODEL_PATH to a locally trained JSON artifact")
        return (
            LinearClassifier.load(Path(path))
            if choice == LINEAR_ID
            else StatisticalClassifier.load(Path(path))
        )
    raise ValueError("Unsupported INFERX_CLASSIFIER setting")


app = create_app(classifier=configured_classifier())
