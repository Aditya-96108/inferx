"""Optional, standard-library-only remote classifier adapter."""

import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import UUID

from pydantic import ValidationError

from inferx.classifier import Classifier, RuleClassifier
from inferx.schemas import Classification, Input

REMOTE_ID = "remote-transformer-v1"
MAX_RESPONSE_BYTES = 262_144


class RemoteInferenceError(RuntimeError):
    """Remote prediction failed or violated its response contract."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


class RemoteClassifier:
    """Call an InferX-compatible HTTPS classifier without loading ML packages."""

    is_external = True

    def __init__(
        self,
        endpoint: str,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 2.0,
        fallback: Classifier | None = None,
        expected_model_id: str | None = None,
    ) -> None:
        parts = urlsplit(endpoint)
        local_http = parts.scheme == "http" and parts.hostname in {"localhost", "127.0.0.1", "::1"}
        if parts.scheme != "https" and not local_http:
            raise ValueError("Remote classifier endpoint must use HTTPS")
        if parts.query or parts.fragment:
            raise ValueError("Remote classifier URL cannot contain a query or fragment")
        if not parts.hostname or parts.username or parts.password:
            raise ValueError("Remote classifier endpoint is invalid")
        if not 0.1 <= timeout_seconds <= 30:
            raise ValueError("Remote classifier timeout must be between 0.1 and 30 seconds")
        self.endpoint = endpoint
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.fallback = fallback
        self.model_id = expected_model_id or REMOTE_ID

    @classmethod
    def from_env(cls) -> "RemoteClassifier":
        endpoint = os.getenv("INFERX_REMOTE_URL", "")
        if not endpoint:
            raise ValueError("Set INFERX_REMOTE_URL to an HTTPS /v1/classify endpoint")
        timeout = float(os.getenv("INFERX_REMOTE_TIMEOUT_SECONDS", "2"))
        policy = os.getenv("INFERX_REMOTE_FALLBACK", "rules-v1")
        if policy not in {"rules-v1", "error"}:
            raise ValueError("INFERX_REMOTE_FALLBACK must be rules-v1 or error")
        version = os.getenv("INFERX_REMOTE_MODEL_VERSION") or None
        api_key = os.getenv("INFERX_REMOTE_API_KEY")
        if not api_key:
            raise ValueError("Set INFERX_REMOTE_API_KEY for authenticated remote inference")
        return cls(
            endpoint,
            api_key=api_key,
            timeout_seconds=timeout,
            fallback=RuleClassifier() if policy == "rules-v1" else None,
            expected_model_id=version,
        )

    def classify(self, payload: Input, request_id: UUID) -> Classification:
        started = time.perf_counter()
        body = json.dumps(
            {
                "message": payload.message,
                "conversation_id": payload.conversation_id,
                "recent_context": payload.recent_context,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.endpoint, data=body, headers=headers, method="POST")
        try:
            with build_opener(_NoRedirect()).open(
                request, timeout=self.timeout_seconds
            ) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError("Remote classifier response exceeds size limit")
            result = Classification.model_validate_json(raw)
            if self.model_id != REMOTE_ID and result.classifier_id != self.model_id:
                raise ValueError("Remote classifier model version mismatch")
            result.request_id = request_id
            result.conversation_id = payload.conversation_id
            result.latency_ms = (time.perf_counter() - started) * 1000
            return result
        except (HTTPError, URLError, TimeoutError, OSError, ValueError, ValidationError):
            if self.fallback is None:
                raise RemoteInferenceError("Remote classification unavailable") from None
            result = self.fallback.classify(payload, request_id)
            result.explanation = (
                f"Remote classifier unavailable; local fallback used. {result.explanation}"
            )
            result.latency_ms = (time.perf_counter() - started) * 1000
            return result
