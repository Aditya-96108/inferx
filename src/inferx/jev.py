"""Native, bounded HTTP adapter for Vercel AI Gateway's typed Jev API."""

import json
import os
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from inferx.schemas import Complexity, Domain, Input

JEV_ID = "typesafe-ai/jev-1.14.0"
JEV_DEFAULT_URL = "https://ai-gateway.vercel.sh/v1/evaluate"
MAX_RESPONSE_BYTES = 65_536
MAX_STATE_CHARS = 16_000
MODEL_ID_PATTERN = re.compile(r"^[A-Za-z0-9._/-]{1,128}$")


class JevError(RuntimeError):
    """Jev call failed or returned an invalid typed answer."""


class JevDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    domain: Domain
    complexity: Complexity
    ambiguous: bool
    agent: str | None
    tool_recommended: bool
    model_id: str
    provider_confidence: float | None = Field(default=None, ge=0, le=1)
    latency_ms: float = Field(ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


class JevProvider:
    """Make one small, typed evaluation request; never interpret it as permission."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = JEV_ID,
        endpoint: str = JEV_DEFAULT_URL,
        timeout_seconds: float = 4.0,
        max_attempts: int = 2,
    ) -> None:
        parts = urlsplit(endpoint)
        if (
            parts.scheme != "https"
            or parts.hostname != "ai-gateway.vercel.sh"
            or parts.path != "/v1/evaluate"
        ):
            raise ValueError("Jev endpoint must use HTTPS on an approved provider host")
        if parts.query or parts.fragment or parts.username or parts.password:
            raise ValueError("Jev endpoint cannot contain credentials, query, or fragment")
        if not api_key:
            raise ValueError("Set AI_GATEWAY_API_KEY for JEV routing")
        if not MODEL_ID_PATTERN.fullmatch(model):
            raise ValueError("JEV_MODEL is invalid")
        if not 0.2 <= timeout_seconds <= 10:
            raise ValueError("JEV timeout must be between 0.2 and 10 seconds")
        if max_attempts not in (1, 2):
            raise ValueError("JEV_MAX_ATTEMPTS must be 1 or 2")
        self.api_key = api_key
        self.model = model
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts

    @classmethod
    def from_env(cls, *, max_attempts_override: int | None = None) -> "JevProvider":
        api_key = os.getenv("AI_GATEWAY_API_KEY", "")
        if not api_key:
            raise ValueError("Set AI_GATEWAY_API_KEY for JEV routing")
        attempts = (
            max_attempts_override
            if max_attempts_override is not None
            else int(os.getenv("JEV_MAX_ATTEMPTS", "2"))
        )
        return cls(
            api_key,
            model=os.getenv("JEV_MODEL", JEV_ID),
            endpoint=os.getenv("JEV_API_URL", JEV_DEFAULT_URL),
            timeout_seconds=float(os.getenv("JEV_TIMEOUT_SECONDS", "4")),
            max_attempts=attempts,
        )

    def evaluate(self, payload: Input) -> JevDecision:
        state = {
            "message": payload.message,
            "recent_context": payload.recent_context,
        }
        encoded_state = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
        if len(encoded_state) > MAX_STATE_CHARS:
            raise JevError("Jev state exceeds the configured size limit")
        body = json.dumps(
            {
                "model": self.model,
                "state": encoded_state,
                "questions": {
                    "domain": {
                        "type": "choice",
                        "instructions": "Choose the primary task domain. Choose unsupported when none fits.",
                        "criteria": {
                            "coding": "Writing, explaining, or debugging software.",
                            "finance": "Personal or business finance, accounting, or markets.",
                            "data_analysis": "Analyzing data, tables, or statistics.",
                            "research": "Research synthesis, sources, or evidence review.",
                            "mathematics": "Mathematical reasoning or calculation.",
                            "general_assistance": "Writing or practical help outside other domains.",
                            "unsupported": "Insufficient evidence or outside supported domains.",
                        },
                    },
                    "ambiguous": {
                        "type": "boolean",
                        "instructions": "Is the request materially ambiguous or missing required context?",
                    },
                    "complexity": {
                        "type": "score",
                        "instructions": "Rate the reasoning complexity needed to complete this request.",
                        "criteria": [
                            "Basic: a direct, bounded response or simple operation.",
                            "Complex: multiple steps, substantial analysis, or specialized reasoning.",
                            "Unknown: insufficient information to judge complexity.",
                        ],
                    },
                    "agent": {
                        "type": "choice",
                        "instructions": "Suggest the best matching specialist, or clarify if uncertain.",
                        "criteria": {
                            "coding": "Software engineering specialist.",
                            "finance": "Finance specialist.",
                            "data_analysis": "Data analysis specialist.",
                            "research": "Research specialist.",
                            "mathematics": "Mathematics specialist.",
                            "general_assistance": "General assistance specialist.",
                            "clarify": "Do not select an agent because intent is unclear.",
                        },
                    },
                    "calculator": {
                        "type": "boolean",
                        "instructions": "Would a calculator tool materially help? This is a suggestion only.",
                    },
                },
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        request = Request(
            self.endpoint,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        started = time.perf_counter()
        raw: bytes | None = None
        for attempt in range(self.max_attempts):
            try:
                with build_opener(_NoRedirect()).open(
                    request, timeout=self.timeout_seconds
                ) as response:
                    raw = response.read(MAX_RESPONSE_BYTES + 1)
                break
            except HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt + 1 >= self.max_attempts:
                    raise JevError("Jev provider request failed") from None
            except (URLError, TimeoutError, OSError):
                if attempt + 1 >= self.max_attempts:
                    raise JevError("Jev provider request failed") from None
        if raw is None or len(raw) > MAX_RESPONSE_BYTES:
            raise JevError("Jev provider returned an invalid response size")
        try:
            response = json.loads(raw)
            answers = response["answers"]
            domain_raw = answers["domain"]["choice"]
            domain = Domain.UNKNOWN if domain_raw == "unsupported" else Domain(domain_raw)
            probabilities = answers["domain"].get("probabilities", {})
            provider_confidence = (
                probabilities.get(domain_raw) if isinstance(probabilities, dict) else None
            )
            if provider_confidence is not None:
                if isinstance(provider_confidence, bool):
                    raise ValueError("Choice probability must be numeric")
                provider_confidence = float(provider_confidence)
                if not 0 <= provider_confidence <= 1:
                    raise ValueError("Choice probability outside [0, 1]")
            ambiguous_probability = _numeric(answers["ambiguous"]["probability"])
            calculator_probability = _numeric(answers["calculator"]["probability"])
            complexity_score = _numeric(answers["complexity"]["score"])
            agent_raw = answers["agent"]["choice"]
            if not 0 <= ambiguous_probability <= 1 or not 0 <= calculator_probability <= 1:
                raise ValueError("Boolean probability outside [0, 1]")
            if not 0 <= complexity_score <= 2:
                raise ValueError("Score outside rubric range")
            agent = None if agent_raw == "clarify" else agent_raw
            if agent is not None and agent not in {
                value.value for value in Domain if value != Domain.UNKNOWN
            }:
                raise ValueError("Unknown agent answer")
            usage = response.get("usage", {})
            input_tokens = _optional_count(usage, "inputTokens", "promptTokens")
            output_tokens = _optional_count(usage, "outputTokens", "completionTokens")
            reported_model = response.get("model", self.model)
            if not isinstance(reported_model, str) or not MODEL_ID_PATTERN.fullmatch(
                reported_model
            ):
                raise ValueError("Invalid model identifier")
            complexity = (
                Complexity.BASIC
                if complexity_score < 0.5
                else Complexity.COMPLEX
                if complexity_score < 1.5
                else Complexity.UNKNOWN
            )
            return JevDecision(
                domain=domain,
                complexity=complexity,
                ambiguous=ambiguous_probability >= 0.5,
                agent=agent,
                tool_recommended=calculator_probability >= 0.5,
                model_id=reported_model,
                provider_confidence=provider_confidence,
                latency_ms=(time.perf_counter() - started) * 1000,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=_optional_cost(usage),
            )
        except (KeyError, TypeError, ValueError, ValidationError, json.JSONDecodeError):
            raise JevError("Jev provider returned an invalid decision") from None


def _optional_count(usage: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def _numeric(value: Any) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("Jev numeric answer has invalid type")
    return float(value)


def _optional_cost(usage: dict[str, Any]) -> float | None:
    value = usage.get("cost")
    if isinstance(value, (float, int)) and not isinstance(value, bool) and value >= 0:
        return float(value)
    return None
