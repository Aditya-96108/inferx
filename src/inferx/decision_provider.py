"""Provider-independent decision composition and auditable routing traces."""

import hmac
import os
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from inferx.classifier import Classifier, RuleClassifier
from inferx.classifiers_v2 import HEURISTIC_ID, LINEAR_ID, HeuristicClassifier, LinearClassifier
from inferx.jev import JevProvider
from inferx.schemas import Classification, Domain, Input, Intent, Tool
from inferx.statistical_v3 import STATISTICAL_ID, StatisticalClassifier

LOCAL_FIRST = "local-first"
JEV_ONLY = "jev-only"
HYBRID = "hybrid"
SUPPORTED_MODES = {LOCAL_FIRST, JEV_ONLY, HYBRID}


@dataclass(frozen=True)
class DecisionTrace:
    provider: str
    model_version: str
    provider_confidence: float | None
    escalation_reason: str | None
    latency_ms: float
    fallback: bool
    cost_usd: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class DecisionEnvelope:
    classification: Classification
    trace: DecisionTrace


class DecisionProvider(Protocol):
    is_external: bool

    def decide(self, payload: Input, request_id: UUID) -> DecisionEnvelope: ...


class ClassifierDecisionProvider:
    is_external = False

    def __init__(self, classifier: Classifier) -> None:
        self.classifier = classifier
        self.is_external = bool(getattr(classifier, "is_external", False))

    def decide(self, payload: Input, request_id: UUID) -> DecisionEnvelope:
        result = self.classifier.classify(payload, request_id)
        model = getattr(self.classifier, "model_id", None) or _classifier_id(self.classifier)
        return DecisionEnvelope(
            result,
            DecisionTrace(
                provider="local",
                model_version=model,
                provider_confidence=result.confidence,
                escalation_reason=None,
                latency_ms=result.latency_ms,
                fallback=False,
            ),
        )


class JevDecisionProvider:
    is_external = True

    def __init__(self, provider: JevProvider) -> None:
        self.provider = provider

    def decide(self, payload: Input, request_id: UUID) -> DecisionEnvelope:
        answer = self.provider.evaluate(payload)
        candidates = (answer.domain,) if answer.domain != Domain.UNKNOWN else ()
        classification = Classification(
            request_id=request_id,
            conversation_id=payload.conversation_id,
            domain=answer.domain,
            candidate_domains=candidates,
            intent=Intent.UNKNOWN,
            complexity=answer.complexity,
            candidate_agent=None if answer.ambiguous else answer.agent,
            retrieval_required=False,
            potential_tools=(Tool.CALCULATOR,) if answer.tool_recommended else (),
            ambiguous=answer.ambiguous,
            out_of_domain=answer.domain == Domain.UNKNOWN,
            classifier_id=answer.model_id,
            explanation="Jev semantic suggestion; tool recommendations do not grant execution permission.",
            latency_ms=answer.latency_ms,
        )
        return DecisionEnvelope(
            classification,
            DecisionTrace(
                provider="vercel-ai-gateway",
                model_version=answer.model_id,
                provider_confidence=answer.provider_confidence,
                escalation_reason=None,
                latency_ms=answer.latency_ms,
                fallback=False,
                cost_usd=answer.cost_usd,
                input_tokens=answer.input_tokens,
                output_tokens=answer.output_tokens,
            ),
        )


class HybridDecisionProvider:
    is_external = True

    def __init__(
        self,
        local: DecisionProvider,
        remote: DecisionProvider,
        *,
        threshold: float,
        fallback_on_error: bool = True,
    ) -> None:
        if not 0 <= threshold <= 1:
            raise ValueError("Hybrid confidence threshold must be in [0, 1]")
        self.local = local
        self.remote = remote
        self.threshold = threshold
        self.fallback_on_error = fallback_on_error

    def decide(self, payload: Input, request_id: UUID) -> DecisionEnvelope:
        local_result = self.local.decide(payload, request_id)
        confidence = local_result.trace.provider_confidence
        if confidence is not None and confidence >= self.threshold:
            return local_result
        reason = (
            "local confidence missing"
            if confidence is None
            else "local confidence below validation threshold"
        )
        try:
            remote_result = self.remote.decide(payload, request_id)
            return DecisionEnvelope(
                remote_result.classification,
                DecisionTrace(
                    provider=remote_result.trace.provider,
                    model_version=remote_result.trace.model_version,
                    provider_confidence=remote_result.trace.provider_confidence,
                    escalation_reason=reason,
                    latency_ms=local_result.trace.latency_ms + remote_result.trace.latency_ms,
                    fallback=False,
                    cost_usd=remote_result.trace.cost_usd,
                    input_tokens=remote_result.trace.input_tokens,
                    output_tokens=remote_result.trace.output_tokens,
                ),
            )
        except Exception:
            if not self.fallback_on_error:
                raise
            return DecisionEnvelope(
                local_result.classification,
                DecisionTrace(
                    provider=local_result.trace.provider,
                    model_version=local_result.trace.model_version,
                    provider_confidence=confidence,
                    escalation_reason=reason,
                    latency_ms=local_result.trace.latency_ms,
                    fallback=True,
                ),
            )


def configured_decision_provider(classifier: Classifier | None = None) -> DecisionProvider:
    mode = os.getenv("INFERX_ROUTING_MODE", LOCAL_FIRST)
    if mode not in SUPPORTED_MODES:
        raise ValueError("INFERX_ROUTING_MODE must be local-first, jev-only, or hybrid")
    if mode == LOCAL_FIRST:
        return ClassifierDecisionProvider(classifier or configured_local_classifier())
    remote = JevDecisionProvider(JevProvider.from_env())
    if mode == JEV_ONLY:
        return remote
    threshold_value = os.getenv("INFERX_HYBRID_THRESHOLD")
    if threshold_value is None:
        raise ValueError("Hybrid mode requires a validation-selected INFERX_HYBRID_THRESHOLD")
    return HybridDecisionProvider(
        ClassifierDecisionProvider(classifier or configured_local_classifier()),
        remote,
        threshold=float(threshold_value),
    )


def configured_local_classifier() -> Classifier:
    choice = os.getenv("INFERX_CLASSIFIER", "rules-v1")
    if choice == "rules-v1":
        return RuleClassifier()
    if choice == HEURISTIC_ID:
        return HeuristicClassifier()
    if choice in (LINEAR_ID, STATISTICAL_ID):
        from pathlib import Path

        from inferx.classifiers_v2 import LinearClassifier
        from inferx.statistical_v3 import StatisticalClassifier

        path = os.getenv("INFERX_MODEL_PATH")
        if not path:
            raise ValueError("Set INFERX_MODEL_PATH to a locally trained JSON artifact")
        return (
            LinearClassifier.load(Path(path))
            if choice == LINEAR_ID
            else StatisticalClassifier.load(Path(path))
        )
    raise ValueError("Unsupported INFERX_CLASSIFIER setting")


def service_key_matches(provided: str | None, expected: str | None) -> bool:
    return bool(provided and expected and hmac.compare_digest(provided, expected))


def _classifier_id(classifier: Classifier) -> str:
    mapping = {
        RuleClassifier: "rules-v1",
        HeuristicClassifier: HEURISTIC_ID,
        LinearClassifier: LINEAR_ID,
        StatisticalClassifier: STATISTICAL_ID,
    }
    return mapping.get(type(classifier), type(classifier).__name__)
