import math
from collections import Counter
from pathlib import Path
from time import perf_counter_ns
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from inferx.classifier import REFERENCE
from inferx.classifiers_v2 import (
    AMBIGUOUS,
    FOLLOWUP,
    OOD,
    OUTCOMES,
    HeuristicClassifier,
    classification,
    normalize,
    terms,
)
from inferx.schemas import Classification, Domain, Input

STATISTICAL_ID: Literal["statistical-v3"] = "statistical-v3"
Strategy = Literal["probability", "margin", "entropy"]


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    kind: Literal["word", "char"]
    vocabulary: tuple[str, ...] = Field(min_length=1, max_length=16000)
    idf: tuple[float, ...]

    @model_validator(mode="after")
    def dimensions(self) -> "Features":
        if len(set(self.vocabulary)) != len(self.vocabulary) or (
            self.idf and (len(self.idf) != len(self.vocabulary) or any(x <= 0 for x in self.idf))
        ):
            raise ValueError("Invalid feature dimensions")
        return self


class StatisticalArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    classifier_id: Literal["statistical-v3"] = STATISTICAL_ID
    estimator: str
    labels: tuple[str, ...]
    features: tuple[Features, ...] = Field(min_length=1, max_length=2)
    coefficients: tuple[tuple[float, ...], ...]
    intercepts: tuple[float, ...]
    temperature: float = Field(gt=0, le=20)
    strategy: Strategy
    threshold: float = Field(ge=0, le=1)
    hybrid: bool

    @model_validator(mode="after")
    def dimensions(self) -> "StatisticalArtifact":
        width = sum(len(block.vocabulary) for block in self.features)
        if (
            set(self.labels) != set(OUTCOMES)
            or len(self.labels) != len(OUTCOMES)
            or (
                len(self.coefficients) != len(self.labels)
                or len(self.intercepts) != len(self.labels)
                or any(len(row) != width for row in self.coefficients)
                or len({block.kind for block in self.features}) != len(self.features)
            )
        ):
            raise ValueError("Invalid statistical artifact dimensions")
        return self


def probabilities(logits: tuple[float, ...], temperature: float) -> tuple[float, ...]:
    peak = max(logits)
    values = [math.exp((value - peak) / temperature) for value in logits]
    total = sum(values)
    return tuple(value / total for value in values)


def confidence_score(probs: tuple[float, ...], strategy: Strategy) -> float:
    if strategy == "probability":
        return max(probs)
    if strategy == "margin":
        first, second, *_ = sorted(probs, reverse=True)
        return first - second
    entropy = -sum(value * math.log(value) for value in probs if value > 0)
    return max(0.0, 1.0 - entropy / math.log(len(probs)))


def char_terms(text: str) -> Counter[str]:
    return Counter(text[i : i + n] for n in (3, 4, 5) for i in range(len(text) - n + 1))


def ambiguity_guard(payload: Input, request_id: UUID) -> bool:
    return HeuristicClassifier().classify(payload, request_id).ambiguous


class StatisticalClassifier:
    def __init__(self, artifact: StatisticalArtifact) -> None:
        self.artifact = artifact
        self.indices = tuple(
            {name: i for i, name in enumerate(block.vocabulary)} for block in artifact.features
        )

    @classmethod
    def load(cls, path: Path) -> "StatisticalClassifier":
        with path.open("rb") as stream:
            raw = stream.read(8_000_001)
        if len(raw) > 8_000_000:
            raise ValueError("Statistical artifact exceeds size limit")
        return cls(StatisticalArtifact.model_validate_json(raw))

    def logits(self, text: str) -> tuple[float, ...] | None:
        values: dict[int, float] = {}
        offset = 0
        for block, indices in zip(self.artifact.features, self.indices, strict=True):
            counts = terms(text) if block.kind == "word" else char_terms(text)
            weights = {
                index: count * (block.idf[index] if block.idf else 1.0)
                for term, count in counts.items()
                if (index := indices.get(term)) is not None
            }
            norm = math.sqrt(sum(value * value for value in weights.values())) if block.idf else 1.0
            values.update((index + offset, value / norm) for index, value in weights.items())
            offset += len(indices)
        if not values:
            return None
        return tuple(
            bias + sum(weights[index] * value for index, value in values.items())
            for bias, weights in zip(
                self.artifact.intercepts, self.artifact.coefficients, strict=True
            )
        )

    def classify(self, payload: Input, request_id: UUID) -> Classification:
        started = perf_counter_ns()
        message = normalize(payload.message)
        logits = self.logits(normalize(" ".join([*payload.recent_context[-2:], payload.message])))
        confidence = None
        candidates: tuple[Domain, ...] = ()
        outcome = "unknown"
        reason = "no_features"
        if self.artifact.hybrid and (
            REFERENCE.search(message)
            or FOLLOWUP.search(message)
            or ambiguity_guard(payload, request_id)
        ):
            outcome, reason = AMBIGUOUS, "heuristic_ambiguity"
        elif logits is not None:
            probs = probabilities(logits, self.artifact.temperature)
            ranked = sorted(
                zip(self.artifact.labels, probs, strict=True),
                key=lambda pair: pair[1],
                reverse=True,
            )
            winner, confidence = ranked[0]
            candidates = tuple(
                Domain(label) for label, _ in ranked if label not in (AMBIGUOUS, OOD)
            )[:2]
            if winner in (AMBIGUOUS, OOD):
                outcome, reason = winner, f"predicted_{winner}"
            elif confidence_score(probs, self.artifact.strategy) < self.artifact.threshold:
                reason = "low_confidence"
            else:
                outcome, reason = winner, ""
        result = classification(
            payload,
            request_id,
            message,
            outcome,
            candidates,
            STATISTICAL_ID,
            reason.replace("_", " ").capitalize() if reason else "Validation threshold met.",
            started,
        )
        result.confidence = confidence
        result.abstention_reason = reason or None
        return result
