import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from time import perf_counter_ns
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from inferx.classifier import DOMAIN_PATTERNS, INTENT_PATTERNS, REFERENCE, RETRIEVAL, patterns
from inferx.schemas import Classification, Complexity, Domain, Input, Intent, Tool

AMBIGUOUS = "ambiguous"
OOD = "ood"
OUTCOMES = tuple(domain.value for domain in Domain if domain != Domain.UNKNOWN) + (AMBIGUOUS, OOD)
HEURISTIC_ID = "heuristic-v2"
LINEAR_ID = "tfidf-logreg-v1"
MAX_MODEL_BYTES = 2_000_000

# Extensions reflect the CX-003 development corpus and general domain terminology.
EXTENSIONS = {
    Domain.CODING: (
        "java",
        "html",
        "shell script",
        "ruby",
        "kotlin",
        "null pointer",
        "react",
        "source code",
        "unit test",
        "backend service",
        "compiler",
        "pull request",
    ),
    Domain.FINANCE: (
        "savings account",
        "broker",
        "bonds",
        "refinancing",
        "operating margin",
        "underwriting",
        "cash flows",
        "credit score",
        "retirement contribution",
    ),
    Domain.DATA: (
        "unique users",
        "distribution",
        "duplicate",
        "median",
        "cohort",
        "workbook",
        "grouped bar chart",
        "blank rows",
        "timeseries",
        "summarize inventory",
    ),
    Domain.RESEARCH: (
        "published evidence",
        "replication plan",
        "systematic review",
        "publication",
        "study design",
        "academic databases",
        "methodology",
        "bibliography",
    ),
    Domain.MATH: (
        "decimal",
        "solve for",
        "integration",
        "vectors",
        "perpendicular",
        "proof",
        "by induction",
        "intercept",
        "arrangements",
        "square root",
        "formula",
    ),
    Domain.GENERAL: (
        "picnic",
        "neighbor",
        "family reunion",
        "dinner ideas",
        "rewrite this note",
        "moving apartments",
        "morning routine",
        "cloth napkin",
        "guests",
        "gathering",
    ),
}
EXTRA_PATTERNS = {domain: patterns(terms) for domain, terms in EXTENSIONS.items()}
FOLLOWUP = patterns(
    (
        "the one we spoke about",
        "make it",
        "the other one",
        "second approach",
        "option from before",
        "that one",
        "which version",
        "previous discussion",
    )
)
TOKEN = re.compile(r"\b\w+\b")


def normalize(message: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", message).casefold().split())


def terms(message: str) -> Counter[str]:
    words = TOKEN.findall(message)
    return Counter(
        words + [f"{left} {right}" for left, right in zip(words, words[1:], strict=False)]
    )


def classification(
    payload: Input,
    request_id: UUID,
    message: str,
    outcome: str,
    candidates: tuple[Domain, ...],
    classifier_id: str,
    explanation: str,
    started: int,
) -> Classification:
    domain = Domain.UNKNOWN if outcome in (AMBIGUOUS, OOD) else Domain(outcome)
    intent = next(
        (intent for intent, pattern in INTENT_PATTERNS.items() if pattern.search(message)),
        Intent.UNKNOWN,
    )
    complexity = Complexity.UNKNOWN
    if domain != Domain.UNKNOWN:
        complexity = (
            Complexity.COMPLEX
            if len(message.split()) >= 25 or intent in (Intent.ANALYZE, Intent.COMPARE)
            else Complexity.BASIC
        )
    result = Classification(
        request_id=request_id,
        conversation_id=payload.conversation_id,
        domain=domain,
        candidate_domains=candidates,
        intent=intent,
        complexity=complexity,
        candidate_agent=None,
        retrieval_required=bool(RETRIEVAL.search(message)),
        potential_tools=(Tool.CALCULATOR,)
        if intent == Intent.CALCULATE and domain in (Domain.MATH, Domain.FINANCE)
        else (),
        ambiguous=outcome == AMBIGUOUS,
        out_of_domain=outcome == OOD,
        classifier_id=classifier_id,
        explanation=explanation,
        latency_ms=0,
    )
    result.latency_ms = (perf_counter_ns() - started) / 1_000_000
    return result


class HeuristicClassifier:
    def classify(self, payload: Input, request_id: UUID) -> Classification:
        started = perf_counter_ns()
        message = normalize(payload.message)
        candidates = tuple(
            domain
            for domain in DOMAIN_PATTERNS
            if DOMAIN_PATTERNS[domain].search(message) or EXTRA_PATTERNS[domain].search(message)
        )
        if REFERENCE.search(message) or FOLLOWUP.search(message) or len(candidates) > 1:
            outcome, reason = AMBIGUOUS, "An unresolved reference or competing domains matched."
        elif candidates:
            outcome, reason = candidates[0].value, "One domain matched the expanded phrase rules."
        else:
            outcome, reason = OOD, "No supported phrase matched."
        return classification(
            payload, request_id, message, outcome, candidates, HEURISTIC_ID, reason, started
        )


class LinearArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    classifier_id: str
    training_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sklearn_version: str
    labels: tuple[str, ...]
    features: tuple[str, ...] = Field(min_length=1, max_length=10000)
    idf: tuple[float, ...]
    coefficients: tuple[tuple[float, ...], ...]
    intercepts: tuple[float, ...]

    @model_validator(mode="after")
    def valid_dimensions(self) -> "LinearArtifact":
        if (
            self.classifier_id != LINEAR_ID
            or len(self.labels) != len(OUTCOMES)
            or set(self.labels) != set(OUTCOMES)
            or len(set(self.features)) != len(self.features)
            or len(self.idf) != len(self.features)
            or any(value <= 0 for value in self.idf)
            or len(self.coefficients) != len(self.labels)
            or len(self.intercepts) != len(self.labels)
            or any(len(row) != len(self.features) for row in self.coefficients)
        ):
            raise ValueError("Incompatible classifier artifact")
        return self


class LinearClassifier:
    def __init__(self, artifact: LinearArtifact) -> None:
        self.artifact = artifact
        self.indices = {term: index for index, term in enumerate(artifact.features)}

    @classmethod
    def load(cls, path: Path) -> "LinearClassifier":
        with path.open("rb") as stream:
            raw = stream.read(MAX_MODEL_BYTES + 1)
        if len(raw) > MAX_MODEL_BYTES:
            raise ValueError("Classifier artifact exceeds size limit")
        return cls(LinearArtifact.model_validate_json(raw))

    def logits(self, message: str) -> tuple[float, ...] | None:
        weights = {
            index: count * self.artifact.idf[index]
            for term, count in terms(normalize(message)).items()
            if (index := self.indices.get(term)) is not None
        }
        if not weights:
            return None
        norm = math.sqrt(sum(value * value for value in weights.values()))
        return tuple(
            bias + sum(row[index] * value / norm for index, value in weights.items())
            for bias, row in zip(self.artifact.intercepts, self.artifact.coefficients, strict=True)
        )

    def classify(self, payload: Input, request_id: UUID) -> Classification:
        started = perf_counter_ns()
        message = normalize(payload.message)
        scores = self.logits(message)
        if scores is None:
            outcome, reason = OOD, "No learned word or bigram feature matched."
        else:
            outcome = self.artifact.labels[max(range(len(scores)), key=scores.__getitem__)]
            reason = "Highest linear classifier score. Scores are uncalibrated."
        candidates = () if outcome in (OOD, AMBIGUOUS) else (Domain(outcome),)
        return classification(
            payload, request_id, message, outcome, candidates, LINEAR_ID, reason, started
        )
