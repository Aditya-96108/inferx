import re
import unicodedata
from time import perf_counter_ns
from typing import Protocol
from uuid import UUID

from inferx.schemas import Classification, Complexity, Domain, Input, Intent, Tool

RULES_VERSION = "rules-v1"

DOMAIN_TERMS = {
    Domain.CODING: (
        "python",
        "javascript",
        "code",
        "debug",
        "sql",
        "typescript",
        "function",
        "stack trace",
        "api",
        "pithon",
        "git",
        "rust",
        "loop",
    ),
    Domain.FINANCE: (
        "compound interest",
        "tax",
        "financial",
        "investment",
        "companies",
        "loan",
        "mortgage",
        "stock",
        "portfolio",
        "equity",
        "fiscal",
        "dividend",
    ),
    Domain.DATA: (
        "csv",
        "dataset",
        "data analysis",
        "spreadsheet",
        "revenue trends",
        "dataframe",
        "missing values",
        "pivot table",
        "outlier",
        "histogram",
        "excel",
    ),
    Domain.RESEARCH: (
        "research",
        "sources",
        "citations",
        "papers",
        "literature",
        "studies",
        "evidence",
        "peer reviewed",
    ),
    Domain.MATH: (
        "equation",
        "integral",
        "derivative",
        "geometry",
        "algebra",
        "fraction",
        "matrix",
        "probability",
        "theorem",
        "triangle",
        "factor",
        "arithmetic",
    ),
    Domain.GENERAL: (
        "email",
        "birthday",
        "agenda",
        "recipe",
        "itinerary",
        "invitation",
        "checklist",
        "thank you",
        "packing list",
        "polite",
    ),
}
INTENT_TERMS = {
    Intent.FIX: ("fix", "debug", "repair", "troubleshoot"),
    Intent.COMPARE: ("compare", "contrast", "versus"),
    Intent.CALCULATE: ("calculate", "compute", "solve", "evaluate"),
    Intent.CREATE: ("write", "draft", "create", "generate", "implement", "compose"),
    Intent.ANALYZE: (
        "analyse",
        "analyze",
        "identify",
        "investigate",
        "summarize",
        "summarise",
        "review",
        "find",
    ),
    Intent.EXPLAIN: ("explain", "define", "describe", "what is", "how does"),
}
REFERENCE = re.compile(
    r"\b(?:fix it|fix this|do (?:the same|it)|other one|that one|those two|same as before|what about (?:it|that)|these two companies|this thing|make it|try again|previous one|the earlier one)\b"
)


def patterns(terms: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(map(re.escape, terms)) + r")\b")


DOMAIN_PATTERNS = {domain: patterns(terms) for domain, terms in DOMAIN_TERMS.items()}
INTENT_PATTERNS = {intent: patterns(terms) for intent, terms in INTENT_TERMS.items()}
RETRIEVAL = patterns(("sources", "citations", "papers", "latest", "peer reviewed"))


class Classifier(Protocol):
    def classify(self, payload: Input, request_id: UUID) -> Classification: ...


class RuleClassifier:
    def classify(self, payload: Input, request_id: UUID) -> Classification:
        started = perf_counter_ns()
        message = " ".join(unicodedata.normalize("NFKC", payload.message).casefold().split())
        candidates = tuple(
            domain for domain, pattern in DOMAIN_PATTERNS.items() if pattern.search(message)
        )
        intent = next(
            (intent for intent, pattern in INTENT_PATTERNS.items() if pattern.search(message)),
            Intent.UNKNOWN,
        )
        reference = bool(REFERENCE.search(message))
        ambiguous = reference or len(candidates) > 1
        out_of_domain = not candidates and not reference
        domain = candidates[0] if len(candidates) == 1 and not ambiguous else Domain.UNKNOWN
        if reference:
            explanation = "A reference needs resolution. This baseline does not resolve conversation references."
        elif ambiguous:
            explanation = "Rules matched multiple domains: " + ", ".join(candidates) + "."
        elif out_of_domain:
            explanation = "No supported domain rule matched."
        else:
            explanation = f"Only the {domain.value} domain matched."
        complexity = (
            Complexity.UNKNOWN
            if domain == Domain.UNKNOWN
            else Complexity.COMPLEX
            if len(message.split()) >= 25 or intent in {Intent.ANALYZE, Intent.COMPARE}
            else Complexity.BASIC
        )
        tool = intent == Intent.CALCULATE and domain in {Domain.MATH, Domain.FINANCE}
        result = Classification(
            request_id=request_id,
            conversation_id=payload.conversation_id,
            domain=domain,
            candidate_domains=candidates,
            intent=intent,
            complexity=complexity,
            candidate_agent=None,
            retrieval_required=bool(RETRIEVAL.search(message)),
            potential_tools=(Tool.CALCULATOR,) if tool else (),
            ambiguous=ambiguous,
            out_of_domain=out_of_domain,
            classifier_id=RULES_VERSION,
            explanation=explanation,
            latency_ms=0,
        )
        result.latency_ms = (perf_counter_ns() - started) / 1_000_000
        return result
