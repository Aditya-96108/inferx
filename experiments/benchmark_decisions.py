"""Paired local/remote decision benchmark; external arms are explicit and capped at five."""

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from experiments.evaluate import LABELS, Example, measure, prediction
from inferx.api import configured_classifier
from inferx.classifier import RULES_VERSION, RuleClassifier
from inferx.classifiers_v2 import HEURISTIC_ID, HeuristicClassifier
from inferx.decision_provider import (
    HYBRID,
    JEV_ONLY,
    ClassifierDecisionProvider,
    DecisionProvider,
    HybridDecisionProvider,
    JevDecisionProvider,
    configured_decision_provider,
)
from inferx.jev import JevProvider
from inferx.schemas import Input

LOCAL_ARMS = {
    RULES_VERSION,
    HEURISTIC_ID,
    "tfidf-logreg-v1",
    "statistical-v3",
    "remote-transformer-v1",
}
EXTERNAL_ARMS = {JEV_ONLY, HYBRID, "remote-transformer-v1"}


def read_examples(path: Path) -> tuple[list[Example], str]:
    raw = path.read_bytes()
    rows = [Example.model_validate_json(line) for line in raw.splitlines() if line.strip()]
    if not rows or len({row.id for row in rows}) != len(rows):
        raise ValueError("Dataset must contain uniquely identified examples")
    if any(str(row.label) not in LABELS for row in rows):
        raise ValueError("Dataset contains an unsupported label")
    return rows, hashlib.sha256(raw).hexdigest()


def provider_for(arm: str) -> DecisionProvider:
    if arm == RULES_VERSION:
        return ClassifierDecisionProvider(RuleClassifier())
    if arm == HEURISTIC_ID:
        return ClassifierDecisionProvider(HeuristicClassifier())
    if arm in LOCAL_ARMS:
        old_choice = os.environ.get("INFERX_CLASSIFIER")
        os.environ["INFERX_CLASSIFIER"] = arm
        try:
            return ClassifierDecisionProvider(configured_classifier())
        finally:
            if old_choice is None:
                os.environ.pop("INFERX_CLASSIFIER", None)
            else:
                os.environ["INFERX_CLASSIFIER"] = old_choice
    if arm == JEV_ONLY:
        return JevDecisionProvider(JevProvider.from_env(max_attempts_override=1))
    if arm == HYBRID:
        provider = configured_decision_provider()
        if not isinstance(provider, HybridDecisionProvider):
            raise ValueError("Set INFERX_ROUTING_MODE=hybrid and its validation threshold")
        provider.remote = JevDecisionProvider(JevProvider.from_env(max_attempts_override=1))
        return provider
    raise ValueError(f"Unsupported benchmark arm: {arm}")


def run_arm(arm: str, rows: list[Example]) -> dict[str, object]:
    provider = provider_for(arm)
    outcomes: list[str] = []
    expected: list[str] = []
    latencies: list[float] = []
    costs: list[float | None] = []
    errors = 0
    escalations = 0
    predictions: list[dict[str, object]] = []
    for row in rows:
        payload = Input(
            message=row.message,
            conversation_id=row.conversation_id,
            recent_context=row.recent_context,
        )
        started = time.perf_counter()
        try:
            envelope = provider.decide(payload, UUID(int=0))
        except Exception:
            errors += 1
            predictions.append({"id": row.id, "expected": str(row.label), "prediction": None})
            continue
        elapsed = (time.perf_counter() - started) * 1000
        result = envelope.classification
        predicted = str(prediction(result))
        expected.append(str(row.label))
        outcomes.append(predicted)
        latencies.append(elapsed)
        escalations += int(envelope.trace.escalation_reason is not None)
        costs.append(envelope.trace.cost_usd)
        predictions.append(
            {
                "id": row.id,
                "expected": str(row.label),
                "prediction": predicted,
                "provider": envelope.trace.provider,
                "model_version": envelope.trace.model_version,
                "latency_ms": elapsed,
                "fallback": envelope.trace.fallback,
                "escalation_reason": envelope.trace.escalation_reason,
                "cost_usd": envelope.trace.cost_usd,
            }
        )
    metrics = measure(expected, outcomes) if expected else None
    correct = sum(actual == predicted for actual, predicted in zip(expected, outcomes, strict=True))
    sorted_latencies = sorted(latencies)
    total_cost = (
        sum(cost for cost in costs if cost is not None)
        if costs and len(costs) == len(outcomes) and all(cost is not None for cost in costs)
        else None
    )
    return {
        "arm": arm,
        "sample_count": len(rows),
        "successful_count": len(outcomes),
        "coverage": len(outcomes) / len(rows),
        "api_failures": errors,
        "escalations": escalations,
        "escalation_rate": escalations / len(rows),
        "accuracy_and_macro_f1": metrics,
        "latency_ms": {
            "median": statistics.median(latencies) if latencies else None,
            "p95_nearest_rank": sorted_latencies[math.ceil(0.95 * len(latencies)) - 1]
            if latencies
            else None,
        },
        "reported_cost_usd": total_cost,
        "cost_per_correct_usd": total_cost / correct
        if total_cost is not None and correct
        else None,
        "predictions": predictions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/decision-benchmark.json"))
    parser.add_argument("--allow-external", action="store_true")
    args = parser.parse_args()
    if len(set(args.arms)) != len(args.arms):
        parser.error("arms must be unique")
    external = EXTERNAL_ARMS.intersection(args.arms)
    if external and not args.allow_external:
        parser.error("external arms require explicit --allow-external approval")
    rows, digest = read_examples(args.dataset)
    external_request_bound = len(rows) * len(external)
    if external_request_bound > 5:
        parser.error("external benchmark is hard-capped at five provider requests total per run")
    reports = [run_arm(arm, rows) for arm in args.arms]
    report = {
        "status": "measured",
        "dataset_sha256": digest,
        "dataset_examples": len(rows),
        "external_request_upper_bound": external_request_bound,
        "same_ordered_example_ids": [row.id for row in rows],
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "arms": reports,
        "limits": [
            "Synthetic-only datasets do not demonstrate production generalisation.",
            "Output usage is reported only when the provider response exposes it.",
            "An absent provider cost field is unknown cost, not zero cost.",
            "Only provider-reported charge can populate cost per correct prediction.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "dataset_sha256": digest, "arms": len(reports)}))


if __name__ == "__main__":
    main()
