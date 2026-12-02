import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from uuid import UUID

from pydantic import ConfigDict

from inferx.classifier import RULES_VERSION, RuleClassifier
from inferx.schemas import Classification, Domain, Input


class Special(StrEnum):
    AMBIGUOUS = "ambiguous"
    OOD = "ood"


LABELS: tuple[str, ...] = tuple(
    domain.value for domain in Domain if domain != Domain.UNKNOWN
) + tuple(label.value for label in Special)
DATASET = Path("data/baseline-v1")


class Example(Input):
    model_config = ConfigDict(strict=False, extra="forbid")

    id: str
    group: str
    label: Domain | Special


def read_splits(root: Path) -> dict[str, tuple[list[Example], str]]:
    splits = {}
    ids: set[str] = set()
    seen_text: set[str] = set()
    group_splits: dict[str, str] = {}
    for split in ("dev", "frozen"):
        raw = (root / f"{split}.jsonl").read_bytes()
        lines = [Example.model_validate_json(line) for line in raw.splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"Empty split: {split}")
        for item in lines:
            normalized = " ".join(unicodedata.normalize("NFKC", item.message).casefold().split())
            if (
                item.label not in LABELS
                or item.id in ids
                or normalized in seen_text
                or group_splits.setdefault(item.group, split) != split
            ):
                raise ValueError(f"Invalid label, duplicate example or group leakage: {item.id}")
            ids.add(item.id)
            seen_text.add(normalized)
        splits[split] = (lines, hashlib.sha256(raw).hexdigest())
    return splits


def prediction(result: Classification) -> str:
    if result.ambiguous:
        return Special.AMBIGUOUS
    if result.out_of_domain:
        return Special.OOD
    return result.domain


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def scores(tp: int, fp: int, fn: int) -> dict[str, float | int | None]:
    return {
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "support": tp + fn,
    }


def measure(expected: list[str], predicted: list[str]) -> dict[str, object]:
    if not expected or len(expected) != len(predicted):
        raise ValueError("Expected and predicted labels must have equal nonzero length")
    if any(label not in LABELS for label in expected + predicted):
        raise ValueError("Unexpected outcome label")
    pairs = list(zip(expected, predicted, strict=True))
    confusion = Counter(pairs)
    per_class = {
        label: scores(
            confusion[label, label],
            sum(confusion[other, label] for other in LABELS if other != label),
            sum(confusion[label, other] for other in LABELS if other != label),
        )
        for label in LABELS
    }
    f1 = [float(metrics["f1"] or 0) for metrics in per_class.values()]
    known_truth = [(a, b) for a, b in pairs if a not in (Special.AMBIGUOUS, Special.OOD)]
    retained = [(a, b) for a, b in pairs if b not in (Special.AMBIGUOUS, Special.OOD)]
    return {
        "count": len(pairs),
        "single_domain_accuracy": ratio(sum(a == b for a, b in known_truth), len(known_truth)),
        "macro_f1": statistics.mean(f1),
        "per_class": per_class,
        "confusion_matrix": {a: {b: confusion[a, b] for b in LABELS} for a in LABELS},
        "ambiguity_detection": per_class[Special.AMBIGUOUS],
        "out_of_domain_detection": per_class[Special.OOD],
        "abstention_rate": ratio(len(pairs) - len(retained), len(pairs)),
        "non_abstained_accuracy": ratio(sum(a == b for a, b in retained), len(retained)),
    }


def latency(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "p95_ms": sorted(values)[math.ceil(0.95 * len(values)) - 1],
    }


def run(split: str, repeats: int) -> dict[str, object]:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    examples, checksum = read_splits(DATASET)[split]
    classifier = RuleClassifier()
    # Parse once and keep request ID generation outside the measured region.
    inputs = [
        Input(
            message=row.message,
            recent_context=row.recent_context,
            conversation_id=row.conversation_id,
        )
        for row in examples
    ]
    request_id = UUID(int=0)
    for payload in inputs:
        classifier.classify(payload, request_id)
    first = [classifier.classify(payload, request_id) for payload in inputs]
    durations = [result.latency_ms for result in first]
    for _ in range(repeats - 1):
        durations.extend(classifier.classify(payload, request_id).latency_ms for payload in inputs)
    metrics = measure([row.label for row in examples], [prediction(result) for result in first])
    return {
        "dataset_version": "baseline-v1",
        "dataset_sha256": checksum,
        "classifier_id": RULES_VERSION,
        "python": platform.python_version(),
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "hardware": {
            "os": platform.system(),
            "machine": platform.machine(),
            "processor": platform.processor() or None,
            "logical_cpu_count": os.cpu_count(),
        },
        "configuration": {
            "split": split,
            "repeats": repeats,
            "warmups_per_example": 1,
            "concurrency": 1,
            "seed": None,
            "p95": "nearest_rank",
        },
        "metrics": metrics,
        "classification_latency": latency(durations),
        "predictions": [
            {"id": row.id, "expected": row.label, "prediction": prediction(result)}
            for row, result in zip(examples, first, strict=True)
        ],
    }


def markdown(report: dict[str, object]) -> str:
    serialized = json.dumps(
        {key: value for key, value in report.items() if key != "predictions"}, indent=2
    )
    return (
        "# InferX rules baseline\n\n"
        "Measured classifier-only timings on synthetic examples. See "
        "[methodology](METHODOLOGY.md) and [dataset documentation](../../data/baseline-v1/README.md).\n\n"
        "The classification outcome uses one of six domains, ambiguous or OOD. "
        "Domain accuracy counts abstained known examples as misses. Macro F1 covers all eight "
        "labels with undefined F1 contributing zero. Undefined precision/recall are null. "
        "Ambiguity and OOD are one-vs-rest. Accuracy among non-abstained requests includes "
        "wrongly accepted ambiguous and OOD cases. Latency excludes API, routing and inference.\n\n"
        "Confusion matrix rows are expected labels and columns are predicted labels.\n\n"
        f"```json\n{serialized}\n```\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the InferX rules baseline")
    parser.add_argument("--split", choices=("dev", "frozen"), required=True)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    report = run(args.split, args.repeats)
    output = json.dumps(report, indent=2) + "\n"
    if args.json:
        args.json.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
    if args.markdown:
        args.markdown.write_text(markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
