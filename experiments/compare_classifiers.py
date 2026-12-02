import argparse
import hashlib
import json
import os
import platform
import random
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from experiments.dataset_v2 import DATA, check_disjoint, load_rows
from experiments.evaluate import latency, measure, prediction
from experiments.train_classifier import MAX_ITER, MODEL, SEED, C
from inferx.classifier import RULES_VERSION, Classifier, RuleClassifier
from inferx.classifiers_v2 import HEURISTIC_ID, LINEAR_ID, HeuristicClassifier, LinearClassifier
from inferx.schemas import Input


def run(model: Path, repeats: int) -> dict[str, object]:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    train, train_hash = load_rows(DATA / "train.jsonl")
    heldout, heldout_hash = load_rows(DATA / "holdout.jsonl")
    check_disjoint(train, heldout)
    learned = LinearClassifier.load(model)
    if learned.artifact.training_sha256 != train_hash:
        raise ValueError("Model training checksum does not match dataset")
    classifiers: dict[str, Classifier] = {
        RULES_VERSION: RuleClassifier(),
        HEURISTIC_ID: HeuristicClassifier(),
        LINEAR_ID: learned,
    }
    inputs = [
        Input(
            message=row.message,
            recent_context=row.recent_context,
            conversation_id=row.conversation_id,
        )
        for row in heldout
    ]
    request_id = UUID(int=0)
    predictions: dict[str, list[str]] = {}
    times: dict[str, list[float]] = {key: [] for key in classifiers}
    for name, classifier in classifiers.items():
        predictions[name] = [prediction(classifier.classify(item, request_id)) for item in inputs]

    rng = random.Random(SEED)
    arms = list(classifiers)
    for _ in range(repeats):
        for item in inputs:
            rng.shuffle(arms)
            for name in arms:
                times[name].append(classifiers[name].classify(item, request_id).latency_ms)
    expected = [row.label.value for row in heldout]
    return {
        "dataset": "classification-v2",
        "train_sha256": train_hash,
        "holdout_sha256": heldout_hash,
        "artifact_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "artifact_bytes": model.stat().st_size,
        "source_sha256": {
            name: hashlib.sha256(Path(name).read_text(encoding="utf-8").encode()).hexdigest()
            for name in (
                "src/inferx/classifier.py",
                "src/inferx/classifiers_v2.py",
                "experiments/dataset_v2.py",
                "experiments/train_classifier.py",
                "experiments/compare_classifiers.py",
                "uv.lock",
            )
        },
        "python": platform.python_version(),
        "scikit_learn": learned.artifact.sklearn_version,
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "hardware": {
            "os": platform.system(),
            "machine": platform.machine(),
            "processor": platform.processor() or None,
            "logical_cpus": os.cpu_count(),
        },
        "config": {
            "seed": SEED,
            "C": C,
            "max_iter": MAX_ITER,
            "repeats": repeats,
            "warmup_per_example": 1,
            "concurrency": 1,
            "p95": "nearest_rank",
        },
        "models": {
            name: {
                "metrics": measure(expected, labels),
                "classifier_latency": latency(times[name]),
                "predictions": [
                    {"id": row.id, "expected": row.label, "prediction": label}
                    for row, label in zip(heldout, labels, strict=True)
                ],
            }
            for name, labels in predictions.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare classifiers on the shared CX-003 holdout")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(args.model, args.repeats), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(report.encode())
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
