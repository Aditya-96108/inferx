import argparse
import json
import math
import os
import platform
import statistics
import tracemalloc
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import UUID

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

from experiments.dataset_v3 import OUT, SEED, Row, digest
from experiments.evaluate import latency, measure, prediction
from inferx.classifier import Classifier, RuleClassifier
from inferx.classifiers_v2 import AMBIGUOUS, OOD, TOKEN, HeuristicClassifier, normalize
from inferx.schemas import Input
from inferx.statistical_v3 import (
    Features,
    StatisticalArtifact,
    StatisticalClassifier,
    Strategy,
    ambiguity_guard,
    confidence_score,
    probabilities,
)

ID = UUID(int=0)
DEST = Path("artifacts/classification-v3")
MODES = ("multinomial-nb", "word-logreg", "char-logreg", "combined-logreg")
STRATEGIES: tuple[Strategy, ...] = ("probability", "margin", "entropy")


def load(name: str, manifest: dict[str, Any]) -> list[Row]:
    raw = (OUT / f"{name}.jsonl").read_bytes()
    if digest(raw) != manifest["splits"][name]["sha256"]:
        raise ValueError(f"{name} checksum mismatch")
    return [Row.model_validate_json(line) for line in raw.splitlines()]


def text(message: str, context: list[str]) -> str:
    return normalize(" ".join([*context[-2:], message]))


def pipeline(mode: str, parameter: float) -> Pipeline:
    word = dict(lowercase=False, token_pattern=TOKEN.pattern, ngram_range=(1, 2), max_features=8000)
    if mode == "multinomial-nb":
        return Pipeline(
            [("features", CountVectorizer(**word)), ("clf", MultinomialNB(alpha=parameter))]
        )
    word_features = TfidfVectorizer(**word)
    char_features = TfidfVectorizer(
        lowercase=False, analyzer="char", ngram_range=(3, 5), max_features=16000
    )
    features = (
        FeatureUnion([("word", word_features), ("char", char_features)])
        if mode == "combined-logreg"
        else char_features
        if mode == "char-logreg"
        else word_features
    )
    return Pipeline(
        [
            ("features", features),
            (
                "clf",
                LogisticRegression(
                    C=parameter, max_iter=500, class_weight="balanced", random_state=SEED
                ),
            ),
        ]
    )


def export(estimator: Pipeline, mode: str) -> StatisticalArtifact:
    features: Any = estimator.named_steps["features"]
    clf: Any = estimator.named_steps["clf"]
    blocks = (
        features.transformer_list
        if mode == "combined-logreg"
        else [("char" if mode == "char-logreg" else "word", features)]
    )
    return StatisticalArtifact(
        estimator=mode,
        labels=tuple(clf.classes_.tolist()),
        features=tuple(
            Features(
                kind="char" if name == "char" else "word",
                vocabulary=tuple(vec.get_feature_names_out().tolist()),
                idf=tuple(vec.idf_.tolist()) if hasattr(vec, "idf_") else (),
            )
            for name, vec in blocks
        ),
        coefficients=tuple(
            tuple(row)
            for row in (clf.feature_log_prob_ if mode == "multinomial-nb" else clf.coef_).tolist()
        ),
        intercepts=tuple(
            (clf.class_log_prior_ if mode == "multinomial-nb" else clf.intercept_).tolist()
        ),
        temperature=1.0,
        strategy="probability",
        threshold=0,
        hybrid=False,
    )


def f1(expected: list[str], predicted: list[str]) -> float:
    score = measure(expected, predicted)["macro_f1"]
    assert isinstance(score, float)
    return score


def calibrate(
    logits: list[tuple[float, ...] | None], expected: list[str], labels: tuple[str, ...]
) -> float:
    def loss(temperature: float) -> float:
        return -sum(
            math.log(max(probabilities(values, temperature)[labels.index(gold)], 1e-15))
            for values, gold in zip(logits, expected, strict=True)
            if values is not None
        )

    return min((1.0, 0.75, 1.25, 1.5, 2.0, 3.0), key=loss)


def calibration(
    logits: list[tuple[float, ...] | None],
    expected: list[str],
    labels: tuple[str, ...],
    temperature: float,
) -> dict[str, float | int | None]:
    pairs = [
        (probabilities(values, temperature), labels.index(gold))
        for values, gold in zip(logits, expected, strict=True)
        if values is not None
    ]
    if not pairs:
        return {"ece": None, "nll": None, "count": 0}
    buckets: dict[int, list[tuple[float, bool]]] = {}
    for scores, gold_index in pairs:
        predicted = max(range(len(scores)), key=scores.__getitem__)
        value = scores[predicted]
        buckets.setdefault(min(9, int(value * 10)), []).append((value, predicted == gold_index))
    return {
        "ece": sum(
            abs(sum(value - correct for value, correct in group)) for group in buckets.values()
        )
        / len(pairs),
        "nll": -statistics.mean(math.log(max(scores[gold], 1e-15)) for scores, gold in pairs),
        "count": len(pairs),
    }


def risk_points(
    logits: list[tuple[float, ...] | None],
    expected: list[str],
    labels: tuple[str, ...],
    temperature: float,
    guarded: list[bool],
) -> list[dict[str, Any]]:
    points = []
    for strategy in STRATEGIES:
        known = []
        for index, vector in enumerate(logits):
            if vector is None:
                continue
            probs = probabilities(vector, temperature)
            winner = labels[max(range(len(probs)), key=probs.__getitem__)]
            if winner not in (OOD, AMBIGUOUS):
                known.append((index, winner, confidence_score(probs, strategy)))
        for hybrid in (False, True):
            for step in range(21):
                threshold = step / 20
                accepted = [
                    (index, winner)
                    for index, winner, score in known
                    if score >= threshold and (not hybrid or not guarded[index])
                ]
                accuracy = (
                    sum(expected[index] == winner for index, winner in accepted) / len(accepted)
                    if accepted
                    else None
                )
                points.append(
                    {
                        "strategy": strategy,
                        "hybrid": hybrid,
                        "threshold": threshold,
                        "coverage": len(accepted) / len(expected),
                        "selective_accuracy": accuracy,
                        "risk": None if accuracy is None else 1 - accuracy,
                        "accepted": len(accepted),
                    }
                )
    return points


def select_policy(points: list[dict[str, Any]]) -> dict[str, Any]:
    supported = [point for point in points if point["coverage"] >= 0.30]
    passed = [point for point in supported if point["selective_accuracy"] >= 0.85]
    if passed:
        return max(passed, key=lambda p: (p["coverage"], p["selective_accuracy"]))
    if supported:
        return max(supported, key=lambda p: (p["selective_accuracy"], p["coverage"]))
    return points[0]


def evaluate_callable(call: Callable[[list[Row]], list[str]], rows: list[Row]) -> dict[str, Any]:
    warm: list[float] = []
    started = perf_counter()
    call(rows[:1])
    cold = (perf_counter() - started) * 1000
    for sample in rows[:100]:
        start = perf_counter()
        call([sample])
        warm.append((perf_counter() - start) * 1000)
    start = perf_counter()
    predicted = call(rows)
    return {
        "metrics": measure([item.label for item in rows], predicted),
        "predictions": predicted,
        "cold_first_prediction_ms": cold,
        "warm_ms": latency(warm),
        "warm_sample_count": len(warm),
        "batch_rows_per_s": len(rows) / (perf_counter() - start),
    }


def legacy(classifier: Classifier, rows: list[Row]) -> list[str]:
    return [
        prediction(
            classifier.classify(Input(message=r.message, recent_context=r.recent_context), ID)
        )
        for r in rows
    ]


def encoded_predictions(model: Pipeline, rows: list[Row]) -> list[str]:
    return [
        str(value)
        for value in model.predict([text(item.message, item.recent_context) for item in rows])
    ]


def run(destination: Path) -> None:
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    train, val = (load(split, manifest) for split in ("train", "validation"))
    x = [text(item.message, item.recent_context) for item in train]
    y = [item.label for item in train]
    val_labels = [item.label for item in val]
    val_text = [text(item.message, item.recent_context) for item in val]
    guarded_val = [
        ambiguity_guard(Input(message=item.message, recent_context=item.recent_context), ID)
        for item in val
    ]
    fits = {}
    destination.mkdir(parents=True, exist_ok=True)

    for mode in MODES:
        trials = []
        for parameter in (0.25, 1.0) if mode == "multinomial-nb" else (1.0, 4.0):
            estimator = pipeline(mode, parameter)
            started = perf_counter()
            estimator.fit(x, y)
            elapsed = perf_counter() - started
            trials.append(
                (f1(val_labels, encoded_predictions(estimator, val)), parameter, elapsed, estimator)
            )
        score, parameter, elapsed, estimator = max(trials, key=lambda entry: entry[0])
        # Track Python allocations on a separate fit so allocation tracing doesn't inflate measured training time.
        tracemalloc.start()
        try:
            pipeline(mode, parameter).fit(x, y)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        artifact = export(estimator, mode)
        runtime = StatisticalClassifier(artifact)
        values = [runtime.logits(sample) for sample in val_text]
        reference = (
            estimator.predict_log_proba(val_text)
            if mode == "multinomial-nb"
            else estimator.decision_function(val_text)
        )
        for actual, expected in zip(values, reference.tolist(), strict=True):
            if actual is not None and not all(
                math.isclose(a - max(actual), b - max(expected), abs_tol=1e-8)
                for a, b in zip(actual, expected, strict=True)
            ):
                raise ValueError(f"Export parity failed for {mode}")
        temp = calibrate(values, val_labels, artifact.labels)
        points = risk_points(values, val_labels, artifact.labels, temp, guarded_val)
        chosen = select_policy(points)
        artifact = artifact.model_copy(
            update={
                "temperature": temp,
                "strategy": chosen["strategy"],
                "threshold": chosen["threshold"],
                "hybrid": chosen["hybrid"],
            }
        )
        fits[mode] = (estimator, artifact, score, parameter, elapsed, peak, trials, points, chosen)

    strongest = max(fits, key=lambda mode: fits[mode][2])
    # Test is first loaded after ALL model, temperature and policy selection.
    test = load("test", manifest)
    expected = [item.label for item in test]
    test_text = [text(item.message, item.recent_context) for item in test]
    guarded_test = [
        ambiguity_guard(Input(message=item.message, recent_context=item.recent_context), ID)
        for item in test
    ]
    common = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dataset": manifest["dataset"],
        "dataset_manifest_sha256": digest((OUT / "manifest.json").read_bytes()),
        "training_sha256": manifest["splits"]["train"]["sha256"],
        "test_sha256": manifest["splits"]["test"]["sha256"],
        "seed": SEED,
        "dependencies": {
            name: version(name) for name in ("numpy", "scipy", "scikit-learn", "pydantic")
        },
        "sources": {
            name: digest(Path(name).read_text(encoding="utf-8").encode())
            for name in (
                "experiments/dataset_v3.py",
                "experiments/statistical_v3.py",
                "src/inferx/statistical_v3.py",
                "src/inferx/classifiers_v2.py",
                "src/inferx/classifier.py",
                "uv.lock",
            )
        },
        "hardware": {
            "os": platform.system(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
        },
        "python": platform.python_version(),
    }
    results = {}
    majority = Counter(y).most_common(1)[0][0]
    rules, heuristic = RuleClassifier(), HeuristicClassifier()
    for mode, call in (
        ("majority", lambda rows: [majority] * len(rows)),
        ("rules-v1", lambda rows: legacy(rules, rows)),
        ("heuristic-v2", lambda rows: legacy(heuristic, rows)),
    ):
        result = evaluate_callable(call, test)
        results[mode] = result

    for mode, (
        estimator,
        artifact,
        score,
        parameter,
        elapsed,
        peak,
        trials,
        points,
        chosen,
    ) in fits.items():
        raw = artifact.model_dump_json().encode()
        location = destination / f"{mode}.json"
        location.write_bytes(raw)
        start = perf_counter()
        runtime = StatisticalClassifier.load(location)
        load_ms = (perf_counter() - start) * 1000
        result = evaluate_callable(partial(encoded_predictions, estimator), test)
        logits = [runtime.logits(sample) for sample in test_text]
        result.update(
            {
                "validation_macro_f1": score,
                "hyperparameter": parameter,
                "validation_grid": [{"macro_f1": s, "parameter": p} for s, p, _, _ in trials],
                "fit_seconds": elapsed,
                "peak_python_bytes": peak,
                "artifact_bytes": len(raw),
                "artifact_sha256": digest(raw),
                "artifact_load_ms": load_ms,
                "temperature": artifact.temperature,
                "untuned_calibration": calibration(logits, expected, artifact.labels, 1.0),
                "temperature_calibration": calibration(
                    logits, expected, artifact.labels, artifact.temperature
                ),
                "validation_risk_coverage": points,
                "selected_policy": chosen,
                "test_risk_coverage": risk_points(
                    logits, expected, artifact.labels, artifact.temperature, guarded_test
                ),
            }
        )
        results[mode] = result
        if mode == strongest:
            (destination / "statistical-v3.json").write_bytes(raw)
            policy = evaluate_callable(partial(served, runtime), test)
            decisions = [
                runtime.classify(Input(message=row.message, recent_context=row.recent_context), ID)
                for row in test
            ]
            reasons = Counter(result.abstention_reason or "accepted" for result in decisions)
            policy["abstention_reasons"] = dict(reasons)
            policy["decision_outcomes"] = [prediction(result) for result in decisions]
            policy["ood_detection_excluding_uncertainty"] = detection(
                expected, [result.out_of_domain for result in decisions]
            )
            results["statistical-v3-policy"] = policy
        model_manifest = dict(
            common,
            model_identifier=mode,
            config={
                "seed": SEED,
                "parameter": parameter,
                "grid": result["validation_grid"],
                "temperature": artifact.temperature,
                "strategy": artifact.strategy,
                "threshold": artifact.threshold,
                "hybrid": artifact.hybrid,
                "word_ngrams": [1, 2],
                "char_ngrams": [3, 5],
                "word_max_features": 8000,
                "char_max_features": 16000,
                "max_iter": 500,
            },
            metrics=result["metrics"],
            artifact_sha256=digest(raw),
            limitations="English source/label confounding and sparse challenge classes; development use only.",
        )
        (destination / f"{mode}-manifest.json").write_text(
            json.dumps(model_manifest, indent=2), encoding="utf-8"
        )

    for result in results.values():
        indices = [index for index, item in enumerate(test) if item.source == "synthetic-v3"]
        result["challenge_metrics"] = measure(
            [expected[index] for index in indices],
            [result["predictions"][index] for index in indices],
        )
    test_report = dict(
        common,
        strongest=strongest,
        test=[{"id": item.id, "gold": item.label, "source": item.source} for item in test],
        models=results,
    )
    (destination / "benchmark.json").write_text(
        json.dumps(test_report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"selected": strongest, "policy": fits[strongest][-1], "test": len(test)}))


def served(runtime: StatisticalClassifier, rows: list[Row]) -> list[str]:
    return [OOD if label == "unknown" else label for label in legacy(runtime, rows)]


def detection(expected: list[str], detected: list[bool]) -> dict[str, float | None]:
    from experiments.evaluate import ratio

    matched = sum(label == OOD and flag for label, flag in zip(expected, detected, strict=True))
    return {
        "precision": ratio(matched, sum(detected)),
        "recall": ratio(matched, sum(label == OOD for label in expected)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
