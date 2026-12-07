"""Cloud-only MiniLM, DistilBERT and LoRA experiments for classification-v3.

This module intentionally imports heavyweight ML libraries only after a cloud
experiment is selected. Do not run it on a participant laptop.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import re
import statistics
import subprocess
import threading
import time
from datetime import UTC, datetime
from importlib import import_module, metadata
from pathlib import Path
from typing import Any

from experiments.dataset_v3 import OUT, SEED, Row, digest

MODEL_REVISIONS = {
    "minilm": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    ),
    "distilbert": (
        "distilbert/distilbert-base-uncased",
        "12040accade4e8a0f71eabdb258fecc2e7e948be",
    ),
}
OUTPUT = Path(os.getenv("INFERX_ARTIFACT_DIR", "artifacts/cloud-classification-v3"))
CACHE = Path(os.getenv("INFERX_CACHE_DIR", ".cache/inferx/cloud-classification-v3"))
MAX_LENGTH = 128
PREPROCESS_VERSION = "context-v1"
BATCH_SIZE = 16
EPOCHS = 3
LABELS = (
    "coding",
    "data_analysis",
    "finance",
    "general_assistance",
    "mathematics",
    "research",
    "ambiguous",
    "ood",
)


def splits() -> tuple[list[Row], list[Row], list[Row], dict[str, Any]]:
    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows: list[list[Row]] = []
    for name in ("train", "validation", "test"):
        raw = (OUT / f"{name}.jsonl").read_bytes()
        if digest(raw) != manifest["splits"][name]["sha256"]:
            raise ValueError(f"{name} split checksum mismatch")
        items = [Row.model_validate_json(line) for line in raw.splitlines()]
        if {item.label for item in items} != set(LABELS):
            raise ValueError(f"{name} split label schema mismatch")
        rows.append(items)
    return rows[0], rows[1], rows[2], manifest


def input_text(row: Row) -> str:
    # Keep context bounded and explicit. The same function is used for each model arm.
    prior = " [TURN] ".join(row.recent_context[-2:])
    return f"{prior} [CURRENT] {row.message}" if prior else row.message


def truncation_by_slice(rows: list[Row], tokenizer: Any, max_length: int) -> dict[str, Any]:
    groups: dict[str, list[bool]] = {"all": []}
    for row in rows:
        truncated = len(tokenizer(input_text(row), truncation=False)["input_ids"]) > max_length
        groups["all"].append(truncated)
        groups.setdefault(f"source:{row.source}", []).append(truncated)
        groups.setdefault(f"label:{row.label}", []).append(truncated)
    return {name: sum(values) / len(values) for name, values in groups.items() if values}


def seed_everything(seed: int) -> Any:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch = import_module("torch")
    import_module("numpy").random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return torch


def memory_snapshot() -> dict[str, int | None]:
    psutil = import_module("psutil")
    torch = import_module("torch")
    result: dict[str, int | None] = {"process_rss_bytes": psutil.Process().memory_info().rss}
    if torch.cuda.is_available():
        result["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        result["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    else:
        result["cuda_peak_allocated_bytes"] = None
        result["cuda_peak_reserved_bytes"] = None
    return result


def tree_digest(path: Path) -> str:
    hasher = hashlib.sha256()
    for item in sorted(file for file in path.rglob("*") if file.is_file()):
        hasher.update(item.relative_to(path).as_posix().encode())
        hasher.update(item.read_bytes())
    return hasher.hexdigest()


class PeakRSS:
    """Sample native resident memory during cloud model work."""

    def __init__(self) -> None:
        self.process = import_module("psutil").Process()
        self.peak_bytes: int = int(self.process.memory_info().rss)
        self.stopped = threading.Event()
        self.worker = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stopped.wait(0.05):
            self.peak_bytes = max(self.peak_bytes, int(self.process.memory_info().rss))

    def start(self) -> None:
        self.worker.start()

    def stop(self) -> int:
        self.stopped.set()
        self.worker.join()
        self.peak_bytes = max(self.peak_bytes, int(self.process.memory_info().rss))
        return self.peak_bytes


def ece(probabilities: Any, expected: list[str], bins: int = 15) -> float:
    np = import_module("numpy")
    confidence = probabilities.max(axis=1)
    predicted = np.asarray(LABELS)[probabilities.argmax(axis=1)]
    correct = predicted == np.asarray(expected)
    score = 0.0
    for lower in np.linspace(0, 1, bins, endpoint=False):
        upper = lower + 1 / bins
        mask = (confidence >= lower) & (confidence < upper if upper < 1 else confidence <= upper)
        if mask.any():
            score += float(mask.mean()) * abs(
                float(correct[mask].mean()) - float(confidence[mask].mean())
            )
    return score


def risk_coverage(probabilities: Any, expected: list[str]) -> list[dict[str, float]]:
    np = import_module("numpy")
    predicted = np.asarray(LABELS)[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    points = []
    for threshold in (0.0, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        accepted = confidence >= threshold
        points.append(
            {
                "threshold": threshold,
                "coverage": float(accepted.mean()),
                "accepted_accuracy": float(
                    (predicted[accepted] == np.asarray(expected)[accepted]).mean()
                )
                if accepted.any()
                else 0.0,
            }
        )
    return points


def calibrate(probabilities: Any, labels: list[str]) -> tuple[Any, float, float]:
    """Select scalar temperature and abstention threshold from validation only."""
    np = import_module("numpy")
    truth = np.asarray(labels)
    logits = np.log(np.clip(probabilities, 1e-12, 1.0))
    best_temperature, best_nll = 1.0, float("inf")
    for temperature in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        scaled = logits / temperature
        scaled -= scaled.max(axis=1, keepdims=True)
        calibrated = np.exp(scaled)
        calibrated /= calibrated.sum(axis=1, keepdims=True)
        indices = np.asarray([LABELS.index(label) for label in labels])
        nll = float(
            -np.log(np.clip(calibrated[np.arange(len(labels)), indices], 1e-12, 1.0)).mean()
        )
        if nll < best_nll:
            best_temperature, best_nll = temperature, nll
    scaled = logits / best_temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    calibrated = np.exp(scaled)
    calibrated /= calibrated.sum(axis=1, keepdims=True)
    predicted = np.asarray(LABELS)[calibrated.argmax(axis=1)]
    confidence = calibrated.max(axis=1)
    eligible = []
    for threshold in np.linspace(0.0, 1.0, 101):
        accepted = confidence >= threshold
        coverage = float(accepted.mean())
        accuracy = float((predicted[accepted] == truth[accepted]).mean()) if accepted.any() else 0.0
        if coverage >= 0.30 and accuracy >= 0.85:
            eligible.append((coverage, float(threshold)))
    selected = max(eligible)[1] if eligible else 0.0
    return calibrated, best_temperature, selected


def score(
    probabilities: Any,
    rows: list[Row],
    *,
    model_id: str,
    training: dict[str, Any],
    performance: dict[str, Any],
) -> dict[str, Any]:
    np = import_module("numpy")
    metrics = import_module("sklearn.metrics")
    expected = [row.label for row in rows]
    predicted = np.asarray(LABELS)[probabilities.argmax(axis=1)].tolist()
    source_groups = {
        "authored_challenge": [i for i, row in enumerate(rows) if row.source == "synthetic-v3"],
        "ood": [i for i, row in enumerate(rows) if row.label == "ood"],
        "ambiguity": [i for i, row in enumerate(rows) if row.label == "ambiguous"],
    }
    challenge = source_groups["authored_challenge"]
    binary = [(row.label == "ood") for row in rows]
    ood_predicted = probabilities[:, LABELS.index("ood")] >= 0.5
    ambiguity_predicted = probabilities[:, LABELS.index("ambiguous")] >= 0.5
    confusion = metrics.confusion_matrix(expected, predicted, labels=LABELS).tolist()
    report = metrics.classification_report(
        expected, predicted, labels=LABELS, output_dict=True, zero_division=0
    )
    return {
        "model_id": model_id,
        "dataset": "classification-v3",
        "test_count": len(rows),
        "clear_domain_accuracy": float(
            metrics.accuracy_score(
                [label for label in expected if label not in {"ambiguous", "ood"}],
                [
                    label
                    for label, guess in zip(expected, predicted, strict=True)
                    if label not in {"ambiguous", "ood"}
                ],
            )
        ),
        "accuracy": float(metrics.accuracy_score(expected, predicted)),
        "macro_f1": float(
            metrics.f1_score(expected, predicted, labels=LABELS, average="macro", zero_division=0)
        ),
        "challenge_macro_f1": float(
            metrics.f1_score(
                [expected[i] for i in challenge],
                [predicted[i] for i in challenge],
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        )
        if challenge
        else None,
        "ood_precision_recall_f1_at_0_5": metrics.precision_recall_fscore_support(
            binary, ood_predicted, average="binary", zero_division=0
        ),
        "ambiguity_precision_recall_f1_at_0_5": metrics.precision_recall_fscore_support(
            [row.label == "ambiguous" for row in rows],
            ambiguity_predicted,
            average="binary",
            zero_division=0,
        ),
        "classification_report": report,
        "confusion_labels": LABELS,
        "confusion_matrix": confusion,
        "ece_15_bins": ece(probabilities, expected),
        "risk_coverage": risk_coverage(probabilities, expected),
        "training": training,
        "performance": performance,
        "limitations": [
            "classification-v3 is synthetic-heavy and source-confounded",
            "the human review CSV has not been adjudicated",
            "synthetic challenge scores do not establish production generalisation",
        ],
    }


def save_result(
    model_id: str,
    rows: list[Row],
    probabilities: Any,
    training: dict[str, Any],
    performance: dict[str, Any],
    *,
    temperature: float,
    abstention_threshold: float,
    validation_probabilities: Any,
    validation_rows: list[Row],
) -> None:
    np = import_module("numpy")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    expected = [row.label for row in rows]
    guesses = np.asarray(LABELS)[probabilities.argmax(axis=1)].tolist()
    logits = np.log(np.clip(probabilities, 1e-12, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    calibrated = np.exp(logits)
    calibrated /= calibrated.sum(axis=1, keepdims=True)
    result = score(calibrated, rows, model_id=model_id, training=training, performance=performance)
    expected = [row.label for row in rows]
    guesses = np.asarray(LABELS)[calibrated.argmax(axis=1)]
    accepted = calibrated.max(axis=1) >= abstention_threshold
    result["selective_policy"] = {
        "temperature": temperature,
        "confidence_threshold": abstention_threshold,
        "validation_coverage": float(
            (validation_probabilities.max(axis=1) >= abstention_threshold).mean()
        ),
        "validation_accepted_accuracy": float(
            (
                np.asarray([row.label for row in validation_rows])[
                    validation_probabilities.max(axis=1) >= abstention_threshold
                ]
                == np.asarray(LABELS)[
                    validation_probabilities.argmax(axis=1)[
                        validation_probabilities.max(axis=1) >= abstention_threshold
                    ]
                ]
            ).mean()
        )
        if (validation_probabilities.max(axis=1) >= abstention_threshold).any()
        else 0.0,
        "test_coverage": float(accepted.mean()),
        "test_accepted_accuracy": float(
            (guesses[accepted] == np.asarray(expected)[accepted]).mean()
        )
        if accepted.any()
        else 0.0,
        "threshold_selected_on": "validation",
    }
    result["ece_15_bins"] = ece(calibrated, expected)
    result["risk_coverage"] = risk_coverage(calibrated, expected)
    result["created_utc"] = datetime.now(UTC).isoformat()
    result["python"] = platform.python_version()
    torch = import_module("torch")
    result["git_revision"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    result["hardware"] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "device": torch.cuda.get_device_name(0),
        "cuda_runtime": torch.version.cuda,
    }
    result["dependencies"] = {
        package: metadata.version(package)
        for package in (
            "torch",
            "transformers",
            "sentence-transformers",
            "scikit-learn",
            "safetensors",
            "accelerate",
            "peft",
        )
    }
    (OUTPUT / f"{model_id}-benchmark.json").write_text(
        json.dumps(result, indent=2, default=list) + "\n", encoding="utf-8"
    )
    model_manifest = {
        "model_id": model_id,
        "dataset": "classification-v3",
        "dataset_manifest_sha256": digest((OUT / "manifest.json").read_bytes()),
        "labels": LABELS,
        "seed": training["seed"],
        "base_model_revision": training.get("model_revision"),
        "license": "Apache-2.0",
        "base_model": training.get("base_model"),
        "model_revision": training.get("model_revision"),
        "artifact_path": performance.get("artifact_path"),
        "artifact_bytes": performance.get("checkpoint_bytes"),
        "artifact_sha256": performance.get("checkpoint_sha256"),
        "limitations": result["limitations"],
    }
    (OUTPUT / f"{model_id}-manifest.json").write_text(
        json.dumps(model_manifest, indent=2) + "\n", encoding="utf-8"
    )
    with (OUTPUT / f"{model_id}-predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "source", "expected", "predicted", "confidence", "accepted"))
        for row, truth, guess, probs, is_accepted in zip(
            rows, expected, guesses, calibrated, accepted, strict=True
        ):
            writer.writerow(
                (row.id, row.source, truth, guess, float(max(probs)), bool(is_accepted))
            )


def run_minilm(args: argparse.Namespace) -> None:
    np = import_module("numpy")
    sklearn = import_module("sklearn.linear_model")
    metrics = import_module("sklearn.metrics")
    torch = seed_everything(args.seed)
    SentenceTransformer = import_module("sentence_transformers").SentenceTransformer
    train, validation, test, manifest = splits()
    model_name, revision = MODEL_REVISIONS["minilm"]
    CACHE.mkdir(parents=True, exist_ok=True)
    peak_rss = PeakRSS()
    peak_rss.start()
    embedding_sets = []
    extraction_seconds = 0.0
    model_load_started = time.perf_counter()
    model = SentenceTransformer(model_name, revision=revision, device="cuda")
    model_load_seconds = time.perf_counter() - model_load_started
    model.max_seq_length = args.max_length
    dataset_hash = digest((OUT / "manifest.json").read_bytes())
    cache_hits = 0
    extracted_examples = 0
    for name, rows in (("train", train), ("validation", validation), ("test", test)):
        cache_key = hashlib.sha256(
            f"{dataset_hash}:{revision}:{args.max_length}:{PREPROCESS_VERSION}:{name}".encode()
        ).hexdigest()
        cache_path = CACHE / f"{cache_key}.npz"
        if cache_path.exists():
            embedding = np.load(cache_path, allow_pickle=False)["embeddings"]
            cache_hits += 1
        else:
            start = time.perf_counter()
            embedding = model.encode(
                [input_text(row) for row in rows],
                batch_size=args.batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            extraction_seconds += time.perf_counter() - start
            extracted_examples += len(rows)
            np.savez_compressed(cache_path, embeddings=embedding)
        embedding_sets.append(embedding)
    start = time.perf_counter()
    head = sklearn.LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=args.seed
    )
    head.fit(embedding_sets[0], [row.label for row in train])
    head_seconds = time.perf_counter() - start
    validation_probs = head.predict_proba(embedding_sets[1])
    probs = head.predict_proba(embedding_sets[2])
    validation_aligned = np.zeros((len(validation), len(LABELS)), dtype=float)
    aligned = np.zeros((len(test), len(LABELS)), dtype=float)
    for col, label in enumerate(head.classes_):
        validation_aligned[:, LABELS.index(label)] = validation_probs[:, col]
        aligned[:, LABELS.index(label)] = probs[:, col]
    calibrated_validation, temperature, threshold = calibrate(
        validation_aligned, [row.label for row in validation]
    )
    # Batch-1 end-to-end timing includes transformer embedding plus the fitted LR head.
    sample = [input_text(row) for row in test[: min(100, len(test))]]
    for text in sample[:8]:
        vector = model.encode([text], convert_to_numpy=True, normalize_embeddings=True)
        head.predict_proba(vector)
    tokenization_ms: list[float] = []
    encoder_ms: list[float] = []
    head_ms: list[float] = []
    end_to_end = []
    for text in sample:
        start = time.perf_counter()
        token_start = time.perf_counter()
        features = model.tokenize([text])
        tokenization_ms.append((time.perf_counter() - token_start) * 1000)
        features = {key: value.to(model.device) for key, value in features.items()}
        encoder_start = time.perf_counter()
        with torch.inference_mode():
            embedding = model(features)["sentence_embedding"]
            embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)
            vector = embedding.cpu().numpy()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        encoder_ms.append((time.perf_counter() - encoder_start) * 1000)
        head_start = time.perf_counter()
        head.predict_proba(vector)
        head_ms.append((time.perf_counter() - head_start) * 1000)
        end_to_end.append((time.perf_counter() - start) * 1000)
    batch_texts = [input_text(row) for row in test]
    model.encode(
        batch_texts,
        batch_size=args.batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    batch_runs = []
    for _ in range(3):
        start = time.perf_counter()
        batch_embeddings = model.encode(
            batch_texts,
            batch_size=args.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        head.predict_proba(batch_embeddings)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        batch_runs.append(time.perf_counter() - start)
    predictions = head.predict(embedding_sets[2])
    performance: dict[str, Any] = {
        "embedding_extraction_seconds_all_splits": extraction_seconds,
        "embedding_cache_hits_splits": cache_hits,
        "embedding_examples_measured_from_cache_miss": extracted_examples,
        "embedding_extraction_examples_per_second": extracted_examples / extraction_seconds
        if extraction_seconds > 0
        else None,
        "model_load_seconds": model_load_seconds,
        "linear_head_training_seconds": head_seconds,
        "tokenization_ms_median": statistics.median(tokenization_ms),
        "encoder_forward_ms_median": statistics.median(encoder_ms),
        "linear_head_ms_median": statistics.median(head_ms),
        "complete_batch1_latency_ms_median": statistics.median(end_to_end),
        "complete_batch1_latency_ms_mean": statistics.mean(end_to_end),
        "complete_batch1_latency_ms_p95": float(np.percentile(end_to_end, 95)),
        "batch_inference_throughput_examples_per_second": len(test) / statistics.median(batch_runs),
        "process_memory": memory_snapshot(),
        "process_peak_rss_bytes": peak_rss.stop(),
        "embedding_dimension": int(embedding_sets[0].shape[1]),
    }
    training = {
        "seed": args.seed,
        "train_examples": len(train),
        "class_weight": "balanced",
        "total_parameters_encoder": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_encoder_parameters": 0,
        "trainable_head_parameters": int(head.coef_.size + head.intercept_.size),
        "dataset_manifest_sha256": dataset_hash,
        "base_model": model_name,
        "model_revision": revision,
        "validation_truncation_rate_by_slice": truncation_by_slice(
            validation, model.tokenizer, args.max_length
        ),
        "test_truncation_rate_by_slice": truncation_by_slice(
            test, model.tokenizer, args.max_length
        ),
        "validation_macro_f1": float(
            metrics.f1_score(
                [r.label for r in validation],
                head.predict(embedding_sets[1]),
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        ),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    head_path = OUTPUT / f"{args.run_id or 'minilm-frozen-lr-v1'}-head.npz"
    np.savez_compressed(
        head_path,
        classes=head.classes_,
        coefficients=head.coef_,
        intercepts=head.intercept_,
    )
    performance["artifact_path"] = head_path.name
    performance["checkpoint_bytes"] = head_path.stat().st_size
    performance["checkpoint_sha256"] = hashlib.sha256(head_path.read_bytes()).hexdigest()
    save_result(
        args.run_id or "minilm-frozen-lr-v1",
        test,
        aligned,
        training,
        performance,
        temperature=temperature,
        abstention_threshold=threshold,
        validation_probabilities=calibrated_validation,
        validation_rows=validation,
    )
    # Keep predictions referenced during debugging and make accidental label reorder visible.
    assert len(predictions) == len(test)


def run_transformer(args: argparse.Namespace, *, lora: bool) -> None:
    np = import_module("numpy")
    torch = seed_everything(args.seed)
    transformers = import_module("transformers")
    DatasetLoader = import_module("torch.utils.data").DataLoader
    if lora:
        peft = import_module("peft")
    train, validation, test, manifest = splits()
    if args.smoke_test:

        def balanced_subset(rows: list[Row], per_label: int) -> list[Row]:
            return [
                item
                for label in LABELS
                for item in [row for row in rows if row.label == label][:per_label]
            ]

        train = balanced_subset(train, 2)
        validation = balanced_subset(validation, 1)
        args.epochs = 1
    model_name, revision = MODEL_REVISIONS["distilbert"]
    model_id = args.run_id or ("distilbert-lora-v1" if lora else "distilbert-finetuned-v1")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    latest_checkpoint = OUTPUT / f"{model_id}-latest"
    best_checkpoint = OUTPUT / f"{model_id}-best"
    backup_checkpoint = OUTPUT / f"{model_id}-latest-backup"
    resume_checkpoint = latest_checkpoint
    state_path = resume_checkpoint / "experiment-state.json"
    progress: dict[str, Any] = {}
    if args.resume:
        if not state_path.is_file() and (backup_checkpoint / "experiment-state.json").is_file():
            resume_checkpoint = backup_checkpoint
            state_path = resume_checkpoint / "experiment-state.json"
        if args.smoke_test or not state_path.is_file():
            raise ValueError("--resume requires an existing non-smoke epoch checkpoint")
        progress = json.loads(state_path.read_text(encoding="utf-8"))
        if progress.get("dataset_manifest_sha256") != digest((OUT / "manifest.json").read_bytes()):
            raise ValueError("Resume checkpoint belongs to a different dataset manifest")
    completed_epochs = int(progress.get("completed_epochs", 0))
    peak_rss = PeakRSS()
    peak_rss.start()
    model_load_started = time.perf_counter()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_name, revision=revision, use_fast=True
    )
    validation_truncation = truncation_by_slice(validation, tokenizer, args.max_length)
    test_truncation = truncation_by_slice(test, tokenizer, args.max_length)
    id_for = {label: index for index, label in enumerate(LABELS)}
    label_for = {index: label for label, index in id_for.items()}

    class Encoded:
        def __init__(self, rows: list[Row]) -> None:
            self.rows = rows
            self.features = [
                tokenizer(input_text(row), truncation=True, max_length=args.max_length)
                for row in rows
            ]

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict[str, Any]:
            feature = dict(self.features[index])
            feature["labels"] = id_for[self.rows[index].label]
            return feature

    def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
        labels = torch.tensor([item.pop("labels") for item in items], dtype=torch.long)
        padded = tokenizer.pad(items, padding=True, return_tensors="pt")
        padded["labels"] = labels
        return dict(padded)

    train_set, val_set, test_set = (
        Encoded(train),
        Encoded(validation),
        Encoded([] if args.smoke_test else test),
    )
    loader_args = {"batch_size": args.batch_size, "collate_fn": collate, "num_workers": 0}
    train_loader = DatasetLoader(train_set, shuffle=True, **loader_args)
    val_loader = DatasetLoader(val_set, shuffle=False, **loader_args)
    test_loader = DatasetLoader(test_set, shuffle=False, **loader_args)
    if lora:
        base_model = transformers.AutoModelForSequenceClassification.from_pretrained(
            model_name,
            revision=revision,
            num_labels=len(LABELS),
            id2label=label_for,
            label2id=id_for,
            use_safetensors=True,
        )
        module_names = {name.rsplit(".", 1)[-1] for name, _ in base_model.named_modules()}
        if not {"q_lin", "v_lin"}.issubset(module_names):
            raise RuntimeError("Pinned DistilBERT architecture lacks expected q_lin/v_lin modules")
        config = peft.LoraConfig(
            task_type=peft.TaskType.SEQ_CLS,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_lin", "v_lin"],
            modules_to_save=["pre_classifier", "classifier"],
        )

        def load_model(checkpoint: Path | None) -> Any:
            if checkpoint is not None:
                return peft.PeftModel.from_pretrained(base_model, checkpoint, is_trainable=True)
            return peft.get_peft_model(base_model, config)

        model = load_model(resume_checkpoint if args.resume else None)
    else:

        def load_model(checkpoint: Path | None) -> Any:
            return transformers.AutoModelForSequenceClassification.from_pretrained(
                checkpoint or model_name,
                revision=None if checkpoint else revision,
                num_labels=len(LABELS),
                id2label=label_for,
                label2id=id_for,
                use_safetensors=True,
            )

        model = load_model(resume_checkpoint if args.resume else None)
    model_load_seconds = time.perf_counter() - model_load_started
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    counts = torch.bincount(
        torch.tensor([id_for[row.label] for row in train]), minlength=len(LABELS)
    ).float()
    weights = counts.sum() / (len(LABELS) * counts.clamp_min(1))
    loss_weights = weights.to(device) if args.class_weighted else None
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        weight_decay=0.01,
    )
    steps = max(1, len(train_loader) * args.epochs)
    scheduler = transformers.get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.1 * steps)), num_training_steps=steps
    )
    signature = {
        "model_id": model_id,
        "code_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "base_model": model_name,
        "model_revision": revision,
        "dataset_manifest_sha256": digest((OUT / "manifest.json").read_bytes()),
        "preprocess_version": PREPROCESS_VERSION,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "learning_rate": args.learning_rate,
        "class_weighted": args.class_weighted,
        "lora": lora,
    }
    if args.resume and progress.get("run_config") != signature:
        raise ValueError("Resume settings differ from the saved checkpoint configuration")
    best_score = float(progress.get("best_validation_macro_f1", -1.0))
    best_epoch = int(progress.get("best_epoch", 0))
    best_state: dict[str, Any] | None = None
    best_validation_probs: Any | None = None
    stale_epochs = int(progress.get("stale_epochs", 0))
    curves: list[dict[str, Any]] = list(progress.get("loss_curve", []))
    prior_training_seconds = float(progress.get("cumulative_training_seconds", 0.0))
    prior_changed_parameters = bool(progress.get("changed_trainable_parameters", False))
    started = time.perf_counter()
    backward_steps = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    precision = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=precision == torch.float16)
    first_trainable = (
        next(parameter for parameter in model.parameters() if parameter.requires_grad)
        .detach()
        .clone()
    )
    for epoch in range(completed_epochs, args.epochs):
        model.train()
        loss_sum = 0.0
        example_count = 0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=precision):
                outputs = model(**{key: value for key, value in batch.items() if key != "labels"})
                loss = torch.nn.functional.cross_entropy(
                    outputs.logits, batch["labels"], weight=loss_weights
                )
            scaler.scale(loss).backward()
            backward_steps += 1
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += float(loss.detach()) * len(batch["labels"])
            example_count += len(batch["labels"])
        validation_probs, validation_truth, _ = infer(model, val_loader, device, torch)
        f1 = import_module("sklearn.metrics").f1_score(
            validation_truth,
            validation_probs.argmax(axis=1),
            labels=list(range(len(LABELS))),
            average="macro",
            zero_division=0,
        )
        curves.append(
            {
                "epoch": epoch + 1,
                "train_loss": loss_sum / max(example_count, 1),
                "validation_macro_f1": float(f1),
            }
        )
        if f1 > best_score:
            best_score, best_epoch, stale_epochs = float(f1), epoch + 1, 0
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            best_validation_probs = validation_probs
            best_epoch_checkpoint = OUTPUT / f"{model_id}-best-epoch-{epoch + 1:02d}"
            staging_best = OUTPUT / f"{model_id}-best-staging"
            if staging_best.exists():
                import shutil

                shutil.rmtree(staging_best)
            model.save_pretrained(staging_best, safe_serialization=True)
            tokenizer.save_pretrained(staging_best)
            if best_epoch_checkpoint.exists():
                import shutil

                shutil.rmtree(best_epoch_checkpoint)
            staging_best.rename(best_epoch_checkpoint)
        else:
            stale_epochs += 1
        staging_checkpoint = OUTPUT / f"{model_id}-latest-staging"
        if staging_checkpoint.exists():
            import shutil

            shutil.rmtree(staging_checkpoint)
        model.save_pretrained(staging_checkpoint, safe_serialization=True)
        tokenizer.save_pretrained(staging_checkpoint)
        state = {
            "run_config": signature,
            "completed_epochs": epoch + 1,
            "best_validation_macro_f1": best_score,
            "best_epoch": best_epoch,
            "stale_epochs": stale_epochs,
            "loss_curve": curves,
            "cumulative_training_seconds": prior_training_seconds + time.perf_counter() - started,
            "changed_trainable_parameters": prior_changed_parameters or best_state is not None,
            "dataset_manifest_sha256": signature["dataset_manifest_sha256"],
        }
        (staging_checkpoint / "experiment-state.json").write_text(
            json.dumps(state, indent=2) + "\n", encoding="utf-8"
        )
        if latest_checkpoint.exists():
            if backup_checkpoint.exists():
                import shutil

                shutil.rmtree(backup_checkpoint)
            latest_checkpoint.rename(backup_checkpoint)
        staging_checkpoint.rename(latest_checkpoint)
        state_path = latest_checkpoint / "experiment-state.json"
        (OUTPUT / f"{model_id}-training-curve.json").write_text(
            json.dumps(curves, indent=2) + "\n", encoding="utf-8"
        )
        completed_epochs = epoch + 1
        if stale_epochs >= 1:
            break
    invocation_duration = time.perf_counter() - started
    duration = prior_training_seconds + invocation_duration
    if best_state is not None:
        model.load_state_dict(best_state)
    elif best_epoch > 0:
        best_checkpoint = OUTPUT / f"{model_id}-best-epoch-{best_epoch:02d}"
        model = load_model(best_checkpoint)
        model.to(device)
    else:
        raise RuntimeError("Training produced no checkpoint")
    checkpoint = OUTPUT / f"{model_id}-best-epoch-{best_epoch:02d}"
    changed_parameters = not torch.equal(
        first_trainable.cpu(),
        next(parameter for parameter in model.parameters() if parameter.requires_grad)
        .detach()
        .cpu(),
    )
    if args.smoke_test:
        finite_loss = all(math.isfinite(float(item["train_loss"])) for item in curves)
        safetensors = import_module("safetensors.torch")
        safe_weight_files = sorted(checkpoint.glob("*.safetensors"))
        if not safe_weight_files:
            raise RuntimeError("Smoke test did not serialize a safe-tensor checkpoint")
        serialized_tensors = safetensors.load_file(str(safe_weight_files[0]), device="cpu")
        if not serialized_tensors:
            raise RuntimeError("Smoke test checkpoint contains no serialized tensors")
        smoke = {
            "model_id": model_id,
            "smoke_test_only": True,
            "test_split_evaluated": False,
            "train_count": len(train),
            "validation_count": len(validation),
            "epochs_run": len(curves),
            "training_seconds": duration,
            "changed_trainable_parameters": changed_parameters,
            "finite_training_loss": finite_loss,
            "backward_steps": backward_steps,
            "backward_pass_completed": backward_steps > 0,
            "checkpoint_roundtrip_tensor_count": len(serialized_tensors),
            "safe_checkpoint_files": [path.name for path in safe_weight_files],
            "loss_curve": curves,
            "peak_memory": memory_snapshot(),
            "process_peak_rss_bytes": peak_rss.stop(),
            "device": str(device),
        }
        (OUTPUT / f"{model_id}-smoke.json").write_text(
            json.dumps(smoke, indent=2) + "\n", encoding="utf-8"
        )
        if not changed_parameters or not finite_loss or backward_steps < 1:
            raise RuntimeError(
                "Smoke test found unchanged parameters, non-finite loss or no backward pass"
            )
        print(json.dumps(smoke, indent=2))
        return
    test_probs, test_truth, test_seconds = infer(model, test_loader, device, torch)
    if best_validation_probs is None:
        best_validation_probs, _, _ = infer(model, val_loader, device, torch)
    calibrated_validation, temperature, threshold = calibrate(
        best_validation_probs, [row.label for row in validation]
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    memory = memory_snapshot()
    bytes_saved = sum(path.stat().st_size for path in checkpoint.rglob("*") if path.is_file())
    training = {
        "seed": args.seed,
        "train_examples": len(train),
        "class_weighted": args.class_weighted,
        "epochs_requested": args.epochs,
        "epochs_completed": completed_epochs,
        "epochs_run_this_invocation": completed_epochs - int(progress.get("completed_epochs", 0)),
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_score,
        "trainable_parameters": trainable_parameters,
        "total_parameters": total_parameters,
        "trainable_parameter_fraction": trainable_parameters / total_parameters,
        "training_seconds": duration,
        "training_seconds_this_invocation": invocation_duration,
        "training_examples_per_second": len(train) * len(curves) / max(duration, 1e-9),
        "loss_curve": curves,
        "changed_trainable_parameters": changed_parameters,
        "resumed_from_checkpoint": args.resume,
        "resume_policy": "weights-only warm restart" if args.resume else "fresh run",
        "optimizer_state_restored": False,
        "class_weights_train_only": weights.tolist() if args.class_weighted else None,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "dataset_manifest_sha256": digest((OUT / "manifest.json").read_bytes()),
        "base_model": model_name,
        "model_revision": revision,
        "validation_truncation_rate_by_slice": validation_truncation,
        "test_truncation_rate_by_slice": test_truncation,
        "lora": {"rank": 8, "alpha": 16, "dropout": 0.05, "target_modules": ["q_lin", "v_lin"]}
        if lora
        else None,
    }
    latency_rows = test[: min(100, len(test))]

    infer(model, test_loader, device, torch)  # Warm up before repeated throughput timing.
    batch_runs = [infer(model, test_loader, device, torch)[2] for _ in range(3)]

    def predict_one(row: Row) -> tuple[float, float, float]:
        started_one = time.perf_counter()
        token_started = time.perf_counter()
        inputs = tokenizer(
            input_text(row), return_tensors="pt", truncation=True, max_length=args.max_length
        )
        token_ms = (time.perf_counter() - token_started) * 1000
        inputs = {key: value.to(device) for key, value in inputs.items()}
        if device.type == "cuda":
            torch.cuda.synchronize()
        forward_started = time.perf_counter()
        with torch.inference_mode():
            model(**inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        forward_ms = (time.perf_counter() - forward_started) * 1000
        return token_ms, forward_ms, (time.perf_counter() - started_one) * 1000

    for row in latency_rows[:8]:
        predict_one(row)
    stage_timings = [predict_one(row) for row in latency_rows]
    performance = {
        "cold_model_and_tokenizer_load_seconds": model_load_seconds,
        "test_model_execution_seconds_pretokenized": test_seconds,
        "batch_throughput_examples_per_second_pretokenized": len(test)
        / statistics.median(batch_runs),
        "throughput_warmup_passes": 1,
        "throughput_repeats": len(batch_runs),
        "batch1_tokenization_ms_median": statistics.median(item[0] for item in stage_timings),
        "batch1_model_execution_ms_median": statistics.median(item[1] for item in stage_timings),
        "batch1_complete_classifier_ms_median": statistics.median(
            item[2] for item in stage_timings
        ),
        "batch1_complete_classifier_ms_mean": statistics.mean(item[2] for item in stage_timings),
        "batch1_complete_classifier_ms_p95": float(
            np.percentile([item[2] for item in stage_timings], 95)
        ),
        "warmup_iterations": min(8, len(latency_rows)),
        "latency_examples": len(latency_rows),
        "checkpoint_bytes": bytes_saved,
        "checkpoint_sha256": tree_digest(checkpoint),
        "artifact_path": checkpoint.name,
        "process_memory": memory,
        "process_peak_rss_bytes": peak_rss.stop(),
        "device": str(device),
        "precision": "bf16" if torch.cuda.is_bf16_supported() else "fp16",
    }
    save_result(
        model_id,
        test,
        test_probs,
        training,
        performance,
        temperature=temperature,
        abstention_threshold=threshold,
        validation_probabilities=calibrated_validation,
        validation_rows=validation,
    )


def infer(model: Any, loader: Any, device: Any, torch: Any) -> tuple[Any, list[int], float]:
    np = import_module("numpy")
    model.eval()
    probs = []
    truth = []
    start = time.perf_counter()
    with torch.inference_mode():
        for batch in loader:
            labels = batch.pop("labels")
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits
            probs.extend(torch.softmax(logits.float(), dim=-1).cpu().numpy())
            truth.extend(labels.tolist())
    if device.type == "cuda":
        torch.cuda.synchronize()
    return np.asarray(probs), truth, time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("minilm", "distilbert", "lora"), required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--class-weighted", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-id")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from the last complete epoch checkpoint (weights-only warm restart)",
    )
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1 or not 32 <= args.max_length <= 512:
        raise ValueError("Invalid batch size, epoch count or maximum sequence length")
    if args.run_id and not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,63}", args.run_id):
        raise ValueError("Run IDs must be lowercase letters, digits and hyphens")
    if args.resume and args.model == "minilm":
        raise ValueError(
            "MiniLM is a single-pass embedding/head experiment and has no epoch resume"
        )
    if not (os.getenv("COLAB_RELEASE_TAG") or os.getenv("KAGGLE_KERNEL_RUN_TYPE")):
        raise RuntimeError(
            "Cloud-only experiment: run in Google Colab or Kaggle, never on the laptop"
        )
    torch = import_module("torch")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required; select a hosted GPU runtime before training")
    if args.model == "minilm":
        run_minilm(args)
    else:
        run_transformer(args, lora=args.model == "lora")


if __name__ == "__main__":
    main()
