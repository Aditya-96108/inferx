"""Pair cloud neural runs with the already-run classification-v3 baselines."""

import csv
import json
import os
from pathlib import Path

from experiments.cloud_transformers import OUTPUT
from experiments.dataset_v3 import OUT, digest


def main() -> None:
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    baseline_path = (
        Path(os.getenv("INFERX_STATISTICAL_ARTIFACT_DIR", "artifacts/classification-v3"))
        / "benchmark.json"
    )
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if baseline["test_sha256"] != manifest["splits"]["test"]["sha256"]:
        raise ValueError("Statistical baseline and neural runs do not share the same test split")
    test_rows = [
        json.loads(line) for line in (OUT / "test.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    test_ids = [row["id"] for row in test_rows]
    records: list[dict[str, object]] = []
    for model_id, result in baseline["models"].items():
        metrics = result.get("metrics")
        if metrics is None:
            continue
        records.append(
            {
                "model_id": model_id,
                "family": "rule/statistical",
                "test_count": metrics["count"],
                "clear_domain_accuracy": metrics["single_domain_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "challenge_macro_f1": result.get("challenge_metrics", {}).get("macro_f1"),
                "per_class": metrics["per_class"],
                "confusion_matrix": metrics["confusion_matrix"],
            }
        )
    neural_reports = sorted(OUTPUT.glob("*-benchmark.json"))
    for report_path in neural_reports:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["dataset_manifest_sha256"] != digest((OUT / "manifest.json").read_bytes()):
            raise ValueError(f"{report_path.name} was generated against another dataset revision")
        prediction_path = OUTPUT / report_path.name.replace("-benchmark.json", "-predictions.csv")
        with prediction_path.open(encoding="utf-8", newline="") as stream:
            predictions = list(csv.DictReader(stream))
        if [row["id"] for row in predictions] != test_ids:
            raise ValueError(f"{prediction_path.name} does not match baseline test IDs and order")
        records.append(
            {
                "model_id": report["model_id"],
                "family": "transformer",
                "test_count": report["test_count"],
                "clear_domain_accuracy": report["clear_domain_accuracy"],
                "macro_f1": report["macro_f1"],
                "challenge_macro_f1": report["challenge_macro_f1"],
                "per_class": report["classification_report"],
                "confusion_matrix": report["confusion_matrix"],
                "training": report["training"],
                "performance": report["performance"],
                "selective_policy": report["selective_policy"],
                "ood_precision_recall_f1_at_0_5": report["ood_precision_recall_f1_at_0_5"],
                "ambiguity_precision_recall_f1_at_0_5": report[
                    "ambiguity_precision_recall_f1_at_0_5"
                ],
                "ece_15_bins": report["ece_15_bins"],
            }
        )
    common = {
        "dataset": "classification-v3",
        "test_sha256": baseline["test_sha256"],
        "test_count": len(test_ids),
    }
    (OUTPUT / "classification-v3-paired-comparison.json").write_text(
        json.dumps({**common, "models": records}, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Cloud transformer comparison",
        "",
        f"All rows use the same {len(test_ids)} classification-v3 test examples (SHA-256 `{baseline['test_sha256']}`). Statistical baseline results are imported from their recorded run. Neural predictions are checked against the identical IDs and order.",
        "",
        "| Model | Family | Clear-domain accuracy | Macro F1 | Challenge macro F1 |",
        "|---|---|---:|---:|---:|",
    ]
    for row in records:
        lines.append(
            f"| {row['model_id']} | {row['family']} | {row['clear_domain_accuracy']:.4f} | {row['macro_f1']:.4f} | {row['challenge_macro_f1'] if row['challenge_macro_f1'] is not None else 'n/a'} |"
        )
    lines.extend(
        [
            "",
            "This report is exploratory: classification-v3 is source-confounded, contains only eight train examples for several outcomes and has a pending human review export. Do not claim production generalisation from this test.",
            "",
        ]
    )
    (OUTPUT / "CLASSIFICATION_V4_COMPARISON.md").write_text("\n".join(lines), encoding="utf-8")
    with (OUTPUT / "classification-v3-paired-summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "model_id",
                "family",
                "test_count",
                "clear_domain_accuracy",
                "macro_f1",
                "challenge_macro_f1",
            ),
        )
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in writer.fieldnames} for row in records)
    print(f"Wrote paired results for {len(records)} models on {len(test_ids)} shared examples")


if __name__ == "__main__":
    main()
