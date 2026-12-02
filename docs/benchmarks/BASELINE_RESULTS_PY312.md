# InferX rules baseline

## Python 3.12 rerun and error analysis

The two frozen runs used the same dataset SHA-256 and produced identical predictions on all 78 rows. The original Python 3.13 artifacts are preserved separately.

| Python 3.12.12 split | Clear domain accuracy | Macro F1 | Abstention | Mean / median / p95 classifier latency |
| --- | ---: | ---: | ---: | ---: |
| Dev | 100.00% (54/54) | 1.0000 | 30.77% | 0.0118 / 0.0116 / 0.0172 ms |
| Frozen | 9.26% (5/54) | 0.2665 | 92.31% | 0.0193 / 0.0193 / 0.0276 ms |

All 49 clear domain misses were labeled out of domain. Reapplying the compiled domain patterns to the normalized input found zero domain matches in all 49, and none matched the ambiguity reference rule. The labels loaded by the harness matched the authored JSONL by ID. Spot checks found recognizable domain tasks whose phrasing the rules lack, such as a C++ move constructor and a greatest common divisor. The frozen outcomes were identical across interpreters, and normalization regression tests passed. This supports missing lexical coverage as the primary cause. The intentionally keyword-friendly dev set and vocabulary-shifted frozen set exaggerate the contrast compared with a typical workload.

Three ambiguous references were missed by the limited reference list, and a metadata string containing “python” was accepted as coding. The out-of-domain outcome conflates unsupported inputs with valid requests whose wording misses the rules. Synthetic labels have no independent adjudication. No rules, gold labels or split membership were changed in response to these results. The latency samples measure classifier time only. A single run per environment cannot support a Python version speed comparison.

[Dev JSON](baseline-v1-py312-dev.json) · [Frozen JSON](baseline-v1-py312.json) · [Original Python 3.13 report](BASELINE_RESULTS.md)

Measured classifier-only timings on synthetic examples. See [methodology](METHODOLOGY.md) and [dataset documentation](../../data/baseline-v1/README.md).

The classification outcome uses one of six domains, ambiguous or OOD. Domain accuracy counts abstained known examples as misses. Macro F1 covers all eight labels with undefined F1 contributing zero. Undefined precision/recall are null. Ambiguity and OOD are one-vs-rest. Accuracy among non-abstained requests includes wrongly accepted ambiguous and OOD cases. Latency excludes API, routing and inference.

Confusion matrix rows are expected labels and columns are predicted labels.

```json
{
  "dataset_version": "baseline-v1",
  "dataset_sha256": "fd47d50d447a65ea95aa5ca938824021c080fe7c515ba1551212648ef43ad516",
  "classifier_id": "rules-v1",
  "python": "3.12.12",
  "evaluated_at_utc": "2026-12-02T18:53:40.248337+00:00",
  "hardware": {
    "os": "Windows",
    "machine": "AMD64",
    "processor": "Intel64 Family 6 Model 154 Stepping 3, GenuineIntel",
    "logical_cpu_count": 16
  },
  "configuration": {
    "split": "frozen",
    "repeats": 20,
    "warmups_per_example": 1,
    "concurrency": 1,
    "seed": null,
    "p95": "nearest_rank"
  },
  "metrics": {
    "count": 78,
    "single_domain_accuracy": 0.09259259259259259,
    "macro_f1": 0.2665367965367965,
    "per_class": {
      "coding": {
        "precision": 0.5,
        "recall": 0.1111111111111111,
        "f1": 0.18181818181818182,
        "support": 9
      },
      "finance": {
        "precision": 1.0,
        "recall": 0.1111111111111111,
        "f1": 0.2,
        "support": 9
      },
      "data_analysis": {
        "precision": null,
        "recall": 0.0,
        "f1": 0.0,
        "support": 9
      },
      "research": {
        "precision": 1.0,
        "recall": 0.1111111111111111,
        "f1": 0.2,
        "support": 9
      },
      "mathematics": {
        "precision": 1.0,
        "recall": 0.1111111111111111,
        "f1": 0.2,
        "support": 9
      },
      "general_assistance": {
        "precision": 1.0,
        "recall": 0.1111111111111111,
        "f1": 0.2,
        "support": 9
      },
      "ambiguous": {
        "precision": 1.0,
        "recall": 0.75,
        "f1": 0.8571428571428571,
        "support": 12
      },
      "ood": {
        "precision": 0.1746031746031746,
        "recall": 0.9166666666666666,
        "f1": 0.29333333333333333,
        "support": 12
      }
    },
    "confusion_matrix": {
      "coding": {
        "coding": 1,
        "finance": 0,
        "data_analysis": 0,
        "research": 0,
        "mathematics": 0,
        "general_assistance": 0,
        "ambiguous": 0,
        "ood": 8
      },
      "finance": {
        "coding": 0,
        "finance": 1,
        "data_analysis": 0,
        "research": 0,
        "mathematics": 0,
        "general_assistance": 0,
        "ambiguous": 0,
        "ood": 8
      },
      "data_analysis": {
        "coding": 0,
        "finance": 0,
        "data_analysis": 0,
        "research": 0,
        "mathematics": 0,
        "general_assistance": 0,
        "ambiguous": 0,
        "ood": 9
      },
      "research": {
        "coding": 0,
        "finance": 0,
        "data_analysis": 0,
        "research": 1,
        "mathematics": 0,
        "general_assistance": 0,
        "ambiguous": 0,
        "ood": 8
      },
      "mathematics": {
        "coding": 0,
        "finance": 0,
        "data_analysis": 0,
        "research": 0,
        "mathematics": 1,
        "general_assistance": 0,
        "ambiguous": 0,
        "ood": 8
      },
      "general_assistance": {
        "coding": 0,
        "finance": 0,
        "data_analysis": 0,
        "research": 0,
        "mathematics": 0,
        "general_assistance": 1,
        "ambiguous": 0,
        "ood": 8
      },
      "ambiguous": {
        "coding": 0,
        "finance": 0,
        "data_analysis": 0,
        "research": 0,
        "mathematics": 0,
        "general_assistance": 0,
        "ambiguous": 9,
        "ood": 3
      },
      "ood": {
        "coding": 1,
        "finance": 0,
        "data_analysis": 0,
        "research": 0,
        "mathematics": 0,
        "general_assistance": 0,
        "ambiguous": 0,
        "ood": 11
      }
    },
    "ambiguity_detection": {
      "precision": 1.0,
      "recall": 0.75,
      "f1": 0.8571428571428571,
      "support": 12
    },
    "out_of_domain_detection": {
      "precision": 0.1746031746031746,
      "recall": 0.9166666666666666,
      "f1": 0.29333333333333333,
      "support": 12
    },
    "abstention_rate": 0.9230769230769231,
    "non_abstained_accuracy": 0.8333333333333334
  },
  "classification_latency": {
    "mean_ms": 0.019339294871794872,
    "median_ms": 0.0193,
    "p95_ms": 0.0276
  }
}
```
