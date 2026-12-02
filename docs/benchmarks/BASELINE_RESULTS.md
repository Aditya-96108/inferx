# InferX rules baseline

## Frozen results

On 78 synthetic examples, the classifier correctly labeled 5 of 54 clear domain requests and returned a known domain for 6 of 78 total requests. Five of those six predictions were correct. The gap between conditional accuracy and overall coverage makes conditional accuracy unsuitable as a standalone success measure.

| Metric | Measured value |
| --- | ---: |
| Accuracy on clear domain requests | 9.26% |
| Macro F1 across eight outcomes | 0.2665 |
| Ambiguity precision / recall | 100.00% / 75.00% |
| Out-of-domain precision / recall | 17.46% / 91.67% |
| Classification abstention rate | 92.31% |
| Accuracy among non-abstained requests | 83.33% |
| Mean / median / p95 classifier latency | 0.0149 / 0.0147 / 0.0219 ms |

Many well-formed requests in the frozen set omit the particular words covered by the rules. The classifier often assigned those requests to the out-of-domain outcome. These observations describe this synthetic split and a single Windows Python 3.13.12 process. See the [raw predictions and manifest](baseline-v1.json).

Measured classifier-only timings on synthetic examples. See [methodology](METHODOLOGY.md) and [dataset documentation](../../data/baseline-v1/README.md).

The classification outcome uses one of six domains, ambiguous or OOD. Domain accuracy counts abstained known examples as misses. Macro F1 covers all eight labels with undefined F1 contributing zero. Undefined precision/recall are null. Ambiguity and OOD are one-vs-rest. Accuracy among non-abstained requests includes wrongly accepted ambiguous and OOD cases. Latency excludes API, routing and inference.

Confusion matrix rows are expected labels and columns are predicted labels.

```json
{
  "dataset_version": "baseline-v1",
  "dataset_sha256": "fd47d50d447a65ea95aa5ca938824021c080fe7c515ba1551212648ef43ad516",
  "classifier_id": "rules-v1",
  "python": "3.13.12",
  "evaluated_at_utc": "2026-12-02T18:38:49.752143+00:00",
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
    "mean_ms": 0.01486551282051282,
    "median_ms": 0.0147,
    "p95_ms": 0.0219
  }
}
```
