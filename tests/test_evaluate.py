import pytest

from experiments.evaluate import DATASET, latency, measure, read_splits


def test_metrics_count_wrongly_accepted_and_abstained_cases() -> None:
    result = measure(
        ["coding", "finance", "ambiguous", "ood"],
        ["coding", "ambiguous", "coding", "ood"],
    )
    assert result["single_domain_accuracy"] == 0.5
    assert result["non_abstained_accuracy"] == 0.5
    assert result["abstention_rate"] == 0.5
    assert result["macro_f1"] == pytest.approx((2 / 3 + 1) / 8)
    assert result["ambiguity_detection"] == {"precision": 0, "recall": 0, "f1": 0, "support": 1}
    assert result["out_of_domain_detection"] == {"precision": 1, "recall": 1, "f1": 1, "support": 1}


def test_latency_nearest_rank() -> None:
    assert latency([float(i) for i in range(1, 21)]) == {
        "mean_ms": 10.5,
        "median_ms": 10.5,
        "p95_ms": 19,
    }


def test_versioned_dataset_has_two_disjoint_splits() -> None:
    splits = read_splits(DATASET)
    assert {key: len(value[0]) for key, value in splits.items()} == {"dev": 78, "frozen": 78}
    assert all(len(value[1]) == 64 for value in splits.values())
