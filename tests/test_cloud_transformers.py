import json
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments import cloud_transformers


def test_temperature_and_threshold_use_validation_labels() -> None:
    labels = list(cloud_transformers.LABELS)
    probabilities = np.full((len(labels), len(labels)), 0.3 / (len(labels) - 1))
    for index in range(len(labels)):
        probabilities[index, index] = 0.7
    calibrated, temperature, threshold = cloud_transformers.calibrate(probabilities, labels)
    assert temperature in {0.5, 0.75, 1.0, 1.5, 2.0, 3.0}
    assert threshold >= 0
    assert np.allclose(calibrated.sum(axis=1), 1.0)
    assert np.array_equal(calibrated.argmax(axis=1), np.arange(len(labels)))


def test_training_cli_rejects_laptop_before_importing_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.setattr(sys, "argv", ["cloud_transformers", "--model", "minilm"])
    with pytest.raises(RuntimeError, match="Cloud-only"):
        cloud_transformers.main()


def test_training_cli_accepts_resume_flag_but_rejects_minilm_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["cloud_transformers", "--model", "minilm", "--resume"],
    )
    with pytest.raises(ValueError, match="no epoch resume"):
        cloud_transformers.main()


def test_cloud_notebook_has_independent_runs_persistence_and_results_export() -> None:
    notebook = json.loads(
        Path("notebooks/CX004_cloud_transformers.ipynb").read_text(encoding="utf-8")
    )
    source = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] in {"code", "markdown"}
    )
    assert "https://github.com/Aditya-96108/inferx.git" in source
    assert "INFERX_ARTIFACT_DIR" in source
    assert "--resume" in source
    assert "minilm-frozen-lr-v1" in source
    assert "distilbert-weighted-v1" in source
    assert "distilbert-unweighted-v1" in source
    assert "distilbert-lora-v1" in source
    assert "cx004-results-only.zip" in source


def test_transformer_smoke_records_backward_and_safe_tensor_readback() -> None:
    source = Path("experiments/cloud_transformers.py").read_text(encoding="utf-8")
    assert '"backward_pass_completed": backward_steps > 0' in source
    assert '"checkpoint_roundtrip_tensor_count": len(serialized_tensors)' in source
    assert "safetensors.load_file" in source
    assert '"test_split_evaluated": False' in source
