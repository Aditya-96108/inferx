from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from experiments import cloud_runtime


def test_cloud_requirements_filter_out_native_torch_packages(tmp_path: Path) -> None:
    requirement_file = tmp_path / "requirements-cloud.txt"
    requirement_file.write_text("transformers>=4.49,<6\n", encoding="utf-8")
    assert cloud_runtime._cloud_requirements(requirement_file) == ["transformers>=4.49,<6"]
    requirement_file.write_text("torch==2.6.0\n", encoding="utf-8")
    with pytest.raises(cloud_runtime.CloudRuntimeError, match="must not install native torch"):
        cloud_runtime._cloud_requirements(requirement_file)
    requirement_file.write_text("torchvision>=0.20\n", encoding="utf-8")
    with pytest.raises(cloud_runtime.CloudRuntimeError, match="torchvision"):
        cloud_runtime._cloud_requirements(requirement_file)
    requirement_file.write_text("torchaudio==2.6.0\n", encoding="utf-8")
    with pytest.raises(cloud_runtime.CloudRuntimeError, match="torchaudio"):
        cloud_runtime._cloud_requirements(requirement_file)


def test_cloud_requirements_no_longer_pin_native_torch() -> None:
    requirements = cloud_runtime._cloud_requirements(Path("requirements-cloud.txt"))
    for line in requirements:
        match = cloud_runtime.PACKAGE_NAME.match(line)
        assert match is not None
        assert match.group(1).lower() not in {"torch", "torchvision", "torchaudio"}


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"COLAB_RELEASE_TAG": "release"}, "colab"),
        ({"KAGGLE_KERNEL_RUN_TYPE": "interactive"}, "kaggle"),
    ],
)
def test_detects_supported_cloud_environment(env: dict[str, str], expected: str) -> None:
    assert cloud_runtime.detect_provider(env) == expected


def test_unsupported_environment_fails_early() -> None:
    with pytest.raises(cloud_runtime.CloudRuntimeError, match="Colab or Kaggle"):
        cloud_runtime.detect_provider({})


def test_provider_paths_are_separate_and_cloud_local() -> None:
    colab = cloud_runtime.default_paths("colab")
    kaggle = cloud_runtime.default_paths("kaggle")
    assert colab.artifacts == Path("/content/inferx-artifacts/CX-004")
    assert colab.cache == Path("/content/inferx-cache")
    assert kaggle.artifacts == Path("/kaggle/working/inferx-cx004")
    assert kaggle.cache == Path("/kaggle/working/inferx-cache")


def test_import_paths_configure_kernel_and_subprocess(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    env = {"PYTHONPATH": "prior-path"}
    kernel_path: list[str] = []
    root, src = cloud_runtime.configure_import_paths(tmp_path, environ=env, python_path=kernel_path)
    assert env["PYTHONPATH"].split(os.pathsep) == [str(src), str(root), "prior-path"]
    assert kernel_path[:2] == [str(src), str(root)]
    cloud_runtime.configure_import_paths(tmp_path, environ=env, python_path=kernel_path)
    assert kernel_path[:2] == [str(src), str(root)]
    assert env["PYTHONPATH"].split(os.pathsep).count(str(root)) == 1


def test_missing_repository_src_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(cloud_runtime.CloudRuntimeError, match="repository root and src"):
        cloud_runtime.configure_import_paths(tmp_path, environ={}, python_path=[])


def test_existing_repository_with_changes_is_not_overwritten(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    commands: list[list[str]] = []

    def runner(command: list[str], **kwargs: object) -> SimpleNamespace:
        commands.append(command)
        if command[-2:] == ["get-url", "origin"]:
            return SimpleNamespace(stdout=cloud_runtime.REPOSITORY_URL + "\n")
        if command[-1] == "--porcelain":
            return SimpleNamespace(stdout=" M notebook.ipynb\n")
        raise AssertionError(f"unexpected git command: {command}")

    with pytest.raises(cloud_runtime.CloudRuntimeError, match="uncommitted changes"):
        cloud_runtime.prepare_repository(tmp_path, "main", runner=runner)
    assert len(commands) == 2
    assert not any("fetch" in command or "checkout" in command for command in commands)


def test_cache_directories_are_set_before_model_imports(tmp_path: Path) -> None:
    env: dict[str, str] = {}
    cache = cloud_runtime.configure_cache(tmp_path / "cache", environ=env)
    assert cache.is_dir()
    assert Path(env["HF_HOME"]).is_dir()
    assert Path(env["HF_HUB_CACHE"]).is_dir()
    assert Path(env["SENTENCE_TRANSFORMERS_HOME"]).is_dir()
    assert Path(env["TORCH_HOME"]).is_dir()


def test_temporary_storage_is_default_and_drive_failure_falls_back(tmp_path: Path) -> None:
    default = tmp_path / "temporary-artifacts"
    result, warning = cloud_runtime.configure_storage("colab", default)
    assert result == default
    assert result.is_dir()
    assert warning is None

    def fail_mount() -> None:
        raise RuntimeError("simulated authentication failure")

    fallback, warning = cloud_runtime.configure_storage(
        "colab", default, use_google_drive=True, drive_mount=fail_mount
    )
    assert fallback == default
    assert "using temporary cloud storage" in str(warning)


def test_kaggle_ignores_optional_drive_flag(tmp_path: Path) -> None:
    result, warning = cloud_runtime.configure_storage(
        "kaggle", tmp_path / "kaggle-artifacts", use_google_drive=True
    )
    assert result == tmp_path / "kaggle-artifacts"
    assert warning is None


def test_preflight_subprocess_fails_if_gpu_is_missing() -> None:
    def fail(*args: object, **kwargs: object) -> SimpleNamespace:
        assert kwargs["check"] is False
        return SimpleNamespace(
            returncode=17,
            stdout=json.dumps(
                {"torch": "2.14.1+cu130", "cuda": None, "available": False, "gpu": None}
            ),
            stderr="",
        )

    with pytest.raises(cloud_runtime.CloudRuntimeError, match="does not expose CUDA"):
        cloud_runtime.verify_gpu_subprocess(runner=fail)


def test_subprocess_import_check_reports_failure() -> None:
    def fail(*args: object, **kwargs: object) -> SimpleNamespace:
        assert kwargs["check"] is False
        return SimpleNamespace(returncode=1, stdout="", stderr="ModuleNotFoundError: peft")

    with pytest.raises(cloud_runtime.CloudRuntimeError, match="ModuleNotFoundError: peft"):
        cloud_runtime.verify_subprocess_imports(runner=fail)


def test_dependency_repair_rejects_preimported_ml_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    with pytest.raises(cloud_runtime.CloudRuntimeError, match="Restart the notebook kernel"):
        cloud_runtime.install_cloud_dependencies(tmp_path, runner=lambda *args, **kwargs: None)


def test_install_constrains_native_pytorch_and_detects_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = Path.cwd()
    requirements_path = tmp_path / "requirements-cloud.txt"
    requirements_path.write_text("transformers>=4.49,<6\n", encoding="utf-8")
    before = {"torch": "2.14.1+cu130", "torchvision": "0.25.0", "torchaudio": "2.14.1"}
    after = {"torch": "2.14.1+cu130", "transformers": "5.24.0"}
    snapshots = iter([before, after])
    monkeypatch.setattr(cloud_runtime, "_distribution_versions", lambda: next(snapshots))
    calls: list[list[str]] = []

    def runner(command: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append(command)
        if "-c" in command:
            return SimpleNamespace(
                stdout=json.dumps(
                    {
                        "torch": "2.14.1+cu130",
                        "cuda": "13.0",
                        "gpu": "T4",
                        "torch_build": "native-build",
                        "torch_path": "/cloud/torch/__init__.py",
                        "available": True,
                    }
                ),
                returncode=0,
                stderr="",
            )
        if "install" in command:
            constraint = Path(command[command.index("--constraint") + 1])
            assert constraint.read_text(encoding="utf-8") == "torch==2.14.1+cu130\n"
        return SimpleNamespace(stdout="")

    result = cloud_runtime.install_cloud_dependencies(
        repository,
        requirements_path=requirements_path,
        python_executable="cloud-python",
        runner=runner,
        env={"PYTHONPATH": "cloud-src"},
    )
    assert result.torch_version == "2.14.1+cu130"
    assert result.cuda_version == "13.0"
    assert result.restart_required
    assert result.removed_optional_packages == ("torchvision", "torchaudio")
    assert "torch" not in result.changed_distributions
    assert any("uninstall" in command and "torchvision" in command for command in calls)
    install_command = next(command for command in calls if "install" in command)
    assert "--constraint" in install_command
    assert any(item.startswith("fastapi") for item in install_command)
    assert any(item.startswith("pydantic") for item in install_command)


def test_install_aborts_when_pip_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    requirements_path = tmp_path / "requirements-cloud.txt"
    requirements_path.write_text("transformers>=4.49,<6\n", encoding="utf-8")
    monkeypatch.setattr(cloud_runtime, "_distribution_versions", lambda: {"torch": "2.14.1+cu130"})
    calls = 0

    def runner(command: list[str], **kwargs: object) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        if "-c" in command:
            return SimpleNamespace(
                stdout=json.dumps(
                    {
                        "torch": "2.14.1+cu130",
                        "cuda": "13.0",
                        "gpu": "T4",
                        "torch_build": "native-build",
                        "torch_path": "/cloud/torch/__init__.py",
                        "available": True,
                    }
                ),
                returncode=0,
                stderr="",
            )
        if "install" in command:
            raise subprocess.CalledProcessError(1, command)
        return SimpleNamespace(stdout="")

    with pytest.raises(subprocess.CalledProcessError):
        cloud_runtime.install_cloud_dependencies(
            Path.cwd(), requirements_path=requirements_path, runner=runner
        )
    assert calls == 2


def test_run_cloud_command_requires_dataset_before_models(tmp_path: Path) -> None:
    with pytest.raises(cloud_runtime.CloudRuntimeError, match="Prepare and audit"):
        cloud_runtime.run_cloud_command(
            tmp_path, ["experiments.cloud_transformers", "--model", "distilbert"]
        )


def test_run_cloud_command_propagates_subprocess_failure(tmp_path: Path) -> None:
    manifest = tmp_path / "data/processed/classification-v3/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}", encoding="utf-8")

    def fail(*args: object, **kwargs: object) -> None:
        assert kwargs["check"] is True
        raise subprocess.CalledProcessError(1, [sys.executable, "-m"])

    with pytest.raises(subprocess.CalledProcessError):
        cloud_runtime.run_cloud_command(
            tmp_path,
            ["experiments.cloud_transformers", "--model", "distilbert"],
            runner=fail,
        )


def test_dataset_preparation_command_is_allowed_without_manifest(tmp_path: Path) -> None:
    called = False

    def succeed(*args: object, **kwargs: object) -> SimpleNamespace:
        nonlocal called
        called = True
        assert kwargs["check"] is True
        return SimpleNamespace(returncode=0)

    cloud_runtime.run_cloud_command(
        tmp_path, ["experiments.dataset_v3", "--download"], runner=succeed
    )
    assert called


def test_results_archive_excludes_weights_raw_data_cache_and_credentials(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    (root / "reports").mkdir(parents=True)
    (root / "checkpoints").mkdir()
    (root / "raw").mkdir()
    (root / "cache").mkdir()
    (root / "credentials").mkdir()
    (root / "reports" / "summary.json").write_text("{}", encoding="utf-8")
    (root / "reports" / "provider-debug.json").write_text(
        '{"api_key":"REDACTED"}', encoding="utf-8"
    )
    (root / "predictions.csv").write_text("id,label\n", encoding="utf-8")
    (root / "training.md").write_text("results", encoding="utf-8")
    (root / "checkpoints" / "model.safetensors").write_bytes(b"weights")
    (root / "raw" / "source.json").write_text("data", encoding="utf-8")
    (root / "credentials" / "provider.json").write_text("secret", encoding="utf-8")
    (root / "cache" / "embeddings.json").write_text("embedding", encoding="utf-8")
    (root / "api-token.json").write_text("secret", encoding="utf-8")
    (root / "api_key.json").write_text("secret", encoding="utf-8")
    (root / "distilbert-best-epoch-01").mkdir()
    (root / "distilbert-best-epoch-01" / "report.json").write_text("checkpoint", encoding="utf-8")
    (root / "opaque.bin").write_bytes(b"binary")
    archive_path, included = cloud_runtime.create_results_archive(root)
    assert set(included) == {"predictions.csv", "reports/summary.json", "training.md"}
    with ZipFile(archive_path) as archive:
        assert set(archive.namelist()) == set(included)


def test_notebook_setup_cell_order_and_cloud_guards() -> None:
    notebook = json.loads(
        Path("notebooks/CX004_cloud_transformers.ipynb").read_text(encoding="utf-8")
    )
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    first_two = ["".join(cell["source"]) for cell in code_cells[:2]]
    assert "CX004R SETUP 1" in first_two[0]
    assert "CX004R SETUP 2" in first_two[1]
    assert "install_cloud_dependencies" in first_two[0]
    assert "verify_cloud_stack" in first_two[1]
    assert "USE_GOOGLE_DRIVE = False" in first_two[0]
    all_code = "\n".join("".join(cell["source"]) for cell in code_cells)
    assert "google.colab.files.download" in all_code
    assert "files.download" in all_code
    assert "INFERX_REPO_REVISION" in all_code
    assert "torch.cuda.is_available()" in all_code
    assert '"git", "-C", str(REPO), "status", "--porcelain"' in all_code
    assert "reset --hard" not in all_code
    assert '"git", "pull"' not in all_code
    for source in map(lambda cell: "".join(cell["source"]), code_cells):
        assert not any(line.lstrip().startswith("!") for line in source.splitlines())


def test_all_notebook_python_cells_parse() -> None:
    notebook = json.loads(
        Path("notebooks/CX004_cloud_transformers.ipynb").read_text(encoding="utf-8")
    )
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"notebook-cell-{index}", "exec")
