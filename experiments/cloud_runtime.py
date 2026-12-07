"""Cloud notebook bootstrap and evidence-export helpers.

This module uses only the Python standard library so it can prepare a hosted
runtime before importing the cloud ML stack. It is not a local training API.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from zipfile import ZIP_DEFLATED, ZipFile

REPOSITORY_URL = "https://github.com/Aditya-96108/inferx.git"
OPTIONAL_TORCH_AUDIO = ("torchvision", "torchaudio")
HEAVY_MODULES = (
    "torch",
    "torchvision",
    "torchaudio",
    "transformers",
    "sentence_transformers",
    "peft",
    "accelerate",
)
PACKAGE_NAME = re.compile(r"^([A-Za-z0-9_.-]+)(?:\[[^]]+\])?(?:\s|[<>=!~;]|$)")
EXCLUDED_PATH_PARTS = {
    ".cache",
    "cache",
    "checkpoint",
    "checkpoints",
    "weights",
    "adapter",
    "adapters",
    "credentials",
    "secrets",
    "tokens",
    "raw",
}
EXCLUDED_NAME_PARTS = ("credential", "secret", "token", "api-key", "api_key", "apikey")
ALLOWED_EVIDENCE_SUFFIXES = {".json", ".csv", ".md"}
MAX_EVIDENCE_FILE_BYTES = 25 * 1024 * 1024
MODEL_METADATA_FILES = {
    "adapter_config.json",
    "config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "trainer_state.json",
}
SENSITIVE_JSON_KEYS = {
    "api_key",
    "apikey",
    "access_token",
    "refresh_token",
    "authorization",
    "client_secret",
    "password",
    "secret",
    "token",
    "credential",
}
SENSITIVE_TEXT = re.compile(
    r"(?i)(?:api[_-]?key|access[_-]?token|refresh[_-]?token|authorization|client[_-]?secret|password)\s*[:=]\s*['\"]?(?:bearer\s+)?[A-Za-z0-9_./+=-]{16,}"
)


class RuntimeRestartRequired(RuntimeError):
    """Raised after pip changes the active runtime's installed distributions."""


class CloudRuntimeError(RuntimeError):
    """Raised when the hosted runtime fails a required preflight."""


@dataclass(frozen=True, slots=True)
class RuntimePaths:
    provider: str
    repository: Path
    artifacts: Path
    cache: Path


@dataclass(frozen=True, slots=True)
class InstallResult:
    torch_version: str
    cuda_version: str
    changed_distributions: tuple[str, ...]
    removed_optional_packages: tuple[str, ...]

    @property
    def restart_required(self) -> bool:
        return bool(self.changed_distributions or self.removed_optional_packages)


def detect_provider(environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    if env.get("COLAB_RELEASE_TAG"):
        return "colab"
    if env.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    raise CloudRuntimeError("Cloud-only workflow: run in Google Colab or Kaggle.")


def default_paths(provider: str) -> RuntimePaths:
    if provider == "colab":
        return RuntimePaths(
            provider,
            Path("/content/inferx"),
            Path("/content/inferx-artifacts/CX-004"),
            Path("/content/inferx-cache"),
        )
    if provider == "kaggle":
        return RuntimePaths(
            provider,
            Path("/kaggle/working/inferx"),
            Path("/kaggle/working/inferx-cx004"),
            Path("/kaggle/working/inferx-cache"),
        )
    raise CloudRuntimeError(f"Unsupported cloud provider: {provider}")


def repository_status(repository: Path, runner: Callable[..., Any] = subprocess.run) -> str:
    result = runner(
        ["git", "-C", str(repository), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    )
    return cast(str, result.stdout).strip()


def prepare_repository(
    repository: Path,
    revision: str,
    *,
    runner: Callable[..., Any] = subprocess.run,
) -> str:
    """Clone or safely update the public repo without overwriting local edits."""
    target = repository.expanduser().resolve()
    if target.exists() and not (target / ".git").exists():
        if any(target.iterdir()):
            raise CloudRuntimeError(
                f"Repository target is non-empty and has no .git directory: {target}"
            )
    if (target / ".git").exists():
        origin_result = runner(
            ["git", "-C", str(target), "remote", "get-url", "origin"],
            check=True,
            capture_output=True,
            text=True,
        )
        origin = cast(str, origin_result.stdout).strip()
        if origin.rstrip("/") != REPOSITORY_URL.rstrip("/"):
            raise CloudRuntimeError(
                f"Refusing to reuse repository with unexpected origin: {origin}"
            )
        dirty = repository_status(target, runner)
        if dirty:
            raise CloudRuntimeError(
                "The existing cloud checkout has uncommitted changes. Preserve them and use a "
                "different INFERX_REPO_DIR before cloning another copy."
            )
        runner(["git", "-C", str(target), "fetch", "--no-tags", "origin", revision], check=True)
        runner(["git", "-C", str(target), "checkout", "--detach", "FETCH_HEAD"], check=True)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        runner(["git", "clone", "--no-checkout", REPOSITORY_URL, str(target)], check=True)
        runner(["git", "-C", str(target), "fetch", "--no-tags", "origin", revision], check=True)
        runner(["git", "-C", str(target), "checkout", "--detach", "FETCH_HEAD"], check=True)
    sha_result = runner(
        ["git", "-C", str(target), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    sha = cast(str, sha_result.stdout).strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise CloudRuntimeError("git returned an invalid repository revision")
    return sha


def configure_import_paths(
    repository: Path,
    *,
    environ: dict[str, str] | None = None,
    python_path: list[str] | None = None,
) -> tuple[Path, Path]:
    env = os.environ if environ is None else environ
    active_path = sys.path if python_path is None else python_path
    root = repository.resolve()
    src = root / "src"
    if not root.is_dir() or not src.is_dir():
        raise CloudRuntimeError(f"Expected repository root and src directory: {root}")
    ordered = [str(src), str(root)]
    previous = [entry for entry in env.get("PYTHONPATH", "").split(os.pathsep) if entry]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([*ordered, *previous]))
    for entry in reversed(ordered):
        if entry in active_path:
            active_path.remove(entry)
        active_path.insert(0, entry)
    return root, src


def configure_cache(cache: Path, *, environ: dict[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    cache = cache.expanduser().resolve()
    paths = {
        "HF_HOME": cache / "huggingface",
        "HF_HUB_CACHE": cache / "huggingface" / "hub",
        "HF_DATASETS_CACHE": cache / "huggingface" / "datasets",
        "TRANSFORMERS_CACHE": cache / "huggingface" / "transformers",
        "SENTENCE_TRANSFORMERS_HOME": cache / "sentence-transformers",
        "TORCH_HOME": cache / "torch",
    }
    for name, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    return cache


def configure_storage(
    provider: str,
    default_artifacts: Path,
    *,
    use_google_drive: bool = False,
    drive_mount: Callable[[], None] | None = None,
) -> tuple[Path, str | None]:
    """Use Drive only when explicitly enabled; otherwise keep artifacts temporary."""
    result = default_artifacts
    warning = None
    if use_google_drive and provider == "colab":
        drive_root = Path("/content/drive/MyDrive/InferX/CX-004")
        if Path("/content/drive/MyDrive").is_dir():
            result = drive_root
        else:
            try:
                if drive_mount is None:
                    drive = importlib.import_module("google.colab.drive")
                    drive.mount("/content/drive")
                else:
                    drive_mount()
                if not Path("/content/drive/MyDrive").is_dir() and drive_mount is None:
                    raise CloudRuntimeError("Google Drive did not expose its MyDrive directory.")
                result = drive_root
            except Exception as exc:  # noqa: BLE001 - auth failures must fall back safely.
                warning = f"Google Drive mount failed ({type(exc).__name__}); using temporary cloud storage."
    result.mkdir(parents=True, exist_ok=True)
    return result, warning


def _torch_preflight_code() -> str:
    return (
        "import json, torch; "
        "ok=torch.cuda.is_available(); "
        "print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,"
        "'torch_build':torch.version.git_version,'torch_path':torch.__file__,"
        "'available':ok,'gpu':torch.cuda.get_device_name(0) if ok else None})); "
        "raise SystemExit(0 if ok else 17)"
    )


def verify_gpu_subprocess(
    *,
    python_executable: str = sys.executable,
    runner: Callable[..., Any] = subprocess.run,
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    result = runner(
        [python_executable, "-c", _torch_preflight_code()],
        check=False,
        capture_output=True,
        text=True,
        env=None if env is None else dict(env),
    )
    try:
        details = json.loads(result.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError) as exc:
        error = cast(str, result.stderr).strip()
        raise CloudRuntimeError(
            f"GPU preflight failed: {error or 'no valid status was returned'}"
        ) from exc
    if result.returncode != 0 or not details.get("available") or not details.get("cuda"):
        raise CloudRuntimeError("The runtime's native PyTorch build does not expose CUDA.")
    return {
        name: str(details[name]) for name in ("torch", "cuda", "gpu", "torch_build", "torch_path")
    }


def _project_dependencies(repository: Path) -> list[str]:
    import tomllib

    data = tomllib.loads((repository / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = data.get("project", {}).get("dependencies", [])
    if not isinstance(dependencies, list) or not all(
        isinstance(item, str) for item in dependencies
    ):
        raise CloudRuntimeError("pyproject.toml project.dependencies must be a string list")
    return dependencies


def _cloud_requirements(path: Path) -> list[str]:
    requirements = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    for requirement in requirements:
        match = PACKAGE_NAME.match(requirement)
        if not match:
            raise CloudRuntimeError(f"Unsupported cloud requirement line: {requirement!r}")
        name = re.sub(r"[-_.]+", "-", match.group(1)).lower()
        if name in {"torch", "torchvision", "torchaudio"}:
            raise CloudRuntimeError(
                f"Cloud requirements must not install native torch packages: {name}"
            )
    return requirements


def _distribution_versions() -> dict[str, str]:
    return {
        re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower(): dist.version
        for dist in importlib.metadata.distributions()
        if dist.metadata.get("Name")
    }


def installed_distributions() -> dict[str, str]:
    """Return all normalized installed distribution names and exact versions."""
    return dict(sorted(_distribution_versions().items()))


def install_cloud_dependencies(
    repository: Path,
    *,
    requirements_path: Path | None = None,
    python_executable: str = sys.executable,
    runner: Callable[..., Any] = subprocess.run,
    env: Mapping[str, str] | None = None,
) -> InstallResult:
    """Install cloud/user dependencies while constraining torch to its native build."""
    loaded_modules = [name for name in HEAVY_MODULES if name in sys.modules]
    if loaded_modules:
        raise CloudRuntimeError(
            "Restart the notebook kernel before dependency repair; already imported: "
            + ", ".join(loaded_modules)
        )
    before_gpu = verify_gpu_subprocess(python_executable=python_executable, runner=runner, env=env)
    requirements_path = requirements_path or repository / "requirements-cloud.txt"
    _cloud_requirements(requirements_path)
    project_dependencies = _project_dependencies(repository)
    before = _distribution_versions()
    if before.get("torch") != before_gpu["torch"]:
        raise CloudRuntimeError("Native PyTorch metadata does not match the CUDA preflight build.")
    removed = tuple(name for name in OPTIONAL_TORCH_AUDIO if name in before)
    if removed:
        runner(
            [python_executable, "-m", "pip", "uninstall", "--yes", *removed],
            check=True,
            env=None if env is None else dict(env),
        )
    with tempfile.TemporaryDirectory(prefix="inferx-torch-constraint-") as temp_dir:
        constraint_file = Path(temp_dir) / "native-torch.txt"
        constraint_file.write_text(f"torch=={before_gpu['torch']}\n", encoding="utf-8")
        runner(
            [
                python_executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-input",
                "--constraint",
                str(constraint_file),
                "-r",
                str(requirements_path),
                *project_dependencies,
            ],
            check=True,
            cwd=str(repository),
            env=None if env is None else dict(env),
        )
        runner(
            [python_executable, "-m", "pip", "check"],
            check=True,
            env=None if env is None else dict(env),
        )
    after_gpu = verify_gpu_subprocess(python_executable=python_executable, runner=runner, env=env)
    if any(
        after_gpu[name] != before_gpu[name]
        for name in ("torch", "cuda", "torch_build", "torch_path")
    ):
        raise CloudRuntimeError("Dependency installation changed the native PyTorch/CUDA build.")
    after = _distribution_versions()
    changed = tuple(
        sorted(
            name
            for name in set(before) | set(after)
            if before.get(name) != after.get(name) and name not in removed
        )
    )
    return InstallResult(
        torch_version=after_gpu["torch"],
        cuda_version=after_gpu["cuda"],
        changed_distributions=changed,
        removed_optional_packages=removed,
    )


def package_versions(names: Sequence[str]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise CloudRuntimeError(f"Required package is missing: {name}") from exc
    return versions


def verify_cloud_stack() -> dict[str, str]:
    """Import and probe the experiment APIs after the dependency cell has run."""
    import_module = importlib.import_module
    numpy = import_module("numpy")
    import_module("huggingface_hub")
    peft = import_module("peft")
    safetensors = import_module("safetensors")
    sentence_transformers = import_module("sentence_transformers")
    sklearn = import_module("sklearn")
    torch = import_module("torch")
    transformers = import_module("transformers")
    import_module("inferx")
    SpecifierSet = import_module("packaging.specifiers").SpecifierSet
    Version = import_module("packaging.version").Version
    LoraConfig = peft.LoraConfig
    PeftModel = peft.PeftModel
    get_peft_model = peft.get_peft_model
    safe_torch = import_module("safetensors.torch")
    load_file = safe_torch.load_file
    save_file = safe_torch.save_file
    SentenceTransformer = sentence_transformers.SentenceTransformer
    AutoModelForSequenceClassification = transformers.AutoModelForSequenceClassification
    AutoTokenizer = transformers.AutoTokenizer
    get_linear_schedule_with_warmup = transformers.get_linear_schedule_with_warmup

    packages = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "sentence-transformers": sentence_transformers.__version__,
        "peft": peft.__version__,
        "accelerate": importlib.metadata.version("accelerate"),
        "huggingface-hub": importlib.metadata.version("huggingface-hub"),
        "safetensors": safetensors.__version__,
        "scikit-learn": sklearn.__version__,
        "numpy": numpy.__version__,
    }
    supported = {
        "torch": ">=2.6,<3",
        "transformers": ">=4.49,<6",
        "sentence-transformers": ">=3.4,<7",
        "peft": ">=0.14,<1",
        "accelerate": ">=1.4,<2",
        "huggingface-hub": ">=0.28,<2",
        "safetensors": ">=0.5.3,<1",
        "scikit-learn": ">=1.6,<2",
        "numpy": ">=2.2,<3",
    }
    for name, specifier in supported.items():
        if Version(packages[name].split("+")[0]) not in SpecifierSet(specifier):
            raise CloudRuntimeError(
                f"Unsupported {name} version {packages[name]}; expected {specifier}."
            )
    if Version(platform.python_version()) not in SpecifierSet(">=3.12,<3.14"):
        raise CloudRuntimeError("Use Python 3.12 or 3.13 in the hosted runtime.")
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise CloudRuntimeError("CUDA is unavailable after dependency installation.")
    for optional_name in OPTIONAL_TORCH_AUDIO:
        try:
            importlib.metadata.version(optional_name)
        except importlib.metadata.PackageNotFoundError:
            continue
        raise CloudRuntimeError(
            f"Optional text-unneeded {optional_name} remains installed; restart and repair the runtime."
        )
    inspect = import_module("inspect")
    if "revision" not in inspect.signature(SentenceTransformer).parameters:
        raise CloudRuntimeError("SentenceTransformer lacks the pinned-revision constructor API.")
    required_symbols = (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
        LoraConfig,
        PeftModel,
        get_peft_model,
        load_file,
        save_file,
    )
    if any(symbol is None for symbol in required_symbols):
        raise CloudRuntimeError("A required Transformers/PEFT/Safetensors training API is missing.")
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    del scaler
    tensor = torch.tensor([1.0], device="cuda")
    if not bool(torch.isfinite(tensor).all().item()):
        raise CloudRuntimeError("CUDA tensor operation returned a non-finite result.")
    return packages | {"cuda": str(torch.version.cuda), "gpu": torch.cuda.get_device_name(0)}


def verify_subprocess_imports(
    *,
    python_executable: str = sys.executable,
    runner: Callable[..., Any] = subprocess.run,
    env: Mapping[str, str] | None = None,
) -> str:
    code = (
        "import inferx, torch, transformers, peft, sentence_transformers, sklearn, safetensors, huggingface_hub; "
        "assert torch.cuda.is_available(); "
        "x=torch.ones(2,device='cuda'); assert bool(torch.isfinite(x).all().item()); "
        "print('imports and CUDA tensor passed')"
    )
    result = runner(
        [python_executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env=None if env is None else dict(env),
    )
    if result.returncode != 0:
        error = cast(str, result.stderr).strip()
        raise CloudRuntimeError(
            f"Notebook subprocess ML import/CUDA check failed: {error or 'non-zero exit'}"
        )
    return cast(str, result.stdout).strip()


def write_environment_manifest(
    destination: Path,
    *,
    provider: str,
    revision: str,
    packages: Mapping[str, str],
    gpu: str,
    cuda: str,
) -> Path:
    manifest = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "provider": provider,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "repository_revision": revision,
        "gpu": gpu,
        "cuda": cuda,
        "packages": dict(sorted(packages.items())),
        "artifact_policy": "results only in export; weights and caches remain cloud side",
    }
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "cx004-environment-manifest.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _contains_sensitive_json(value: Any) -> bool:
    if isinstance(value, dict):
        for key, nested in value.items():
            normalized = re.sub(r"[-\s]+", "_", str(key)).lower()
            if normalized in SENSITIVE_JSON_KEYS or _contains_sensitive_json(nested):
                return True
    if isinstance(value, list):
        return any(_contains_sensitive_json(item) for item in value)
    return False


def _contains_sensitive_content(path: Path) -> bool:
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return True
    if path.suffix.lower() == ".json":
        try:
            if _contains_sensitive_json(json.loads(content)):
                return True
        except json.JSONDecodeError:
            return True
    if path.suffix.lower() == ".csv":
        header = content.partition("\n")[0].lower()
        columns = {
            re.sub(r"[-\s]+", "_", name.strip(" \t\"'")).lower() for name in header.split(",")
        }
        if columns & SENSITIVE_JSON_KEYS:
            return True
    return bool(SENSITIVE_TEXT.search(content))


def create_results_archive(
    artifact_root: Path, destination: Path | None = None
) -> tuple[Path, list[str]]:
    """Package only lightweight, approved evidence formats, excluding private artifacts."""
    root = artifact_root.resolve()
    archive_path = (destination or root / "cx004-results-only.zip").resolve()
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    included: list[str] = []
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.is_symlink() or path.resolve() == archive_path:
                continue
            relative = path.relative_to(root)
            parts = {part.lower() for part in relative.parts}
            name = path.name.lower()
            if (
                parts & EXCLUDED_PATH_PARTS
                or any(
                    blocked in part
                    for part in parts
                    for blocked in ("cache", "checkpoint", "weight", "adapter")
                )
                or any(token in name for token in EXCLUDED_NAME_PARTS)
            ):
                continue
            if (
                path.suffix.lower() not in ALLOWED_EVIDENCE_SUFFIXES
                or path.name.lower() in MODEL_METADATA_FILES
                or path.stat().st_size > MAX_EVIDENCE_FILE_BYTES
                or _contains_sensitive_content(path)
                or any(
                    part.endswith(("-latest", "-latest-backup", "-latest-staging", "-best-staging"))
                    or "-best-epoch-" in part
                    for part in parts
                )
            ):
                continue
            archive.write(path, relative.as_posix())
            included.append(relative.as_posix())
    return archive_path, included


def run_cloud_command(
    repository: Path,
    arguments: Sequence[str],
    *,
    runner: Callable[..., Any] = subprocess.run,
    env: Mapping[str, str] | None = None,
) -> Any:
    """Execute one cloud experiment CLI and fail the current cell on any error."""
    allowed_modules = {
        "experiments.dataset_v3",
        "experiments.statistical_v3",
        "experiments.cloud_transformers",
        "experiments.compare_cloud_transformers",
    }
    if not arguments or arguments[0] not in allowed_modules:
        raise CloudRuntimeError("Only an explicit experiments.* module may be run here.")
    manifest_path = repository / "data/processed/classification-v3/manifest.json"
    if arguments[0] != "experiments.dataset_v3" and not manifest_path.is_file():
        raise CloudRuntimeError("Prepare and audit the classification-v3 dataset before this run.")
    return runner(
        [sys.executable, "-m", *arguments],
        cwd=str(repository),
        env=None if env is None else dict(env),
        check=True,
    )
