import json
import tomllib
from pathlib import Path


def test_vercel_entrypoint_and_python_runtime_configuration() -> None:
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    deploy = json.loads(Path("vercel.json").read_text(encoding="utf-8"))

    assert project["tool"]["vercel"]["entrypoint"] == "src.inferx.api:app"
    assert project["project"]["requires-python"] == ">=3.12,<3.14"
    assert deploy["functions"]["src/inferx/api.py"]["excludeFiles"]
    assert deploy["$schema"] == "https://openapi.vercel.sh/vercel.json"


def test_vercel_bundle_stays_light_without_excluding_classifier_artifacts() -> None:
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    deploy = json.loads(Path("vercel.json").read_text(encoding="utf-8"))
    dependencies = project["project"]["dependencies"]
    excludes = deploy["functions"]["src/inferx/api.py"]["excludeFiles"]

    assert all(
        not any(heavy in dependency.lower() for heavy in ("torch", "transformers", "peft"))
        for dependency in dependencies
    )
    assert "experiments/**" in excludes
    assert "notebooks/**" in excludes
    assert "data/**" in excludes
    assert ".cache/**" in excludes
    assert "checkpoints/**" in excludes
    assert "artifacts/**" not in excludes


def test_local_environment_file_is_ignored_by_git() -> None:
    ignore_rules = Path(".gitignore").read_text(encoding="utf-8")
    assert ".env.local" in ignore_rules.splitlines()
