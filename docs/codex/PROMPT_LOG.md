# Prompt and workflow log

## CX-001 — initial project planning

- **Date:** 2026-12-02 (Asia/Calcutta project date context).
- **Prompt source:** participant's CX-001 pasted attachment. The public record omits its private local path.
- **Faithful task summary:** Participant instructed Codex to inspect environment and the existing repository without exposing secrets or initializing a second repository; create repository-level `AGENTS.md`; analyze the problem and competitive landscape using authoritative sources while separating facts from hypotheses; propose modular system architecture and failure scenarios; define reproducible experiments and metrics; create a prioritized 30-day roadmap; create a Codex evidence pack and record unavailable model metadata as pending; create README, `.gitignore`, optional `.env.example`, proposed directory structure and initial ADRs; inspect the full diff; do not push or commit before review; do not implement the full application, train models or install heavy ML dependencies in this session; stop after this planning session.
- **Workflow actually used:** inspected pasted request and workspace/repository; checked local runtime versions and tool availability; reviewed the existing nested repository and MIT license; searched primary-source docs/repositories for relevant systems; created planning/docs/evidence artifacts. No product code, dependency install, test, model training, commit or push.
- **Session metadata:** exact Codex model/reasoning effort unavailable; pending participant confirmation in `MODEL_USAGE.md`.

The exact prompt remains preserved in the user-provided attachment in the local Codex attachment area; the summary above is the repository-safe faithful copy and does not reproduce private app metadata.

## CX-002

The [participant's brief](prompts/CX-002.txt) preserves the supplied content with the private local path redacted. The workflow used nested repository navigation, the root instructions, multi-file implementation, local CLI dependency resolution, tests, a localhost API smoke check and an offline benchmark. See [the session record](sessions/CX-002.md) for actual commands and outcomes.

## CX-003

The participant instructed Codex to preserve the original rules and benchmark, train and compare a CPU model and a separately versioned heuristic on a new common holdout, guard against data leakage, document reproducibility, extend the API, run checks and record model metadata. The brief authorized lightweight dependencies and local work and reserved commits, pushes, heavy frameworks, large datasets and paid services for separate approval. See [CX-003](sessions/CX-003.md) for the workflow.

## CX-003B

The pasted brief requested publication of verified historical CX-003, dataset sourcing and reproducible preparation, statistical and calibration experiments, a human review export, opt-in API integration, transformer planning and evidence. It authorized small public downloads and CPU work. New CX-003B commits, heavy frameworks, GPU rental and transformer training were outside the approval. See [CX-003B](sessions/CX-003B.md).

## CX-004

The participant brief requested genuine transformer comparisons and requested approval before heavy dependencies/model downloads/commits. Mid-session the participant imposed a cloud-first constraint: do not use the laptop for heavy ML, datasets or training; use free Colab/Kaggle GPU if available; never use paid compute; add cloud-ready MiniLM, DistilBERT and LoRA training plus profiling/evaluation; retain a lightweight API with secure remote inference; update `AGENTS.md`; stop before ONNX/INT8. The participant subsequently approved CX-004 persistence to Colab Drive after interactive authorization or Kaggle saved notebook output, and approved commit/push after review. The current execution prepares infrastructure only and does not claim cloud training. See [CX-004](sessions/CX-004.md).

## CX-004R

The participant reported actual Colab failures caused by replacing native CUDA PyTorch, incompatible optional vision binaries, editable installation requiring `uv_build`, and mandatory Google Drive authentication. The brief requested a two-cell idempotent cloud bootstrap, compatibility and CUDA probes, safe Python/subprocess imports, optional storage with fallback, independent reproducible experiments and smoke checks, results-only evidence export, lightweight regression coverage, updated documentation/evidence, and approved isolated publication. It prohibited local heavy installs/downloads/training, paid compute, default classifier changes, fabricated cloud results, CX-005 changes and parent-repository modifications. See [CX-004R](sessions/CX-004R.md).
