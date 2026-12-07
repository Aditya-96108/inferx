# CX-004 cloud execution and remote inference

## Participant laptop boundary

The laptop remains a lightweight development environment. Do not install the packages in `requirements-cloud.txt`, download model weights or datasets, run transformer profiling/training, or persist large caches/checkpoints locally. `experiments.cloud_transformers` checks for a Colab/Kaggle runtime and CUDA before model loading. Paid compute is prohibited without explicit approval.

## Run in Google Colab

Open the [repaired notebook pinned to CX-004R implementation commit `383d46f`](https://colab.research.google.com/github/Aditya-96108/inferx/blob/383d46f4521bd3ed7fb3766c6342b92fac084786/notebooks/CX004_cloud_transformers.ipynb) in Colab, select a GPU under **Runtime → Change runtime type**, and run the first two setup cells. The first cell supports `INFERX_REPO_REVISION`; set it to `383d46f4521bd3ed7fb3766c6342b92fac084786` to reproduce the exact linked source revision. Kaggle is an alternative: open the repository notebook, enable GPU, set the same revision, and run those two cells first. The environment manifest records the exact resolved SHA. Setup safely reuses only a clean checkout from the expected public repository and refuses to overwrite changes.

The notebook preserves the cloud provider's native CUDA PyTorch build: `requirements-cloud.txt` does not pin Torch, and the bootstrap constrains pip to the installed Torch version while checking version, CUDA build, Git build ID and module path before/after installation. It removes installed `torchvision`/`torchaudio` packages, which these text-only experiments do not use, and lets the dependency resolver reject incompatible Transformers, Sentence Transformers, PEFT, Accelerate, Hub or Safetensors combinations. Required lightweight InferX runtime dependencies are read from `pyproject.toml`; the notebook does not perform an editable install or require `uv_build`. Python 3.12/3.13 and concrete experiment APIs are checked before dataset preparation. If any package changes, setup explicitly requires a runtime restart and is safe to rerun.

The setup records actual resolved package versions, Python, CUDA/GPU, provider, repository SHA and cloud paths in `cx004-environment-manifest.json`. It verifies imports both in the notebook kernel and a Python subprocess, and runs a CUDA tensor operation. Hugging Face, Transformers, Sentence Transformers and Torch cache paths are set before any model is imported/downloaded.

Default artifact/cache paths are `/content/inferx-artifacts/CX-004` and `/content/inferx-cache` in Colab, and `/kaggle/working/inferx-cx004` and `/kaggle/working/inferx-cache` in Kaggle. Google Drive is disabled by default and is never required. If you explicitly set `USE_GOOGLE_DRIVE = True`, a guarded mount failure falls back to temporary Colab storage. Temporary storage can be deleted when a runtime expires; checkpoint recovery is possible only while the checkpoint remains available. Kaggle outputs persist when you save a notebook version. Runtime caches and weights remain in cloud storage. The results-only ZIP contains small JSON/CSV/Markdown evidence and excludes weights, checkpoints, LoRA adapters, raw datasets, embedding caches, credentials, model config/tokenizer files and large files. A separate Colab download cell is opt-in and off by default.

Before full experiments, run a 16-example DistilBERT smoke that checks finite loss, a backward step, changed parameters and safe-tensor checkpoint reading; a separate LoRA smoke checks target modules and adapter serialization. Then run the independent frozen MiniLM, weighted/unweighted DistilBERT, LoRA and paired comparison cells. Each command uses `subprocess.run(check=True)` and fails its cell on error. If free GPU service is unavailable or the selected accelerator runs out of memory, use a new run ID with batch size 4 and preserve any existing checkpoints. Do not switch to paid compute without approval. Colab/Codespaces are not provisioned by this repository. Codespaces is suitable for lightweight development/tests only. Hugging Face Spaces may host a later inference demo after separate review; no Space is created here.

## Reproduction and integrity

- Cloud dependency compatibility ranges are in `requirements-cloud.txt`; the environment manifest records every installed package version, Python, runtime GPU, Git revision and CUDA build. Experiment reports record pinned model revisions, dataset manifest hash, seed, context preprocessing, sequence length, optimization settings and output checksums.
- Dataset download is pinned and size/checksum-validated by `experiments.dataset_v3`; source files remain in the cloud notebook runtime.
- Train/validation/test groups and IDs remain unchanged. Hyperparameters, early stopping, temperature and acceptance threshold use training/validation only. The test is reported once per chosen configuration and is not used to revise that configuration.
- The classification-v3 baseline and transformer models share the test file SHA-256 and row order. The comparison script fails closed on mismatch.
- Smoke training is an engineering check only. The 16-example smoke checks finite loss, completed backward propagation, changed trainable parameters and safe-tensor checkpoint readback on a tiny balanced train/validation subset without test scoring. A separate LoRA smoke checks the DistilBERT `q_lin`/`v_lin` target modules and adapter checkpoint.
- Checkpoint recovery is per model run ID. Each completed epoch writes a safe-tensors checkpoint via staging and a completion state; `--resume` loads the last complete epoch's weights and restarts optimizer/scheduler state (weights-only warm restart). If a runtime stops mid-epoch, rerun the same command with `--resume`; the in-progress epoch is repeated. Resume validates the dataset manifest and run configuration. Preserve the same run ID and settings. DistilBERT and LoRA checkpoints are saved separately by best epoch.
- Google Drive persistence is optional and off by default; it requires interactive authorization. Default Colab/Kaggle output paths are temporary cloud storage, and Kaggle persistence requires saving a notebook version. No artifact is uploaded to a public model hub or inference service. Keep only reviewable code, lightweight reports and manifests in GitHub.
- ONNX export and INT8 quantization are deferred to a separately approved phase. The notebook describes the future parity and measurement protocol without executing it.

### Upstream compatibility references

Consulted 2026-12-07: [Transformers installation guidance](https://huggingface.co/docs/transformers/main/installation), [Sentence Transformers installation guidance](https://sbert.net/docs/installation.html), [SentenceTransformer revision API](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html), and [PEFT installation guidance](https://huggingface.co/docs/peft/install). Their general version recommendations inform the cloud dependency ranges; the notebook's import/API checks and DistilBERT/LoRA smoke cells remain necessary for the particular provider runtime.

## Hosted classifier configuration

The optional adapter consumes a remote InferX `POST /v1/classify` response using the existing `Classification` schema. Configure it at service deployment:

```powershell
$env:INFERX_CLASSIFIER = "remote-transformer-v1"
$env:INFERX_REMOTE_URL = "https://classifier.example/v1/classify"
$env:INFERX_REMOTE_API_KEY = "<secret from deployment secret manager>"
$env:INFERX_REMOTE_MODEL_VERSION = "distilbert-v1"
$env:INFERX_REMOTE_TIMEOUT_SECONDS = "2"
$env:INFERX_REMOTE_FALLBACK = "rules-v1"
```

The credential must be injected by the deployment's secret store; never paste a real key into a notebook, shell history, GitHub, or source file. Remote URLs require HTTPS and cannot carry URL-embedded credentials or query tokens. The bearer credential is sent only in the authorization header; redirects are rejected so it cannot be forwarded to another host. Default fallback is the local rules classifier. Set `INFERX_REMOTE_FALLBACK=error` to surface service failures instead. `GET /v1/model` reports configured ID and `execution: remote`; each classification reports its actual `classifier_id`. `/ready` verifies the local app/registry but deliberately does not make an upstream request, so remote health needs deployment-level monitoring.

This repository does not deploy a transformer service. Endpoint trust, privacy/retention terms, authentication, network controls, rate limits, service-level objectives, model artifact integrity and costs remain deployment responsibilities.
