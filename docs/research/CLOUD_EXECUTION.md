# CX-004 cloud execution and remote inference

## Participant laptop boundary

The laptop remains a lightweight development environment. Do not install the packages in `requirements-cloud.txt`, download model weights, run transformer profiling/training, or persist large caches/checkpoints locally. `experiments.cloud_transformers` checks for a Colab/Kaggle runtime and a CUDA GPU before model loading. Paid compute is prohibited without explicit approval.

## Run in Google Colab

Open [CX004_cloud_transformers.ipynb in Google Colab](https://colab.research.google.com/github/Aditya-96108/inferx/blob/main/notebooks/CX004_cloud_transformers.ipynb). In **Runtime → Change runtime type**, select a GPU accelerator, then run cells in order. The notebook checks the accelerator before installing cloud packages. Kaggle is an alternative: create a notebook from the repository file, enable its GPU accelerator, then follow the same cells.

The notebook performs a smoke test before full training; downloads the public pinned dataset and model revisions into the cloud runtime; runs frozen MiniLM, full DistilBERT weighted/unweighted and LoRA arms; writes predictions, model manifests, training curves and paired JSON/CSV/Markdown metrics to a cloud artifact directory. Colab mounts Google Drive only after the participant authorizes the notebook's Drive prompt, then checkpoints/reports persist under `MyDrive/InferX/CX-004`. Kaggle uses `/kaggle/working/inferx-cx004`; save a notebook version to persist outputs. Runtime caches remain in cloud storage. The result-only ZIP contains JSON, CSV and Markdown evidence without checkpoints, model weights, embedding caches or raw dataset files. Never download model weights to the laptop. If free GPU service is unavailable or the selected accelerator runs out of memory, the notebook reports the failure; do not switch to paid compute without approval. Colab/Codespaces are not provisioned by this repository. Codespaces is suitable for lightweight development/tests only. Hugging Face Spaces may host a later inference demo after separate review; no Space is created here.

## Reproduction and integrity

- Cloud package pins are in `requirements-cloud.txt`; the notebook records resolved package versions, Python, runtime GPU, Git revision, pinned model revisions, dataset manifest hash, seed, context preprocessing, sequence length, optimization settings and output checksums.
- Dataset download is pinned and size/checksum-validated by `experiments.dataset_v3`; source files remain in the cloud notebook runtime.
- Train/validation/test groups and IDs remain unchanged. Hyperparameters, early stopping, temperature and acceptance threshold use training/validation only. The test is reported once per chosen configuration and is not used to revise that configuration.
- The classification-v3 baseline and transformer models share the test file SHA-256 and row order. The comparison script fails closed on mismatch.
- Smoke training is an engineering check only. It verifies finite observed loss and changed trainable parameters on a tiny balanced train/validation subset without test scoring.
- Checkpoint recovery is per model run ID. Each completed epoch writes a safe-tensors checkpoint via staging and a completion state; `--resume` loads the last complete epoch's weights and restarts optimizer/scheduler state (weights-only warm restart). If a runtime stops mid-epoch, rerun the same command with `--resume`; the in-progress epoch is repeated. Resume validates the dataset manifest and run configuration. Preserve the same run ID and settings. DistilBERT and LoRA checkpoints are saved separately by best epoch.
- The participant approved cloud artifact persistence for this notebook. Colab Drive requires interactive authorization; Kaggle output persistence requires saving a notebook version. No artifact is uploaded to a public model hub or inference service. Keep only reviewable code, lightweight reports and manifests in GitHub.
- ONNX export and INT8 quantization are deferred to CX-005. The notebook describes the parity and measurement protocol without executing it.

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
