# VisionOps — Computer Vision MLOps Portfolio Project

**Status: initial implementation scaffold; local end-to-end execution and benchmark results are pending.**

VisionOps is a learning and portfolio project designed to demonstrate an end-to-end computer-vision workflow: dataset preparation and versioning, PyTorch model training, MLflow experiment tracking, FastAPI inference, Docker packaging, CI checks, Prometheus service metrics, and a basic input-statistics drift signal.

> **Important:** This repository does not include a trained model checkpoint, measured accuracy/latency claims, a cloud deployment, Kubernetes, RTSP ingestion, or a production-grade drift detector. Those items must be implemented and verified before being described as completed experience.

## Architecture

```text
CIFAR-10 (downloaded by torchvision)
        |
        v
Data preparation + DVC versioning
        |
        v
PyTorch ResNet18 training -----> MLflow runs / metrics / artifacts
        |                                  |
        +---------------- model checkpoint + metadata
                                           |
                                           v
                               FastAPI inference service
                                  |             |
                                  v             v
                               Docker       Prometheus
                                  |
                                  v
                          GitHub Actions CI
```

## Scope and implementation status

| Capability | Repository status | Notes |
|---|---|---|
| Python / PyTorch training code | Implemented in source | Training has not been run as part of this repository handoff |
| CIFAR-10 preparation | Implemented in source | Dataset downloads on first run |
| MLflow tracking integration | Implemented in source | Requires training run to create experiment records |
| DVC pipeline definition | Configured | Requires `dvc repro` and a configured remote for `dvc push` |
| FastAPI inference endpoints | Implemented in source | Requires a locally trained checkpoint and metadata |
| Docker packaging | Configured | Build/run should be verified on the target machine |
| GitHub Actions CI | Configured | Will execute after pushing to GitHub |
| Prometheus metrics | Implemented in source | Scrape target requires the Compose stack to be running |
| Basic brightness-shift signal | Implemented in source | Educational proxy, not validated production drift detection |
| Kubernetes / K3s / AWS / Triton / RTSP | Not implemented | Future extensions |

## Tech stack

- Python 3.11
- PyTorch and TorchVision
- CIFAR-10
- MLflow
- DVC
- FastAPI and Uvicorn
- Docker and Docker Compose
- Prometheus
- GitHub Actions
- pytest

## Repository layout

```text
visionops/
├── .github/workflows/ci.yml
├── artifacts/                  # trained artifacts are generated locally
├── data/                       # downloaded data is managed by DVC
├── monitoring/prometheus.yml
├── src/
│   ├── data/prepare.py
│   ├── training/train.py
│   └── api/main.py
├── tests/test_api.py
├── Dockerfile
├── requirements-api.txt
├── pyproject.toml
├── docker-compose.yml
├── dvc.yaml
├── params.yaml
├── requirements.txt
└── README.md
```

## Prerequisites

- Python 3.11
- Git
- Docker Desktop (for container steps)
- Internet access for the initial CIFAR-10 download and package installation
- Optional NVIDIA GPU; CPU training is supported but may be slower

## 1. Create an environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install a compatible PyTorch/TorchVision build using the official selector:
https://pytorch.org/get-started/locally/

Then install the project dependencies:

```bash
pip install -r requirements.txt
```

The CI workflow installs CPU PyTorch/TorchVision explicitly. For local GPU use, select the correct CUDA build from the official PyTorch installation page. The Docker image installs only the runtime dependencies from `requirements-api.txt` plus CPU PyTorch/TorchVision; MLflow and DVC remain development/pipeline dependencies in `requirements.txt`.

## 2. Prepare the dataset

```bash
python -m src.data.prepare
```

The script downloads CIFAR-10 into `data/raw/` and writes `data/manifest.json`. The dataset contains 50,000 training images and 10,000 test images across 10 classes. Review the dataset's original terms before any commercial or redistributed use.

## 3. Run the training pipeline

```bash
python -m src.training.train --config params.yaml
```

Default settings are intentionally modest for a first run: 2 epochs and a 12,000-image working subset split into 80% training and 20% validation. Edit `params.yaml` to run longer experiments. The training script:

- creates a ResNet18 classifier with a 10-class output layer;
- uses a deterministic train/validation split;
- logs parameters and epoch/test metrics to MLflow;
- saves the best validation checkpoint and model metadata under `artifacts/`.

Run MLflow UI in a second terminal:

```bash
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000.

## 4. Track data and pipeline with DVC

Initialize Git and DVC once:

```bash
git init
dvc init
```

Run the complete pipeline:

```bash
dvc repro
```

Configure a local remote for learning:

```bash
mkdir ../visionops-dvc-storage
dvc remote add -d localstorage ../visionops-dvc-storage
dvc push
```

The local remote is not a shared backup. For team use, configure an access-controlled remote object store (for example S3, Azure Blob Storage, or Google Cloud Storage). Do not commit credentials or access keys.

## 5. Start the inference API

After training has generated `artifacts/model.pth` and `artifacts/model_metadata.json`:

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs and test `POST /predict` with a JPG, PNG, or WEBP file.

Endpoints:

- `GET /health` — service and model-load state
- `POST /predict` — image classification and class probabilities
- `GET /metrics` — Prometheus metrics
- `GET /monitor/drift` — simple rolling image-brightness comparison

The model is trained on CIFAR-10 images, not on a custom CCTV dataset. Predictions on arbitrary operational-camera footage should not be interpreted as meaningful without retraining and domain-specific evaluation.

## 6. Run tests

```bash
python -m pytest -q
```

The tests cover basic API health, the expected no-checkpoint behavior, drift endpoint shape, and metrics exposition. They do not prove model accuracy or production readiness.

## 7. Build and run Docker

Train the model first, then:

```bash
docker build -t visionops-api .
docker run --rm -p 8000:8000 -v "${PWD}/artifacts:/app/artifacts:ro" visionops-api
```

On Windows PowerShell, `${PWD}` is supported in the command above. The container uses CPU PyTorch wheels for portability. GPU inference requires a compatible CUDA runtime and NVIDIA Container Toolkit configuration.

## 8. Run the local observability stack

After training the model:

```bash
docker compose up --build
```

- API docs: http://localhost:8000/docs
- MLflow UI: http://localhost:5000
- Prometheus: http://localhost:9090

Prometheus scrapes `api:8000/metrics`. In Prometheus, check **Status → Targets** and confirm the `visionops-api` target is `UP`.

Example PromQL:

```promql
rate(visionops_requests_total[1m])
```

```promql
histogram_quantile(0.95, sum(rate(visionops_inference_latency_seconds_bucket[5m])) by (le))
```

## 9. GitHub Actions

The workflow in `.github/workflows/ci.yml` runs tests and builds the Docker image on pushes and pull requests targeting `main`. It is a CI workflow; it does not publish an image or deploy to a cloud environment.

Create an empty GitHub repository, then run:

```bash
git add .
git commit -m "Add VisionOps computer vision MLOps project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/visionops.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username. After pushing, open the **Actions** tab and verify the workflow result.

## 10. Monitoring limitation

The `/monitor/drift` endpoint compares the mean brightness of a rolling window of incoming images against a training-data reference. This is a deliberately simple univariate demonstration. It is not a statistically validated drift detector and does not measure model accuracy. Production monitoring should include feature distributions, confidence, data quality, segment-level analysis, and delayed ground-truth evaluation. Do not trigger automatic retraining or model promotion from this signal alone.

## Roadmap

1. Execute and verify the complete local workflow.
2. Add stronger unit and integration tests, including image-upload tests with a trained model.
3. Add model registry and model-promotion/rollback workflow.
4. Add a validated drift evaluation approach and alerting.
5. Publish images to a container registry and implement controlled deployment.
6. Add Kubernetes/K3s deployment and resource requests/limits.
7. Add cloud infrastructure with Terraform or Ansible.
8. Evaluate NVIDIA Triton/TensorRT for optimized inference.
9. Add RTSP ingestion, frame sampling, and multi-stream load testing.

## Portfolio evidence checklist

Before describing the project as completed, capture and retain:

- [ ] MLflow runs with actual training parameters and metrics
- [ ] DVC pipeline execution and a successful `dvc push`
- [ ] Successful API prediction from a real image upload
- [ ] Passing local test suite
- [ ] Successful Docker build and container health check
- [ ] Prometheus target `UP` and observed inference metrics
- [ ] Successful GitHub Actions run
- [ ] Measured latency/throughput results with hardware and test conditions documented

## Responsible CV wording

While the project is still being implemented, list it as **In Progress** and describe it as a project under development. Once you have executed and verified the relevant parts, update the bullets to match exactly what you completed. Do not claim Kubernetes, cloud, Triton, RTSP, or production deployment until those extensions are implemented and tested.
