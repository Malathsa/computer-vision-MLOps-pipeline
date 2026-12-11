from collections import deque
from contextlib import asynccontextmanager
from io import BytesIO
import json
import time
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response
from torchvision import models, transforms
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = ROOT / "artifacts"
CHECKPOINT = ARTIFACT_DIR / "model.pth"
METADATA = ARTIFACT_DIR / "model_metadata.json"

REQUESTS = Counter("visionops_requests_total", "Total HTTP requests", ["endpoint", "method"])
PREDICTIONS = Counter("visionops_predictions_total", "Successful predictions", ["class_name"])
ERRORS = Counter("visionops_prediction_errors_total", "Prediction errors")
LATENCY = Histogram("visionops_inference_latency_seconds", "Inference latency in seconds",
                    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5))
brightness_window = deque(maxlen=200)
window_lock = Lock()

model = None
metadata = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
preprocess = None

@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()
    yield

app = FastAPI(title="VisionOps Inference API", version="1.0.0", lifespan=lifespan)

def load_artifacts():
    global model, metadata, preprocess
    if not CHECKPOINT.exists() or not METADATA.exists():
        return
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(metadata["classes"]))
    state = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    preprocess = transforms.Compose([
        transforms.Resize((metadata["image_size"], metadata["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(tuple(metadata["mean"]), tuple(metadata["std"])),
    ])

@app.get("/health")
def health():
    REQUESTS.labels("/health", "GET").inc()
    return {"status": "ready" if model is not None else "model_not_loaded",
            "model_loaded": model is not None, "device": str(device)}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    REQUESTS.labels("/predict", "POST").inc()
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the model first.")
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Upload a JPG, PNG, or WEBP image.")
    start = time.perf_counter()
    try:
        content = await file.read(8 * 1024 * 1024 + 1)
        if len(content) > 8 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Image exceeds 8 MB limit.")
        image = Image.open(BytesIO(content)).convert("RGB")
        tensor = preprocess(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
        index = int(np.argmax(probabilities))
        class_name = metadata["classes"][index]
        brightness = float(np.asarray(image.resize((64, 64)), dtype=np.float32).mean() / 255.0)
        with window_lock:
            brightness_window.append(brightness)
        PREDICTIONS.labels(class_name).inc()
        LATENCY.observe(time.perf_counter() - start)
        return {
            "predicted_class": class_name,
            "confidence": round(float(probabilities[index]), 4),
            "probabilities": {
                name: round(float(probabilities[i]), 4)
                for i, name in enumerate(metadata["classes"])
            },
            "inference_latency_ms": round((time.perf_counter() - start) * 1000, 2),
        }
    except HTTPException:
        ERRORS.inc()
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        ERRORS.inc()
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc
    except Exception as exc:
        ERRORS.inc()
        raise HTTPException(status_code=500, detail="Inference failed.") from exc

@app.get("/monitor/drift")
def drift_status():
    REQUESTS.labels("/monitor/drift", "GET").inc()
    with window_lock:
        values = list(brightness_window)
    if not values:
        return {"status": "insufficient_data", "samples": 0}
    current_mean = float(np.mean(values))
    reference = float(metadata.get("reference_brightness", 0.45)) if metadata else 0.45
    difference = abs(current_mean - reference)
    threshold = 0.15
    return {
        "status": "warning" if difference > threshold else "normal",
        "samples": len(values),
        "current_mean_brightness": round(current_mean, 4),
        "reference_mean_brightness": reference,
        "absolute_difference": round(difference, 4),
        "threshold": threshold,
        "note": "Educational univariate signal; not a validated production drift detector."
    }

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
