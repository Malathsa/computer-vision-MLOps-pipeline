from fastapi.testclient import TestClient
import src.api.main as api_module
from src.api.main import app

client = TestClient(app)

def test_health_endpoint_shape():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert "status" in body
    assert "model_loaded" in body

def test_prediction_returns_service_unavailable_without_model(monkeypatch):
    monkeypatch.setattr(api_module, "model", None)
    response = client.post(
        "/predict",
        files={"file": ("sample.png", b"not-a-real-image", "image/png")},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "Model not loaded. Train the model first."

def test_drift_endpoint_shape():
    response = client.get("/monitor/drift")
    assert response.status_code == 200
    assert response.json()["status"] in {"insufficient_data", "normal", "warning"}

def test_metrics_endpoint():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "visionops_requests_total" in response.text
