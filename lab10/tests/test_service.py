import json

from fastapi.testclient import TestClient
import numpy as np
import pytest
import torch

from app import HIGH, LOW, create_app, normalize_uint8
from dataset import test_subset as fixed_subset


def image(value):
    return [[value] * 28 for _ in range(28)]


@pytest.fixture
def client(tmp_path):
    log = tmp_path / "requests.jsonl"
    with TestClient(create_app(log_path=log)) as client:
        yield client, log


def test_normalization():
    actual = normalize_uint8([0, 128, 255])
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, [LOW, (128 / 255 - .286) / .353, HIGH], rtol=1e-6)


def test_health_and_prediction_are_logged(client):
    api, log = client
    assert api.get("/health").json() == {"status": "ok"}
    response = api.post("/predict", json={"pixels": image(0.0)})
    assert response.status_code == 200
    p = response.json()["probabilities"]
    assert len(p) == 10 and all(0 <= v <= 1 for v in p)
    assert sum(p) == pytest.approx(1)
    health, prediction = [json.loads(line) for line in log.read_text().splitlines()]
    assert health["status"] == 200 and health["input_hash"] is None
    assert len(prediction["input_hash"]) == 64
    assert prediction["prediction"] == int(np.argmax(p))
    assert prediction["confidence"] == max(p)
    assert prediction["latency_ms"] > 0 and prediction["time"]


@pytest.mark.parametrize("body", [{}, {"pixels": [[0.0]]}, {"pixels": image(999)},
                                  {"pixels": image("NaN")}, {"pixels": image(0), "extra": 1}])
def test_bad_input_returns_400(client, body):
    api, log = client
    response = api.post("/predict", json=body)
    assert response.status_code == 400
    assert response.json()["detail"]
    assert json.loads(log.read_text())["status"] == 400


def test_reference_model_accuracy(client):
    api, _ = client
    model = api.app.state.model
    pixels, labels = fixed_subset()
    tensor = torch.from_numpy(normalize_uint8(pixels)).unsqueeze(1)
    with torch.inference_mode():
        predictions = torch.cat([model(batch).argmax(1) for batch in tensor.split(128)])
    accuracy = float((predictions.numpy() == labels).mean())
    threshold = .8393 - .02
    print(f"Fixed test accuracy {accuracy:.4f}, threshold {threshold:.4f}")
    assert accuracy >= threshold
