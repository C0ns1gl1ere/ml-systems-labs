"""Serve the Lab 9 Fashion-MNIST TorchScript reference model."""
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter_ns

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy.stats import ks_2samp
import torch

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "lab09" / "reference_model" / "fashion.pt"
MEAN, STD = 0.2860, 0.3530
LOW, HIGH = -MEAN / STD, (1 - MEAN) / STD
WINDOW = 100


class ImageInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pixels: list[list[float]]


class Prediction(BaseModel):
    probabilities: list[float]


def normalize_uint8(pixels):
    return (np.asarray(pixels, dtype=np.float32) / 255 - MEAN) / STD


def validated_image(pixels):
    if len(pixels) != 28 or any(len(row) != 28 for row in pixels):
        raise ValueError("pixels must have shape 28 × 28")
    image = np.asarray(pixels, dtype=np.float64)
    if not np.isfinite(image).all() or image.min() < LOW - 1e-6 or image.max() > HIGH + 1e-6:
        raise ValueError(f"pixels must be finite and in the normalized range [{LOW:.6f}, {HIGH:.6f}]")
    return np.ascontiguousarray(image, dtype="<f4")


class Monitor:
    def __init__(self, path, reference):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.reference = reference
        self.recent = deque(maxlen=WINDOW)
        self.count = 0
        self.lock = Lock()

    def record(self, entry, feature):
        with self.lock:
            records = [entry]
            if feature is not None:
                self.recent.append(feature)
                self.count += 1
                if self.count % WINDOW == 0:
                    statistic, pvalue = ks_2samp(self.reference, list(self.recent), method="asymp")
                    records.append({
                        "event": "drift_alert" if pvalue < .01 else "drift_check",
                        "time": entry["time"], "statistic": float(statistic),
                        "p_value": float(pvalue), "window_size": WINDOW,
                        "reference_size": len(self.reference), "feature": "mean_normalized_pixel",
                    })
            with self.path.open("a", encoding="utf-8") as stream:
                stream.writelines(json.dumps(record, allow_nan=False) + "\n" for record in records)


def create_app(model_path=MODEL, log_path=None):
    @asynccontextmanager
    async def lifespan(app):
        torch.set_num_threads(1)
        app.state.model = torch.jit.load(str(model_path), map_location="cpu").eval()
        reference = np.loadtxt(HERE / "training_reference.csv", skiprows=1)
        path = log_path or Path(os.environ.get("LAB10_LOG", HERE / "logs" / "requests.jsonl"))
        app.state.monitor = Monitor(path, reference)
        yield

    app = FastAPI(title="Fashion-MNIST inference", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def bad_input(request, error):
        details = [
            {"field": ".".join(map(str, item["loc"])), "message": item["msg"]}
            for item in error.errors()
        ]
        return JSONResponse(status_code=400, content={"detail": details})

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        from starlette.concurrency import run_in_threadpool

        start = perf_counter_ns()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            data = getattr(request.state, "inference", {})
            entry = {
                "event": "request", "time": datetime.now(timezone.utc).isoformat(),
                "method": request.method, "path": request.url.path, "status": status,
                "input_hash": data.get("input_hash"), "prediction": data.get("prediction"),
                "confidence": data.get("confidence"),
                "latency_ms": (perf_counter_ns() - start) / 1e6,
            }
            await run_in_threadpool(request.app.state.monitor.record, entry, data.get("feature"))

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict", response_model=Prediction)
    def predict(payload: ImageInput, request: Request):
        try:
            image = validated_image(payload.pixels)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        with torch.inference_mode():
            tensor = torch.from_numpy(image.astype(np.float32, copy=False)).reshape(1, 1, 28, 28)
            probabilities = request.app.state.model(tensor).softmax(dim=1)[0].tolist()
        prediction = int(np.argmax(probabilities))
        request.state.inference = {
            "input_hash": sha256(image.tobytes()).hexdigest(),
            "prediction": prediction, "confidence": probabilities[prediction],
            "feature": float(image.mean()),
        }
        return Prediction(probabilities=probabilities)

    return app


app = create_app()
