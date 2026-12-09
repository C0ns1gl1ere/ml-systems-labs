"""Exercise the local inference service using one normalized held-out image."""
import numpy as np
from locust import FastHttpUser, constant, task

from dataset import test_subset

image = test_subset()[0][0]
payload = {"pixels": ((np.asarray(image, dtype=np.float32) / 255 - .2860) / .3530).tolist()}


class FashionUser(FastHttpUser):
    wait_time = constant(0.02)

    @task
    def predict(self):
        with self.client.post("/predict", json=payload, catch_response=True) as response:
            if response.status_code == 200 and len(response.json().get("probabilities", [])) != 10:
                response.failure("Expected ten probabilities")
