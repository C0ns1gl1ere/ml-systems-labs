# Lab 10 · Deployment and MLOps

Denys Rybka · 71661

[Measured results](REPORT.md) · [Retraining policy and technical debt](OPERATIONS.md)

## Serve the prototype

From `lab10` in Python 3.11 or 3.12:

```sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [the interactive API](http://127.0.0.1:8000/docs) or check [service health](http://127.0.0.1:8000/health). The service loads the reference TorchScript model once per process during startup. This local deployment uses one Uvicorn worker.

Send `POST /predict` with a `pixels` property containing 28 rows of 28 normalized grayscale floats. The normalization is `(pixel_uint8 / 255 - 0.2860) / 0.3530`. Valid values are approximately −0.8102 to 2.0227. The response has ten probabilities in Fashion-MNIST class order. Invalid JSON, shape, non-finite numbers and out-of-range pixels produce HTTP 400. Class order is T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag and Ankle boot.

Create a sample request from Windows PowerShell with the server running:

```powershell
$body = python -c "import json; print(json.dumps({'pixels': [[0.0] * 28 for _ in range(28)]}))"
Invoke-RestMethod -Method Post http://127.0.0.1:8000/predict -ContentType application/json -Body $body
```

## Verify and reproduce

```sh
python -m pytest -q -s
bash run_evidence.sh
```

Stop the interactive server before running the evidence script. The script starts local servers, uses Locust with 1, 10, 50 and 100 users, and captures a baseline and shifted drift window. On Windows, run the shell script in an environment with Bash, or start Uvicorn from PowerShell and run the [Locust entry point](locustfile.py) with the desired `--users` setting.

The regression set uses 1,000 fixed held-out Fashion-MNIST images. The first run downloads and verifies the official test files. The drift example downloads the training images, and `python dataset.py` reproduces the checked-in training reference. Dataset source and license are available in the [Fashion-MNIST repository](https://github.com/zalandoresearch/fashion-mnist).

The available reference artifact is the same one used in Lab 9. The original Lab 8 artifact and accuracy are required to replace the reference artifact and its accuracy floor.
