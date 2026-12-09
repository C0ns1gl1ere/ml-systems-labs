# Lab 10 results · Deployment and MLOps

Denys Rybka · 71661

## Model and accuracy

The prototype serves the Fashion-MNIST TorchScript reference CNN from Lab 9. The original Lab 8 artifact and accuracy were unavailable. The reference baseline is 83.93% on the full test split, and subtracting two percentage points sets the regression floor at 81.93%. On 1,000 held-out images selected with seed 71661, the reference model achieved **85.8% (858/1,000)**. All eight local pytest cases passed.

## Online load and Lab 9 comparison

Locust 2.48.0 sent JSON requests to one local Uvicorn worker on a cloud AMD EPYC 9V74 CPU using Python 3.12.16 and one PyTorch intra-op thread. The client and server shared the machine. Each setting used a 16-second run budget, a spawn rate equal to the target user count, a stats reset after spawning, and a 20 ms pause per user. The payload was one normalized held-out Fashion-MNIST image. Latencies are Locust histogram percentiles in milliseconds. One run per setting gives a snapshot of capacity and tail latency.

| Users | Requests | Failures | Requests/s | p50 (ms) | p95 (ms) | p99 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 659 | 0 | 41.9 | 3 | 5 | 6 |
| 10 | 4,534 | 0 | 288.4 | 13 | 21 | 29 |
| 50 | 7,804 | 0 | 495.8 | 65 | 180 | 220 |
| 100 | 7,039 | 0 | 448.0 | 180 | 330 | 390 |

Lab 9 offline PyTorch at batch 1 and one thread measured p50/p95/p99 of 0.045/0.087/0.172 ms in the cloud and 0.077/0.101/0.145 ms on the Windows laptop. The one-user online p50 was 3 ms. The clocks cover different work. Online measurements include HTTP, JSON, validation, logging and response processing. At 100 users, p99 reached 390 ms and throughput fell below the 50-user result, which is consistent with queueing and saturation in this shared setup. The comparison with Windows also includes hardware and software differences.

[Locust results](evidence/locust_summary.csv) · [Lab 9 offline results](../lab09/REPORT.md)

## Drift and request logging

The baseline window of 100 original training inputs yielded KS p = 0.1969. Adding 115 intensity levels to the matching uint8 images before clipping and normalization produced p = 1.65e-149, triggering the p < 0.01 alert. The example predicts over the same API used for the load test.

[JSONL excerpt](evidence/drift_excerpt.jsonl) · [Retraining policy and two sources of technical debt](OPERATIONS.md)

## Continuous integration and deployment

The [GitHub Actions workflow](../.github/workflows/lab10.yml) runs pytest on each push. The [run history](https://github.com/C0ns1gl1ere/ml-systems-labs/actions/workflows/lab10.yml) is the source for hosted CI evidence. The [prototype](README.md) was deployed on loopback with Uvicorn and exercised over HTTP. The personal-project prototype is a separate milestone in the manual.
