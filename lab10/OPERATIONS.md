# Monitoring and retraining policy

The service writes an event for each HTTP request to `logs/requests.jsonl`. Each event records its UTC time, path, status, latency, canonical input hash, predicted class and confidence. Fields tied to a prediction are null for requests without an inference. The log stores hashes and aggregate checks instead of pixel arrays. The measured middleware latency includes handling up to response construction, while Locust also observes transport, logging completion and response processing.

Every 100 valid predictions, the monitor compares the mean normalized pixel values from that window to a fixed sample of 1,000 training images. The two-sample KS test emits `drift_alert` when p < 0.01. The results count as input-distribution evidence. Labeled predictions are needed to measure accuracy.

## Retraining trigger

Queue a retraining review when an alert occurs on three consecutive UTC days with sufficient traffic, or when accuracy on a recent, representative labeled set drops by more than five percentage points from the approved baseline. Aggregate on calendar days with at least one full observation window and mark days with missing data. Compare accuracy with the same labeling rules and preprocessing. Investigate sensor or client changes and label quality, retain a clean holdout, and train only after reviewing the data. A candidate must pass the accuracy floor, API and load checks. Keep the approved model available for rollback and record the reason, model hash and test results for each deployment.

## Two sources of hidden technical debt

1. **Preprocessing dependencies.** Clients normalize pixels and must use the model's training mean, standard deviation and class order. A value can pass range checks while using the wrong normalization. Version these settings with the model and compare a golden raw image and its output across clients and deployments.
2. **Monitoring state and statistics.** A process-local window loses history on restart and would split the sample across workers. Mean brightness can miss class, contrast or spatial drift, and load-test traffic can create a synthetic distribution shift. Keep the prototype single-worker, isolate synthetic traffic, and use centralized windows and labeled monitoring before scaling.
