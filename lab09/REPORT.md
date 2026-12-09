# Lab 9 results · CPU benchmarking and acceleration

Denys Rybka · 71661

The reference CNN was trained on Fashion-MNIST using the compact Lab 7 architecture (83.93% test accuracy). Its TorchScript and ONNX exports share weights. The benchmark checked equivalent float32 logits on the same inputs for every paired run. Reference measurements ran on a cloud AMD EPYC 9V74 CPU. The course email calls for the Lab 8 CNN and laptop measurements, which still need a separate run. The available assignment brief was the preparation email.

## Warm latency, throughput and uncertainty

| Batch | Threads | PyTorch p50 / p95 / p99 (ms) | ONNX Runtime p50 / p95 / p99 (ms) | PyTorch / ORT samples/s | ORT speedup (95% interval) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.045 / 0.087 / 0.172 | 0.016 / 0.027 / 0.082 | 19,197 / 52,577 | 2.82× [2.80, 2.86] |
| 8 | 1 | 0.187 / 0.320 / 0.468 | 0.052 / 0.098 / 0.148 | 37,920 / 137,360 | 3.61× [3.52, 3.85] |
| 32 | 1 | 0.798 / 1.013 / 1.196 | 0.182 / 0.257 / 0.337 | 38,382 / 162,034 | 4.28× [4.28, 4.38] |
| 64 | 1 | 1.463 / 1.823 / 2.898 | 0.363 / 0.486 / 0.601 | 42,129 / 169,638 | 3.96× [3.86, 4.05] |
| 1 | 2 | 0.049 / 0.116 / 0.198 | 0.018 / 0.025 / 0.063 | 16,723 / 50,327 | 2.78× [2.74, 2.81] |
| 1 | 4 | 0.062 / 0.122 / 0.228 | 0.024 / 0.031 / 0.076 | 13,762 / 39,676 | 2.66× [2.37, 3.27] |

Latency and throughput entries are medians across seven repeats, each with 30 warm-up calls and 300 timed calls. Speedup is the median paired ratio of PyTorch p50 to ONNX Runtime p50. The 95% interval resamples seven paired runs and describes variation for this configuration and machine. A ratio above 1 favors ONNX Runtime. An interval crossing 1 leaves the direction uncertain with this sample.

PyTorch achieved its highest measured throughput at batch 64 (42,129 samples/s) and its lowest batch-1 median latency at one thread (0.045 ms). ONNX Runtime achieved its highest measured throughput at batch 64 (169,638 samples/s) and its lowest batch-1 median latency at one thread (0.016 ms).

![Latency percentiles, batch throughput and thread scaling](results/scaling.png)

## Cold start at batch 1, one thread

| Runtime | Setup (ms) | First inference (ms) | Warm p50 (ms) |
|---|---:|---:|---:|
| PyTorch | 8.135 | 34.043 | 0.045 |
| ONNX Runtime | 4.294 | 0.313 | 0.016 |

Setup and the first call measure different costs. Setup covers model load or session construction. The first call can trigger additional runtime initialization. Each repeat launches a fresh process, with operating-system caches allowed to carry across repeats.

## Roofline

The measured one-thread proxy ceilings are 92.85 GFLOP/s and 30.33 GB/s, with a ridge at 3.06 FLOP/byte. Classification uses estimated compulsory data traffic. The same kernels establish the proxy ceilings, so this is a descriptive classification. Microsoft's published host specifications identify the CPU but provide no one-thread FP32 ceiling in that table. [Azure host specifications](https://learn.microsoft.com/en-us/azure/virtual-machines/dedicated-hosts/general-purpose-skus)

| Kernel | FLOP/byte | Achieved GFLOP/s | Classification |
|---|---:|---:|---|
| matmul | 170.667 | 92.849 | compute-bound |
| vector add | 0.083 | 2.528 | memory-bound |

![Roofline and measured kernel positions](results/roofline.png)

## Energy and carbon

Both runtime windows used batch 32, one intra-op thread, and the CodeCarbon Poland grid-intensity scenario. Each estimate covers the workload window and the environment's modeled component power. The machine was a shared cloud execution environment. Its local grid intensity and power at the wall were unobserved, and there was one window per engine.

| Runtime | Seconds | Samples | Energy (kWh) | CO₂e (kg) | Joules/sample |
|---|---:|---:|---:|---:|---:|
| torch | 10.00 | 368128 | 3.79123e-05 | 2.23152e-05 | 0.0003708 |
| ort | 10.00 | 1525184 | 3.78745e-05 | 2.22929e-05 | 8.94e-05 |

The modeled energy totals were similar across the two ten-second windows. ONNX Runtime processed about 4.1 times as many samples in that time, lowering the estimated energy per sample by about 76% in this run.

See [protocol](PROTOCOL.md), [raw trials](results/trials.json), [summary CSV](results/summary.csv) and [environment metadata](results/environment.json).

## Windows laptop reference run

The uploaded Windows laptop run used the same reference CNN and matching model hashes as the cloud run. It includes 84 trials and 25,200 timed calls. The laptop reported an Intel Family 6 Model 186 CPU, and the benchmark recorded Python 3.11.8. The Lab 8 CNN measurements remain pending.

| Batch | Threads | PyTorch p50 / p95 / p99 (ms) | ONNX Runtime p50 / p95 / p99 (ms) | PyTorch / ORT samples/s | ORT speedup (95% interval) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.077 / 0.101 / 0.145 | 0.055 / 0.059 / 0.074 | 12,089 / 17,996 | 1.61× [1.38, 2.22] |
| 8 | 1 | 0.482 / 0.535 / 0.702 | 0.082 / 0.091 / 0.108 | 16,244 / 95,267 | 5.88× [4.93, 5.97] |
| 32 | 1 | 1.388 / 1.838 / 1.938 | 0.251 / 0.320 / 0.435 | 21,793 / 121,602 | 5.54× [5.45, 5.64] |
| 64 | 1 | 4.854 / 9.140 / 9.439 | 0.511 / 1.066 / 1.382 | 11,572 / 93,132 | 5.78× [5.46, 9.92] |
| 1 | 2 | 0.269 / 0.392 / 0.524 | 0.041 / 0.050 / 0.057 | 3,565 / 23,618 | 6.75× [6.52, 6.80] |
| 1 | 4 | 0.336 / 0.611 / 0.783 | 0.072 / 0.102 / 0.138 | 2,700 / 13,654 | 7.11× [4.12, 7.98] |

At batch 1 with one thread, median model setup took 15.12 ms in PyTorch and 16.32 ms in ONNX Runtime. The median first inference took 57.02 ms and 0.77 ms, respectively. Both runtimes reached their highest measured one-thread throughput at batch 32. The faster runtime at batch 1 is consistent across the cloud and laptop runs. The ratios differ across machines and software environments.

![Laptop latency percentiles, batch throughput and thread scaling](laptop_reference_results/scaling.png)

The laptop roofline used measured proxies of 74.87 GFLOP/s and 17.35 GB/s, with a ridge at 4.32 FLOP/byte. Matrix multiplication was compute-bound at 170.67 FLOP/byte. Vector addition was memory-bound at 0.083 FLOP/byte.

![Laptop roofline and measured kernel positions](laptop_reference_results/roofline.png)

CodeCarbon estimated 0.000228 kWh and 0.000134 kg CO₂e for PyTorch and 0.000223 kWh and 0.000131 kg CO₂e for ONNX Runtime. In the 30-second windows at batch 32 and one thread, the engines processed 648,032 and 3,810,688 samples, respectively. Estimated energy per sample was 1.268 mJ for PyTorch and 0.2105 mJ for ONNX Runtime. Each value comes from one modeled window using the Poland grid-intensity scenario.

[Laptop environment](laptop_reference_results/environment.json) · [Summary CSV](laptop_reference_results/summary.csv) · [Compressed raw trials](laptop_reference_results/trials.json.gz) · [Roofline data](laptop_reference_results/roofline.json) · [Energy CSV](laptop_reference_results/energy.csv)
