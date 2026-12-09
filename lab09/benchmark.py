"""Reproducible CPU inference benchmark for matching TorchScript and ONNX models."""
import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np


SEED = 71661


def configure(threads):
    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    return torch


def runner(engine, path, threads, inputs, torch):
    if engine == "torch":
        model = torch.jit.load(str(path), map_location="cpu").eval()
        tensor = torch.from_numpy(inputs)
        return lambda: model(tensor).numpy()

    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    feeds = {session.get_inputs()[0].name: inputs}
    return lambda: session.run(None, feeds)[0]


def timed(call):
    start = time.perf_counter_ns()
    result = call()
    return (time.perf_counter_ns() - start) / 1e6, result


def worker(args):
    torch = configure(args.threads)
    if args.worker == "ort":
        import onnxruntime  # Load runtime before the setup timer.
    inputs = np.random.default_rng(SEED).standard_normal(
        (args.batch, 1, 28, 28), dtype=np.float32
    )
    path = args.torch_model if args.worker == "torch" else args.onnx_model
    with torch.inference_mode():
        setup, run = timed(lambda: runner(args.worker, path, args.threads, inputs, torch))
        first, output = timed(run)
        for _ in range(args.warmup):
            run()
        if args.energy_worker:
            result = measure_energy(run, args)
        else:
            samples = [timed(run)[0] for _ in range(args.calls)]
            result = dict(setup_ms=setup, first_ms=first, samples_ms=samples,
                          logits=output.tolist())
    print(json.dumps(result))


def measure_energy(run, args):
    from codecarbon import OfflineEmissionsTracker

    tracker = OfflineEmissionsTracker(country_iso_code=args.country, log_level="error",
                                      save_to_file=False, measure_power_secs=1)
    tracker.start()
    start = time.perf_counter()
    calls = 0
    try:
        while time.perf_counter() - start < args.energy_seconds:
            run()
            calls += 1
        elapsed = time.perf_counter() - start
    finally:
        emissions = tracker.stop()
    energy = tracker.final_emissions_data.energy_consumed
    return dict(runtime=args.worker, seconds=elapsed, samples=calls * args.batch,
                energy_kwh=energy, co2e_kg=emissions, country=args.country,
                joules_per_sample=energy * 3.6e6 / (calls * args.batch))


def invoke(args, engine, batch, threads, energy=False):
    command = [sys.executable, __file__, "--worker", engine, "--batch", str(batch),
               "--threads", str(threads), "--torch-model", str(args.torch_model),
               "--onnx-model", str(args.onnx_model), "--calls", str(args.calls),
               "--warmup", str(args.warmup), "--country", args.country,
               "--energy-seconds", str(args.energy_seconds)]
    if energy:
        command.append("--energy-worker")
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads))
    process = subprocess.run(command, env=env, text=True, capture_output=True)
    if process.returncode:
        raise RuntimeError(process.stderr or process.stdout)
    return json.loads(process.stdout.splitlines()[-1])


def run_trials(args, configs):
    trials = []
    for batch, threads in configs:
        for repeat in range(args.repeats):
            engines = ("torch", "ort") if repeat % 2 == 0 else ("ort", "torch")
            pair = {}
            for engine in engines:
                observation = invoke(args, engine, batch, threads)
                pair[engine] = observation.pop("logits")
                samples = observation["samples_ms"]
                p50, p95, p99 = np.percentile(samples, [50, 95, 99])
                trials.append(dict(batch=batch, threads=threads, repeat=repeat + 1,
                                   runtime=engine, p50_ms=p50, p95_ms=p95, p99_ms=p99,
                                   samples_per_s=batch * len(samples) * 1000 / sum(samples),
                                   **observation))
            np.testing.assert_allclose(pair["ort"], pair["torch"], rtol=1e-4, atol=1e-5)
        print(f"Finished batch {batch}, threads {threads}", flush=True)
    return trials


def roofline(args):
    torch = configure(1)
    torch.manual_seed(SEED)
    kernels = []
    n = 1024
    a, b, out = [torch.rand(n, n) for _ in range(3)]
    vector_n = 2**24
    x, y, z = [torch.ones(vector_n) for _ in range(3)]
    for name, run, flops, traffic in [
        ("matmul", lambda: torch.mm(a, b, out=out), 2*n**3, 12*n**2),
        ("vector add", lambda: torch.add(x, y, out=z), vector_n, 12*vector_n),
    ]:
        for _ in range(5):
            run()
        seconds = float(np.median([timed(run)[0] for _ in range(21)])) / 1000
        kernels.append(dict(kernel=name, intensity=flops/traffic,
                            gflops=flops/seconds/1e9, gbps=traffic/seconds/1e9))
    peak = args.peak_gflops or kernels[0]["gflops"]
    bandwidth = args.bandwidth_gbps or kernels[1]["gbps"]
    ridge = peak / bandwidth
    for kernel in kernels:
        kernel["classification"] = "memory-bound" if kernel["intensity"] < ridge else "compute-bound"
    return dict(kernels=kernels, peak_gflops=peak, bandwidth_gbps=bandwidth,
                peak_source="user-supplied" if args.peak_gflops else "measured matmul proxy",
                bandwidth_source="user-supplied" if args.bandwidth_gbps else "measured vector-add proxy",
                ridge=ridge)


def csv_write(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(trials, configs):
    rng = np.random.default_rng(SEED)
    rows = []
    for batch, threads in configs:
        groups = {engine: [t for t in trials if (t["batch"], t["threads"], t["runtime"])
                          == (batch, threads, engine)] for engine in ("torch", "ort")}
        ratios = np.array([a["p50_ms"] / b["p50_ms"]
                           for a, b in zip(groups["torch"], groups["ort"], strict=True)])
        paired_bootstrap = np.median(rng.choice(ratios, (10000, len(ratios))), axis=1)
        low, high = np.percentile(paired_bootstrap, [2.5, 97.5])
        for engine, group in groups.items():
            row = dict(batch=batch, threads=threads, runtime=engine)
            for metric in ("setup_ms", "first_ms", "p50_ms", "p95_ms", "p99_ms", "samples_per_s"):
                values = [trial[metric] for trial in group]
                row[metric] = np.median(values)
                row[metric + "_min"] = min(values)
                row[metric + "_max"] = max(values)
            row.update(paired_speedup=np.median(ratios), ci95_low=low, ci95_high=high)
            rows.append(row)
    return rows


def plots(out, rows, roof):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for engine in ("torch", "ort"):
        batch_rows = [r for r in rows if r["runtime"] == engine and r["threads"] == 1]
        x = [r["batch"] for r in batch_rows]
        for metric in ("p50_ms", "p95_ms", "p99_ms"):
            axes[0].plot(x, [r[metric] for r in batch_rows], "o-", label=f"{engine} {metric[:3]}")
        axes[1].plot(x, [r["samples_per_s"] for r in batch_rows], "o-", label=engine)
        thread_rows = [r for r in rows if r["runtime"] == engine and r["batch"] == 1]
        med = np.array([r["p50_ms"] for r in thread_rows])
        axes[2].errorbar([r["threads"] for r in thread_rows], med,
                         yerr=[med - [r["p50_ms_min"] for r in thread_rows],
                               [r["p50_ms_max"] for r in thread_rows] - med],
                         fmt="o-", capsize=3, label=engine)
    for axis, xlabel, ylabel in zip(axes, ["Batch size", "Batch size", "Intra-op threads"],
                                  ["Latency (ms)", "Throughput (samples/s)", "Batch-1 p50 (ms)"], strict=True):
        axis.set(xlabel=xlabel, ylabel=ylabel, xscale="log", yscale="log")
        axis.grid(alpha=.25)
        axis.legend()
    fig.savefig(out / "scaling.png", dpi=170)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(7, 4.5), layout="constrained")
    intensity = np.logspace(-2, 3, 300)
    axis.loglog(intensity, np.minimum(roof["peak_gflops"], roof["bandwidth_gbps"] * intensity),
                label="Roofline ceilings")
    for kernel in roof["kernels"]:
        axis.scatter(kernel["intensity"], kernel["gflops"], label=kernel["kernel"])
    axis.axvline(roof["ridge"], color="gray", linestyle=":", label="Ridge")
    axis.set(xlabel="Arithmetic intensity (FLOP/byte)", ylabel="Performance (GFLOP/s)")
    axis.grid(alpha=.25)
    axis.legend()
    fig.savefig(out / "roofline.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch-model", type=Path, required=True)
    parser.add_argument("--onnx-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--calls", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--peak-gflops", type=float)
    parser.add_argument("--bandwidth-gbps", type=float)
    parser.add_argument("--country", default="POL")
    parser.add_argument("--energy-seconds", type=float, default=0)
    parser.add_argument("--worker", choices=["torch", "ort"], help=argparse.SUPPRESS)
    parser.add_argument("--batch", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--threads", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--energy-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.calls < 1 or args.repeats < 1 or args.warmup < 0 or args.energy_seconds < 0:
        parser.error("Use positive calls and repeats and nonnegative warm-up and energy duration.")
    if any(v is not None and (not np.isfinite(v) or v <= 0)
           for v in (args.peak_gflops, args.bandwidth_gbps)):
        parser.error("Roofline ceilings must be finite and positive.")
    if args.worker:
        worker(args)
        return

    args.output.mkdir(parents=True, exist_ok=True)
    configs = [(1, 1), (8, 1), (32, 1), (64, 1), (1, 2), (1, 4)]
    cpu_info = Path("/proc/cpuinfo")
    cpu = platform.processor()
    if cpu_info.is_file():
        cpu = next((line.split(":", 1)[1].strip() for line in cpu_info.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    metadata = dict(cpu=cpu, platform=platform.platform(), python=sys.version, seed=SEED,
                    affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                    warmup=args.warmup, calls=args.calls, repeats=args.repeats,
                    packages={p: version(p) for p in ("torch", "onnxruntime", "numpy", "codecarbon", "matplotlib")},
                    models={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (args.torch_model, args.onnx_model)})
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    trials = run_trials(args, configs)
    rows = summarize(trials, configs)
    (args.output / "trials.json").write_text(json.dumps(trials, indent=2) + "\n")
    csv_write(args.output / "summary.csv", rows)
    roof = roofline(args)
    (args.output / "roofline.json").write_text(json.dumps(roof, indent=2) + "\n")
    plots(args.output, rows, roof)
    if args.energy_seconds:
        energy_rows = [invoke(args, engine, 32, 1, energy=True) for engine in ("torch", "ort")]
        csv_write(args.output / "energy.csv", energy_rows)


if __name__ == "__main__":
    main()
