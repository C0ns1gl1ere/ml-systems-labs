# Lab 9 · CPU benchmarking and acceleration

Denys Rybka · 71661

The [protocol](PROTOCOL.md) defines the comparison. The [report](REPORT.md) summarizes the recorded run, and [results](results/) contains the measurements and plots.

## Reproduce the reference run

Use Python 3.11 or 3.12. Run from `lab09`:

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python benchmark.py --torch-model reference_model/fashion.pt --onnx-model reference_model/fashion.onnx --energy-seconds 10 --country POL
```

The included model is a freshly trained Fashion-MNIST CNN using the compact Lab 7 architecture. See [training provenance](reference_model/provenance.txt). To retrain it, run `python prepare_reference.py`. The first training run downloads Fashion-MNIST.

## Measure the Lab 8 model on your laptop

Plug in the laptop and use the matching TorchScript and dynamic-batch ONNX exports from Lab 8. If you have a state dictionary, load it into the original architecture in eval mode and make the TorchScript artifact with `torch.jit.trace(model.eval(), example).save("lab8.pt")`, where `example` is a float32 tensor of shape `(1, 1, 28, 28)`. Export ONNX from the same weights and declare axis 0 dynamic.

```bash
python benchmark.py --torch-model path/to/lab8.pt --onnx-model path/to/lab8.onnx --output laptop_results --energy-seconds 30 --country POL
```

For a hardware-backed roofline, pass `--peak-gflops` and `--bandwidth-gbps` at the one-thread scope, and record the specification or method used to obtain each ceiling. Without those flags, the roofline uses the measured kernels as proxies.
