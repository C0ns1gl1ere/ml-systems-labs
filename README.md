# ML systems labs

Python implementations, run instructions, and reports for the machine learning systems laboratories.

| Lab | Entry point or instructions | Report |
|---|---|---|
| 1: baseline classifiers | [lab01/src/main.py](lab01/src/main.py) | [lab01/report.md](lab01/report.md) |
| 2: neural network from scratch | [lab02/lab2.py](lab02/lab2.py) | [lab02/report.md](lab02/report.md) |
| 3: architecture costs | [lab03/src/lab3.py](lab03/src/lab3.py) | [lab03/report.md](lab03/report.md) |
| 4: data pipeline and quality | [lab04/run.py](lab04/run.py) | [lab04/REPORT.md](lab04/REPORT.md) |
| 5: frameworks and automatic differentiation | [lab05/lab05.py](lab05/lab05.py) | [lab05/REPORT_UA.md](lab05/REPORT_UA.md) |
| 6: training pipelines and project proposal | [Run Lab 6](lab06/README.md) | [Report](lab06/report.md) · [Project proposal](lab06/proposal.md) |
| 7: pruning and distillation | [Run Lab 7](lab07/README.md) | [Report](lab07/report.md) |
| 8: model export | — | Artifact and report pending |
| 9: CPU benchmarking and acceleration | [lab09/benchmark.py](lab09/benchmark.py) | [lab09/REPORT.md](lab09/REPORT.md) |
| 10: Deployment and MLOps | [lab10/README.md](lab10/README.md) | [lab10/REPORT.md](lab10/REPORT.md) |

## Lab 1

From the repository root, install the shared requirements, then run from `lab01/src` so outputs are saved to `lab01/results`:

```text
python -m pip install -r requirements.txt
cd lab01/src
python main.py
```

## Lab 2

Use Python 3.12. From the repository root:

```text
cd lab02
python -m pip install -r requirements.txt
python lab2.py
```

See [lab02/README.md](lab02/README.md) for experiment details.

## Lab 3

Use Python 3.11. From the repository root:

```text
cd lab03
python -m pip install -r requirements.txt
python src/lab3.py --data data --threads 4
```

The first run downloads Fashion-MNIST. See [lab03/README.md](lab03/README.md) for experiment details.

## Lab 4

Use Python 3.11. From the repository root:

```text
cd lab04
python -m pip install -r requirements-lock.txt
python run.py
python verify.py
```

On Windows, `cd lab04` followed by `.\run_lab.ps1` sets up an environment and runs the experiment. Raw Adult data, processed data, fitted models, validation reports and reproducibility evidence are included. See [lab04/README.md](lab04/README.md) and [lab04/Lab4_Adult.ipynb](lab04/Lab4_Adult.ipynb). The 50-row human dictionary review remains pending in `lab04/results/audit_50_manual.csv`.

Lab 2 and Lab 3 regenerate their experiment outputs in their respective `results/` folders. Lab 3 also updates its Markdown report. The saved PDF reports are snapshots of the submitted experiments.

## Lab 5

Use Python 3.11 or newer. From the repository root:

```text
cd lab05
python -m pip install -r requirements.txt
python lab05.py
```

Includes a scalar automatic-differentiation engine, gradient checks against PyTorch and finite differences, five-run training benchmarks on make_moons, eager versus traced inference, and tensor contiguity measurements. See [lab05/README.md](lab05/README.md), [the notebook](lab05/lab05.ipynb), and [the Ukrainian report](lab05/REPORT_UA.md). Saved measurements and the training plot are included; environment.txt records the tested dependency versions.

## Labs 6–10

- **Lab 6** covers training pipelines, checkpointing, experiment tracking, and the individual project proposal. [Run instructions](lab06/README.md)
- **Lab 7** compares pruning and knowledge distillation on Fashion-MNIST. [Run instructions and results](lab07/README.md)
- **Lab 9** compares PyTorch and ONNX Runtime. The report includes both cloud and Windows laptop measurements using the reference CNN. [Run instructions](lab09/README.md) · [Windows laptop results](lab09/REPORT.md#windows-laptop-reference-run)
- **Lab 10** serves that reference CNN through FastAPI and includes CI, Locust load tests, and drift monitoring. [Run instructions](lab10/README.md) · [CI run history](https://github.com/C0ns1gl1ere/ml-systems-labs/actions/workflows/lab10.yml)
