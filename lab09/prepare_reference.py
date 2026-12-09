"""Train an explicitly labeled substitute when Lab 8 artifacts are unavailable."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab07"))
from study import CNN, STUDENT, load_data, logits, tune


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("reference_model"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(71661)
    torch.set_num_threads(4)
    train, test = load_data(args.data, "cpu")
    model = CNN(STUDENT)
    tune(model, train, epochs=3, batch_size=256, seed=71661)
    accuracy = (logits(model, test[0], 256).argmax(1) == test[1]).float().mean().item()
    model = model.eval()
    example = torch.zeros(1, 1, 28, 28)
    torch.jit.trace(model, example).save(str(args.out / "fashion.pt"))
    torch.onnx.export(
        model, example, args.out / "fashion.onnx", dynamo=False, opset_version=17,
        input_names=["images"], output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
    )
    (args.out / "provenance.txt").write_text(
        f"Substitute trained with Lab 7 compact CNN, seed 71661, three epochs. "
        f"Fashion-MNIST test accuracy: {accuracy:.4%}\n"
    )
    print(f"Fashion-MNIST test accuracy: {accuracy:.4%}")


if __name__ == "__main__":
    main()
