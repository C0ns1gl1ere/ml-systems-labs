"""Fetch hash-checked Fashion-MNIST data and select reproducible subsets."""
import gzip
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
CHECKSUMS = {
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
}


def data_bytes(name, directory=HERE / "data"):
    path = directory / name
    if path.exists():
        compressed = path.read_bytes()
    else:
        with urlopen(BASE + name, timeout=60) as response:
            compressed = response.read()
    if sha256(compressed).hexdigest() != CHECKSUMS[name]:
        raise ValueError(f"Checksum mismatch for {name}")
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        path.write_bytes(compressed)
    return gzip.decompress(compressed)


def images(split):
    return np.frombuffer(data_bytes(f"{split}-images-idx3-ubyte.gz"), dtype=np.uint8,
                         offset=16).reshape(-1, 28, 28)


def test_subset():
    pixels = images("t10k")
    labels = np.frombuffer(data_bytes("t10k-labels-idx1-ubyte.gz"), dtype=np.uint8, offset=8)
    indices = np.random.default_rng(71661).choice(len(labels), 1000, replace=False)
    return pixels[indices], labels[indices]


if __name__ == "__main__":
    from app import normalize_uint8

    train = images("train")
    indices = np.random.default_rng(71661).choice(len(train), 1000, replace=False)
    np.savetxt(HERE / "training_reference.csv", normalize_uint8(train[indices]).mean(axis=(1, 2)),
               header="mean_normalized_pixel", comments="", fmt="%.9g")
