"""Send a reference window and a bright shifted window to the local service."""
import json
from pathlib import Path
import sys

import httpx
import numpy as np

from app import normalize_uint8
from dataset import images


def main():
    log = Path(sys.argv[1])
    offset = log.stat().st_size if log.exists() else 0
    data = images("train")
    indices = np.random.default_rng(73).choice(len(data), 100, replace=False)
    original = data[indices]
    shifted = np.clip(original.astype(np.int16) + 115, 0, 255).astype(np.uint8)
    with httpx.Client(base_url="http://127.0.0.1:8010", trust_env=False) as client:
        for window in (original, shifted):
            for image in normalize_uint8(window):
                client.post("/predict", json={"pixels": image.tolist()}).raise_for_status()
    with log.open() as stream:
        stream.seek(offset)
        records = [json.loads(line) for line in stream]
    checks = [r for r in records if r["event"] != "request"]
    assert [r["event"] for r in checks] == ["drift_check", "drift_alert"], checks
    for record in [*checks, next(r for r in reversed(records) if r["event"] == "request")]:
        print(json.dumps(record))


if __name__ == "__main__":
    main()
