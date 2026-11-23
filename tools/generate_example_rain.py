"""Generate the public demonstration storm; no observations are read."""

import argparse
from pathlib import Path

import numpy as np


def generate():
    y, x = np.ogrid[-1:1:1000j, -1:1:1000j]
    fields = []
    for hour in range(24):
        # Two moving rain cells within a broad storm envelope.
        east = -0.70 + 0.065 * hour
        north = 0.35 * np.cos(hour / 4.0)
        cell = np.exp(-((x - east) / 0.78) ** 2 - ((y - north) / 0.90) ** 2)
        band = np.exp(-((x + 0.65 * y + 0.30 - 0.025 * hour) / 0.48) ** 2)
        pulse = np.exp(-0.5 * ((hour - 9) / 2.05) ** 2)
        pulse += 0.56 * np.exp(-0.5 * ((hour - 17) / 2.35) ** 2)
        fields.append((pulse * (0.75 + 0.76 * cell + 0.24 * band)).astype(np.float32))
    mm = np.stack(fields)
    mm *= 103.0 / mm.mean(axis=(1, 2), dtype=np.float64).sum()
    return (np.log1p(mm) / np.log1p(250.0)).astype(np.float16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination .npy file")
    args = parser.parse_args()
    np.save(args.output, generate(), allow_pickle=False)
