"""
MNIST-shaped tiny fixture for the LBCS protocol.

LBCS's experiment plan uses MNIST-S, a 1000-sample subset of MNIST. The
fixture produces 1000 random 28×28×1 uint8 images plus integer labels in
[0, 10). It writes BOTH layouts most codebases expect:

  - flat NPZ (`data.npz` with `images`, `labels`)
  - torchvision MNIST raw IDX layout (so `torchvision.datasets.MNIST(root, ...)`
    finds `MNIST/raw/train-images-idx3-ubyte` etc.)

Returns env-var hints:
  MNIST_PATH, MNIST_DIR, DATA_DIR, MNIST_S_PATH — all point at the same root.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


FAMILY = "vision_classification"
N_TRAIN = 1000
N_TEST = 200
H = W = 28
NUM_CLASSES = 10


def _write_idx_images(path: Path, images: np.ndarray) -> None:
    """Write a uint8 (N, H, W) array as an MNIST IDX3 file."""
    n, h, w = images.shape
    header = struct.pack(">IIII", 0x00000803, n, h, w)
    with open(path, "wb") as f:
        f.write(header)
        f.write(images.tobytes())


def _write_idx_labels(path: Path, labels: np.ndarray) -> None:
    """Write a uint8 (N,) array as an MNIST IDX1 file."""
    n = labels.shape[0]
    header = struct.pack(">II", 0x00000801, n)
    with open(path, "wb") as f:
        f.write(header)
        f.write(labels.astype(np.uint8).tobytes())


def materialize(target_dir: Path) -> dict[str, str]:
    root = target_dir / "mnist_tiny"
    root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed=42)
    train_images = rng.integers(0, 256, size=(N_TRAIN, H, W), dtype=np.uint8)
    train_labels = rng.integers(0, NUM_CLASSES, size=(N_TRAIN,), dtype=np.uint8)
    test_images = rng.integers(0, 256, size=(N_TEST, H, W), dtype=np.uint8)
    test_labels = rng.integers(0, NUM_CLASSES, size=(N_TEST,), dtype=np.uint8)

    # Flat NPZ — generic.
    np.savez(
        root / "data.npz",
        train_images=train_images, train_labels=train_labels,
        test_images=test_images, test_labels=test_labels,
    )

    # torchvision-style raw IDX under MNIST/raw/.
    raw_dir = root / "MNIST" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    _write_idx_images(raw_dir / "train-images-idx3-ubyte", train_images)
    _write_idx_labels(raw_dir / "train-labels-idx1-ubyte", train_labels)
    _write_idx_images(raw_dir / "t10k-images-idx3-ubyte", test_images)
    _write_idx_labels(raw_dir / "t10k-labels-idx1-ubyte", test_labels)

    return {
        "MNIST_PATH": str(root),
        "MNIST_DIR": str(root),
        "MNIST_S_PATH": str(root),
        "DATA_DIR": str(root),
    }
