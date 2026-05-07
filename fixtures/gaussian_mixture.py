"""
Hierarchical mixture-of-Gaussians fixture for the LCA-on-the-Line protocol.

LCA-on-the-Line's Phase 1 simulation uses synthetic Gaussian-mixture data
with a built-in two-level class hierarchy: classes are paired into
"super-classes" so that confusing siblings (low LCA distance) is qualitatively
different from confusing across super-classes (high LCA distance).

This fixture mirrors that setup at fixture scale:

  - 4D feature vectors
  - 4 leaf classes, grouped into 2 super-classes:
        super_A = {class 0, class 1}    (small mean separation)
        super_B = {class 2, class 3}    (small mean separation)
        between super_A and super_B: large mean separation
  - 2000 train / 500 ID-test / 500 OOD-test samples
  - The OOD split drops feature x_2 (sets it to 0) — mirrors the paper's
    "transferable vs confounding feature" construction (see Phase 1.1).
  - hierarchy.json declares the 2-level WordNet-style tree the codebase
    can use to compute LCA distance.

Layout under target_dir/gaussian_mixture/:
  data.npz          # train_x, train_y, id_test_x, id_test_y,
                    # ood_test_x, ood_test_y
  hierarchy.json    # tree spec for LCA-distance computation

Returns env-var hints:
  GAUSSIAN_MIX_PATH, SYNTH_PATH, DATA_DIR
  HIERARCHY_FILE — absolute path to hierarchy.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


FAMILY = "synthetic_hierarchical"
N_TRAIN_PER_CLASS = 500   # 2000 total
N_ID_TEST_PER_CLASS = 125  # 500 total
N_OOD_TEST_PER_CLASS = 125
NUM_CLASSES = 4
DIM = 4

# Class means in 4D. Super-A and Super-B differ on dim 0 (large gap).
# Within each super-class, classes differ on dim 1 (small gap). Dim 2 is the
# "confounding" feature dropped at OOD. Dim 3 is shared noise.
_CLASS_MEANS = np.array([
    [-3.0, -1.0,  1.0, 0.0],   # cls 0, super_A
    [-3.0,  1.0, -1.0, 0.0],   # cls 1, super_A
    [ 3.0, -1.0,  1.0, 0.0],   # cls 2, super_B
    [ 3.0,  1.0, -1.0, 0.0],   # cls 3, super_B
], dtype=np.float32)


def _sample(n_per_class: int, rng: np.random.Generator,
            ood: bool = False) -> tuple[np.ndarray, np.ndarray]:
    xs = []
    ys = []
    for cls in range(NUM_CLASSES):
        x = rng.normal(loc=_CLASS_MEANS[cls], scale=0.5,
                       size=(n_per_class, DIM)).astype(np.float32)
        if ood:
            # Drop the confounding feature — paper's OOD construction.
            x[:, 2] = 0.0
        xs.append(x)
        ys.append(np.full(n_per_class, cls, dtype=np.int64))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def materialize(target_dir: Path) -> dict[str, str]:
    root = target_dir / "gaussian_mixture"
    root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed=42)
    train_x, train_y = _sample(N_TRAIN_PER_CLASS, rng, ood=False)
    id_test_x, id_test_y = _sample(N_ID_TEST_PER_CLASS, rng, ood=False)
    ood_test_x, ood_test_y = _sample(N_OOD_TEST_PER_CLASS, rng, ood=True)

    np.savez(
        root / "data.npz",
        train_x=train_x, train_y=train_y,
        id_test_x=id_test_x, id_test_y=id_test_y,
        ood_test_x=ood_test_x, ood_test_y=ood_test_y,
    )

    # Two-level WordNet-style hierarchy. LCA distance: 0 same-leaf, 1 same-super,
    # 2 different-super (paper uses information-content normalization but the
    # tree is the source of truth).
    hierarchy = {
        "root": "entity",
        "tree": {
            "entity": ["super_A", "super_B"],
            "super_A": ["class_0", "class_1"],
            "super_B": ["class_2", "class_3"],
            "class_0": [], "class_1": [], "class_2": [], "class_3": [],
        },
        "leaf_to_label": {
            "class_0": 0, "class_1": 1, "class_2": 2, "class_3": 3,
        },
    }
    hierarchy_path = root / "hierarchy.json"
    hierarchy_path.write_text(json.dumps(hierarchy, indent=2))

    return {
        "GAUSSIAN_MIX_PATH": str(root),
        "SYNTH_PATH": str(root),
        "DATA_DIR": str(root),
        "HIERARCHY_FILE": str(hierarchy_path),
    }
