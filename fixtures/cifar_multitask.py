"""
CIFAR-100-shaped multi-task fixture for the SEMA (self-expansion) protocol.

SEMA is a continual learning method that splits a vision dataset into a
sequence of tasks (each task = a disjoint subset of classes) and trains a
frozen ViT + on-demand modular adapters across the sequence. The paper uses
CIFAR-100 with 5- or 10-task splits.

This fixture emits a tiny CIFAR-100-style ImageFolder split into 5 tasks of
2 classes each (10 classes total). 200 train images / 50 val images per
class is enough for a smoke pass; the protocol's pilot can use it directly.

Layout written under target_dir/cifar_multitask/:
  train/task_0/class_00/img_*.png
  train/task_0/class_01/img_*.png
  train/task_1/class_02/img_*.png
  ...
  val/task_0/class_00/img_*.png
  ...
  task_split.json    # {"num_tasks": 5, "classes_per_task": 2,
                     #  "task_0": [0, 1], "task_1": [2, 3], ...}

Returns env-var hints:
  CIFAR_PATH, CIFAR100_PATH, CIFAR_MULTITASK_PATH, DATA_DIR — all the root.
  TASK_SPLIT_FILE — absolute path to task_split.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image


FAMILY = "vision_classification"
NUM_TASKS = 5
CLASSES_PER_TASK = 2
NUM_CLASSES = NUM_TASKS * CLASSES_PER_TASK   # 10
TRAIN_PER_CLASS = 12
VAL_PER_CLASS = 4
H = W = 32
C = 3


def materialize(target_dir: Path) -> dict[str, str]:
    root = target_dir / "cifar_multitask"
    root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed=42)

    task_split: dict[str, object] = {
        "num_tasks": NUM_TASKS,
        "classes_per_task": CLASSES_PER_TASK,
        "num_classes": NUM_CLASSES,
    }

    for task_id in range(NUM_TASKS):
        cls_in_task = list(range(task_id * CLASSES_PER_TASK,
                                  (task_id + 1) * CLASSES_PER_TASK))
        task_split[f"task_{task_id}"] = cls_in_task
        for cls in cls_in_task:
            for split, n in (("train", TRAIN_PER_CLASS), ("val", VAL_PER_CLASS)):
                cls_dir = root / split / f"task_{task_id}" / f"class_{cls:02d}"
                cls_dir.mkdir(parents=True, exist_ok=True)
                for i in range(n):
                    arr = rng.integers(0, 256, size=(H, W, C), dtype=np.uint8)
                    Image.fromarray(arr, mode="RGB").save(
                        cls_dir / f"img_{i:04d}.png"
                    )

    split_path = root / "task_split.json"
    split_path.write_text(json.dumps(task_split, indent=2))

    return {
        "CIFAR_PATH": str(root),
        "CIFAR100_PATH": str(root),
        "CIFAR_MULTITASK_PATH": str(root),
        "DATA_DIR": str(root),
        "TASK_SPLIT_FILE": str(split_path),
    }
