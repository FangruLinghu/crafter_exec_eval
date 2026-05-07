"""
Fixture registry for the eval_v3 harness.

Each fixture is a small Python module exposing:

    FAMILY: str           # group label, e.g. "vision_classification"
    materialize(target_dir: Path) -> dict[str, str]

`materialize` writes synthetic data under `target_dir` and returns a dict
mapping env-var names to absolute paths the codebase can consume (e.g.
{"MNIST_PATH": "/.../mnist_tiny"}).

The harness merges those env vars into the subprocess environment when it
launches the codebase. Codebases that don't read those vars simply ignore
the fixture.

eval_v3 ships exactly the fixtures the three protocols need:

  - mnist_tiny           — for protocols/lbcs.yaml
  - cifar_multitask      — for protocols/self_expansion.yaml
  - gaussian_mixture     — for protocols/lca_on_the_line.yaml

Adding a new fixture:
  1. Drop a new file in this directory.
  2. Define `FAMILY: str` and `materialize`.
  3. Register it in REGISTRY / FAMILY below.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from .mnist_tiny import materialize as _mnist_tiny_mat, FAMILY as _mnist_tiny_fam
from .cifar_multitask import materialize as _cifar_multitask_mat, FAMILY as _cifar_multitask_fam
from .gaussian_mixture import materialize as _gaussian_mixture_mat, FAMILY as _gaussian_mixture_fam

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

REGISTRY: dict[str, Callable[[Path], dict[str, str]]] = {
    "mnist_tiny": _mnist_tiny_mat,
    "cifar_multitask": _cifar_multitask_mat,
    "gaussian_mixture": _gaussian_mixture_mat,
}

FAMILY: dict[str, str] = {
    "mnist_tiny": _mnist_tiny_fam,
    "cifar_multitask": _cifar_multitask_fam,
    "gaussian_mixture": _gaussian_mixture_fam,
}


def list_fixtures(family: str | None = None) -> list[str]:
    if family is None:
        return sorted(REGISTRY)
    return sorted(name for name, fam in FAMILY.items() if fam == family)


def materialize_fixture(name: str, target_dir: Path) -> dict[str, str]:
    if name not in REGISTRY:
        raise KeyError(f"unknown fixture: {name!r}; available: {list(REGISTRY)}")
    target_dir.mkdir(parents=True, exist_ok=True)
    return REGISTRY[name](target_dir)
