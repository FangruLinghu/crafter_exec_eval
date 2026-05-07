"""
Deterministic codebase introspection for the eval harness.

Walks a generated repo and emits a CandidateSurface — the exhaustive set of
CLI flags, env vars, and config paths the codebase actually exposes. The
harness uses this to validate any LLM-suggested invocation strategy: a flag
not in CandidateSurface.flags is a hallucination and gets rejected.

Method-agnostic. Same code runs against every pipeline being evaluated.

Frameworks supported (best-effort, in priority order):
  - argparse (most common in our domain)
  - click (`@click.option`, `@click.command`)
  - hydra (`@hydra.main(...)` — config-driven, no fixed flag set)
  - shell scripts (token-scan for `--flag` literals and `$VAR`)
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# Public dataclass
# ---------------------------------------------------------------------------

@dataclass
class CandidateSurface:
    entrypoint: Path
    kind: str  # "shell" | "python_argparse" | "python_click" | "python_hydra" | "unknown"
    flags: set[str] = field(default_factory=set)
    env_vars: set[str] = field(default_factory=set)
    config_paths: list[str] = field(default_factory=list)
    help_text: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "entrypoint": str(self.entrypoint),
            "kind": self.kind,
            "flags": sorted(self.flags),
            "env_vars": sorted(self.env_vars),
            "config_paths": self.config_paths,
            "help_text": self.help_text,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Entrypoint discovery (mirrors run_eval.py to avoid circular import)
# ---------------------------------------------------------------------------

ENTRYPOINT_PRIORITY = [
    ("reproduce.sh", "shell"),
    ("run.sh", "shell"),
    ("scripts/run.sh", "shell"),
    ("main.py", "python_argparse"),
    ("run.py", "python_argparse"),
    ("train.py", "python_argparse"),
    ("eval.py", "python_argparse"),
    ("evaluate.py", "python_argparse"),
    ("demo.py", "python_argparse"),
]


def discover_entrypoint(repo: Path) -> tuple[Path | None, str | None]:
    for rel, kind in ENTRYPOINT_PRIORITY:
        p = repo / rel
        if p.exists() and p.is_file():
            return p, kind
    for p in sorted(repo.glob("*.py")):
        try:
            if "__main__" in p.read_text(errors="ignore"):
                return p, "python_argparse"
        except OSError:
            continue
    return None, None


# ---------------------------------------------------------------------------
# Argparse / click / hydra extraction (Python files)
# ---------------------------------------------------------------------------

def _extract_argparse_flags(tree: ast.AST) -> set[str]:
    """Find every `add_argument("--flag", ...)` call in the module."""
    flags: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute) or node.func.attr != "add_argument":
            continue
        for arg in node.args:
            val = _get_str_const(arg)
            if val and val.startswith("--"):
                flags.add(val)
            elif val and val.startswith("-") and len(val) == 2:
                flags.add(val)
    return flags


def _extract_click_options(tree: ast.AST) -> set[str]:
    """Find every `@click.option("--flag", ...)` decorator."""
    flags: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            call = dec if isinstance(dec, ast.Call) else None
            if call is None:
                continue
            func = call.func
            attr_name = (
                func.attr if isinstance(func, ast.Attribute)
                else func.id if isinstance(func, ast.Name) else ""
            )
            if attr_name not in ("option", "argument"):
                continue
            for arg in call.args:
                val = _get_str_const(arg)
                if val and val.startswith("--"):
                    flags.add(val)
    return flags


def _has_hydra_main(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            call = dec if isinstance(dec, ast.Call) else dec
            target = (
                call.func if isinstance(call, ast.Call) else call
            )
            if isinstance(target, ast.Attribute) and target.attr == "main":
                if isinstance(target.value, ast.Name) and target.value.id == "hydra":
                    return True
            if isinstance(target, ast.Name) and target.id == "hydra":
                return True
    return False


def _extract_env_var_reads(tree: ast.AST) -> set[str]:
    """Find `os.environ["X"]`, `os.environ.get("X")`, `os.getenv("X")`."""
    env_vars: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        # os.getenv("X")
        if isinstance(func, ast.Attribute) and func.attr == "getenv":
            if node.args:
                v = _get_str_const(node.args[0])
                if v:
                    env_vars.add(v)
        # os.environ.get("X")
        if isinstance(func, ast.Attribute) and func.attr == "get":
            if isinstance(func.value, ast.Attribute) and func.value.attr == "environ":
                if node.args:
                    v = _get_str_const(node.args[0])
                    if v:
                        env_vars.add(v)
    # os.environ["X"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Attribute) and node.value.attr == "environ":
                v = _get_str_const(node.slice)
                if v:
                    env_vars.add(v)
    return env_vars


def _get_str_const(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


# ---------------------------------------------------------------------------
# Shell-script extraction
# ---------------------------------------------------------------------------

_SHELL_FLAG_RE = re.compile(r"(?<![\w-])(--[a-zA-Z][\w-]*)")
_SHELL_VAR_RE = re.compile(r"\$\{?([A-Z][A-Z0-9_]*)\}?")
_SHELL_VAR_TEST_RE = re.compile(r'"\$([A-Z][A-Z0-9_]*)"\s*=\s*"')  # if [ "$X" = "..." ]


def _extract_shell_surface(text: str) -> tuple[set[str], set[str]]:
    flags = set(_SHELL_FLAG_RE.findall(text))
    env_vars = set(_SHELL_VAR_RE.findall(text)) | set(_SHELL_VAR_TEST_RE.findall(text))
    # Drop noise: short loop vars, well-known shell builtins.
    env_vars -= {"PATH", "HOME", "USER", "PWD", "OLDPWD", "SHELL", "TERM", "LANG"}
    return flags, env_vars


# ---------------------------------------------------------------------------
# Walk codebase for Python flags + env vars
# ---------------------------------------------------------------------------

def _walk_python_surface(repo: Path) -> tuple[set[str], set[str], bool, bool]:
    """Return (flags, env_vars, has_click, has_hydra) across all Python files."""
    flags: set[str] = set()
    env_vars: set[str] = set()
    has_click = False
    has_hydra = False

    skip_dirs = {"__pycache__", ".git", ".venv", "node_modules", "data", "checkpoints",
                 "logs", "results", "outputs", "figures"}
    for p in repo.rglob("*.py"):
        # Skip vendor / output dirs at any depth.
        parts = set(p.relative_to(repo).parts)
        if parts & skip_dirs:
            continue
        try:
            tree = ast.parse(p.read_text(errors="ignore"))
        except (SyntaxError, OSError):
            continue
        flags |= _extract_argparse_flags(tree)
        click_flags = _extract_click_options(tree)
        if click_flags:
            has_click = True
            flags |= click_flags
        if _has_hydra_main(tree):
            has_hydra = True
        env_vars |= _extract_env_var_reads(tree)
    return flags, env_vars, has_click, has_hydra


# ---------------------------------------------------------------------------
# --help probe
# ---------------------------------------------------------------------------

def _try_help(entrypoint: Path, kind: str, timeout_s: int = 10) -> str:
    if kind == "shell":
        return ""  # shell scripts rarely implement --help; risky to invoke
    cmd = [sys.executable, str(entrypoint), "--help"]
    try:
        proc = subprocess.run(
            cmd, cwd=entrypoint.parent, capture_output=True, text=True,
            timeout=timeout_s,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return ""
    return (proc.stdout or "") + (proc.stderr or "")


def _flags_from_help(text: str) -> set[str]:
    return set(re.findall(r"(?<![\w-])(--[a-zA-Z][\w-]*)", text))


# ---------------------------------------------------------------------------
# Config-file discovery
# ---------------------------------------------------------------------------

CONFIG_GLOBS = ["config.yaml", "config.yml", "configs/*.yaml", "configs/*.yml",
                "configs/*.json", "*.cfg", "pyproject.toml"]


def _find_configs(repo: Path) -> list[str]:
    out: list[str] = []
    for pat in CONFIG_GLOBS:
        for p in repo.glob(pat):
            if p.is_file():
                out.append(str(p.relative_to(repo)))
    return out


# ---------------------------------------------------------------------------
# Top-level entry
# ---------------------------------------------------------------------------

def discover_candidate_surfaces(repo: Path) -> CandidateSurface:
    ep, kind_hint = discover_entrypoint(repo)
    if ep is None:
        return CandidateSurface(
            entrypoint=Path(""), kind="unknown",
            notes=["no entrypoint discovered (§3 priority list exhausted)"],
        )

    flags: set[str] = set()
    env_vars: set[str] = set()
    notes: list[str] = []

    # Always sweep all Python files in the repo, regardless of entrypoint kind:
    # the orchestrator may be a shell script that calls main.py.
    py_flags, py_envs, has_click, has_hydra = _walk_python_surface(repo)
    flags |= py_flags
    env_vars |= py_envs

    # Shell entrypoint: also pull --flag / $VAR tokens from the script text.
    if kind_hint == "shell":
        try:
            text = ep.read_text(errors="ignore")
        except OSError:
            text = ""
        sh_flags, sh_envs = _extract_shell_surface(text)
        flags |= sh_flags
        env_vars |= sh_envs

    # --help fallback for Python entrypoints (cheap: 10s cap).
    help_text = _try_help(ep, kind_hint or "unknown") if kind_hint != "shell" else ""
    if help_text:
        flags |= _flags_from_help(help_text)
        notes.append(f"--help succeeded ({len(help_text)} chars)")

    # Decide kind precisely.
    if has_hydra:
        kind = "python_hydra"
        notes.append("Hydra detected; flags here are hydra-style overrides "
                     "(not added_argument) — empty flag set is normal.")
    elif has_click:
        kind = "python_click"
    elif kind_hint == "shell":
        kind = "shell"
    elif flags:
        kind = "python_argparse"
    else:
        kind = "unknown"

    # Trim known-noise flags that aren't real CLI flags.
    flags = {f for f in flags if len(f) >= 3 and not f.startswith("---")}

    return CandidateSurface(
        entrypoint=ep, kind=kind,
        flags=flags, env_vars=env_vars,
        config_paths=_find_configs(repo),
        help_text=help_text,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# CLI for inspection / debugging
# ---------------------------------------------------------------------------

def _main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, type=Path)
    args = ap.parse_args()
    if not args.repo.is_dir():
        sys.exit(f"--repo not a directory: {args.repo}")
    cs = discover_candidate_surfaces(args.repo.resolve())
    import json
    print(json.dumps(cs.to_dict(), indent=2))


if __name__ == "__main__":
    _main()
