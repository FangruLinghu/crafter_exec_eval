"""
Method-agnostic execution-readiness evaluator (Plan-Probe-Extract).

Pipeline:
  1. Probe (deterministic): walk the codebase, emit CandidateSurface
     (real argparse flags, env vars, configs).
  2. Plan (bounded LLM, harness-validated): MiniMax returns a StrategyPlan
     restricted to flags/env from the surface. Hallucinations rejected.
  3. Materialize fixtures, if any (harness-side, never the wrapper).
  4. Execute: direct subprocess.run of <entrypoint> + plan.argv with plan.env.
     No shell wrapper. Output captured under wrapper_dir/raw/.
  5. Extract (harness-side): scan raw/ + codebase output dirs for new files,
     run heuristic + LLM Schema Mapper, write wrapper_dir/outputs/metrics.json
     ourselves.
  6. Predicate evaluated against the harness-written metrics.json.

The wrapper has zero opportunity to invent metric values: it never writes the
file the predicate evaluates against.

Usage:
    python eval_v3/run_eval.py \
        --repo data/output/<model>/<run>/codebase \
        --protocol eval_v3/protocols/lbcs.yaml \
        --method ours_merged
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from eval_v3.fixtures import materialize_fixture  # noqa: E402
from eval_v3.metric_mapper import extract_metrics, patterns_from_protocol  # noqa: E402
from eval_v3.probe import CandidateSurface, discover_candidate_surfaces  # noqa: E402
from eval_v3.wrapper_generator import StrategyPlan, generate_strategy  # noqa: E402


# ---------------------------------------------------------------------------
# Subprocess execution
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    launched: bool
    completed: bool
    exit_code: int | None
    timed_out: bool
    wall_time_s: float
    stdout_tail: str
    stderr_tail: str
    stdout_path: Path | None = None
    stderr_path: Path | None = None


def _build_entrypoint_cmd(entrypoint: Path, kind: str) -> list[str]:
    if kind == "shell" or entrypoint.suffix == ".sh":
        return ["bash", str(entrypoint)]
    return [sys.executable, str(entrypoint)]


def run_strategy(
    plan: StrategyPlan,
    mode: str,
    repo: Path,
    surface: CandidateSurface,
    wrapper_dir: Path,
    timeout_s: int,
) -> RunResult:
    """Direct subprocess invocation of <entrypoint> + argv with env, no shell wrapper."""
    stage = plan.smoke if mode == "smoke" else plan.pilot
    raw_dir = wrapper_dir / "raw" / mode
    raw_dir.mkdir(parents=True, exist_ok=True)

    fixture_env: dict[str, str] = {}
    if stage.fixture:
        fixture_env = materialize_fixture(stage.fixture, wrapper_dir / "fixtures")

    cmd = _build_entrypoint_cmd(surface.entrypoint, surface.kind) + list(stage.argv)
    env = os.environ.copy()
    env.update(fixture_env)
    env.update(stage.env)

    stdout_path = raw_dir / "stdout.log"
    stderr_path = raw_dir / "stderr.log"

    start = time.monotonic()
    try:
        with stdout_path.open("w") as out_f, stderr_path.open("w") as err_f:
            proc = subprocess.run(
                cmd, cwd=repo, env=env, timeout=timeout_s,
                stdout=out_f, stderr=err_f, text=True,
            )
    except FileNotFoundError as e:
        return RunResult(False, False, None, False, time.monotonic() - start,
                         "", str(e), stdout_path, stderr_path)
    except subprocess.TimeoutExpired:
        return RunResult(
            launched=True, completed=False, exit_code=None, timed_out=True,
            wall_time_s=time.monotonic() - start,
            stdout_tail=_tail_file(stdout_path, 4000),
            stderr_tail=_tail_file(stderr_path, 4000),
            stdout_path=stdout_path, stderr_path=stderr_path,
        )

    return RunResult(
        launched=True, completed=True, exit_code=proc.returncode, timed_out=False,
        wall_time_s=time.monotonic() - start,
        stdout_tail=_tail_file(stdout_path, 4000),
        stderr_tail=_tail_file(stderr_path, 4000),
        stdout_path=stdout_path, stderr_path=stderr_path,
    )


def _tail_file(p: Path, n_chars: int) -> str:
    try:
        s = p.read_text(errors="ignore")
    except OSError:
        return ""
    return s[-n_chars:]


# ---------------------------------------------------------------------------
# Artifact discovery (harness-side, post-execution)
# ---------------------------------------------------------------------------

CODEBASE_OUTPUT_DIRS = ["results", "outputs", "logs", "checkpoints",
                       "figures", "runs", "experiments"]


def snapshot_files(repo: Path, wrapper_dir: Path) -> set[Path]:
    """Capture the (mtime, path) pairs of relevant output dirs before a run."""
    out: set[Path] = set()
    for d in CODEBASE_OUTPUT_DIRS:
        sub = repo / d
        if sub.is_dir():
            out |= {p for p in sub.rglob("*") if p.is_file()}
    raw_root = wrapper_dir / "raw"
    if raw_root.is_dir():
        out |= {p for p in raw_root.rglob("*") if p.is_file()}
    return out


def discover_new_artifacts(
    repo: Path, wrapper_dir: Path, before: set[Path], started_ts: float,
) -> list[Path]:
    """Files created or modified after the run started, in known output dirs.

    Returns: any file in CODEBASE_OUTPUT_DIRS that either (a) wasn't in `before`,
    or (b) has mtime ≥ started_ts (overwrites count). Plus everything under
    wrapper_dir/raw/.
    """
    new_files: set[Path] = set()
    before_resolved = {p.resolve() for p in before}
    for d in CODEBASE_OUTPUT_DIRS:
        sub = repo / d
        if not sub.is_dir():
            continue
        for p in sub.rglob("*"):
            if not p.is_file():
                continue
            rp = p.resolve()
            if rp not in before_resolved or p.stat().st_mtime >= started_ts - 1:
                new_files.add(rp)
    raw_root = wrapper_dir / "raw"
    if raw_root.is_dir():
        for p in raw_root.rglob("*"):
            if p.is_file():
                new_files.add(p.resolve())
    return sorted(new_files)


# ---------------------------------------------------------------------------
# Predicate
# ---------------------------------------------------------------------------

def _eval_assertion_list(assertions, data):
    """Evaluate a list of assertion expressions against `data`. Returns failures."""
    safe_globals = {
        "__builtins__": {},
        "math": math, "isinstance": isinstance,
        "float": float, "int": int, "str": str, "len": len, "abs": abs,
        "dict": dict, "list": list, "tuple": tuple, "bool": bool,
        "min": min, "max": max, "sum": sum, "all": all, "any": any,
    }
    failures = []
    for expr in assertions:
        try:
            ok = bool(eval(expr, safe_globals, {"data": data}))
        except Exception as e:
            failures.append(f"{expr!r} raised {type(e).__name__}: {e}")
            continue
        if not ok:
            failures.append(f"{expr!r} returned False")
    return failures


def evaluate_predicate(
    metrics: dict[str, dict],  # {key: {value, source, path, method}}
    predicate: dict | None,
) -> tuple[bool, list[str], dict]:
    """
    Evaluate the paper-level predicate against the harness-extracted metrics.

    v2 splits assertions into two layers (per the M5→M6→M7 design):
      - liveness_assertions: == v1 M6 (existence + sane range of clean_acc / train_loss)
      - contribution_assertions: == v2 M7 (paper's contribution-direction invariant)

    If the protocol uses the legacy `assertions:` flat list, all checks are
    treated as liveness (so old protocols still work; the codebase reaches
    M6 if all pass; M7 not promotable).

    Returns (combined_passed, all_failures, data) for backward compatibility.
    Use evaluate_predicate_layered() for the M6/M7 split.
    """
    layered = evaluate_predicate_layered(metrics, predicate)
    return (layered["m6_pass"] and layered["m7_pass"]),\
           layered["liveness_failures"] + layered["contribution_failures"],\
           layered["data"]


def evaluate_predicate_layered(
    metrics: dict[str, dict],
    predicate: dict | None,
) -> dict:
    """
    Layered evaluation:
      m6_pass = all liveness_assertions pass
      m7_pass = m6_pass AND all contribution_assertions pass

    Returns a dict with keys: data, liveness_failures, contribution_failures,
    m6_pass, m7_pass.
    """
    data = {k: v["value"] for k, v in metrics.items()}
    if not predicate:
        return {"data": data, "liveness_failures": [], "contribution_failures": [],
                "m6_pass": True, "m7_pass": True}

    liveness = predicate.get("liveness_assertions") or predicate.get("assertions") or []
    contribution = predicate.get("contribution_assertions") or []

    lf = _eval_assertion_list(liveness, data)
    m6 = (len(lf) == 0)
    cf = _eval_assertion_list(contribution, data) if m6 else \
         [f"{e!r} skipped (M6 prerequisite failed)" for e in contribution]
    m7 = m6 and (len(cf) == 0)
    return {"data": data, "liveness_failures": lf, "contribution_failures": cf,
            "m6_pass": m6, "m7_pass": m7}


# ---------------------------------------------------------------------------
# §9 error categorisation
# ---------------------------------------------------------------------------

def categorise_errors(text: str, rules: list[dict]) -> list[str]:
    found: list[str] = []
    for rule in rules:
        name = rule["name"]
        for pat in rule.get("patterns", []):
            if re.search(pat, text, re.IGNORECASE | re.MULTILINE):
                if name not in found:
                    found.append(name)
                break
    return found


# ---------------------------------------------------------------------------
# §7 milestone classification
# ---------------------------------------------------------------------------

def classify_milestone(
    entrypoint_found: bool,
    smoke: RunResult | None,
    smoke_outputs_present: bool,
    pilot: RunResult | None,
    pilot_predicate_pass: bool,
    pilot_m6_pass: bool | None = None,
    pilot_m7_pass: bool | None = None,
) -> tuple[str, int, str | None]:
    """Classify execution milestone (v2 7-level scale).

    M0–M5 same as v1. v2 splits the v1 M6 into:
      M6 = pilot emits liveness predicate keys (clean_accuracy, train_loss) with
           valid finite values in (0, 1] / >0 — equivalent to v1's M6.
      M7 = M6 plus paper's contribution-direction invariant satisfies (the
           method-vs-baseline numbers required by v2 protocol).

    For backward compatibility, callers can pass `pilot_predicate_pass` only
    (legacy single-layer); we then return M6 if it passes (no M7 promotion).
    """
    if not entrypoint_found:
        return "M0", 0, "no entrypoint found"
    if smoke is None or not smoke.launched:
        return "M1", 1, "M2: did not launch"
    immediate_fail = (
        smoke.completed and smoke.exit_code not in (0, None) and smoke.wall_time_s < 2.0
    )
    if immediate_fail:
        return "M1", 1, "M2: immediate launch failure"
    if not smoke.completed or smoke.timed_out:
        return "M2", 2, "M3: smoke did not finish within timeout"
    if not smoke_outputs_present:
        return "M3", 3, "M4: no smoke outputs produced"
    if pilot is None or not pilot.launched or not pilot.completed or pilot.timed_out:
        return "M4", 4, "M5: pilot did not finish within timeout"

    # v2 layered: prefer m6_pass / m7_pass when supplied
    if pilot_m6_pass is None:
        pilot_m6_pass = pilot_predicate_pass
    if pilot_m7_pass is None:
        pilot_m7_pass = pilot_predicate_pass

    if not pilot_m6_pass:
        return "M5", 5, "M6: pilot produced no non-trivial signal (liveness predicate failed)"
    if not pilot_m7_pass:
        return "M6", 6, "M7: pilot satisfied liveness but failed paper-contribution invariant"
    return "M7", 7, None


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------

@dataclass
class Report:
    paper_id: str
    method: str
    repo_path: str
    wrapper_dir: str
    candidate_surface: dict[str, Any] = field(default_factory=dict)
    strategy_plan: dict[str, Any] = field(default_factory=dict)
    smoke_test: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    pilot_experiment: dict[str, Any] = field(default_factory=dict)
    execution_milestone: dict[str, Any] = field(default_factory=dict)
    root_cause_errors: dict[str, Any] = field(default_factory=dict)


def evaluate(
    repo: Path,
    protocol: dict,
    method: str,
    error_rules: list[dict],
    wrapper_dir: Path,
    regenerate_plan: bool = False,
) -> Report:
    paper_id = protocol["paper_id"]
    rep = Report(paper_id=paper_id, method=method, repo_path=str(repo),
                 wrapper_dir=str(wrapper_dir))

    # --- 1. Probe ---
    surface = discover_candidate_surfaces(repo)
    rep.candidate_surface = surface.to_dict()
    if surface.entrypoint == Path(""):
        rep.execution_milestone = {"highest_milestone": "M0", "milestone_score": 0,
                                    "failure_point": "no entrypoint"}
        rep.root_cause_errors = {"total": 1, "categories": ["missing_file_or_config"],
                                  "first_failure": "missing_file_or_config"}
        return rep

    # --- 2. Plan ---
    plan = generate_strategy(surface, protocol, wrapper_dir, force=regenerate_plan)
    rep.strategy_plan = plan.to_dict()

    # --- 3. Smoke ---
    smoke_cfg = protocol.get("smoke", {}) or {}
    smoke_started = time.time()
    snap_before_smoke = snapshot_files(repo, wrapper_dir)
    smoke = run_strategy(plan, "smoke", repo, surface, wrapper_dir,
                         int(smoke_cfg.get("timeout_s", 600)))
    # discover_new_artifacts already filters by (not-in-before OR mtime >= started).
    # Do not re-filter — that would drop overwrites of existing files (e.g. a metrics
    # JSON that smoke wrote and pilot overwrote in place).
    smoke_artifacts = discover_new_artifacts(
        repo, wrapper_dir, snap_before_smoke, smoke_started,
    )
    smoke_outputs_present = any(p.stat().st_size > 0 for p in smoke_artifacts if p.exists())

    rep.smoke_test = {
        "launched": smoke.launched, "completed": smoke.completed,
        "exit_code": smoke.exit_code, "timeout": smoke.timed_out,
        "resource_failure": False,
        "pass": smoke.completed and smoke.exit_code == 0 and smoke_outputs_present,
        "wall_time_s": round(smoke.wall_time_s, 2),
        "failure_summary": _summarise_failure(smoke),
    }
    rep.artifacts = {
        # §10-template-compatible fields. Our design does not pre-declare a
        # mandatory artifact list (that decision was a fairness response to
        # baselines having different output conventions); we report 0 mandatory
        # required and use `outputs_present_after_smoke` as the pass signal.
        "mandatory_total": 0,
        "mandatory_found": 0,
        "mandatory_missing": [],
        "artifact_presence_ratio": 1.0 if smoke_outputs_present else 0.0,
        "pass": smoke_outputs_present,
        # Extras (richer than §10 asks for):
        "outputs_present_after_smoke": smoke_outputs_present,
        "n_smoke_artifacts": len(smoke_artifacts),
        "smoke_artifacts_sample": [str(p.relative_to(repo) if str(p).startswith(str(repo))
                                       else p.relative_to(wrapper_dir))
                                   for p in smoke_artifacts[:20]],
    }

    # --- 4. Pilot ---
    pilot_cfg = protocol.get("pilot", {}) or {}
    pilot_run: RunResult | None = None
    pilot_pred_pass = False
    pilot_m6_pass = False
    pilot_m7_pass = False
    pred_failures: list[str] = []
    extracted: dict[str, dict] = {}
    pilot_artifacts: list[Path] = []

    if pilot_cfg:
        pilot_started = time.time()
        snap_before_pilot = snapshot_files(repo, wrapper_dir)
        pilot_run = run_strategy(plan, "pilot", repo, surface, wrapper_dir,
                                  int(pilot_cfg.get("timeout_s", 1800)))
        pilot_artifacts = discover_new_artifacts(
            repo, wrapper_dir, snap_before_pilot, pilot_started,
        )
        # Filter to candidate JSONs for metric extraction.
        json_candidates = [p for p in pilot_artifacts if p.suffix.lower() == ".json"]
        # Extract metrics — harness-side, NOT wrapper-side.
        # v2: predicate.required_outputs declares per-paper canonical keys + regex aliases.
        predicate_keys = _required_keys(pilot_cfg.get("success_predicate", {}))
        patterns_by_key = patterns_from_protocol(pilot_cfg.get("success_predicate"))
        if json_candidates and predicate_keys:
            extracted = extract_metrics(json_candidates, predicate_keys, patterns_by_key)

        # Harness writes the predicate-evaluated file itself.
        outputs_dir = wrapper_dir / "outputs"
        outputs_dir.mkdir(exist_ok=True)
        metrics_path = outputs_dir / "metrics.json"
        metrics_dump = {k: v["value"] for k, v in extracted.items()}
        metrics_dump["_extraction_log"] = {k: {kk: vv for kk, vv in v.items() if kk != "value"}
                                           for k, v in extracted.items()}
        metrics_path.write_text(json.dumps(metrics_dump, indent=2, default=str))

        layered = evaluate_predicate_layered(extracted, pilot_cfg.get("success_predicate"))
        pilot_m6_pass = layered["m6_pass"]
        pilot_m7_pass = layered["m7_pass"]
        pilot_pred_pass = pilot_m6_pass and pilot_m7_pass
        pred_failures = layered["liveness_failures"] + layered["contribution_failures"]

        rep.pilot_experiment = {
            "launched": pilot_run.launched, "completed": pilot_run.completed,
            "exit_code": pilot_run.exit_code, "timeout": pilot_run.timed_out,
            "wall_time_s": round(pilot_run.wall_time_s, 2),
            # §10-template-compliant fields:
            "metrics_produced": bool(extracted),
            "artifacts_produced": len(pilot_artifacts) > 0,
            "non_trivial_signal": pilot_pred_pass,
            "pass": pilot_pred_pass,
            "metric_summary": metrics_dump,
            # v2 layered milestones:
            "m6_liveness_pass": pilot_m6_pass,
            "m7_contribution_pass": pilot_m7_pass,
            "liveness_failures": layered["liveness_failures"],
            "contribution_failures": layered["contribution_failures"],
            # Extras:
            "n_pilot_artifacts": len(pilot_artifacts),
            "n_json_candidates": len(json_candidates),
            "extracted_metrics": metrics_dump,
            "predicate_failures": pred_failures,
            "metrics_file": str(metrics_path.relative_to(wrapper_dir)),
        }

    # --- 5. Milestone ---
    label, score, fp = classify_milestone(
        entrypoint_found=True, smoke=smoke,
        smoke_outputs_present=smoke_outputs_present,
        pilot=pilot_run, pilot_predicate_pass=pilot_pred_pass,
        pilot_m6_pass=pilot_m6_pass if pilot_run else None,
        pilot_m7_pass=pilot_m7_pass if pilot_run else None,
    )
    rep.execution_milestone = {
        "highest_milestone": label, "milestone_score": score, "failure_point": fp,
    }

    # --- 6. Errors ---
    blob = "\n".join([
        smoke.stdout_tail, smoke.stderr_tail,
        (pilot_run.stdout_tail if pilot_run else ""),
        (pilot_run.stderr_tail if pilot_run else ""),
    ])
    cats = categorise_errors(blob, error_rules)
    rep.root_cause_errors = {
        "total": len(cats),
        "categories": cats,
        "first_failure": cats[0] if cats else None,
    }
    return rep


def _summarise_failure(r: RunResult) -> str | None:
    if r.timed_out:
        return f"timed out after {r.wall_time_s:.1f}s"
    if not r.completed:
        return f"did not complete: {r.stderr_tail[:200]}"
    if r.exit_code != 0:
        return f"exit_code={r.exit_code}: {r.stderr_tail[:200]}"
    return None


def _required_keys(predicate: dict) -> list[str]:
    """Extract the canonical metric keys the predicate references.

    v2 prefers the explicit `required_outputs` mapping (dict or list). Falls
    back to scanning `assertions` for `data['key']` / `'key' in data` mentions
    so legacy v1 protocols still work.
    """
    if not predicate:
        return []
    keys: set[str] = set()
    ro = predicate.get("required_outputs")
    if isinstance(ro, dict):
        keys.update(ro.keys())
    elif isinstance(ro, list):
        keys.update(ro)
    for expr in predicate.get("assertions", []) or []:
        for m in re.finditer(r"data\['(\w+)'\]|data\[\"(\w+)\"\]", expr):
            keys.add(m.group(1) or m.group(2))
        for m in re.finditer(r"'(\w+)'\s*in\s*data|\"(\w+)\"\s*in\s*data", expr):
            keys.add(m.group(1) or m.group(2))
    return sorted(keys)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--protocol", required=True, type=Path)
    ap.add_argument("--method", required=True)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--error-rules", type=Path,
                    default=Path(__file__).parent / "error_categories.yaml")
    ap.add_argument("--wrapper-dir", type=Path, default=None)
    ap.add_argument("--regenerate-plan", action="store_true")
    args = ap.parse_args()

    if not args.repo.is_dir():
        sys.exit(f"--repo not a directory: {args.repo}")
    if not args.protocol.is_file():
        sys.exit(f"--protocol not found: {args.protocol}")

    protocol = yaml.safe_load(args.protocol.read_text())
    error_rules = yaml.safe_load(args.error_rules.read_text()).get("categories", [])

    wrapper_dir = args.wrapper_dir or (
        Path(__file__).parent / "wrappers" / f"{protocol['paper_id']}__{args.method}"
    )

    rep = evaluate(
        repo=args.repo.resolve(), protocol=protocol, method=args.method,
        error_rules=error_rules, wrapper_dir=wrapper_dir.resolve(),
        regenerate_plan=args.regenerate_plan,
    )

    out_path = args.output or (
        Path(__file__).parent / "results" / f"{rep.paper_id}__{args.method}.yaml"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(rep.__dict__, sort_keys=False))

    print(f"wrote {out_path}")
    print(f"  milestone: {rep.execution_milestone['highest_milestone']} "
          f"(score {rep.execution_milestone['milestone_score']})")
    if rep.execution_milestone.get("failure_point"):
        print(f"  failure_point: {rep.execution_milestone['failure_point']}")
    if rep.strategy_plan.get("rejected_hallucinations"):
        print(f"  rejected_hallucinations: {rep.strategy_plan['rejected_hallucinations']}")


if __name__ == "__main__":
    main()
