"""
LLM-driven Strategy Planner for the eval harness.

The LLM is NOT allowed to write executable code. It returns a strict-schema
StrategyPlan describing how to invoke the codebase's discovered entrypoint
for smoke and pilot. The harness validates every flag and env-var key against
the deterministic CandidateSurface produced by `eval/probe.py` — hallucinated
flags are rejected before any subprocess runs.

The harness, not the LLM, materializes fixtures from `eval/fixtures/` and
extracts metrics from the codebase's outputs. Cheating via wrapper-side
synthesized JSONs is structurally impossible: the wrapper has no chance to
write a metrics file.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.utils.llm_client import call_minimax, set_backend  # noqa: E402

from eval_v3.fixtures import list_fixtures  # noqa: E402
from eval_v3.probe import CandidateSurface  # noqa: E402


# ---------------------------------------------------------------------------
# StrategyPlan dataclass
# ---------------------------------------------------------------------------

@dataclass
class StagePlan:
    argv: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    fixture: str | None = None


@dataclass
class StrategyPlan:
    rationale: str
    smoke: StagePlan
    pilot: StagePlan
    rejected_hallucinations: list[str] = field(default_factory=list)
    fallback_used: bool = False

    def to_dict(self) -> dict:
        return {
            "rationale": self.rationale,
            "smoke": {"argv": self.smoke.argv, "env": self.smoke.env, "fixture": self.smoke.fixture},
            "pilot": {"argv": self.pilot.argv, "env": self.pilot.env, "fixture": self.pilot.fixture},
            "rejected_hallucinations": self.rejected_hallucinations,
            "fallback_used": self.fallback_used,
        }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

# Common shrinkage env vars the harness lets through even if not in surface.
SHRINKAGE_ENV_ALLOWLIST = {
    "EPOCHS", "BATCH_SIZE", "MAX_STEPS", "DEBUG", "SMOKE", "PILOT", "QUICK",
    "DRY_RUN", "TINY", "NUM_WORKERS", "PYTHONHASHSEED", "CUDA_VISIBLE_DEVICES",
}


@dataclass
class _ValidationResult:
    valid: bool
    rejected_flags: list[str]
    rejected_env: list[str]
    rejected_fixtures: list[str]
    notes: list[str]


def _validate_argv_flags(argv: list[str], surface: CandidateSurface) -> tuple[list[str], list[str]]:
    """
    Walk argv as `[token, value, token, value, ...]`. Tokens starting with `-`
    are flags and must appear in surface.flags. Non-flag tokens are values
    (allowed). Returns (flag_tokens_seen, rejected_flags).
    """
    seen: list[str] = []
    rejected: list[str] = []
    for tok in argv:
        if not isinstance(tok, str):
            rejected.append(repr(tok))
            continue
        if tok.startswith("--") or (tok.startswith("-") and len(tok) == 2):
            seen.append(tok)
            if surface.flags and tok not in surface.flags:
                rejected.append(tok)
    return seen, rejected


def validate_plan(plan: StrategyPlan, surface: CandidateSurface) -> _ValidationResult:
    rejected_flags: list[str] = []
    rejected_env: list[str] = []
    rejected_fixtures: list[str] = []
    notes: list[str] = []

    for stage_name, stage in (("smoke", plan.smoke), ("pilot", plan.pilot)):
        _, bad = _validate_argv_flags(stage.argv, surface)
        if bad:
            rejected_flags.extend(f"{stage_name}:{f}" for f in bad)
        for k in stage.env:
            if surface.env_vars and k not in surface.env_vars and k not in SHRINKAGE_ENV_ALLOWLIST:
                rejected_env.append(f"{stage_name}:{k}")
        if stage.fixture and stage.fixture not in list_fixtures():
            rejected_fixtures.append(f"{stage_name}:{stage.fixture}")

    valid = not (rejected_flags or rejected_env or rejected_fixtures)
    if surface.kind == "python_hydra":
        notes.append("Hydra entrypoint — surface.flags is intentionally permissive; "
                     "validation skipped for hydra overrides.")
    return _ValidationResult(valid=valid, rejected_flags=rejected_flags,
                              rejected_env=rejected_env, rejected_fixtures=rejected_fixtures,
                              notes=notes)


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You write a StrategyPlan describing how to invoke a paper-to-code
repo's discovered entrypoint for a smoke run and a pilot run. You DO NOT write code.
You DO NOT use tools. Reply with a single JSON object — no prose, no markdown.

YOUR OUTPUT JSON SCHEMA:
{
  "rationale": "1-2 sentence explanation of the chosen flags + env",
  "smoke": {
    "argv":    ["<flag>", "<value>", ...],
    "env":     {"VAR": "value"},
    "fixture": "<fixture_name>" | null
  },
  "pilot": {
    "argv":    ["<flag>", "<value>", ...],
    "env":     {"VAR": "value"},
    "fixture": "<fixture_name>" | null
  }
}

ABSOLUTE RULES:
- Every flag in argv MUST appear in CANDIDATE_SURFACE.flags below. The harness
  will reject and re-prompt if you invent a flag.
- Every env var key MUST appear in CANDIDATE_SURFACE.env_vars OR be one of:
  EPOCHS, BATCH_SIZE, MAX_STEPS, DEBUG, SMOKE, PILOT, QUICK, DRY_RUN, TINY,
  NUM_WORKERS, PYTHONHASHSEED, CUDA_VISIBLE_DEVICES.
- `fixture` MUST be a name from AVAILABLE_FIXTURES below or null.
- DO NOT pass `--devices cpu` or any non-numeric --devices value. The codebase
  may forward args.devices to CUDA_VISIBLE_DEVICES verbatim. If you want CPU,
  set CUDA_VISIBLE_DEVICES="" in env.
- DO NOT mask failures. Just pick flags and env. The harness invokes directly.

GOAL:
- smoke = minimal init+forward path, ≤ 10 minutes wall time. Prefer flags that
  reduce work (--smoke if available, --epochs 1, --batch-size 2, etc.).
- pilot = small but real run, ≤ 30 minutes. Should produce numeric metrics in
  some output file (the harness will scan and extract).
"""


def _build_user_prompt(
    paper_id: str,
    title: str,
    surface: CandidateSurface,
    smoke_intent: str,
    pilot_intent: str,
    fixture_family: str | None,
    extra_blocks: str,
    prior_violation: str | None = None,
) -> str:
    fixtures = list_fixtures(fixture_family) if fixture_family else list_fixtures()
    surface_dump = json.dumps({
        "entrypoint": str(surface.entrypoint),
        "kind": surface.kind,
        "flags": sorted(surface.flags)[:200],
        "env_vars": sorted(surface.env_vars),
        "config_paths": surface.config_paths,
        "notes": surface.notes,
    }, indent=2)
    pieces = [
        f"## paper\n{paper_id} — {title}",
        f"## CANDIDATE_SURFACE\n```json\n{surface_dump}\n```",
        f"## AVAILABLE_FIXTURES\n{fixtures}",
        f"## fixture_family\n{fixture_family or '(unspecified — pick any compatible)'}",
        f"## smoke_intent\n{smoke_intent}",
        f"## pilot_intent\n{pilot_intent}",
        extra_blocks,
    ]
    if prior_violation:
        pieces.append(
            f"## prior validation failure\n"
            f"Your previous reply violated the rules: {prior_violation}\n"
            f"Re-emit the JSON, this time using ONLY flags/env from CANDIDATE_SURFACE."
        )
    pieces.append("Now produce the StrategyPlan JSON.")
    return "\n\n".join(pieces)


def _parse_json_object(text: str) -> dict:
    text = re.sub(r"<minimax:[^>]*>.*?</minimax:[^>]*>", "", text, flags=re.DOTALL)
    text = re.sub(r"</?invoke[^>]*>", "", text)
    text = text.strip()
    fence = re.match(r"^```(?:json)?\s*\n(.*?)\n```\s*$", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    if start == -1:
        raise ValueError(f"no JSON object: {text[:200]!r}")
    depth = 0; in_str = False; escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape: escape = False; continue
        if ch == "\\" and in_str: escape = True; continue
        if ch == '"': in_str = not in_str; continue
        if in_str: continue
        if ch == "{": depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError(f"unbalanced JSON: {text[:200]!r}")


def _spec_to_plan(spec: dict) -> StrategyPlan:
    def _stage(d: dict | None) -> StagePlan:
        d = d or {}
        argv = [str(x) for x in (d.get("argv") or [])]
        env = {str(k): str(v) for k, v in (d.get("env") or {}).items()}
        fix = d.get("fixture")
        return StagePlan(argv=argv, env=env,
                          fixture=str(fix) if fix else None)
    return StrategyPlan(
        rationale=str(spec.get("rationale", "")),
        smoke=_stage(spec.get("smoke")),
        pilot=_stage(spec.get("pilot")),
    )


# ---------------------------------------------------------------------------
# Cache key
# ---------------------------------------------------------------------------

def _cache_key(surface: CandidateSurface, protocol_text: str) -> str:
    h = hashlib.sha256()
    h.update(protocol_text.encode("utf-8"))
    h.update(b"\x00")
    h.update(json.dumps(surface.to_dict(), sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------

async def _call_planner(prompt_user: str) -> str:
    set_backend("minimax")
    return await call_minimax(
        messages=[{"role": "user", "content": prompt_user}],
        system=SYSTEM_PROMPT, max_tokens=2048, temperature=0.1,
        stage="eval_planner",
    )


def generate_strategy(
    surface: CandidateSurface,
    protocol: dict,
    wrapper_dir: Path,
    extra_blocks: str = "",
    force: bool = False,
) -> StrategyPlan:
    """Produce a validated StrategyPlan for (repo, protocol). Cached on hash."""
    wrapper_dir.mkdir(parents=True, exist_ok=True)
    log_path = wrapper_dir / "strategy_plan.json"

    smoke_intent = (protocol.get("smoke") or {}).get("intent", "").strip()
    pilot_intent = (protocol.get("pilot") or {}).get("intent", "").strip()
    family = protocol.get("fixture_family")

    protocol_text = json.dumps({
        "smoke_intent": smoke_intent, "pilot_intent": pilot_intent,
        "fixture_family": family,
    }, sort_keys=True)
    key = _cache_key(surface, protocol_text)

    if log_path.exists() and not force:
        prior = json.loads(log_path.read_text())
        if prior.get("cache_key") == key:
            return _spec_to_plan(prior["plan"])

    paper_id = protocol.get("paper_id", "?")
    title = protocol.get("title", "?")

    prior_violation: str | None = None
    final_plan: StrategyPlan | None = None
    last_violation: _ValidationResult | None = None

    for _ in range(2):  # primary + 1 retry on validation failure
        prompt = _build_user_prompt(
            paper_id, title, surface, smoke_intent, pilot_intent, family,
            extra_blocks, prior_violation,
        )
        raw = asyncio.run(_call_planner(prompt))
        try:
            spec = _parse_json_object(raw)
            plan = _spec_to_plan(spec)
        except (ValueError, json.JSONDecodeError) as e:
            prior_violation = f"JSON parse failure: {e}"
            continue

        result = validate_plan(plan, surface)
        if result.valid:
            final_plan = plan
            break

        violations: list[str] = []
        if result.rejected_flags:
            violations.append(f"flags not in surface: {result.rejected_flags}")
        if result.rejected_env:
            violations.append(f"env vars not in surface or shrinkage allowlist: {result.rejected_env}")
        if result.rejected_fixtures:
            violations.append(f"unknown fixtures: {result.rejected_fixtures}")
        prior_violation = "; ".join(violations)
        last_violation = result

    if final_plan is None:
        # Hard fallback: empty argv/env, no fixture. Codebase runs as-shipped.
        rejected = (last_violation.rejected_flags + last_violation.rejected_env +
                    last_violation.rejected_fixtures) if last_violation else []
        final_plan = StrategyPlan(
            rationale="(fallback) LLM produced unvalidatable plan twice; "
                      "running codebase entrypoint with no flags/env.",
            smoke=StagePlan(),
            pilot=StagePlan(),
            rejected_hallucinations=rejected,
            fallback_used=True,
        )

    # Persist for cache + audit.
    log_path.write_text(json.dumps({
        "cache_key": key,
        "plan": final_plan.to_dict(),
        "surface_size": {"flags": len(surface.flags), "env_vars": len(surface.env_vars)},
    }, indent=2))

    return final_plan


# ---------------------------------------------------------------------------
# CLI for inspection
# ---------------------------------------------------------------------------

def _main() -> None:
    import argparse
    import yaml

    from eval_v3.probe import discover_candidate_surfaces

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--protocol", required=True, type=Path)
    ap.add_argument("--wrapper-dir", required=True, type=Path)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    repo = args.repo.resolve()
    protocol = yaml.safe_load(args.protocol.read_text())
    surface = discover_candidate_surfaces(repo)
    plan = generate_strategy(surface, protocol, args.wrapper_dir, force=args.force)
    print(json.dumps(plan.to_dict(), indent=2))


if __name__ == "__main__":
    _main()
