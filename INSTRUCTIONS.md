# Eval harness — instructions for baseline runners (v3)

You are running the M0–M7 execution-readiness eval (defined in
`docs/evaluation_instructions_md.md`) against your pipeline's generated
codebase. The same harness, the same protocol, the same code path runs
against every pipeline. **Do not modify the harness, the protocol, or the
codebase under eval.**

v3 evaluates LBCS / SEMA / LCA-on-the-Line (re-selected from PaperBench
against the four criteria in `eval_v3/README.md`). The harness keeps v2's
M0–M7 milestone scale and contribution-direction invariant; per-paper
liveness keys are declared in each `protocols/<paper>.yaml`.

## Where things live (read-only)

```
HARNESS_ROOT=/scratch/09979/esther_lh/code_gen/ptc_agent_agile

$HARNESS_ROOT/eval_v3/run_eval.py              # harness driver
$HARNESS_ROOT/eval_v3/probe.py                 # codebase introspection
$HARNESS_ROOT/eval_v3/wrapper_generator.py     # MiniMax-M2.7 strategy planner
$HARNESS_ROOT/eval_v3/metric_mapper.py         # metric extractor
$HARNESS_ROOT/eval_v3/error_categories.yaml
$HARNESS_ROOT/eval_v3/protocols/<paper>.yaml   # locked, paper-side
$HARNESS_ROOT/eval_v3/fixtures/                # synthetic data registry
$HARNESS_ROOT/src/utils/llm_client.py
$HARNESS_ROOT/docs/evaluation_instructions_md.md
$HARNESS_ROOT/eval_v3/requirements.txt
```

## What you provide

1. The codebase your pipeline generated, somewhere on disk. **Read-only**
   from the harness's perspective — the harness does not edit it.
2. An `ANTHROPIC_API_KEY` env var pointing at a MiniMax key. The harness
   uses MiniMax-M2.7 via `https://api.minimax.io/anthropic`. ≤2 LLM calls
   per evaluation; well under $0.10.
3. A directory you own, where the harness will write its wrapper artifacts
   and result YAML. Pass it via `--wrapper-dir` and `--output`.
4. A Python 3.11 environment with `requirements.txt` installed.

## Run

From any directory you can write to:

```bash
HARNESS=/scratch/09979/esther_lh/code_gen/ptc_agent_agile

# one-time setup
pip install -r $HARNESS/eval_v3/requirements.txt
export ANTHROPIC_API_KEY=<your minimax key>

# per (paper, method) evaluation
python $HARNESS/eval_v3/run_eval.py \
    --repo       <ABSOLUTE path to your codebase> \
    --protocol   $HARNESS/eval_v3/protocols/lbcs.yaml \
    --method     <short_name_of_your_pipeline> \
    --wrapper-dir <YOUR work dir>/wrappers/lbcs__<short_name> \
    --output      <YOUR work dir>/results/lbcs__<short_name>.yaml \
    --regenerate-plan
```

Notes:
- `--wrapper-dir` and `--output` MUST point at directories you own.
  Without them the harness defaults to writing under
  `$HARNESS/eval_v3/wrappers/...` and `$HARNESS/eval_v3/results/...`,
  which you do not have write permission to.
- `--regenerate-plan` forces a fresh LLM call instead of reusing a cached
  StrategyPlan. Pass it on the first run; omit it for reproducibility
  reruns.
- The harness writes `metrics.json` itself under `wrapper-dir/outputs/`.
  Do **not** create or edit that file.

## What to send back

Two files per evaluation:

1. `<your wrapper-dir>/strategy_plan.json` — the StrategyPlan the LLM
   produced (flags + env it picked, plus any rejected hallucinations).
2. `<your output yaml>` — the §10 result record.

That is the entire deliverable.

## Hard rules (preserve fairness across the three pipelines)

1. Do not modify the codebase under eval. Not even to fix obvious bugs.
   The eval measures the codebase as your pipeline shipped it.
2. Do not edit any file in `$HARNESS/eval_v3/` — protocols, harness, planner,
   mapper, fixtures. The same code must run for all three pipelines.
3. Do not pre-populate metric files into the codebase before the run.
   Injecting fake values for the protocol's `required_outputs` keys
   (e.g. `acc_lbcs` / `acc_uniform`) is detectable and disqualifies the run.
4. If the LLM planner picks a flag your codebase does not implement, that
   is the legitimate eval signal. Do not "help" it. Just report.
5. Use the same MiniMax backend everyone else uses. If you need a
   different backend for cost reasons, coordinate with the maintainer
   first and report which backend was used in your result file.

## What the harness does (one-paragraph summary)

It probes the codebase via AST + shell-token scan to enumerate the real
flags and env vars; asks MiniMax to pick a smoke + pilot StrategyPlan
from that surface (hallucinated flags are rejected); materializes
fixtures from a small registry; runs the codebase's own entrypoint
under timeout with the planner's argv + env (no shell wrapper, no
`|| true` masking); scans the codebase's output dirs for new JSONs;
extracts the protocol's `required_outputs` keys itself via a heuristic +
LLM mapper; writes `metrics.json` itself; evaluates the locked predicate
in two layers (M6 liveness, M7 contribution-direction); emits the §10
YAML record.

The wrapper has no opportunity to invent metric values: it never writes
the predicate-evaluated file.

## Output schema

Per `docs/evaluation_instructions_md.md` §10, with v2 additions. Headline fields:

- `execution_milestone.{highest_milestone, milestone_score, failure_point}` —
  v2 scale runs M0–M7.
- `strategy_plan.{rationale, smoke, pilot, rejected_hallucinations,
  fallback_used}` — for fairness audit.
- `candidate_surface.{flags, env_vars, config_paths}` — the deterministic
  surface (same logic across all three pipelines).
- `smoke_test`, `artifacts`, `pilot_experiment` — per-stage outcome.
- `pilot_experiment.{m6_liveness_pass, m7_contribution_pass,
  liveness_failures, contribution_failures}` — v2 layered predicate result.
- `pilot_experiment.extracted_metrics` — what the harness pulled out of
  the codebase. Empty dict means the codebase did not emit the predicate
  keys; that is a real M5-stop signal.
- `root_cause_errors.{total, categories, first_failure}` — §9 taxonomy.

## Common questions

> The codebase has obvious bugs.
Don't fix them. The eval reflects them in the milestone or in
`root_cause_errors`.

> The pilot timed out.
Then your codebase didn't reduce work from the planner's flags. Result is
M4. Don't extend the timeout — the protocol's timeout is part of the
protocol.

> Pilot ran but `extracted_metrics` is empty.
The codebase didn't emit the required keys (declared in the protocol's
`success_predicate.required_outputs`) in any JSON under its output dirs.
Legitimate M5 stop. Send the YAML.

> Pilot reached M6 but not M7.
The codebase emits liveness numbers but the paper's contribution-direction
invariant fails (e.g. `acc_lbcs <= acc_uniform` for LBCS at the same
coreset size, or `acc_sema <= acc_baseline` for SEMA, or `lca_method >=
lca_baseline` for LCA-on-the-Line). That is a real M6 stop — your
codebase ran, but the method didn't beat its baseline. Send the YAML.

> Multiple papers / multiple methods.
One run per (paper, method) pair. Same harness path; just vary `--repo`,
`--protocol`, `--method`, `--wrapper-dir`, `--output`.

## Troubleshooting

- **`ModuleNotFoundError`** — `pip install -r $HARNESS/eval_v3/requirements.txt`.
- **`error: --repo is not a directory`** — pass an absolute path.
- **`Permission denied` writing to `eval_v3/wrappers/...`** — pass
  `--wrapper-dir <writable path>` and `--output <writable path>`.
- **Cannot list `$HARNESS/eval_v3/`** — the maintainer needs to grant
  group-read on the directory: `chmod -R g+rX $HARNESS/eval_v3 $HARNESS/src/utils/llm_client.py $HARNESS/docs`.
- **LLM call fails** — check `ANTHROPIC_API_KEY` and reachability of
  `https://api.minimax.io`. After two LLM failures the planner falls back
  to empty argv; the harness still completes and reports.
