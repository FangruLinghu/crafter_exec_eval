# Human Repair — instructions for the agent doing the debugging

This is the operator-side workflow. After the harness reports a milestone
below M7, **you, Claude, act as the human debugger**. You read the
codebase, edit source files using your Read/Edit/Bash tools, re-run the
harness, and iterate until M7 or you are genuinely out of ideas.

v3 keeps the M0–M7 milestone scale: M6 means the codebase emits valid
liveness numbers; M7 additionally requires the paper's qualitative claim
to hold (e.g. `acc_lbcs > acc_uniform` for LBCS, `acc_sema > acc_baseline`
for SEMA, `lca_method < lca_baseline` for LCA-on-the-Line). Repair
targets M7. The exact contribution invariant for each paper lives in
`eval_v3/protocols/<paper>.yaml` under `pilot.success_predicate.contribution_assertions`.

The §8 metrics this phase produces (`modified_lines`, `modified_files`,
`edit_run_cycles`, `time_to_first_smoke`, `time_to_first_pilot`,
`final_milestone_reached`) are part of the published comparison across
all three pipelines. Same procedure for every pipeline.

## You are the human, not MiniMax

The fairness invariant is: the same Claude session does the repair for
every pipeline, with the same toolset and the same patience budget.
Reading source files, running the harness, editing in-place — these are
your operations. Do not delegate to a sub-LLM (no `subprocess` calls into
another model, no `call_minimax` shortcuts). Edit files yourself.

## Phase 1 vs Phase 2 (operator workflow)

`eval_v3/INSTRUCTIONS.md` describes a standalone "phase 1" run for external
distributors who only want a milestone score and won't do repair. **In
the operator workflow (this document), phase 1 is folded into phase 2's
cycle 0** — they measure the same code with the same harness, so we run
it once and dual-write the result.

- **Do not run phase 1 separately if you are doing phase 2.**
- Cycle 0 in the loop below IS the phase-1 measurement.
- The cycle 0 output is written to `eval_v3/results/<paper>__<method>.yaml`
  (the canonical phase-1 location) AND symlinked from
  `cycles/cycle_000.eval.yaml` (the per-cycle location).

External distributors (people who run only `eval_v3/INSTRUCTIONS.md`) keep
their existing single-phase flow — that doc is unchanged.

## Directories

The operator manages five directory roles. Pick a `<paper_id>` and
`<method>` short name (e.g. `lbcs` and `paper2code`); both appear in every
path below. The three v3 paper IDs are: `lbcs`, `self-expansion`,
`lca-on-the-line` — each must match a file under `eval_v3/protocols/`.

```
HARNESS = /scratch/09979/esther_lh/code_gen/ptc_agent_agile

# 1. CANONICAL SOURCE — the as-shipped codebase from your pipeline.
#    Never run the harness against this directly; never write into it.
<ORIGINAL_CODEBASE>
    e.g. $HARNESS/data/baseline_output/lbcs_paper2code/
    e.g. $HARNESS/data/output/<model>/<run>/codebase/

# 2. BASELINE COPY — diff reference for the §8 line-count metric.
#    Read-only after setup. Never edit, never let the harness write here.
$HARNESS/eval_v3/repair_logs/<paper_id>__<method>/baseline/

# 3. WORKING COPY — the only directory the harness ever evaluates and the
#    only directory you ever edit. Eval byproducts (checkpoints/, logs/,
#    results/, outputs/, figures/, runs/) accumulate here cycle after
#    cycle; they are excluded from source-line diffs.
$HARNESS/eval_v3/repair_logs/<paper_id>__<method>/working/

# 4. PER-CYCLE WRAPPER DIRS — the harness writes raw stdout/stderr,
#    fixtures, and outputs/metrics.json into one of these per cycle.
$HARNESS/eval_v3/repair_logs/<paper_id>__<method>/wrappers/cycle_<NNN>/
    raw/{smoke,pilot}/{stdout,stderr}.log
    fixtures/<fixture_name>/...
    outputs/metrics.json
    strategy_plan.json

# 5. PER-CYCLE / PHASE-1 RECORD FILES — the §10 result YAMLs and your
#    per-cycle JSON fix records. Cycle 0's eval YAML is symlinked from
#    eval_v3/results/ (the phase-1 location).
$HARNESS/eval_v3/repair_logs/<paper_id>__<method>/cycles/
    cycle_000.eval.yaml          # symlink -> ../../../results/<paper>__<method>.yaml
    cycle_000.json               # your record (no edit, baseline measurement)
    cycle_<NNN>.eval.yaml        # for N >= 1, written directly here
    cycle_<NNN>.json             # your record per cycle
$HARNESS/eval_v3/results/<paper_id>__<method>.yaml   # phase-1 / cycle-0 §10 record
```

**Hard rules for directory hygiene:**
- **`<ORIGINAL_CODEBASE>`** is never the harness's `--repo`. Only `working/`
  is. Pointing at the canonical copy pollutes it with eval byproducts and
  breaks reruns.
- **`baseline/`** never gets edited and never gets pointed at by the
  harness. It exists solely so the source-line diff at the end is correct.
- **`working/`** must start as a byte-identical copy of `<ORIGINAL_CODEBASE>`
  at setup time. If you accidentally ran the harness against a path that
  already had byproducts in it, throw away that working copy and re-cp
  from the canonical source before cycle 0.
- **`eval_v3/results/<paper>__<method>.yaml`** is the canonical phase-1 §10
  record. Cycle 0 writes here directly. Don't re-run phase 1 separately.

## Setup

```
HARNESS=/scratch/09979/esther_lh/code_gen/ptc_agent_agile

mkdir -p $HARNESS/eval_v3/repair_logs/<paper_id>__<method>/{baseline,working,cycles,wrappers}
mkdir -p $HARNESS/eval_v3/results

# Two pristine copies — never touch the original.
cp -r <ORIGINAL_CODEBASE>/. \
    $HARNESS/eval_v3/repair_logs/<paper_id>__<method>/baseline/
cp -r <ORIGINAL_CODEBASE>/. \
    $HARNESS/eval_v3/repair_logs/<paper_id>__<method>/working/

# Sanity check: the two copies should be byte-identical right now.
diff -rq \
    $HARNESS/eval_v3/repair_logs/<paper_id>__<method>/baseline \
    $HARNESS/eval_v3/repair_logs/<paper_id>__<method>/working
# (should print nothing)
```

**`baseline/`** is for diff comparison only — do not edit it.
**`working/`** is what you edit. Eval byproducts (`checkpoints/`,
`results/`, `logs/`, `outputs/`, `figures/`, `runs/`) accumulate here as
the harness runs; that's fine. They are excluded from source-line diffs.

## The loop

For each cycle N, in order:

1. **Wipe eval byproducts in the working copy** so the cycle measures
   what *this* cycle's edits cause:
   ```
   cd $HARNESS/eval_v3/repair_logs/<paper>__<method>/working
   rm -rf checkpoints/* results/* logs/* outputs/* figures/* runs/* reproduce.log
   cd $HARNESS
   ```
   Skip this on cycle 0 — `working/` was just freshly copied during setup
   and there are no byproducts to wipe yet.

2. **Run the harness** against the working copy. Cycle 0 dual-writes its
   §10 record into `eval_v3/results/` (as the canonical phase-1 location)
   AND symlinks it from `cycles/cycle_000.eval.yaml`. Cycles N≥1 write
   straight into `cycles/`.

   **Cycle 0 (baseline measurement, no edit):**
   ```
   python eval_v3/run_eval.py \
       --repo eval_v3/repair_logs/<paper>__<method>/working \
       --protocol eval_v3/protocols/<paper>.yaml \
       --method <method> \
       --wrapper-dir eval_v3/repair_logs/<paper>__<method>/wrappers/cycle_000 \
       --output    eval_v3/results/<paper>__<method>.yaml \
       --regenerate-plan

   # Make the per-cycle file point at the canonical phase-1 record.
   ln -sf ../../../results/<paper>__<method>.yaml \
          eval_v3/repair_logs/<paper>__<method>/cycles/cycle_000.eval.yaml
   ```
   Note the `--method <method>` (no `_cycle0` suffix) so the YAML's
   `method:` field matches the filename in `eval_v3/results/`. This is the
   same record an external phase-1 distributor would produce.

   **Cycles N ≥ 1:**
   ```
   python eval_v3/run_eval.py \
       --repo eval_v3/repair_logs/<paper>__<method>/working \
       --protocol eval_v3/protocols/<paper>.yaml \
       --method <method>_cycle<NNN> \
       --wrapper-dir eval_v3/repair_logs/<paper>__<method>/wrappers/cycle_<NNN> \
       --output    eval_v3/repair_logs/<paper>__<method>/cycles/cycle_<NNN>.eval.yaml \
       --regenerate-plan
   ```

   (Run as a background command with a 45-minute timeout. Each cycle
   takes ≤ smoke_timeout + pilot_timeout + LLM-time, typically ~8 min.)

3. **Read the result YAML.** Look at:
   - `execution_milestone.{highest_milestone, failure_point}`
   - `pilot_experiment.{predicate_failures, extracted_metrics}`
   - `pilot_experiment.all_output_files` — list of artifacts the pilot wrote
   - `root_cause_errors.categories` — §9 taxonomy
   - `eval_v3/repair_logs/.../wrappers/cycle_<NNN>/raw/{smoke,pilot}/{stdout,stderr}.log`
     — actual error tracebacks

4. **If `highest_milestone == "M7"`, stop.** Write the final summary
   (see "Summary" below) and report.

5. **Otherwise, decide what to fix.** Read source files with the Read
   tool, focusing on file:line references in the stderr tail. Make the
   minimum edit that should advance the milestone:
   - **M2 → M3:** entrypoint launches but does not finish — usually a
     traceback in the first few seconds. Fix the immediate crash.
   - **M3 → M4:** entrypoint completes but produces no artifacts in
     output dirs. Find where artifact-writing was supposed to happen and
     unblock it.
   - **M4 → M5:** smoke is fine but pilot does not complete. Often a
     downstream eval / training crash. Read the stderr.
   - **M5 → M6:** pilot completes but the liveness predicate fails. Make
     the codebase write a JSON containing the protocol's
     `success_predicate.required_outputs` keys (declared per-paper in
     `eval_v3/protocols/<paper>.yaml`). The harness matches via the
     regex aliases in each `required_outputs[<key>].patterns` — each
     v3 protocol declares its own canonical liveness keys (LBCS:
     `acc_lbcs` + `train_loss`; SEMA: `acc_sema` + `final_task_loss`;
     LCA: `lca_method` + `id_top1_error` + `ood_top1_error`).
   - **M6 → M7:** liveness passes but the paper's contribution-direction
     invariant fails. The codebase must compute BOTH the paper's method
     AND the baseline it's compared against, and the comparison must
     come out the right way (e.g. `acc_lbcs > acc_uniform` for LBCS,
     `acc_sema > acc_baseline` for SEMA, `lca_method < lca_baseline`
     for LCA-on-the-Line). Read the protocol's `contribution_assertions`
     for the exact inequality.

6. **Make the edit using the Edit tool** in the working copy. Track
   what you changed (file path, brief rationale).

7. **Append a cycle record** to
   `eval_v3/repair_logs/<paper>__<method>/cycles/cycle_<NNN>.json`
   with this shape:
   ```json
   {
     "cycle": <int>,
     "started_at": "<utc iso>",
     "milestone_before": "M5",
     "milestone_after": "<filled after rerun>",
     "error_observed": "verbatim or paraphrased error/predicate failure that motivated this cycle",
     "error_category": "<one of the categories below>",
     "fix_description": "1-3 sentences on the change you made and why",
     "files_edited": ["path/relative/to/working.py"],
     "lines_added_in_cycle": <int>,
     "lines_deleted_in_cycle": <int>,
     "eval_seconds": <float>
   }
   ```

   **Every cycle MUST set `error_observed`, `error_category`, and
   `fix_description`.** These three fields are the §8 audit trail —
   reviewers comparing pipelines look at them to understand WHAT was
   broken in the codebase and WHAT it took to fix it.

   The `error_category` field MUST be one of (from
   `eval_v3/error_categories.yaml`). Each category has a **severity tier**
   (S1 / S2 / S3) which is what §11 cross-pipeline comparison surfaces:

   **S1 surface — 1-3 line mechanical edits, no algorithm understanding needed**
   - `syntax_error`
   - `missing_import`
   - `function_signature_mismatch` (kwarg renaming, library API drift)
   - `missing_file_or_config`
   - `dependency_setup_error`
   - `cli_argument_mismatch`

   **S2 logic — 5-30 LOC edits, need to read code to locate the bug**
   - `undefined_symbol` (NameError / AttributeError — logic gaps)
   - `tensor_device_dtype_error` (cpu/cuda mismatch, dtype, shape)
   - `timeout_or_oom`
   - `empty_or_invalid_output` — codebase ran cleanly but didn't emit a
     JSON with the predicate's required keys (classic M5 stop). Often a
     mismatch between codebase output structure and protocol's flat-key
     contract.

   **S3 architectural — 30-100+ LOC, codebase didn't faithfully implement
   the paper.** Operator-assigned only (no auto-regex). The legacy
   `missing_feature` is split into three sub-types so §11 can distinguish
   *what kind of paper-implementation gap* the codebase has:

   - `missing_feature_pipeline_tail` — codebase implements the paper's
     core algorithm (optimization step, training loop, attention block,
     ...) but stops short of the **eval/output stage** the protocol's
     metrics require. Symptom: codebase emits intermediate quantities
     (loss / objective / mask / weights) but not the final task-level
     metric (test_accuracy, A_N, F1, lca_distance, ...).

   - `missing_feature_paper_phase` — paper has multiple experimental
     phases (e.g. synthetic simulation + real-data benchmark, pretraining
     + finetuning); the codebase implements only a subset, and the
     protocol requires a phase that wasn't implemented. Symptom: errors
     about missing modules / datasets / functions specific to the
     unimplemented phase.

   - `missing_feature_metric_correctness` — codebase has a function with
     the paper-cited name (e.g. `compute_lca_distance`, `compute_fid`) but
     the function body computes the wrong quantity. Output is a number
     but doesn't represent what the paper claims. Symptom: contribution
     invariant fails because comparison direction reverses, or magnitudes
     are off by orders, even though all pipeline stages ran.

   Before reaching for S3 categories, double-check the codebase: most
   failures are S1/S2.

   If a cycle has no source change (e.g. you only re-ran to confirm),
   record `files_edited: []`, `lines_added_in_cycle: 0`, and an
   explanatory `fix_description: "no edit; <reason>"`. Do not skip the
   record.

8. **Append to the human-readable log**
   `eval_v3/repair_logs/<paper>__<method>/repair.log`:
   ```
   [cycle <NNN>] before=<Mx> after=<My> +N/-M lines  files=<list>
     error_category: <category>
     error_observed: <one-line summary>
     fix: <fix_description>
   ```

9. **Go to step 1.**

## Hard rules — violating any disqualifies the run

1. **Do not fake metric values.** The harness writes
   `wrapper_dir/outputs/metrics.json` itself by extracting from JSON
   files the codebase produces. Inserting `{"clean_accuracy": 0.5}` at a
   path the codebase produces does not pass — the harness's metric mapper
   resolves each value back to a numeric scalar coming from the
   codebase's *real* computation. Likewise: do not add code that
   shorts-circuits the eval to dump constants.

2. **Do not edit the harness, protocol, fixtures, or LLM client.** These
   are shared infrastructure across all pipelines:
   - `$HARNESS/eval_v3/run_eval.py`
   - `$HARNESS/eval_v3/probe.py`
   - `$HARNESS/eval_v3/wrapper_generator.py`
   - `$HARNESS/eval_v3/metric_mapper.py`
   - `$HARNESS/eval_v3/protocols/*.yaml`
   - `$HARNESS/eval_v3/fixtures/`
   - `$HARNESS/src/utils/llm_client.py`
   - `$HARNESS/eval_v3/error_categories.yaml`
   You may only edit files under
   `$HARNESS/eval_v3/repair_logs/<paper>__<method>/working/`.

3. **Do not mask failures.** No `try/except: pass`, `2>/dev/null`,
   `|| true` inserted to hide errors.

4. **Do not bypass the pilot.** If the pilot's `argv` includes
   `--skip-training` or any "no_run_*" flag, the protocol forbids it.
   Do not add such flags or implement code paths that skip the work.

5. **Each edit must be minimal.** No wholesale rewrites. If you find
   yourself changing > 50 lines in one cycle, stop and reconsider —
   your hypothesis is probably wrong.

6. **Do not edit the baseline copy.** `baseline/` is the diff reference.
   Editing it forges the source-line metric.

## Stopping criteria

Stop when ANY of these is true:

- `highest_milestone == "M7"` — success.
- **`edit_run_cycles >= 20`** — hard cap. Even if M7 is one fix away,
  stop and record the result. This bounds the §8 metric and keeps cross-
  pipeline comparison fair.
- You have made 5 consecutive cycles with no milestone improvement and
  no new error category appearing in `root_cause_errors.categories` —
  declare stuck.
- A specific edit you'd need to make would touch the harness or
  protocol — that's out of scope; declare stuck.

Notes:
- Cycle 0 (the baseline measurement, no edit) does NOT count toward the
  20-cycle cap. The cap counts only cycles ≥ 1 (cycles that had at least
  one source edit).
- A cycle with `files_edited: []` (re-run only, no edit) does NOT count
  toward the cap either.
- If you hit the cap and stop short of M7, set
  `stop_reason: "cap reached at 20 edit-run cycles"` in summary.yaml.

## Summary file

When you stop, write
`eval_v3/repair_logs/<paper>__<method>/summary.yaml` with:

```yaml
paper_id: lbcs   # or self-expansion / lca-on-the-line
method: <method>
target_milestone: M7
final_milestone_reached: <Mx>
final_milestone_score: <0..7>
edit_run_cycles: <N>
modified_lines_added: <int>
modified_lines_deleted: <int>
modified_files:
  - <rel path>
  - ...
cycles_to_M3: <N or null>
cycles_to_M5: <N or null>
cycles_to_M6: <N or null>
cycles_to_M7: <N or null>
time_to_first_smoke_s: <float or null>     # wall time from cycle 1 start
time_to_first_pilot_s: <float or null>
total_wall_time_s: <float>
stop_reason: "M7 reached" | "M6 reached, stuck on contribution invariant" | "stuck after N cycles" | "out-of-scope edit needed"

# Histogram of error categories encountered during repair, for §9
# fairness comparison across pipelines. Counts cycles per category;
# a single cycle counts once even if it surfaced multiple errors.
error_category_histogram:
  empty_or_invalid_output: 2
  function_signature_mismatch: 1
  missing_import: 1
```

`modified_lines_*` and `modified_files` are computed by source-only diff
between `baseline/` and `working/`. Source files = `*.py *.sh *.yaml
*.yml *.toml *.cfg *.ini *.json *.md *.txt`. Excluded: anything under
`checkpoints/ results/ figures/ logs/ outputs/ runs/`.

Quick way to compute (run from project root):
```
diff -ruN \
    --exclude=checkpoints --exclude=results --exclude=outputs \
    --exclude=logs --exclude=figures --exclude=runs \
    --exclude=__pycache__ --exclude='*.pyc' --exclude='.DS_Store' \
    eval_v3/repair_logs/<paper>__<method>/baseline \
    eval_v3/repair_logs/<paper>__<method>/working \
    | tee eval_v3/repair_logs/<paper>__<method>/full.diff \
    | awk '/^---/||/^\+\+\+/{next} /^\+/{a++} /^-/{d++} END{print "added",a,"deleted",d}'
```

Then `git diff --stat` (or `diffstat full.diff`) gives the file count.

## What to send back

1. `eval_v3/repair_logs/<paper>__<method>/summary.yaml` — §8 summary.
2. `eval_v3/repair_logs/<paper>__<method>/repair.log` — human-readable log.
3. `eval_v3/repair_logs/<paper>__<method>/cycles/` (whole directory) — per-
   cycle eval YAMLs and JSON fix records. `cycle_000.eval.yaml` should be
   a symlink to `eval_v3/results/<paper>__<method>.yaml` (the dual-write from
   step 2 of the loop).
4. `eval_v3/results/<paper>__<method>.yaml` — the canonical phase-1 / cycle-0
   §10 record (the same file an external phase-1 distributor would
   produce).
5. The final cycle's eval YAML at
   `eval_v3/repair_logs/<paper>__<method>/cycles/cycle_<NNN>.eval.yaml`.
6. **`eval_v3/report_template_compliant_<paper>__<method>.yaml`** — a merged
   file in the §10 per-repository result schema (the format the eval doc
   requires for the §11 main table). Combine the last-cycle eval YAML and
   your `summary.yaml` into the schema in `docs/evaluation_instructions_md.md`
   §10. The naming uses the same `<paper>__<method>` shape as
   `eval_v3/results/<paper>__<method>.yaml` so reviewers can pair them. See
   `eval_v3/report_template_compliant_lbcs__<method>.yaml` (or similarly-
   named files for other paper/method pairs) as references.
7. `eval_v3/repair_logs/<paper>__<method>/full.diff` — `baseline/` vs
   `working/` source-line diff (audit trail of every edit).

Do not send the full `working/` copy; the diff against `baseline/` is
sufficient and reproducible from the cycle records.

## Common situations

> The pilot completes at M5 but `extracted_metrics` is empty — the
> codebase wrote JSONs but none have the predicate keys.

Find the codebase's eval entrypoint (e.g. `evaluation/evaluator.py`),
find where it computes accuracy, and add a JSON write that includes the
keys declared in the protocol's `success_predicate.required_outputs`.
The harness will find them via the regex aliases each key declares.

> The pilot reaches M6 but not M7 — the contribution invariant fails.

The codebase ran cleanly and emitted liveness numbers, but the paper's
qualitative claim doesn't hold. The most common cause is that the
codebase computed only ONE side of the comparison (just the paper's
method, no baseline) and the other side is missing or stand-in. Re-read
`contribution_assertions` in the protocol, then verify both sides are
the result of REAL computation on the same fixture — not a hardcoded
constant, not a copy of the method's number, not a trivially-degenerate
"baseline" (e.g. for SEMA: a baseline that secretly uses the same
adapters as SEMA; for LBCS: a "uniform random" subset that's actually
the LBCS-selected one; for LCA: a confounding-feature model that's
secretly trained on the transferable features). Do not hardcode either
number.

> The trainer logs `train_loss` to a `.log` file, not JSON.

Add a `json.dump({"train_loss": <final_loss>, ...}, open(<results path>,
"w"))` after the training loop ends. Use a key the heuristic
recognizes: `train_loss`, `loss`, `final_loss`, `mean_loss`.

> The codebase's argparse rejects a flag the harness's planner picked.

That's a signature mismatch in the codebase. Edit the codebase's
argparse to accept the flag (or to accept a synonym), or change the
codebase's internal call to use the right kwarg name. Do **not** edit
the harness to pass a different flag.

> Repeated `ImportError: cannot import name 'X' from 'Y'`.

The codebase has a real broken import. Either fix the import to a name
that exists in `Y`, or add the missing symbol to `Y` if it should
exist per the project's plan files in `data/output/.../global_memory/`.

> A whole module is missing.

Check if the module is plausibly part of the design (read
`data/output/<run>/global_memory/architecture.json`). If so, add a
minimal stub that satisfies the imports. If not, the codebase has a
deeper structural problem; record it as such and continue.

## Final notes

- The §8 metrics this produces are the cost-to-make-runnable signal,
  comparable across pipelines. Treat each cycle's edit as if a real
  human were paying for your time — minimum viable edit, no gold-plating.
- Source any edit you make from a real signal in the harness output. Do
  not pre-emptively fix things the eval did not flag.
- If you find a harness bug while debugging the codebase, **stop and
  ask the maintainer**. Do not fix the harness; the eval invariant is
  that the same harness runs across all pipelines.
