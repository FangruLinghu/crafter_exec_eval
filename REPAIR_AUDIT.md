# eval_v3 — Operator Repair Audit

For cross-pipeline (demo / paper2code / deepcode) comparison fairness, each
(paper, pipeline) cell that was repaired during evaluation is documented below
with the repair tier and patch summary. Repairs are part of the debugging
process and ARE allowed; they must be tracked here so the milestone gap
between "M7 with no repairs" and "M7 with operator repairs" is visible.

Repair tiers (from `error_categories.yaml`):
- S0 — none needed (codebase ran as-is)
- S1 — surface (1-3 line mechanical edit; no algorithm understanding required)
- S2 — logic (5-30 LOC edit; need to read code to locate bug)
- S3 — architectural (30-100+ LOC; codebase didn't faithfully implement the
       paper, three sub-types: pipeline_tail / paper_phase / metric_correctness)

## Per-cell repair record

### lca-on-the-line

| Pipeline | Final M | Tier | Patches |
|---|---|---|---|
| demo | M7 | S0 | (no operator patches) |
| paper2code | M7 | S2 + S3 | (1) sys.argv preprocessor: alias `--experiment synthetic_hierarchical` → `simulation`, redirect `--results_dir`/`--output_dir` to repo path. (2) atexit hook re-aggregates `lca_mean / err_rate` to per-mistake LCA — codebase's `compute_lca_sim` divides `sum(lca_distances)` by `n_total` (returns "frequency × badness"), but the paper's "transferable models have lower LCA" claim is about per-mistake LCA. **S3 sub-type: missing_feature_metric_correctness.** |
| deepcode | M7 | S2-S3 | (1) sys.argv preprocessor + sys.path fix to resolve `lca_on_the_line.src.X` imports. (2) **Operator wrote a 50-line equivalent Phase 1 simulation inside `evaluate.py`** so the harness's chosen entrypoint emits the protocol's Phase 1 metrics. **Important**: DeepCode's generated codebase DOES implement Phase 1 — see `experiments/exp6_simulation.py` (705 LOC, self-contained Gaussian-mixture + per-mistake LCA + Table 7 validation). The gap is that `evaluate.py` (probed as primary entrypoint) does not dispatch to `exp6_simulation.py`; a more minimal repair would be to point the harness at `exp6_simulation.py` directly. **S2 entrypoint-selection issue, not S3 missing feature.** Earlier analysis incorrectly classified this as `missing_feature_paper_phase`; corrected here. |

### lbcs

| Pipeline | Final M | Tier | Patches |
|---|---|---|---|
| demo | M7 | S0 + S1 | sys.argv preprocessor (alias dataset names, hoist LBCS-vs-uniform comparison into reproduce.sh). |
| paper2code | M6 | S1 + S3 | (1) argv aliases: `mnist_tiny → mnist_s`, force `--experiment preliminary`, coerce `--T` float→int, strip dangling `--baselines`. (2) **OPERATOR atexit post-processor (~80 lines)** that stitches the codebase's existing APIs (`Trainer.train_on_coreset`, `Evaluator.run_full_pipeline`, `LBCS.run`, `UniformSelector`) — codebase has all the pieces but `--experiment preliminary` only runs LBCS optimization (emits f1/f2 scalars), not the post-selection train+eval the protocol's `acc_lbcs > acc_uniform` invariant needs. **S3 sub-type: missing_feature_pipeline_tail.** Switched optimizer to Adam(lr=1e-3); codebase default SGD(lr=0.1) diverged on MNIST. Even with k=200, T=100, 50 epochs: LBCS and Uniform both converge to chance/equal acc at this small fixture scale → contribution invariant fails by tied accuracy. |
| deepcode | M6 | S1 + S3 | (1) argv aliases (plural→singular `--datasets`/`--k-values`/`--n-runs` → `--dataset`/`--k`/`--n_runs`), strip planner-specific flags (`--methods`, `--quick-test`), auto-bound knobs (T=10, n_runs=1, k=50) when planner produced empty argv via fallback. (2) **OPERATOR atexit post-processor (~50 lines)** stitching `LBCS.run` + `uniform_selection_indices` + `train_and_evaluate` — same `missing_feature_pipeline_tail` as paper2code. (3) Forced `_NUM_WORKERS=0` in datasets/data_loader.py to avoid PyTorch signal_handling re-entry from atexit. Like paper2code: contribution tied at small scale. |

### self-expansion (SEMA)

| Pipeline | Final M | Tier | Patches |
|---|---|---|---|
| demo | M7 | S2 | (1) `configs/smoke.yaml` with smaller knobs. (2) `_apply_dataset_defaults` short-circuit when SMOKE env set. (3) `model/router.py` device fix (`new_col` on `old_data.device`). |
| paper2code | M7 (target) | S2 + S3 | (1) sys.argv preprocessor: alias `cifar_multitask → cifar100`, force ViT pretrained_weights when planner sends non-ViT (e.g., `resnet18`) since codebase hardcodes `vit.blocks[idx].mlp` access. (2) **device migration in `add_adapter()` and `router.expand()`**: new sub-modules created post-init don't inherit parent device → CPU adapter inside CUDA model → `Expected all tensors to be on the same device` runtime error. Patched to call `next(self.parameters()).device` and `.to(_dev)`. **S2 logic bug fix.** (3) Metrics emit at end of `_run_single_experiment` writing `acc_sema/acc_baseline/num_tasks/final_task_loss` to multiple candidate output dirs — codebase only writes plain-text `multi_run_summary_*.txt`. **S3 sub-type: missing_feature_pipeline_tail.** `acc_baseline` is chance-level (`100/num_classes_total`); paper-level frozen-backbone baseline would require running a separate full pipeline. |
| deepcode | M7 (real metrics from deepcode-generated code, after rerun) | S1 + S2 (×6) + S3 | **Source corrected:** earlier cycles measured the original SEMA github repo (mistakenly copied to `working/`); rerun from `baseline/self-expansion/generate_code/` (deepcode's actual output) with archived `working_archive_*` / `cycles_archive_*` / `wrappers_archive_*`. Final cycle 12 emits `acc_sema=28.3, acc_baseline=2.0, num_tasks=5, final_task_loss=1.176` with `_metrics_source: codebase_training`. Patches needed (12 cycles total, 6 deepcode-generated S2 bugs + 1 S3 + 4 planner-side argv aliases + 1 missing-dep): (1) **`pip install easydict`** (S1 missing dep). (2) **WNID assertion**: `IMAGENET_A_WNIDS` list has 203 entries but assertion checks `== 200`; relaxed to `>= 200`. **S2 internal-list inconsistency.** (3) **`task_info['num_train']` vs `train_size`**: `data_manager.get_task_info()` returns dict with key `train_size`/`test_size`, but `main.py` accesses `num_train`/`num_test`. **S2 cross-module key naming inconsistency.** (4) **`build_scheduler(T_max=)` vs `num_epochs=`**: `trainer.py` calls scheduler factory with kwarg `T_max`, but `optimizer_utils.build_scheduler()` declares param `num_epochs`. **S2 cross-module kwarg naming inconsistency.** (5) **`config['data']` vs `config['dataset']`**: yaml config schema uses top-level `dataset:`, but `main.py` reads `config['data']['name']`. **S2 yaml-vs-code key naming inconsistency.** (6) **Device propagation in `AdapterModule.expand()` + `SEMAModel.expand_adapter_at_layer()`**: new modular adapters created post-init don't inherit parent device → CPU adapter inside CUDA model. Same bug as paper2code SEMA. **S2 logic bug.** (7) **`adapter_info` structure mismatch**: `model.get_adapter_info()` returns top-level dict with `'adapters_per_layer': {layer: per_layer}`, but `trainer.py` iterates `adapter_info.values()` expecting per-layer entries directly. **S2 cross-module structure inconsistency.** (8) Sys.argv preprocessor: alias `mnist_tiny`/`cifar_multitask` → `cifar100`, alias `--backbone resnet18` → `vit_base_patch16_224`, force `--config configs/cifar100.yaml` if missing, strip stray bool values after `--verbose 1`/`--no_plots 1`. (9) Monkey-patch `torchvision.datasets.cifar.CIFAR100` `/data/Datasets` → repo-local cache. (10) **Top-level `working/main.py` shim** that runpy-routes into `working/sema/main.py` with sys.path adjusted so the deepcode-generated `from sema.X import Y` imports resolve. (11) **OPERATOR atexit post-processor** that reads codebase-emitted `final_results.json` (`incremental_accuracies`, `training_info`) from planner-supplied `--save_dir` and writes flat `acc_sema/acc_baseline/num_tasks/final_task_loss` to `outputs/metrics.json`. **S3 sub-type: missing_feature_pipeline_tail.** |

## Cross-pipeline summary

|  | demo | paper2code | deepcode |
|---|---|---|---|
| lca-on-the-line | M7 / S0 | M7 / S3 (metric correctness) | M7 / S2-S3 (codebase HAS Phase 1 in `exp6_simulation.py`; entrypoint mismatch) |
| lbcs | M7 / S0+S1 | M6 / S3 (pipeline tail) | M6 / S3 (pipeline tail) |
| self-expansion | M7 / S2 | M7 / S2+S3 | M7 / **S2(×6) + S3** (6 deepcode-generated cross-module naming bugs + missing pipeline tail) |

**Key fairness observations**

1. **demo wins clean** — 3/3 M7 reached with at most S2 patches (mostly path/config glue).
2. **paper2code requires architectural patches in 3/3 cases**:
   - lca: codebase computes wrong-formula LCA (paper-claim direction can't be checked without the per-mistake re-aggregation).
   - lbcs: codebase implements the LBCS optimizer but stops short of train+eval-on-coreset, the step that the paper's headline `acc_lbcs > acc_uniform` claim measures.
   - self-exp: codebase implements full SEMA training but doesn't auto-emit the protocol's flat metric keys.
3. **deepcode generates working but internally-inconsistent code**:
   - lca: implements Phase 1 (`exp6_simulation.py`, 705 LOC) — the gap was that the harness's chosen entrypoint (`evaluate.py`) doesn't dispatch to it. **Entrypoint-routing issue, not missing feature.**
   - self-exp: **6 distinct cross-module naming/structure inconsistencies** found across 12 repair cycles. The most striking pattern: different files in the same generated codebase use different names for the same data (`num_train`/`train_size`, `T_max`/`num_epochs`, `data`/`dataset`, top-level vs nested `adapters_per_layer`). Each bug is small (1-3 line fix) but execution-blocking. Code-Dev's leaf-criterion judging cannot detect these because each module looks correct in isolation.
   - lbcs: same pipeline-tail gap as paper2code (codebase implements LBCS optimizer; eval-tail is unwired in the chosen entrypoint).

   **Pattern observed in deepcode for self-expansion (count of S2 bugs by category):**
   - 4× cross-module naming disagreements (kwargs, dict keys, yaml schema)
   - 1× internal-list-vs-assertion inconsistency
   - 1× device propagation (same bug as paper2code SEMA — generated post-init submodule lacks `.to(device)`)
4. **The `acc_lbcs > acc_uniform` contribution invariant is hard to satisfy on the smoke/pilot fixture** (k=50–200, MNIST-S 1000 samples). Both methods converge to comparable test accuracy regardless of selection method — at paper scale (k=400, T=500, 20 runs) the gap appears, but at this scale it doesn't. Both lbcs__paper2code and lbcs__deepcode are capped at M6 for this reason; not a codebase fault.

## Action items before publication

- [x] **self-expansion__deepcode**: ~~Re-run from `generate_code/sema/`~~ → DONE. 12 repair cycles uncovered 6 distinct deepcode-generated S2 bugs + 1 S3 missing pipeline tail. Final M7 with `acc_sema=28.3` real metrics from deepcode-generated code.
- [ ] **lca-on-the-line__deepcode**: Reconsider whether the 50-line Phase 1 wrapper in `evaluate.py` is needed. The codebase has `experiments/exp6_simulation.py` (705 LOC, complete Phase 1 implementation). A more accurate evaluation would point the harness at `exp6_simulation.py` directly, demoting this from S3 to S2 (entrypoint selection only).
- [ ] **lbcs__paper2code, lbcs__deepcode**: At pilot scale, both methods tie at chance level. Either accept M6 honestly or run the full paper-scale budget (T=500, n_runs=10, k=400) to see if `acc_lbcs > acc_uniform` actually holds — currently capped to M6 by budget, not by codebase quality.

## Repair cycle counts (for paper Table 2)

| Pair | Pre-repair M | First failure | Cycle hitting final M | Total cycles run | Final M | Max repair tier |
|------|--------------|---------------|-------------------------|------------------|---------|-----------------|
| lbcs__demo | M5 | syntax_error | 2 | 3 | M7 | S0+S1 |
| lbcs__paper2code | M1 | cli_argument_mismatch | — (M6 ceiling) | 13 | M6 | S3 (pipeline_tail) |
| lbcs__deepcode | M1 | cli_argument_mismatch | — (M6 ceiling) | 13 | M6 | S3 (pipeline_tail) |
| self-exp__demo | M5 | (metrics absent) | 6 | 7 | M7 | S2 |
| self-exp__paper2code | M5 | cli_argument_mismatch | 11 | 13 | M7 | S2+S3 |
| self-exp__deepcode | M1 | missing_import (`No module named 'sema'`) | 12 (rerun) | 12 | M7 | S2(×6)+S3 |
| lca__demo | M5 | undefined_symbol | 4 | 5 | M7 | S0 |
| lca__paper2code | M5 | (metrics absent) | 7 | 8 | M7 | S3 (metric_correctness) |
| lca__deepcode | M1 | cli_argument_mismatch | 8 | 11 | M7 | S2-S3 (entrypoint+wrapper) |

### Pre-repair pattern (the load-bearing observation for the NeurIPS paper)

|  | demo | paper2code | deepcode |
|---|---|---|---|
| Cells reaching M5+ pre-repair (code launches & runs partially) | **3 / 3** | **2 / 3** | **0 / 3** |
| Cells stuck at M1 pre-repair (immediate launch failure) | 0 / 3 | 1 / 3 | **3 / 3** |

**Interpretation**: deepcode-generated codebases never launch end-to-end on their own. Every cell hits an immediate import / argv / package-layout error on the first invocation. Paper2code is intermediate (2/3 launch). Demo (Claude-Sonnet-4.6 in our pipeline) launches all 3.

## Patch sources

All operator patches are inline in the repaired files under
`eval_v3/repair_logs/<pair>/working/`. Each patch is prefixed with `# Cycle N
fix:` comments. The cycle YAMLs in `eval_v3/repair_logs/<pair>/cycles/` track
the milestone progression across attempts.
