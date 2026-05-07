# Execution-readiness eval harness — v3

Same Plan-Probe-Extract pipeline as v2, with three new papers and per-paper
liveness keys. Method-agnostic and method-neutral; the harness never
imports modules from the codebase under evaluation.

## What's different from v2

| | v2 (`eval_v2/`) | v3 (`eval_v3/`) |
|---|---|---|
| papers | robust-clip / SMM / FOA | **LBCS / SEMA / LCA-on-the-Line** |
| selection | inherited from v1 + one v2 addition | re-selected from PaperBench against four explicit criteria (see "Why these three" below) |
| liveness keys | hardcoded `clean_accuracy` + `train_loss` shape across all papers | per-paper liveness — each protocol declares the keys most natural to its paper (e.g., LCA's pilot does not require `train_loss` because logistic-regression fitting produces no canonical scalar) |
| fixture set | cifar10_tiny, imagenet_synth | **mnist_tiny, cifar_multitask, gaussian_mixture** (one purpose-built fixture per paper) |
| Plan-Probe-Extract logic | unchanged (probe / wrapper_generator / metric_mapper) — code copied with import-path rewrite |

## Why these three papers

From PaperBench's 23 ICML-2024 papers, three are selected against four criteria:

1. **Contractable empirical claim.** Each paper's core contribution can be
   expressed as a single inequality (`metric_method ⪌ metric_baseline`),
   making it directly encodable as the v2 contribution-direction
   invariant. The harness can then automatically distinguish "the
   codebase ran and produced numbers" from "the codebase ran and
   reproduced the paper's qualitative claim".

2. **Robust under tiny synthetic data.** The claim must survive 1 epoch
   of training on 32–2000 samples of synthetic data. This keeps smoke
   (≤ 10 minutes) and pilot (≤ 30 minutes) cheap, so the eval is
   tractable across many pipelines and re-runs.

3. **Light infrastructure.** No external LLM API (GPT-3.5, Claude),
   no specialized RL environment (D4RL, Atari), no >1B-parameter
   pretrained model download. A standard Python 3.11 environment with
   PyTorch + scikit-learn + PIL is enough.

4. **Content-policy clean.** Papers involving adversarial attacks,
   jailbreaks, or red-team techniques are excluded — the LLM used in
   the PTC pipeline declines to generate such code, which would
   contaminate the comparison. We measure pipeline reproducibility,
   not policy-circumvention.

The three papers, each addressing a distinct ML challenge:

| paper | challenge | fixture | contribution invariant |
|---|---|---|---|
| **LBCS** (Refined Coreset Selection via Lexicographic Bilevel Optimization) | data efficiency | `mnist_tiny` | `acc_lbcs > acc_uniform` (at the same coreset size k) |
| **SEMA** (Self-Expansion of Pre-trained Models with Modularized Adaptation) | continual learning | `cifar_multitask` | `acc_sema > acc_baseline` (after K tasks on the same sequence) |
| **LCA-on-the-Line** (LCA distance predicts OOD generalization) | OOD generalization | `gaussian_mixture` | `lca_method < lca_baseline` (in paper's controlled simulation) |

The trio shares fixture-style infrastructure (synthetic numpy/torch-friendly
data) but spans three different research directions, so the eval is not
overfit to any one paper-style.

## Layout

```
eval_v3/
├── protocols/
│   ├── lbcs.yaml
│   ├── self_expansion.yaml
│   └── lca_on_the_line.yaml
├── fixtures/
│   ├── mnist_tiny.py
│   ├── cifar_multitask.py
│   └── gaussian_mixture.py
├── error_categories.yaml
├── run_eval.py             # Plan-Probe-Extract driver
├── probe.py                # AST + shell-token entrypoint introspection
├── wrapper_generator.py    # MiniMax-bounded StrategyPlan generator
├── metric_mapper.py        # heuristic + LLM metric extraction
└── results/, wrappers/, repair_logs/, sanity/   # output / scratch dirs
```

## Run

```bash
HARNESS=/scratch/09979/esther_lh/code_gen/ptc_agent_agile

python eval_v3/run_eval.py \
  --repo <ABSOLUTE path to your codebase> \
  --protocol $HARNESS/eval_v3/protocols/lbcs.yaml \
  --method <short_name_of_your_pipeline> \
  --wrapper-dir <YOUR work dir>/wrappers/lbcs__<short_name> \
  --output     <YOUR work dir>/results/lbcs__<short_name>.yaml \
  --regenerate-plan
```

Same CLI shape as v2 — just point `--protocol` at the v3 file.

## What the codebase must produce (v3)

The protocol's `success_predicate.required_outputs` declares per-paper
canonical keys + regex aliases. The harness scans every JSON file the
codebase writes under its output dirs (`results/ outputs/ logs/
checkpoints/ figures/ runs/ experiments/`) and matches leaf keys against
the regex aliases; failing that, an LLM mapper resolves dotted paths.

Per-paper required output summary (full detail in each protocol YAML):

### LBCS
- `acc_lbcs` — top-1 test accuracy of the LBCS-trained model
- `acc_uniform` — top-1 test accuracy of the uniform-random subset baseline at the **same** coreset size
- `coreset_size` — the integer k both methods used
- `train_loss` — final training loss (liveness)

### SEMA (self-expansion)
- `acc_sema` — average accuracy after final task (paper's A_N)
- `acc_baseline` — same metric for the no-expansion / frozen-backbone baseline on the same task sequence
- `num_tasks` — integer K
- `final_task_loss` — last-task training loss (liveness)

### LCA-on-the-Line
- `lca_method` — LCA distance of the transferable-features model (paper's f)
- `lca_baseline` — LCA distance of the confounding-features baseline (paper's g)
- `id_top1_error`, `ood_top1_error` — sanity-check that ID and OOD eval ran (liveness)

The mapper accepts any of the regex aliases each protocol declares, so
codebases don't need exact canonical names — they just need to use *a*
matching key in *some* JSON under their output dirs.

## Adding a new paper

1. Drop a new `protocols/<paper>.yaml` declaring `smoke`, `pilot`, and
   `success_predicate.{required_outputs, liveness_assertions, contribution_assertions}`.
2. (Optional) Add a fixture under `fixtures/<name>.py` if the paper needs
   a non-existing data shape. Register it in `fixtures/__init__.py`.
3. Run the harness against each method's codebase for that paper.
