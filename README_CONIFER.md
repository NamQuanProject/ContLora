# CONIFER on the GainLoRA code base (T5)

This folder is a copy of `supported_documents/gainlora` plus CONIFER. The original GainLoRA, InfLoRA and O-LoRA
scripts are unchanged, so the baselines in Table 3 still run with their own `gen_script_*.sh`.

## Run

Same environment as GainLoRA (`requirements.yaml`: transformers 4.30.2, cupy, …). Use one GPU per run.

```bash
cd conifer
# main streams (Table 3: SNI o1/o2, Long o3/o4)
bash run_conifer_t5.sh 0 /path/to/t5-large superni1
bash run_conifer_t5.sh 0 /path/to/t5-large superni2
bash run_conifer_t5.sh 0 /path/to/t5-large long3
bash run_conifer_t5.sh 0 /path/to/t5-large long4

# SNI-masked: definitions removed at test time; the router is fitted/calibrated on definition-free inputs too
bash run_conifer_t5.sh 0 /path/to/t5-large superni1 masked --test_drop_definition True

# consolidation to a budget of 6 units
bash run_conifer_t5.sh 0 /path/to/t5-large superni1 b6 --conifer_budget 6

# generate with several decoders from the same bank (ablations + bank baselines, one training run)
bash run_conifer_t5.sh 0 /path/to/t5-large superni1 conifer \
    --conifer_decoders consensus,consensus_tau1,consensus_in_set,top1,blend,oracle,gauss_top1,gauss_topk,gauss_blend

# re-evaluate a finished run (other decoders or budget) WITHOUT retraining
EVAL_ONLY=1 bash run_conifer_t5.sh 0 /path/to/t5-large superni1 conifer --conifer_decoders oracle,gauss_topk

# quick check on the first 3 tasks only
NTASKS=3 bash run_conifer_t5.sh 0 /path/to/t5-large superni1 quick

python score_conifer.py superni_order1_t5_conifer      # AP / Fgt / BWT per decoder + routing diagnostics
```

Baselines on SNI-masked: append `--test_drop_definition True` to each `python src/run_t5.py` call in the baseline
`gen_script_*.sh` (it only changes the test inputs).

## Outputs per stage (`logs_and_outputs/<run>/outputs/<i>-<task>/`)

| file | content |
|---|---|
| `saved_weights/lora_weights_B.pt` | the task's adapter B_t (A is shared and frozen; `lora_weights_A.pt` is kept and checked to be identical across stages) |
| `saved_weights/conifer_task.pt` | everything CONIFER stores for the task: Student-t density, sorted dev scores, threshold τ_t, temperature curve ℓ_t, moments C_t, n_t, Gaussian stats for the baselines |
| `all_results_<decoder>.json` | test metrics on all tasks seen so far (same keys as GainLoRA); the first decoder also goes to `all_results.json`, so `score.py` works too |
| `conifer_report.json` | coverage (overall, per task), set size, novel rate, router accuracy, certificate validity (exact and bound), damage of every decoder, units, merge history, c_t vs exact √δ |
| `conifer_routing.npz` | per test input: log-densities of all tasks, true task, thresholds, τ (recompute anything offline) |

## Where each part of the paper is (`src/conifer.py`)

| paper | code |
|---|---|
| shared frozen A, train only B (Sec. 3) | `setup_model`, `shared_A` (orthogonal rows, deterministic per module) |
| ϕ(x): frozen encoder mean-pool, adapters off (4.7) | `encode`, `lora_mode("off")` |
| moments C_t with hooks, teacher forcing (4.7) | `collect_moments` |
| Student-t density on k-means cells (4.1, Eq. 3) | `StudentTMixture` |
| streaming temperature (4.2) | `stream_nll`, `fit_task_key`, `Bank.tau` |
| posterior consensus (4.3, Eq. 5) | `Bank.weights("consensus")`, `Bank.adapters` |
| conformal set and certificate (4.4, Eq. 6) | `fit_task_key` (threshold), `Bank.sets`, `Bank.damage`, `Bank.damage_bound` |
| consolidation tree, τ_sim, Eq. 7, Alg. 3 | `Bank.consolidate` |
| per-example adapter at inference (Alg. 2) | `Router`, `cl_trainer_conifer.ConiferTrainer.prediction_step` |

Changes to GainLoRA files: `src/run_t5.py` (new `--model_name conifer` branch, `conifer_*` and
`--test_drop_definition` arguments) and `src/cl_collator.py` (`drop_definition`, `extra_fn`).

Implementation choices (they don't affect any guarantee):
- **Damage in r×r space.** All damage, merge-cost and bound computations use r×r Gram matrices B_sᵀB_s'. They are
  exact, and `tests/test_conifer_math.py` checks them against the d_out×r formulas.
- **Archived leaves.** B_t files are kept, so the consolidation cost and `certificate_valid` use the exact δ_t.
  `certificate_valid_bound` reports the certificate as if merged leaves were discarded, using (√δᴺ + c_t)².
- **Consolidation replay.** Consolidation is replayed stage by stage from the frozen keys at every evaluation
  (data-free and deterministic), so a budget can be changed after training with `EVAL_ONLY=1`.
- **Temperature grid.** Log-spaced over [1, 1e4], 41 points. In 1024-d features, log-density gaps are far larger
  than in the 16-d study, so the paper's grid {1…64} can saturate.
- **A row norm.** Shared A rows have norm 1/√3, the same scale InfLoRA's A has, so lr 3e-4 keeps the same
  effective step size. The theory only needs C_t ≻ 0.
- **Gaussian baselines.** They use task Gaussians, not class Gaussians, because most SuperNI tasks have no
  classes. The covariance is pooled over seen tasks, with shrinkage 0.1 toward a scaled identity.

Not implemented: the LLaMA path (the bank and router don't depend on the model; you'd need features from the last
hidden state with a 256-d projection, plus a single token mask for the moments), building SNI-aliased, the
task-free boundary test (Prop. 5.8), and the SAPT, SLAO and TreeLoRA baselines (not in this code base).

## Checks

`python tests/test_conifer_math.py` (CPU, ~1 min) checks the implementation numerically against Eq. 1/5,
Prop. 5.5, Thm. 5.6, Thm. 5.4, and Thm. 5.3/Lemma 5.2 (coverage and frozen memberships). The full pipeline was
smoke-tested end-to-end on CPU with a tiny random T5 on 3 SuperNI tasks: training, keys, consolidation, routed
generation with all 9 decoders, eval-only reruns, SNI-masked, and scoring.
