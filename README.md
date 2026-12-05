# CONIFER on T5

Implementation of the local draft `../supported_documents/conifer_icml_draft.pdf`,
built on the GainLoRA reference code below. The supported CONIFER training path is
T5; the inherited LLaMA scripts remain GainLoRA/InfLoRA baselines. This repository
does not yet implement the draft's SNI-aliased benchmark or task-boundary detector.

## Correctness and numerical choices

- The backbone and shared A are frozen. A has orthonormal rows by default, and
  only the current task's B is trained. `--conifer_seed` defaults to `--seed`.
- Density keys use frozen, normalized encoder features, with Student-t scales
  `(nu - 2) / nu * variance + epsilon`, matching Eq. (3). A positive absolute floor
  handles constant features. Density parameters, calibration scores and thresholds
  remain float64 through serialization; inference uses the calibrated score.
- First-layer decoder moments can be singular for short classification labels.
  We store `C = C_raw + lambda * max(trace(C_raw)/r, 1e-12) * I`, with
  `--conifer_moment_ridge 1e-4` by default. The same stored C defines normalization
  n, unit sums, consensus, merge costs and certificates. This is an explicit
  regularized variant of the paper's damage surrogate; raw moments are also saved.
  Matrix solves and unit sums use float64; served adapters are cast to model precision.
- Frozen backbone weights, tokenizer behavior, input formatting/truncation, shared
  A, adapter weights and LoRA scaling are checked against saved task keys. Alpha
  and the temperature grid must remain consistent across a stream.
- Masked-input experiments fit and calibrate the router on masked inputs too.
  The backbone adapters are still trained with the original task instructions.
- The conformal-set ablation masks logits before softmax, with ordinary posterior
  consensus as the empty-set fallback. Beam search repeats each input's adapter
  over its beams, and generation honors the requested length and beam count.
- `Bank.c` stores **sqrt(c_t)** in the paper's notation. Reports expose both
  `bound_sqrt_c` and the paper's squared `bound_c`; the triangle inequality agrees
  with the paper. Simulator NLL mismatch is recorded with every merge.

The conformal certificate concerns this stored damage surrogate, conditional on
the paper's exchangeability assumptions. It does not certify ROUGE or accuracy.
Posterior optimality requires a correct posterior and singleton units; temperature
fitting and simulated merge costs do not establish those assumptions empirically.

## Compact serving and experimental archives

Every evaluated stage exports `conifer_bank.pt`. `CompactBank.load(path, device)`
loads a self-contained consensus bank with unit P/W sums, shared A, density keys,
task moments and certificate bounds. It requires no original leaf checkpoints.
`bank.validate_model(model, collator)` checks the prepared T5 model before use;
`Router(bank, "consensus")` supplies its per-input adapters.

The configured budget limits **deployed units**. Benchmark analysis and merge
selection use the draft's archived-leaf variant: original B checkpoints remain on
disk and are loaded on CPU for exact damage/oracle comparisons. Only compact unit
sums are used on the GPU for consensus generation. This is not a bounded-memory
training/consolidation implementation. Reports distinguish archived leaves,
compact units, adapter bytes and total compact-checkpoint bytes. Per-task density
keys/moments still grow with the number of tasks, as in the paper.

Old, unversioned task keys are rejected because their score precision and moment
handling differ. Regenerate keys with the corrected pipeline; original adapter
files are not deleted by these changes. Do not mix legacy and corrected results.

## Experiments

Use the upstream environment versions below, one GPU/process per task. For example:

```bash
bash run_conifer_t5.sh 0 /models/t5-large superni1 seed42 --seed 42
bash run_conifer_t5.sh 0 /models/t5-large long3 budget6 --seed 42 --conifer_budget 6
```

`superni2` and `long4` are also supported. `--test_drop_definition True` selects
the masked-input protocol. `--conifer_decoders` selects consensus, its ablations,
density top-1/blend, oracle, or Gaussian top-1/top-k/blend. The Gaussian methods
are task-Gaussian controls, not reproductions of class-Gaussian controlled-study results.

Use a fresh tag for a new training run. Existing output directories are protected
unless `--overwrite_output_dir` is explicitly supplied. `EVAL_ONLY=1` reevaluates
stored tasks without retraining. When changing a budget or generation settings,
reevaluate every requested decoder at every stage: scoring rejects stale files
and mixed experiment settings instead of silently combining incompatible results.

Choose hyperparameters on development data, then freeze them for test evaluation.
Compare decoders using the same trained adapter bank and report multiple seeds,
per-task coverage, AP/forgetting, and actual storage alongside surrogate damage.
No claim of improved benchmark performance follows from the numerical fixes alone.

The supplied 30 task datasets were checked for exact input overlap: train/dev
and dev/test were disjoint; IMDB has one train/test input overlap. Reference data
is preserved for comparability. Some SNI splits are small (for example, SAMSum
has 128/32/20 train/dev/test examples); report this when interpreting results.

## CPU regression checks

No downloaded model or GPU is needed. The integration test constructs a tiny
random T5 and an in-memory tokenizer; it includes a single gradient calculation.

```bash
python tests/test_conifer_math.py
python tests/test_conifer_regressions.py
python tests/test_conifer_t5_integration.py
```

The integration test uses the pinned Transformers 4.30.2 / Datasets environment.
CuPy is needed only by the inherited InfLoRA subspace update, not by CONIFER.

## Upstream GainLoRA: Gated Integration of Low-Rank Adaptation for Continual Learning of Large Language Models

> This is the official implementation of our NeurIPS 2025 paper "Gated Integration of Low-Rank Adaptation for Continual Learning of Large Language Models". 

## Introduction

Continual learning (CL), which requires the model to learn multiple tasks sequentially, is crucial for large language models(LLMs). Recently, low-rank adaptation (LoRA), one of the most representative parameter-efficient fine-tuning (PEFT) methods, has gained increasing attention in CL of LMs. However, most existing CL methods based on LoRA typically expand a new LoRA branch to learn each new task and force the new and old LoRA branches to contribute equally to old tasks, potentially leading to forgetting. In this work, we propose a new method, called gated integration of low-rank adaptation (GainLoRA), for CL of LLMs. GainLoRA expands a new LoRA branch for each new task and introduces gating modules to integrate the new and old LoRA branches. Furthermore, GainLoRA leverages the new gating module to minimize the contribution from the new LoRA branch to old tasks, effectively mitigating forgetting and improving the model's overall performance. Experimental results on CL benchmarks demonstrate that GainLoRA outperforms existing state-of-the-art methods. 

![gainlora.png](gainlora.png)

## Requirements
* python 3.10.12
* pytorch 2.1.0
* transformers 4.30.2
* Datasets 2.14.6
* CUDA 12.1
* cupy 12.1.0
* deepspeed 0.11.2
* accelerate 0.24.1
* numpy 1.22.4

## Note
When we initially uploaded the code, we directly incorporated the dataset from the [SAPT repository](https://github.com/circle-hit/SAPT) without modification. We did not notice that their dataset had identical validation and test splits. We have now updated the dataset to ensure that the validation split is derived from the training data.

## Runing

### T5 Experiments

#### GainLoRA with InfLoRA
```
bash gen_script_superni_order1_t5_gainlora_inflora.sh your_device_id model_path_for_t5_large
bash gen_script_superni_order2_t5_gainlora_inflora.sh your_device_id model_path_for_t5_large
```
#### InfLoRA
```
bash gen_script_superni_order1_t5_inflora.sh your_device_id model_path_for_t5_large
bash gen_script_superni_order2_t5_inflora.sh your_device_id model_path_for_t5_large
```

#### GainLoRA with OLoRA
```
bash gen_script_superni_order1_t5_gainlora_olora.sh your_device_id model_path_for_t5_large
bash gen_script_superni_order2_t5_gainlora_olora.sh your_device_id model_path_for_t5_large
```
#### OLoRA
```
bash gen_script_superni_order1_t5_olora.sh your_device_id model_path_for_t5_large
bash gen_script_superni_order2_t5_olora.sh your_device_id model_path_for_t5_large
```

### Llama-2-7B Experiments

#### GainLoRA with InfLoRA
```
bash gen_script_superni_order1_llama_gainlora_inflora.sh your_device_id model_path_for_llama2_7b
bash gen_script_superni_order2_llama_gainlora_inflora.sh your_device_id model_path_for_llama2_7b
```
#### InfLoRA
```
bash gen_script_superni_order1_llama_inflora.sh your_device_id model_path_for_llama2_7b
bash gen_script_superni_order2_llama_inflora.sh your_device_id model_path_for_llama2_7b
```

#### GainLoRA with O-LoRA
```
bash gen_script_superni_order1_llama_gainlora_olora.sh your_device_id model_path_for_llama2_7b
bash gen_script_superni_order2_llama_gainlora_olora.sh your_device_id model_path_for_llama2_7b
```

## Acknoledgements
The code of this repository partly relies on the following two repositories:
- [SAPT](https://github.com/circle-hit/SAPT)
- [O-LORA](https://github.com/cmnfriend/O-LoRA)
