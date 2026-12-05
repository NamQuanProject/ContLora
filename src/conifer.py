"""
CONIFER -- "Density proposes, conformal disposes": certified routing and consolidation for continual LoRA.

Implementation on top of the GainLoRA code base (T5 path).  Everything CONIFER-specific lives in this file;
`run_t5.py` only calls three entry points:

    setup_model(model, cfg)                    shared frozen A, only lora_B trainable          (Sec. 3)
    fit_task_key(model, ...)                   after training task t: density key, conformal   (Alg. 1, lines 1-4)
                                               threshold, temperature curve, moments C_t, n_t
    predict_stage(trainer, ...)                bank of tasks 1..t, data-free consolidation,    (Alg. 2, Alg. 3)
                                               routed generation with any decoder, routing report

Notation follows the paper.  For every adapted module l (T5: q and v of every attention block):
    A^l   (r x d_in)   shared and frozen, orthonormal rows by default
    B_t^l (d_out x r)  trained for task t (the raw `lora_B`; the LoRA scaling alpha/r is applied at serving time
                       and cancels in every damage ratio)
    C_t^l (r x r)      regularized E_t[(A h)(A h)^T] on the frozen backbone (see regularize_moment)
    n_t  = sum_l tr(B_t C_t B_t^T),   F_t = C_t / n_t
    P_u  = sum_{s in u} B_s F_s,      W_u = sum_{s in u} F_s          (Eq. 2)
    M(z) = (sum_u rho_u P_u)(sum_u rho_u W_u)^{-1}                    (Eq. 5)

After Gram precomputation, damage, merge costs and certificate bounds use r x r matrices.
The benchmark bank archives leaves on CPU; CompactBank serves only the consolidated unit sums.
"""

import dataclasses
import hashlib
import json
import math
import os
import types
import zlib
from collections import OrderedDict
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

KEY_FILE = "conifer_task.pt"
KEY_VERSION = 2
BANK_FILE = "conifer_bank.pt"
REPORT_FILE = "conifer_report.json"
ROUTING_FILE = "conifer_routing.npz"

# Decoders that can be served from the same adapter bank (all use the same trained B_t's).
#   consensus         CONIFER: tempered posterior consensus over the units of the consolidation tree (Eq. 5)
#   consensus_tau1    ablation: no temperature (tau = 1)
#   consensus_in_set  ablation: consensus restricted to the conformal set C(z)
#   top1              density keys, top-1 leaf adapter
#   blend             density keys, tempered linear blend sum_t pi_t B_t
#   oracle            true task's adapter (upper reference)
#   gauss_top1/topk/blend   ContLoRA / Latent-LoRA style task Gaussians with a pooled shrunk covariance
DECODERS = ("consensus", "consensus_tau1", "consensus_in_set", "top1", "blend", "oracle",
            "gauss_top1", "gauss_topk", "gauss_blend")


@dataclasses.dataclass
class ConiferConfig:
    alpha: float = 0.1                 # conformal miss level
    K: int = 16                        # max k-means cells per task (K_t = min(K, n_key // 20))
    nu: float = 3.0                    # Student-t degrees of freedom
    eps_rel: float = 0.05              # cell variance floor, relative to the task's mean per-dim variance
    moment_ridge: float = 1e-4         # diagonal ridge relative to tr(C)/r; part of the stored damage metric
    tau_min: float = 1.0               # temperature grid (log-spaced); fixed across stages
    tau_max: float = 1e4
    tau_points: int = 41
    budget: int = 0                    # max stored units; 0 = no consolidation
    n_sim: int = 100                   # simulated samples per task for consolidation
    max_key_examples: int = 20000      # cap on training inputs used to fit the density
    max_moment_examples: int = 2000    # cap on training inputs used for C_t
    feature_batch_size: int = 32
    decoders: str = "consensus"        # comma list, decoders used for generation (the report covers all)
    topk: int = 3
    gauss_shrink: float = 0.1
    seed: int = 0
    a_row_norm: float = 1.0            # orthonormal rows, as in Sec. 3 of the paper
    drop_definition: bool = False      # SNI-masked: router fit/calibrated/tested on definition-free inputs

    def __post_init__(self):
        if not 0 < self.alpha < 1:
            raise ValueError("conifer_alpha must be between 0 and 1")
        if self.nu <= 2 or not math.isfinite(self.nu):
            raise ValueError("conifer_nu must be finite and greater than 2")
        for name in ("eps_rel", "moment_ridge", "a_row_norm", "tau_min", "tau_max"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"conifer_{name} must be finite and positive")
        if self.tau_max < self.tau_min or not 0 <= self.gauss_shrink <= 1:
            raise ValueError("invalid temperature range or Gaussian shrinkage")
        for name in ("K", "tau_points", "n_sim", "feature_batch_size", "topk"):
            if getattr(self, name) < 1:
                raise ValueError(f"conifer_{name} must be positive")
        for name in ("budget", "max_key_examples", "max_moment_examples", "seed"):
            if getattr(self, name) < 0:
                raise ValueError(f"conifer_{name} must be nonnegative")
        self.decoder_list()

    @classmethod
    def from_args(cls, training_args, data_args):
        kw = {f.name: getattr(training_args, "conifer_" + f.name) for f in dataclasses.fields(cls)
              if hasattr(training_args, "conifer_" + f.name)}
        kw["drop_definition"] = bool(getattr(data_args, "test_drop_definition", False))
        if kw.get("seed") is None:
            kw["seed"] = training_args.seed
        return cls(**kw)

    def tau_grid(self):
        return torch.tensor(np.geomspace(self.tau_min, self.tau_max, self.tau_points), dtype=torch.float64)

    def decoder_list(self):
        decs = [d.strip() for d in self.decoders.split(",") if d.strip()]
        if not decs or len(decs) != len(set(decs)):
            raise ValueError("conifer_decoders must contain distinct decoder names")
        for d in decs:
            if d not in DECODERS:
                raise ValueError(f"unknown CONIFER decoder '{d}', choose from {DECODERS}")
        return decs


# ================================================================================================
# 0. LoRA plumbing: a shared frozen A and a global switch for every LoRA branch
# ================================================================================================

class _Ctx:
    mode = "normal"   # "normal": the module's own lora_B (training, dev evaluation)
                      # "off":    no adapter (frozen backbone: features phi and moments C_t)
                      # "routed": per-example adapter CTX.M[name] of shape (B, d_out, r), scaling folded in
    M = None


CTX = _Ctx()


@contextmanager
def lora_mode(mode, M=None):
    old = (CTX.mode, CTX.M)
    CTX.mode, CTX.M = mode, M
    try:
        yield
    finally:
        CTX.mode, CTX.M = old


def lora_layers(model):
    return OrderedDict((n, m) for n, m in model.named_modules()
                       if hasattr(m, "lora_A") and hasattr(m, "lora_B") and "previous_lora" not in n)


def shared_A(name, r, d_in, seed, row_norm):
    """Deterministic per-module matrix with orthogonal rows; identical at every stage."""
    if not 0 < r <= d_in:
        raise ValueError(f"shared A requires 0 < rank <= input dimension, got {r}, {d_in}")
    g = torch.Generator().manual_seed((zlib.crc32(name.encode()) + 7919 * seed) % (2 ** 31 - 1))
    q, _ = torch.linalg.qr(torch.randn(d_in, r, generator=g, dtype=torch.float64))
    return (q.T * row_norm).float()


def _lora_forward(self, x):
    if CTX.mode == "off":
        return x.new_zeros(*x.shape[:-1], self.lora_B.shape[0])
    if CTX.mode == "routed":
        M = CTX.M[self._conifer_name]
        if M.shape[0] != x.shape[0]:
            if x.shape[0] % M.shape[0]:
                raise RuntimeError(f"routed adapter batch {M.shape[0]} != input batch {x.shape[0]}")
            # Hugging Face expands beams contiguously within each input. Beams for
            # the same input all share M, so subsequent beam reordering is harmless.
            M = M.repeat_interleave(x.shape[0] // M.shape[0], dim=0)
        return torch.einsum("blr,bdr->bld", x @ self.lora_A.t().to(x.dtype), M.to(x.dtype))
    return type(self).forward(self, x)


def setup_model(model, cfg):
    """Shared frozen A on every adapted module; only lora_B is trained (Sec. 3)."""
    for stack in (getattr(model, "encoder", None), getattr(model, "decoder", None)):
        if stack is not None:
            stack._conifer = True
    for name, m in lora_layers(model).items():
        with torch.no_grad():
            m.lora_A.copy_(shared_A(name, m.r, m.lora_A.shape[1], cfg.seed, cfg.a_row_norm).to(m.lora_A))
        m._conifer_name = name
        m.forward = types.MethodType(_lora_forward, m)
    for n, p in model.named_parameters():
        p.requires_grad = ("lora_B" in n) and ("previous_lora" not in n)


# ================================================================================================
# 1. Frozen features phi(x) and module moments C_t (adapters switched off)
# ================================================================================================

def router_collator(collator, cfg):
    return dataclasses.replace(collator, drop_definition=cfg.drop_definition, extra_fn=None)


def _model_device(model):
    return next(model.parameters()).device


@torch.no_grad()
def encode(model, input_ids, attention_mask):
    """phi(x): mean of the frozen encoder's final hidden states over non-padding tokens, l2-normalised."""
    with lora_mode("off"):
        h = model.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True).last_hidden_state
    m = attention_mask.unsqueeze(-1).to(h.dtype)
    z = (h * m).sum(1) / m.sum(1).clamp(min=1)
    return F.normalize(z.float(), dim=-1)


@torch.no_grad()
def dataset_features(model, dataset, collator, batch_size):
    device, was_training = _model_device(model), model.training
    model.eval()
    out = []
    try:
        for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator):
            out.append(encode(model, batch["input_ids"].to(device), batch["attention_mask"].to(device)).cpu())
    finally:
        model.train(was_training)
    if not out:
        raise ValueError("CONIFER feature extraction requires a nonempty dataset")
    return torch.cat(out).double()


def _mask_kind(name):
    # inputs of encoder modules and of the cross-attention value projection are encoder tokens
    return "enc" if name.startswith("encoder.") or "EncDecAttention.lora_v" in name else "dec"


@torch.no_grad()
def collect_moments(model, dataset, collator, batch_size, max_examples, seed=0):
    """C_t^l = E_t[(A h)(A h)^T] over non-padding tokens on the frozen backbone; decoder uses teacher forcing."""
    device, was_training = _model_device(model), model.training
    model.eval()
    layers = lora_layers(model)
    acc = {n: torch.zeros(m.r, m.r, dtype=torch.float64, device=device) for n, m in layers.items()}
    cnt = {n: 0 for n in layers}
    masks = {}

    def hook_for(n):
        kind = _mask_kind(n)

        def hook(mod, inp, out):
            x, mk = inp[0], masks[kind]
            if tuple(x.shape[:2]) != tuple(mk.shape):
                raise RuntimeError(f"CONIFER moments: mask {tuple(mk.shape)} != input {tuple(x.shape)} at {n}")
            xa = (x.float() @ mod.lora_A.t().float())[mk].double()
            acc[n] += xa.T @ xa
            cnt[n] += xa.shape[0]
        return hook

    if max_examples and len(dataset) > max_examples:
        dataset = dataset.shuffle(seed=seed).select(range(max_examples))
    handles = [m.register_forward_hook(hook_for(n)) for n, m in layers.items()]
    try:
        with lora_mode("off"):
            for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator):
                ids, am, lab = batch["input_ids"].to(device), batch["attention_mask"].to(device), batch["labels"].to(device)
                masks["enc"], masks["dec"] = am.bool(), lab != collator.label_pad_token_id
                model(input_ids=ids, attention_mask=am, labels=lab)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    if any(cnt[n] == 0 for n in layers):
        raise ValueError("cannot fit moments for a module with no non-padding tokens")
    return OrderedDict((n, (acc[n] / cnt[n]).cpu()) for n in layers)


def regularize_moment(C, ridge):
    """C + ridge * max(tr(C)/r, 1e-12) I; freeze this metric before computing n, P or W.

    The ridge makes short-label decoder moments invertible. All reported damage and
    certificates refer to this explicitly regularized surrogate, including n_t.
    """
    C = _bsym(C.double())
    scale = C.diagonal(dim1=-2, dim2=-1).mean(-1).clamp(min=1e-12)
    return C + (ridge * scale)[..., None, None] * torch.eye(C.shape[-1], dtype=C.dtype, device=C.device)


def _spd_inverse(X):
    """Small symmetric positive-definite matrices; no independent serving-time ridge."""
    return torch.cholesky_inverse(torch.linalg.cholesky(_bsym(X)))


# ================================================================================================
# 2. Density keys: Student-t mixture on a k-means codebook (Sec. 4.1, Eq. 3)
# ================================================================================================

def kmeans(Z, K, iters=25, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = Z.shape[0]
    K = max(1, min(K, n))
    j = torch.randint(n, (1,), generator=g).item()
    centers, d2 = [Z[j]], ((Z - Z[j]) ** 2).sum(1)
    for _ in range(1, K):                                    # k-means++ seeding
        p = d2.clamp(min=0).cpu()
        j = torch.multinomial(p / p.sum(), 1, generator=g).item() if p.sum() > 0 else torch.randint(n, (1,), generator=g).item()
        centers.append(Z[j])
        d2 = torch.minimum(d2, ((Z - Z[j]) ** 2).sum(1))
    C = torch.stack(centers).clone()
    for _ in range(iters):                                   # Lloyd iterations
        a = torch.cdist(Z, C).argmin(1)
        for k in range(K):
            sel = a == k
            if sel.any():
                C[k] = Z[sel].mean(0)
    return C, torch.cdist(Z, C).argmin(1)


class StudentTMixture:
    """p_t(z) = sum_j w_j t_nu(z; mu_j, diag(s_j^2)); s_j^2 = (nu-2)/nu Var_j + eps (Eq. 3)."""

    def __init__(self, logw, mu, s2, nu):
        self.logw, self.mu, self.s2, self.nu = logw.double(), mu.double(), s2.double(), float(nu)
        if not torch.isfinite(self.s2).all() or (self.s2 <= 0).any():
            raise ValueError("Student-t scales must be finite and strictly positive")

    @classmethod
    def fit(cls, Z, K_max=16, nu=3.0, eps_rel=0.05, seed=0, min_per_cell=20):
        if nu <= 2 or eps_rel <= 0:
            raise ValueError("nu must exceed 2 and eps_rel must be positive")
        Z = Z.double()
        if Z.ndim != 2 or min(Z.shape) < 1 or not torch.isfinite(Z).all():
            raise ValueError("density fitting requires a nonempty matrix of finite features")
        n, p = Z.shape
        K = max(1, min(K_max, n // min_per_cell))
        _, a = kmeans(Z, K, seed=seed)
        eps = (eps_rel * Z.var(0, unbiased=False).mean()).clamp(min=1e-12)
        logw, mu, s2 = [], [], []
        for k in range(K):
            Zk = Z[a == k]
            if len(Zk) == 0:
                continue
            logw.append(math.log(len(Zk) / n))
            mu.append(Zk.mean(0))
            s2.append((nu - 2) / nu * Zk.var(0, unbiased=False) + eps)
        return cls(torch.tensor(logw, dtype=torch.float64, device=Z.device), torch.stack(mu), torch.stack(s2), nu)

    def log_prob(self, Z, chunk=256):
        p, nu = self.mu.shape[1], self.nu
        const = math.lgamma((nu + p) / 2) - math.lgamma(nu / 2) - 0.5 * p * math.log(nu * math.pi)
        inv = 1.0 / self.s2
        base = self.logw + const - 0.5 * torch.log(self.s2).sum(1)
        out = []
        for Zc in Z.split(chunk):
            Zc = Zc.to(self.mu)
            # Direct differences avoid cancellation for nearly identical embeddings.
            m = ((Zc[:, None] - self.mu[None]).square() * inv[None]).sum(-1)
            out.append(torch.logsumexp(base - 0.5 * (nu + p) * torch.log1p(m / nu), dim=1))
        return torch.cat(out)

    def sample(self, n, seed):
        rng = np.random.default_rng(seed)
        w = self.logw.exp().cpu().numpy()
        k = torch.from_numpy(rng.choice(len(w), size=n, p=w / w.sum()))
        eps = torch.from_numpy(rng.standard_normal((n, self.mu.shape[1])))
        g = torch.from_numpy(rng.chisquare(self.nu, size=n) / self.nu)
        mu, s2 = self.mu.cpu(), self.s2.cpu()
        return (mu[k] + s2[k].sqrt() * eps / g.sqrt()[:, None]).to(self.mu.device)

    def state(self):
        # Calibration and serving must use exactly the same stored score function.
        return {"logw": self.logw.cpu(), "mu": self.mu.cpu(), "s2": self.s2.cpu(), "nu": self.nu}

    @classmethod
    def from_state(cls, st, device="cpu"):
        return cls(st["logw"].double().to(device), st["mu"].double().to(device), st["s2"].double().to(device), st["nu"])


def stream_nll(logp, true_idx, grid):
    """l(tau) = -mean log pi_true(z; tau) for every tau in grid; logp: (m, #competitors)."""
    return torch.stack([-torch.log_softmax(logp / tau, dim=1)[:, true_idx].mean() for tau in grid])


def _load_key(d):
    key = torch.load(os.path.join(d, KEY_FILE), map_location="cpu", weights_only=True)
    if key.get("format_version") != KEY_VERSION:
        raise ValueError(f"{d}: legacy CONIFER key; refit density/calibration and moments with the corrected code")
    return key


def calibration_threshold(scores, alpha):
    scores = scores.double().sort().values
    if not 0 < alpha < 1 or not len(scores) or not torch.isfinite(scores).all():
        raise ValueError("calibration requires finite held-out scores and 0 < alpha < 1")
    k = math.ceil((1 - alpha) * (len(scores) + 1))
    return scores, k, scores[k - 1].item() if k <= len(scores) else float("inf")


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _tensor_hash(items):
    digest = hashlib.sha256()
    for name, tensor in items:
        t = tensor.detach().cpu().contiguous()
        digest.update(str((name, str(t.dtype), tuple(t.shape))).encode())
        digest.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def model_signature(model, collator, cfg):
    """Identity of the frozen feature map, input view, adapter coordinates and damage metric.

    Hash frozen backbone weights once per loaded model. Exclude the unused GainLoRA
    gate and all adapter parameters; shared A is checked separately, every time.
    """
    if not hasattr(model, "_conifer_backbone_hash"):
        model._conifer_backbone_hash = _tensor_hash(
            (n, p) for n, p in model.named_parameters()
            if not any(part in n for part in ("lora_", "trans_input", "prompt_key", "prompts_keys")))
    tok = collator.tokenizer
    tokenizer = {"class": type(tok).__name__, "vocab": tok.get_vocab(),
                 "special_tokens": tok.special_tokens_map, "padding_side": tok.padding_side,
                 "truncation_side": tok.truncation_side}
    if hasattr(tok, "backend_tokenizer"):
        backend = json.loads(tok.backend_tokenizer.to_str())
        for transient in ("padding", "truncation"):
            backend.pop(transient, None)
        tokenizer["backend"] = backend
    layers = lora_layers(model)
    return {
        "features": "frozen_encoder_mean_l2_v1", "backbone_sha256": model._conifer_backbone_hash,
        "model_config": {k: getattr(model.config, k, None) for k in (
            "model_type", "d_model", "d_kv", "d_ff", "num_layers", "num_decoder_layers", "num_heads",
            "relative_attention_num_buckets", "relative_attention_max_distance", "layer_norm_epsilon",
            "feed_forward_proj", "dense_act_fn", "tie_word_embeddings", "decoder_start_token_id",
            "pad_token_id", "eos_token_id")},
        "tokenizer_sha256": _json_hash(tokenizer),
        "source_length": collator.max_source_length, "target_length": collator.max_target_length,
        "label_pad_token_id": collator.label_pad_token_id,
        "drop_definition": cfg.drop_definition, "add_task_name": collator.add_task_name,
        "add_dataset_name": collator.add_dataset_name, "common_dataset_name": collator.common_dataset_name,
        "add_instruction_replay": collator.add_instruction_replay, "num_examples": collator.num_examples,
        "A_sha256": _tensor_hash((n, m.lora_A) for n, m in layers.items()),
        "scaling": {n: float(m.scaling) for n, m in layers.items()}, "moment_ridge": cfg.moment_ridge,
    }


def validate_signature(expected, actual):
    different = [k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k)]
    if different:
        raise ValueError("CONIFER checkpoint is incompatible with the current model/input settings: "
                         + ", ".join(sorted(different)))


def validate_previous_keys(model, collator, cfg, dirs):
    signature = model_signature(model, collator, cfg)
    for d in dirs:
        key = _load_key(d)
        validate_signature(key["signature"], signature)
        if key["alpha"] != cfg.alpha or not torch.equal(key["tau_grid"], cfg.tau_grid()):
            raise ValueError("conformal alpha or temperature grid changed between stages")
    return signature


# ================================================================================================
# 3. After training task t: everything CONIFER stores for the task (Alg. 1, lines 1-4)
# ================================================================================================

def fit_task_key(model, train_ds, dev_ds, collator, cfg, task_name, stage, prev_dirs, save_dir, log=print):
    device = _model_device(model)
    # A resumed Trainer may have reloaded a full model checkpoint after preflight.
    if hasattr(model, "_conifer_backbone_hash"):
        del model._conifer_backbone_hash
    signature = validate_previous_keys(model, collator, cfg, prev_dirs)
    rcoll = router_collator(collator, cfg)
    key_ds = train_ds
    if cfg.max_key_examples and len(key_ds) > cfg.max_key_examples:
        key_ds = key_ds.shuffle(seed=cfg.seed).select(range(cfg.max_key_examples))

    # --- density key on frozen features of training inputs (Eq. 3)
    Ztr = dataset_features(model, key_ds, rcoll, cfg.feature_batch_size)
    dens = StudentTMixture.fit(Ztr.to(device), cfg.K, cfg.nu, cfg.eps_rel, seed=cfg.seed + stage)
    log(f"[CONIFER] {task_name}: density with {len(dens.logw)} cells on {len(Ztr)} inputs, dim {Ztr.shape[1]}")

    # --- split-conformal threshold on held-out (dev) inputs (Sec. 4.4)
    Zdev = dataset_features(model, dev_ds, rcoll, cfg.feature_batch_size).to(device)
    scores, k, threshold = calibration_threshold(-dens.log_prob(Zdev).cpu(), cfg.alpha)
    m = len(scores)
    if k > m:
        log(f"[CONIFER] WARNING {task_name}: alpha={cfg.alpha} < 1/(m+1) with m={m}; threshold = +inf")

    # --- streaming temperature curve l_t(tau): task-t dev inputs vs tasks seen so far (Sec. 4.2)
    grid = cfg.tau_grid()
    prev_keys = [_load_key(d) for d in prev_dirs]
    for pk in prev_keys:
        assert torch.allclose(pk["tau_grid"], grid), "temperature grid changed between stages"
        assert pk["drop_definition"] == cfg.drop_definition, "router view changed between stages"
    competitors = [StudentTMixture.from_state(pk["density"], device) for pk in prev_keys] + [dens]
    logp_dev = torch.stack([d.log_prob(Zdev) for d in competitors], dim=1)
    curve = stream_nll(logp_dev, len(prev_keys), grid).cpu()

    # --- task Gaussian statistics (only for the ContLoRA / Latent-LoRA style baselines)
    mu = Ztr.mean(0)
    scatter = (Ztr - mu).T @ (Ztr - mu)

    # --- module moments C_t on the frozen backbone and n_t = sum_l ||B_t||_{C_t}^2  (Sec. 3, 4.7)
    raw_C = collect_moments(model, train_ds, collator, cfg.feature_batch_size, cfg.max_moment_examples, cfg.seed)
    C = {name: regularize_moment(Ct, cfg.moment_ridge) for name, Ct in raw_C.items()}
    layers = lora_layers(model)
    n_t = 0.0
    for name, Cl in C.items():
        B = layers[name].lora_B.detach().double().cpu()
        n_t += torch.sum((B @ Cl) * B).item()
    if not math.isfinite(n_t) or n_t <= 0:
        raise ValueError("task adapter has zero/nonfinite energy; train a nonzero adapter before fitting its key")
    log(f"[CONIFER] {task_name}: conformal m={m} k={k} threshold={threshold:.2f}, n_t={n_t:.4g}")

    key = {
        "format_version": KEY_VERSION, "signature": signature, "fit_config": dataclasses.asdict(cfg),
        "adapter_sha256": _tensor_hash((n, m.lora_B) for n, m in layers.items()),
        "task": task_name, "stage": stage, "alpha": cfg.alpha, "drop_definition": cfg.drop_definition,
        "density": dens.state(), "cal_scores": scores, "threshold": threshold, "m": m, "k": k,
        "tau_grid": grid, "tau_curve": curve,
        "C": C, "raw_C": raw_C, "n": n_t,
        "gauss_mean": mu, "gauss_scatter": scatter, "gauss_count": len(Ztr),
    }
    torch.save(key, os.path.join(save_dir, KEY_FILE))
    return key


# ================================================================================================
# 4. The adapter bank: posterior, conformal sets, consensus, damage, certificate, consolidation
# ================================================================================================

def _bsym(X):
    return 0.5 * (X + X.transpose(-1, -2))


class Bank:
    def __init__(self, dirs, device, cfg, scaling):
        self.cfg, self.device, self.scaling = cfg, device, scaling
        keys = [_load_key(d) for d in dirs]
        if not keys:
            raise ValueError("CONIFER requires at least one task key")
        self.signature = keys[0]["signature"]
        if self.signature.get("moment_ridge", cfg.moment_ridge) != cfg.moment_ridge:
            raise ValueError("moment ridge differs from the stored damage metric")
        for k in keys:
            validate_signature(self.signature, k["signature"])
            if k["alpha"] != cfg.alpha or not torch.equal(k["tau_grid"], cfg.tau_grid()):
                raise ValueError("conformal alpha or temperature grid differs from the stored keys")
            if any(value != scaling for value in k["signature"].get("scaling", {}).values()):
                raise ValueError("LoRA scaling differs from the stored adapters")
            if k["drop_definition"] != cfg.drop_definition:
                raise ValueError(f"key of {k['task']} was fitted with drop_definition={k['drop_definition']} but the "
                                 f"test view uses {cfg.drop_definition}: refit (exchangeability would be broken)")
        self.dirs, self.tasks, self.T = list(dirs), [k["task"] for k in keys], len(keys)
        if len(set(self.tasks)) != self.T:
            raise ValueError("each task may occur only once in the bank")
        self.dens = [StudentTMixture.from_state(k["density"], device) for k in keys]
        self.thr = torch.tensor([k["threshold"] for k in keys], dtype=torch.float64, device=device)
        self.grid = keys[0]["tau_grid"].to(device)
        self.curves = torch.stack([k["tau_curve"] for k in keys]).to(device)          # (T, G)
        self.names = list(keys[0]["C"].keys())

        # leaf adapters and moments
        Bfiles = [torch.load(os.path.join(d, "lora_weights_B.pt"), map_location="cpu", weights_only=True) for d in dirs]
        Afiles = [torch.load(os.path.join(d, "lora_weights_A.pt"), map_location="cpu", weights_only=True) for d in dirs]
        for key, weights in zip(keys, Bfiles):
            if key["adapter_sha256"] != _tensor_hash((nm, weights[nm + ".lora_B"]) for nm in self.names):
                raise ValueError("saved adapters do not match the task key fingerprint")
        self.A = {nm: Afiles[0][nm + ".lora_A"].clone() for nm in self.names}
        for nm in self.names:
            for Af in Afiles[1:]:
                if not torch.equal(Af[nm + ".lora_A"], Afiles[0][nm + ".lora_A"]):
                    raise ValueError(f"lora_A of {nm} differs between stages; CONIFER needs one shared frozen A")
        self.B = {nm: torch.stack([Bf[nm + ".lora_B"].float() for Bf in Bfiles]).to(device) for nm in self.names}
        self.C = torch.stack([torch.stack([_bsym(k["C"][nm].double()) for k in keys]) for nm in self.names]).to(device)
        self.n = torch.tensor([k["n"] for k in keys], dtype=torch.float64, device=device)
        if not torch.isfinite(self.n).all() or (self.n <= 0).any():
            raise ValueError("all task adapters must have finite, positive energy")
        _spd_inverse(self.C)  # fail here if a corrupt/non-regularized key is supplied
        energy = sum(torch.einsum("tdi,tij,tdj->t", self.B[nm].double(), self.C[l], self.B[nm].double())
                     for l, nm in enumerate(self.names))
        if not torch.allclose(energy, self.n, rtol=1e-6, atol=0):
            raise ValueError("saved adapters do not match the moments/energy in their task keys")

        # Gaussian baseline statistics (pooled, shrunk covariance over seen tasks)
        self.g_mu = torch.stack([k["gauss_mean"].double() for k in keys]).to(device)
        cov = sum(k["gauss_scatter"].double() for k in keys) / sum(k["gauss_count"] for k in keys)
        p = cov.shape[0]
        lam = cfg.gauss_shrink
        cov = (1 - lam) * cov + lam * torch.trace(cov) / p * torch.eye(p, dtype=torch.float64)
        # A zero-variance task must not crash even a consensus-only evaluation.
        cov = regularize_moment(cov, 1e-8)
        self.g_chol = torch.linalg.cholesky(cov.to(device))

        self._precompute_leaves()
        self.units, self.c, self.history = [[t] for t in range(self.T)], torch.zeros(self.T, dtype=torch.float64), []
        self.set_units(self.units)

    def validate_model(self, model, collator):
        validate_signature(self.signature, model_signature(model, collator, self.cfg))
        layers = lora_layers(model)
        if list(layers) != self.names:
            raise ValueError("active LoRA modules differ from the saved bank")
        for nm in self.names:
            if not torch.equal(layers[nm].lora_A.detach().cpu(), self.A[nm]):
                raise ValueError(f"active shared A differs from checkpoint at {nm}")

    # ---------------- static per-bank quantities (r x r Grams) ----------------
    def _precompute_leaves(self):
        B64 = torch.stack([self.B[nm].double() for nm in self.names])               # (L, T, d, r)
        self.GB = torch.einsum("ltdi,lsdj->ltsij", B64, B64)                         # B_t^T B_s
        self.F = self.C / self.n[None, :, None, None]                                # C_t / n_t
        self.KFF = self.F[:, :, None] @ self.GB @ self.F[:, None]                    # F_t B_t^T B_s F_s
        self.KBF = self.GB @ self.F[:, None]                                         # B_t^T B_s F_s
        idx = torch.arange(self.T, device=self.device)
        self.GBdiag = self.GB[:, idx, idx]
        self.tau_idx = int(self.curves.sum(0).argmin())
        self.tau = float(self.grid[self.tau_idx])

    def _slice(self, Tact):
        """View of the bank restricted to the first Tact tasks (used to replay consolidation stage by stage)."""
        sub = object.__new__(Bank)
        sub.cfg, sub.device, sub.scaling, sub.names, sub.grid = self.cfg, self.device, self.scaling, self.names, self.grid
        sub.signature, sub.A = self.signature, self.A
        sub.T, sub.tasks, sub.dirs, sub.dens = Tact, self.tasks[:Tact], self.dirs[:Tact], self.dens[:Tact]
        sub.thr, sub.curves, sub.n = self.thr[:Tact], self.curves[:Tact], self.n[:Tact]
        sub.B = {nm: b[:Tact] for nm, b in self.B.items()}
        sub.C = self.C[:, :Tact]
        sub.GB = self.GB[:, :Tact, :Tact]
        sub.F, sub.KFF, sub.KBF = self.F[:, :Tact], self.KFF[:, :Tact, :Tact], self.KBF[:, :Tact, :Tact]
        sub.GBdiag = self.GBdiag[:, :Tact]
        sub.tau_idx = int(sub.curves.sum(0).argmin())
        sub.tau = float(sub.grid[sub.tau_idx])
        sub.g_mu, sub.g_chol = self.g_mu[:Tact], self.g_chol
        return sub

    # ---------------- units of the consolidation tree ----------------
    def _membership(self, units):
        Mem = torch.zeros(len(units), self.T, dtype=torch.float64, device=self.device)
        for u, ts in enumerate(units):
            Mem[u, ts] = 1.0
        return Mem

    def _unit_grams(self, Mem):
        L, T, r = self.C.shape[0], self.T, self.C.shape[-1]
        U = Mem.shape[0]
        W = torch.einsum("us,lsij->luij", Mem, self.F)                                # W_u
        X = self.KFF.permute(0, 3, 4, 1, 2).reshape(L * r * r, T, T)
        Gu = (Mem @ X @ Mem.T).reshape(L, r, r, U, U).permute(0, 3, 4, 1, 2)          # P_u^T P_v
        return W, Gu

    def set_units(self, units):
        if not units or any(not u for u in units) or sorted(t for u in units for t in u) != list(range(self.T)):
            raise ValueError("units must partition the tasks exactly once")
        self.units = [sorted(u) for u in units]
        Mem = self._membership(self.units)
        self.Mem, self.unit_size = Mem, Mem.sum(1)
        self.W, self.Gu = self._unit_grams(Mem)
        self.Winv = _spd_inverse(self.W)
        self.HB = torch.einsum("vs,ltsij->ltvij", Mem, self.KBF)                     # B_t^T P_v
        # references for the bound: N_{u(t)} = P_{u(t)} W_{u(t)}^{-1}
        ut = torch.tensor([next(i for i, u in enumerate(self.units) if t in u) for t in range(self.T)], device=self.device)
        Wt_inv = self.Winv[:, ut]                                                    # (L, T, r, r)
        self.HN_units = Wt_inv[:, :, None] @ self.Gu[:, ut]                          # N_{u(t)}^T P_v
        self.HN_leaves = Wt_inv[:, :, None] @ self.HB[:, :, ut].permute(0, 2, 1, 3, 4).transpose(-1, -2)   # N_{u(t)}^T B_s
        self.RRN = Wt_inv @ self.Gu[:, ut, ut] @ Wt_inv                              # N^T N
        self._P = None

    @property
    def P(self):
        """Unit sums P_u (d_out x r per module), only needed for serving."""
        if self._P is None:
            self._P = {nm: torch.einsum("us,sdi,sij->udj", self.Mem, self.B[nm].double(), self.F[l])
                       for l, nm in enumerate(self.names)}
        return self._P

    # ---------------- router ----------------
    def log_dens(self, Z):
        Z = Z.to(self.device)
        return torch.stack([d.log_prob(Z) for d in self.dens], dim=1)                           # (N, T)

    def sets(self, logp):
        return (-logp) <= self.thr[None]                                                          # C(z), (N, T)

    def posterior(self, logp, tau):
        return torch.softmax(logp / tau, dim=1)

    def gauss_scores(self, Z, chunk=512):
        """-1/2 Mahalanobis distance to every task mean under the pooled shrunk covariance, (N, T)."""
        # Whiten each input once, rather than solving the same covariance system
        # separately for every task. Important for long streams of 1024-D features.
        means = torch.linalg.solve_triangular(self.g_chol, self.g_mu.T, upper=False).T
        out = []
        for Zc in Z.split(chunk):
            y = torch.linalg.solve_triangular(self.g_chol, Zc.to(self.g_mu).T, upper=False).T
            out.append(-0.5 * (y[:, None] - means[None]).square().sum(-1))
        return torch.cat(out)

    def weights(self, decoder, Z, logp=None, true=None, gauss=None):
        """Returns ("units", rho) for consensus decoders and ("leaves", w) for adapter-blending decoders."""
        logp = self.log_dens(Z) if logp is None else logp
        if decoder.startswith("consensus"):
            tau = 1.0 if decoder == "consensus_tau1" else self.tau
            if decoder == "consensus_in_set":
                S = self.sets(logp)
                logp = logp.masked_fill(S.any(1, keepdim=True) & ~S, -torch.inf)
            pi = self.posterior(logp, tau)
            return "units", (pi @ self.Mem.T) / self.unit_size[None]                             # rho_u
        N, T = logp.shape
        if decoder == "top1":
            return "leaves", F.one_hot(logp.argmax(1), T).double()
        if decoder == "blend":
            return "leaves", self.posterior(logp, self.tau)
        if decoder == "oracle":
            if true is None or (true < 0).any():
                raise ValueError("oracle decoder needs the true task of every input")
            return "leaves", F.one_hot(true.to(self.device).long(), T).double()
        g = self.gauss_scores(Z) if gauss is None else gauss
        if decoder == "gauss_top1":
            return "leaves", F.one_hot(g.argmax(1), T).double()
        if decoder == "gauss_topk":
            k = min(self.cfg.topk, T)
            w = torch.zeros_like(g)
            return "leaves", w.scatter_(1, g.topk(k, dim=1).indices, 1.0 / k)
        if decoder == "gauss_blend":
            return "leaves", torch.softmax(g, dim=1)
        raise ValueError(decoder)

    # ---------------- serving: one rank-r adapter per input and module ----------------
    def adapters(self, kind, w):
        if kind == "leaves":
            return {nm: (torch.einsum("bt,tdr->bdr", w, self.B[nm].double()) * self.scaling).float()
                    for nm in self.names}
        chol = torch.linalg.cholesky(_bsym(torch.einsum("bu,luij->lbij", w, self.W)))
        return {nm: (torch.cholesky_solve(torch.einsum("bu,udr->brd", w, self.P[nm]), chol[l])
                     .transpose(-1, -2) * self.scaling).float()
                for l, nm in enumerate(self.names)}

    # ---------------- damage delta_t(M(z)) for every input and task (Eq. 1) ----------------
    def damage(self, kind, w, ref="B", chunk=256):
        """(N, T) matrix of delta_t(M(z_i)).  ref="B": exact (leaf archived); ref="N": against N_{u(t)}."""
        if kind == "leaves":
            G, H = self.GB, (self.GB if ref == "B" else self.HN_leaves)
        else:
            G, H = self.Gu, (self.HB if ref == "B" else self.HN_units)
        RR = self.GBdiag if ref == "B" else self.RRN
        E = self.C[:, :, None] @ H                                                    # C_t R_t^T V_k
        t3 = torch.einsum("ltij,ltij->t", self.C, RR)
        out = []
        for wc in w.split(chunk):
            Y = _spd_inverse(torch.einsum("su,luij->lsij", wc, self.W)) if kind == "units" else None
            out.append(self._damage_chunk(G, E, t3, wc, Y))
        return torch.cat(out)

    def _damage_chunk(self, G, E, t3, w, Y):
        L, T, K, r = E.shape[0], E.shape[1], E.shape[2], E.shape[-1]
        S = w.shape[0]
        ww = (w[:, :, None] * w[:, None, :]).reshape(S, K * K)
        Q = (ww @ G.permute(1, 2, 0, 3, 4).reshape(K * K, L * r * r)).reshape(S, L, r, r).transpose(0, 1)
        if Y is not None:
            Q = Y.transpose(-1, -2) @ Q @ Y                                           # M^T M
        t1 = torch.einsum("ltij,lsij->st", self.C, Q)                                 # tr(C_t M^T M)
        if Y is None:
            t2 = w @ E.diagonal(dim1=-2, dim2=-1).sum(-1).sum(0).T                    # tr(C_t R_t^T M)
        else:
            Yt = Y.transpose(-1, -2).reshape(L, S, r * r)
            prod = E.reshape(L, T * K, r * r) @ Yt.transpose(1, 2)                    # tr(C_t R_t^T V_k Y_s)
            t2 = torch.einsum("ltks,sk->st", prod.reshape(L, T, K, S), w)
        return ((t1 - 2 * t2 + t3[None]) / self.n[None]).clamp(min=0)

    def damage_bound(self, kind, w):
        """Triangle bound; self.c stores sqrt(c_t) in the paper's notation (Thm. 5.4)."""
        dN = self.damage(kind, w, ref="N")
        return (dN.sqrt() + self.c.to(dN)[None]) ** 2

    # ---------------- consolidation (Alg. 3), replayed stage by stage, data-free ----------------
    def _merge_increment(self, units, a, b):
        """||N_{a u b} - N_old(s)||_{C_s} / sqrt(n_s) for every s in a u b (update of the stored bounds c_s)."""
        trio = [units[a], units[b], units[a] + units[b]]
        W3, G3 = self._unit_grams(self._membership(trio))
        W3inv = _spd_inverse(W3)
        NN = W3inv[:, :, None] @ G3 @ W3inv[:, None]                                  # N_x^T N_y
        inc = {}
        for x, part in ((0, units[a]), (1, units[b])):
            for s in part:
                d2 = torch.einsum("lij,lij->", self.C[:, s], NN[:, 2, 2] - NN[:, x, 2] - NN[:, 2, x] + NN[:, x, x])
                inc[s] = math.sqrt(max(d2.item(), 0.0) / self.n[s].item())
        return inc

    def leaf_to_unit_damage(self):
        """Exact delta_t(N_{u(t)}) (needs archived leaves) -- to compare with the stored bound c_t^2."""
        ut = [next(i for i, u in enumerate(self.units) if t in u) for t in range(self.T)]
        out = []
        for t, u in enumerate(ut):
            Wi = self.Winv[:, u]
            NtN = Wi @ self.Gu[:, u, u] @ Wi
            BtN = self.HB[:, t, u] @ Wi
            d = torch.einsum("lij,lij->", self.C[:, t], NtN - 2 * BtN + self.GBdiag[:, t]) / self.n[t]
            out.append(max(d.item(), 0.0))
        return out

    def consolidate(self, budget, n_sim, seed, log=print):
        if budget < 0 or n_sim <= 0:
            raise ValueError("budget must be nonnegative and n_sim positive")
        units, c, history = [], torch.zeros(self.T, dtype=torch.float64), []
        for s in range(self.T):
            units.append([s])
            if budget <= 0 or len(units) <= budget:
                continue
            sub = self._slice(s + 1)
            # simulate every stored task from its density (no data)
            Zs = [sub.dens[t].sample(n_sim, seed=(seed * 1000003 + s * 1009 + t)) for t in range(s + 1)]
            logps = [sub.log_dens(Z) for Z in Zs]
            # simulator temperature: simulated streaming NLL (same stage order) = real one recorded at arrival
            L_real = sub.curves.sum(0)[sub.tau_idx].item()
            sim_grid = torch.tensor(np.geomspace(1.0, 10 * self.cfg.tau_max, 61), dtype=torch.float64)
            L_sim = sum(stream_nll(logps[q][:, : q + 1], q, sim_grid) for q in range(s + 1))
            sim_idx = int((L_sim - L_real).abs().argmin().item())
            tau_sim = float(sim_grid[sim_idx])
            pi = torch.softmax(torch.cat(logps) / tau_sim, dim=1)
            true = torch.arange(s + 1, device=self.device).repeat_interleave(n_sim)
            idx = torch.arange(len(true), device=self.device)

            def cost(us):
                sub.set_units(us)
                rho = (pi @ sub.Mem.T) / sub.unit_size[None]
                return sub.damage("units", rho)[idx, true].mean().item()

            while len(units) > budget:
                base = cost(units)
                best = None
                for a in range(len(units)):
                    for b in range(a + 1, len(units)):
                        cand = [u for i, u in enumerate(units) if i not in (a, b)] + [units[a] + units[b]]
                        delta = cost(cand) - base
                        if best is None or delta < best[0]:
                            best = (delta, a, b)
                delta, a, b = best
                sub.set_units(units)
                for t_, inc in sub._merge_increment(units, a, b).items():
                    c[t_] += inc
                merged = sorted(units[a] + units[b])
                history.append({"stage": s + 1, "merged": [[self.tasks[t] for t in units[a]], [self.tasks[t] for t in units[b]]],
                                "sim_cost": delta, "tau_sim": tau_sim,
                                "sim_nll": float(L_sim[sim_idx]), "recorded_nll": L_real,
                                "sim_nll_gap": float(abs(L_sim[sim_idx] - L_real))})
                log(f"[CONIFER] stage {s + 1}: merge {units[a]} + {units[b]}  (simulated cost {delta:+.4f}, tau_sim {tau_sim:.3g})")
                units = [u for i, u in enumerate(units) if i not in (a, b)] + [merged]
        self.c, self.history = c, history
        self.set_units(units)


class CompactBank(Bank):
    """Self-contained consensus inference: unit sums, per-task keys/moments and certificate bounds.

    Contains no leaf B tensors or paths to archived adapters. Consolidation/benchmark
    analysis uses Bank; this checkpoint is the deployable frontier of that tree.
    """

    def __init__(self, state, device="cpu"):
        if state.get("format_version") != KEY_VERSION:
            raise ValueError("unsupported compact CONIFER bank version")
        self.device = torch.device(device)
        self.cfg = ConiferConfig(**state["config"])
        self.signature, self.scaling = state["signature"], state["scaling"]
        self.tasks, self.names, self.units = state["tasks"], list(state["P"]), state["units"]
        self.T = len(self.tasks)
        if sorted(t for u in self.units for t in u) != list(range(self.T)) or any(not u for u in self.units):
            raise ValueError("compact units must partition all tasks")
        self.A = state["A"]
        self.dens = [StudentTMixture.from_state(s, self.device) for s in state["densities"]]
        self.thr = state["thresholds"].double().to(self.device)
        self.C, self.n = state["C"].double().to(self.device), state["n"].double().to(self.device)
        self.W = state["W"].double().to(self.device)
        self._P = {nm: value.double().to(self.device) for nm, value in state["P"].items()}
        self.c, self.tau = state["sqrt_c"].double().to(self.device), state["tau"]
        self.history = state["history"]
        self.Mem = self._membership(self.units)
        self.unit_size = self.Mem.sum(1)
        self.Winv = _spd_inverse(self.W)
        self.Gu = torch.stack([torch.einsum("udi,vdj->uvij", self.P[nm], self.P[nm]) for nm in self.names])
        ut = self.Mem.argmax(0)
        Wi = self.Winv[:, ut]
        self.HN_units = Wi[:, :, None] @ self.Gu[:, ut]
        self.RRN = Wi @ self.Gu[:, ut, ut] @ Wi

    @classmethod
    def from_bank(cls, bank, device="cpu"):
        state = {
            "format_version": KEY_VERSION, "config": dataclasses.asdict(bank.cfg),
            "signature": bank.signature, "scaling": bank.scaling,
            "tasks": list(bank.tasks), "units": [list(u) for u in bank.units],
            "A": {nm: a.detach().cpu().clone() for nm, a in bank.A.items()},
            "densities": [d.state() for d in bank.dens], "thresholds": bank.thr.cpu().clone(),
            "C": bank.C.cpu().clone(), "n": bank.n.cpu().clone(), "W": bank.W.cpu().clone(),
            "P": {nm: p.cpu().clone() for nm, p in bank.P.items()},
            "sqrt_c": bank.c.cpu().clone(), "tau": bank.tau, "history": list(bank.history),
        }
        return cls(state, device)

    def save(self, path):
        # Same minimal schema as from_bank; no derived Gram matrices are serialized.
        state = {
            "format_version": KEY_VERSION, "config": dataclasses.asdict(self.cfg),
            "signature": self.signature, "scaling": self.scaling, "tasks": self.tasks,
            "units": self.units, "A": self.A, "densities": [d.state() for d in self.dens],
            "thresholds": self.thr.cpu(), "C": self.C.cpu(), "n": self.n.cpu(),
            "W": self.W.cpu(), "P": {nm: p.cpu() for nm, p in self.P.items()},
            "sqrt_c": self.c.cpu(), "tau": self.tau, "history": self.history,
        }
        torch.save(state, path)

    @classmethod
    def load(cls, path, device="cpu"):
        return cls(torch.load(path, map_location="cpu", weights_only=True), device)

    def weights(self, decoder, Z, logp=None, true=None):
        if decoder not in ("consensus", "consensus_tau1", "consensus_in_set"):
            raise ValueError(f"{decoder} needs archived leaf adapters; compact banks serve consensus decoders")
        return super().weights(decoder, Z, logp=logp)

    def damage(self, kind, w, ref="N", chunk=256):
        if kind != "units" or ref != "N":
            raise ValueError("compact banks can measure damage only against stored unit consensuses")
        return super().damage(kind, w, ref="N", chunk=chunk)

    def certificate(self, Z, decoder="consensus"):
        logp = self.log_dens(Z)
        S = self.sets(logp)
        kind, w = self.weights(decoder, Z, logp=logp)
        bounds = self.damage_bound(kind, w)
        D = bounds.masked_fill(~S, -torch.inf).max(1).values
        novel = ~S.any(1)
        # No certificate is asserted for an empty conformal set.
        return {"set": S, "damage_bound": D.masked_fill(novel, torch.nan), "novel": novel}


# ================================================================================================
# 5. Routing report: coverage, set sizes, certificate validity, damage of every decoder (Sec. 6/7 metrics)
# ================================================================================================

@torch.no_grad()
def routing_report(bank, Z, true, task_names):
    logp = bank.log_dens(Z)
    gauss = bank.gauss_scores(Z)
    S = bank.sets(logp)
    N, T = logp.shape
    idx = torch.arange(N, device=bank.device)
    true = true.to(bank.device).long()
    if (true < 0).any():
        raise ValueError("test inputs from a task that is not in the bank")
    cover = S[idx, true]
    per_task = lambda v: {task_names[t]: float(v[true == t].float().mean()) for t in range(T) if (true == t).any()}

    rep = {
        "T": T, "tau": bank.tau, "alpha": bank.cfg.alpha, "units": [[bank.tasks[t] for t in u] for u in bank.units],
        "num_units": len(bank.units), "merge_history": bank.history,
        "generated_decoders": bank.cfg.decoder_list(),
        "coverage": float(cover.float().mean()), "coverage_per_task": per_task(cover),
        "set_size": float(S.sum(1).float().mean()), "set_size_per_task": per_task(S.sum(1).double()),
        "novel_rate": float((~S.any(1)).float().mean()),
        "router_top1_acc": float((logp.argmax(1) == true).float().mean()),
        "gauss_top1_acc": float((gauss.argmax(1) == true).float().mean()),
        "bound_c": {bank.tasks[t]: float(bank.c[t] ** 2) for t in range(T)},
        "bound_sqrt_c": {bank.tasks[t]: float(bank.c[t]) for t in range(T)},
        "damage_metric": "regularized_module_output", "moment_ridge": bank.cfg.moment_ridge,
        "archived_leaf_adapters": T,
        "archive_adapter_bytes": sum(b.numel() * b.element_size() for b in bank.B.values()),
        "compact_adapter_bytes": sum(p.numel() * p.element_size() for p in bank.P.values()),
        "exact_sqrt_damage_leaf_to_unit": {bank.tasks[t]: math.sqrt(v) for t, v in enumerate(bank.leaf_to_unit_damage())},
        "damage": {}, "damage_per_task": {},
    }
    for dec in DECODERS:
        kind, w = bank.weights(dec, Z, logp=logp, true=true, gauss=gauss)
        dmg = bank.damage(kind, w)
        d_true = dmg[idx, true]
        rep["damage"][dec] = float(d_true.mean())
        rep["damage_per_task"][dec] = per_task(d_true)
        if dec == "consensus":
            D = torch.where(S, dmg, torch.full_like(dmg, -float("inf"))).max(1).values
            Db = torch.where(S, bank.damage_bound(kind, w), torch.full_like(dmg, -float("inf"))).max(1).values
            has = S.any(1)
            rep["certificate_valid"] = float(((d_true <= D + 1e-9) & has).float().mean())
            rep["certificate_valid_bound"] = float(((d_true <= Db + 1e-9) & has).float().mean())
            rep["certificate_mean"] = float(D[has].mean()) if has.any() else float("nan")
            rep["certificate_bound_mean"] = float(Db[has].mean()) if has.any() else float("nan")
    arrays = {"logp": logp.cpu().numpy(), "true": true.cpu().numpy(), "threshold": bank.thr.cpu().numpy(),
              "tau": np.array(bank.tau)}
    return rep, arrays


# ================================================================================================
# 6. Stage-level prediction: bank, consolidation, report, routed generation for each decoder
# ================================================================================================

def make_extra_fn(collator, cfg, task2id):
    """Extra tensors for routed prediction: true task ids (oracle) and the router view if it differs."""
    rcoll = router_collator(collator, cfg) if cfg.drop_definition != collator.drop_definition else None

    def fn(batch):
        out = {"conifer_task_ids": torch.tensor([task2id.get(x["Dataset"], -1) for x in batch])}
        if rcoll is not None:
            enc = rcoll(batch)
            out["conifer_router_input_ids"] = enc["input_ids"]
            out["conifer_router_attention_mask"] = enc["attention_mask"]
        return out
    return fn


class Router:
    """Attached to the trainer; computes the per-example adapters of one decoder for a batch."""

    def __init__(self, bank, decoder):
        self.bank, self.decoder = bank, decoder

    @torch.no_grad()
    def adapters_for(self, model, input_ids, attention_mask, task_ids):
        Z = encode(model, input_ids, attention_mask).double()
        kind, w = self.bank.weights(self.decoder, Z, true=task_ids)
        return {nm: M.to(input_ids.device) for nm, M in self.bank.adapters(kind, w).items()}


def predict_stage(trainer, model, predict_ds, collator, cfg, bank_dirs, output_dir, log=print, generation_kwargs=None):
    device = _model_device(model)
    scaling = next(iter(lora_layers(model).values())).scaling
    # Archived leaves stay on CPU for scientific comparisons. Only compact unit
    # sums enter GPU memory for consensus serving.
    bank = Bank(bank_dirs, torch.device("cpu"), cfg, scaling)
    bank.validate_model(model, collator)
    if cfg.budget > 0:
        bank.consolidate(cfg.budget, cfg.n_sim, cfg.seed, log=log)
    log(f"[CONIFER] bank of {bank.T} tasks, {len(bank.units)} units, tau={bank.tau:.4g}")
    compact = CompactBank.from_bank(bank, device)
    compact_path = os.path.join(output_dir, BANK_FILE)
    compact.save(compact_path)

    # routing report on the test inputs (no generation needed)
    task2id = {t: i for i, t in enumerate(bank.tasks)}
    true = torch.tensor([task2id.get(x, -1) for x in predict_ds["Dataset"]])
    Z = dataset_features(model, predict_ds, router_collator(collator, cfg), cfg.feature_batch_size)
    rep, arrays = routing_report(bank, Z, true, bank.tasks)
    rep["compact_checkpoint_bytes"] = os.path.getsize(compact_path)
    # Every score file must identify the precise evaluation that produced it.
    generation_kwargs = generation_kwargs or {}
    experiment_id = _json_hash({"signature": bank.signature,
                               "config": {k: v for k, v in dataclasses.asdict(cfg).items() if k != "decoders"},
                               "generation": generation_kwargs})
    bank_tensors = list(bank.B.items()) + [("C", bank.C), ("n", bank.n), ("curves", bank.curves),
                                         ("gauss_mean", bank.g_mu), ("gauss_chol", bank.g_chol)]
    bank_tensors += [(f"density{t}.{name}", getattr(d, name)) for t, d in enumerate(bank.dens)
                     for name in ("logw", "mu", "s2")]
    evaluation_id = _json_hash({"bank": _tensor_hash(bank_tensors),
                               "signature": bank.signature, "thresholds": bank.thr.tolist(),
                               "units": bank.units, "tau": bank.tau,
                               "config": {k: v for k, v in dataclasses.asdict(cfg).items() if k != "decoders"},
                               "generation": generation_kwargs,
                               "test_data": getattr(predict_ds, "_fingerprint", None)})
    rep["evaluation_id"] = evaluation_id
    rep["experiment_id"] = experiment_id
    with open(os.path.join(output_dir, REPORT_FILE), "w") as f:
        json.dump(rep, f, indent=2)
    np.savez_compressed(os.path.join(output_dir, ROUTING_FILE), **arrays)
    log(f"[CONIFER] coverage {rep['coverage']:.3f}, set size {rep['set_size']:.2f}, "
        f"certificate valid {rep['certificate_valid']:.3f}, damage consensus {rep['damage']['consensus']:.4f} "
        f"(top1 {rep['damage']['top1']:.4f}, oracle {rep['damage']['oracle']:.4f})")

    # routed generation
    old_view, old_extra = collator.drop_definition, collator.extra_fn
    collator.drop_definition = cfg.drop_definition
    collator.extra_fn = make_extra_fn(collator, cfg, task2id)
    results = {}
    try:
        for i, dec in enumerate(cfg.decoder_list()):
            trainer.conifer_router = Router(compact if dec.startswith("consensus") else bank, dec)
            out = trainer.predict(predict_ds, metric_key_prefix="predict", **generation_kwargs)
            metrics = out.metrics
            metrics["predict_samples"] = len(predict_ds)
            metrics.update({"conifer_budget": cfg.budget, "conifer_num_units": len(bank.units),
                            "conifer_tau": bank.tau, "conifer_drop_definition": cfg.drop_definition,
                            "conifer_evaluation_id": evaluation_id, "conifer_experiment_id": experiment_id})
            with open(os.path.join(output_dir, f"all_results_{dec}.json"), "w") as f:
                json.dump(metrics, f, indent=2)
            src = os.path.join(output_dir, "predict_eval_predictions.jsonl")
            if os.path.exists(src):
                os.replace(src, os.path.join(output_dir, f"predict_eval_predictions_{dec}.jsonl"))
            if i == 0:                                            # primary decoder -> all_results.json (score.py)
                trainer.log(metrics)
                trainer.log_metrics("predict", metrics)
                trainer.save_metrics("predict", metrics)
            results[dec] = metrics
    finally:
        trainer.conifer_router = None
        collator.drop_definition, collator.extra_fn = old_view, old_extra
    return results
