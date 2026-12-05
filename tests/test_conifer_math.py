"""Numerical checks of the CONIFER theory against src/conifer.py (CPU, no GPU or model needed).

    python tests/test_conifer_math.py
"""
import math
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import conifer as cf  # noqa: E402

torch.set_default_dtype(torch.float64)
D_OUT, D_IN, R, P_FEAT = 12, 10, 3, 6
NAMES = ["encoder.m0.lora_q", "encoder.m0.lora_v", "decoder.m1.lora_q"]
_TEMP_BANKS = []


def synth_features(task, n, rng, centres):
    """Heavy-tailed, non-Gaussian features; tasks 0/1 share inputs (aliased), others are separated."""
    centre = np.zeros(P_FEAT) if task in (0, 1) else centres[task]
    u = rng.standard_normal((n, P_FEAT)) * (0.5 if task in (0, 1) else 0.5 + 0.2 * task)
    u *= np.sqrt(3 / rng.chisquare(3, size=(n, 1)))
    u[:, 0] += 0.5 * (u[:, 1] ** 2 - 1)
    return torch.tensor(centre + u)


def make_bank(T=5, seed=0, alpha=0.1, n_train=400, n_cal=200, rank_deficient=False):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    cfg = cf.ConiferConfig(alpha=alpha, K=4, tau_points=21, tau_max=100.0, n_sim=60)
    temporary = tempfile.TemporaryDirectory()
    _TEMP_BANKS.append(temporary)
    root = temporary.name
    A = {nm: cf.shared_A(nm, R, D_IN, 0, 1.0) for nm in NAMES}
    dirs, Bs, Cs, held = [], [], [], []
    family = [torch.randn(D_OUT, R) for _ in range(2)]
    centres = [rng.normal(0, 3, P_FEAT) + 4 * t for t in range(T)]     # fixed per task: train/cal/test exchangeable
    for t in range(T):
        d = os.path.join(root, f"{t + 1}-task{t}", "saved_weights")
        os.makedirs(d)
        B = {nm: (family[t % 2] + 0.5 * torch.randn(D_OUT, R)).float().double() for nm in NAMES}
        C = {}
        for nm in NAMES:
            X = torch.randn(50, R)
            if rank_deficient:
                X[:, 1:] = X[:, :1]
            C[nm] = cf.regularize_moment(X.T @ X / 50, cfg.moment_ridge)
        torch.save({nm + ".lora_A": A[nm] for nm in NAMES}, os.path.join(d, "lora_weights_A.pt"))
        torch.save({nm + ".lora_B": B[nm].float() for nm in NAMES}, os.path.join(d, "lora_weights_B.pt"))
        Ztr, Zcal, Zte = (synth_features(t, n, rng, centres) for n in (n_train, n_cal, 300))
        dens = cf.StudentTMixture.fit(Ztr, cfg.K, cfg.nu, cfg.eps_rel, seed=t)
        scores = (-dens.log_prob(Zcal)).sort().values
        k = math.ceil((1 - alpha) * (n_cal + 1))
        prev = [cf.StudentTMixture.from_state(torch.load(os.path.join(dd, cf.KEY_FILE))["density"]) for dd in dirs]
        logp = torch.stack([dd.log_prob(Zcal) for dd in prev + [dens]], 1)
        n_t = sum(torch.trace(B[nm] @ C[nm].double() @ B[nm].T).item() for nm in NAMES)
        torch.save({"format_version": cf.KEY_VERSION, "signature": {"fixture": "math-v2"},
                    "adapter_sha256": cf._tensor_hash((nm, B[nm].float()) for nm in NAMES),
                    "task": f"task{t}", "stage": t, "alpha": alpha, "drop_definition": False,
                    "density": dens.state(), "cal_scores": scores, "threshold": scores[k - 1].item(), "m": n_cal, "k": k,
                    "tau_grid": cfg.tau_grid(), "tau_curve": cf.stream_nll(logp, len(prev), cfg.tau_grid()),
                    "C": C, "n": n_t, "gauss_mean": Ztr.mean(0).float(),
                    "gauss_scatter": ((Ztr - Ztr.mean(0)).T @ (Ztr - Ztr.mean(0))).float(), "gauss_count": n_train},
                   os.path.join(d, cf.KEY_FILE))
        dirs.append(d); Bs.append(B); Cs.append(C); held.append(Zte)
    bank = cf.Bank(dirs, torch.device("cpu"), cfg, scaling=1.0)
    return bank, Bs, Cs, held, dirs, cfg


def direct_damage(M, B, C, n):
    """Eq. (1) with explicit d_out x r matrices."""
    return sum(torch.trace((M[nm] - B[nm]) @ C[nm].double() @ (M[nm] - B[nm]).T).item() for nm in NAMES) / n


def explicit_consensus(bank, rho, Bs, Cs):
    out = {}
    for nm in NAMES:
        Pbar, Wbar = 0, 0
        for u, ts in enumerate(bank.units):
            P = sum(Bs[s][nm] @ Cs[s][nm].double() / bank.n[s].item() for s in ts)
            W = sum(Cs[s][nm].double() / bank.n[s].item() for s in ts)
            Pbar, Wbar = Pbar + rho[u] * P, Wbar + rho[u] * W
        out[nm] = Pbar @ torch.linalg.inv(Wbar)
    return out


def test_gram_damage_matches_direct():
    bank, Bs, Cs, held, _, _ = make_bank()
    bank.set_units([[0, 1], [2], [3, 4]])
    Z = torch.cat(held)[::50]
    kind, rho = bank.weights("consensus", Z)
    dmg = bank.damage(kind, rho)
    M_served = bank.adapters(kind, rho)
    for i in range(len(Z)):
        M = explicit_consensus(bank, rho[i], Bs, Cs)
        for nm in NAMES:
            assert torch.allclose(M_served[nm][i].double(), M[nm], atol=1e-4), "served adapter != Eq. (5)"
        for t in range(bank.T):
            assert abs(dmg[i, t].item() - direct_damage(M, Bs[t], Cs[t], bank.n[t].item())) < 1e-6
    kind, w = bank.weights("blend", Z)
    dmg = bank.damage(kind, w)
    for i in range(len(Z)):
        M = {nm: sum(w[i, t] * Bs[t][nm] for t in range(bank.T)) for nm in NAMES}
        for t in range(bank.T):
            assert abs(dmg[i, t].item() - direct_damage(M, Bs[t], Cs[t], bank.n[t].item())) < 1e-6
    # bound reference N_{u(t)}
    kind, rho = bank.weights("consensus", Z)
    dN = bank.damage(kind, rho, ref="N")
    for i in range(len(Z)):
        M = explicit_consensus(bank, rho[i], Bs, Cs)
        for t in range(bank.T):
            u = next(j for j, us in enumerate(bank.units) if t in us)
            e = torch.zeros(len(bank.units)); e[u] = 1
            N = explicit_consensus(bank, e, Bs, Cs)
            ref = sum(torch.trace((M[nm] - N[nm]) @ Cs[t][nm].double() @ (M[nm] - N[nm]).T).item() for nm in NAMES) / bank.n[t].item()
            assert abs(dN[i, t].item() - ref) < 1e-6
    print("ok  Gram-space damage / served adapter == explicit Eq. (1), (5)")


def test_consensus_is_posterior_optimal():  # Proposition 5.5
    bank, Bs, Cs, held, _, _ = make_bank()
    Z = torch.cat(held)[::97]
    kind, rho = bank.weights("consensus", Z)
    pi = bank.posterior(bank.log_dens(Z), bank.tau)
    g = torch.Generator().manual_seed(1)
    for i in range(len(Z)):
        M = explicit_consensus(bank, rho[i], Bs, Cs)
        obj = lambda MM: sum(pi[i, t].item() * direct_damage(MM, Bs[t], Cs[t], bank.n[t].item()) for t in range(bank.T))
        base = obj(M)
        for _ in range(5):
            Mp = {nm: M[nm] + 1e-2 * torch.randn(M[nm].shape, generator=g) for nm in NAMES}
            assert obj(Mp) >= base - 1e-12
        # and better than the linear blend sum_t pi_t B_t
        Mb = {nm: sum(pi[i, t] * Bs[t][nm] for t in range(bank.T)) for nm in NAMES}
        assert obj(Mb) >= base - 1e-12
    print("ok  Prop. 5.5: consensus minimises posterior-expected damage (beats perturbations and blending)")


def test_merge_identity():  # Theorem 5.6
    bank, Bs, Cs, held, _, _ = make_bank()
    Z = torch.cat(held)[::61]
    pi = bank.posterior(bank.log_dens(Z), bank.tau)
    before = [[0], [1], [2, 3], [4]]
    a, b = 1, 2
    after = [[0], [4], [1, 2, 3]]
    for i in range(len(Z)):
        rho_b = torch.stack([pi[i, u].mean() for u in before])
        rho_a = torch.stack([pi[i, u].mean() for u in after])
        bank.set_units(before); M = explicit_consensus(bank, rho_b, Bs, Cs)
        bank.set_units(after); M2 = explicit_consensus(bank, rho_a, Bs, Cs)
        sa, sb = len(before[a]), len(before[b])
        for nm in NAMES:
            Pa = sum(Bs[s][nm] @ Cs[s][nm].double() / bank.n[s].item() for s in before[a])
            Pb = sum(Bs[s][nm] @ Cs[s][nm].double() / bank.n[s].item() for s in before[b])
            Wa = sum(Cs[s][nm].double() / bank.n[s].item() for s in before[a])
            Wb = sum(Cs[s][nm].double() / bank.n[s].item() for s in before[b])
            Wp = sum(rho_a[u] * sum(Cs[s][nm].double() / bank.n[s].item() for s in us) for u, us in enumerate(after))
            pred = (rho_b[b] - rho_b[a]) / (sa + sb) * (sb * (Pa - M[nm] @ Wa) - sa * (Pb - M[nm] @ Wb)) @ torch.linalg.inv(Wp)
            assert torch.allclose(M2[nm] - M[nm], pred, atol=1e-8), "Thm 5.6 identity fails"
    # (a): equal posteriors -> merge leaves M unchanged
    rho = torch.tensor([0.3, 0.2, 0.2, 0.3])
    bank.set_units([[0], [1], [2], [3, 4]]); M = explicit_consensus(bank, rho, Bs, Cs)
    bank.set_units([[0], [1, 2], [3, 4]]); M2 = explicit_consensus(bank, torch.tensor([0.3, 0.2, 0.3]), Bs, Cs)
    assert all(torch.allclose(M[nm], M2[nm], atol=1e-10) for nm in NAMES)
    print("ok  Thm. 5.6: merge identity holds exactly; equal rho -> served adapter unchanged")


def test_certificate_bound_after_merges():  # Theorem 5.4
    bank, Bs, Cs, held, _, cfg = make_bank()
    bank.consolidate(budget=2, n_sim=cfg.n_sim, seed=0, log=lambda *_: None)
    assert len(bank.units) == 2
    exact = bank.leaf_to_unit_damage()
    for t in range(bank.T):
        assert math.sqrt(exact[t]) <= bank.c[t].item() + 1e-9, "stored c_t must bound sqrt(delta_t(N_u))"
    Z = torch.cat(held)
    for dec in cf.DECODERS:
        true = torch.arange(bank.T).repeat_interleave(300)
        kind, w = bank.weights(dec, Z, true=true)
        d = bank.damage(kind, w)
        db = bank.damage_bound(kind, w)
        assert (d <= db * (1 + 1e-6) + 1e-7).all(), f"delta <= delta-bar fails for {dec}"
    # self.c is sqrt(c_t) in the paper, which writes (sqrt(delta^N) + sqrt(c_t))^2.
    print(f"ok  Thm. 5.4: delta <= (sqrt(delta^N)+c)^2 for all decoders after consolidation "
          "(code c stores the square root of the paper's c_t)")


def test_conformal_coverage_is_frozen():  # Lemma 5.2 + Theorem 5.3
    covs = []
    for seed in range(6):
        bank, _, _, held, dirs, cfg = make_bank(seed=seed, alpha=0.1)
        Z = torch.cat(held)
        true = torch.arange(bank.T).repeat_interleave(300)
        S = bank.sets(bank.log_dens(Z))
        covs.append(S[torch.arange(len(Z)), true].double().mean().item())
        # memberships of old tasks do not change when tasks are added
        small = cf.Bank(dirs[:3], torch.device("cpu"), cfg, 1.0)
        S3 = small.sets(small.log_dens(Z))
        assert torch.equal(S3, S[:, :3])
    m = 200; k = math.ceil(0.9 * (m + 1))
    assert 0.86 < np.mean(covs) < 0.94, covs
    print(f"ok  Thm. 5.3 / Lemma 5.2: coverage {np.mean(covs):.3f} (target >= {k / (m + 1):.3f}), memberships frozen")


def test_consolidation_simulated_vs_real_cost():
    """Code check: consolidation reaches the budget with the expected number of merges.
    Diagnostic (printed, not asserted): simulated vs. real merge costs.  Tasks 0/1 share inputs (aliased)."""
    bank, _, _, held, _, cfg = make_bank(T=5)
    bank.consolidate(budget=4, n_sim=cfg.n_sim, seed=0, log=lambda *_: None)
    assert len(bank.units) == 4 and len(bank.history) == 1
    merged = sorted(sum(bank.history[0]["merged"], []))
    # real cost of every merge on held-out inputs (needs data; for diagnosis only)
    Z = torch.cat(held); true = torch.arange(5).repeat_interleave(300); idx = torch.arange(len(Z))
    pi = bank.posterior(bank.log_dens(Z), bank.tau)

    def real(units):
        bank.set_units(units)
        return bank.damage("units", (pi @ bank.Mem.T) / bank.unit_size[None])[idx, true].mean().item()
    base = real([[t] for t in range(5)])
    costs = {(a, b): real([[t] for t in range(5) if t not in (a, b)] + [[a, b]]) - base
             for a in range(5) for b in range(a + 1, 5)}
    best_real = min(costs, key=costs.get)
    print(f"ok  consolidation reaches the budget; simulated choice {merged} "
          f"(real cost {costs[tuple(int(x[-1]) for x in merged)]:+.3f}), real best {list(best_real)} "
          f"(real cost {costs[best_real]:+.3f})")


if __name__ == "__main__":
    test_gram_damage_matches_direct()
    test_consensus_is_posterior_optimal()
    test_merge_identity()
    test_certificate_bound_after_merges()
    test_conformal_coverage_is_frozen()
    test_consolidation_simulated_vs_real_cost()
    print("all CONIFER math checks passed")
