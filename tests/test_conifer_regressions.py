"""CPU regressions for score persistence, singular moments and standalone serving.

Run with pytest, or directly with Python (only numpy/torch are needed).
"""
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from test_conifer_math import make_bank, NAMES, R, D_IN, D_OUT
import conifer as cf


class ConiferRegressions(unittest.TestCase):
    def test_density_scores_and_boundary_survive_serialization(self):
        g = torch.Generator().manual_seed(19)
        train = torch.randn(80, 6, generator=g) * 0.01 + 0.123456789
        held = torch.randn(29, 6, generator=g) * 0.01 + 0.123456789
        density = cf.StudentTMixture.fit(train, K_max=3)
        scores, k, threshold = cf.calibration_threshold(-density.log_prob(held), 0.1)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "density.pt"
            torch.save(density.state(), path)
            restored = cf.StudentTMixture.from_state(torch.load(path, weights_only=True))
        self.assertTrue(torch.equal(density.log_prob(held), restored.log_prob(held)))
        self.assertEqual(int((-restored.log_prob(held) <= threshold).sum()), k)
        self.assertEqual(scores[k - 1].item(), threshold)

    def test_constant_features_have_valid_density(self):
        Z = torch.full((40, 5), 0.5)
        density = cf.StudentTMixture.fit(Z)
        self.assertTrue(torch.isfinite(density.log_prob(Z)).all())
        self.assertTrue(torch.isfinite(density.sample(20, seed=3)).all())
        self.assertTrue((density.s2 > 0).all())

    def test_density_floor_matches_equation_three(self):
        Z = torch.arange(40, dtype=torch.float64).reshape(20, 2) / 40
        density = cf.StudentTMixture.fit(Z, K_max=1, nu=3, eps_rel=0.05)
        var = Z.var(0, unbiased=False)
        self.assertTrue(torch.allclose(density.s2[0], var / 3 + 0.05 * var.mean()))

    def test_small_calibration_uses_infinite_threshold(self):
        _, k, threshold = cf.calibration_threshold(torch.tensor([1., 2.]), 0.1)
        self.assertEqual(k, 3)
        self.assertEqual(threshold, float("inf"))
        with self.assertRaises(ValueError):
            cf.calibration_threshold(torch.empty(0), 0.1)

    def test_degenerate_moments_recover_singleton_adapter(self):
        bank, Bs, _, held, _, _ = make_bank(T=2, rank_deficient=True)
        # Each raw moment has rank one; consistent ridge makes the singleton
        # consensus recover B, including its components outside that raw span.
        rho = torch.eye(2)
        M = bank.adapters("units", rho)
        for nm in NAMES:
            self.assertTrue(torch.allclose(M[nm].double(), torch.stack([b[nm] for b in Bs]), atol=2e-5))
        bank.consolidate(1, 10, 0, log=lambda *_: None)
        kind, w = bank.weights("consensus", torch.cat(held)[::60])
        exact = bank.damage(kind, w)
        bound = bank.damage_bound(kind, w)
        self.assertTrue(torch.isfinite(exact).all())
        self.assertTrue((exact <= bound + 1e-7).all())

    def test_restricted_posterior_masks_before_softmax(self):
        bank, _, _, _, _, _ = make_bank(T=2)
        bank.tau = 1.0
        bank.thr = torch.tensor([-1., 1000001.])
        logp = torch.tensor([[0., -1000000.]])
        Z = torch.zeros(1, 6)
        _, w = bank.weights("consensus_in_set", Z, logp=logp)
        self.assertTrue(torch.equal(w, torch.tensor([[0., 1.]])))
        bank.thr.fill_(-1)
        _, w = bank.weights("consensus_in_set", Z, logp=logp)
        self.assertTrue(torch.equal(w, torch.softmax(logp, 1)))

    def test_compact_bank_reloads_without_leaf_checkpoints(self):
        bank, _, _, held, dirs, _ = make_bank(T=4)
        bank.consolidate(2, 15, 0, log=lambda *_: None)
        Z = torch.cat(held)[::100]
        kind, w = bank.weights("consensus", Z)
        expected_adapters = bank.adapters(kind, w)
        expected_bounds = bank.damage_bound(kind, w)
        expected_sets = bank.sets(bank.log_dens(Z))
        compact = cf.CompactBank.from_bank(bank)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / cf.BANK_FILE
            compact.save(path)
            for d in dirs:
                os.unlink(Path(d) / "lora_weights_B.pt")
            del bank, compact
            restored = cf.CompactBank.load(path)
            self.assertFalse(hasattr(restored, "B"))
            self.assertFalse(hasattr(restored, "dirs"))
            self.assertEqual(len(restored.units), 2)
            kind, w = restored.weights("consensus", Z)
            actual = restored.adapters(kind, w)
            for nm in NAMES:
                self.assertEqual(restored.P[nm].shape[0], 2)
                self.assertTrue(torch.allclose(actual[nm], expected_adapters[nm], atol=1e-6))
            self.assertTrue(torch.allclose(restored.damage_bound(kind, w), expected_bounds, atol=1e-8))
            self.assertTrue(torch.equal(restored.certificate(Z)["set"], expected_sets))
            with self.assertRaisesRegex(ValueError, "archived leaf"):
                restored.weights("oracle", Z, true=torch.zeros(len(Z), dtype=torch.long))

    def test_empty_set_has_no_certificate(self):
        bank, _, _, held, _, _ = make_bank(T=2)
        compact = cf.CompactBank.from_bank(bank)
        compact.thr.fill_(-torch.inf)
        result = compact.certificate(held[0][:3])
        self.assertTrue(result["novel"].all())
        self.assertTrue(torch.isnan(result["damage_bound"]).all())

    def test_changed_alpha_and_temperature_grid_rejected(self):
        _, _, _, _, dirs, cfg = make_bank(T=2)
        for change in ({"alpha": 0.2}, {"tau_max": 200.}):
            with self.assertRaisesRegex(ValueError, "alpha or temperature"):
                cf.Bank(dirs, torch.device("cpu"), dataclasses.replace(cfg, **change), 1.)

    def test_whitened_gaussian_matches_direct_mahalanobis(self):
        bank, _, _, held, _, _ = make_bank(T=3)
        Z = torch.cat(held)[::50]
        D = Z[:, None] - bank.g_mu[None]
        white = torch.linalg.solve_triangular(bank.g_chol, D.reshape(-1, D.shape[-1]).T, upper=False)
        expected = -0.5 * white.square().sum(0).reshape(len(Z), bank.T)
        self.assertTrue(torch.allclose(bank.gauss_scores(Z), expected, atol=1e-9))

    def test_changed_adapter_energy_rejected(self):
        _, _, _, _, dirs, cfg = make_bank(T=2)
        path = Path(dirs[1]) / "lora_weights_B.pt"
        weights = torch.load(path, weights_only=True)
        weights[next(iter(weights))] *= 2
        torch.save(weights, path)
        with self.assertRaisesRegex(ValueError, "adapters do not match"):
            cf.Bank(dirs, torch.device("cpu"), cfg, 1.)

    def test_legacy_key_requires_refitting(self):
        with tempfile.TemporaryDirectory() as root:
            torch.save({"density": {}}, Path(root) / cf.KEY_FILE)
            with self.assertRaisesRegex(ValueError, "legacy CONIFER key"):
                cf._load_key(root)

    def test_incompatible_feature_signature_rejected(self):
        with self.assertRaisesRegex(ValueError, "source_length"):
            cf.validate_signature({"source_length": 512}, {"source_length": 128})

    def test_shared_A_default_is_orthonormal(self):
        cfg = cf.ConiferConfig()
        A = cf.shared_A("layer", R, D_IN, cfg.seed, cfg.a_row_norm)
        self.assertTrue(torch.allclose(A @ A.T, torch.eye(R).float(), atol=1e-6))

    def test_routed_forward_expands_each_example_for_beams(self):
        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.r, self.scaling = R, 1.
                self.lora_A = torch.nn.Parameter(torch.zeros(R, D_IN).float())
                self.lora_B = torch.nn.Parameter(torch.zeros(D_OUT, R).float())

            def forward(self, x):
                return x @ self.lora_A.T @ self.lora_B.T

        model = torch.nn.Module()
        model.layer = Layer()
        cf.setup_model(model, cf.ConiferConfig())
        M = torch.randn(2, D_OUT, R).float()
        x = torch.randn(6, 5, D_IN).float()
        expected = torch.einsum("blr,bdr->bld", x @ model.layer.lora_A.T, M.repeat_interleave(3, 0))
        with cf.lora_mode("routed", {"layer": M}):
            actual = model.layer(x)
        self.assertTrue(torch.equal(actual, expected))
        self.assertFalse(model.layer.lora_A.requires_grad)
        self.assertTrue(model.layer.lora_B.requires_grad)

    def test_score_rejects_stale_stage_results(self):
        spec = importlib.util.spec_from_file_location("score_conifer", Path(__file__).parents[1] / "score_conifer.py")
        score = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(score)
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as root:
            try:
                os.chdir(root)
                outputs = Path("logs_and_outputs/check/outputs")
                stage = outputs / "1-task0"
                stage.mkdir(parents=True)
                (outputs / "task_order.txt").write_text("task0")
                (stage / "conifer_report.json").write_text(json.dumps({
                    "evaluation_id": "new", "experiment_id": "same", "num_units": 1,
                    "generated_decoders": ["consensus"]}))
                (stage / "all_results_consensus.json").write_text(json.dumps({
                    "conifer_evaluation_id": "old", "predict_exact_match_for_task0": 70.}))
                with self.assertRaisesRegex(ValueError, "stale or incompatible"):
                    score.main("check")
            finally:
                os.chdir(previous)

    def test_launcher_preserves_argument_boundaries_without_starting_python(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            stub = root / "python"
            stub.write_text(f"#!{sys.executable}\n" +
                            "import json, os, sys\n" +
                            "with open(os.environ['CONIFER_ARG_LOG'], 'a') as f:\n" +
                            "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n")
            stub.chmod(0o755)
            log = root / "args.jsonl"
            env = {**os.environ, "PATH": str(root) + os.pathsep + os.environ["PATH"],
                   "EVAL_ONLY": "1", "NTASKS": "1", "CONIFER_ARG_LOG": str(log)}
            script = Path(__file__).resolve().parents[1] / "run_conifer_t5.sh"
            subprocess.run(["bash", str(script), "0", "/models/model with spaces", "superni1",
                            "--conifer_alpha", "0.2", "--run_name", "name with spaces"],
                           env=env, check=True, capture_output=True, text=True)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(len(calls), 2)  # stage invocation and score invocation, both stubs
            args = calls[0]
            self.assertEqual(args[args.index("--model_name_or_path") + 1], "/models/model with spaces")
            self.assertEqual(args[args.index("--conifer_alpha") + 1], "0.2")
            self.assertEqual(args[-2:], ["--run_name", "name with spaces"])
            self.assertNotIn("--do_train", args)


if __name__ == "__main__":
    unittest.main()
