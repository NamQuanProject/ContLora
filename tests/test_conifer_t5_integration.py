"""Tiny random T5 CPU checks, with no model downloads or benchmark training.

Uses the repository's pinned Transformers 4.30.2 / Datasets environment.
    python tests/test_conifer_t5_integration.py
"""
import dataclasses
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast, Seq2SeqTrainingArguments, T5Config

import conifer as cf
from cl_collator import DataCollator
from cl_trainer_conifer import ConiferTrainer
from t5_inflora import T5ForConditionalGeneration


def tiny_model_and_collator():
    torch.manual_seed(41)
    vocab = {s: i for i, s in enumerate(("<pad>", "</s>", "<unk>", "good", "bad", "Input", "Output",
                                       ":", "question", "zero", "one", "two", "three", "four", "five", "six"))}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="</s>", unk_token="<unk>")
    tokenizer.model_input_names = ["input_ids", "attention_mask"]
    config = T5Config(vocab_size=len(vocab), d_model=16, d_kv=4, d_ff=32, num_heads=4, num_layers=1,
                      num_decoder_layers=1, dropout_rate=0., decoder_start_token_id=0, pad_token_id=0, eos_token_id=1)
    config._name_or_path = "tiny-t5"
    prompt = {"run_single": False, "previous_lora_path": None, "previous_prompt_key_path": None,
              "task_id": 0, "lora_r": 4, "lora_alpha": 8, "lora_dropout": 0., "attn_temperature": 1}
    model = T5ForConditionalGeneration(config, prompt).float()
    cfg = cf.ConiferConfig(alpha=0.2, K=1, feature_batch_size=2, n_sim=6, tau_points=5, tau_max=10.)
    cf.setup_model(model, cfg)
    # Nonzero adapters are enough to verify algebra/generation; no task is trained.
    with torch.no_grad():
        for layer in cf.lora_layers(model).values():
            layer.lora_B.normal_(0., 0.05)
    collator = DataCollator(tokenizer, model, max_source_length=16, max_target_length=4)
    return model, collator, cfg


def examples(task="task0", subset="train"):
    rows = []
    words = ("zero", "one", "two", "three") if subset == "train" else ("four", "five", "six", "zero one")
    for i, word in enumerate(words):
        label = "good" if i % 2 else "bad"
        rows.append({"Task": "CL", "Dataset": task, "subset": subset, "Samples": [],
                     "Instance": {"id": str(i), "sentence": "question " + word, "label": label,
                                  "ground_truth": label, "instruction": "Input: {0}\nOutput: "}})
    return Dataset.from_list(rows)


def save_task(model, collator, cfg, root, task, previous):
    folder = Path(root) / task / "saved_weights"
    folder.mkdir(parents=True)
    layers = cf.lora_layers(model)
    torch.save({nm + ".lora_A": m.lora_A.detach() for nm, m in layers.items()}, folder / "lora_weights_A.pt")
    torch.save({nm + ".lora_B": m.lora_B.detach() for nm, m in layers.items()}, folder / "lora_weights_B.pt")
    key = cf.fit_task_key(model, examples(task), examples(task, "dev"), collator, cfg, task, len(previous),
                          previous, str(folder), log=lambda *_: None)
    return str(folder), key


class T5Integration(unittest.TestCase):
    def setUp(self):
        self.old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        self.model, self.collator, self.cfg = tiny_model_and_collator()
        self.temp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp.cleanup()
        torch.set_default_dtype(self.old_dtype)

    def test_real_decoder_moments_are_regularized_before_normalization(self):
        folder, key = save_task(self.model, self.collator, self.cfg, self.temp.name, "task0", [])
        name = "decoder.block.0.layer.0.SelfAttention.lora_q"
        raw = key["raw_C"][name]
        self.assertLess(int(torch.linalg.matrix_rank(raw, atol=1e-10)), 4)
        torch.linalg.cholesky(key["C"][name])
        bank = cf.Bank([folder], torch.device("cpu"), self.cfg, 2.)
        bank.validate_model(self.model, self.collator)
        batch = self.collator(list(examples()))
        self.model.eval()
        with torch.no_grad():
            normal = self.model(**batch).logits
            M = cf.Router(cf.CompactBank.from_bank(bank), "consensus").adapters_for(
                self.model, batch["input_ids"], batch["attention_mask"], None)
            with cf.lora_mode("routed", M):
                routed = self.model(**batch).logits
        self.assertTrue(torch.allclose(normal, routed, atol=1e-5, rtol=1e-5))

    def test_frozen_features_ignore_adapter_changes(self):
        batch = self.collator(list(examples()))
        self.model.eval()
        before = cf.encode(self.model, batch["input_ids"], batch["attention_mask"])
        with torch.no_grad():
            for layer in cf.lora_layers(self.model).values():
                layer.lora_B.normal_(0., 5.)
        after = cf.encode(self.model, batch["input_ids"], batch["attention_mask"])
        self.assertTrue(torch.equal(before, after))

    def test_signature_rejects_wrong_A_and_input_truncation(self):
        folder, _ = save_task(self.model, self.collator, self.cfg, self.temp.name, "task0", [])
        bank = cf.Bank([folder], torch.device("cpu"), self.cfg, 2.)
        with self.assertRaisesRegex(ValueError, "source_length"):
            bank.validate_model(self.model, dataclasses.replace(self.collator, max_source_length=8))
        cf.setup_model(self.model, dataclasses.replace(self.cfg, seed=9))
        with self.assertRaisesRegex(ValueError, "A_sha256"):
            bank.validate_model(self.model, self.collator)

    def test_gradient_checkpointing_keeps_adapter_gradients(self):
        self.model.gradient_checkpointing_enable()
        self.model.enable_input_require_grads()
        self.model.train()
        self.model(**self.collator(list(examples()))).loss.backward()
        gradients = [m.lora_B.grad for m in cf.lora_layers(self.model).values()]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
        self.assertTrue(any(g.abs().sum() > 0 for g in gradients))
        self.assertTrue(all(p.grad is None for name, p in self.model.named_parameters() if "lora_B" not in name))

    def test_trainer_honors_beams_length_and_routed_adapters(self):
        folder, _ = save_task(self.model, self.collator, self.cfg, self.temp.name, "task0", [])
        bank = cf.CompactBank.from_bank(cf.Bank([folder], torch.device("cpu"), self.cfg, 2.))
        dataset = examples(subset="test").select(range(2))
        self.collator.extra_fn = cf.make_extra_fn(self.collator, self.cfg, {"task0": 0})
        args = Seq2SeqTrainingArguments(output_dir=self.temp.name, no_cuda=True, report_to=[],
                                       predict_with_generate=True, remove_unused_columns=False,
                                       per_device_eval_batch_size=2, disable_tqdm=True)
        args.data_replay_freq = -1
        trainer = ConiferTrainer(self.model, args, train_dataset=None, cur_task_id=0, task_order=["task0"],
                                 tokenizer=self.collator.tokenizer, data_collator=self.collator)
        trainer.is_deepspeed_enabled = False
        trainer.conifer_router = cf.Router(bank, "consensus")
        # A recording wrapper verifies actual generation arguments and the active
        # routed context, not only padded output lengths.
        original = self.model.generate
        calls = []

        def record(**kwargs):
            calls.append((kwargs["num_beams"], kwargs["max_new_tokens"], cf.CTX.mode,
                          "attention_mask" in kwargs, "decoder_input_ids" in kwargs))
            return original(**kwargs)

        self.model.generate = record
        try:
            out = trainer.predict(dataset, max_new_tokens=3, num_beams=2)
        finally:
            self.model.generate = original
        self.assertEqual(calls, [(2, 3, "routed", True, False)])
        self.assertEqual(len(out.predictions), 2)
        self.assertTrue(torch.isfinite(torch.tensor(out.metrics["test_loss"])))
        self.assertEqual(cf.CTX.mode, "normal")

    def test_two_task_prediction_exports_compact_bank_and_matching_metrics(self):
        cfg = dataclasses.replace(self.cfg, budget=1, decoders="consensus,oracle")
        first, _ = save_task(self.model, self.collator, cfg, self.temp.name, "task0", [])
        with torch.no_grad():
            for m in cf.lora_layers(self.model).values():
                m.lora_B.add_(0.01)
        second, _ = save_task(self.model, self.collator, cfg, self.temp.name, "task1", [first])
        dataset = Dataset.from_list(list(examples("task0", "test").select(range(2))) +
                                    list(examples("task1", "test").select(range(2))))
        args = Seq2SeqTrainingArguments(output_dir=self.temp.name, no_cuda=True, report_to=[],
                                       predict_with_generate=True, remove_unused_columns=False,
                                       per_device_eval_batch_size=2, disable_tqdm=True)
        args.data_replay_freq = -1
        trainer = ConiferTrainer(self.model, args, train_dataset=None, cur_task_id=1,
                                 task_order=["task0", "task1"], tokenizer=self.collator.tokenizer,
                                 data_collator=self.collator)
        trainer.is_deepspeed_enabled = False
        result = cf.predict_stage(trainer, self.model, dataset, self.collator, cfg, [first, second],
                                  self.temp.name, log=lambda *_: None,
                                  generation_kwargs={"max_new_tokens": 2, "num_beams": 2})
        report = json.loads((Path(self.temp.name) / cf.REPORT_FILE).read_text())
        compact = cf.CompactBank.load(Path(self.temp.name) / cf.BANK_FILE)
        self.assertEqual(report["num_units"], 1)
        self.assertEqual(report["archived_leaf_adapters"], 2)
        self.assertEqual(len(compact.units), 1)
        self.assertGreater(report["compact_checkpoint_bytes"], 0)
        for decoder in ("consensus", "oracle"):
            self.assertEqual(result[decoder]["conifer_evaluation_id"], report["evaluation_id"])
            self.assertEqual(result[decoder]["conifer_experiment_id"], report["experiment_id"])
            self.assertTrue(torch.isfinite(torch.tensor(result[decoder]["predict_loss"])))
        self.assertIsNone(trainer.conifer_router)
        self.assertIsNone(self.collator.extra_fn)
        self.assertFalse(self.collator.drop_definition)


if __name__ == "__main__":
    unittest.main()
