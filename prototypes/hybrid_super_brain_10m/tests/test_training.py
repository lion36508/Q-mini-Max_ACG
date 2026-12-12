from __future__ import annotations

import hashlib
import math
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from model import HybridConfig, HybridSuperBrain10M
from training import (
    DataManifest, PrototypeTrainer, StatefulBatcher, TokenizedJsonlDataset,
    TrainingConfig, build_datasets, sha256_file,
)


class TestReproducibleTraining(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.train_path = self.root / "train.jsonl"
        self.validation_path = self.root / "validation.jsonl"
        self.train_path.write_text(
            "\n".join(json.dumps({"document_id": f"train-{i}", "token_ids": row}) for i, row in enumerate((
                [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
                [12, 13, 14, 15, 16, 17, 18],
                [19, 20, 21, 22, 23, 24],
            ))) + "\n",
            encoding="utf-8",
        )
        self.validation_path.write_text(
            json.dumps({"document_id": "validation-1", "token_ids": [1, 3, 5, 7, 9, 11, 13, 15]}) + "\n",
            encoding="utf-8",
        )
        self.tokenizer_path = self.root / "tokenizer.json"
        self.tokenizer_path.write_text('{"type":"test-tokenizer"}', encoding="utf-8")
        self.tokenizer_hash = sha256_file(self.tokenizer_path)
        self.manifest_path = self.root / "manifest.json"
        self.manifest_path.write_text(json.dumps({
            "schema_version": 1,
            "vocab_size": 32,
            "pad_token_id": 0,
            "dataset": {
                "name": "synthetic-unit-test",
                "source": "local:test-fixture",
                "revision": "fixture-v1",
                "license": "CC0-1.0",
                "retrieval_date": "2026-12-12",
                "privacy_review": "synthetic data; no personal information",
                "split_method": "disjoint document IDs",
            },
            "tokenizer": {"path": "tokenizer.json", "sha256": self.tokenizer_hash},
            "files": {
                "train": {"path": "train.jsonl", "sha256": sha256_file(self.train_path)},
                "validation": {"path": "validation.jsonl", "sha256": sha256_file(self.validation_path)},
            },
        }), encoding="utf-8")
        self.manifest = DataManifest.load(self.manifest_path)
        self.train, self.validation = build_datasets(self.manifest, block_size=8)

    def tearDown(self):
        self.temp.cleanup()

    def config(self):
        return HybridConfig(
            vocab_size=32, d_model=16, n_layers=1, n_heads=2, n_kv_heads=1,
            ffn_dim=32, max_seq_len=16, refinement_dim=8,
            enable_anw=False, dropout=0.0, max_reasoning_steps=2,
        )

    def train_config(self):
        return TrainingConfig(
            max_steps=5, batch_size=2, block_size=8, grad_accum_steps=1,
            learning_rate=1e-3, warmup_steps=1, max_grad_norm=1.0,
            reasoning_steps=1, precision="none", seed=17,
            eval_every=0, save_every=0,
        )

    def test_manifest_verifies_separate_data_files_and_tokenizer_fingerprint(self):
        self.assertEqual(self.manifest.vocab_size, 32)
        self.assertEqual(self.manifest.dataset_license, "CC0-1.0")
        self.assertEqual(self.manifest.tokenizer_path, self.tokenizer_path)
        self.assertNotEqual(self.manifest.train_path, self.manifest.validation_path)
        self.assertEqual(len(self.manifest.manifest_sha256), 64)
        self.assertGreater(len(self.train), 1)
        self.assertGreater(len(self.validation), 0)

        self.train_path.write_text(
            self.train_path.read_text(encoding="utf-8") + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            DataManifest.load(self.manifest_path)

    def test_tokenizer_hash_mismatch_is_rejected(self):
        self.tokenizer_path.write_text('{"type":"changed-tokenizer"}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "tokenizer file SHA-256"):
            DataManifest.load(self.manifest_path)

    def test_token_dataset_preserves_document_boundaries_and_masks_padding(self):
        self.assertGreaterEqual(self.train.document_count, 3)
        for item in self.train:
            self.assertEqual(tuple(item["input_ids"].shape), (8,))
            self.assertEqual(tuple(item["labels"].shape), (8,))
            valid = item["labels"].ne(-100)
            self.assertTrue(valid.any())
            self.assertTrue((item["input_ids"][~valid] == 0).all())
        # The last token of the preceding block is repeated as the next
        # block's first token so shifted next-token prediction remains valid.
        rows = self.train_path.read_text(encoding="utf-8").splitlines()
        first_doc = json.loads(rows[0])["token_ids"]
        matching = [
            i for i, item in enumerate(self.train)
            if item["labels"][0].item() == first_doc[7]
        ]
        self.assertTrue(matching)

    def test_jsonl_dataset_uses_compact_lazy_index_without_storing_token_tensors(self):
        self.assertFalse(hasattr(self.train, "examples"))
        self.assertEqual(len(self.train._blocks), 3 * len(self.train))
        item_a = self.train[0]
        original = item_a["input_ids"].clone()
        item_a["input_ids"].zero_()
        item_b = self.train[0]
        self.assertTrue(torch.equal(item_b["input_ids"], original))
        self.assertEqual(item_b["input_ids"].dtype, torch.long)
        self.assertEqual(tuple(item_b["input_ids"].shape), (8,))

    def test_lazy_jsonl_dataset_rejects_file_mutation_after_indexing(self):
        dataset = TokenizedJsonlDataset(
            self.train_path, block_size=8, vocab_size=32, pad_token_id=0
        )
        self.train_path.write_text(
            self.train_path.read_text(encoding="utf-8")
            + json.dumps({"document_id": "extra", "token_ids": [1, 2, 3]}) + "\\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RuntimeError, "changed after lazy index"):
            dataset[0]

    def test_train_validation_document_id_overlap_is_rejected(self):
        self.validation_path.write_text(
            json.dumps({"document_id": "train-0", "token_ids": [2, 4, 6, 8, 10]}) + "\n",
            encoding="utf-8",
        )
        # Update file hashes so this checks split leakage rather than tampering.
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        raw["files"]["validation"]["sha256"] = sha256_file(self.validation_path)
        self.manifest_path.write_text(json.dumps(raw), encoding="utf-8")
        manifest = DataManifest.load(self.manifest_path)
        with self.assertRaisesRegex(ValueError, "document leakage"):
            build_datasets(manifest, block_size=8)

    def test_batcher_state_restores_exact_next_batch(self):
        batcher_a = StatefulBatcher(self.train, batch_size=2, seed=123)
        batcher_a.next_batch()
        state = batcher_a.state_dict()
        expected = batcher_a.next_batch()
        batcher_b = StatefulBatcher(self.train, batch_size=2, seed=999)
        batcher_b.load_state_dict(state)
        actual = batcher_b.next_batch()
        self.assertTrue(torch.equal(expected["input_ids"], actual["input_ids"]))
        self.assertTrue(torch.equal(expected["labels"], actual["labels"]))

    def test_batcher_rejects_corrupt_cursor_without_mutating_current_state(self):
        batcher = StatefulBatcher(self.train, batch_size=2, seed=12)
        before = batcher.state_dict()
        invalid = dict(before)
        invalid["cursor"] = len(self.train) + 1
        with self.assertRaisesRegex(ValueError, "cursor"):
            batcher.load_state_dict(invalid)
        self.assertEqual(batcher.cursor, before["cursor"])
        self.assertTrue(torch.equal(batcher.order, before["order"]))

    def test_train_step_updates_model_and_validation_is_finite(self):
        torch.manual_seed(17)
        model = HybridSuperBrain10M(self.config())
        trainer = PrototypeTrainer(
            model, self.train_config(), device="cpu",
            manifest_sha256=self.manifest.manifest_sha256,
            tokenizer_sha256=self.tokenizer_hash,
        )
        batcher = StatefulBatcher(self.train, batch_size=2, seed=17)
        before = model.token_embedding.weight.detach().clone()
        result = trainer.train_step(batcher)
        self.assertTrue(result["optimizer_step_applied"])
        self.assertEqual(trainer.global_step, 1)
        self.assertTrue(torch.isfinite(torch.tensor(result["loss"])))
        self.assertGreater(float((before - model.token_embedding.weight).abs().sum()), 0)
        metrics = trainer.evaluate(self.validation, batch_size=2)
        self.assertTrue(torch.isfinite(torch.tensor(metrics["validation_loss"])))
        self.assertGreater(metrics["validation_tokens"], 0)

    def test_gradient_accumulation_matches_single_token_weighted_batch(self):
        variable_path = self.root / "variable-length.jsonl"
        variable_path.write_text(
            "\n".join([
                json.dumps({"document_id": "long", "token_ids": [1, 2, 3, 4, 5, 6, 7, 8]}),
                json.dumps({"document_id": "short", "token_ids": [9, 10, 11]}),
            ]) + "\n",
            encoding="utf-8",
        )
        dataset = TokenizedJsonlDataset(
            variable_path, block_size=8, vocab_size=32, pad_token_id=0
        )
        self.assertEqual(len(dataset), 2)
        counts = [int(item["labels"][1:].ne(-100).sum()) for item in dataset]
        self.assertEqual(sorted(counts), [2, 7])

        config_accum = TrainingConfig(
            max_steps=5, batch_size=1, block_size=8, grad_accum_steps=2,
            learning_rate=1e-3, weight_decay=0.0, warmup_steps=1,
            reasoning_steps=1, precision="none", seed=71,
            eval_every=0, save_every=0,
        )
        config_large = TrainingConfig(
            **{**config_accum.__dict__, "batch_size": 2, "grad_accum_steps": 1}
        )

        torch.manual_seed(71)
        model_accum = HybridSuperBrain10M(self.config())
        trainer_accum = PrototypeTrainer(
            model_accum, config_accum, device="cpu",
            manifest_sha256=self.manifest.manifest_sha256,
            tokenizer_sha256=self.tokenizer_hash,
        )
        batcher_accum = StatefulBatcher(dataset, batch_size=1, seed=71)
        metrics_accum = trainer_accum.train_step(batcher_accum)

        torch.manual_seed(71)
        model_large = HybridSuperBrain10M(self.config())
        trainer_large = PrototypeTrainer(
            model_large, config_large, device="cpu",
            manifest_sha256=self.manifest.manifest_sha256,
            tokenizer_sha256=self.tokenizer_hash,
        )
        batcher_large = StatefulBatcher(dataset, batch_size=2, seed=71)
        metrics_large = trainer_large.train_step(batcher_large)

        self.assertAlmostEqual(metrics_accum["loss"], metrics_large["loss"], places=5)
        self.assertEqual(metrics_accum["gradient_accumulation_targets"], 9)
        for key, expected in model_large.state_dict().items():
            self.assertTrue(
                torch.allclose(expected, model_accum.state_dict()[key], atol=2e-6, rtol=2e-6),
                msg=f"token-weighted accumulated update differs at {key}",
            )

    def test_validation_perplexity_uses_language_nll_not_composite_objective(self):
        base = self.config()
        model_config = HybridConfig(
            **{
                **base.__dict__,
                "enable_anw": True,
                "anw_local_window": 4,
                "anw_workspace_slots": 2,
                "anw_specialists": 3,
                "anw_specialist_top_k": 2,
                "anw_max_reasoning_ticks": 2,
            }
        )
        training_config = TrainingConfig(
            max_steps=5, batch_size=2, block_size=8, grad_accum_steps=1,
            learning_rate=1e-3, warmup_steps=1, reasoning_steps=2,
            precision="none", seed=79, eval_every=0, save_every=0,
        )
        torch.manual_seed(79)
        model = HybridSuperBrain10M(model_config)
        trainer = PrototypeTrainer(
            model, training_config, device="cpu",
            manifest_sha256=self.manifest.manifest_sha256,
            tokenizer_sha256=self.tokenizer_hash,
        )
        metrics = trainer.evaluate(self.validation, batch_size=2)

        item = self.validation[0]
        with torch.inference_mode():
            out = model(
                item["input_ids"].unsqueeze(0),
                labels=item["labels"].unsqueeze(0),
                reasoning_steps=training_config.reasoning_steps,
            )
        target_count = int(item["labels"][1:].ne(-100).sum())
        expected_language = float(out.language_loss)
        expected_objective = float(out.loss)
        self.assertEqual(metrics["validation_tokens"], target_count)
        self.assertAlmostEqual(metrics["validation_loss"], expected_language, places=6)
        self.assertAlmostEqual(metrics["validation_objective"], expected_objective, places=6)
        self.assertAlmostEqual(
            metrics["validation_perplexity"],
            math.exp(min(expected_language, 20.0)),
            places=5,
        )
        self.assertGreater(metrics["validation_objective"], metrics["validation_loss"])

    def test_checkpoint_resume_matches_uninterrupted_next_step(self):
        seed = 271
        torch.manual_seed(seed)
        model_a = HybridSuperBrain10M(self.config())
        trainer_a = PrototypeTrainer(
            model_a, self.train_config(), device="cpu",
            manifest_sha256=self.manifest.manifest_sha256,
            tokenizer_sha256=self.tokenizer_hash,
        )
        batcher_a = StatefulBatcher(self.train, batch_size=2, seed=seed)
        trainer_a.train_step(batcher_a)
        trainer_a.best_validation_loss = 0.7654321
        checkpoint = self.root / "last.pt"
        trainer_a.save_checkpoint(checkpoint, batcher=batcher_a)

        expected_metrics = trainer_a.train_step(batcher_a)
        expected_state = {
            key: value.detach().clone()
            for key, value in model_a.state_dict().items()
        }

        model_b = HybridSuperBrain10M(self.config())
        trainer_b = PrototypeTrainer(
            model_b, self.train_config(), device="cpu",
            manifest_sha256=self.manifest.manifest_sha256,
            tokenizer_sha256=self.tokenizer_hash,
        )
        batcher_b = StatefulBatcher(self.train, batch_size=2, seed=999)
        trainer_b.load_checkpoint(checkpoint, batcher=batcher_b)
        self.assertAlmostEqual(trainer_b.best_validation_loss, 0.7654321, places=7)
        actual_metrics = trainer_b.train_step(batcher_b)
        self.assertEqual(trainer_b.global_step, trainer_a.global_step)
        self.assertAlmostEqual(expected_metrics["loss"], actual_metrics["loss"], places=7)
        for key, expected in expected_state.items():
            self.assertTrue(
                torch.allclose(expected, model_b.state_dict()[key], atol=1e-7, rtol=1e-7),
                msg=f"resumed parameter mismatch: {key}",
            )

    def test_anw_enabled_trainer_updates_workspace_and_prediction_head(self):
        values = self.config()
        model_config = HybridConfig(
            **{
                **values.__dict__,
                "enable_anw": True,
                "anw_local_window": 4,
                "anw_workspace_slots": 2,
                "anw_specialists": 3,
                "anw_specialist_top_k": 2,
                "anw_max_reasoning_ticks": 2,
            }
        )
        config = TrainingConfig(
            max_steps=3, batch_size=2, block_size=8, grad_accum_steps=1,
            learning_rate=1e-3, warmup_steps=1, reasoning_steps=2,
            precision="none", seed=3, eval_every=0, save_every=0,
        )
        model = HybridSuperBrain10M(model_config)
        trainer = PrototypeTrainer(
            model, config, device="cpu",
            manifest_sha256=self.manifest.manifest_sha256,
            tokenizer_sha256=self.tokenizer_hash,
        )
        batcher = StatefulBatcher(self.train, batch_size=2, seed=3)
        predictor_before = model.anw.world_predictor[0].weight.detach().clone()
        confidence_before = model.anw.confidence_head.weight.detach().clone()
        metrics = trainer.train_step(batcher)
        self.assertTrue(metrics["optimizer_step_applied"])
        self.assertIsNotNone(model.anw)
        predictor_after = model.anw.world_predictor[0].weight.detach()
        confidence_after = model.anw.confidence_head.weight.detach()
        self.assertTrue(torch.isfinite(predictor_after).all())
        self.assertGreater(
            float((predictor_after - predictor_before).abs().sum()), 0.0,
            "ANW predictive-world-model weights must receive the auxiliary training signal",
        )
        self.assertTrue(torch.isfinite(confidence_after).all())
        self.assertGreater(
            float((confidence_after - confidence_before).abs().sum()), 0.0,
            "ANW confidence-head weights must receive the correctness objective",
        )
        self.assertGreater(model.parameter_count(), 0)

    def test_adaptive_depth_trainer_updates_halt_policy_and_logs_depth(self):
        base = self.config()
        config = HybridConfig(
            **{
                **base.__dict__,
                "max_reasoning_steps": 3,
                "enable_anw": True,
                "anw_local_window": 4,
                "anw_workspace_slots": 2,
                "anw_specialists": 3,
                "anw_specialist_top_k": 2,
                "anw_max_reasoning_ticks": 3,
                "adaptive_depth": True,
                "refinement_ponder_loss_weight": 0.02,
            }
        )
        training_config = TrainingConfig(
            max_steps=3, batch_size=2, block_size=8, grad_accum_steps=1,
            learning_rate=1e-3, warmup_steps=1, reasoning_steps=3,
            precision="none", seed=83, eval_every=0, save_every=0,
        )
        torch.manual_seed(83)
        model = HybridSuperBrain10M(config)
        trainer = PrototypeTrainer(
            model, training_config, device="cpu",
            manifest_sha256=self.manifest.manifest_sha256,
            tokenizer_sha256=self.tokenizer_hash,
        )
        batcher = StatefulBatcher(self.train, batch_size=2, seed=83)
        halt_before = model.refinement.depth_controller.weight.detach().clone()
        metrics = trainer.train_step(batcher)
        halt_after = model.refinement.depth_controller.weight.detach()
        self.assertTrue(metrics["optimizer_step_applied"])
        self.assertGreater(
            float((halt_after - halt_before).abs().sum()),
            0.0,
            "ACT halt controller must receive the task/ponder training signal",
        )
        self.assertTrue(torch.isfinite(torch.tensor(metrics["expected_refinement_steps"])))
        self.assertLessEqual(metrics["expected_refinement_steps"], 3.0)
        self.assertGreaterEqual(metrics["expected_refinement_steps"], 1.0)
        self.assertLessEqual(metrics["refinement_steps_executed_max"], 3)
        validation = trainer.evaluate(self.validation, batch_size=2)
        self.assertTrue(math.isfinite(validation["expected_refinement_steps"]))
        self.assertLessEqual(validation["refinement_steps_executed_max"], 3)

    def test_functional_cognition_trainer_updates_counterfactual_stack_and_logs_loss(self):
        base = self.config()
        model_config = HybridConfig(
            **{
                **base.__dict__,
                "enable_anw": True,
                "anw_local_window": 4,
                "anw_workspace_slots": 2,
                "anw_specialists": 3,
                "anw_specialist_top_k": 2,
                "anw_max_reasoning_ticks": 2,
                "enable_cognitive_stack": True,
                "cognitive_max_events": 8,
                "cognitive_max_actors": 2,
                "cognitive_fast_rank": 2,
                "cognitive_branches": 3,
                "cognitive_loss_weight": 0.05,
                "cognitive_social_loss_weight": 0.05,
            }
        )
        training_config = TrainingConfig(
            max_steps=3, batch_size=2, block_size=8, grad_accum_steps=1,
            learning_rate=1e-3, warmup_steps=1, reasoning_steps=2,
            precision="none", seed=89, eval_every=0, save_every=0,
        )
        torch.manual_seed(89)
        model = HybridSuperBrain10M(model_config)
        trainer = PrototypeTrainer(
            model, training_config, device="cpu",
            manifest_sha256=self.manifest.manifest_sha256,
            tokenizer_sha256=self.tokenizer_hash,
        )
        batcher = StatefulBatcher(self.train, batch_size=2, seed=89)
        before = model.cognitive.branch_transition[0].weight.detach().clone()
        metrics = trainer.train_step(batcher)
        after = model.cognitive.branch_transition[0].weight.detach()
        self.assertTrue(metrics["optimizer_step_applied"])
        self.assertGreater(metrics["cognitive_loss"], 0.0)
        self.assertGreater(float((after - before).abs().sum()), 0.0)
        validation = trainer.evaluate(self.validation, batch_size=2)
        self.assertIn("validation_cognitive_loss", validation)
        self.assertTrue(math.isfinite(validation["validation_cognitive_loss"]))

    def test_checkpoint_rejects_manifest_or_model_config_mismatch(self):
        torch.manual_seed(4)
        model = HybridSuperBrain10M(self.config())
        trainer = PrototypeTrainer(
            model, self.train_config(), device="cpu",
            manifest_sha256=self.manifest.manifest_sha256,
            tokenizer_sha256=self.tokenizer_hash,
        )
        checkpoint = self.root / "strict.pt"
        trainer.save_checkpoint(checkpoint)
        other = PrototypeTrainer(
            HybridSuperBrain10M(self.config()), self.train_config(), device="cpu",
            manifest_sha256=hashlib.sha256(b"other-manifest").hexdigest(),
            tokenizer_sha256=self.tokenizer_hash,
        )
        with self.assertRaisesRegex(ValueError, "manifest_sha256 mismatch"):
            other.load_checkpoint(checkpoint)

    def test_training_cli_runs_end_to_end_and_writes_restart_checkpoint(self):
        model_config_path = self.root / "model.json"
        train_config_path = self.root / "train.json"
        model_config_path.write_text(
            json.dumps(self.config().__dict__), encoding="utf-8"
        )
        train_config = self.train_config().__dict__.copy()
        train_config.update({
            "max_steps": 2, "eval_every": 1, "save_every": 1,
        })
        train_config_path.write_text(
            json.dumps(train_config), encoding="utf-8"
        )
        output_dir = self.root / "training-output"
        proto_dir = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [
                sys.executable, str(proto_dir / "train.py"),
                "--manifest", str(self.manifest_path),
                "--model-config", str(model_config_path),
                "--train-config", str(train_config_path),
                "--output-dir", str(output_dir),
                "--device", "cpu",
            ],
            cwd=proto_dir, check=False, capture_output=True, text=True,
        )
        self.assertEqual(
            result.returncode, 0,
            msg=f"training CLI failed\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )
        self.assertTrue((output_dir / "last.pt").is_file())
        self.assertTrue((output_dir / "best.pt").is_file())
        summary = json.loads((output_dir / "run_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["training_status"], "experiment_run_completed")
        self.assertFalse(summary["trained_general_assistant"])
        self.assertEqual(summary["global_step"], 2)
        self.assertIn("training_started", result.stdout)

        # A zero-step resume must preserve the best validation metric instead
        # of resetting it to infinity and overwriting best.pt unconditionally.
        best_before_resume = summary["best_validation_loss_seen"]
        resumed = subprocess.run(
            [
                sys.executable, str(proto_dir / "train.py"),
                "--manifest", str(self.manifest_path),
                "--model-config", str(model_config_path),
                "--train-config", str(train_config_path),
                "--output-dir", str(output_dir),
                "--device", "cpu",
                "--resume-from", str(output_dir / "last.pt"),
            ],
            cwd=proto_dir, check=False, capture_output=True, text=True,
        )
        self.assertEqual(
            resumed.returncode, 0,
            msg=f"resume CLI failed\\nSTDOUT:\\n{resumed.stdout}\\nSTDERR:\\n{resumed.stderr}",
        )
        resumed_summary = json.loads(
            (output_dir / "run_summary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(resumed_summary["global_step"], 2)
        self.assertAlmostEqual(
            resumed_summary["best_validation_loss_seen"],
            best_before_resume,
            places=7,
        )

    def test_invalid_token_id_and_invalid_json_fail_closed(self):
        bad_path = self.root / "bad.jsonl"
        bad_path.write_text(json.dumps({"document_id": "bad-1", "token_ids": [1, 2, 32]}) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid token IDs"):
            TokenizedJsonlDataset(
                bad_path, block_size=8, vocab_size=32, pad_token_id=0
            )
        bad_path.write_text("{broken json\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            TokenizedJsonlDataset(
                bad_path, block_size=8, vocab_size=32, pad_token_id=0
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
