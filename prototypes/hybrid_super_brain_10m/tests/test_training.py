from __future__ import annotations

import hashlib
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
        self.test_path = self.root / "test.jsonl"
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
        self.test_path.write_text(
            json.dumps({"document_id": "test-1", "token_ids": [2, 4, 6, 8, 10, 12, 14, 16]}) + "\n",
            encoding="utf-8",
        )
        self.tokenizer_path = self.root / "tokenizer.json"
        self.tokenizer_path.write_text('{"type":"test-tokenizer"}', encoding="utf-8")
        self.tokenizer_hash = sha256_file(self.tokenizer_path)
        self.manifest_path = self.root / "manifest.json"
        self.manifest_path.write_text(json.dumps({
            "schema_version": 2,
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
                "test": {"path": "test.jsonl", "sha256": sha256_file(self.test_path)},
            },
        }), encoding="utf-8")
        self.manifest = DataManifest.load(self.manifest_path)
        self.train, self.validation, self.test = build_datasets(self.manifest, block_size=8)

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
        self.assertEqual(len({
            self.manifest.train_path, self.manifest.validation_path,
            self.manifest.test_path,
        }), 3)
        self.assertEqual(len(self.manifest.manifest_sha256), 64)
        self.assertGreater(len(self.train), 1)
        self.assertGreater(len(self.validation), 0)
        self.assertGreater(len(self.test), 0)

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

    def test_tokenized_dataset_uses_compact_offset_index_and_on_demand_reads(self):
        self.assertFalse(hasattr(self.train, "examples"))
        self.assertEqual(self.train._line_offsets.itemsize, 8)
        self.assertEqual(self.train._token_starts.itemsize, 8)
        self.assertEqual(self.train._chunk_lengths.itemsize, 8)
        self.assertEqual(len(self.train._line_offsets), len(self.train))
        # Repeated random access returns identical content without caching tensors.
        index = len(self.train) - 1
        first = self.train[index]
        second = self.train[index]
        self.assertTrue(torch.equal(first["input_ids"], second["input_ids"]))
        self.assertTrue(torch.equal(first["labels"], second["labels"]))

    def test_dataset_detects_source_mutation_after_indexing(self):
        dataset = TokenizedJsonlDataset(
            self.train_path, block_size=8, vocab_size=32, pad_token_id=0
        )
        self.train_path.write_text(
            self.train_path.read_text(encoding="utf-8") + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RuntimeError, "changed after indexing"):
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

    def test_validation_test_document_id_overlap_is_rejected(self):
        self.test_path.write_text(
            json.dumps({"document_id": "validation-1", "token_ids": [3, 5, 7, 9, 11]}) + "\n",
            encoding="utf-8",
        )
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        raw["files"]["test"]["sha256"] = sha256_file(self.test_path)
        self.manifest_path.write_text(json.dumps(raw), encoding="utf-8")
        manifest = DataManifest.load(self.manifest_path)
        with self.assertRaisesRegex(ValueError, "validation/test document leakage"):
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
        metrics = trainer.train_step(batcher)
        self.assertTrue(metrics["optimizer_step_applied"])
        self.assertIsNotNone(model.anw)
        predictor_after = model.anw.world_predictor[0].weight.detach()
        self.assertTrue(torch.isfinite(predictor_after).all())
        self.assertGreater(
            float((predictor_after - predictor_before).abs().sum()), 0.0,
            "ANW predictive-world-model weights must receive the auxiliary training signal",
        )
        self.assertGreater(model.parameter_count(), 0)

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
        self.assertGreater(summary["final_test"]["validation_tokens"], 0)
        self.assertIn("final_test", summary)
        self.assertIn("training_started", result.stdout)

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
