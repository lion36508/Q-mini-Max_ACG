from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from anw import (
    ANWConfig, ANWCore, ANWSessionState, BoundedEpisodicIndex,
    ConfidenceCalibrator, SlidingWindowCausalAttention,
    request_heartbeat_tick,
)


class TestANWRuntime(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        self.config = ANWConfig(
            d_model=16, n_heads=4, local_window=3,
            workspace_slots=4, specialists=5, specialist_top_k=2,
            max_latent_ticks=4,
        )

    def test_sliding_window_matches_dense_reference_and_is_causal(self):
        module = SlidingWindowCausalAttention(16, 4, 3).eval()
        x = torch.randn(2, 7, 16, requires_grad=True)
        actual = module(x)
        qkv = module.qkv(x).view(2, 7, 3, 4, 4).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        scores = q @ k.transpose(-2, -1) / (4 ** 0.5)
        pos = torch.arange(7)
        allowed = (pos[:, None] >= pos[None, :]) & (
            pos[:, None] - pos[None, :] < 3
        )
        scores = scores.masked_fill(~allowed[None, None], torch.finfo(scores.dtype).min)
        weights = scores.softmax(-1)
        expected = (weights @ v).transpose(1, 2).reshape(2, 7, 16)
        expected = module.output(expected)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6))
        changed = x.detach().clone()
        changed[:, 5] += 100
        with torch.no_grad():
            baseline, future = module(x.detach()), module(changed)
        self.assertTrue(torch.allclose(baseline[:, :5], future[:, :5], atol=1e-6))
        actual.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_attention_streaming_cache_matches_one_shot(self):
        module = SlidingWindowCausalAttention(16, 4, 3).eval()
        sequence = torch.randn(2, 11, 16)
        with torch.no_grad():
            one_shot = module(sequence)
            first, cache = module.forward_chunk(sequence[:, :4])
            second, cache = module.forward_chunk(sequence[:, 4:8], cache)
            third, cache = module.forward_chunk(sequence[:, 8:], cache)
        chunked = torch.cat((first, second, third), dim=1)
        self.assertTrue(torch.allclose(one_shot, chunked, atol=1e-6, rtol=1e-6))
        self.assertEqual(cache[0].shape[-2], 2)

    def test_encode_sequence_chunk_resume_matches_full_sequence(self):
        module = ANWCore(self.config).eval()
        sequence = torch.randn(2, 9, 16)
        with torch.no_grad():
            full_encoded, full_state, _, _ = module.encode_sequence(
                sequence, module.initial_state(2)
            )
            _, first_state, _, _ = module.encode_sequence(
                sequence[:, :4], module.initial_state(2)
            )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stream_state.pt"
            first_state.save(path)
            resumed_state = ANWSessionState.load(path, config=self.config)
        with torch.no_grad():
            second_encoded, resumed_state, _, _ = module.encode_sequence(
                sequence[:, 4:], resumed_state
            )
        combined = torch.cat((module.local_attention(sequence[:, :0]), second_encoded), dim=1) if False else None
        # Recompute the first chunk's encoded outputs and compare the combined stream.
        with torch.no_grad():
            first_encoded, _, _, _ = module.encode_sequence(
                sequence[:, :4], module.initial_state(2)
            )
        combined = torch.cat((first_encoded, second_encoded), dim=1)
        self.assertTrue(torch.allclose(full_encoded, combined, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(full_state.workspace, resumed_state.workspace, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(full_state.self_state, resumed_state.self_state, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.equal(full_state.attention_key_cache, resumed_state.attention_key_cache))
        self.assertTrue(torch.equal(full_state.attention_value_cache, resumed_state.attention_value_cache))

    def test_workspace_selects_exact_top_k_including_ties(self):
        module = ANWCore(self.config)
        # Force every specialist score to tie; index-based top-k must still
        # return exactly k distinct specialist indices for each slot.
        with torch.no_grad():
            module.workspace.query.weight.zero_()
            module.workspace.key.weight.zero_()
        observation = torch.randn(2, 16)
        state = module.initial_state(2)
        next_state, diag = module.forward_tick(observation, state)
        self.assertEqual(tuple(diag.selected_specialists.shape), (2, 4, 2))
        for row in diag.selected_specialists.reshape(-1, 2):
            self.assertEqual(row.unique().numel(), 2)
        self.assertEqual(next_state.tick_count, 1)

    def test_session_state_save_load_and_isolation(self):
        module = ANWCore(self.config)
        a = module.initial_state(1)
        b = module.initial_state(1)
        obs = torch.randn(1, 16)
        a, _ = module.forward_tick(obs, a)
        self.assertEqual(b.tick_count, 0)
        self.assertFalse(torch.equal(a.workspace, b.workspace))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.pt"
            a.save(path)
            loaded = ANWSessionState.load(path, config=self.config)
        self.assertEqual(loaded.tick_count, a.tick_count)
        self.assertTrue(torch.equal(loaded.workspace, a.workspace))
        self.assertTrue(torch.equal(loaded.self_state, a.self_state))
        self.assertIsNone(loaded.attention_key_cache)
        self.assertIsNone(loaded.attention_value_cache)

    def test_sequence_encoder_connects_local_attention_and_workspace(self):
        module = ANWCore(self.config).eval()
        state = module.initial_state(2)
        sequence = torch.randn(2, 5, 16)
        encoded, updated, diagnostics, retrieved = module.encode_sequence(
            sequence, state
        )
        self.assertEqual(tuple(encoded.shape), (2, 5, 16))
        self.assertEqual(updated.tick_count, 5)
        self.assertEqual(updated.attention_key_cache.shape[-2], 2)
        self.assertEqual(updated.attention_value_cache.shape[-2], 2)
        self.assertEqual(len(diagnostics), 5)
        self.assertEqual(len(retrieved), 5)
        self.assertTrue(all(len(batch_matches) == 0 for batch_matches in retrieved))
        # The connected sequence path must propagate gradients through attention
        # and the recurrent workspace when used for training.
        train_state = module.initial_state(1)
        train_sequence = torch.randn(1, 4, 16, requires_grad=True)
        enc, _, _, _ = module.encode_sequence(train_sequence, train_state)
        enc.square().mean().backward()
        self.assertTrue(torch.isfinite(train_sequence.grad).all())
        self.assertTrue(torch.isfinite(module.local_attention.qkv.weight.grad).all())

    def test_sequence_encoder_retrieves_memory_and_feeds_workspace(self):
        module = ANWCore(self.config).eval()
        bank = BoundedEpisodicIndex(max_records=4)
        bank.add("episode-1", "Exact source payload.", torch.randn(16), source="user_input")
        state = module.initial_state(1)
        sequence = torch.randn(1, 3, 16)
        encoded, updated, diagnostics, retrieved = module.encode_sequence(
            sequence, state, episodic_index=bank, retrieval_top_k=1
        )
        self.assertEqual(updated.tick_count, 3)
        self.assertEqual(len(retrieved), 3)
        for timestep in retrieved:
            self.assertEqual(timestep[0][0][0].payload, "Exact source payload.")
        self.assertTrue(torch.isfinite(updated.workspace).all())

    def test_forward_tick_checks_memory_context(self):
        module = ANWCore(self.config)
        state = module.initial_state(2)
        obs = torch.randn(2, 16)
        context = torch.randn(2, 16)
        updated, _ = module.forward_tick(obs, state, memory_context=context)
        self.assertEqual(updated.tick_count, 1)
        with self.assertRaises(ValueError):
            module.forward_tick(obs, state, memory_context=torch.randn(2, 8))

    def test_uncalibrated_deliberation_always_abstains_and_is_bounded(self):
        module = ANWCore(self.config).eval()
        state = module.initial_state(2)
        observation = torch.randn(2, 16)
        result = module.deliberate(
            observation, state, min_ticks=2, max_ticks=3,
            evidence_present=True,
        )
        self.assertEqual(result.ticks_used, 3)
        self.assertEqual(result.state.tick_count, 3)
        self.assertFalse(result.answered.any())
        self.assertEqual(result.stop_reason, "uncalibrated_confidence_abstain")
        self.assertTrue(torch.isfinite(torch.stack([
            d.prediction_residual for d in result.diagnostics
        ])).all())

    def test_confidence_calibration_requires_both_classes(self):
        calibrator = ConfidenceCalibrator()
        with self.assertRaises(ValueError):
            calibrator.fit(torch.arange(8.0), torch.ones(8))
        raw = torch.linspace(-3, 3, 40)
        labels = (raw > 0.2).float()
        calibrator.fit(raw, labels)
        self.assertTrue(calibrator.is_calibrated)
        confidence = calibrator.predict(raw)
        self.assertTrue(torch.isfinite(confidence).all())
        self.assertGreater(float(confidence[-1]), float(confidence[0]))

    def test_evidence_is_required_even_after_calibration(self):
        module = ANWCore(self.config).eval()
        calibrator = ConfidenceCalibrator()
        raw = torch.linspace(-4, 4, 64)
        calibrator.fit(raw, (raw > 0).float())
        result = module.deliberate(
            torch.randn(1, 16), module.initial_state(1),
            min_ticks=1, max_ticks=2, calibrator=calibrator,
            evidence_present=False, confidence_threshold=0.01,
        )
        self.assertFalse(result.answered.any())
        self.assertEqual(result.stop_reason, "evidence_requirement_not_met")

    def test_exact_payload_immutable_and_derived_summaries_separate(self):
        bank = BoundedEpisodicIndex(max_records=4)
        original = bank.add(
            "fact-v1", "Exact source text.", torch.tensor([1.0, 0.0]),
            source="user_observation", confidence=0.91,
            metadata={"episode": 4, "verified": True},
        )
        bank.add_derived_summary("fact-v1", "A revisable derived summary.")
        self.assertEqual(bank.get("fact-v1"), original)
        self.assertEqual(bank.get("fact-v1").source, "user_observation")
        self.assertEqual(bank.get("fact-v1").confidence, 0.91)
        self.assertEqual(bank.get("fact-v1").metadata["episode"], 4)
        self.assertTrue(bank.get("fact-v1").created_at)
        self.assertEqual(bank.get("fact-v1").payload, "Exact source text.")
        self.assertEqual(len(bank.derived_summaries("fact-v1")), 1)
        with self.assertRaises(ValueError):
            bank.add("fact-v1", "Changed fact", torch.tensor([0.0, 1.0]))

    def test_bounded_index_retrieval_and_round_trip(self):
        bank = BoundedEpisodicIndex(max_records=2)
        bank.add(
            "a", "alpha", torch.tensor([1.0, 0.0]),
            source="sensor-A", confidence=0.8, metadata={"sequence": 12},
        )
        bank.add("b", "beta", torch.tensor([0.0, 1.0]), source="sensor-B")
        self.assertEqual(bank.retrieve(torch.tensor([0.9, 0.1]), 1)[0][0].record_id, "a")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episodes.json"
            bank.save(path)
            loaded = BoundedEpisodicIndex.load(path)
        self.assertEqual(loaded.get("a").payload, "alpha")
        self.assertEqual(loaded.get("a").source, "sensor-A")
        self.assertEqual(loaded.get("a").confidence, 0.8)
        self.assertEqual(loaded.get("a").metadata["sequence"], 12)
        self.assertEqual(loaded.get("a").created_at, bank.get("a").created_at)
        context, matches = loaded.retrieve_context(torch.tensor([[1.0, 0.0]]), 1)
        self.assertEqual(tuple(context.shape), (1, 2))
        self.assertEqual(matches[0][0][0].payload, "alpha")
        with self.assertRaises(OverflowError):
            loaded.add("c", "gamma", torch.tensor([1.0, 1.0]))
        self.assertEqual(len(loaded.retrieve(torch.tensor([1.0, 0.0]), 2)), 2)
        loaded.add_derived_summary("a", "derived")
        self.assertTrue(loaded.delete("a"))
        self.assertIsNone(loaded.get("a"))
        self.assertEqual(loaded.derived_summaries("a"), tuple())

    def test_heartbeat_is_explicit_bounded_and_never_automatic(self):
        self.assertIsNone(request_heartbeat_tick(
            enabled=False, requested_work_units=1
        ))
        permit = request_heartbeat_tick(
            enabled=True, requested_work_units=1, hard_limit=1
        )
        self.assertEqual(permit.work_units, 1)
        with self.assertRaises(ValueError):
            request_heartbeat_tick(
                enabled=True, requested_work_units=2, hard_limit=1
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
