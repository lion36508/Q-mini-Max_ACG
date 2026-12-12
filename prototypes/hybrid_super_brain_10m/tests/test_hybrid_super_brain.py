from __future__ import annotations
from fractions import Fraction
import tempfile
from pathlib import Path
import unittest
import torch

from model import HybridConfig, HybridInferenceState, HybridSuperBrain10M, five_symbol_ste
from anw import ANWConfig, ANWCore, BoundedEpisodicIndex
from memory import ExactHippocampus, RationalMemoryGate, MemoryConflictError
from alu import ExactALU, ALULimitError


class TestHybridSuperBrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_default_parameter_budget_and_forward(self):
        model = HybridSuperBrain10M().eval()
        self.assertGreater(model.parameter_count(), 9_000_000)
        self.assertLess(model.parameter_count(), 11_000_000)
        ids = torch.randint(0, model.config.vocab_size, (1, 8))
        out = model(ids, labels=ids)
        self.assertEqual(tuple(out.logits.shape), (1, 8, model.config.vocab_size))
        self.assertTrue(torch.isfinite(out.loss))

    def test_causal_future_token_isolation(self):
        torch.manual_seed(12)
        model = HybridSuperBrain10M().eval()
        first = torch.randint(0, model.config.vocab_size, (1, 9))
        second = first.clone()
        second[0, 7] = (second[0, 7] + 19) % model.config.vocab_size
        with torch.inference_mode():
            a, b = model(first).logits, model(second).logits
        self.assertTrue(torch.allclose(a[:, :7], b[:, :7], atol=1e-5, rtol=1e-5))

    def test_kv_cache_matches_full_prefix_for_next_token(self):
        torch.manual_seed(7)
        model = HybridSuperBrain10M().eval()
        ids = torch.randint(0, model.config.vocab_size, (1, 7))
        with torch.inference_mode():
            full = model(ids).logits[:, -1]
            prefix = model(ids[:, :-1], use_cache=True)
            step = model(ids[:, -1:], past_key_values=prefix.past_key_values, use_cache=True)
        self.assertTrue(torch.allclose(full, step.logits[:, -1], atol=2e-4, rtol=2e-4))

    @staticmethod
    def _integrated_config():
        return HybridConfig(
            vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
            ffn_dim=64, max_seq_len=64, refinement_dim=16,
            enable_anw=True, anw_local_window=4, anw_workspace_slots=3,
            anw_specialists=4, anw_specialist_top_k=2,
            anw_max_reasoning_ticks=3,
        )

    @staticmethod
    def _cognitive_config():
        base = TestHybridSuperBrain._integrated_config()
        return HybridConfig(
            **{
                **base.__dict__,
                "enable_cognitive_stack": True,
                "cognitive_max_events": 8,
                "cognitive_max_actors": 3,
                "cognitive_fast_rank": 2,
                "cognitive_branches": 3,
                "cognitive_loss_weight": 0.05,
            }
        )

    def test_cognitive_stack_is_integrated_into_single_model_training_path(self):
        torch.manual_seed(801)
        model = HybridSuperBrain10M(self._cognitive_config()).train()
        ids = torch.randint(0, model.config.vocab_size, (2, 7))
        social = torch.randn(2, 2, model.config.d_model)
        conflict = torch.full((2, 7), 0.2)
        out = model(
            ids, labels=ids, reasoning_steps=2,
            social_observations=social,
            social_actor_mask=torch.ones(2, 2, dtype=torch.bool),
            coherence_conflict=conflict,
        )
        self.assertTrue(torch.isfinite(out.loss))
        self.assertTrue(torch.isfinite(out.cognitive_loss))
        self.assertTrue(torch.isfinite(out.social_prediction_loss))
        self.assertIsNotNone(out.cognitive_state)
        self.assertIsNotNone(out.cognitive_diagnostics)
        self.assertEqual(tuple(out.cognitive_diagnostics.homeostasis.shape), (2, 7, 4))
        self.assertTrue((out.cognitive_state.event_count == 7).all())
        expected = (
            out.language_loss
            + model.config.cognitive_loss_weight * out.cognitive_loss
            + model.config.anw_prediction_loss_weight * out.prediction_loss
            + model.config.anw_confidence_loss_weight * out.confidence_loss
        )
        self.assertTrue(torch.allclose(out.loss, expected))
        out.loss.backward()
        for parameter in (
            model.cognitive.branch_transition[0].weight,
            model.cognitive.branch_value[0].weight,
            model.cognitive.branch_risk[0].weight,
            model.cognitive.social_predictor[0].weight,
            model.cognitive.social_cell.weight_ih,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(float(model.parameter_count()), 0)

    def test_model_exposes_explicit_cognitive_rest_ticks(self):
        model = HybridSuperBrain10M(self._cognitive_config()).eval()
        ids = torch.randint(0, model.config.vocab_size, (1, 2))
        state = model.cognitive.initial_state(
            1, device=torch.device("cpu"), dtype=torch.float32
        )
        state.homeostasis[:, 0] = 0.2

        with torch.inference_mode():
            output = model(
                ids, cognitive_state=state, cognitive_rest_ticks=100
            )

        # 100 rest ticks replenish 0.01; two input tokens consume 0.0002.
        self.assertAlmostEqual(
            float(output.cognitive_state.homeostasis[0, 0]), 0.2098, places=6
        )

        disabled = HybridSuperBrain10M(self._integrated_config())
        with self.assertRaisesRegex(ValueError, "enable_cognitive_stack"):
            disabled(ids, cognitive_rest_ticks=1)

    def test_integrated_social_observation_cannot_change_earlier_logits(self):
        torch.manual_seed(803)
        model = HybridSuperBrain10M(self._cognitive_config()).eval()
        ids = torch.randint(0, model.config.vocab_size, (1, 9))
        social_a = torch.randn(1, 2, model.config.d_model)
        social_b = social_a + 4.0
        with torch.inference_mode():
            out_a = model(ids, social_observations=social_a).logits
            out_b = model(ids, social_observations=social_b).logits
        self.assertTrue(torch.allclose(
            out_a[:, :-1], out_b[:, :-1], atol=1e-5, rtol=1e-5
        ))

    def test_social_observation_causal_streaming_resume_matches_one_shot(self):
        torch.manual_seed(804)
        model = HybridSuperBrain10M(self._cognitive_config()).eval()
        ids = torch.randint(0, model.config.vocab_size, (1, 10))
        social = torch.randn(1, 2, model.config.d_model)
        actor_mask = torch.tensor([[True, True]])
        with torch.inference_mode():
            full = model(
                ids, social_observations=social,
                social_actor_mask=actor_mask, use_cache=False,
            ).logits
            prefix = model(ids[:, :6], use_cache=True)
            resumed = model(
                ids[:, 6:], inference_state=prefix.inference_state,
                social_observations=social,
                social_actor_mask=actor_mask,
                use_cache=True,
            )
        self.assertTrue(torch.allclose(
            full[:, 6:], resumed.logits, atol=5e-4, rtol=5e-4
        ))
        self.assertEqual(
            int(resumed.inference_state.cognitive_state.actor_active.sum()), 2
        )
        self.assertEqual(
            int(resumed.inference_state.cognitive_state.event_count[0]), 10
        )

    def test_cognitive_session_state_roundtrip_resumes_with_gqa_and_anw(self):
        torch.manual_seed(802)
        model = HybridSuperBrain10M(self._cognitive_config()).eval()
        ids = torch.randint(0, model.config.vocab_size, (1, 10))
        with torch.inference_mode():
            full = model(ids, reasoning_steps=2).logits
            prefix = model(ids[:, :6], use_cache=True, reasoning_steps=2)
        self.assertIsNotNone(prefix.inference_state.cognitive_state)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cognitive-session.pt"
            prefix.inference_state.save(path, config=model.config)
            restored = HybridInferenceState.load(path, config=model.config)
            self.assertEqual(
                int(restored.cognitive_state.event_count[0]), 6
            )
            clone = restored.clone()
            clone.cognitive_state.identity.zero_()
            self.assertFalse(torch.equal(
                clone.cognitive_state.identity, restored.cognitive_state.identity
            ))
            with torch.inference_mode():
                resumed = model(
                    ids[:, 6:], inference_state=restored,
                    use_cache=True, reasoning_steps=2,
                )
        self.assertTrue(torch.allclose(
            full[:, 6:], resumed.logits, atol=5e-4, rtol=5e-4
        ))
        self.assertEqual(
            int(resumed.inference_state.cognitive_state.event_count[0]), 10
        )
        self.assertEqual(
            int(resumed.inference_state.cognitive_state.attention_count[0]), 10
        )

    def test_cognitive_stack_rejects_state_or_feedback_when_disabled(self):
        model = HybridSuperBrain10M(self._integrated_config())
        ids = torch.randint(0, model.config.vocab_size, (1, 5))
        with self.assertRaisesRegex(ValueError, "enable_cognitive_stack"):
            model(ids, observed_outcome=torch.zeros(1, model.config.d_model))

    def test_cognitive_session_requires_matching_batch_state(self):
        model = HybridSuperBrain10M(self._cognitive_config())
        ids = torch.randint(0, model.config.vocab_size, (2, 5))
        single = model.cognitive.initial_state(
            1, device=torch.device("cpu"), dtype=torch.float32
        )
        with self.assertRaisesRegex(ValueError, "batch size mismatch"):
            model(ids, cognitive_state=single)

    def test_integrated_anw_is_one_language_model_forward_path(self):
        torch.manual_seed(21)
        model = HybridSuperBrain10M(self._integrated_config())
        ids = torch.randint(0, model.config.vocab_size, (2, 7))
        out = model(ids, labels=ids, use_cache=True, reasoning_steps=2)
        self.assertEqual(tuple(out.logits.shape), (2, 7, model.config.vocab_size))
        self.assertTrue(torch.isfinite(out.loss))
        self.assertTrue(torch.isfinite(out.language_loss))
        self.assertTrue(torch.isfinite(out.prediction_loss))
        self.assertTrue(torch.isfinite(out.confidence_loss))
        self.assertEqual(tuple(out.confidence_logits.shape), (2, 7))
        self.assertTrue(torch.allclose(
            out.loss,
            out.language_loss
            + model.config.anw_prediction_loss_weight * out.prediction_loss
            + model.config.anw_confidence_loss_weight * out.confidence_loss,
        ))
        self.assertIsNotNone(out.anw_state)
        self.assertEqual(out.anw_state.tick_count, 14)
        self.assertEqual(len(out.anw_diagnostics), 7)
        self.assertEqual(out.anw_state.attention_key_cache.shape[-2], 3)
        self.assertEqual(model.parameter_count(), sum(p.numel() for p in model.parameters()))
        out.loss.backward()
        for parameter in (
            model.anw.local_attention.qkv.weight,
            model.anw.workspace.experts[0][0].weight,
            model.anw.world_predictor[0].weight,
            model.anw.confidence_head.weight,
            model.anw_fusion[0].weight,
            model.anw_gate.weight,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_unified_inference_state_roundtrip_resumes_gqa_and_anw_together(self):
        torch.manual_seed(31)
        model = HybridSuperBrain10M(self._integrated_config()).eval()
        ids = torch.randint(0, model.config.vocab_size, (2, 11))
        with torch.inference_mode():
            full = model(ids, reasoning_steps=2).logits
            prefix = model(ids[:, :7], use_cache=True, reasoning_steps=2)
        self.assertIsNotNone(prefix.inference_state)
        self.assertEqual(prefix.inference_state.consumed_tokens, 7)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hybrid-session.pt"
            prefix.inference_state.save(path, config=model.config)
            restored = HybridInferenceState.load(
                path, config=model.config
            )
            clone = restored.clone()
            clone.anw_state.workspace.zero_()
            self.assertFalse(torch.equal(
                clone.anw_state.workspace, restored.anw_state.workspace
            ))
            with torch.inference_mode():
                resumed = model(
                    ids[:, 7:], inference_state=restored,
                    use_cache=True, reasoning_steps=2,
                )
        self.assertTrue(torch.allclose(
            full[:, 7:], resumed.logits, atol=4e-4, rtol=4e-4
        ))
        self.assertEqual(resumed.inference_state.consumed_tokens, 11)
        self.assertEqual(resumed.inference_state.past_key_values[0][0].shape[-2], 11)
        self.assertEqual(
            resumed.inference_state.anw_state.attention_key_cache.shape[-2], 3
        )

    def test_unified_inference_state_rejects_configuration_and_cache_mismatch(self):
        model = HybridSuperBrain10M(self._integrated_config()).eval()
        ids = torch.randint(0, model.config.vocab_size, (1, 5))
        out = model(ids, use_cache=True)
        state = out.inference_state
        other_config = HybridConfig(
            **{**model.config.__dict__, "dropout": 0.1}
        )
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.pt"
            state.save(state_path, config=model.config)
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                HybridInferenceState.load(state_path, config=other_config)
        malformed = state.clone()
        malformed.past_key_values = malformed.past_key_values[:-1]
        with self.assertRaisesRegex(ValueError, "layer count"):
            malformed.validate(model.config)
        with self.assertRaisesRegex(ValueError, "pass inference_state or separate"):
            model(
                ids[:, :1], inference_state=state,
                past_key_values=state.past_key_values, use_cache=True,
            )

    def test_unified_inference_state_supports_legacy_base_model(self):
        config = HybridConfig(
            vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
            ffn_dim=64, max_seq_len=32, refinement_dim=16,
        )
        model = HybridSuperBrain10M(config).eval()
        ids = torch.randint(0, config.vocab_size, (1, 7))
        with torch.inference_mode():
            full = model(ids).logits
            prefix = model(ids[:, :4], use_cache=True)
        self.assertIsNone(prefix.inference_state.anw_state)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base-state.pt"
            prefix.inference_state.save(path, config=config)
            restored = HybridInferenceState.load(path, config=config)
            with torch.inference_mode():
                suffix = model(ids[:, 4:], inference_state=restored, use_cache=True)
        self.assertTrue(torch.allclose(
            full[:, 4:], suffix.logits, atol=3e-4, rtol=3e-4
        ))
        self.assertEqual(suffix.inference_state.consumed_tokens, 7)

    def test_confidence_head_uses_explicit_correctness_targets(self):
        model = HybridSuperBrain10M(self._integrated_config())
        ids = torch.randint(0, model.config.vocab_size, (2, 6))
        targets = torch.tensor([
            [1.0, 1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 1.0],
        ])
        out = model(ids, labels=ids, confidence_targets=targets)
        self.assertEqual(tuple(out.confidence_logits.shape), (2, 6))
        self.assertTrue(torch.isfinite(out.confidence_loss))
        model.zero_grad(set_to_none=True)
        out.confidence_loss.backward()
        self.assertIsNotNone(model.anw.confidence_head.weight.grad)
        self.assertTrue(torch.isfinite(model.anw.confidence_head.weight.grad).all())

    def test_confidence_targets_validate_shape_range_and_label_presence(self):
        model = HybridSuperBrain10M(self._integrated_config())
        ids = torch.randint(0, model.config.vocab_size, (1, 5))
        with self.assertRaisesRegex(ValueError, "sequence_length - 1"):
            model(ids, labels=ids, confidence_targets=torch.ones(1, 5))
        with self.assertRaisesRegex(ValueError, r"must be in \[0, 1\]"):
            model(ids, labels=ids, confidence_targets=torch.full((1, 4), 2.0))
        with self.assertRaisesRegex(ValueError, "require labels"):
            model(ids, confidence_targets=torch.ones(1, 4))

    def test_confidence_training_ignores_masked_language_targets(self):
        model = HybridSuperBrain10M(self._integrated_config())
        ids = torch.randint(0, model.config.vocab_size, (1, 6))
        labels = ids.clone()
        labels[:, 1:4] = -100
        out = model(ids, labels=labels)
        self.assertTrue(torch.isfinite(out.confidence_loss))
        self.assertTrue(torch.isfinite(out.loss))

    def test_prediction_residual_loss_ignores_padded_target_positions(self):
        model = HybridSuperBrain10M(self._integrated_config())
        ids = torch.randint(0, model.config.vocab_size, (2, 8))
        labels = ids.clone()
        labels[:, 3:] = -100
        out = model(ids, labels=labels, reasoning_steps=2)
        self.assertEqual(tuple(out.prediction_residuals.shape), (2, 8))
        valid_mask = labels[:, 1:] != -100
        expected = (
            out.prediction_residuals[:, :-1] * valid_mask.to(out.prediction_residuals.dtype)
        ).sum() / valid_mask.sum()
        self.assertTrue(torch.allclose(out.prediction_loss, expected))
        # Only target positions 0 and 1 are valid; every later residual must
        # be excluded from the auxiliary objective.
        self.assertTrue(torch.equal(valid_mask[:, 2:], torch.zeros_like(valid_mask[:, 2:])))

    def test_all_ignored_language_targets_fail_closed(self):
        model = HybridSuperBrain10M(self._integrated_config())
        ids = torch.randint(0, model.config.vocab_size, (1, 6))
        labels = torch.full_like(ids, -100)
        with self.assertRaisesRegex(ValueError, "at least one non-ignored next-token target"):
            model(ids, labels=labels)

    def test_integrated_anw_respects_latent_tick_budget(self):
        model = HybridSuperBrain10M(self._integrated_config())
        ids = torch.randint(0, model.config.vocab_size, (1, 5))
        with self.assertRaisesRegex(ValueError, "configured ANW latent tick budget"):
            model(ids, reasoning_steps=4)

    @staticmethod
    def _adaptive_config():
        base = TestHybridSuperBrain._integrated_config()
        return HybridConfig(
            **{
                **base.__dict__,
                "adaptive_depth": True,
                "anw_max_reasoning_ticks": 4,
                "refinement_ponder_loss_weight": 0.02,
                "adaptive_halt_threshold": 0.95,
            }
        )

    def test_adaptive_depth_training_uses_soft_halting_and_trains_controller(self):
        torch.manual_seed(101)
        model = HybridSuperBrain10M(self._adaptive_config()).train()
        ids = torch.randint(0, model.config.vocab_size, (2, 8))
        out = model(ids, labels=ids, reasoning_steps=3)
        self.assertTrue(torch.isfinite(out.ponder_loss))
        self.assertEqual(tuple(out.depth_logits.shape), (2, 8, 3))
        self.assertEqual(tuple(out.expected_refinement_steps.shape), (2, 8))
        self.assertEqual(out.refinement_steps_executed, 3)
        self.assertTrue((out.expected_refinement_steps >= 1.0).all())
        self.assertTrue((out.expected_refinement_steps <= 3.0).all())
        self.assertTrue(torch.allclose(
            out.loss,
            out.language_loss
            + model.config.refinement_ponder_loss_weight * out.ponder_loss
            + model.config.anw_prediction_loss_weight * out.prediction_loss
            + model.config.anw_confidence_loss_weight * out.confidence_loss,
        ))
        out.loss.backward()
        gradient = model.refinement.depth_controller.weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum().detach()), 0.0)

    def test_adaptive_depth_inference_can_exit_before_maximum(self):
        model = HybridSuperBrain10M(self._adaptive_config()).eval()
        with torch.no_grad():
            model.refinement.depth_controller.weight.zero_()
            model.refinement.depth_controller.bias.copy_(
                torch.tensor([10.0, -10.0, -10.0, -10.0])
            )
        ids = torch.randint(0, model.config.vocab_size, (2, 7))
        with torch.inference_mode():
            out = model(ids, reasoning_steps=3)
        self.assertEqual(out.refinement_steps_executed, 1)
        self.assertEqual(tuple(out.depth_logits.shape), (2, 7, 1))
        self.assertTrue(torch.equal(
            out.expected_refinement_steps, torch.ones(2, 7)
        ))
        self.assertAlmostEqual(float(out.ponder_loss), 1.0, places=6)

    def test_adaptive_depth_inference_never_exceeds_hard_limit(self):
        model = HybridSuperBrain10M(self._adaptive_config()).eval()
        with torch.no_grad():
            model.refinement.depth_controller.weight.zero_()
            model.refinement.depth_controller.bias.fill_(-10.0)
        ids = torch.randint(0, model.config.vocab_size, (1, 7))
        with torch.inference_mode():
            out = model(ids, reasoning_steps=3)
        self.assertEqual(out.refinement_steps_executed, 3)
        self.assertEqual(tuple(out.depth_logits.shape), (1, 7, 3))
        self.assertTrue(torch.equal(
            out.expected_refinement_steps, torch.full((1, 7), 3.0)
        ))

    def test_adaptive_ponder_loss_ignores_padded_targets(self):
        model = HybridSuperBrain10M(self._adaptive_config()).train()
        ids = torch.randint(0, model.config.vocab_size, (2, 8))
        labels = ids.clone()
        labels[:, 4:] = -100
        out = model(ids, labels=labels, reasoning_steps=3)
        valid = labels[:, 1:] != -100
        expected = (
            out.expected_refinement_steps[:, :-1] * valid.to(out.expected_refinement_steps.dtype)
        ).sum() / valid.sum()
        self.assertTrue(torch.allclose(out.ponder_loss, expected))
        self.assertTrue(torch.isfinite(out.loss))

    def test_adaptive_depth_is_causal_for_earlier_tokens(self):
        torch.manual_seed(109)
        model = HybridSuperBrain10M(self._adaptive_config()).eval()
        ids_a = torch.randint(0, model.config.vocab_size, (1, 9))
        ids_b = ids_a.clone()
        ids_b[0, 7] = (ids_b[0, 7] + 13) % model.config.vocab_size
        with torch.inference_mode():
            out_a = model(ids_a, reasoning_steps=4)
            out_b = model(ids_b, reasoning_steps=4)
        self.assertTrue(torch.allclose(
            out_a.logits[:, :7], out_b.logits[:, :7], atol=1e-5, rtol=1e-5
        ))
        self.assertTrue(torch.equal(
            out_a.expected_refinement_steps[:, :7],
            out_b.expected_refinement_steps[:, :7],
        ))

    def test_adaptive_depth_streaming_resume_matches_full_sequence(self):
        torch.manual_seed(110)
        model = HybridSuperBrain10M(self._adaptive_config()).eval()
        ids = torch.randint(0, model.config.vocab_size, (1, 10))
        with torch.inference_mode():
            full = model(ids, reasoning_steps=4).logits
            prefix = model(ids[:, :6], use_cache=True, reasoning_steps=4)
            suffix = model(
                ids[:, 6:], inference_state=prefix.inference_state,
                use_cache=True, reasoning_steps=4,
            )
        self.assertTrue(torch.allclose(
            full[:, 6:], suffix.logits, atol=4e-4, rtol=4e-4
        ))

    def test_fixed_depth_mode_remains_backward_compatible(self):
        model = HybridSuperBrain10M(self._integrated_config()).eval()
        ids = torch.randint(0, model.config.vocab_size, (2, 7))
        with torch.inference_mode():
            out = model(ids, reasoning_steps=2)
        self.assertFalse(model.config.adaptive_depth)
        self.assertIsNone(out.ponder_loss)
        self.assertEqual(out.refinement_steps_executed, 2)
        self.assertTrue(torch.equal(out.expected_refinement_steps, torch.full((2, 7), 2.0)))

    def test_adaptive_depth_config_rejects_invalid_halt_threshold(self):
        base = self._integrated_config()
        with self.assertRaisesRegex(ValueError, "adaptive_halt_threshold"):
            HybridConfig(**{**base.__dict__, "adaptive_halt_threshold": 1.0}).validate()
        with self.assertRaisesRegex(ValueError, "ponder_loss_weight"):
            HybridConfig(**{**base.__dict__, "refinement_ponder_loss_weight": -0.1}).validate()

    def test_integrated_anw_causal_future_isolation(self):
        torch.manual_seed(22)
        model = HybridSuperBrain10M(self._integrated_config()).eval()
        first = torch.randint(0, model.config.vocab_size, (1, 8))
        second = first.clone()
        second[0, 6] = (second[0, 6] + 7) % model.config.vocab_size
        with torch.inference_mode():
            a = model(first).logits
            b = model(second).logits
        self.assertTrue(torch.allclose(a[:, :6], b[:, :6], atol=1e-5, rtol=1e-5))

    def test_integrated_anw_streaming_resume_matches_full_forward(self):
        torch.manual_seed(23)
        model = HybridSuperBrain10M(self._integrated_config()).eval()
        ids = torch.randint(0, model.config.vocab_size, (1, 9))
        with torch.inference_mode():
            full = model(ids).logits
            prefix = model(ids[:, :6], use_cache=True)
            suffix = model(
                ids[:, 6:], past_key_values=prefix.past_key_values,
                use_cache=True, anw_state=prefix.anw_state,
            )
        self.assertTrue(torch.allclose(full[:, 6:], suffix.logits, atol=3e-4, rtol=3e-4))
        self.assertEqual(suffix.anw_state.tick_count, 9)

    def test_integrated_cached_continuation_requires_matching_anw_state(self):
        model = HybridSuperBrain10M(self._integrated_config()).eval()
        ids = torch.randint(0, model.config.vocab_size, (1, 5))
        prefix = model(ids[:, :3], use_cache=True)
        with self.assertRaisesRegex(ValueError, "matching resumable anw_state"):
            model(ids[:, 3:], past_key_values=prefix.past_key_values, use_cache=True)

    def test_integrated_anw_retrieves_exact_memory_records(self):
        model = HybridSuperBrain10M(self._integrated_config()).eval()
        bank = BoundedEpisodicIndex(max_records=2)
        bank.add(
            "episode-1", "Exact remembered source.", torch.randn(32),
            source="unit_test", confidence=0.95,
        )
        ids = torch.randint(0, model.config.vocab_size, (1, 3))
        out = model(ids, episodic_index=bank)
        self.assertEqual(len(out.retrieved_records), 3)
        self.assertIsNone(out.loss)
        self.assertIsNone(out.prediction_loss)
        self.assertTrue(torch.isfinite(out.prediction_residuals).all())
        self.assertEqual(
            out.retrieved_records[0][0][0][0].payload,
            "Exact remembered source.",
        )

    def test_anw_arguments_require_anw_enabled(self):
        model = HybridSuperBrain10M(HybridConfig(
            vocab_size=64, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, ffn_dim=64, refinement_dim=16,
        ))
        ids = torch.randint(0, model.config.vocab_size, (1, 4))
        state = ANWCore(ANWConfig(d_model=32, n_heads=4)).initial_state(1)
        with self.assertRaises(ValueError):
            model(ids, anw_state=state)

    def test_bounded_refinement_and_backward(self):
        model = HybridSuperBrain10M()
        ids = torch.randint(0, model.config.vocab_size, (1, 6))
        out = model(ids, labels=ids, reasoning_steps=2)
        out.loss.backward()
        self.assertTrue(torch.isfinite(out.loss))
        self.assertIsNotNone(model.refinement.down.weight.grad)
        with self.assertRaises(ValueError):
            model(ids, reasoning_steps=5)

    def test_five_symbol_ste_values_and_gradient(self):
        weight = torch.randn(4, 8, requires_grad=True)
        quantized = five_symbol_ste(weight)
        quantized.sum().backward()
        self.assertTrue(torch.allclose(weight.grad, torch.ones_like(weight)))
        self.assertTrue(torch.isfinite(quantized).all())

    def test_memory_exact_round_trip_conflict_and_delete(self):
        with ExactHippocampus(":memory:") as bank:
            bank.put("person.name", "Bikash", source="explicit_user_fact")
            self.assertEqual(bank.get("PERSON.NAME").value, "Bikash")
            with self.assertRaises(MemoryConflictError):
                bank.put("person.name", "Different value")
            self.assertTrue(bank.delete("person.name"))
            self.assertIsNone(bank.get("person.name"))

    def test_memory_gate_policy(self):
        gate = RationalMemoryGate()
        self.assertTrue(gate.decide(novelty=0.9, usefulness=0.9, confidence=0.9).accepted)
        self.assertFalse(gate.decide(
            novelty=0.9, usefulness=0.9, confidence=0.9, sensitive=True
        ).accepted)
        self.assertTrue(gate.decide(
            novelty=0.1, usefulness=0.1, confidence=0.9, explicit_request=True
        ).accepted)

    def test_exact_alu_and_limits(self):
        alu = ExactALU(max_bits=32)
        self.assertEqual(alu.calculate("mul", 47, 38), Fraction(1786, 1))
        self.assertEqual(alu.calculate("div", "1/3", "2/5"), Fraction(5, 6))
        self.assertTrue(alu.calculate("eq", "2/4", "1/2"))
        with self.assertRaises(ZeroDivisionError):
            alu.calculate("div", 4, 0)
        with self.assertRaises(ValueError):
            alu.calculate("exec", "__import__('os')", 1)
        with self.assertRaises(ALULimitError):
            ExactALU(max_bits=8).calculate("mul", 255, 255)


if __name__ == "__main__":
    unittest.main(verbosity=2)
