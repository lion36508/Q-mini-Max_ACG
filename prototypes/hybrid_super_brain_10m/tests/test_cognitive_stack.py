from __future__ import annotations

import unittest

import torch

from cognitive_stack import CognitiveConfig, CognitiveSessionState, FunctionalCognition


class TestFunctionalCognition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def config(self):
        return CognitiveConfig(
            d_model=16, max_events=5, max_actors=3, fast_rank=2,
            counterfactual_branches=3, energy_cost_per_tick=0.01,
            fast_learning_rate=0.5, max_fast_update_norm=0.1,
        )

    def test_homeostasis_updates_energy_surprise_coherence_and_curiosity(self):
        stack = FunctionalCognition(self.config()).eval()
        state = stack.initial_state(2, device=torch.device("cpu"), dtype=torch.float32)
        hidden = torch.randn(2, 6, 16)
        residuals = torch.full((2, 6), 2.0)
        conflict = torch.full((2, 6), 0.8)
        _, next_state, diagnostics = stack(
            hidden, state, prediction_residuals=residuals,
            coherence_conflict=conflict, reasoning_ticks=2,
        )
        self.assertTrue((next_state.homeostasis[:, 0] < 1.0).all())
        self.assertTrue((diagnostics.surprise[:, -1] > 0.0).all())
        self.assertTrue((next_state.homeostasis[:, 2] < 1.0).all())
        self.assertTrue(torch.isfinite(diagnostics.valence).all())
        self.assertEqual(tuple(diagnostics.drives.shape), (2, 6, 4))
        self.assertTrue((next_state.event_count == 6).all())

    def test_homeostatic_energy_recovers_only_on_explicit_bounded_rest_ticks(self):
        stack = FunctionalCognition(self.config()).eval()
        state = stack.initial_state(1, device=torch.device("cpu"), dtype=torch.float32)
        state.homeostasis[:, 0] = 0.2
        hidden = torch.zeros(1, 2, 16)

        with torch.inference_mode():
            _, depleted, _ = stack(hidden, state, reasoning_ticks=2)
            _, rested, _ = stack(
                hidden, state, reasoning_ticks=2, rest_ticks=3
            )

        # Two tokens × two reasoning ticks consume 0.04; three rest ticks
        # replenish 0.03 before the current input is processed.
        self.assertAlmostEqual(float(depleted.homeostasis[0, 0]), 0.16, places=6)
        self.assertAlmostEqual(float(rested.homeostasis[0, 0]), 0.19, places=6)

        state.homeostasis[:, 0] = 0.99
        with torch.inference_mode():
            _, capped, _ = stack(hidden, state, reasoning_ticks=2, rest_ticks=100)
        self.assertAlmostEqual(float(capped.homeostasis[0, 0]), 0.96, places=6)
        self.assertLessEqual(float(capped.homeostasis[0, 0]), 1.0)

    def test_homeostatic_rest_ticks_reject_invalid_values(self):
        stack = FunctionalCognition(self.config()).eval()
        state = stack.initial_state(1, device=torch.device("cpu"), dtype=torch.float32)
        hidden = torch.zeros(1, 2, 16)
        for invalid in (-1, True, 1.5):
            with self.subTest(rest_ticks=invalid):
                with self.assertRaisesRegex(ValueError, "rest_ticks"):
                    stack(hidden, state, rest_ticks=invalid)

    def test_counterfactual_branches_have_bounded_shape_and_trainable_dynamics(self):
        stack = FunctionalCognition(self.config()).train()
        state = stack.initial_state(2, device=torch.device("cpu"), dtype=torch.float32)
        hidden = torch.randn(2, 7, 16)
        output, _, diagnostics = stack(
            hidden, state,
            valid_next_token_mask=torch.ones(2, 6, dtype=torch.bool),
        )
        self.assertEqual(tuple(diagnostics.branch_scores.shape), (2, 7, 3))
        self.assertEqual(tuple(diagnostics.selected_branch.shape), (2, 7))
        self.assertTrue((diagnostics.selected_branch >= 0).all())
        self.assertTrue((diagnostics.selected_branch < 3).all())
        self.assertTrue(torch.isfinite(diagnostics.counterfactual_loss))
        loss = diagnostics.counterfactual_loss + output.square().mean()
        loss.backward()
        gradient = stack.branch_transition[0].weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum().detach()), 0.0)

    def test_attention_schema_and_autobiography_are_streaming_equivalent(self):
        torch.manual_seed(701)
        stack = FunctionalCognition(self.config()).eval()
        hidden = torch.randn(1, 9, 16)
        initial = stack.initial_state(1, device=torch.device("cpu"), dtype=torch.float32)
        with torch.inference_mode():
            full, full_state, full_diag = stack(hidden, initial)
            prefix, prefix_state, _ = stack(hidden[:, :5], initial)
            suffix, suffix_state, suffix_diag = stack(hidden[:, 5:], prefix_state)
        self.assertTrue(torch.allclose(full[:, 5:], suffix, atol=2e-5, rtol=2e-5))
        self.assertTrue(torch.allclose(
            full_state.identity, suffix_state.identity, atol=2e-6, rtol=2e-6
        ))
        self.assertTrue(torch.allclose(
            full_state.homeostasis, suffix_state.homeostasis, atol=2e-6, rtol=2e-6
        ))
        self.assertTrue(torch.allclose(
            full_state.attention_accumulator,
            suffix_state.attention_accumulator,
            atol=2e-5, rtol=2e-5,
        ))
        self.assertEqual(int(suffix_state.event_count[0]), 9)
        self.assertEqual(int(suffix_state.attention_count[0]), 9)
        self.assertEqual(tuple(suffix_diag.attention_stuck.shape), (1, 4))

    def test_meta_attention_reports_focus_stickiness_and_is_causal(self):
        torch.manual_seed(702)
        stack = FunctionalCognition(self.config()).eval()
        hidden_a = torch.randn(1, 8, 16)
        hidden_b = hidden_a.clone()
        hidden_b[:, 7] += 3.0
        state = stack.initial_state(1, device=torch.device("cpu"), dtype=torch.float32)
        with torch.inference_mode():
            out_a, _, diag_a = stack(hidden_a, state)
            out_b, _, diag_b = stack(hidden_b, state)
        self.assertTrue(torch.allclose(out_a[:, :7], out_b[:, :7], atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(
            diag_a.attention_entropy[:, :7], diag_b.attention_entropy[:, :7],
            atol=1e-6, rtol=1e-6,
        ))
        self.assertTrue((diag_a.attention_stuck >= 0.0).all())
        self.assertTrue((diag_a.attention_stuck <= 1.0).all())

    def test_theory_of_mind_keeps_actor_beliefs_separate(self):
        stack = FunctionalCognition(self.config()).eval()
        state = stack.initial_state(1, device=torch.device("cpu"), dtype=torch.float32)
        hidden = torch.randn(1, 3, 16)
        social = torch.zeros(1, 2, 16)
        social[:, 0, 0] = 3.0
        social[:, 1, 1] = -3.0
        _, next_state, diagnostics = stack(
            hidden, state, social_observations=social,
            social_actor_mask=torch.tensor([[True, True]]),
        )
        self.assertTrue(next_state.actor_active[0, :2].all())
        self.assertFalse(torch.allclose(
            next_state.actor_beliefs[0, 0], next_state.actor_beliefs[0, 1]
        ))
        self.assertTrue(torch.equal(
            diagnostics.actor_beliefs, next_state.actor_beliefs
        ))

    def test_social_observation_only_changes_final_causal_position(self):
        torch.manual_seed(703)
        stack = FunctionalCognition(self.config()).eval()
        state = stack.initial_state(1, device=torch.device("cpu"), dtype=torch.float32)
        hidden = torch.randn(1, 8, 16)
        social_a = torch.randn(1, 2, 16)
        social_b = social_a.clone()
        social_b[:, :, :] += 5.0
        with torch.inference_mode():
            out_a, _, diag_a = stack(hidden, state, social_observations=social_a)
            out_b, _, diag_b = stack(hidden, state, social_observations=social_b)
        self.assertTrue(torch.allclose(
            out_a[:, :-1], out_b[:, :-1], atol=1e-6, rtol=1e-6
        ))
        self.assertTrue(torch.allclose(
            diag_a.branch_scores[:, :-1], diag_b.branch_scores[:, :-1],
            atol=1e-6, rtol=1e-6,
        ))

    def test_social_belief_prediction_has_a_direct_supervised_signal(self):
        stack = FunctionalCognition(self.config()).train()
        state = stack.initial_state(2, device=torch.device("cpu"), dtype=torch.float32)
        hidden = torch.randn(2, 4, 16)
        social = torch.randn(2, 3, 16)
        _, _, diagnostics = stack(
            hidden, state, social_observations=social,
            social_actor_mask=torch.tensor([
                [True, True, False],
                [True, False, True],
            ]),
        )
        self.assertTrue(torch.isfinite(diagnostics.social_prediction_loss))
        diagnostics.social_prediction_loss.backward()
        for parameter in (
            stack.social_predictor[0].weight,
            stack.social_cell.weight_ih,
            stack.social_encoder.weight,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum().detach()), 0.0)

    def test_fast_weights_require_explicit_feedback_are_bounded_and_rollbackable(self):
        stack = FunctionalCognition(self.config()).eval()
        initial = stack.initial_state(1, device=torch.device("cpu"), dtype=torch.float32)
        rollback = initial.clone()
        hidden = torch.randn(1, 4, 16)
        predicted = torch.zeros(1, 16)
        observed = torch.ones(1, 16) * 10.0
        with torch.inference_mode():
            first, updated, _ = stack(
                hidden, initial, predicted_outcome=predicted,
                observed_outcome=observed,
            )
        self.assertEqual(int(updated.fast_update_count[0]), 1)
        self.assertGreater(float(updated.fast_right.norm()), 0.0)
        self.assertLessEqual(float(updated.fast_right.norm(dim=-1).max()), 0.10001)
        self.assertTrue(torch.equal(rollback.fast_right, initial.fast_right))

        next_hidden = torch.randn(1, 4, 16)
        reset_copy = updated.clone()
        reset_copy.fast_left.zero_()
        reset_copy.fast_right.zero_()
        with torch.inference_mode():
            adapted, _, _ = stack(next_hidden, updated)
            baseline, _, _ = stack(next_hidden, reset_copy)
        self.assertFalse(torch.allclose(adapted, baseline))
        self.assertTrue(torch.isfinite(first).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
