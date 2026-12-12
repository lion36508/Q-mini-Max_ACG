import unittest

import numpy as np

from plca_omega_brain import (
    AttentionSchema,
    CerebellumReflexCache,
    EquilibriumPropagationLinear,
    GoNoGoBrake,
    Homeostasis,
    IntrinsicCuriosity,
    Neuromodulators,
    OtherMindState,
    PLCAOmegaBrain,
    ResonantDeltaField,
    counterfactual_branch_weights,
    damped_verlet_step,
    quantize_5_symbol_power2,
    shift_add_matvec_int,
)


class FiveSymbolIntegerTests(unittest.TestCase):
    def test_quantizer_uses_only_five_codes_and_integer_kernel_matches_oracle(self):
        weights = np.array([[0.1, -0.3, 0.8, -1.9], [0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        codes, exponents = quantize_5_symbol_power2(weights)
        self.assertTrue(set(np.unique(codes)).issubset({-3, -1, 0, 1, 3}))
        x = np.array([7, -5, 4, 2], dtype=np.int64)
        actual = shift_add_matvec_int(x, codes, exponents)
        reference = []
        for row, exponent in zip(codes, exponents):
            exact = sum(int(c) * int(v) for c, v in zip(row, x))
            shift = int(exponent) - 1
            reference.append(exact << shift if shift >= 0 else exact >> (-shift))
        np.testing.assert_array_equal(actual, np.asarray(reference, dtype=np.int64))

    def test_invalid_code_is_rejected(self):
        with self.assertRaises(ValueError):
            shift_add_matvec_int(np.array([1], dtype=np.int64), np.array([[2]], dtype=np.int8), np.array([0]))


class ModulationAndHomeostasisTests(unittest.TestCase):
    def test_four_modulators_remain_bounded(self):
        mod = Neuromodulators()
        for _ in range(100):
            state = mod.update(2.0, 5.0, 3.0, -2.0, 0.4)
        for value in vars(state).values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_energy_is_charged_only_from_external_cost_or_rest_credit(self):
        homeo = Homeostasis()
        homeo.update(measured_compute_cost=0.2, surprise=0.1, conflict=0.0,
                     information_gain=0.2, granted_rest_credit=0.0)
        self.assertAlmostEqual(homeo.energy, 0.8)
        homeo.update(measured_compute_cost=0.0, surprise=0.0, conflict=0.0,
                     information_gain=0.0, granted_rest_credit=0.1)
        self.assertAlmostEqual(homeo.energy, 0.9)


class MemoryAndReflexTests(unittest.TestCase):
    def test_delta_memory_exact_key_correction_without_decay(self):
        memory = ResonantDeltaField(1, 4)
        key = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        value = np.array([0.1, 0.2, -0.3, 0.4], dtype=np.float32)
        memory.write(key, value, write_strength=1.0, decay=0.0)
        np.testing.assert_allclose(memory.read(key), value, atol=1e-6)

    def test_write_strength_and_decay_are_separate_controls(self):
        memory = ResonantDeltaField(1, 2)
        memory.matrix[:] = 1.0
        old = memory.matrix.copy()
        memory.write(np.array([1.0, 0.0]), np.zeros(2), write_strength=0.0, decay=0.1)
        np.testing.assert_allclose(memory.matrix, old * 0.9, atol=1e-6)

    def test_reflex_requires_verified_low_error_and_repeated_hits(self):
        cache = CerebellumReflexCache(min_hits=2, max_error=0.05)
        x = np.array([1.0, 2.0], dtype=np.float32)
        y = np.array([3.0], dtype=np.float32)
        self.assertFalse(cache.record_feedback(x, y, prediction_error=0.0, feedback_verified=False))
        self.assertFalse(cache.record_feedback(x, y, prediction_error=0.2, feedback_verified=True))
        self.assertTrue(cache.record_feedback(x, y, prediction_error=0.01, feedback_verified=True))
        self.assertIsNone(cache.lookup(x))
        self.assertTrue(cache.record_feedback(x, y, prediction_error=0.02, feedback_verified=True))
        np.testing.assert_array_equal(cache.lookup(x), y)
        self.assertIsNone(cache.lookup(np.array([1.0, 2.0001], dtype=np.float32)))

    def test_reflex_rejects_truthy_non_boolean_feedback_flag(self):
        cache = CerebellumReflexCache()
        self.assertFalse(cache.record_feedback(
            np.array([1.0]), np.array([2.0]),
            prediction_error=0.0, feedback_verified="false",
        ))


class SafetyAndOtherMindTests(unittest.TestCase):
    def test_brake_fails_closed_when_evidence_is_missing_or_unverified(self):
        brake = GoNoGoBrake()
        incomplete = brake.evaluate(confidence=0.99, evidence_coverage=0.99, uncertainty=0.01,
                                    risk=0.0, contradiction=0.0, evidence_verified=False)
        self.assertFalse(incomplete["approved"])
        missing = brake.evaluate(confidence=None, evidence_coverage=1.0, uncertainty=0.0,
                                 risk=0.0, contradiction=0.0, evidence_verified=True)
        self.assertFalse(missing["approved"])

    def test_brake_approves_only_when_all_supplied_thresholds_pass(self):
        result = GoNoGoBrake().evaluate(confidence=0.9, evidence_coverage=0.9, uncertainty=0.1,
                                        risk=0.1, contradiction=0.1, evidence_verified=True)
        self.assertTrue(result["approved"])

    def test_brake_rejects_truthy_string_as_verified_evidence(self):
        result = GoNoGoBrake().evaluate(
            confidence=0.9, evidence_coverage=0.9, uncertainty=0.1,
            risk=0.1, contradiction=0.1, evidence_verified="false",
        )
        self.assertFalse(result["approved"])
        self.assertIn("evidence_not_verified", result["reasons"])

    def test_other_mind_states_are_actor_isolated(self):
        model = OtherMindState(max_actors=4, width=3)
        a = model.observe("actor-a", np.array([1.0, 0.0, 0.0]))
        b = model.observe("actor-b", np.array([0.0, 1.0, 0.0]))
        model.observe("actor-a", np.array([1.0, 0.0, 0.0]))
        self.assertEqual(model.snapshot("actor-a")["observations"], 2)
        self.assertEqual(model.snapshot("actor-b")["observations"], 1)
        self.assertNotEqual(float(a["belief"][0]), float(b["belief"][0]))


class CuriosityAndDynamicsTests(unittest.TestCase):
    def test_curiosity_requests_external_candidates_instead_of_fabricating_question(self):
        curiosity = IntrinsicCuriosity(width=3, threshold=0.3)
        for _ in range(20):
            curiosity.update(0.0)
        no_pool = curiosity.propose(np.array([1.0, 0.0, 0.0]))
        self.assertTrue(no_pool["requested"])
        self.assertIsNone(no_pool["candidate"])
        self.assertEqual(no_pool["reason"], "external_candidate_pool_required")
        with_pool = curiosity.propose(np.array([1.0, 0.0, 0.0]),
                                      [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])])
        self.assertEqual(with_pool["candidate_index"], 1)

    def test_attention_schema_escape_is_bounded_and_focus_is_finite(self):
        schema = AttentionSchema(width=4, threshold=0.5, max_escapes=1, seed=4)
        position = np.zeros(4, dtype=np.float32)
        target = np.ones(4, dtype=np.float32)
        self.assertFalse(schema.update(position, target, residual=1.0))
        self.assertTrue(schema.update(position, target, residual=1.0))
        self.assertFalse(schema.update(position, target, residual=1.0))
        self.assertEqual(schema.escapes, 1)
        self.assertTrue(np.isfinite(schema.steer(position)).all())

    def test_counterfactual_rollouts_leave_real_memory_unchanged(self):
        brain = PLCAOmegaBrain(d_in=4, d_model=8, n_heads=2, d_out=3, seed=9)
        brain.z[:] = 0.1
        brain.p[:] = 0.02
        before = brain.fast_memory.matrix.copy()
        result = brain.counterfactual_imagine(np.ones(4), np.zeros(8), branches=3, horizon=2)
        self.assertEqual(result["branches"], 3)
        self.assertAlmostEqual(float(result["weights"].sum()), 1.0, places=6)
        np.testing.assert_array_equal(brain.fast_memory.matrix, before)
        self.assertTrue(np.isfinite(brain.z).all())

    def test_damped_verlet_dissipates_harmonic_oscillator(self):
        z = np.array([1.0], dtype=np.float32)
        p = np.array([0.0], dtype=np.float32)
        energy_before = 0.5 * (float(z @ z) + float(p @ p))
        for _ in range(200):
            z, p = damped_verlet_step(z, p, lambda state: state, dt=0.05, damping=0.25)
        energy_after = 0.5 * (float(z @ z) + float(p @ p))
        self.assertTrue(np.isfinite(z).all() and np.isfinite(p).all())
        self.assertLess(energy_after, energy_before)

    def test_counterfactual_weights_prefer_lower_action(self):
        weights = counterfactual_branch_weights(np.array([1.0, 2.0, 4.0]), inverse_temperature=2.0)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=6)
        self.assertGreater(weights[0], weights[1])
        self.assertGreater(weights[1], weights[2])


class EquilibriumPropagationTests(unittest.TestCase):
    def test_two_phase_ep_update_reduces_quadratic_loss(self):
        model = EquilibriumPropagationLinear(in_dim=3, out_dim=2, seed=5)
        x = np.array([0.2, -0.4, 0.7], dtype=np.float32)
        target = np.array([0.8, -0.5], dtype=np.float32)
        result = model.learn(x, target, beta=0.02, learning_rate=0.1)
        self.assertLess(result["loss_after"], result["loss_before"])
        self.assertTrue(np.isfinite(result["free_state"]).all())
        self.assertTrue(np.isfinite(result["nudged_state"]).all())

    def test_small_beta_gradient_scale_is_close_to_one(self):
        model = EquilibriumPropagationLinear(2, 1)
        result = model.learn(np.array([1.0, -1.0]), np.array([0.5]), beta=1e-3, learning_rate=1e-4)
        self.assertAlmostEqual(result["gradient_scale"], 1.0, delta=0.002)

    def test_ep_weight_delta_matches_quadratic_analytic_gradient(self):
        model = EquilibriumPropagationLinear(3, 2, seed=8)
        x = np.array([0.3, -0.2, 0.7], dtype=np.float64)
        target = np.array([0.6, -0.4], dtype=np.float64)
        before_w = model.weights.copy()
        before_b = model.bias.copy()
        beta, learning_rate = 0.03, 0.07
        free = before_w @ x + before_b
        expected_grad_w = np.outer(free - target, x) / (1.0 + beta)
        expected_grad_b = (free - target) / (1.0 + beta)
        model.learn(x, target, beta=beta, learning_rate=learning_rate)
        np.testing.assert_allclose(model.weights, before_w - learning_rate * expected_grad_w, atol=1e-12)
        np.testing.assert_allclose(model.bias, before_b - learning_rate * expected_grad_b, atol=1e-12)


class IntegratedBrainTests(unittest.TestCase):
    def test_veto_is_default_when_external_evidence_is_absent(self):
        brain = PLCAOmegaBrain(d_in=4, d_model=8, n_heads=2, d_out=3)
        x = np.array([1.0, -1.0, 0.5, 2.0], dtype=np.float32)
        result = brain.perceive_and_think(x)
        if result["mode"] != "PREDICTION_GATE_SKIP":
            self.assertFalse(result["approved"])
            self.assertIsNone(result["proposal"])

    def test_high_surprise_runs_bounded_counterfactual_branches(self):
        brain = PLCAOmegaBrain(d_in=4, d_model=8, n_heads=2, d_out=3, seed=12)
        result = brain.perceive_and_think(
            np.array([4.0, -4.0, 3.0, 5.0], dtype=np.float32), max_ticks=2,
            confidence=0.9, evidence_coverage=0.9, uncertainty=0.1,
            risk=0.1, contradiction=0.1, evidence_verified=True,
        )
        self.assertTrue(result["used_imagination"])
        self.assertEqual(result["imagination"]["branches"], 3)
        self.assertEqual(result["imagination"]["horizon"], 3)
        self.assertTrue(np.isfinite(result["proposal"]).all())

    def test_explicit_evidence_can_approve_proposal(self):
        brain = PLCAOmegaBrain(d_in=4, d_model=8, n_heads=2, d_out=3)
        x = np.array([1.0, -1.0, 0.5, 2.0], dtype=np.float32)
        result = brain.perceive_and_think(x, confidence=0.9, evidence_coverage=0.9,
                                          uncertainty=0.1, risk=0.1, contradiction=0.1,
                                          evidence_verified=True)
        self.assertTrue(result["approved"])
        self.assertIsNotNone(result["proposal"])

    def test_measured_runtime_cost_drives_energy_not_operation_guess(self):
        brain = PLCAOmegaBrain(d_in=4, d_model=8, n_heads=2, d_out=3, seed=6)
        result = brain.perceive_and_think(
            np.array([4.0, -3.0, 2.0, 5.0], dtype=np.float32),
            measured_compute_cost=0.25, max_ticks=1,
        )
        self.assertEqual(result["energy_control"], 0.75)

    def test_scheduler_is_explicit_and_sleep_does_not_claim_automatic_recharge(self):
        brain = PLCAOmegaBrain(d_in=4, d_model=8, n_heads=2, d_out=3)
        blocked = brain.scheduler_tick(scheduler_granted=False)
        self.assertFalse(blocked["sleep_executed"])
        brain.homeostasis.energy = 0.1
        result = brain.scheduler_tick(scheduler_granted=True, rest_credit=0.0)
        self.assertTrue(result["sleep_executed"])
        self.assertEqual(result["energy"], 0.1)

    def test_reflex_hit_charges_measured_cost_even_when_brake_approves(self):
        brain = PLCAOmegaBrain(d_in=4, d_model=8, n_heads=2, d_out=3, seed=19)
        x = np.array([1.0, 2.0, -1.0, 0.5], dtype=np.float32)
        latent = np.arange(8, dtype=np.float32)
        for err in (0.01, 0.02):
            self.assertTrue(brain.record_verified_feedback(
                x, latent, prediction_error=err, feedback_verified=True,
            ))
        result = brain.perceive_and_think(
            x, confidence=0.9, evidence_coverage=0.9, uncertainty=0.1,
            risk=0.1, contradiction=0.1, evidence_verified=True,
            measured_compute_cost=0.2,
        )
        self.assertEqual(result["mode"], "SYSTEM_0_VERIFIED_REFLEX")
        self.assertAlmostEqual(brain.homeostasis.energy, 0.8)

    def test_reflex_feedback_requires_expected_latent_width(self):
        brain = PLCAOmegaBrain(d_in=4, d_model=8, n_heads=2, d_out=3)
        with self.assertRaises(ValueError):
            brain.record_verified_feedback(
                np.ones(4), np.ones(3), prediction_error=0.0, feedback_verified=True,
            )

    def test_reset_session_clears_user_state_but_preserves_learned_parameters(self):
        brain = PLCAOmegaBrain(d_in=4, d_model=8, n_heads=2, d_out=3, seed=21)
        x = np.array([1.0, -1.0, 0.5, 2.0], dtype=np.float32)
        latent = np.arange(8, dtype=np.float32)
        brain.z[:] = 1.0
        brain.p[:] = 0.5
        brain.self_model[:] = 0.3
        brain.last_proposal[:] = 0.2
        brain.fast_memory.matrix[:] = 0.5
        brain.episodic.write(latent, latent, salience=1.0)
        brain.other_minds.observe("actor-a", latent)
        for err in (0.01, 0.02):
            brain.record_verified_feedback(x, latent, prediction_error=err, feedback_verified=True)
        encoder_before = brain.encoder.copy()
        ep_before = brain.ep.weights.copy()
        brain.reset_session()
        np.testing.assert_array_equal(brain.z, 0.0)
        np.testing.assert_array_equal(brain.p, 0.0)
        np.testing.assert_array_equal(brain.self_model, 0.0)
        np.testing.assert_array_equal(brain.fast_memory.matrix, 0.0)
        self.assertEqual(brain.episodic.count, 0)
        self.assertIsNone(brain.reflex.lookup(x))
        self.assertEqual(brain.other_minds.snapshot("actor-a")["observations"], 0)
        self.assertEqual(brain.homeostasis.energy, 1.0)
        np.testing.assert_array_equal(brain.encoder, encoder_before)
        np.testing.assert_array_equal(brain.ep.weights, ep_before)

    def test_sleep_reduces_conflict_without_recharging_energy_or_repeating_forever(self):
        brain = PLCAOmegaBrain(d_in=4, d_model=8, n_heads=2, d_out=3)
        brain.homeostasis.energy = 0.8
        brain.homeostasis.conflict = 0.9
        before_energy = brain.homeostasis.energy
        first = brain.scheduler_tick(scheduler_granted=True)
        self.assertTrue(first["sleep_executed"])
        self.assertEqual(first["energy"], before_energy)
        self.assertAlmostEqual(first["conflict"], 0.45)
        second = brain.scheduler_tick(scheduler_granted=True)
        self.assertFalse(second["sleep_executed"])

    def test_scheduler_rejects_truthy_string_grant(self):
        brain = PLCAOmegaBrain(d_in=4, d_model=8, n_heads=2, d_out=3)
        result = brain.scheduler_tick(scheduler_granted="false")
        self.assertFalse(result["sleep_executed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
