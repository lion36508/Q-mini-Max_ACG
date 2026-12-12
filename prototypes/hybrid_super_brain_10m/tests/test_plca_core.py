from __future__ import annotations

import unittest

import torch

from plca_core import (
    boltzmann_branch_weights,
    damped_verlet_step,
    delta_memory_update,
    event_gate,
)


class TestPLCACore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_event_gate_scales_with_energy_and_surprise(self):
        error = torch.tensor([0.10, 0.10, 0.10])
        energy = torch.tensor([1.0, 0.0, 1.0])
        surprise = torch.tensor([0.0, 0.0, 1.0])
        active, threshold = event_gate(
            error, energy, surprise, base_threshold=0.05,
            energy_sensitivity=1.0, surprise_sensitivity=1.0,
        )
        self.assertTrue(threshold[1] > threshold[0])
        self.assertTrue(threshold[2] < threshold[0])
        self.assertFalse(bool(active[0]))
        self.assertFalse(bool(active[1]))
        self.assertTrue(bool(active[2]))

    def test_zero_prediction_error_skips_downstream_event(self):
        active, threshold = event_gate(
            torch.zeros(4), torch.ones(4), torch.zeros(4), base_threshold=0.01
        )
        self.assertFalse(active.any())
        self.assertTrue((threshold > 0).all())

    def test_delta_rule_exactly_corrects_the_written_key(self):
        torch.manual_seed(1201)
        memory = torch.randn(2, 3, 8, 8, dtype=torch.float64)
        key = torch.randn(2, 3, 8, dtype=torch.float64)
        value = torch.randn(2, 3, 8, dtype=torch.float64)
        updated = delta_memory_update(memory, key, value, 1.0)
        normalized = torch.nn.functional.normalize(key, dim=-1)
        recalled = torch.matmul(updated, normalized.unsqueeze(-1)).squeeze(-1)
        self.assertTrue(torch.allclose(recalled, value, atol=1e-10, rtol=1e-10))

    def test_delta_rule_preserves_queries_orthogonal_to_written_key(self):
        torch.manual_seed(1202)
        memory = torch.randn(2, 2, 12, 12, dtype=torch.float64)
        key = torch.randn(2, 2, 12, dtype=torch.float64)
        raw_query = torch.randn_like(key)
        normalized = torch.nn.functional.normalize(key, dim=-1)
        query = raw_query - (raw_query * normalized).sum(dim=-1, keepdim=True) * normalized
        query = torch.nn.functional.normalize(query, dim=-1)
        before = torch.matmul(memory, query.unsqueeze(-1)).squeeze(-1)
        updated = delta_memory_update(memory, key, torch.randn_like(key), 0.7)
        after = torch.matmul(updated, query.unsqueeze(-1)).squeeze(-1)
        self.assertTrue(torch.allclose(before, after, atol=1e-10, rtol=1e-10))

    def test_delta_write_strength_and_global_decay_are_separate(self):
        memory = torch.randn(2, 4, 4)
        key = torch.randn(2, 4)
        value = torch.randn(2, 4)
        no_write = delta_memory_update(memory, key, value, 0.0)
        self.assertTrue(torch.equal(no_write, memory))
        decayed = delta_memory_update(memory, key, value, 0.0, decay=0.2)
        self.assertTrue(torch.allclose(decayed, 0.8 * memory))

    def test_delta_memory_shape_is_constant_across_sequence_updates(self):
        torch.manual_seed(1203)
        memory = torch.zeros(1, 2, 16, 16)
        original_shape = memory.shape
        for _ in range(100):
            key = torch.randn(1, 2, 16)
            value = torch.randn(1, 2, 16)
            memory = delta_memory_update(memory, key, value, 0.1)
            self.assertEqual(memory.shape, original_shape)
        self.assertTrue(torch.isfinite(memory).all())

    def test_damped_verlet_remains_finite_and_loses_energy(self):
        z = torch.tensor([[1.0]], dtype=torch.float64)
        p = torch.tensor([[0.0]], dtype=torch.float64)
        grad = lambda position: position
        initial_energy = 0.5 * (z.square().sum() + p.square().sum())
        energies = []
        for _ in range(400):
            z, p = damped_verlet_step(
                z, p, grad, dt=0.05, damping=0.08
            )
            energies.append(0.5 * (z.square().sum() + p.square().sum()))
        self.assertTrue(torch.isfinite(z).all() and torch.isfinite(p).all())
        self.assertLess(float(energies[-1]), float(initial_energy))
        self.assertLess(max(float(item) for item in energies), 1.01 * float(initial_energy))

    def test_undamped_verlet_has_bounded_harmonic_energy_error(self):
        z = torch.tensor([[1.0]], dtype=torch.float64)
        p = torch.tensor([[0.0]], dtype=torch.float64)
        grad = lambda position: position
        initial_energy = 0.5 * (z.square().sum() + p.square().sum())
        energies = []
        for _ in range(1000):
            z, p = damped_verlet_step(
                z, p, grad, dt=0.05, damping=0.0
            )
            energies.append(0.5 * (z.square().sum() + p.square().sum()))
        self.assertTrue(torch.isfinite(z).all() and torch.isfinite(p).all())
        max_relative_error = max(
            abs(float(item - initial_energy)) / float(initial_energy)
            for item in energies
        )
        self.assertLess(max_relative_error, 0.01)

    def test_damped_verlet_is_differentiable_through_state(self):
        z = torch.tensor([[0.5, -0.2]], requires_grad=True)
        p = torch.tensor([[0.1, 0.3]], requires_grad=True)
        z_next, p_next = damped_verlet_step(
            z, p, lambda position: position, dt=0.1, damping=0.2
        )
        (z_next.square().mean() + p_next.square().mean()).backward()
        self.assertIsNotNone(z.grad)
        self.assertIsNotNone(p.grad)
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_boltzmann_weights_favor_lower_action(self):
        actions = torch.tensor([[0.0, 1.0, 3.0], [2.0, 0.0, 1.0]])
        weights = boltzmann_branch_weights(actions, inverse_temperature=2.0)
        self.assertTrue(torch.allclose(weights.sum(dim=-1), torch.ones(2)))
        self.assertGreater(float(weights[0, 0]), float(weights[0, 1]))
        self.assertGreater(float(weights[0, 1]), float(weights[0, 2]))
        uniform = boltzmann_branch_weights(actions, inverse_temperature=0.0)
        self.assertTrue(torch.allclose(uniform, torch.full_like(uniform, 1.0 / 3.0)))

    def test_invalid_shapes_and_parameters_fail_closed(self):
        memory = torch.zeros(2, 4, 4)
        with self.assertRaisesRegex(ValueError, "key shape"):
            delta_memory_update(memory, torch.zeros(2, 3), torch.zeros(2, 4), 0.5)
        with self.assertRaisesRegex(ValueError, "write_strength"):
            delta_memory_update(memory, torch.ones(2, 4), torch.zeros(2, 4), 1.5)
        with self.assertRaisesRegex(ValueError, "decay"):
            delta_memory_update(memory, torch.ones(2, 4), torch.zeros(2, 4), 0.5, decay=1.0)
        with self.assertRaisesRegex(ValueError, "dt"):
            damped_verlet_step(torch.ones(1, 2), torch.zeros(1, 2), lambda x: x, dt=0.0, damping=0.1)
        with self.assertRaisesRegex(ValueError, "damping"):
            damped_verlet_step(torch.ones(1, 2), torch.zeros(1, 2), lambda x: x, dt=0.1, damping=-0.1)
        with self.assertRaisesRegex(ValueError, "inverse_temperature"):
            boltzmann_branch_weights(torch.ones(1, 3), inverse_temperature=-1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
