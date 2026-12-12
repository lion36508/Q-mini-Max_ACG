import unittest

import torch

from byte_patcher import EntropyBytePatcher
from hamiltonian_thought import ContactHamiltonianThought
from orthogonal_plasticity import OrthogonalFastWeights
from quant_5sym import five_symbol_quantize, pack_base5, unpack_base5
from sece_omega import SECEOmegaCore
from wave_field import DampedSpectralWaveField


class FiveSymbolTests(unittest.TestCase):
    def test_quantizer_emits_five_symbols_and_ste_gradient(self):
        weight = torch.randn(4, 16, requires_grad=True)
        result = five_symbol_quantize(weight, group_size=16)
        self.assertEqual(result.weight.shape, weight.shape)
        self.assertTrue(set(result.codes.unique().tolist()).issubset({0, 1, 2, 3, 4}))
        result.weight.sum().backward()
        self.assertIsNotNone(weight.grad)
        self.assertTrue(torch.isfinite(weight.grad).all())

    def test_base5_bitstream_roundtrip(self):
        generator = torch.Generator().manual_seed(73)
        for count in (0, 1, 10, 11, 12, 21, 22, 127, 1000):
            symbols = torch.randint(0, 5, (count,), generator=generator).tolist()
            packed = pack_base5(symbols)
            self.assertEqual(unpack_base5(packed, count), tuple(symbols))


class BytePatcherTests(unittest.TestCase):
    def test_utf8_bytes_are_accepted_and_patch_ids_are_monotonic(self):
        payload = "Hi नमস্কাৰ বাংলা".encode("utf-8")
        ids = torch.tensor(list(payload), dtype=torch.uint8).unsqueeze(0)
        patcher = EntropyBytePatcher(16, window=8, entropy_threshold=2.0)
        output = patcher(ids)
        self.assertEqual(output.features.shape, (1, len(payload), 16))
        self.assertTrue(output.patch_starts[0, 0])
        self.assertTrue(torch.all(output.patch_ids[:, 1:] >= output.patch_ids[:, :-1]))
        self.assertTrue(torch.isfinite(output.local_entropy).all())

    def test_patcher_is_causal(self):
        torch.manual_seed(1)
        patcher = EntropyBytePatcher(16, window=8).eval()
        left = torch.tensor([[65, 66, 67, 68, 69, 70, 71, 72, 73]], dtype=torch.long)
        right = left.clone()
        right[:, 6:] = torch.tensor([200, 201, 202])
        a, b = patcher(left), patcher(right)
        self.assertTrue(torch.allclose(a.features[:, :6], b.features[:, :6], atol=1e-6))
        self.assertTrue(torch.equal(a.patch_starts[:, :6], b.patch_starts[:, :6]))


class SpectralWaveTests(unittest.TestCase):
    def test_spectral_mixing_is_causal(self):
        torch.manual_seed(2)
        layer = DampedSpectralWaveField(8, kernel_size=8, group_size=8).eval()
        x = torch.randn(1, 12, 8)
        changed = x.clone()
        changed[:, 8:] += 5.0
        a, b = layer(x), layer(changed)
        self.assertTrue(torch.allclose(a[:, :8], b[:, :8], atol=1e-5, rtol=1e-5))

    def test_chunked_stream_matches_full_sequence(self):
        torch.manual_seed(3)
        layer = DampedSpectralWaveField(8, kernel_size=8, group_size=8).eval()
        x = torch.randn(2, 23, 8)
        full = layer(x)
        y1, state = layer.forward_chunk(x[:, :7])
        y2, state = layer.forward_chunk(x[:, 7:15], state)
        y3, state = layer.forward_chunk(x[:, 15:], state)
        streamed = torch.cat((y1, y2, y3), dim=1)
        self.assertTrue(torch.allclose(full, streamed, atol=2e-5, rtol=2e-5))
        self.assertEqual(state.shape, (2, 7, 8))


class HamiltonianTests(unittest.TestCase):
    def test_thought_is_finite_bounded_and_differentiable(self):
        torch.manual_seed(4)
        engine = ContactHamiltonianThought(8)
        target = torch.randn(3, 8, requires_grad=True)
        output = engine(target, max_steps=5, energy_threshold=1e-8)
        self.assertTrue(torch.all(output.steps_used <= 5))
        self.assertTrue(torch.all(output.steps_used >= 1))
        self.assertTrue(torch.isfinite(output.energy).all())
        output.q.sum().backward()
        self.assertIsNotNone(target.grad)

    def test_zero_energy_exits_without_updates(self):
        engine = ContactHamiltonianThought(4)
        target = torch.zeros(2, 4)
        output = engine(target, energy_threshold=1e-3)
        self.assertTrue(torch.equal(output.steps_used, torch.zeros(2, dtype=torch.int64)))
        self.assertTrue(output.converged.all())


class OrthogonalPlasticityTests(unittest.TestCase):
    def test_update_learns_and_preserves_protected_subspace(self):
        torch.manual_seed(5)
        memory = OrthogonalFastWeights(12, 5, max_batch=64, ridge=1e-4)
        basis_seed = torch.randn(12, 3)
        basis, _ = torch.linalg.qr(basis_seed, mode="reduced")
        memory.set_protected_basis(basis)
        old_core = memory.fast_weight @ memory.protected_basis
        keys = torch.randn(24, 12)
        targets = torch.randn(24, 5)
        report = memory.update(keys, targets)
        new_core = memory.fast_weight @ memory.protected_basis
        self.assertLess(report.protected_drift, 1e-5)
        self.assertTrue(torch.allclose(old_core, new_core, atol=1e-5, rtol=1e-5))
        self.assertLess(report.residual_after, report.residual_before)
        self.assertEqual(report.cholesky_info, 0)

    def test_batch_cap_is_enforced(self):
        memory = OrthogonalFastWeights(4, 4, max_batch=2)
        with self.assertRaises(ValueError):
            memory.update(torch.randn(3, 4), torch.randn(3, 4))


class IntegratedCoreTests(unittest.TestCase):
    def test_full_core_forward_and_live_memory_update(self):
        torch.manual_seed(6)
        model = SECEOmegaCore(d_model=8, patch_window=8, wave_kernel=8, group_size=8)
        ids = torch.tensor([list(b"Hello!")], dtype=torch.uint8)
        output = model(ids, max_think_steps=4)
        self.assertEqual(output.wave_features.shape, (1, 6, 8))
        self.assertTrue(torch.isfinite(output.thought.q).all())
        output.thought.q.square().mean().backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))
        model.zero_grad(set_to_none=True)
        report = model.learn_associations(torch.randn(4, 8), torch.randn(4, 8))
        self.assertEqual(report.samples, 4)
        model.reset_episode_memory()
        self.assertEqual(float(model.fast_memory.fast_weight.abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
