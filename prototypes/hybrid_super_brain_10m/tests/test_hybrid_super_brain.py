from __future__ import annotations
from fractions import Fraction
import unittest
import torch

from model import HybridConfig, HybridSuperBrain10M, five_symbol_ste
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
