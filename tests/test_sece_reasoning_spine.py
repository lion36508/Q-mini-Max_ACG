import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch optional dependency is not installed")
from torch import nn
from sece.model import SECEOmegaEngine
from sece.workspace.somatic_bus import SomaticNeuromodulatoryBus

class SECEReasoningSpineTests(unittest.TestCase):
    def test_urgent_fear_increases_reasoning_step_budget(self):
        bus=SomaticNeuromodulatoryBus(min_steps=1,max_steps=8)
        low=bus(torch.tensor([0.0]),torch.tensor([0.0]),torch.tensor([0.0]),torch.tensor([0.0]))
        high=bus(torch.tensor([0.0]),torch.tensor([0.0]),torch.tensor([1.0]),torch.tensor([1.0]))
        self.assertGreater(int(high.think_steps.item()),int(low.think_steps.item()))
        neutral=bus(torch.tensor([0.0]),torch.tensor([0.0]),torch.tensor([1.0]),torch.tensor([1.0]),neutral=True)
        self.assertEqual(int(neutral.think_steps.item()),1)
    def test_extreme_integrity_threat_freezes_writes(self):
        bus=SomaticNeuromodulatoryBus(freeze_threshold=0.9)
        out=bus(torch.tensor([-1.0]),torch.tensor([0.0]),torch.tensor([10.0]),torch.tensor([10.0]))
        self.assertTrue(bool(out.freeze_writes.item()))
    def test_exact_alu_and_polynomial_law_are_exposed(self):
        self.assertEqual(SECEOmegaEngine.exact_arithmetic("div",1,3)+
                         SECEOmegaEngine.exact_arithmetic("div",1,6),1/2)
        rule=SECEOmegaEngine.discover_exact_rule([1,4,9,16],max_degree=3)
        self.assertIsNotNone(rule)
        self.assertEqual(rule.predict(4),25)
        self.assertTrue(SECEOmegaEngine.verify_exact_rule(rule,[1,4,9,16]))
    def test_safe_action_guard_never_returns_disallowed_or_over_limit_action(self):
        score=SECEOmegaEngine.select_safe_action(
            {"safe":1.0,"unsafe":10.0},{"safe":0.1,"unsafe":0.9},
            {"safe":0.1,"unsafe":0.0},{"safe"},risk_limit=0.25)
        self.assertEqual(score.action,"safe")
        self.assertIsNone(SECEOmegaEngine.select_safe_action(
            {"unsafe":10.0},{"unsafe":1.0},{"unsafe":0.0},{"unsafe"},risk_limit=0.25))
    def test_sleep_consolidation_rolls_back_anchor_regression(self):
        model=nn.Linear(2,2,bias=False)
        before=model.weight.detach().clone()
        result=SECEOmegaEngine.guarded_sleep_consolidation(
            model,lambda m:m.weight.data.add_(10.0),
            lambda m:float(m.weight.square().sum()),max_degradation=0.0)
        self.assertFalse(result.accepted)
        self.assertTrue(torch.equal(model.weight,before))

if __name__=="__main__": unittest.main()
