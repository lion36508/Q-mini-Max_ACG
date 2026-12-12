import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch optional dependency is not installed")
from sece.contracts import SECEState
from sece.core.homotopy import homotopy_alpha,distillation_kl
from sece.workspace.landmark_vault import SparseLandmarkVault
from sece.workspace.neuromodulators import NeuromodulatorController
from sece.model import SECEOmegaEngine

class SECEApexExtensionTests(unittest.TestCase):
    def test_landmark_vault_returns_exact_payload_and_delete(self):
        vault=SparseLandmarkVault(capacity=2)
        rid=vault.store(torch.tensor([1.0,0.0]),b"exact source payload",timestamp=1.0,source="test")
        got=vault.retrieve(torch.tensor([1.0,0.0]),top_k=1)
        self.assertEqual(got[0][0].payload,b"exact source payload")
        self.assertTrue(vault.verify(got[0][0]))
        self.assertTrue(vault.delete(rid));self.assertEqual(len(vault),0)
    def test_neuromodulator_outputs_are_bounded(self):
        ctrl=NeuromodulatorController(min_steps=1,max_steps=8)
        r=ctrl(torch.tensor([0.0,2.0]),torch.tensor([0.2,1.0]),torch.tensor([0.1,0.8]))
        self.assertTrue(((r.think_steps>=1)&(r.think_steps<=8)).all())
        self.assertTrue((r.plasticity_gain>=1).all())
    def test_homotopy_schedule_and_distillation(self):
        self.assertEqual(homotopy_alpha(0,100),1.0)
        self.assertEqual(homotopy_alpha(100,100),0.0)
        logits=torch.randn(2,3,7)
        self.assertAlmostEqual(float(distillation_kl(logits,logits)),0.0,places=6)
    def test_four_layer_model_runs_cognitive_macroblock(self):
        m=SECEOmegaEngine(d_model=8,layers=4,modes=2,attractor_banks=4,attractors_per_bank=4)
        out=m(torch.randint(0,256,(1,9)))
        self.assertEqual(out.logits.shape,(1,9,256))
        self.assertTrue(torch.isfinite(out.thought_energy).all())
    def test_fast_weights_are_session_isolated(self):
        m=SECEOmegaEngine(d_model=8,layers=2,modes=2,attractor_banks=4,attractors_per_bank=4)
        first,second=SECEState(),SECEState()
        m.learn_associations(torch.randn(6,8),torch.randn(6,8),first)
        self.assertIsNotNone(first.workspace.fast_weights)
        self.assertIsNone(second.workspace.fast_weights)
        cloned=first.clone()
        self.assertTrue(torch.equal(cloned.workspace.fast_weights,first.workspace.fast_weights))
        first.reset_episode(keep_fast_weights=False)
        self.assertIsNone(first.workspace.fast_weights)
        self.assertIsNone(second.workspace.fast_weights)

if __name__=="__main__": unittest.main()
