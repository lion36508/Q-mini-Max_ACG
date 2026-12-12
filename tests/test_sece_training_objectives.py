import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch optional dependency is not installed")
from sece.training.objectives import build_mtp_targets,stage1_joint_loss,stage2_awaken_loss
from sece.model import SECEOmegaEngine

class SECETrainingObjectiveTests(unittest.TestCase):
    def test_mtp_targets_are_right_aligned_and_masked(self):
        stream=torch.arange(12).reshape(2,6)
        targets=build_mtp_targets(stream,sequence_length=2,horizons=4)
        self.assertEqual(len(targets),4)
        self.assertEqual(targets[0].shape,(2,2))
        self.assertTrue(torch.equal(targets[0][:,0],stream[:,1]))
        self.assertEqual(int(targets[0][0,-1]),-100)
        self.assertEqual(int(targets[3][0,-1]),-100)
    def test_stage1_joint_loss_has_finite_gradient(self):
        logits=torch.randn(2,5,256,requires_grad=True)
        targets=torch.randint(0,256,(2,5))
        heads=tuple(torch.randn(2,5,256,requires_grad=True) for _ in range(4))
        mtp=tuple(torch.randint(0,256,(2,5)) for _ in range(4))
        loss=stage1_joint_loss(logits,targets,heads,mtp)
        loss.total.backward()
        self.assertTrue(torch.isfinite(loss.total))
        self.assertEqual(len(loss.mtp),4)
        self.assertIsNotNone(logits.grad)
    def test_stage2_awaken_loss_rejects_nonfinite_sandbox_signal(self):
        with self.assertRaises(ValueError):
            stage2_awaken_loss(*(torch.tensor(float("nan")) for _ in range(5)))
    def test_stage2_awaken_loss_composes_weighted_terms(self):
        terms=[torch.tensor(x) for x in (1.0,2.0,3.0,4.0,5.0)]
        out=stage2_awaken_loss(*terms,world_weight=0.5,calibration_weight=0.2,
                               causal_weight=0.1,safety_weight=2.0)
        self.assertAlmostEqual(float(out.total),1+1+0.6+0.4+10)
    def test_macroblock_schedule_is_three_fast_one_fusion(self):
        model=SECEOmegaEngine(d_model=8,layers=8,modes=2,attractor_banks=4,attractors_per_bank=4)
        self.assertEqual([block.use_cognitive_fusion for block in model.blocks],
                         [False,False,False,True,False,False,False,True])
        self.assertEqual(len(model.attractors),8)

if __name__=="__main__": unittest.main()
