import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch optional dependency is not installed")
from sece.contracts import SECEState
from sece.core.wave_field import DualFormWaveField
from sece.perception.multimodal import MultimodalPerception
from sece.workspace.interoception import InteroceptionEngine
from sece.workspace.self_model import RecursiveSelfModel
from sece.workspace.somatic_bus import SomaticNeuromodulatoryBus
from sece.workspace.anw import AutonomousNeuralWorkspace
from sece.model import SECEOmegaEngine

class SECEModelCompletionTests(unittest.TestCase):
    def test_chunked_gemm_matches_scan_and_fft_across_chunk_boundary(self):
        torch.manual_seed(101)
        layer=DualFormWaveField(8,modes=3,chunk_size=7).eval()
        x=torch.randn(2,19,8)
        gemm,_=layer.forward_chunked_gemm(x)
        scan,_=layer.forward_recurrent(x)
        fft=layer.forward_fft(x)
        self.assertTrue(torch.allclose(gemm,scan,atol=3e-4,rtol=3e-4))
        self.assertTrue(torch.allclose(gemm,fft,atol=3e-4,rtol=3e-4))
    def test_chunked_gemm_supports_backward(self):
        layer=DualFormWaveField(8,modes=2,chunk_size=4)
        x=torch.randn(2,11,8,requires_grad=True)
        y=layer(x)
        y.square().mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertIsNotNone(layer.raw_decay.grad)
    def test_all_perception_branches_return_aligned_hidden_states(self):
        torch.manual_seed(102)
        encoder=MultimodalPerception(16,acoustic_features=12)
        base=torch.randn(2,5,16)
        glyph=torch.rand(2,5,1,16,16)
        acoustic=torch.randn(2,5,12)
        nodes=torch.tensor([[1,2,3],[2,3,4]])
        edges=torch.tensor([[[0,1],[1,2]],[[0,1],[1,2]]])
        labels=torch.randint(1,256,(2,3,4))
        result=encoder(base,glyph_pixels=glyph,acoustic_features=acoustic,
                       ast_node_types=nodes,ast_edge_index=edges,ast_label_byte_ids=labels)
        self.assertEqual(result.shape,(2,5,16))
        self.assertTrue(torch.isfinite(result).all())
    def test_interoception_and_self_model_emit_bounded_signals(self):
        engine=InteroceptionEngine()
        result=engine(torch.tensor([0.2,0.5]),torch.tensor([0.1,0.8]),torch.tensor([0.0,0.7]))
        self.assertTrue(torch.isfinite(result.free_energy).all())
        self.assertTrue((result.valence.abs()<=1).all())
        self_model=RecursiveSelfModel(16)
        out=self_model(torch.randn(2,16),None,result.prediction_error,result.integrity_error,
                       result.valence,result.risk,torch.tensor([1.0,2.0]),torch.tensor([1.0,0.0]))
        self.assertEqual(out.state.shape,(2,16))
        self.assertTrue(((out.confidence>=0)&(out.confidence<=1)).all())
        self.assertTrue(torch.isfinite(out.calibration_loss))
    def test_anw_probabilities_normalize_and_workspace_is_causal_state(self):
        anw=AutonomousNeuralWorkspace(16)
        proposals=torch.randn(2,4,16)
        out=anw(proposals,None,torch.rand(2),torch.rand(2),torch.rand(2))
        total=out.continue_probability+out.answer_probability+out.abstain_probability
        self.assertTrue(torch.allclose(total,torch.ones_like(total),atol=1e-6))
        self.assertEqual(out.workspace.shape,(2,16))
    def test_somatic_bus_neutral_and_dynamic_modes(self):
        bus=SomaticNeuromodulatoryBus()
        v=torch.tensor([0.0,0.5]);c=torch.tensor([0.1,0.9]);r=torch.tensor([0.0,1.0]);i=torch.tensor([0.0,0.8])
        neutral=bus(v,c,r,i,neutral=True)
        self.assertTrue(torch.allclose(neutral.plasticity_gain,torch.ones_like(v)))
        active=bus(v,c,r,i)
        self.assertTrue(((active.think_steps>=1)&(active.think_steps<=8)).all())
        self.assertTrue((active.plasticity_gain>0).all())
    def test_integrated_multimodal_model_and_somatic_state_roundtrip(self):
        torch.manual_seed(103)
        model=SECEOmegaEngine(d_model=16,layers=3,modes=2,attractor_banks=4,attractors_per_bank=4,acoustic_features=12)
        model.set_somatic_mode(True)
        ids=torch.randint(0,256,(2,9))
        glyph=torch.rand(2,9,1,16,16)
        audio=torch.randn(2,9,12)
        nodes=torch.tensor([[1,2,3],[4,5,6]])
        edges=torch.tensor([[[0,1],[1,2]],[[0,1],[1,2]]])
        out=model(ids,glyph_pixels=glyph,acoustic_features=audio,ast_node_types=nodes,ast_edge_index=edges)
        self.assertEqual(out.logits.shape,(2,9,256))
        self.assertEqual(out.mtp_logits[0].shape,(2,9,256))
        self.assertEqual(out.state.workspace.step,1)
        self.assertIn("cortisol",out.state.workspace.neuromodulators)
        clone=out.state.clone()
        self.assertTrue(torch.equal(clone.workspace.self_state,out.state.workspace.self_state))
        self.assertEqual(out.anw.workspace.shape,(2,16))
    def test_session_specific_protected_basis_and_write_shield(self):
        model=SECEOmegaEngine(d_model=8,layers=2,modes=2,attractor_banks=4,attractors_per_bank=4)
        a,b=SECEState(),SECEState()
        basis,_=torch.linalg.qr(torch.randn(8,2),mode="reduced")
        model.set_protected_core(basis,a)
        self.assertIsNone(b.workspace.protected_basis)
        a.workspace.neuromodulators["freeze_writes"]=torch.tensor([True])
        with self.assertRaises(RuntimeError):
            model.learn_associations(torch.randn(3,8),torch.randn(3,8),a)

if __name__=="__main__": unittest.main()
