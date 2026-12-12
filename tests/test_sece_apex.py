import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch optional dependency is not installed")
from fractions import Fraction
from sece.contracts import SECEState
from sece.silicon.quant_5sym import branchless_five_symbol_quantize,decode_codes,CODEBOOK
from sece.silicon.packer_base5 import pack_codes,unpack_codes
from sece.silicon.lut_kernel import quantize_activations,lut_linear
from sece.perception.byte_patcher import pack_four_bytes,unpack_four_bytes
from sece.perception.structural_ast import parse_python_ast
from sece.core.wave_field import DualFormWaveField
from sece.core.clifford_mix import clifford_product
from sece.core.plasticity import ChunkedOrthogonalPlasticity
from sece.reasoning.sheaf_energy import AnchoredSheafEnergy
from sece.reasoning.hamiltonian import RoutedHamiltonianAttractors
from sece.reasoning.exact_alu import exact_alu
from sece.reasoning.law_discovery import discover_polynomial_rule,verify_rule
from sece.workspace.homeostasis import ou_time_jump
from sece.workspace.hawkes_memory import MemoryEvent,PowerLawHawkesMemory
from sece.workspace.efe_guard import select_safe_action
from sece.workspace.tom_friend import update_hypothesis_beliefs
from sece.workspace.sleep_replay import ReplayBuffer,guarded_consolidation
from sece.model import SECEOmegaEngine

class SECEApexTests(unittest.TestCase):
    def test_branchless_quantizer_matches_nearest_codebook(self):
        torch.manual_seed(1); w=torch.randn(4,16,requires_grad=True)
        q=branchless_five_symbol_quantize(w,group_size=8)
        grouped=w.reshape(-1,8).float(); s=(grouped.square().mean(-1,keepdim=True)+1e-8).sqrt()
        z=grouped/s; book=torch.tensor(CODEBOOK)
        ref=(book[(z[...,None]-book).abs().argmin(-1)]*s).reshape_as(w)
        self.assertTrue(torch.allclose(q.weight,ref,atol=1e-6))
        q.weight.sum().backward()
    def test_base5_bitstream_roundtrip_and_packing(self):
        for n in (0,1,10,11,12,22,37,100):
            codes=[(i*3)%5 for i in range(n)]
            packed=pack_codes(codes)
            self.assertEqual(unpack_codes(packed),tuple(codes))
        self.assertLess(len(pack_codes([0]*22)),len(pack_codes([0]*11))*2)
    def test_lut_dot_matches_dequantized_integer_reference(self):
        torch.manual_seed(2); w=torch.randn(3,16); x=torch.randn(2,16)
        q=branchless_five_symbol_quantize(w,group_size=8)
        xi,xs=quantize_activations(x)
        y=lut_linear(xi,q.codes,q.scales,xs,group_size=8)
        expected=(xi.float()*xs[:,None])@decode_codes(q.codes,q.scales,8).t()
        self.assertTrue(torch.allclose(y,expected,atol=1e-4,rtol=1e-5))
    def test_four_byte_patcher_is_lossless(self):
        x=torch.tensor([[0,1,127,128,255],[34,65,66,67,68]],dtype=torch.uint8)
        self.assertTrue(torch.equal(unpack_four_bytes(pack_four_bytes(x)),x))
    def test_structural_ast_parses_without_execution(self):
        graph=parse_python_ast("def f(x):\n return x + 1\n")
        self.assertIn("FunctionDef",graph.node_types)
        with self.assertRaises(ValueError): parse_python_ast("x=1",max_nodes=1)
    def test_wave_fft_equals_recurrent_scan(self):
        torch.manual_seed(3); m=DualFormWaveField(8,modes=3).eval(); x=torch.randn(2,31,8)
        fft=m.forward_fft(x); scan,state=m.forward_recurrent(x)
        self.assertTrue(torch.allclose(fft,scan,atol=2e-4,rtol=2e-4))
        self.assertEqual(tuple(state.real.shape),(2,3,8))
    def test_clifford_identity_and_gradient(self):
        a=torch.randn(2,8,requires_grad=True); ident=torch.zeros(8); ident[0]=1
        out=clifford_product(a,ident)
        self.assertTrue(torch.allclose(out,a))
        out.sum().backward(); self.assertIsNotNone(a.grad)
    def test_plasticity_preserves_protected_span(self):
        torch.manual_seed(4); m=ChunkedOrthogonalPlasticity(12,5,max_chunk=32)
        u,_=torch.linalg.qr(torch.randn(12,3),mode="reduced");m.set_protected_basis(u)
        before=m.fast_weight@u
        r=m.update(torch.randn(20,12),torch.randn(20,5))
        self.assertLess(r.protected_drift,1e-5)
        self.assertTrue(torch.allclose(before,m.fast_weight@u,atol=1e-5))
        self.assertLess(r.residual_after,r.residual_before)
    def test_sheaf_energy_detects_conflict(self):
        eye=torch.eye(3).unsqueeze(0); sheaf=AnchoredSheafEnergy(torch.tensor([0]),torch.tensor([1]),eye,eye)
        good=torch.ones(2,2,3);self.assertTrue(sheaf(good).consistent.all())
        bad=good.clone();bad[:,1,0]+=1
        self.assertFalse(sheaf(bad).consistent.any())
    def test_hamiltonian_is_bounded(self):
        m=RoutedHamiltonianAttractors(8,banks=4,slots_per_bank=4,top_k_banks=2)
        r=m(torch.randn(3,8),steps=3)
        self.assertTrue(torch.isfinite(r.state).all())
        self.assertTrue((r.steps_used<=3).all())
        self.assertEqual(r.selected_banks.shape,(3,2))
    def test_exact_alu_and_polynomial_rule(self):
        self.assertEqual(exact_alu("div",1,3),Fraction(1,3))
        self.assertEqual(exact_alu("mod",17,5),Fraction(2,1))
        rule=discover_polynomial_rule([0,1,4,9,16],max_degree=2)
        self.assertIsNotNone(rule);self.assertEqual(rule.predict(5),Fraction(25))
        constant=discover_polynomial_rule([7,7,7],max_degree=2)
        self.assertEqual(constant.degree,0)
        self.assertTrue(verify_rule(rule,[0,1,4,9,16]))
    def test_homeostasis_hawkes_and_safe_planner(self):
        x=torch.tensor([1.0]);self.assertAlmostEqual(float(ou_time_jump(x,1.0,theta=1.0)),0.367879,places=5)
        mem=PowerLawHawkesMemory(capacity=4)
        mem.add(MemoryEvent(1.0,1.0,(1.0,0.0),"test"))
        self.assertEqual(mem.retrieve(torch.tensor([1.0,0.0]),2.0)[0][0].source,"test")
        choice=select_safe_action({"a":2.0,"b":4.0},{"a":0.1,"b":0.9},{"a":0.0,"b":0.0},{"a","b"},risk_limit=0.2)
        self.assertEqual(choice.action,"a")
        belief=update_hypothesis_beliefs({"yes":0.5,"no":0.5},{"yes":-5.0,"no":0.0})
        self.assertGreater(belief["no"],belief["yes"])
    def test_replay_integrity_and_rollback(self):
        buf=ReplayBuffer(2);buf.add(b"abc","unit",1.0);self.assertTrue(buf.verify(buf.records[0]))
        model=torch.nn.Linear(2,1); before={k:v.clone() for k,v in model.state_dict().items()}
        result=guarded_consolidation(model,lambda m: m.weight.data.add_(100),lambda m: float(m.weight.square().mean()))
        self.assertFalse(result.accepted)
        for k,v in before.items(): self.assertTrue(torch.equal(model.state_dict()[k],v))
    def test_integrated_model_and_stream_state(self):
        torch.manual_seed(7)
        m=SECEOmegaEngine(d_model=8,layers=2,modes=2,attractor_banks=4,attractors_per_bank=4)
        ids=torch.randint(0,256,(2,17))
        y=m(ids)
        self.assertEqual(tuple(y.logits.shape),(2,17,256))
        self.assertEqual(len(y.mtp_logits),4)
        s=SECEState()
        a=m(ids[:,:7],s,streaming=True)
        b=m(ids[:,7:],a.state,streaming=True)
        self.assertEqual(b.state.workspace.step,2)
        self.assertEqual(b.state.workspace.wave_real.shape[1],2)

if __name__=="__main__": unittest.main()
