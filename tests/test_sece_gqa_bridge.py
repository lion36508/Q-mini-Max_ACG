import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch optional dependency is not installed")
from sece.core.emergency_attn import EmergencyAttention
from sece.model import SECEOmegaEngine

class SECEGroupedQueryBridgeTests(unittest.TestCase):
    def test_flagship_gqa_has_16_query_heads_and_4_kv_heads(self):
        bridge=EmergencyAttention(128,heads=16,kv_heads=4,window=256)
        x=torch.randn(2,13,128)
        q=bridge.q(x).view(2,13,16,8).transpose(1,2)
        k=bridge.k(x).view(2,13,4,8).transpose(1,2)
        v=bridge.v(x).view(2,13,4,8).transpose(1,2)
        self.assertEqual(q.shape,(2,16,13,8))
        self.assertEqual(k.shape,(2,4,13,8))
        self.assertEqual(v.shape,(2,4,13,8))
        result=bridge(x)
        self.assertEqual(result.shape,x.shape)
        self.assertTrue(torch.isfinite(result).all())
    def test_gqa_parameter_count_matches_ledger_formula_and_gate_is_not_a_parameter(self):
        d,heads,kv=2048,16,4
        bridge=EmergencyAttention(d,heads=heads,kv_heads=kv)
        expected=2*d*d+2*d*(d*kv//heads)
        actual=sum(p.numel() for p in bridge.parameters())
        self.assertEqual(actual,expected)
        self.assertNotIn("gate",dict(bridge.named_parameters()))
        self.assertIn("gate",dict(bridge.named_buffers()))
    def test_bridge_is_causal_and_homotopy_gate_is_bounded(self):
        torch.manual_seed(21)
        bridge=EmergencyAttention(128,heads=16,kv_heads=4,window=5).eval()
        original=torch.randn(2,12,128)
        changed=original.clone()
        changed[:,8:]=torch.randn_like(changed[:,8:])
        prefix_a=bridge(original)[:,:8]
        prefix_b=bridge(changed)[:,:8]
        self.assertTrue(torch.allclose(prefix_a,prefix_b,atol=1e-6,rtol=1e-6))
        bridge.set_gate(0.0)
        self.assertTrue(torch.equal(bridge(original),original))
        with self.assertRaises(ValueError): bridge.set_gate(1.2)
        with self.assertRaises(ValueError): bridge.set_gate(float("nan"))
    def test_streaming_chunks_match_full_sequence_and_cache_only_kv_heads(self):
        torch.manual_seed(31)
        bridge=EmergencyAttention(128,heads=16,kv_heads=4,window=5).eval()
        x=torch.randn(2,17,128)
        expected=bridge(x)
        state=None
        parts=[]
        for chunk in (x[:,:2],x[:,2:9],x[:,9:13],x[:,13:]):
            output,state=bridge.forward_streaming(chunk,state)
            parts.append(output)
            self.assertEqual(state.keys.shape[:2],(2,4))
            self.assertLessEqual(state.keys.shape[-2],4)
            self.assertEqual(state.values.shape,state.keys.shape)
        actual=torch.cat(parts,dim=1)
        self.assertTrue(torch.allclose(expected,actual,atol=1e-6,rtol=1e-6))

    def test_streaming_state_rejects_wrong_kv_head_count(self):
        bridge=EmergencyAttention(128,heads=16,kv_heads=4,window=5)
        x=torch.randn(1,2,128)
        wrong=type("Cache",(),{
            "keys":torch.zeros(1,16,2,8),
            "values":torch.zeros(1,16,2,8)
        })()
        with self.assertRaises(ValueError):
            bridge.forward_streaming(x,wrong)

    def test_engine_selects_gqa_heads_for_small_width_and_sets_alpha(self):
        model=SECEOmegaEngine(d_model=8,layers=6,modes=2,attractor_banks=4,attractors_per_bank=4)
        bridge=model.blocks[5].emergency_attention
        self.assertIsNotNone(bridge)
        self.assertEqual((bridge.heads,bridge.kv_heads),(8,2))
        self.assertEqual(model.set_emergency_attention_alpha(0.0),1)
        self.assertFalse(any(float(block.emergency_attention.gate)!=0 for block in model.blocks
                             if block.emergency_attention is not None))
        model.set_emergency_attention_alpha(1.0)
        output=model(torch.randint(0,256,(1,9)))
        self.assertTrue(torch.isfinite(output.logits).all())
        model.detach_emergency_attention()
        self.assertFalse(bridge.enabled)

if __name__=="__main__": unittest.main()
