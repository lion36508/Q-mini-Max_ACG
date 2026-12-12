import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch optional dependency is not installed")
from sece.contracts import SECEState
from sece.core.emergency_attn import EmergencyAttention
from sece.model import SECEOmegaEngine

class SECEGQAStreamingCacheTests(unittest.TestCase):
    def test_streaming_chunks_match_full_causal_attention(self):
        torch.manual_seed(29)
        bridge=EmergencyAttention(128,heads=16,kv_heads=4,window=5).eval()
        x=torch.randn(2,19,128)
        full=bridge(x)
        pieces=[]
        state=None
        for start,end in ((0,3),(3,8),(8,13),(13,19)):
            part,state=bridge.forward_streaming(x[:,start:end],state)
            pieces.append(part)
            self.assertLessEqual(state.keys.shape[-2],4)
            self.assertEqual(state.keys.shape[1],4)
            self.assertEqual(state.values.shape,state.keys.shape)
        streamed=torch.cat(pieces,dim=1)
        self.assertTrue(torch.allclose(full,streamed,atol=1e-6,rtol=1e-6))
    def test_model_streaming_persists_gqa_cache_in_session_state(self):
        torch.manual_seed(30)
        model=SECEOmegaEngine(d_model=8,layers=2,modes=2,attractor_banks=4,
                              attractors_per_bank=4,emergency_layers=(2,),emergency_window=4).eval()
        model.set_emergency_attention_alpha(1.0)
        state=SECEState(session_id="kv-session")
        first=model(torch.randint(0,256,(1,5)),state,streaming=True)
        self.assertIn("1",state.workspace.attention_keys)
        self.assertIn("1",state.workspace.attention_values)
        keys=state.workspace.attention_keys["1"]
        self.assertEqual(keys.shape[:2],(1,2))
        self.assertLessEqual(keys.shape[-2],3)
        saved=state.state_dict()
        restored=SECEState.from_state_dict(saved)
        self.assertTrue(torch.equal(restored.workspace.attention_keys["1"],keys))
        second=model(torch.randint(0,256,(1,6)),restored,streaming=True)
        self.assertEqual(restored.workspace.step,2)
        self.assertLessEqual(restored.workspace.attention_keys["1"].shape[-2],3)
        self.assertTrue(torch.isfinite(second.logits).all())
    def test_session_cache_clone_and_episode_reset(self):
        model=SECEOmegaEngine(d_model=8,layers=2,modes=2,attractor_banks=4,
                              attractors_per_bank=4,emergency_layers=(2,),emergency_window=4).eval()
        model(torch.randint(0,256,(1,6)),SECEState(),streaming=True)
        state=SECEState()
        model(torch.randint(0,256,(1,6)),state,streaming=True)
        clone=state.clone()
        self.assertIn("1",clone.workspace.attention_keys)
        clone.workspace.attention_keys["1"].zero_()
        self.assertFalse(torch.equal(clone.workspace.attention_keys["1"],state.workspace.attention_keys["1"]))
        state.reset_episode(keep_episodic=True)
        self.assertEqual(state.workspace.attention_keys,{})
        self.assertEqual(state.workspace.attention_values,{})
    def test_disabled_bridge_clears_cache_on_detach_and_nonstreaming(self):
        model=SECEOmegaEngine(d_model=8,layers=2,modes=2,attractor_banks=4,
                              attractors_per_bank=4,emergency_layers=(2,),emergency_window=4).eval()
        model(torch.randint(0,256,(1,5)),SECEState(),streaming=True)
        state=SECEState()
        model(torch.randint(0,256,(1,5)),state,streaming=True)
        model.detach_emergency_attention()
        model(torch.randint(0,256,(1,5)),state,streaming=True)
        self.assertEqual(state.workspace.attention_keys,{})
        model(torch.randint(0,256,(1,5)),state,streaming=False)
        self.assertEqual(state.workspace.attention_values,{})

    def test_version_one_session_migrates_with_empty_attention_cache(self):
        legacy=SECEState(session_id="legacy").state_dict()
        legacy["format_version"]=1
        legacy["schema_version"]=1
        legacy["workspace"].pop("attention_keys")
        legacy["workspace"].pop("attention_values")
        legacy["workspace"].pop("replay_buffer")
        restored=SECEState.from_state_dict(legacy)
        self.assertEqual(restored.session_id,"legacy")
        self.assertEqual(restored.workspace.attention_keys,{})
        self.assertEqual(restored.workspace.attention_values,{})

if __name__=="__main__": unittest.main()
