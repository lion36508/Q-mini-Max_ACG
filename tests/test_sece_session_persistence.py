import tempfile
import unittest
from pathlib import Path
try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch optional dependency is not installed")
from sece.contracts import SECEState
from sece.model import SECEOmegaEngine
from sece.workspace.session_io import load_session_state,save_session_state

class SECESessionPersistenceTests(unittest.TestCase):
    def test_session_state_roundtrip_preserves_exact_memory_and_tensors(self):
        model=SECEOmegaEngine(d_model=8,layers=2,modes=2,attractor_banks=4,attractors_per_bank=4)
        state=SECEState(session_id="session-A")
        key=torch.randn(8)
        expected=b"Exact bytes: \x00\xff UTF-8 name Bikash"
        model.remember_exact(expected,key,state,timestamp=12.5,confidence=0.98,source="user")
        model.learn_associations(torch.randn(4,8),torch.randn(4,8),state)
        model(torch.randint(0,256,(1,7)),state,current_time=13.0,elapsed_seconds=120.0)
        saved=state.state_dict()
        self.assertEqual(saved["format_version"],3)
        self.assertEqual(saved["schema_version"],3)
        self.assertEqual(saved["workspace"]["fast_weights"].device.type,"cpu")
        restored=SECEState.from_state_dict(saved)
        self.assertEqual(restored.session_id,"session-A")
        self.assertEqual(restored.workspace.step,state.workspace.step)
        self.assertTrue(torch.equal(restored.workspace.fast_weights,state.workspace.fast_weights))
        hits=model.retrieve_exact(key,restored,current_time=13.0)
        self.assertEqual(hits[0][0],expected)
        events=restored.workspace.hawkes_memory.retrieve(key,13.0,top_k=1)
        self.assertEqual(events[0][0].source,"user")

    def test_atomic_checkpoint_preserves_gqa_stream_cache(self):
        model=SECEOmegaEngine(d_model=8,layers=2,modes=2,attractor_banks=4,
                              attractors_per_bank=4,emergency_layers=(2,),emergency_window=4).eval()
        model.set_emergency_attention_alpha(1.0)
        state=SECEState(session_id="stream-checkpoint")
        token_ids=torch.randint(0,256,(1,12))
        model(token_ids[:,:7],state,streaming=True)
        self.assertIn("1",state.workspace.attention_keys)
        uninterrupted=state.clone()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"session.pt"
            save_session_state(path,state)
            restored=load_session_state(path)
        self.assertEqual(restored.session_id,"stream-checkpoint")
        self.assertTrue(torch.equal(restored.workspace.attention_keys["1"],
                                    state.workspace.attention_keys["1"]))
        self.assertTrue(torch.equal(restored.workspace.attention_values["1"],
                                    state.workspace.attention_values["1"]))
        resumed_out=model(token_ids[:,7:],restored,streaming=True)
        uninterrupted_out=model(token_ids[:,7:],uninterrupted,streaming=True)
        self.assertTrue(torch.isfinite(resumed_out.logits).all())
        self.assertTrue(torch.allclose(resumed_out.logits,uninterrupted_out.logits,
                                       atol=1e-6,rtol=1e-6))

    def test_legacy_v1_state_migrates_without_stream_cache(self):
        legacy=SECEState(session_id="v1-legacy").state_dict()
        legacy["format_version"]=1
        legacy["schema_version"]=1
        legacy["workspace"].pop("attention_keys")
        legacy["workspace"].pop("attention_values")
        legacy["workspace"].pop("replay_buffer",None)
        restored=SECEState.from_state_dict(legacy)
        self.assertEqual(restored.session_id,"v1-legacy")
        self.assertEqual(restored.workspace.attention_keys,{})
        self.assertEqual(restored.workspace.attention_values,{})

    def test_state_dict_roundtrip_keeps_episode_memory_after_reset(self):
        state=SECEState(session_id="retained")
        model=SECEOmegaEngine(d_model=8,layers=2,modes=2,attractor_banks=4,attractors_per_bank=4)
        key=torch.randn(8)
        model.remember_exact(b"retain this",key,state,timestamp=1.0)
        state.workspace.fast_weights=torch.ones(8,8)
        state.reset_episode(keep_fast_weights=True,keep_episodic=True)
        restored=SECEState.from_state_dict(state.state_dict())
        self.assertIsNotNone(restored.workspace.landmark_vault)
        self.assertIsNotNone(restored.workspace.hawkes_memory)
        self.assertTrue(torch.equal(restored.workspace.fast_weights,torch.ones(8,8)))
    def test_state_loader_rejects_corrupted_landmark_hash(self):
        state=SECEState()
        model=SECEOmegaEngine(d_model=8,layers=2,modes=2,attractor_banks=4,attractors_per_bank=4)
        model.remember_exact(b"checksum me",torch.randn(8),state,timestamp=1.0)
        payload=state.state_dict()
        payload["workspace"]["landmark_vault"]["records"][0]["payload"]=b"tampered"
        with self.assertRaises(ValueError):
            SECEState.from_state_dict(payload)
    def test_state_loader_rejects_unknown_schema_fields(self):
        payload=SECEState().state_dict()
        payload["workspace"]["unexpected_future_field"]=123
        with self.assertRaises(ValueError):
            SECEState.from_state_dict(payload)
    def test_clone_preserves_device_and_is_independent(self):
        state=SECEState()
        state.workspace.fast_weights=torch.ones(3,3)
        cloned=state.clone()
        self.assertEqual(cloned.workspace.fast_weights.device,state.workspace.fast_weights.device)
        cloned.workspace.fast_weights[0,0]=9
        self.assertEqual(float(state.workspace.fast_weights[0,0]),1.0)

if __name__=="__main__": unittest.main()
