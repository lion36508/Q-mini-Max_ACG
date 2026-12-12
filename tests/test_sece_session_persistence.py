import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch optional dependency is not installed")
from sece.contracts import SECEState
from sece.model import SECEOmegaEngine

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
        self.assertEqual(saved["format_version"],1)
        self.assertEqual(saved["workspace"]["fast_weights"].device.type,"cpu")
        restored=SECEState.from_state_dict(saved)
        self.assertEqual(restored.session_id,"session-A")
        self.assertEqual(restored.workspace.step,state.workspace.step)
        self.assertTrue(torch.equal(restored.workspace.fast_weights,state.workspace.fast_weights))
        hits=model.retrieve_exact(key,restored,current_time=13.0)
        self.assertEqual(hits[0][0],expected)
        events=restored.workspace.hawkes_memory.retrieve(key,13.0,top_k=1)
        self.assertEqual(events[0][0].source,"user")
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
