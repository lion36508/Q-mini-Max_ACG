import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch optional dependency is not installed")
from sece.contracts import SECEState
from sece.perception.byte_patcher import EntropyWeightedBytePatcher
from sece.model import SECEOmegaEngine

class SECEGroundedMemoryTests(unittest.TestCase):
    def test_entropy_patcher_is_lossless_and_static_four_byte(self):
        ids=torch.tensor([[65,65,66,200,34]],dtype=torch.uint8)
        out=EntropyWeightedBytePatcher()(ids)
        self.assertEqual(out.patch_bytes.shape,(1,2,4))
        self.assertTrue(torch.equal(out.patch_bytes[0,0],ids[0,:4]))
        self.assertTrue(torch.equal(out.patch_bytes[0,1,:1],ids[0,4:]))
        self.assertTrue(out.valid_mask[0,1,0])
        self.assertFalse(out.valid_mask[0,1,1:].any())
        self.assertEqual(out.slot_weights.shape,(1,5))
        self.assertTrue(torch.isfinite(out.slot_weights).all())
        self.assertTrue((out.slot_weights>0).all())
    def test_exact_landmark_payload_roundtrip_and_forward_retrieval(self):
        model=SECEOmegaEngine(d_model=8,layers=2,modes=2,attractor_banks=4,attractors_per_bank=4)
        state=SECEState()
        key=torch.randn(8)
        payload="My name is Bikash; exact fact = 42".encode("utf-8")
        rid=model.remember_exact(payload,key,state,timestamp=10.0,confidence=0.99,source="conversation")
        self.assertEqual(rid,1)
        recalled=model.retrieve_exact(key,state,current_time=11.0,top_k=8)
        self.assertEqual(recalled[0][0],payload)
        output=model(torch.randint(0,256,(1,7)),state,current_time=11.0,elapsed_seconds=60.0)
        self.assertEqual(output.landmark_context.shape,(1,8))
        self.assertTrue(torch.isfinite(output.landmark_context).all())
        self.assertIsNotNone(state.workspace.hawkes_memory)
        clone=state.clone()
        self.assertEqual(model.retrieve_exact(key,clone,current_time=11.0)[0][0],payload)
    def test_episode_reset_can_keep_or_delete_exact_memory(self):
        model=SECEOmegaEngine(d_model=8,layers=2,modes=2,attractor_banks=4,attractors_per_bank=4)
        state=SECEState()
        model.remember_exact(b"remember me",torch.randn(8),state,timestamp=1.0)
        key=torch.randn(8)
        second=SECEState()
        model.remember_exact(b"remember me",key,second,timestamp=1.0)
        second.reset_episode(keep_episodic=True)
        self.assertEqual(model.retrieve_exact(key,second,current_time=1.0)[0][0],b"remember me")
        self.assertIsNotNone(second.workspace.landmark_vault)
        state.reset_episode(keep_episodic=False)
        self.assertIsNone(state.workspace.landmark_vault)
        self.assertIsNone(state.workspace.hawkes_memory)
    def test_elapsed_time_uses_analytical_homeostasis_state(self):
        model=SECEOmegaEngine(d_model=8,layers=2,modes=2,attractor_banks=4,attractors_per_bank=4)
        state=SECEState()
        model(torch.randint(0,256,(1,5)),state,elapsed_seconds=1.0)
        first=state.workspace.homeostasis.clone()
        model(torch.randint(0,256,(1,5)),state,elapsed_seconds=3600.0)
        self.assertEqual(state.workspace.homeostasis.shape,first.shape)
        self.assertTrue(torch.isfinite(state.workspace.homeostasis).all())
        self.assertIsNotNone(state.workspace.valence)

if __name__=="__main__": unittest.main()
