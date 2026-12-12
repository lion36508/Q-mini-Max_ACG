import tempfile
import unittest
from pathlib import Path
try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch optional dependency is not installed")
from sece.contracts import SECEState
from sece.model import SECEOmegaEngine
from sece.workspace.sleep_replay import ReplayBuffer,ReplayRecord
from sece.workspace.session_io import load_session_state,save_session_state

class SECESleepReplayIntegrationTests(unittest.TestCase):
    def make_model(self):
        return SECEOmegaEngine(d_model=8,layers=2,modes=2,attractor_banks=4,attractors_per_bank=4)

    def test_replay_buffer_is_bounded_and_hash_verified(self):
        buffer=ReplayBuffer(capacity=2)
        buffer.add(b"one","test",1.0)
        buffer.add(b"two","test",2.0)
        buffer.add(b"three","test",3.0)
        self.assertEqual(len(buffer.records),2)
        self.assertEqual([r.payload for r in buffer.verified_records()],[b"two",b"three"])
        payload=buffer.state_dict()
        payload["records"][0]["payload"]=b"tampered"
        with self.assertRaisesRegex(ValueError,"checksum"):
            ReplayBuffer.from_state_dict(payload)

    def test_model_remembers_replay_and_persists_it_to_disk(self):
        model=self.make_model()
        state=SECEState(session_id="sleep-replay-session")
        first=model.remember_replay(b"compiler failed: missing comma","code-arena",state,
                                    timestamp=100.0,capacity=8)
        second=model.remember_replay(b"fixed comma; tests pass","code-arena",state,
                                     timestamp=101.0,capacity=8)
        self.assertNotEqual(first.sha256,second.sha256)
        self.assertEqual([r.payload for r in model.verified_replay_records(state)],
                         [b"compiler failed: missing comma",b"fixed comma; tests pass"])
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"session.pt"
            save_session_state(path,state)
            restored=load_session_state(path)
        self.assertEqual(restored.session_id,"sleep-replay-session")
        self.assertEqual([r.payload for r in restored.workspace.replay_buffer.verified_records()],
                         [b"compiler failed: missing comma",b"fixed comma; tests pass"])

    def test_replay_buffer_isolated_between_sessions(self):
        model=self.make_model()
        first,second=SECEState(),SECEState()
        model.remember_replay(b"private-A","user",first,timestamp=1.0)
        self.assertEqual(model.verified_replay_records(second),[])
        self.assertEqual(model.verified_replay_records(first)[0].payload,b"private-A")

    def test_episode_reset_preserves_or_clears_replay_by_policy(self):
        model=self.make_model()
        state=SECEState()
        model.remember_replay(b"keep","unit",state,timestamp=1.0)
        state.reset_episode(keep_episodic=True)
        self.assertEqual(len(model.verified_replay_records(state)),1)
        state.reset_episode(keep_episodic=False)
        self.assertIsNone(state.workspace.replay_buffer)
        self.assertEqual(model.verified_replay_records(state),[])

    def test_loader_rejects_invalid_replay_checksum(self):
        model=self.make_model()
        state=SECEState()
        model.remember_replay(b"authentic","unit",state,timestamp=1.0)
        payload=state.state_dict()
        payload["workspace"]["replay_buffer"]["records"][0]["payload"]=b"altered"
        with self.assertRaisesRegex(ValueError,"checksum"):
            SECEState.from_state_dict(payload)

    def test_v2_state_migrates_with_empty_replay_buffer_and_keeps_kv(self):
        payload=SECEState(session_id="v2-legacy").state_dict()
        payload["format_version"]=2
        payload["schema_version"]=2
        payload["workspace"].pop("replay_buffer")
        payload["workspace"]["attention_keys"]={"3":torch.ones(1,2,3,4)}
        payload["workspace"]["attention_values"]={"3":torch.ones(1,2,3,4)}
        restored=SECEState.from_state_dict(payload)
        self.assertEqual(restored.session_id,"v2-legacy")
        self.assertIsNone(restored.workspace.replay_buffer)
        self.assertEqual(restored.workspace.attention_keys["3"].shape,(1,2,3,4))

    def test_model_exposes_guarded_sleep_rollback_for_replay_updates(self):
        model=torch.nn.Linear(2,2,bias=False)
        before=model.weight.detach().clone()
        result=SECEOmegaEngine.guarded_sleep_consolidation(
            model,lambda m:m.weight.data.add_(3.0),
            lambda m:float(m.weight.square().sum()),max_degradation=0.0)
        self.assertFalse(result.accepted)
        self.assertTrue(torch.equal(before,model.weight))

    def test_invalid_replay_metadata_is_rejected(self):
        buffer=ReplayBuffer()
        with self.assertRaises(ValueError): buffer.add(b"bad","",1.0)
        with self.assertRaises(ValueError): buffer.add(b"bad","unit",float("nan"))
        with self.assertRaises(TypeError): buffer.add("not-bytes","unit",1.0)

if __name__=="__main__": unittest.main()
