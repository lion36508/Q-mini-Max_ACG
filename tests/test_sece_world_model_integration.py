import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch optional dependency is not installed")
from sece.contracts import SECEState
from sece.model import SECEOmegaEngine

class SECEWorldModelIntegrationTests(unittest.TestCase):
    def make_model(self):
        return SECEOmegaEngine(d_model=8,layers=2,modes=2,attractor_banks=4,attractors_per_bank=4)
    def test_world_prediction_is_optional_and_exposes_trainable_loss(self):
        model=self.make_model()
        output=model(torch.randint(0,256,(2,7)),world_action=torch.randn(2,8),
                     next_observation_target=torch.randn(2,8))
        self.assertIsNotNone(output.world_prediction)
        self.assertEqual(output.world_prediction["prediction"].shape,(2,8))
        self.assertTrue(torch.isfinite(output.world_prediction["loss"]))
        output.world_prediction["loss"].backward()
        self.assertIsNotNone(model.world_model.transition[0].weight.grad)
    def test_world_action_requires_target_and_target_requires_action(self):
        model=self.make_model()
        ids=torch.randint(0,256,(1,5))
        with self.assertRaises(ValueError): model(ids,world_action=torch.randn(1,8))
        with self.assertRaises(ValueError): model(ids,next_observation_target=torch.randn(1,8))
    def test_counterfactual_prediction_uses_caller_interventions(self):
        model=self.make_model()
        predicted=model.predict_counterfactual(torch.randn(2,8),torch.randn(2,3,8))
        self.assertEqual(predicted.shape,(2,3,8))
        self.assertTrue(torch.isfinite(predicted).all())
    def test_world_target_encoder_changes_only_on_explicit_ema_update(self):
        model=self.make_model()
        before=[p.detach().clone() for p in model.world_model.target_encoder.parameters()]
        with torch.no_grad():
            for p in model.world_model.encoder.parameters(): p.add_(0.1)
        model.update_world_target(momentum=0.0)
        for old,new in zip(before,model.world_model.target_encoder.parameters()):
            self.assertFalse(torch.equal(old,new))
    def test_social_beliefs_are_evidence_weighted(self):
        model=self.make_model()
        state=SECEState()
        posterior=model.update_social_beliefs(state,
            {"hypothesis_a":0.0,"hypothesis_b":1.0},
            prior={"hypothesis_a":0.5,"hypothesis_b":0.5})
        self.assertAlmostEqual(sum(posterior.values()),1.0,places=6)
        self.assertGreater(posterior["hypothesis_b"],posterior["hypothesis_a"])
        with self.assertRaises(ValueError):
            model.update_social_beliefs(state,{"one":0.0},prior={"two":1.0})
    def test_hawkes_salience_boost_and_exact_vault_context_path(self):
        model=self.make_model()
        state=SECEState()
        key=torch.ones(8)
        model.remember_exact(b"Important exact memory",key,state,timestamp=10.0,confidence=1.0)
        model.landmark_projection.weight.data.copy_(torch.eye(8))
        context=model._read_landmark_context(key.unsqueeze(0),state,10.0)
        self.assertEqual(context.shape,(1,8))
        self.assertGreater(float(context.norm()),0.0)
        hits=model.retrieve_exact(key,state,current_time=10.0,top_k=8)
        self.assertEqual(hits[0][0],b"Important exact memory")
    def test_timestamp_order_validation_is_transactional(self):
        model=self.make_model()
        state=SECEState()
        key=torch.randn(8)
        model.remember_exact(b"first",key,state,timestamp=5.0)
        count=len(state.workspace.landmark_vault)
        with self.assertRaises(ValueError):
            model.remember_exact(b"out of order",key,state,timestamp=4.0)
        self.assertEqual(len(state.workspace.landmark_vault),count)

if __name__=="__main__": unittest.main()
