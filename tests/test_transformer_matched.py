import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch optional dependency is not installed")
from baselines.transformer_matched import MatchedTransformer35M,TransformerBaselineConfig

class MatchedTransformerBaselineTests(unittest.TestCase):
    def test_default_baseline_parameter_count_is_35m_matched(self):
        model=MatchedTransformer35M()
        self.assertEqual(model.parameter_count(),35_000_248)
        self.assertLess(abs(model.parameter_count()-35_000_000)/35_000_000,0.0001)
    def test_forward_shape_and_byte_contract(self):
        model=MatchedTransformer35M()
        logits=model(torch.randint(0,256,(2,17)))
        self.assertEqual(logits.shape,(2,17,256))
        self.assertTrue(torch.isfinite(logits).all())
    def test_future_tokens_do_not_change_prefix_logits(self):
        torch.manual_seed(77)
        model=MatchedTransformer35M().eval()
        original=torch.randint(0,256,(2,12))
        changed=original.clone()
        changed[:,8:]=torch.randint(0,256,(2,4))
        first=model(original)
        second=model(changed)
        self.assertTrue(torch.allclose(first[:,:8],second[:,:8],atol=1e-6,rtol=1e-6))
    def test_invalid_vocab_and_context_are_rejected(self):
        model=MatchedTransformer35M()
        with self.assertRaises(ValueError): model(torch.tensor([[0,256]]))
        with self.assertRaises(ValueError):
            model(torch.zeros((1,513),dtype=torch.long))
    def test_configuration_rejects_invalid_attention_head_count(self):
        with self.assertRaises(ValueError):
            MatchedTransformer35M(TransformerBaselineConfig(d_model=512,heads=7))

if __name__=="__main__": unittest.main()
