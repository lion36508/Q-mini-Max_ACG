import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch optional dependency is not installed")
from torch import nn
import torch.nn.functional as F
from sece.model import SECEOmegaEngine
from sece.silicon.quant_5sym import (
    FiveSymbolLinear,annealed_five_symbol_quantize,
    branchless_five_symbol_quantize,convert_to_five_symbol_linears,decode_codes,
)
from sece.silicon.lut_kernel import quantize_activations

class SECEFiveSymbolLinearTests(unittest.TestCase):
    def test_soft_to_hard_schedule_starts_float_and_ends_codebook(self):
        torch.manual_seed(17)
        weight=torch.randn(7,9)
        initial=annealed_five_symbol_quantize(weight,0,100,group_size=64)
        final=annealed_five_symbol_quantize(weight,100,100,group_size=64)
        hard=branchless_five_symbol_quantize(weight,group_size=weight.numel()).weight
        self.assertAlmostEqual(float(final.scales[-1]),float(weight.square().mean().sqrt()),places=5)
        self.assertTrue(torch.equal(initial.weight,weight))
        self.assertTrue(torch.allclose(final.weight,hard,atol=1e-6,rtol=1e-6))
    def test_quantized_linear_keeps_ste_gradient(self):
        layer=FiveSymbolLinear(9,7,group_size=64)
        layer.set_quantization_schedule(100,100)
        x=torch.randn(3,9,requires_grad=True)
        output=layer(x)
        output.square().mean().backward()
        self.assertIsNotNone(layer.weight.grad)
        self.assertTrue(torch.isfinite(layer.weight.grad).all())
        self.assertIsNotNone(x.grad)
    def test_recursive_conversion_skips_functional_mha_output_projection(self):
        module=nn.Sequential(nn.Linear(8,8),nn.MultiheadAttention(8,2,batch_first=True))
        count=convert_to_five_symbol_linears(module,group_size=64)
        self.assertEqual(count,1)
        self.assertIsInstance(module[0],FiveSymbolLinear)
        self.assertNotIsInstance(module[1].out_proj,FiveSymbolLinear)
    def test_pair_lut_linear_matches_dequantized_integer_activation_reference(self):
        torch.manual_seed(41)
        layer=FiveSymbolLinear(80,7,group_size=64).eval()
        report=layer.prepare_pair_lut()
        self.assertEqual(report["padded_in_features"],128)
        self.assertEqual(report["scale_count"],14)
        x=torch.randn(2,3,80)
        actual=layer.forward_pair_lut(x)
        flat=x.reshape(-1,80)
        xi,xscale=quantize_activations(flat)
        x_dequant=xi.float()*xscale[:,None]
        weight=decode_codes(layer.lut_codes,layer.lut_scales,64)[:,:80]
        expected=F.linear(x_dequant,weight,layer.bias).reshape(2,3,7)
        self.assertTrue(torch.allclose(actual,expected,atol=1e-4,rtol=1e-5))
        exported=layer.state_dict()
        restored=FiveSymbolLinear(80,7,group_size=64).eval()
        restored.load_state_dict(exported)
        self.assertTrue(restored.pair_lut_enabled)
        self.assertTrue(torch.allclose(restored(x),actual,atol=1e-6,rtol=1e-6))
        layer.set_pair_lut_enabled(True)
        self.assertTrue(torch.allclose(layer(x),actual,atol=1e-6,rtol=1e-6))
    def test_pair_lut_requires_eval_and_prepared_weights(self):
        layer=FiveSymbolLinear(8,8,group_size=64)
        with self.assertRaises(RuntimeError): layer.prepare_pair_lut()
        layer.eval()
        with self.assertRaises(RuntimeError): layer.set_pair_lut_enabled(True)
        layer.prepare_pair_lut()
        layer.train()
        layer.pair_lut_enabled=True
        with self.assertRaises(RuntimeError): layer(torch.randn(1,8))
    def test_integrated_engine_prepares_pair_lut_for_all_custom_linears(self):
        model=SECEOmegaEngine(d_model=8,layers=2,modes=2,attractor_banks=4,attractors_per_bank=4).eval()
        report=model.prepare_pair_lut_inference()
        self.assertGreater(report["linear_modules"],0)
        self.assertFalse(report["custom_tmac_kernel"])
        count=model.set_pair_lut_inference(True)
        self.assertEqual(count,report["linear_modules"])
        output=model(torch.randint(0,256,(1,7)))
        self.assertTrue(torch.isfinite(output.logits).all())
        model.set_pair_lut_inference(False)

    def test_integrated_engine_exposes_global_quantization_schedule(self):
        model=SECEOmegaEngine(d_model=8,layers=2,modes=2,attractor_banks=4,attractors_per_bank=4)
        self.assertGreater(model.quantized_linear_count,0)
        count=model.set_quantization_schedule(1,10,enabled=True)
        self.assertEqual(count,model.quantized_linear_count)
        self.assertTrue(all(layer.quantization_enabled for layer in model.modules()
                            if isinstance(layer,FiveSymbolLinear)))
        result=model(torch.randint(0,256,(1,8)))
        self.assertTrue(torch.isfinite(result.logits).all())

if __name__=="__main__": unittest.main()
