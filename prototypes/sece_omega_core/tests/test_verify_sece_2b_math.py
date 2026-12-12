import unittest
from verify_sece_2b_math import (
    SECE2BConfig, parameter_budget, verify_meta, verify_bibo,
    verify_hamiltonian, verify_cholesky, verify_attention_detach,
    storage_estimate, memory_estimates, verify_mup,
)

class SECE2BMathTests(unittest.TestCase):
    def setUp(self): self.c=SECE2BConfig()
    def test_exact_parameter_budget(self):
        b=parameter_budget(self.c)
        self.assertEqual(b["parts"]["damped_spectral_wave_field"],301_989_888)
        self.assertEqual(b["parts"]["chunked_orthogonal_plasticity"],201_326_592)
        self.assertEqual(b["parts"]["contact_hamiltonian_attractors_and_core"],1_459_617_792)
        self.assertEqual(b["parts"]["detachable_emergency_attention"],41_943_040)
        self.assertEqual(b["total_parameters"],2_019_977_312)
        self.assertEqual(b["active_parameters_per_token_estimate"],1_114_007_648)
    def test_meta_skeleton_and_attention_removal(self):
        r=verify_meta(self.c)
        self.assertTrue(r["exact_parameter_count_match"])
        self.assertTrue(r["exact_detach_delta"])
        self.assertEqual(r["allocated_parameter_storage_bytes"],0)
    def test_bibo_bound(self): self.assertTrue(verify_bibo(30000)["all_finite_checks_pass"])
    def test_hamiltonian_bounds(self):
        r=verify_hamiltonian()
        self.assertTrue(r["cfl_pass"])
        self.assertTrue(r["continuous_lyapunov_pass"])
        self.assertLessEqual(r["sampled_damped_kdk_spectral_radius"],1+1e-10)
    def test_cholesky_and_nullspace(self):
        r=verify_cholesky()
        self.assertTrue(r["condition_bound_pass"])
        self.assertEqual(r["cholesky_info"],0)
        self.assertTrue(r["finite_solve"])
        self.assertTrue(r["nullspace_pass"])
    def test_attention_gate_and_bridge_budget(self):
        r=verify_attention_detach(self.c)
        self.assertEqual(r["bridge_parameters"],41_943_040)
        self.assertTrue(r["zero_gate_exact_base_path"])
        self.assertFalse(r["homotopy_quality_transfer_verified"])
    def test_packed_size_and_training_memory(self):
        n=parameter_budget(self.c)["total_parameters"]
        s=storage_estimate(n)
        self.assertGreater(s["packed_symbol_MB"],590)
        self.assertGreater(s["packed_plus_fp16_scales_MB"],650)
        self.assertGreater(memory_estimates(n)["plus_fp32_master_weights_GB"],20)
    def test_mup_width_schedule(self):
        r=verify_mup(self.c)
        self.assertEqual([x["width"] for x in r["width_rows"]],[256,512,1024,2048])
        self.assertAlmostEqual(r["width_rows"][1]["matrix_parameter_scale_approx"],1/16)

if __name__=="__main__": unittest.main()
