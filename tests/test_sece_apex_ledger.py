import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch optional dependency is not installed")
from sece.apex import (ApexConfig,SECEApexShapeGraph,parameter_ledger,
                       dev_10m_config,benchmark_35m_config,flagship_2b_config)

class SECEApexLedgerTests(unittest.TestCase):
    def test_locked_2b_ledger_matches_meta_shapes(self):
        config=flagship_2b_config()
        ledger=parameter_ledger(config)
        self.assertEqual(ledger["total_parameters"],2_019_977_312)
        self.assertEqual(ledger["active_parameters_per_token"],1_114_007_648)
        graph=SECEApexShapeGraph(config,device="meta")
        check=graph.verify()
        self.assertTrue(check["shape_graph_matches_ledger"])
        self.assertEqual(check["allocated_weight_bytes"],0)
        self.assertEqual(check["shape_graph_parameter_count"],2_019_977_312)
    def test_dev_scales_have_exact_requested_budgets(self):
        for config in (dev_10m_config(),benchmark_35m_config()):
            ledger=parameter_ledger(config)
            graph=SECEApexShapeGraph(config,device="meta")
            self.assertTrue(ledger["matches_target"])
            self.assertEqual(graph.parameter_count(),config.target_parameters)
    def test_rejects_invalid_head_and_bank_contracts(self):
        with self.assertRaises(ValueError):
            ApexConfig(d_model=2048,query_heads=15).validate()
        with self.assertRaises(ValueError):
            ApexConfig(attractor_banks=7).validate()
    def test_detaching_attention_removes_exact_budget(self):
        config=flagship_2b_config()
        graph=SECEApexShapeGraph(config,device="meta")
        before=graph.parameter_count()
        graph.emergency_attention= torch.nn.ModuleDict()
        after=graph.parameter_count()
        self.assertEqual(before-after,41_943_040)

if __name__=="__main__": unittest.main()
