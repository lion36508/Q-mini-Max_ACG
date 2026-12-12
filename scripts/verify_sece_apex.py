#!/usr/bin/env python3
"""Verify a SECE-Ω scale's exact parameter ledger without allocating real weights."""
from __future__ import annotations
import argparse
import json
from sece.apex import (SECEApexShapeGraph,dev_10m_config,benchmark_35m_config,flagship_2b_config)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--scale",choices=("10m","35m","2b"),default="2b")
    args=parser.parse_args()
    config={"10m":dev_10m_config,"35m":benchmark_35m_config,"2b":flagship_2b_config}[args.scale]()
    graph=SECEApexShapeGraph(config,device="meta")
    report=graph.verify()
    print(json.dumps(report,indent=2,sort_keys=True))
    if not report["matches_target"] or not report["shape_graph_matches_ledger"]:
        raise SystemExit("SECE parameter ledger mismatch")
if __name__=="__main__": main()
