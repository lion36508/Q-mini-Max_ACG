#!/usr/bin/env python3
"""Small reference latency/throughput smoke benchmark; no energy claim."""
from __future__ import annotations
import argparse,time
import torch
from sece.model import SECEOmegaEngine

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--device",default="auto",choices=("auto","cpu","cuda"))
    p.add_argument("--sequence-length",type=int,default=256)
    p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--iterations",type=int,default=10)
    args=p.parse_args()
    if min(args.sequence_length,args.batch_size,args.iterations)<=0: p.error("all sizes must be positive")
    if args.device=="cuda" and not torch.cuda.is_available(): p.error("CUDA unavailable")
    device=torch.device("cuda" if args.device=="cuda" or (args.device=="auto" and torch.cuda.is_available()) else "cpu")
    model=SECEOmegaEngine().to(device).eval()
    x=torch.randint(0,256,(args.batch_size,args.sequence_length),device=device)
    with torch.no_grad():
        model(x)
        if device.type=="cuda": torch.cuda.synchronize()
        start=time.perf_counter()
        for _ in range(args.iterations): model(x)
        if device.type=="cuda": torch.cuda.synchronize()
    elapsed=(time.perf_counter()-start)/args.iterations
    print({"device":str(device),"parameters":model.parameter_count(),"sequence_length":args.sequence_length,
           "batch_size":args.batch_size,"seconds_per_forward":elapsed,
           "tokens_per_second":args.batch_size*args.sequence_length/elapsed,
           "peak_cuda_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
           "energy_measured":False})
if __name__=="__main__": main()
