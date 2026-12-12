#!/usr/bin/env python3
"""Train the small SECE byte model on a local UTF-8 text corpus.

This script trains the small reference config only. It does not instantiate the
2.02B target. Supply a licensed corpus file and keep a separate held-out split.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import tempfile
import torch
import torch.nn.functional as F
from sece.model import SECEOmegaEngine

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True,help="local UTF-8 text file")
    p.add_argument("--output",default="runs/sece-dev")
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--sequence-length",type=int,default=512)
    p.add_argument("--d-model",type=int,default=128)
    p.add_argument("--layers",type=int,default=4)
    p.add_argument("--learning-rate",type=float,default=3e-4)
    p.add_argument("--device",default="auto",choices=("auto","cpu","cuda"))
    args=p.parse_args()
    if args.steps<=0 or args.batch_size<=0 or args.sequence_length<5:
        p.error("steps/batch-size must be positive and sequence-length >= 5")
    if args.device=="cuda" and not torch.cuda.is_available(): p.error("CUDA requested but unavailable")
    device=torch.device("cuda" if args.device=="cuda" or (args.device=="auto" and torch.cuda.is_available()) else "cpu")
    raw=Path(args.data).read_bytes()
    if len(raw)<=args.sequence_length+4: p.error("data file is too small for the requested sequence length")
    data=torch.tensor(list(raw),dtype=torch.uint8)
    model=SECEOmegaEngine(d_model=args.d_model,layers=args.layers).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    for step in range(1,args.steps+1):
        starts=torch.randint(0,len(data)-args.sequence_length-4,(args.batch_size,))
        batch=torch.stack([data[int(i):int(i)+args.sequence_length+4] for i in starts]).to(device)
        inputs=batch[:,:-4]
        optimizer.zero_grad(set_to_none=True)
        result=model(inputs)
        losses=[F.cross_entropy(result.logits.reshape(-1,256),batch[:,1:inputs.shape[1]+1].reshape(-1).long())]
        for offset,head in enumerate(result.mtp_logits,1):
            pred=head[:,:-offset,:].reshape(-1,256)
            target=batch[:,offset:offset+inputs.shape[1]-offset].reshape(-1).long()
            losses.append(0.1*F.cross_entropy(pred,target))
        loss=sum(losses)
        if not torch.isfinite(loss): raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step()
        if step%100==0 or step==1:
            print(f"step={step} loss={float(loss.detach()):.5f} device={device}")
        if step%500==0 or step==args.steps:
            target=out/"checkpoint.pt"
            with tempfile.NamedTemporaryFile(dir=out,delete=False,suffix=".tmp") as tmp:
                temp_path=tmp.name
            try:
                torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"step":step,
                            "config":vars(args)},temp_path)
                os.replace(temp_path,target)
            finally:
                if os.path.exists(temp_path): os.unlink(temp_path)
if __name__=="__main__": main()
