#!/usr/bin/env python3
"""Reproducible Stage-1 byte/MTP training for the small SECE research engine.

This is a model training script, not the deferred interactive environment.
It uses a local raw-byte corpus, a held-out split, finite-loss/gradient checks,
atomic resumable checkpoints and the same MTP target builder as the unit tests.
It does not instantiate the 2.02B flagship graph.
"""
from __future__ import annotations
import argparse
import hashlib
import os
from pathlib import Path
import tempfile
import torch
from sece.model import SECEOmegaEngine
from sece.training.objectives import build_mtp_targets,stage1_joint_loss

def file_sha256(path:Path)->str:
    digest=hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()

def load_byte_tensor(path:Path)->torch.Tensor:
    if not path.is_file(): raise FileNotFoundError(path)
    raw=path.read_bytes()
    if not raw: raise ValueError(f"empty corpus: {path}")
    return torch.frombuffer(bytearray(raw),dtype=torch.uint8).clone()

def make_windows(data:torch.Tensor,sequence_length:int)->torch.Tensor:
    window=sequence_length+4
    if data.ndim!=1 or data.numel()<window:
        raise ValueError(f"corpus needs at least {window} bytes for sequence_length={sequence_length}")
    return data.unfold(0,window,1)

def sample_batch(windows:torch.Tensor,batch_size:int,device:torch.device)->torch.Tensor:
    indices=torch.randint(0,windows.shape[0],(batch_size,))
    return windows.index_select(0,indices).to(device,non_blocking=True)

def atomic_save(path:Path,payload:dict)->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode="wb",dir=path.parent,
                                         prefix=f".{path.name}.",suffix=".tmp",
                                         delete=False) as handle:
            temporary=Path(handle.name)
            torch.save(payload,handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary,path)
    except Exception:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise

def evaluate(model:SECEOmegaEngine,windows:torch.Tensor,args,device:torch.device,
             amp_dtype:torch.dtype|None)->float:
    model.eval()
    losses=[]
    with torch.no_grad():
        for _ in range(args.validation_batches):
            batch=sample_batch(windows,args.batch_size,device)
            inputs=batch[:,:args.sequence_length]
            targets=batch[:,1:args.sequence_length+1].long()
            mtp_targets=build_mtp_targets(batch,args.sequence_length,horizons=4)
            with torch.autocast(device_type=device.type,dtype=amp_dtype,enabled=amp_dtype is not None):
                output=model(inputs)
                report=stage1_joint_loss(output.logits,targets,output.mtp_logits,mtp_targets)
            if not bool(torch.isfinite(report.total)):
                raise FloatingPointError("non-finite validation loss")
            losses.append(float(report.total))
    model.train()
    return sum(losses)/len(losses)

def parse_args():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",required=True,help="local raw UTF-8/text corpus used as bytes")
    parser.add_argument("--validation-data",default=None,help="optional separate held-out corpus")
    parser.add_argument("--output",default="runs/sece-dev")
    parser.add_argument("--resume",default=None,help="resume from a prior checkpoint")
    parser.add_argument("--steps",type=int,default=1000,help="total desired optimizer steps")
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--sequence-length",type=int,default=512)
    parser.add_argument("--d-model",type=int,default=128)
    parser.add_argument("--layers",type=int,default=4)
    parser.add_argument("--learning-rate",type=float,default=3e-4)
    parser.add_argument("--weight-decay",type=float,default=0.01)
    parser.add_argument("--checkpoint-interval",type=int,default=250)
    parser.add_argument("--validation-interval",type=int,default=100)
    parser.add_argument("--validation-batches",type=int,default=8)
    parser.add_argument("--seed",type=int,default=20261212)
    parser.add_argument("--precision",choices=("auto","fp32","bf16","fp16"),default="auto")
    parser.add_argument("--device",default="auto",choices=("auto","cpu","cuda"))
    args=parser.parse_args()
    positive=(args.steps,args.batch_size,args.sequence_length,args.d_model,args.layers,
              args.checkpoint_interval,args.validation_interval,args.validation_batches)
    if any(value<=0 for value in positive): parser.error("step, batch, dimension and interval arguments must be positive")
    if args.learning_rate<=0 or args.weight_decay<0: parser.error("invalid optimizer hyperparameters")
    if args.device=="cuda" and not torch.cuda.is_available(): parser.error("CUDA requested but unavailable")
    return args

def main():
    args=parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    device=torch.device("cuda" if args.device=="cuda" or (args.device=="auto" and torch.cuda.is_available()) else "cpu")

    train_path=Path(args.data).expanduser()
    train_all=load_byte_tensor(train_path)
    if args.validation_data:
        validation_path=Path(args.validation_data).expanduser()
        if validation_path.resolve()==train_path.resolve():
            raise ValueError("training and validation data must be different files")
        train_data=train_all
        validation_data=load_byte_tensor(validation_path)
    else:
        split=int(train_all.numel()*0.98)
        train_data=train_all[:split]
        validation_data=train_all[split:]
    train_windows=make_windows(train_data,args.sequence_length)
    validation_windows=make_windows(validation_data,args.sequence_length)
    train_hash=file_sha256(train_path)
    validation_hash=file_sha256(Path(args.validation_data).expanduser()) if args.validation_data else hashlib.sha256(validation_data.numpy().tobytes()).hexdigest()

    if args.precision=="fp32": amp_dtype=None
    elif args.precision=="bf16": amp_dtype=torch.bfloat16
    elif args.precision=="fp16": amp_dtype=torch.float16
    elif device.type=="cuda":
        amp_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else: amp_dtype=None
    if device.type=="cpu" and amp_dtype==torch.float16:
        raise ValueError("CPU fp16 autocast is unsupported by this training script")
    use_scaler=device.type=="cuda" and amp_dtype==torch.float16
    resolved_precision="fp32" if amp_dtype is None else ("bf16" if amp_dtype==torch.bfloat16 else "fp16")

    model=SECEOmegaEngine(d_model=args.d_model,layers=args.layers,somatic_neutral=True).to(device)
    # Stage 1 deliberately keeps the feedback controllers neutral while the
    # language/recurrent backbone learns a stable predictive representation.
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=args.weight_decay)
    scaler=torch.cuda.amp.GradScaler(enabled=use_scaler)
    start_step=0
    best_validation=float("inf")
    output_dir=Path(args.output).expanduser()
    output_dir.mkdir(parents=True,exist_ok=True)

    if args.resume:
        checkpoint=torch.load(Path(args.resume).expanduser(),map_location=device,weights_only=True)
        if checkpoint.get("train_sha256")!=train_hash or checkpoint.get("validation_sha256")!=validation_hash:
            raise ValueError("resume checkpoint corpus hashes do not match the current train/validation split")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint.get("scaler",{}))
        previous_config=checkpoint.get("config",{})
        for key in ("batch_size","sequence_length","d_model","layers","learning_rate","weight_decay"):
            if previous_config.get(key)!=getattr(args,key):
                raise ValueError(f"resume configuration mismatch for {key}")
        if checkpoint.get("resolved_precision")!=resolved_precision:
            raise ValueError("resume precision differs from checkpoint precision")
        if "optimizer" not in checkpoint:
            raise ValueError("resume checkpoint does not contain optimizer state; use a full training checkpoint")
        start_step=int(checkpoint["step"])
        best_validation=float(checkpoint.get("best_validation",float("inf")))
        if start_step>=args.steps: raise ValueError("resume step already meets/exceeds requested total steps")

    def save_checkpoint(step:int,validation_loss:float|None):
        payload={
            "format_version":1,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
            "scaler":scaler.state_dict(),"step":step,"best_validation":best_validation,
            "train_sha256":train_hash,"validation_sha256":validation_hash,
            "config":vars(args),"resolved_precision":resolved_precision,
            "validation_loss":validation_loss,"parameter_count":model.parameter_count()
        }
        atomic_save(output_dir/"latest.pt",payload)

    model.train()
    for step in range(start_step+1,args.steps+1):
        model.set_quantization_schedule(step,args.steps,enabled=True,anneal_fraction=0.1)
        batch=sample_batch(train_windows,args.batch_size,device)
        inputs=batch[:,:args.sequence_length]
        targets=batch[:,1:args.sequence_length+1].long()
        mtp_targets=build_mtp_targets(batch,args.sequence_length,horizons=4)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type,dtype=amp_dtype,enabled=amp_dtype is not None):
            output=model(inputs)
            loss_report=stage1_joint_loss(output.logits,targets,output.mtp_logits,mtp_targets)
            loss=loss_report.total
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"non-finite loss at step {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()

        validation_loss=None
        if step%args.validation_interval==0 or step==args.steps:
            validation_loss=evaluate(model,validation_windows,args,device,amp_dtype)
            if validation_loss<best_validation:
                best_validation=validation_loss
                save_checkpoint(step,validation_loss)
                atomic_save(output_dir/"best.pt",{
                    "format_version":1,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                    "scaler":scaler.state_dict(),"step":step,"best_validation":best_validation,
                    "config":vars(args),"resolved_precision":resolved_precision,
                    "validation_loss":validation_loss,"train_sha256":train_hash,
                    "validation_sha256":validation_hash,"parameter_count":model.parameter_count()
                })
        if step%args.checkpoint_interval==0 or step==args.steps:
            save_checkpoint(step,validation_loss)
        if step==1 or step%50==0 or step==args.steps:
            vtext="pending" if validation_loss is None else f"{validation_loss:.5f}"
            print(f"step={step}/{args.steps} train_loss={float(loss.detach()):.5f} "
                  f"val_loss={vtext} params={model.parameter_count()} device={device} precision={args.precision}")
    print(f"training_complete latest={output_dir/'latest.pt'} best={output_dir/'best.pt'}")

if __name__=="__main__":
    main()
