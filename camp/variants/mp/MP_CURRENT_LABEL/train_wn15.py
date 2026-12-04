#!/usr/bin/env python3
"""Fresh native-4D WN18RR training: fixed VALID-only protocol, frozen seeds 57..71."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

from train_wn import ROOT, BACKBONE, check_assets
from training_settings import MAIN_NAME, get_flags
from preflight_wn15 import SEEDS

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1<<22),b""):h.update(block)
    return h.hexdigest()

def get_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("smoke","formal"),required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--batch-size",type=int,choices=(256,512),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke-batches",type=int,default=8)
    p.add_argument("--full-branch-smoke",action="store_true")
    a=p.parse_args(argv)
    if a.seed not in SEEDS: p.error("Seed must be a preregistered member 57..71")
    if a.mode=="formal":
        if a.full_branch_smoke: p.error("Formal training forbids smoke schedule overrides")
        if a.smoke_batches!=0: p.error("Formal training requires --smoke-batches 0")
    else:
        if not a.full_branch_smoke: p.error("Smoke must exercise every expensive late-stage branch")
        if not 1 <= a.smoke_batches <= 32: p.error("Smoke requires 1..32 batches")
    return a

def main(argv=None):
    args=get_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="5":
        raise RuntimeError("STOP_EXPOSE_PHYSICAL_GPU_1_ONLY")
    if os.environ.get("RCP_CARD_SMOKE_ONLY")=="1":
        raise RuntimeError("STOP_LEGACY_SMOKE_ONLY_FLAG")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("STOP_GPU1_NOT_AVAILABLE_OR_MORE_THAN_ONE_GPU_VISIBLE")
    check_assets()
    out=args.out.expanduser().resolve()
    if out.exists(): raise FileExistsError("STOP_OUTPUT_EXISTS "+str(out))
    out.mkdir(parents=True,exist_ok=False)
    flags=get_flags(args.seed,out)
    flags.update({
        "--train_batch_size":str(args.batch_size),
        "--val_batch_size":"128",
        "--epochs":"50" if args.mode=="formal" else "1",
        "--smoke_batches":"0" if args.mode=="formal" else str(args.smoke_batches),
        "--audit_init_json":str(out/"INIT_AUDIT.json") if args.mode=="formal" else "",
        "--audit_init_path":"",
        "--device":"cuda:0",
        "--test_data_path":"/__WN15_TEST_FORBIDDEN__/test.tsv",
        "--test_result_json_path":"",
    })
    if args.full_branch_smoke:
        for name in ("camp","ctx","mp","cand","hard_miss"):
            flags[f"--{name}_start_epoch"]="0"
            flags[f"--{name}_warmup_epochs"]="0"
    config={
        "status":"STARTED","seed":args.seed,"mode":args.mode,
        "train_batch_size":args.batch_size,"eval_batch_size":128,
        "epochs":int(flags["--epochs"]),
        "smoke_batches":int(flags["--smoke_batches"]),
        "full_branch_smoke":args.full_branch_smoke,
        "validation":"Clean VALID 2824 triples, 5648 directed queries",
        "test_access":"forbidden","post_training_DCRCP16":True,
        "runner_flags":flags,
        "backbone_source_sha256":sha(BACKBONE/MAIN_NAME),
    }
    (out/"PROTOCOL.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8")
    sys.argv=[MAIN_NAME]+[part for item in flags.items() for part in (item[0],str(item[1]))]
    sys.path.insert(0,str(BACKBONE))
    os.chdir(BACKBONE)
    runpy.run_path(str(BACKBONE/MAIN_NAME),run_name="__main__")
    valid_path=out/"valid.jsonl"
    train_path=out/"train.jsonl"
    if not (valid_path.is_file() and train_path.is_file() and (out/"best.pth").is_file()):
        raise RuntimeError("STOP_TRAIN_RUN_INCOMPLETE")
    rows=[json.loads(line) for line in valid_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    trrows=[json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected=50 if args.mode=="formal" else 1
    if len(rows)!=expected or len(trrows)!=expected:
        raise RuntimeError(f"STOP_VALID_EPOCH_COUNT got={len(rows)} expected={expected}")
    if [x["epoch"] for x in rows]!=list(range(1,expected+1)):
        raise RuntimeError("STOP_INVALID_EPOCH_ORDER")
    # Resolve ties using strict '>' as in the frozen training code.
    best=max(enumerate(rows),key=lambda x:(x[1]["MRR"],-x[0]))[1]
    best_ep=int(best["epoch"])
    info={
        "status":"WN15_TRAIN_VALID_ONLY_PASS","seed":args.seed,
        "mode":args.mode,"batch_size":args.batch_size,
        "epochs_complete":expected,"best_epoch":best_ep,
        "best_raw_valid_mrr":best["MRR"],
        "best_cand_scale":trrows[best_ep-1]["cand_scale"],
        "checkpoint_sha256":sha(out/"best.pth"),
        "backbone_sha256":config["backbone_source_sha256"],
        "test_read":False
    }
    (out/"COMPLETE_VALID.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
    print("WN15_TRAIN_VALID_ONLY_PASS",json.dumps(info,ensure_ascii=False),flush=True)

if __name__=="__main__":
    main()
