#!/usr/bin/env python3
"""New native4D CAMP FB15k-237 TRAIN/VALID-only MP-Uniform experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parent
BACKBONE=ROOT/"backbone"
MAIN="FB15k237main_native4d.py"
SEEDS=tuple(range(42,47))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda:f.read(4<<20),b""):
            h.update(part)
    return h.hexdigest()

def make_flags(seed,out,epochs,batch,valid_batch,smoke_batches,full_branch=False):
    config=json.loads((ROOT/"FROZEN_FB5_PROTOCOL.json").read_text(encoding="utf8"))
    flags=dict(config["model_flags"])
    flags.update({
       "--seed":str(seed),"--epochs":str(epochs),
       "--train_batch_size":str(batch),"--val_batch_size":str(valid_batch),
       "--smoke_batches":str(smoke_batches),
       "--weight_path":str(out/"best.pth"),
       "--record_file":str(out/"record.jsonl"),
       "--train_result_json_path":str(out/"train.jsonl"),
       "--valid_result_json_path":str(out/"valid.jsonl"),
       "--test_result_json_path":"",
       "--audit_init_json":str(out/"INIT_AUDIT.json") if not smoke_batches else "",
       "--audit_init_path":"",
       "--test_data_path":"/__FB15K237_TEST_FORBIDDEN__/test.tsv",
       "--base_weight_path":"",
       "--resume_path":"",
       "--freeze_base_epochs":"0",
       "--mp_target_mode":"uniform",
       "--device":"cuda:0",
    })
    if full_branch:
        for name in ("camp","ctx","mp","cand","hard_miss"):
            flags[f"--{name}_start_epoch"]="0"
            flags[f"--{name}_warmup_epochs"]="0"
    return flags

def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=("smoke","formal"),required=True)
    p.add_argument("--batch-size",type=int,choices=(256,512),required=True)
    p.add_argument("--valid-batch",type=int,choices=(128,256,512),default=256)
    p.add_argument("--smoke-batches",type=int,default=0)
    p.add_argument("--full-branch-smoke",action="store_true")
    a=p.parse_args(argv)
    if a.seed not in SEEDS:p.error("Seed must be 42..46")
    if a.mode=="formal":
        if a.smoke_batches or a.full_branch_smoke:
            p.error("Formal prohibits smoke overrides")
    elif not (a.full_branch_smoke and 1<=a.smoke_batches<=16):
        p.error("Smoke needs full-branch and 1..16 batches")
    return a

def main(argv=None):
    a=parse(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="3":
        raise RuntimeError("STOP_REQUIRE_PHYSICAL_GPU_3")
    if os.environ.get("RCP_CARD_SMOKE_ONLY")=="1":
        raise RuntimeError("STOP_LEGACY_SMOKE_ONLY_FLAG")
    from fb5_preflight import validate_dataset,validate_assets
    validate_dataset()
    validate_assets(link=False)
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("STOP_GPU3_NOT_AVAILABLE_OR_MULTIPLE_GPUS_VISIBLE")
    out=a.out.expanduser().resolve()
    if out.exists():raise FileExistsError("STOP_NO_OVERWRITE "+str(out))
    out.mkdir(parents=True,exist_ok=False)
    flags=make_flags(a.seed,out,1 if a.mode=="smoke" else 50,
                     a.batch_size,a.valid_batch,a.smoke_batches,a.full_branch_smoke)
    metadata={
        "status":"RUN_STARTED","dataset":"FB15k-237",
        "model":"Native 4D CAMP + MP-Uniform + QNC + Candidate Semantic + Hard-miss",
        "dcrcp16":"TRAIN-only post-hoc score recalibration (not a gradient branch)",
        "seed":a.seed,"mode":a.mode,
        "test_access":False,"raw_valid_selection":True,
        "flags":flags,"model_sha256":sha(BACKBONE/MAIN),
        "core_sha256":sha(BACKBONE/"FB15k237core_native4d.py"),
        "train_sha256":sha(BACKBONE/"data/FB15k-237/train.tsv"),
        "valid_sha256":sha(BACKBONE/"data/FB15k-237/valid.tsv"),
        "semantics_sha256":sha(BACKBONE/"model/FB15k237_word_embeddings_SAFE61.pt")}
    (out/"PROTOCOL.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf8")
    os.chdir(BACKBONE)
    sys.path.insert(0,str(BACKBONE))
    sys.argv=[MAIN]+[x for k,v in flags.items() for x in (k,str(v))]
    print("FB5_UNIFIED_NATIVE4D_TRAIN_BEGIN",a.mode,a.seed,a.batch_size,flush=True)
    runpy.run_path(str(BACKBONE/MAIN),run_name="__main__")
    expected=1 if a.mode=="smoke" else 50
    train_file=out/"train.jsonl";valid_file=out/"valid.jsonl";ck=out/"best.pth"
    if not all(p.is_file() for p in (train_file,valid_file,ck)):
        raise RuntimeError("STOP_TRAIN_VALID_OR_CKPT_MISSING")
    rows=[json.loads(x) for x in valid_file.read_text(encoding="utf8").splitlines() if x.strip()]
    tr=[json.loads(x) for x in train_file.read_text(encoding="utf8").splitlines() if x.strip()]
    if not(len(rows)==expected and len(tr)==expected and
           [x["epoch"] for x in rows]==list(range(1,expected+1))):
        raise RuntimeError("STOP_INCOMPLETE_VALID_EPOCHS")
    best=max(enumerate(rows),key=lambda x:(x[1]["MRR"],-x[0]))[1]
    best_epoch=int(best["epoch"])
    record={"status":"FB5_TRAIN_VALID_ONLY_PASS","seed":a.seed,
            "mode":a.mode,"epochs_complete":expected,
            "train_batch":a.batch_size,"valid_batch":a.valid_batch,
            "best_epoch":best_epoch,"best_raw_valid_mrr":best["MRR"],
            "best_cand_scale":tr[best_epoch-1]["cand_scale"],
            "checkpoint_sha256":sha(ck),"model_sha256":metadata["model_sha256"],
            "test_access":False}
    (out/"COMPLETE_VALID.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf8")
    print("FB5_TRAIN_VALID_ONLY_PASS",json.dumps(record,ensure_ascii=False),flush=True)
if __name__=="__main__":
    main()
