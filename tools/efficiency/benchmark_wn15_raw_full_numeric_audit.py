#!/usr/bin/env python3
# WN18RR native4D: SAME PHYSICAL GPU / same checkpoint / same Clean VALID queries.
# Measure RAW vs FULL with synchronized end-to-end filtered-ranking path, repeated.
# TRAIN-only DCRCP16 prepare costs measured separately; excludes BERT pre-encoding.
"""Repeat GPU inference timings for freshly trained WN15 native4D RAW vs FULL.

Never uses TEST, never trains, never touches the checkpoint.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

from train_wn import ROOT,BACKBONE,check_assets
from training_settings import MAIN_NAME,get_flags
from typed_role import prepare_calibration
import cardinality_calibration as calibration
from evaluation_helpers import metrics

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as s:
        for p in iter(lambda:s.read(4<<20),b""):
            h.update(p)
    return h.hexdigest()

def gpu_metadata():
    if os.environ.get("CUDA_DEVICE_ORDER")!="PCI_BUS_ID":
        raise RuntimeError("STOP_SET_CUDA_DEVICE_ORDER_PCI_BUS_ID")
    physical=os.environ.get("CUDA_VISIBLE_DEVICES","")
    if not physical.isdigit():
        raise RuntimeError("STOP_SPECIFY_ONE_PHYSICAL_GPU_INDEX")
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("STOP_EXPOSE_EXACTLY_ONE_GPU")
    command=[
        "nvidia-smi","--query-gpu=index,uuid,name",
        "--format=csv,noheader","-i",physical]
    p=subprocess.run(command,text=True,capture_output=True,timeout=10)
    if p.returncode!=0 or len(p.stdout.splitlines())!=1:
        raise RuntimeError("STOP_CANNOT_VERIFY_PHYSICAL_GPU_UUID")
    return {"physical_gpu_index":int(physical),
            "gpu_inventory":p.stdout.strip(),
            "cuda_device_name":torch.cuda.get_device_name(0),
            "device_order":"PCI_BUS_ID"}

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--batch-size",type=int,choices=(1,16,32,64,128),required=True)
    ap.add_argument("--repeats",type=int,default=3)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args(argv)
    if args.seed not in range(57,72):
        raise RuntimeError("STOP_UNREGISTERED_SEED")
    if not 3<=args.repeats<=10:
        raise RuntimeError("STOP_REPEAT_COUNT_3_TO_10")
    device_info=gpu_metadata()
    check_assets()
    source=ROOT/"backbone/data/WN18RR"
    if digest(source/"train.tsv")!="038612e783c215ee5f3ca9fbfca27b8d0739be1028fe4ee7c174aecf0b83d5df":
        raise RuntimeError("STOP_TRAIN_SHA")
    if digest(source/"valid_filter.tsv")!="d52fd1af091ece91e3e762d89af6e0db5a60e4b0a0b96dabcf057bd4514ff008":
        raise RuntimeError("STOP_VALID_SHA")
    run=ROOT/"runs"/f"FORMAL_seed{args.seed}"
    evalid=ROOT/"runs"/f"VALID_DCRCP16_seed{args.seed}"
    meta=json.loads((run/"COMPLETE_VALID.json").read_text(encoding="utf-8"))
    report=json.loads((evalid/"VALID_DCRCP16_REPORT.json").read_text(encoding="utf-8"))
    if (meta["seed"]!=args.seed or meta["mode"]!="formal" or meta["epochs_complete"]!=50
        or report["status"]!="WN15_FULL_VALID_DCRCP16_PASS" or report["seed"]!=args.seed
        or report["checkpoint_sha256"]!=meta["checkpoint_sha256"]
        or report["test_access"]!="none"):
        raise RuntimeError("STOP_INVALID_FROZEN_CHECKPOINT_PROVENANCE")
    ck=run/"best.pth"
    if digest(ck)!=meta["checkpoint_sha256"]:
        raise RuntimeError("STOP_CHECKPOINT_CHANGED")
    if digest(BACKBONE/MAIN_NAME)!=meta["backbone_sha256"]:
        raise RuntimeError("STOP_MODEL_CODE_CHANGED")
    dest=args.out.expanduser().resolve()
    if dest.exists():raise RuntimeError("STOP_OUT_EXISTS")
    env_start=time.perf_counter()
    sys.path.insert(0,str(BACKBONE))
    os.chdir(BACKBONE)
    modulepath=BACKBONE/MAIN_NAME
    spec=importlib.util.spec_from_file_location("camp_wn15_efficiency",modulepath)
    q=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(q)
    cpu_prepare_begin=time.perf_counter()
    env=prepare_calibration(q)
    offline_calibration_sec=time.perf_counter()-cpu_prepare_begin
    device=torch.device("cuda:0")
    buf=env["as_buffers"](device)
    role=torch.as_tensor(env["real_score"],device=device,dtype=torch.float32)
    ranks_ref_path=evalid/"VALID_RANKS_ALL_9_ARMS.npz"
    with np.load(ranks_ref_path,allow_pickle=False) as f:
        reference={
            "RAW":np.asarray(f["M0_RAW"],dtype=np.int64),
            "FULL":np.asarray(f["M5_FULL"],dtype=np.int64)
        }
    if any(x.shape!=(5648,) for x in reference.values()):
        raise RuntimeError("STOP_BAD_RANK_REFERENCE_LENGTH")
    invoked=[0]
    model_setup_seconds=[None]
    measurements={"RAW":[],"FULL":[]}
    def capture(model,bert,train_loader,valid_loader,test_loader,cfg,dev,tokenizer,
                groundtruth,entity2id,query2positives,complex_weight,qnc_loo):
        invoked[0]+=1
        assert invoked[0]==1
        model_setup_seconds[0]=time.perf_counter()-env_start
        assert test_loader is None and len(valid_loader.dataset)==5648
        assert cfg.valid_data_path=="data/WN18RR/valid_filter.tsv"
        state=torch.load(ck,map_location="cpu",weights_only=True)
        if state["relation_profiles"].shape!=(22,4):
            raise RuntimeError("STOP_LEGACY_NOT_NATIVE_4D")
        model.load_state_dict(state,strict=True)
        model.eval();bert.eval()
        for param in model.parameters():param.requires_grad_(False)
        def run_one(mode,validate):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(0)
            start=time.perf_counter()
            observed=[]
            with torch.inference_mode():
                for toks,h,r,t in valid_loader:
                    toks,h,r,t=(x.to(device,non_blocking=True) for x in (toks,h,r,t))
                    embs=q.v11.build_input_embeddings(bert,toks,device)
                    raw,_,_=model(embs,toks,h,r,t,
                                  camp_scale=cfg.eval_camp_scale,
                                  ctx_scale=cfg.eval_ctx_scale,
                                  cand_scale=float(meta["best_cand_scale"]))
                    score=raw
                    if mode=="FULL":
                        fp,_=calibration.apply_16(raw,h,r,t,False,buf)
                        score=env["cell_normalized"](fp,r,buf,role)
                    rh=q.v11.batch_r_h_from_input_ids(toks,tokenizer)
                    ranks,_=q.filtered_ranks_raw_logits(
                        score,groundtruth,entity2id,rh,t,modes="tail",return_ties=True)
                    observed.extend(ranks.detach().cpu().tolist())
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            mem_alloc=torch.cuda.max_memory_allocated(0)
            mem_res=torch.cuda.max_memory_reserved(0)
            array=np.asarray(observed,dtype=np.int64)
            exact_ranks=np.asarray(observed,dtype=np.float64)
            if array.shape!=(5648,):
                raise RuntimeError(f"STOP_INCOMPLETE_RANK_COUNT_{mode}")
            mismatch_ids=np.flatnonzero(array!=reference[mode])
            rank_delta=np.abs(array-reference[mode])
            mrr=metrics(exact_ranks)["MRR"]
            expected=report["metrics"]["M0_RAW" if mode=="RAW" else "M5_FULL"]["MRR"]
            audit={
                "num_rank_mismatches":int(len(mismatch_ids)),
                "max_absolute_integer_rank_delta":int(rank_delta.max()),
                "absolute_mrr_difference":float(abs(mrr-expected)),
                "mismatch_examples":[{"query_index":int(i),
                    "reference_int_rank":int(reference[mode][i]),
                    "observed_int_rank":int(array[i]),
                    "observed_exact_rank":float(exact_ranks[i])}
                    for i in mismatch_ids[:16]]
            }
            if validate:
                print("WN15_NUMERIC_RANK_AUDIT",args.seed,mode,json.dumps(audit),flush=True)
                if (audit["num_rank_mismatches"]>8
                    or audit["max_absolute_integer_rank_delta"]>2
                    or audit["absolute_mrr_difference"]>1e-6):
                    raise RuntimeError(f"STOP_EVAL_NUMERIC_DRIFT_{mode}")
            return {"seconds":elapsed,"queries_per_second":5648/elapsed,
                    "peak_cuda_allocated_bytes":mem_alloc,
                    "peak_cuda_reserved_bytes":mem_res,
                    "MRR":mrr,"rank_audit":audit}
        # Warming one full pass per mode excludes first-time allocations/kernel load
        # from timed results; warmup output is independently validated.
        for mode in ("RAW","FULL"):
            run_one(mode,validate=True)
            print("WN15_EFFICIENCY_WARMUP_NUMERIC_AUDIT_PASS",mode,flush=True)
        # ABBA ordering helps reduce systematic thermal/run-order bias
        for j in range(args.repeats):
            order=("RAW","FULL") if j%2==0 else ("FULL","RAW")
            for mode in order:
                r=run_one(mode,validate=True)
                measurements[mode].append(r)
                print("WN15_EFFICIENCY_REPEAT_PASS",mode,j+1,round(r["seconds"],4),flush=True)
    flags=get_flags(args.seed,ROOT/"runs"/"UNUSED_EFF")
    flags.update({
        "--train_batch_size":"256","--val_batch_size":str(args.batch_size),
        "--smoke_batches":"0",
        "--test_data_path":"/__WN15_TEST_NOT_PRESENT__/test.tsv",
        "--test_result_json_path":"","--weight_path":str(dest.parent/"UNUSED_EFF.pth"),
        "--record_file":str(dest.parent/"UNUSED_EFF.jsonl"),
        "--train_result_json_path":"","--valid_result_json_path":"",
        "--audit_init_json":"","--audit_init_path":""
    })
    sys.argv=[MAIN_NAME]+[item for k,v in flags.items() for item in (k,str(v))]
    q.train=capture
    print("WN15_EFFICIENCY_LOADING_MODEL_BEGIN",flush=True)
    q.main()
    if invoked[0]!=1 or any(len(measurements[k])!=args.repeats for k in measurements):
        raise RuntimeError("STOP_INCOMPLETE_BENCHMARK")
    parsed={}
    for mode in ("RAW","FULL"):
        reps=measurements[mode]
        parsed[mode]={
            "repeat_seconds":[v["seconds"] for v in reps],
            "median_seconds":statistics.median(v["seconds"] for v in reps),
            "median_queries_per_second":statistics.median(v["queries_per_second"] for v in reps),
            "peak_cuda_allocated_bytes":max(v["peak_cuda_allocated_bytes"] for v in reps),
            "peak_cuda_reserved_bytes":max(v["peak_cuda_reserved_bytes"] for v in reps),
            "MRR_reference_verified":reps[0]["MRR"],
            "max_rank_mismatches_over_repeats":max(v["rank_audit"]["num_rank_mismatches"] for v in reps),
            "max_rank_delta_over_repeats":max(v["rank_audit"]["max_absolute_integer_rank_delta"] for v in reps),
            "max_abs_mrr_difference_over_repeats":max(v["rank_audit"]["absolute_mrr_difference"] for v in reps),
            "repeat_rank_audits":[v["rank_audit"] for v in reps]
        }
    output={
        "status":"WN15_NATIVE4D_NUMERIC_AUDITED_VALID_EFFICIENCY_PASS",
        "rank_agreement_policy":"same frozen checkpoint and inference implementation; integer rank differences <=8/5648, max rank shift <=2, exact-float MRR error <=1e-6; every pass logged",
        "dataset":"WN18RR CLEAN VALID 2824 triples 5648 directed queries",
        "seed":args.seed,"checkpoint_sha256":meta["checkpoint_sha256"],
        "physical_gpu":device_info,
        "inference_batch_size":args.batch_size,"repeats":args.repeats,
        "precision":"FP32 model; FP64 normalization in DCRCP16",
        "inference_scope":"model forward including structural loss, calibration if FULL, filtered ranking",
        "model_setup_and_train_stats_build_seconds_excluded":model_setup_seconds[0],
        "train_only_calibration_offline_prepare_seconds":offline_calibration_sec,
        "inference_preprocessing_and_graph_init_excluded":True,
        "preencoded_bert_description_cost_excluded":True,
        "no_model_training":True,"test_access":False,
        "RAW":parsed["RAW"],"FULL":parsed["FULL"],
        "full_minus_raw_inference_median_seconds":parsed["FULL"]["median_seconds"]-parsed["RAW"]["median_seconds"]
    }
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding="utf-8")
    print("WN15_NATIVE4D_NUMERIC_AUDITED_VALID_EFFICIENCY_PASS",
          json.dumps({"RAW_sec":parsed["RAW"]["median_seconds"],
                      "FULL_sec":parsed["FULL"]["median_seconds"],
                      "GPU":device_info["gpu_inventory"]}),flush=True)
if __name__=="__main__":
    main()
