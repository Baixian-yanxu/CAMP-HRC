#!/usr/bin/env python3
"""Fresh native-4D VALID DCRCP16 evaluation, 9 arms; never opens TEST."""
import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch

from evaluation_helpers import ARMS, factorized_lift, shuffle16, normalized_within, max_mass_error, metrics
from train_fb5 import ROOT, BACKBONE, make_flags, sha
from fb5_preflight import validate_assets, SPLITS
from train_fb5 import MAIN as MAIN_NAME
from typed_role import prepare_calibration
import cardinality_calibration as formal

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda:f.read(1<<22),b""):h.update(part)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--run",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--batch-size",type=int,default=64)
    args=ap.parse_args()
    if args.seed not in range(42,47): raise RuntimeError("STOP_SEED_NOT_PREREGISTERED")
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="3":
        raise RuntimeError("STOP_GPU3_ONLY")
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("STOP_GPU3_NOT_AVAILABLE")
    run=args.run.expanduser().resolve()
    out=args.out.expanduser().resolve()
    if out.exists(): raise RuntimeError("STOP_EVAL_OUTPUT_ALREADY_EXISTS")
    meta=json.loads((run/"COMPLETE_VALID.json").read_text(encoding="utf-8"))
    if (meta.get("status")!="FB5_TRAIN_VALID_ONLY_PASS"
        or meta.get("seed")!=args.seed or meta.get("mode")!="formal"
        or meta.get("epochs_complete")!=50):
        raise RuntimeError("STOP_INCOMPLETE_FORMAL_MODEL")
    ck=run/"best.pth"
    if sha(ck)!=meta["checkpoint_sha256"]:
        raise RuntimeError("STOP_CHECKPOINT_SHA_CHANGED")
    validate_assets(link=False)
    
    if sha(BACKBONE/"data/FB15k-237/train.tsv")!=SPLITS["train.tsv"][1]:
        raise RuntimeError("STOP_TRAIN_DATA_CHANGED")
    if sha(BACKBONE/"data/FB15k-237/valid.tsv")!=SPLITS["valid.tsv"][1]:
        raise RuntimeError("STOP_VALID_DATA_CHANGED")
    if sha(BACKBONE/MAIN_NAME)!=meta["model_sha256"]:
        raise RuntimeError("STOP_BACKBONE_CHANGED_AFTER_TRAIN")
    if args.batch_size < 1 or args.batch_size > 128:
        raise RuntimeError("STOP_EVAL_BATCH_OUT_OF_RANGE")
    out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(BACKBONE))
    os.chdir(BACKBONE)
    spec=importlib.util.spec_from_file_location("camp_wn15_valid",BACKBONE/MAIN_NAME)
    q=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(q)
    env=prepare_calibration(q)
    buf=env["as_buffers"](torch.device("cuda:0"))
    role=torch.as_tensor(env["real_score"],device="cuda:0",dtype=torch.float32)
    null=torch.as_tensor(env["null_score"],device="cuda:0",dtype=torch.float32)
    factor={**buf,"lift16":torch.as_tensor(factorized_lift(env),device="cuda:0",dtype=torch.float32)}
    shuffle={**buf,"cell16":torch.as_tensor(shuffle16(env,20261108),device="cuda:0",dtype=torch.long)}
    results={}
    called=[False]
    def capture(model,bert,train_loader,valid_loader,test_loader,cfg,device,tokenizer,
                groundtruth,ids,query2positives,complex_weight,qnc_loo):
        assert not called[0]
        called[0]=True
        assert test_loader is None and cfg.smoke_batches==0
        assert cfg.valid_data_path=="data/FB15k-237/valid.tsv"
        assert len(valid_loader.dataset)==35070
        state=torch.load(ck,map_location="cpu",weights_only=True)
        if state["relation_profiles"].shape!=(474,4):
            raise RuntimeError("STOP_NOT_NATIVE_4D_CHECKPOINT")
        if set(state)!=set(model.state_dict()):
            raise RuntimeError("STOP_CHECKPOINT_KEYS_MISMATCH")
        bad=[k for k,v in state.items() if torch.is_tensor(v) and not bool(torch.isfinite(v).all())]
        if bad: raise RuntimeError("STOP_NONFINITE_MODEL "+repr(bad[:5]))
        model.load_state_dict(state,strict=True)
        model.eval()
        bert.eval()
        cand_scale=float(meta["best_cand_scale"])
        ranks={name:[] for name in ARMS}
        relids=[]
        mass_err=0.0
        with torch.inference_mode():
            for batch_no,(tok,h,r,t) in enumerate(valid_loader,1):
                tok,h,r,t=[x.to(device) for x in (tok,h,r,t)]
                emb=q.v11.build_input_embeddings(bert,tok,device)
                raw,_,_=model(emb,tok,h,r,t,
                              camp_scale=cfg.eval_camp_scale,ctx_scale=cfg.eval_ctx_scale,
                              cand_scale=cand_scale)
                fp,_=formal.apply_16(raw,h,r,t,False,buf)
                nox,_=formal.apply_16(raw,h,r,t,False,buf,no_cross=True)
                fact,_=formal.apply_16(raw,h,r,t,False,factor)
                shuffled,_=formal.apply_16(raw,h,r,t,False,shuffle)
                group4=buf["cell16"]//4
                m3=normalized_within(nox,r,group4,role,4)
                matched=env["cell_normalized"](nox,r,buf,role)
                m4=env["cell_normalized"](fact,r,buf,role)
                full=env["cell_normalized"](fp,r,buf,role)
                m6=env["cell_normalized"](fp,r,buf,null)
                m7=env["cell_normalized"](shuffled,r,shuffle,role)
                scores=[
                    raw,fp,raw.to(torch.float64)+role[r].to(torch.float64),
                    m3,m4,full,m6,m7,matched
                ]
                if len(scores)!=len(ARMS): raise RuntimeError("STOP_ARM_MISMATCH")
                for before,after,group,n in [
                    (nox,m3,group4,4),(nox,matched,buf["cell16"],16),
                    (fact,m4,buf["cell16"],16),(fp,full,buf["cell16"],16),
                    (fp,m6,buf["cell16"],16),(shuffled,m7,shuffle["cell16"],16)
                ]:
                    mass_err=max(mass_err,max_mass_error(before,after,r,group,n))
                if mass_err>=3e-6: raise RuntimeError("STOP_DCRCP16_MASS_CONSERVATION")
                rh=q.v11.batch_r_h_from_input_ids(tok,tokenizer)
                for label,score in zip(ARMS,scores):
                    if not bool(torch.isfinite(score).all()):
                        raise RuntimeError("STOP_NONFINITE_EVAL_SCORE "+label)
                    rk,_=q.filtered_ranks_raw_logits(score.detach(),groundtruth,ids,rh,t,modes="tail",return_ties=True)
                    ranks[label].extend(rk.cpu().tolist())
                relids.extend(r.cpu().tolist())
                if batch_no%10==0:
                    print("FB5_VALID_EVAL_PROGRESS",args.seed,batch_no,"/",len(valid_loader),flush=True)
        if any(len(v)!=35070 for v in ranks.values()):
            raise RuntimeError("STOP_VALID_QUERY_COUNT")
        byrel={}
        relation_ids=np.asarray(relids,dtype=np.int32)
        for rid in np.unique(relation_ids):
            sel=relation_ids==rid
            byrel[str(int(rid))]={
                arm:float(np.mean(1/np.asarray(rr,dtype=np.float64)[sel]))
                for arm,rr in ranks.items()}
        results.update({
            "status":"FB5_FULL_VALID_DCRCP16_PASS","seed":args.seed,
            "mode":"valid","checkpoint_sha256":meta["checkpoint_sha256"],
            "best_epoch":meta["best_epoch"],"best_raw_valid_mrr_at_checkpoint":meta["best_raw_valid_mrr"],
            "eval_cand_scale":cand_scale,"source_sha256":meta["model_sha256"],
            "split":"Canonical VALID 17535 triples, 35070 directed queries",
            "train_only_calibration":True,"test_access":"none",
            "max_probability_mass_error":mass_err,
            "metrics":{name:metrics(rr) for name,rr in ranks.items()},
            "per_relation_mrr":byrel
        })
        np.savez_compressed(out/"VALID_RANKS_ALL_9_ARMS.npz",
                            **{name:np.asarray(v,dtype=np.int32) for name,v in ranks.items()})
    flags=make_flags(args.seed,out,50,512,args.batch_size,0)
    flags.update({
        "--val_batch_size":str(args.batch_size),
        "--smoke_batches":"0",
        "--test_data_path":"/__FB15K237_TEST_FORBIDDEN__/test.tsv",
        "--test_result_json_path":"","--audit_init_path":"","--audit_init_json":"",
        "--weight_path":str(out/"UNUSED.pth"),
        "--record_file":str(out/"UNUSED.jsonl"),
        "--train_result_json_path":"","--valid_result_json_path":""
    })
    sys.argv=[MAIN_NAME]+[part for k,v in flags.items() for part in (k,str(v))]
    q.train=capture
    q.main()
    if not called[0] or results.get("status")!="FB5_FULL_VALID_DCRCP16_PASS":
        raise RuntimeError("STOP_EVALUATION_NOT_COMPLETE")
    (out/"VALID_DCRCP16_REPORT.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    print("FB5_FULL_VALID_DCRCP16_PASS",args.seed,
          json.dumps({name:row["MRR"] for name,row in results["metrics"].items()}),flush=True)
if __name__=="__main__":
    main()
