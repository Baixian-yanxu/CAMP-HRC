#!/usr/bin/env python3
# CPU-only: Post-hoc four-type WN18RR VALID analysis of frozen native4D RAW/FULL ranks.
# Reads TRAIN to determine relation types, Clean VALID for query order, frozen 15-seed ranks.
# NEVER touches TEST and NEVER mutates model weights, checkpoints or previous reports.
"""Analyze native-4D relation-type MRR/Hits per seed and RAW→FULL paired gains.

Run in CAMP_WN18RR_NATIVE4D_15SEED after all 15 VALID reports complete.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parent
TYPES = ("1-1","1-N","N-1","N-N")
SEEDS = tuple(range(57,72))
EXPECTED_HASHES = {
    "train.tsv":"038612e783c215ee5f3ca9fbfca27b8d0739be1028fe4ee7c174aecf0b83d5df",
    "valid_filter.tsv":"d52fd1af091ece91e3e762d89af6e0db5a60e4b0a0b96dabcf057bd4514ff008",
}

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda:stream.read(4<<20),b""):
            h.update(part)
    return h.hexdigest()

def triples(path):
    out=[]
    with Path(path).open(encoding="utf-8") as stream:
        for number,line in enumerate(stream,1):
            t=line.rstrip("\r\n").split("\t")
            if len(t)!=3 or any(not x for x in t):
                raise RuntimeError(f"STOP_BAD_TRIPLE_{path.name}_LINE_{number}")
            out.append(tuple(t))
    return out

def relation_dictionary(path):
    with Path(path).open(encoding="utf-8") as stream:
        values=[x.strip() for x in stream]
    if len(values)!=22 or len(set(values))!=22 or not all(values):
        raise RuntimeError("STOP_BAD_RELATION_DICTIONARY")
    return dict(zip(values,range(len(values))))

def build_relation_types(train, relations):
    """Exact 4D model rule: average distinct tails/heads threshold of 1.5."""
    head_to_tails={r:defaultdict(set) for r in relations}
    tail_to_heads={r:defaultdict(set) for r in relations}
    for h,r,t in train:
        for hh,rr,tt in ((h,r,t),(t,"be"+r,h)):
            if rr not in relations:
                raise RuntimeError("STOP_TRAIN_RELATION_UNKNOWN "+rr)
            head_to_tails[rr][hh].add(tt)
            tail_to_heads[rr][tt].add(hh)
    type_id={}
    for r in relations:
        hs=head_to_tails[r]; ts=tail_to_heads[r]
        tph=(sum(len(x) for x in hs.values()) / len(hs)) if hs else 0.
        hpt=(sum(len(x) for x in ts.values()) / len(ts)) if ts else 0.
        type_id[r]=int(tph>=1.5)+2*int(hpt>=1.5)
    return type_id

def derive_query_types(train, valid, relation_names):
    rtypes=build_relation_types(train,relation_names)
    relcount={k:sum(v==k for v in rtypes.values()) for k in range(4)}
    if [relcount[k] for k in range(4)] != [4,7,7,4]:
        raise RuntimeError("STOP_WN4D_RELATION_TYPE_COUNTS")
    # Under model code: all original VALID triples followed by all inverses.
    directed = list(valid)+[(t,"be"+r,h) for h,r,t in valid]
    q_rel=[]
    groups=[]
    for h,r,t in directed:
        if r not in rtypes:
            raise RuntimeError("STOP_VALID_RELATION_UNSEEN "+r)
        q_rel.append(relation_names[r])
        groups.append(rtypes[r])
    if len(groups)!=5648 or set(groups)!={0,1,2,3}:
        raise RuntimeError("STOP_INVALID_WN_VALID_QUERY_TYPES")
    return (np.asarray(groups,dtype=np.int8),np.asarray(q_rel,dtype=np.int16),
            rtypes,relcount)

def rank_metrics(x):
    arr=np.asarray(x,dtype=np.int64)
    if not arr.size or not bool(np.isfinite(arr).all()) or np.any(arr<1) or np.any(arr>40943):
        raise RuntimeError("STOP_INVALID_RANKS")
    return {
        "MRR":float(np.mean(1.0/arr)),
        "Hits@1":float(np.mean(arr<=1)),
        "Hits@3":float(np.mean(arr<=3)),
        "Hits@10":float(np.mean(arr<=10))
    }

def analyze_one(seed, root, groups, qrel):
    report_path=root/f"runs/VALID_DCRCP16_seed{seed}/VALID_DCRCP16_REPORT.json"
    rank_path=root/f"runs/VALID_DCRCP16_seed{seed}/VALID_RANKS_ALL_9_ARMS.npz"
    complete=root/f"runs/FORMAL_seed{seed}/COMPLETE_VALID.json"
    if not all(p.is_file() for p in (report_path,rank_path,complete)):
        return None
    report=json.loads(report_path.read_text(encoding="utf-8"))
    meta=json.loads(complete.read_text(encoding="utf-8"))
    if (report.get("status")!="WN15_FULL_VALID_DCRCP16_PASS"
        or report.get("seed")!=seed or report.get("mode")!="valid"
        or report.get("test_access")!="none"
        or report.get("checkpoint_sha256")!=meta.get("checkpoint_sha256")
        or meta.get("mode")!="formal" or meta.get("epochs_complete")!=50
        or meta.get("seed")!=seed):
        raise RuntimeError(f"STOP_BAD_SEED_PROVENANCE_{seed}")
    with np.load(rank_path,allow_pickle=False) as data:
        if not {"M0_RAW","M5_FULL"}.issubset(data.files):
            raise RuntimeError(f"STOP_MISSING_RAW_FULL_RANKS_{seed}")
        raw=np.asarray(data["M0_RAW"],dtype=np.int64)
        full=np.asarray(data["M5_FULL"],dtype=np.int64)
    if raw.shape!=(5648,) or full.shape!=(5648,):
        raise RuntimeError(f"STOP_WRONG_RANK_SHAPE_{seed}")
    checks=[("M0_RAW",raw),("M5_FULL",full)]
    for label,array in checks:
        observed=rank_metrics(array)
        stored=report["metrics"][label]
        for k in observed:
            if abs(observed[k]-float(stored[k]))>1e-11:
                raise RuntimeError(f"STOP_RANK_REPORT_MISMATCH_{seed}_{label}_{k}")
        # Stronger assertion: per-relation MRR must agree with independently
        # reconstructed directed query order. Detects shifted rank files.
        per_rel=report["per_relation_mrr"]
        for rid in np.unique(qrel):
            selected=qrel==rid
            ref=float(per_rel[str(int(rid))][label])
            actual=rank_metrics(array[selected])["MRR"]
            if abs(actual-ref)>1e-11:
                raise RuntimeError(f"STOP_QUERY_ORDER_MISMATCH_{seed}_{label}_{rid}")
    result={}
    for t,name in enumerate(TYPES):
        index=groups==t
        a=rank_metrics(raw[index]); b=rank_metrics(full[index])
        result[name]={
            "n_queries":int(index.sum()),
            "RAW":a,"FULL":b,
            "paired_gain_mrr":float(np.mean(1.0/full[index]-1.0/raw[index]))
        }
        if abs(result[name]["paired_gain_mrr"] - (b["MRR"]-a["MRR"])) > 1e-11:
            raise RuntimeError("STOP_PAIRED_DELTA_MISMATCH")
    return result

def summarize(results,groups,rtypes,relation_counts):
    if len(results)!=len(SEEDS):raise RuntimeError("STOP_INCOMPLETE_15_SEEDS")
    table={}
    for group in TYPES:
        entries=[results[s][group] for s in SEEDS]
        n={x["n_queries"] for x in entries}
        if len(n)!=1: raise RuntimeError("STOP_QUERY_COUNT_INCONSISTENT")
        table[group]={
            "n_queries":next(iter(n)),
            "RAW_mean_MRR":statistics.fmean(x["RAW"]["MRR"] for x in entries),
            "RAW_sd_MRR":statistics.stdev(x["RAW"]["MRR"] for x in entries),
            "FULL_mean_MRR":statistics.fmean(x["FULL"]["MRR"] for x in entries),
            "FULL_sd_MRR":statistics.stdev(x["FULL"]["MRR"] for x in entries),
            "paired_gain_mean_MRR":statistics.fmean(x["paired_gain_mrr"] for x in entries),
            "paired_gain_sd_MRR":statistics.stdev(x["paired_gain_mrr"] for x in entries)
        }
    return {
        "status":"WN15_FOUR_RELATION_TYPES_VALID_ONLY_COMPLETE",
        "split":"Clean VALID; 2824 original triples + 2824 inverse queries",
        "split_read":"TRAIN and Clean VALID only; TEST never accessed",
        "seeds":list(SEEDS),
        "relations_by_type":{TYPES[k]:int(relation_counts[k]) for k in range(4)},
        "queries_by_type":{TYPES[k]:int(np.count_nonzero(groups==k)) for k in range(4)},
        "type_assignments":rtypes,
        "group_metrics":table,
        "per_seed":{str(seed):results[seed] for seed in SEEDS},
        "definitions":{
            "type":"TRAIN-only directed relation average unique tails/heads >= 1.5",
            "RAW":"M0_RAW original native4D checkpoint logits",
            "FULL":"M5_FULL native4D checkpoint + train-only FP-PH16 + Typed-Role",
            "checkpoint_selection":"RAW Clean VALID MRR",
            "std":"unbiased sample standard deviation over 15 independent training seeds"
        }
    }

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--out",type=Path,required=True,
                        help="New results prefix; emits .json, .csv, .tex; must not exist")
    args=parser.parse_args(argv)
    root=args.root.expanduser().resolve()
    source=root/"backbone/data/WN18RR"
    for name,hashval in EXPECTED_HASHES.items():
        if digest(source/name)!=hashval:
            raise RuntimeError("STOP_DATA_HASH_MISMATCH_"+name)
    train=triples(source/"train.tsv")
    valid=triples(source/"valid_filter.tsv")
    if len(train)!=86835 or len(valid)!=2824:
        raise RuntimeError("STOP_DATA_SIZE_MISMATCH")
    relations=relation_dictionary(source/"reverse_relations.txt")
    groups,qrel,rtypes,rcount=derive_query_types(train,valid,relations)
    all_results={}
    for seed in SEEDS:
        result=analyze_one(seed,root,groups,qrel)
        if result is None:
            print("NOT_READY_SEED",seed)
        else:
            all_results[seed]=result
            print("RELATION_TYPE_SEED_PASS",seed,flush=True)
    result=summarize(all_results,groups,rtypes,rcount)
    dest=args.out.expanduser().resolve()
    target=[dest.with_suffix(x) for x in (".json",".csv",".tex")]
    if any(p.exists() for p in target):
        raise RuntimeError("STOP_OUTPUT_EXISTS_NO_OVERWRITE")
    dest.parent.mkdir(parents=True,exist_ok=True)
    # Save to temporary files and rename only after all data verified.
    (dest.with_suffix(".json")).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    with (dest.with_suffix(".csv")).open("x",encoding="utf-8",newline="") as fh:
        writer=csv.writer(fh)
        writer.writerow(["Relation Type","Directed Queries","RAW Mean MRR","RAW SD",
                         "FULL Mean MRR","FULL SD","Paired Gain Mean","Paired Gain SD"])
        for name in TYPES:
            x=result["group_metrics"][name]
            writer.writerow([name,x["n_queries"],x["RAW_mean_MRR"],x["RAW_sd_MRR"],
                             x["FULL_mean_MRR"],x["FULL_sd_MRR"],
                             x["paired_gain_mean_MRR"],x["paired_gain_sd_MRR"]])
    with (dest.with_suffix(".tex")).open("x",encoding="utf-8") as fh:
        fh.write("% Clean VALID (not TEST). 15 independent seeds 57--71.\n")
        fh.write(r"\begin{tabular}{lrrrr}"+"\n")
        fh.write(r"\hline"+"\n")
        fh.write(r"Model & 1--1 & 1--N & N--1 & N--N \\"+"\n")
        fh.write(r"\hline"+"\n")
        for label,prefix in [("CAMP 4D RAW","RAW"),("CAMP 4D + DCRCP16","FULL")]:
            s=[f'{result["group_metrics"][t][prefix+"_mean_MRR"]:.4f}'
               for t in TYPES]
            fh.write(label+" & "+" & ".join(s)+r" \\"+"\n")
        fh.write(r"\hline"+"\n")
        fh.write(r"\end{tabular}"+"\n")
    print("WN15_FOUR_RELATION_TYPES_VALID_ONLY_COMPLETE",str(dest),flush=True)

if __name__=="__main__":
    main()
