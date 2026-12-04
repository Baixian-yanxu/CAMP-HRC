#!/usr/bin/env python3
"""Verify and summarize all 5 post-TEST NUMERICAL V2 audit pairs (read-only inputs)."""
import json
import hashlib
from pathlib import Path
import numpy as np

from common import ROOT, RUNS_DIR, SEEDS, read_json, write_json, sha256

ARM_RAW = "M0_RAW"
ARM_PRIOR = "M1_PRIOR16"
ARM_OLD = "M5_FULL_OLD_REPLAY"
ARM_SAFE = "M5_FULL_NUMFIX_V2"
ARMS = (ARM_RAW, ARM_PRIOR, ARM_OLD, ARM_SAFE)
METRICS = ("MRR", "MR", "Hits@1", "Hits@3", "Hits@10")


def check(condition, message):
    if not condition:
        raise RuntimeError("NUMERIC_V2_SUMMARY_STOP: " + message)


def metric_from_rank(a):
    ranks = np.asarray(a, dtype=np.float64)
    return {"MRR": float(np.mean(1.0/ranks)),
            "MR": float(ranks.mean()),
            "Hits@1": float(np.mean(ranks<=1)),
            "Hits@3": float(np.mean(ranks<=3)),
            "Hits@10": float(np.mean(ranks<=10))}


def main():
    manifest_path = ROOT/"FROZEN_VALID_MANIFEST.json"
    check(manifest_path.is_file(), "ORIGINAL_FREEZE_MISSING")
    frozen = read_json(manifest_path)
    check(frozen["status"]=="TRANSFER_FIVE_VALID_FROZEN_TEST_UNLOCKED",
          "ORIGINAL_FREEZE_INVALID")

    all_reports = {"valid":{}, "test":{}}
    raw_mrr_replay = {}
    original_report_sha = {}
    common_source_hashes = None
    for split in ("valid","test"):
        expected = 5648 if split=="valid" else 5848
        for seed in SEEDS:
            run=RUNS_DIR/("seed_%d"%seed)
            audit=run/("%s_numeric_audit_v2"%split)
            report_path=audit/("%s_NUMERIC_V2_REPORT.json"%split.upper())
            rank_path=audit/("%s_NUMERIC_V2_RANKS.npz"%split.upper())
            old_path=run/("%s_transfer"%split)/("%s_RAW_FULL_RANKS.npz"%split.upper())
            check(all(x.is_file() for x in (report_path,rank_path,old_path)),
                  "MISSING_AUDIT_OUTPUT_%s_%s"%(split,seed))
            report=read_json(report_path)
            entry=frozen["seeds"][str(seed)]
            check(report["status"]=="ASTARNET_HRC_NUMERICAL_V2_%s_PASS"%split.upper(),
                  "WRONG_AUDIT_STATUS_%s_%s"%(split,seed))
            check(report["seed"]==seed and report["split"]==split and
                  not report["pilot"] and report["queried"]==expected,
                  "WRONG_AUDIT_SIZE_%s_%s"%(split,seed))
            check(report["checkpoint_sha256"]==entry["checkpoint_sha256"],
                  "DIFFERENT_CKPT_%s_%s"%(split,seed))
            check(report["backbone_state_sha256"]==entry["backbone_state_sha256"],
                  "DIFFERENT_BACKBONE_%s_%s"%(split,seed))
            check(report["old_ranks_sha256"]==sha256(old_path),
                  "ORIGINAL_RANKS_CHANGED_%s_%s"%(split,seed))
            old_report=run/("%s_transfer"%split)/("%s_RAW_FULL_REPORT.json"%split.upper())
            check(report["old_report_sha256"]==sha256(old_report),
                  "ORIGINAL_REPORT_CHANGED_%s_%s"%(split,seed))
            for name,digest in report["source_hashes"].items():
                check(sha256(ROOT/name)==digest,"CODE_CHANGED_AFTER_RUN_"+name)
            if common_source_hashes is None:
                common_source_hashes=report["source_hashes"]
            check(common_source_hashes==report["source_hashes"],
                  "INCONSISTENT_NUMERIC_AUDIT_CODE_ACROSS_SEEDS")
            obs=report["observations"]
            check(obs["full_rank_changed_inactive"]==0 and
                  obs["fp16_rank_changed_inactive"]==0,
                  "INACTIVE_RANK_CHANGED_%s_%s"%(split,seed))
            check(obs["max_mass_error"]<3e-6,
                  "MASS_ERROR_TOO_LARGE_%s_%s"%(split,seed))
            check(report["raw_rank_exact_replay_pass"],
                  "RAW_REPLAY_NOT_PASSED_%s_%s"%(split,seed))
            with np.load(rank_path,allow_pickle=False) as z:
                for arm in ARMS:
                    v=np.asarray(z[arm],dtype=np.float64)
                    check(v.shape==(expected,) and np.isfinite(v).all(),
                          "BAD_RANK_VECTOR_%s_%s_%s"%(split,seed,arm))
                    m=metric_from_rank(v)
                    for key,val in m.items():
                        check(abs(val-report["metrics"][arm]["all"][key])<1e-9,
                              "SAVED_METRIC_NOT_FROM_RANK_%s_%s_%s_%s" %
                              (split,seed,arm,key))
                    if arm==ARM_RAW:
                        with np.load(old_path,allow_pickle=False) as old:
                            check(np.array_equal(v,old["M0_RAW"]),
                                  "RAW_RANKS_NOT_IDENTICAL_TO_ORIGINAL_%s_%s"%
                                  (split,seed))
                # Strong gold-rank invariance on the inactive query subset.
                # Build exact query order as forward, then inverse, independently.
                from collections import defaultdict
                entities=ROOT/"data"/"WN18RR"
                directed=(entities/"reverse_relations.txt").read_text().splitlines()
                r2id={r:i for i,r in enumerate(directed)}
                originals = entities/"valid_filter.tsv" if split=="valid" else ROOT/"test_sealed"/"test_filter.tsv"
                triples=[line.strip().split("\t") for line in originals.read_text().splitlines()]
                # Reuse expected TRAIN-only activated relation IDs verified independently.
                active_ids={0,1,9,10,14,15,18}
                active_mask=np.isin(
                    [r2id[r] for h,r,t in triples]+
                    [r2id["be"+r] for h,r,t in triples],list(active_ids)
                )
                check(len(active_mask)==expected,
                      "QUERY_ORDER_OR_RELATION_MAPPING_ERROR")
                check(np.array_equal(z[ARM_RAW][~active_mask],
                                     z[ARM_SAFE][~active_mask]),
                      "INACTIVE_RANK_VECTOR_NOT_IDENTICAL_%s_%s"%(split,seed))
                check(np.array_equal(z[ARM_RAW][~active_mask],
                                     z[ARM_PRIOR][~active_mask]),
                      "INACTIVE_PRIOR_VECTOR_NOT_IDENTICAL_%s_%s"%(split,seed))
            all_reports[split][seed]=report
            original_report_sha["%s_%s"%(split,seed)]=sha256(old_report)
            print("AUDIT_V2_VERIFIED",split,seed,"RAW_MRR",
                  report["metrics"][ARM_RAW]["all"]["MRR"],
                  "SAFE_FULL_MRR",report["metrics"][ARM_SAFE]["all"]["MRR"],
                  "SAFE_FULL_MR",report["metrics"][ARM_SAFE]["all"]["MR"],
                  flush=True)

    summaries={}
    for split in ("valid","test"):
        split_report=all_reports[split]
        rows={}
        for arm in ARMS:
            metrics={}
            for m in METRICS:
                vals=np.asarray([
                    split_report[s]["metrics"][arm]["all"][m] for s in SEEDS
                ],dtype=np.float64)
                metrics[m]={
                    "mean":float(vals.mean()),
                    "sample_sd":float(vals.std(ddof=1)),
                    "per_seed":{str(s):float(vals[i]) for i,s in enumerate(SEEDS)},
                }
            rows[arm]=metrics
        paired={}
        for arm in (ARM_PRIOR, ARM_OLD, ARM_SAFE):
            cols={}
            for metric in METRICS:
                delta=np.asarray([
                    split_report[s]["metrics"][arm]["all"][metric]
                    -split_report[s]["metrics"][ARM_RAW]["all"][metric]
                    for s in SEEDS
                ],dtype=np.float64)
                cols[metric]={"mean":float(delta.mean()),
                              "sample_sd":float(delta.std(ddof=1)),
                              "per_seed":{str(s):float(delta[i])
                                          for i,s in enumerate(SEEDS)}}
            paired[arm]=cols
        groups={}
        for group in ("active","inactive"):
            groups[group]={}
            for arm in (ARM_RAW,ARM_PRIOR,ARM_SAFE):
                values=np.array([
                    split_report[s]["metrics"][arm][group]["MR"]
                    for s in SEEDS],dtype=float)
                groups[group][arm+"_MR_mean"]=float(values.mean())
        eps={}
        for value in ("1e-06","1e-04"):
            for arm in (ARM_RAW,ARM_SAFE):
                name="%s_EPS_%s"%(arm,value)
                vals=np.asarray([
                    split_report[s]["eps_sensitivity"][name]["all"]["MR"]
                    for s in SEEDS],dtype=float)
                eps[name]={"mean_MR":float(vals.mean()),
                           "sample_sd_MR":float(vals.std(ddof=1))}
        summaries[split]={
            "metrics":rows,"paired":paired,"per_group":groups,
            "eps_sensitivity":eps,
            "count_nonidentity_queries_inactive":sum(
                all_reports[split][s]["observations"]["full_rank_changed_inactive"]
                for s in SEEDS
            ),
            "old_full_replay_rank_mismatch_count":sum(
                all_reports[split][s]["observations"]["old_full_saved_replay_differences"]
                for s in SEEDS
            ),
        }

    out=ROOT/"ASTARNET_POSTTEST_NUMERICAL_V2_AUDIT_SUMMARY.json"
    if out.exists():
        raise RuntimeError("REFUSE_OVERWRITE_V2_AUDIT_SUMMARY")
    report={
        "status":"ASTARNET_POSTTEST_NUMERICAL_V2_FIVE_SEED_AUDIT_PASS",
        "disclosure":"Diagnostic correction after original TEST was already run; not a preregistered new method or an independent blind TEST.",
        "method":"Same A*Net checkpoint, TRAIN-only calibration, fixed HRC coefficients; algebraic inactive and uniform-cell identity enforcement.",
        "seeds":list(SEEDS),
        "splits":summaries,
        "source_sha256":common_source_hashes,
        "original_frozen_valid_manifest_sha256":sha256(manifest_path),
        "original_report_sha256":original_report_sha,
        "hints":"Inspect eps1e-6 and eps1e-4 sensitivity and active/prior/full decomposition before attributing MR improvement.",
    }
    write_json(out,report)
    print("ASTARNET_POSTTEST_NUMERICAL_V2_FIVE_SEED_AUDIT_PASS",flush=True)
    for split in ("valid","test"):
        print("\nSPLIT:",split)
        for arm in (ARM_RAW,ARM_PRIOR,ARM_OLD,ARM_SAFE):
            m=summaries[split]["metrics"][arm]
            print(arm,"MRR",m["MRR"]["mean"],"MR",m["MR"]["mean"],
                  "Hits@1",m["Hits@1"]["mean"],"Hits@3",m["Hits@3"]["mean"],
                  "Hits@10",m["Hits@10"]["mean"])
        print("SAFE_FULL_PAIRED_MR",
              json.dumps(summaries[split]["paired"][ARM_SAFE]["MR"],indent=2))
        print("ACTIVE_INACTIVE_MR",json.dumps(summaries[split]["per_group"]))
        print("EPS_SENSITIVITY",json.dumps(summaries[split]["eps_sensitivity"]))


if __name__=="__main__":
    main()
