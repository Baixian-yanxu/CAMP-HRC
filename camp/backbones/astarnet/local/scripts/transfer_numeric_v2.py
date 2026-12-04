#!/usr/bin/env python3
"""A*Net HRC numerical verification v2. NEVER modifies old VALID/TEST results.

This is a post-TEST forensic audit. It fixes only algebraic no-op identities,
does not train, select checkpoints, tune hyperparameters or relabel queries.
"""
import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from easydict import EasyDict

from common import (
    ROOT, DATA_DIR, CONFIG_FILE, TEST_FILE, RUNS_DIR, SEEDS,
    read_json, write_json, sha256,
    require_single_visible_gpu, astarnet_repo, upstream_commit,
)
from clean_dataset import CleanWN18RR
from hrc_bridge import formal, prepare_env
from evaluation_helpers import max_mass_error
from transfer_eval import (
    make_queries, ground_truth, rank_filtered_mean_tie,
    metrics, EXPECTED_TRAIN_SHA, EXPECTED_VALID_SHA, EXPECTED_TEST_SHA,
)
from transfer_numeric_safe_v2 import exact_identity_safe_full

ARMS = ("M0_RAW", "M1_PRIOR16", "M5_FULL_OLD_REPLAY", "M5_FULL_NUMFIX_V2")
EPS = (1e-6, 1e-4)
META_STATUS = "ASTARNET_HRC_NUMERICAL_V2_"
EVALUATOR_SHA_FILES = (
    "scripts/transfer_numeric_v2.py", "scripts/transfer_numeric_safe_v2.py",
    "scripts/transfer_numeric_v2_summary.py", "scripts/start_transfer_numeric_v2.sh",
    "scripts/transfer_eval.py", "scripts/clean_dataset.py",
    "scripts/common.py", "scripts/hrc_bridge.py",
    "hrc/cardinality_calibration.py", "hrc/typed_role.py",
    "hrc/evaluation_helpers.py",
)


def rank_eps(scores, queries, truth, eps):
    """Only for precision *sensitivity*, never for official exact-tie metric."""
    v = np.asarray(scores, dtype=np.float64)
    result = np.zeros(len(queries), dtype=np.float64)
    for i, (h, r, t) in enumerate(queries):
        row = v[i].copy()
        gold = row[t]
        if not np.isfinite(gold):
            raise RuntimeError("NONFINITE_GOLD_IN_SENSITIVITY_CHECK")
        for other in truth.get((h, r), ()):
            if other != t:
                row[other] = -np.inf
        greater = np.count_nonzero(row > gold + eps)
        tied = np.count_nonzero(np.abs(row - gold) <= eps)
        result[i] = float(greater) + (float(tied) + 1.0) / 2.0
    return result


def group_metrics(ranks, active):
    arr = np.asarray(ranks, dtype=np.float64)
    return {"all": metrics(arr), "active": metrics(arr[active]),
            "inactive": metrics(arr[~active])}


def select_pilot_indices(queries, active, n_train_valid_rows):
    # Deterministic 4-stratum probe: active/inactive × tail/head queries.
    index = []
    for inverse in (False, True):
        start = n_train_valid_rows if inverse else 0
        stop = len(queries) if inverse else n_train_valid_rows
        for flag in (False, True):
            chosen = [
                i for i in range(start, stop)
                if bool(active[i]) == flag
            ][:16]
            if len(chosen) != 16:
                raise RuntimeError("PILOT_STRATUM_TOO_SMALL")
            index.extend(chosen)
    assert len(index) == 64
    return index


def run(args):
    if args.seed not in SEEDS:
        raise RuntimeError("SEED_NOT_PREREGISTERED")
    if args.batch_size != 1:
        raise RuntimeError("V2_AUDIT_REQUIRES_BATCH_SIZE_ONE_FOR_SCORE_PARITY")
    if sha256(DATA_DIR / "train.tsv") != EXPECTED_TRAIN_SHA:
        raise RuntimeError("TRAIN_SHA_MISMATCH")
    if sha256(DATA_DIR / "valid_filter.tsv") != EXPECTED_VALID_SHA:
        raise RuntimeError("VALID_SHA_MISMATCH")
    if sha256(TEST_FILE) != EXPECTED_TEST_SHA:
        raise RuntimeError("TEST_SHA_MISMATCH")
    if not (ROOT / "FROZEN_VALID_MANIFEST.json").is_file():
        raise RuntimeError("ORIGINAL_FROZEN_VALID_MANIFEST_MISSING")
    frozen = read_json(ROOT / "FROZEN_VALID_MANIFEST.json")
    if frozen.get("status") != "TRANSFER_FIVE_VALID_FROZEN_TEST_UNLOCKED":
        raise RuntimeError("FROZEN_VALID_STATUS_CHANGED")
    gpu, device = require_single_visible_gpu()

    run_dir = RUNS_DIR / ("seed_%d" % args.seed)
    meta_path = run_dir / "COMPLETE_VALID.json"
    state_path = run_dir / "backbone_state.pth"
    best_path = run_dir / "best.pth"
    olddir = run_dir / ("%s_transfer" % args.split)
    old_ranks_path = olddir / ("%s_RAW_FULL_RANKS.npz" % args.split.upper())
    old_report_path = olddir / ("%s_RAW_FULL_REPORT.json" % args.split.upper())
    newdir = run_dir / ("%s_numeric_audit_v2" % args.split)

    if not args.pilot and newdir.exists():
        raise RuntimeError("REFUSE_OVERWRITE_ORIGINAL_OR_V2_AUDIT_DIR")
    if not all(path.is_file() for path in
               (meta_path, state_path, best_path, old_ranks_path, old_report_path)):
        raise RuntimeError("MISSING_FROZEN_ORIGINAL_EVIDENCE")
    meta = read_json(meta_path)
    old_report = read_json(old_report_path)
    frozen_entry = frozen["seeds"][str(args.seed)]
    if (meta["seed"] != args.seed or meta["epochs_complete"] != 20
            or meta["status"] != "ASTARNET_CLEAN_VALID_TRAIN_PASS"):
        raise RuntimeError("TRAINING_METADATA_INVALID")
    if (sha256(state_path) != meta["backbone_state_sha256"] or
            sha256(best_path) != meta["checkpoint_sha256"]):
        raise RuntimeError("TRAINING_STATE_SHA_INVALID")
    if (frozen_entry["checkpoint_sha256"] != meta["checkpoint_sha256"] or
            frozen_entry["backbone_state_sha256"] != meta["backbone_state_sha256"]):
        raise RuntimeError("V2_STATE_NOT_ORIGINAL_FROZEN_STATE")
    if (old_report["seed"] != args.seed or
            old_report["status"] != "ASTARNET_TRANSFER_%s_RAW_FULL_PASS" %
            args.split.upper()):
        raise RuntimeError("ORIGINAL_REPORT_STATUS_MISMATCH")
    if (old_report["checkpoint_sha256"] != meta["checkpoint_sha256"] or
            old_report["backbone_state_sha256"] != meta["backbone_state_sha256"]):
        raise RuntimeError("ORIGINAL_EVAL_USED_DIFFERENT_BACKBONE")
    if args.split == "valid":
        if frozen_entry["valid_RAW_FULL_report_sha256"] != sha256(old_report_path):
            raise RuntimeError("ORIGINAL_VALID_REPORT_HASH_CHANGED")
        if frozen_entry["valid_RAW_FULL_ranks_sha256"] != sha256(old_ranks_path):
            raise RuntimeError("ORIGINAL_VALID_RANKS_HASH_CHANGED")

    with np.load(old_ranks_path, allow_pickle=False) as z:
        old_raw = np.asarray(z["M0_RAW"], dtype=np.float64)
        old_full_saved = np.asarray(z["M5_FULL"], dtype=np.float64)

    repo, util = astarnet_repo()
    if (upstream_commit(repo) != meta["astarnet_commit"] or
            sha256(CONFIG_FILE) != meta["config_sha256"]):
        raise RuntimeError("UPSTREAM_OR_CONFIG_CHANGED")
    dataset = CleanWN18RR(DATA_DIR, test_path=TEST_FILE,
                          include_test=(args.split == "test"))
    solver = util.build_solver(
        EasyDict(yaml.safe_load(CONFIG_FILE.read_text("utf-8"))), dataset
    )
    task = solver.model
    backbone = task.model
    load = backbone.load_state_dict(torch.load(state_path, map_location=device),
                                    strict=True)
    if load.missing_keys or load.unexpected_keys:
        raise RuntimeError("STRICT_LOAD_FAILED")
    if int(task.fact_graph.num_edge) != 86835:
        raise RuntimeError("FACT_GRAPH_TRAIN_ONLY_COUNT_MISMATCH")
    if not torch.equal(task.fact_graph.edge_list.cpu(),
                       dataset.graph.edge_list[:86835].cpu()):
        raise RuntimeError("FACT_GRAPH_TRAIN_ONLY_CONTENT_MISMATCH")
    if int(task.graph.num_edge) != (
        92583 if args.split == "test" else 89659
    ):
        raise RuntimeError("GRAPH_FILTER_CONTENT_COUNT_MISMATCH")
    task.eval()
    backbone.eval()

    # Same TRAIN-only calibration and original HRC equations as old evaluation.
    env = prepare_env()
    if int(env["active"].sum()) != 7 or int(env["stats"]["pos16_count"]) != 16259:
        raise RuntimeError("HRC_TRAIN_ONLY_DESIGN_MISMATCH")
    buffers = env["as_buffers"](device)
    role = torch.as_tensor(env["real_score"], dtype=torch.float32, device=device)

    if args.split == "valid":
        rows = dataset.valid_rows
        filter_rows = dataset.train_rows + dataset.valid_rows
        n_queries = 5648
    else:
        rows = dataset.test_rows
        filter_rows = dataset.train_rows + dataset.valid_rows + dataset.test_rows
        n_queries = 5848
    queries = make_queries(rows, dataset.entity2id, dataset.directed_relation2id)
    truth = ground_truth(filter_rows, dataset.entity2id, dataset.directed_relation2id)
    if len(queries) != n_queries or len(old_raw) != n_queries:
        raise RuntimeError("ORIGINAL_QUERY_COUNT_MISMATCH")

    active = np.asarray(env["active"], dtype=bool)[
        np.array([q[1] for q in queries], dtype=np.int64)
    ]
    if not (active.any() and (~active).any()):
        raise RuntimeError("NO_ACTIVE_OR_INACTIVE_QUERY")
    indices = (select_pilot_indices(queries, active, len(rows)) if args.pilot
               else range(n_queries))
    all_ids = torch.arange(40943, dtype=torch.long, device=device).view(1, -1)

    scores_rank = {name: [] for name in ARMS}
    scores_eps = {
        ("M0_RAW", ep): [] for ep in EPS
    } | {
        ("M5_FULL_NUMFIX_V2", ep): [] for ep in EPS
    }
    observations = {
        "fp16_rank_changed_active": 0,
        "full_rank_changed_active": 0,
        "fp16_rank_changed_inactive": 0,
        "full_rank_changed_inactive": 0,
        "old_full_saved_replay_differences": 0,
        "old_full_recompute_inactive_rank_changes": 0,
        "raw_gold_tie_ge_1000": 0,
        "active_fp16_gold_abs_shift_gt_1e-4": 0,
        "active_full_gold_abs_shift_gt_1e-4": 0,
        "max_mass_error": 0.0,
        "original_inactive_full_max_abs_logit_error": 0.0,
        "uniform_cell_candidates": 0,
        "nonuniform_cell_candidates": 0,
    }
    top_tie_examples = []
    started = time.monotonic()

    with torch.no_grad():
        for step, index in enumerate(indices):
            h, r, t = queries[index]
            heads = torch.tensor([h], dtype=torch.long, device=device)
            relations = torch.tensor([r], dtype=torch.long, device=device)
            tails = torch.tensor([t], dtype=torch.long, device=device)
            raw = backbone(
                task.fact_graph,
                heads[:, None].expand_as(all_ids),
                all_ids,
                relations[:, None].expand_as(all_ids),
                all_loss=None, metric=None,
            )
            if (raw.shape != (1, 40943) or raw.dtype != torch.float32 or
                    not bool(torch.isfinite(raw).all())):
                raise RuntimeError("BAD_RAW_ASTARNET_SCORE")
            prior, _ = formal.apply_16(raw, heads, relations, tails,
                                       False, buffers)
            safe, original, info = exact_identity_safe_full(
                raw, prior, relations, buffers, role,
                env["cell_normalized"],
            )
            observations["uniform_cell_candidates"] += info["uniform_cell_candidates"]
            observations["nonuniform_cell_candidates"] += info["nonuniform_cell_candidates"]
            error = max_mass_error(prior, safe, relations, buffers["cell16"], 16)
            observations["max_mass_error"] = max(
                observations["max_mass_error"], error)
            if observations["max_mass_error"] >= 3e-6:
                raise RuntimeError("HRC_ROLE_CELL_MASS_CONSERVATION_FAILED")

            if not bool(active[index]):
                if not torch.equal(raw, prior):
                    raise RuntimeError("INACTIVE_FP16_SCORE_CHANGED")
                if not torch.equal(safe, raw.to(torch.float64)):
                    raise RuntimeError("INACTIVE_FULL_SCORE_CHANGED")
                olderr = float((original - raw.to(torch.float64)).abs().max())
                observations["original_inactive_full_max_abs_logit_error"] = max(
                    observations["original_inactive_full_max_abs_logit_error"], olderr
                )

            # Independent repeated calculation on representative queries,
            # with exactly the same pretrained backbone scores.
            if args.pilot and step < 16:
                safe2, _, _ = exact_identity_safe_full(
                    raw, prior, relations, buffers, role,
                    env["cell_normalized"],
                )
                vv = rank_filtered_mean_tie(
                    safe.cpu().numpy(), [queries[index]], truth
                )
                vv2 = rank_filtered_mean_tie(
                    safe2.cpu().numpy(), [queries[index]], truth
                )
                if not np.array_equal(vv, vv2):
                    raise RuntimeError(
                        "PILOT_SAME_INPUT_DIFFERENT_NUMERIC_SAFE_RANK_AT_%d" %
                        index
                    )

            batch = [queries[index]]
            v = {
                "M0_RAW": raw.detach().cpu().numpy(),
                "M1_PRIOR16": prior.detach().cpu().numpy(),
                "M5_FULL_OLD_REPLAY": original.detach().cpu().numpy(),
                "M5_FULL_NUMFIX_V2": safe.detach().cpu().numpy(),
            }
            ranks = {}
            for arm in ARMS:
                val = float(rank_filtered_mean_tie(v[arm], batch, truth)[0])
                scores_rank[arm].append(val)
                ranks[arm] = val

            if ranks["M0_RAW"] != old_raw[index]:
                raise RuntimeError(
                    "STOP_RAW_RANK_NOT_REPRODUCIBLE seed=%d split=%s "
                    "query=%d old=%.5f now=%.5f" %
                    (args.seed, args.split, index, old_raw[index],
                     ranks["M0_RAW"])
                )

            if ranks["M5_FULL_OLD_REPLAY"] != old_full_saved[index]:
                observations["old_full_saved_replay_differences"] += 1
            if not active[index] and ranks["M5_FULL_OLD_REPLAY"] != ranks["M0_RAW"]:
                observations["old_full_recompute_inactive_rank_changes"] += 1
            if active[index]:
                observations["fp16_rank_changed_active"] += (
                    ranks["M1_PRIOR16"] != ranks["M0_RAW"]
                )
                observations["full_rank_changed_active"] += (
                    ranks["M5_FULL_NUMFIX_V2"] != ranks["M0_RAW"]
                )
            else:
                observations["fp16_rank_changed_inactive"] += (
                    ranks["M1_PRIOR16"] != ranks["M0_RAW"]
                )
                observations["full_rank_changed_inactive"] += (
                    ranks["M5_FULL_NUMFIX_V2"] != ranks["M0_RAW"]
                )

            for ep in EPS:
                for arm in ("M0_RAW", "M5_FULL_NUMFIX_V2"):
                    scores_eps[(arm, ep)].append(
                        float(rank_eps(v[arm], batch, truth, ep)[0])
                    )

            raw_row = v["M0_RAW"][0]
            raw_ties = int(np.count_nonzero(raw_row == raw_row[t]))
            observations["raw_gold_tie_ge_1000"] += (raw_ties >= 1000)
            if active[index]:
                if abs(float(v["M1_PRIOR16"][0, t]) -
                       float(v["M0_RAW"][0, t])) > 1e-4:
                    observations["active_fp16_gold_abs_shift_gt_1e-4"] += 1
                if abs(float(v["M5_FULL_NUMFIX_V2"][0, t]) -
                       float(v["M0_RAW"][0, t])) > 1e-4:
                    observations["active_full_gold_abs_shift_gt_1e-4"] += 1
            if raw_ties >= 1000 and len(top_tie_examples) < 15:
                top_tie_examples.append({
                    "index": int(index), "relation_id": int(r),
                    "active": bool(active[index]), "raw_gold_ties": raw_ties,
                    "raw_rank": ranks["M0_RAW"],
                    "prior_rank": ranks["M1_PRIOR16"],
                    "safe_full_rank": ranks["M5_FULL_NUMFIX_V2"],
                    "old_full_rank_saved": float(old_full_saved[index]),
                })

            if (step == 0 or (step + 1) % 100 == 0 or
                    step == len(indices) - 1):
                print(
                    "NUMERIC_V2_PROGRESS SEED=%d SPLIT=%s QUERIES=%d/%d "
                    "MASS_ERR=%.3e OLD_DRIFT=%d" %
                    (args.seed, args.split, step + 1, len(indices),
                     observations["max_mass_error"],
                     observations["old_full_saved_replay_differences"]),
                    flush=True,
                )

    ranks_all = {
        k: np.asarray(v, dtype=np.float64)
        for k, v in scores_rank.items()
    }
    eps_all = {
        "%s_EPS_%.0e" % (name, e): np.asarray(v, dtype=np.float64)
        for (name, e), v in scores_eps.items()
    }
    act = active[list(indices)]
    for v in list(ranks_all.values()) + list(eps_all.values()):
        if not (len(v) == len(indices) and np.isfinite(v).all()
                and (v >= 1).all() and (v <= 40943).all()):
            raise RuntimeError("NUMERIC_V2_INVALID_RANK_VECTOR")
    if observations["fp16_rank_changed_inactive"] != 0:
        raise RuntimeError("INACTIVE_FP16_RANK_NOT_IDENTITY")
    if observations["full_rank_changed_inactive"] != 0:
        raise RuntimeError("INACTIVE_FULL_RANK_NOT_IDENTITY")

    report = {
        "status": META_STATUS + args.split.upper() +
                  ("_PILOT_PASS" if args.pilot else "_PASS"),
        "audit_type": "post_test_numerical_invariant_correction",
        "pilot": bool(args.pilot),
        "split": args.split,
        "seed": args.seed,
        "gpu": gpu,
        "queried": len(indices),
        "full_split_queries": n_queries,
        "active_count": int(act.sum()),
        "inactive_count": int((~act).sum()),
        "score_fix": "inactive raw identity; role-uniform cell prior identity",
        "original_hrc_coefficients_modified": False,
        "model_weights_modified": False,
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "backbone_state_sha256": meta["backbone_state_sha256"],
        "old_report_sha256": sha256(old_report_path),
        "old_ranks_sha256": sha256(old_ranks_path),
        "source_hashes": {k: sha256(ROOT / k) for k in EVALUATOR_SHA_FILES},
        "metrics": {
            arm: group_metrics(vec, act)
            for arm, vec in ranks_all.items()
        },
        "eps_sensitivity": {
            name: group_metrics(vec, act) for name, vec in eps_all.items()
        },
        "observations": observations,
        "large_raw_tie_examples": top_tie_examples,
        "raw_rank_exact_replay_pass": True,
        "wall_seconds": round(time.monotonic() - started, 3),
    }

    print("NUMERIC_V2_RESULT_SUMMARY",
          json.dumps({
              arm: {part: {
                  "MR": report["metrics"][arm][part]["MR"],
                  "MRR": report["metrics"][arm][part]["MRR"],
              } for part in ("all", "active", "inactive")}
              for arm in ARMS
          }, ensure_ascii=False), flush=True)
    print("NUMERIC_V2_DIAGNOSTICS",
          json.dumps(observations, ensure_ascii=False), flush=True)

    if args.pilot:
        marker_path = ROOT / "logs" / "NUMERIC_V2_PILOT_PASS.json"
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        if marker_path.exists():
            raise RuntimeError("NUMERIC_V2_PILOT_MARKER_ALREADY_EXISTS")
        write_json(marker_path, {
            "status": "ASTARNET_NUMERIC_V2_VALID_PILOT_PASS",
            "seed": args.seed,
            "pilot_queries": len(indices),
            "split": "valid",
            "source_hashes": report["source_hashes"],
            "inactive_rank_identity_pass": True,
            "raw_rank_exact_replay_pass": True,
            "old_results_modified": False,
            "test_queries_accessed": False,
        })
    if not args.pilot:
        newdir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=run_dir,
                                         prefix=".%s_numeric_v2_tmp_" %
                                         args.split) as t:
            path = Path(t)
            write_json(path / ("%s_NUMERIC_V2_REPORT.json" %
                               args.split.upper()), report)
            np.savez_compressed(
                path / ("%s_NUMERIC_V2_RANKS.npz" % args.split.upper()),
                **ranks_all, **eps_all,
            )
            os.rename(str(path), str(newdir))

    print("ASTARNET_NUMERIC_V2_%s_%s_PASS" %
          (args.split.upper(), "PILOT" if args.pilot else "COMPLETE"),
          flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", choices=("valid", "test"), required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
