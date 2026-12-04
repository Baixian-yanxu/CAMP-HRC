#!/usr/bin/env python3
"""Frozen-backbone cross-backbone transfer: RAW vs HRC FULL only.

No backbone training, no model selection, no TEST access before VALID freeze.
"""
import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml
from easydict import EasyDict

from common import (
    ROOT, DATA_DIR, TEST_FILE, CONFIG_FILE, RUNS_DIR, SEEDS,
    sha256, write_json, read_json, require_single_visible_gpu,
    astarnet_repo, upstream_commit,
)
from clean_dataset import CleanWN18RR
from hrc_bridge import prepare_env, formal
from evaluation_helpers import max_mass_error

ARMS = ("M0_RAW", "M5_FULL")
EXPECTED_TEST_SHA = "3a02fae810e33d05930996eca1edf5529c5f5c4af98d736339051087b677e412"
EXPECTED_TRAIN_SHA = "038612e783c215ee5f3ca9fbfca27b8d0739be1028fe4ee7c174aecf0b83d5df"
EXPECTED_VALID_SHA = "d52fd1af091ece91e3e762d89af6e0db5a60e4b0a0b96dabcf057bd4514ff008"


def make_queries(rows, entity2id, relations):
    # Train-only inverse convention is r+11.
    forward = [(entity2id[h], relations[r], entity2id[t]) for h, r, t in rows]
    reverse = [(entity2id[t], relations["be" + r], entity2id[h]) for h, r, t in rows]
    return forward + reverse


def ground_truth(rows, entity2id, relations):
    table = {}
    for h, r, t in rows:
        hi, ti = entity2id[h], entity2id[t]
        table.setdefault((hi, relations[r]), set()).add(ti)
        table.setdefault((ti, relations["be" + r]), set()).add(hi)
    return table


def rank_filtered_mean_tie(scores, queries, truth):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or len(scores) != len(queries):
        raise ValueError("Score matrix/query shape mismatch")
    ranks = np.empty(len(queries), dtype=np.float64)
    for i, (h, r, t) in enumerate(queries):
        row = scores[i].copy()
        for other in truth.get((h, r), ()):
            if other != t:
                row[other] = -np.inf
        target_score = row[t]
        if not np.isfinite(target_score):
            raise RuntimeError("Non-finite gold candidate score")
        greater = int(np.count_nonzero(row > target_score))
        tied = int(np.count_nonzero(row == target_score))
        ranks[i] = greater + (tied + 1) / 2.0
    if not np.isfinite(ranks).all() or ranks.min() < 1 or ranks.max() > scores.shape[1]:
        raise RuntimeError("Invalid filtered ranks")
    return ranks


def metrics(r):
    r = np.asarray(r, dtype=np.float64)
    return {
        "MRR": float(np.mean(1.0 / r)),
        "MR": float(r.mean()),
        "Hits@1": float(np.mean(r <= 1)),
        "Hits@3": float(np.mean(r <= 3)),
        "Hits@10": float(np.mean(r <= 10)),
    }


def per_relation_stats(ranks, queries):
    r = np.asarray(ranks, dtype=np.float64)
    ids = np.asarray([q[1] for q in queries], dtype=np.int64)
    return {
        str(int(rid)): {"count": int((ids == rid).sum()),
                        "MRR": float(np.mean(1.0 / r[ids == rid]))}
        for rid in np.unique(ids)
    }


def run(args):
    if args.seed not in SEEDS:
        raise RuntimeError("Seed is outside the preregistered set")
    if not (1 <= args.batch_size <= 4):
        raise RuntimeError("Evaluation batch size must be in [1,4]")
    if sha256(DATA_DIR / "train.tsv") != EXPECTED_TRAIN_SHA:
        raise RuntimeError("TRAIN_SHA_CHANGED")
    if sha256(DATA_DIR / "valid_filter.tsv") != EXPECTED_VALID_SHA:
        raise RuntimeError("VALID_SHA_CHANGED")

    manifest_path = ROOT / "FROZEN_VALID_MANIFEST.json"
    if args.split == "valid":
        if TEST_FILE.exists() and not manifest_path.is_file():
            raise RuntimeError("TEST_PRESENT_BEFORE_VALID_FREEZE")
    else:
        if not manifest_path.is_file():
            raise RuntimeError("TEST_LOCKED_UNTIL_ALL_FIVE_VALID_FROZEN")
        if not TEST_FILE.is_file() or sha256(TEST_FILE) != EXPECTED_TEST_SHA:
            raise RuntimeError("TEST_FILE_ABSENT_OR_HASH_MISMATCH")

    gpu, device = require_single_visible_gpu()
    run_dir = RUNS_DIR / ("seed_%d" % args.seed)
    meta_path = run_dir / "COMPLETE_VALID.json"
    backbone_path = run_dir / "backbone_state.pth"
    best_path = run_dir / "best.pth"
    if not (meta_path.is_file() and backbone_path.is_file() and best_path.is_file()):
        raise RuntimeError("Seed checkpoint / backbone-only state incomplete")

    meta = read_json(meta_path)
    if meta.get("seed") != args.seed or meta.get("status") != "ASTARNET_CLEAN_VALID_TRAIN_PASS" or meta.get("test_read"):
        raise RuntimeError("Training metadata invalid")
    if int(meta.get("epochs_complete", -1)) != 20:
        raise RuntimeError("20_EPOCH_TRAINING_INCOMPLETE")
    if sha256(best_path) != meta["checkpoint_sha256"]:
        raise RuntimeError("BEST_CHECKPOINT_HASH_MISMATCH")
    if sha256(backbone_path) != meta["backbone_state_sha256"]:
        raise RuntimeError("BACKBONE_STATE_HASH_MISMATCH")
    if sha256(CONFIG_FILE) != meta["config_sha256"]:
        raise RuntimeError("CONFIG_CHANGED_SINCE_TRAINING")

    if args.split == "test":
        frozen = read_json(manifest_path)
        ent = frozen.get("seeds", {}).get(str(args.seed), {})
        if frozen.get("status") != "TRANSFER_FIVE_VALID_FROZEN_TEST_UNLOCKED":
            raise RuntimeError("INVALID_TRANSFER_FREEZE_MARKER")
        if (ent.get("checkpoint_sha256") != meta["checkpoint_sha256"] or
                ent.get("backbone_state_sha256") != meta["backbone_state_sha256"]):
            raise RuntimeError("FROZEN_CHECKPOINT_HASH_MISMATCH")

    outdir = run_dir / ("%s_transfer" % args.split)
    if outdir.exists():
        raise RuntimeError("REFUSING_TO_OVERWRITE_COMPLETED_EVALUATION: " + str(outdir))

    repo, util = astarnet_repo()
    if upstream_commit(repo) != meta.get("astarnet_commit"):
        raise RuntimeError("ASTARNET_UPSTREAM_COMMIT_MISMATCH")
    dataset = CleanWN18RR(
        DATA_DIR, test_path=TEST_FILE, include_test=(args.split == "test")
    )
    cfg = EasyDict(yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8")))
    solver = util.build_solver(cfg, dataset)
    task = solver.model
    backbone = task.model
    state = torch.load(backbone_path, map_location=device)
    result = backbone.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError("STRICT_BACKBONE_STATE_LOAD_FAILED")
    if int(task.graph.num_edge) != (89659 + (2924 if args.split == "test" else 0)):
        raise RuntimeError("COMPLETE_GRAPH_EDGE_COUNT_MISMATCH")
    if int(task.fact_graph.num_edge) != 86835:
        raise RuntimeError("TRAIN_ONLY_FACT_EDGE_COUNT_MISMATCH")
    if not torch.equal(task.fact_graph.edge_list.cpu(), dataset.graph.edge_list[:86835].cpu()):
        raise RuntimeError("TRAIN_ONLY_FACT_CONTENT_MISMATCH")

    task.eval()
    backbone.eval()
    env = prepare_env()
    if int(env["active"].sum()) != 7 or int(env["stats"]["pos16_count"]) != 16259:
        raise RuntimeError("TRAIN_ONLY_HRC_STATS_CHANGED")
    buffers = env["as_buffers"](device)
    typed_role = torch.as_tensor(env["real_score"], dtype=torch.float32, device=device)

    if args.split == "valid":
        rows = dataset.valid_rows
        filter_rows = dataset.train_rows + dataset.valid_rows
        expected_count = 5648
    else:
        rows = dataset.test_rows
        filter_rows = dataset.train_rows + dataset.valid_rows + dataset.test_rows
        expected_count = 5848

    queries = make_queries(rows, dataset.entity2id, dataset.directed_relation2id)
    truth = ground_truth(filter_rows, dataset.entity2id, dataset.directed_relation2id)
    if len(queries) != expected_count:
        raise RuntimeError("EXPECTED_QUERY_COUNT_MISMATCH")
    e = int(dataset.num_entity)
    candidates = torch.arange(e, dtype=torch.long, device=device)[None, :]
    ranks = {arm: [] for arm in ARMS}
    max_error = 0.0

    with torch.no_grad():
        for start in range(0, len(queries), args.batch_size):
            batch = queries[start:start + args.batch_size]
            heads = torch.tensor([v[0] for v in batch], dtype=torch.long, device=device)
            relations = torch.tensor([v[1] for v in batch], dtype=torch.long, device=device)
            tails = torch.tensor([v[2] for v in batch], dtype=torch.long, device=device)
            c = candidates.expand(len(batch), -1)
            raw = backbone(
                task.fact_graph,
                heads[:, None].expand_as(c),
                c,
                relations[:, None].expand_as(c),
                all_loss=None, metric=None
            )
            if tuple(raw.shape) != (len(batch), e) or not bool(torch.isfinite(raw).all()):
                raise RuntimeError("BAD_RAW_SCORE_SHAPE_OR_VALUES")

            # is_training=False is essential: VALID/TEST gold labels cannot affect correction.
            prior, _ = formal.apply_16(raw, heads, relations, tails, False, buffers)
            full = env["cell_normalized"](prior, relations, buffers, typed_role)
            if not bool(torch.isfinite(full).all()):
                raise RuntimeError("NONFINITE_HRC_FULL_SCORES")
            err = max_mass_error(prior, full, relations, buffers["cell16"], 16)
            max_error = max(max_error, err)
            if max_error >= 3e-6:
                raise RuntimeError("HRC_CELL_MASS_NOT_CONSERVED")

            for name, scores in (("M0_RAW", raw), ("M5_FULL", full)):
                v = rank_filtered_mean_tie(scores.detach().cpu().numpy(), batch, truth)
                ranks[name].extend(v.tolist())
            if start == 0 or (start // args.batch_size + 1) % 100 == 0:
                print("TRANSFER_PROGRESS SEED=%d SPLIT=%s %d/%d MASS_ERROR=%.3e" % (
                    args.seed, args.split,
                    min(start + len(batch), len(queries)), len(queries), max_error), flush=True)

    ranks = {key: np.asarray(v, dtype=np.float64) for key, v in ranks.items()}
    if any(len(v) != expected_count for v in ranks.values()):
        raise RuntimeError("INCOMPLETE_RANK_VECTORS")
    outcome = {key: metrics(v) for key, v in ranks.items()}

    if args.split == "valid":
        selected = float(meta["best_raw_valid_mrr_mean_tie"])
        replay = outcome["M0_RAW"]["MRR"]
        if abs(selected - replay) >= 2e-6:
            raise RuntimeError(
                "RAW_VALID_REPLAY_MISMATCH: checkpoint selection=%.12f full evaluator=%.12f"
                % (selected, replay)
            )
    report = {
        "status": "ASTARNET_TRANSFER_%s_RAW_FULL_PASS" % args.split.upper(),
        "comparison": "cross_backbone_transfer_RAW_vs_HRC_FULL",
        "seed": args.seed,
        "split": args.split,
        "queries": expected_count,
        "entities": e,
        "physical_gpu": gpu,
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "backbone_state_sha256": meta["backbone_state_sha256"],
        "valid_raw_checkpoint_selection_mrr": meta["best_raw_valid_mrr_mean_tie"],
        "config_sha256": meta["config_sha256"],
        "train_only_fact_graph_edges": 86835,
        "train_only_calibration": True,
        "test_read": args.split == "test",
        "filter_facts": "TRAIN+VALID" if args.split == "valid" else "TRAIN+VALID+TEST",
        "tie_rule": "mean rank of exact score ties",
        "max_probability_mass_error": max_error,
        "metrics": outcome,
        "paired_delta_MRR": outcome["M5_FULL"]["MRR"]-outcome["M0_RAW"]["MRR"],
        "per_relation": {key: per_relation_stats(v, queries) for key, v in ranks.items()},
    }

    # Write only fully-verified reports, atomically at directory level.
    run_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".%s_transfer_tmp_" % args.split,
                                     dir=run_dir) as tmpstr:
        tmp = Path(tmpstr)
        np.savez_compressed(tmp / ("%s_RAW_FULL_RANKS.npz" % args.split.upper()), **ranks)
        write_json(tmp / ("%s_RAW_FULL_REPORT.json" % args.split.upper()), report)
        os.rename(str(tmp), str(outdir))
    print("ASTARNET_TRANSFER_%s_RAW_FULL_PASS" % args.split.upper(),
          json.dumps(outcome, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split", choices=("valid", "test"), required=True)
    ap.add_argument("--batch-size", type=int, default=1)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
