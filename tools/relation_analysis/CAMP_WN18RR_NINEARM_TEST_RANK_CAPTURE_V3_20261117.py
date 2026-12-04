#!/usr/bin/env python3
"""Frozen Native4D final TEST runner. One process = one dataset/seed.

No training, checkpoint modification, parameter tuning, or TEST-driven selection.
WN/FB use the *PEMLM clean filtered TEST*, while NELL use the official TEST.
Filtered rankings use known TRAIN+VALID+TEST positives in both directions.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from zipfile import ZipFile


PROJECT = Path(__file__).resolve().parent
SPECS = {
    "WN18RR": {"root": "CAMP_WN18RR_NATIVE4D_15SEED", "seeds": range(57, 72),
               "gpu": "1", "epochs": 50, "entities": 40943,
               "relations": 11, "train": None, "valid": 2824, "test": 2924,
               "test_sha": "3a02fae810e33d05930996eca1edf5529c5f5c4af98d736339051087b677e412"},
    "FB15K237": {"root": "CAMP_FB15K237_NATIVE4D_UNIFIED5_GPU3", "seeds": range(42, 47),
                  "gpu": "3", "epochs": 50, "entities": 14541,
                  "relations": 237, "train": None, "valid": 17535, "test": 20400,
                  "test_sha": "19e9c804e92038a0cba0d117b2a9d35afc3139393de74f0429fa77cba83321e8"},
    "NELL995": {"root": "CAMP_MULTI3_NATIVE4D_PILOT", "seeds": range(57, 62),
                "gpu": "5", "epochs": 50, "entities": 74536,
                "relations": 200, "train": 149678, "valid": 543, "test": 2818,
                "test_sha": "5fce32ea11fcf6f7da8da032fd989f8c028338c4debfc8077215bffd85e56ebd"},
    "NELL23K": {"root": "CAMP_MULTI3_NATIVE4D_PILOT", "seeds": range(57, 68),
                "gpu": "6", "epochs": 80, "entities": 22925,
                "relations": 200, "train": 25445, "valid": 4961, "test": 4952,
                "archive_sha": "09888c28beecd497732af1eee3e680e39105bf411608688747a8f1131ed0e764",
                "test_sha": "b8d6253621c091df7f8ce4d6901e7a453e0ab3424cc896859a5d284c1d3af7cf"},
}


def must(condition, why):
    if not condition:
        raise RuntimeError("STOP_" + why)


def sha(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_json(path):
    must(path.is_file(), "MISSING_" + str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def collect_rows(path, converted=False, order="hrt"):
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        bits = line.split("\t")
        must(len(bits) == 3 and all(bits), "MALFORMED_TRIPLE_" + str(path) + "_" + str(i))
        h, r, t = bits if order == "hrt" else (bits[0], bits[2], bits[1])
        rows.append(("E::" + h, "_R::" + r, "E::" + t) if converted else (h, r, t))
    must(len(rows) == len(set(rows)), "DUPLICATE_TRIPLES_" + str(path))
    return rows


def original_test(name, spec):
    if name in ("WN18RR", "FB15K237"):
        dataset_dir = "WN18RR" if name == "WN18RR" else "FB15k-237"
        sources = [PROJECT / "data" / dataset_dir / "test_filter.tsv",
                   PROJECT / "PEMLM_ORIGINAL_PROJECT_COMPLETE_20260812_164126" /
                   "data" / dataset_dir / "test_filter.tsv"]
        if name == "WN18RR":
            sources.append(PROJECT / "CAMP_RCP_16D_experiments/pemlm/data/WN18RR/test_filter.tsv")
        else:
            sources.append(PROJECT / "FB_DCRCP16_FORMAL50_SEEDS42_46" /
                           "FB_PEMLM_OFFICIAL_CLEAN_AUDIT/test_filter.tsv")
        matching = [p for p in sources if p.is_file() and sha(p) == spec["test_sha"]]
        must(bool(matching), "PEMLM_CLEAN_TEST_SHA_NOT_FOUND_" + name)
        path = matching[0]
        rows = collect_rows(path)
        return rows, str(path), spec["test_sha"]

    raw = PROJECT / "CAMP_3DATASET_PILOT_20261115/CAMP_THREE_RAW_DATA"
    if name == "NELL995":
        path = raw / "NELL995/test.txt"
        must(path.is_file() and sha(path) == spec["test_sha"], "NELL995_OFFICIAL_TEST_SHA")
        return collect_rows(path, converted=True), str(path), spec["test_sha"]

    sources = [raw / "NELL23K/data.zip", PROJECT / "CAMP_THREE_RAW_DATA/NELL23K/data.zip"]
    matches = [p for p in sources if p.is_file() and sha(p) == spec["archive_sha"]]
    must(bool(matches), "NELL23K_OFFICIAL_ARCHIVE_SHA")
    archive = matches[0]
    with ZipFile(archive) as z:
        data = z.read("data/NELL23K/test.triples")
    must(hashlib.sha256(data).hexdigest() == spec["test_sha"], "NELL23K_TEST_MEMBER_SHA")
    rows = []
    for i, line in enumerate(data.decode("utf-8").splitlines(), 1):
        bits = line.split("\t")
        must(len(bits) == 3 and all(bits), "NELL23K_TEST_FORMAT_" + str(i))
        h, t, r = bits
        rows.append(("E::" + h, "_R::" + r, "E::" + t))
    must(len(rows) == len(set(rows)), "NELL23K_DUPLICATE_TEST")
    return rows, str(archive) + "::data/NELL23K/test.triples", spec["test_sha"]


def score_metrics(ranks, expected_queries, entities):
    import numpy as np
    x = np.asarray(ranks, dtype=np.float64)
    must(len(x) == expected_queries and bool(np.isfinite(x).all()), "INVALID_RANK_ARRAY")
    must(bool((x >= 1).all()) and bool((x <= entities).all()), "RANK_OUTSIDE_ENTITY_VOCAB")
    return {"MR": float(x.mean()), "MRR": float((1 / x).mean()),
            "Hit@1": float((x <= 1).mean()), "Hit@3": float((x <= 3).mean()),
            "Hit@10": float((x <= 10).mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(SPECS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    name, seed = args.dataset, args.seed
    spec = SPECS[name]
    if name == "WN18RR":
        spec = dict(spec, gpu="5")
    must(seed in spec["seeds"], "SEED_OUTSIDE_FORMAL_RUNS")
    must(os.environ.get("CUDA_VISIBLE_DEVICES") == spec["gpu"], "PHYSICAL_GPU_MISMATCH")
    must(1 <= args.batch_size <= 64, "BAD_BATCH_SIZE")
    root = PROJECT / spec["root"]
    backbone = root / "backbone"
    run = root / "runs" / ("FORMAL_seed" + str(seed) if name in ("WN18RR", "FB15K237")
                           else name + "/FORMAL_seed" + str(seed))
    result_path = run / ("TEST_CLEAN_9ARMS.json" if name == "WN18RR"
                         else "TEST_CLEAN_M0_M5.json" if name == "FB15K237"
                         else "TEST_OFFICIAL_M0_M5.json")

    if name == "WN18RR":
        result_path = (
            PROJECT
            / "CAMP_WN18RR_NATIVE4D_15SEED"
            / "runs/WN18RR_TOP5_TEST_FLOAT_RANK_REPLAY_20261117"
            / f"seed{seed}/TEST_REPLAY_NINE_ARMS.json"
        )
    must(not result_path.exists(), "TEST_OUTPUT_ALREADY_EXISTS_" + str(result_path))
    meta = read_json(run / "COMPLETE_VALID.json")
    ck = run / "best.pth"
    must(ck.is_file() and sha(ck) == meta.get("checkpoint_sha256"), "CHECKPOINT_SHA_MISMATCH")
    must(meta.get("mode") == "formal" and meta.get("seed") == seed and
         meta.get("epochs_complete") == spec["epochs"], "INCOMPLETE_FORMAL_MODEL")
    if name in ("NELL995", "NELL23K"):
        must(meta.get("status") == "PILOT_TRAIN_VALID_PASS" and meta.get("dataset") == name,
             "PILOT_TRAINING_STATUS")
    elif name == "WN18RR":
        must(meta.get("status") == "WN15_TRAIN_VALID_ONLY_PASS", "WN_TRAINING_STATUS")
    else:
        must(meta.get("status") == "FB5_TRAIN_VALID_ONLY_PASS", "FB_TRAINING_STATUS")

    # Each invocation has its own process and module cache, so dataset imports cannot collide.
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(backbone))
    if name == "WN18RR":
        from train_wn import check_assets
        from training_settings import MAIN_NAME, get_flags
        from preflight_wn15 import EXPSHA
        check_assets()
        must(sha(backbone / "data/WN18RR/train.tsv") == EXPSHA["train.tsv"], "WN_TRAIN_SHA")
        must(sha(backbone / "data/WN18RR/valid_filter.tsv") == EXPSHA["valid_filter.tsv"],
             "WN_VALID_SHA")
        flags = get_flags(seed, run)
        source_field = "backbone_sha256"
        calib_mode = "strict9"
        data_dir = "WN18RR"
        training_valid_dir = "VALID_DCRCP16_seed" + str(seed)
        report_path = root / "runs" / training_valid_dir / "VALID_DCRCP16_REPORT.json"
        report_status = "WN15_FULL_VALID_DCRCP16_PASS"
    elif name == "FB15K237":
        from train_fb5 import make_flags, MAIN as MAIN_NAME
        from fb5_preflight import validate_assets, SPLITS
        validate_assets(link=False)
        must(sha(backbone / "data/FB15k-237/train.tsv") == SPLITS["train.tsv"][1],
             "FB_TRAIN_SHA")
        must(sha(backbone / "data/FB15k-237/valid.tsv") == SPLITS["valid.tsv"][1],
             "FB_VALID_SHA")
        flags = make_flags(seed, run, 50, 512, args.batch_size, 0)
        source_field = "model_sha256"
        calib_mode = "raw_full"
        data_dir = "FB15k-237"
        training_valid_dir = "VALID_DCRCP16_seed" + str(seed)
        report_path = root / "runs" / training_valid_dir / "VALID_DCRCP16_REPORT.json"
        report_status = "FB5_FULL_VALID_DCRCP16_PASS"
    else:
        from pilot_run import inspect_assets
        from training_settings import MAIN_NAME
        inspect_assets(name)
        flags = dict(read_json(run / "PROTOCOL.json")["runner_flags"])
        protocol = read_json(run / "PROTOCOL.json")
        must(protocol.get("mode") == "formal" and protocol.get("test_access") == "forbidden",
             "TRAIN_TEST_WALL_CHANGED")
        must(protocol.get("source_model_sha256") == meta.get("source_model_sha256"),
             "PROTOCOL_MODEL_SHA_CHANGED")
        must(flags.get("--seed") == str(seed) and flags.get("--epochs") == str(spec["epochs"]),
             "TRAIN_RUNNER_SEED_EPOCHS_CHANGED")
        must(not flags.get("--resume_path") and not flags.get("--base_weight_path"),
             "NOT_INDEPENDENT_TRAINING")
        source_field = "source_model_sha256"
        calib_mode = "pilot"
        data_dir = name
        report_path = run / "VALID_M0_M1_M5.json"
        report_status = "PILOT_VALID_M0_M1_M5_PASS"

    model_path = backbone / MAIN_NAME
    must(sha(model_path) == meta.get(source_field), "FROZEN_MODEL_SOURCE_SHA_CHANGED")

    if name in ("WN18RR", "FB15K237") and not report_path.is_file():
        candidates = []
        for found in (root / "runs").rglob("VALID_DCRCP16_REPORT.json"):
            candidate = read_json(found)
            if (candidate.get("seed") == seed and
                candidate.get("status") == report_status and
                candidate.get("checkpoint_sha256") == meta["checkpoint_sha256"]):
                candidates.append(found)
        must(len(candidates) == 1, "AMBIGUOUS_OR_MISSING_FROZEN_VALID_REPORT_" + str(seed))
        report_path = candidates[0]
    valid_report = read_json(report_path) if report_path.is_file() else None
    if name in ("WN18RR", "FB15K237"):
        must(valid_report is not None and valid_report.get("status") == report_status and
             valid_report.get("seed") == seed and
             valid_report.get("checkpoint_sha256") == meta["checkpoint_sha256"] and
             valid_report.get("train_only_calibration") is True,
             "FULL_VALID_ABLATION_NOT_CERTIFIED")
        m0 = valid_report["metrics"]["M0_RAW"]["MRR"]
        must(abs(m0 - meta["best_raw_valid_mrr"]) <= 1e-4, "RAW_VALID_CHECKPOINT_NOT_REPLAYABLE")
    elif valid_report is not None:
        must(valid_report.get("status") == report_status and
             valid_report.get("dataset") == name and valid_report.get("seed") == seed and
             valid_report.get("train_only_calibration") is True and
             valid_report.get("checkpoint_sha256") == meta["checkpoint_sha256"] and
             valid_report.get("test_access") == "forbidden" and
             abs(valid_report["metrics"]["M0_RAW"]["MRR"] - meta["best_raw_valid_mrr"]) <= 1e-4,
             "EXISTING_PILOT_VALID_NOT_CERTIFIED")

    import torch
    import numpy as np
    from torch.utils.data import DataLoader
    from evaluation_helpers import max_mass_error
    must(torch.cuda.is_available() and torch.cuda.device_count() == 1, "ONE_VISIBLE_CUDA_REQUIRED")
    if calib_mode == "pilot":
        import cardinality_calibration_general as formal
        from typed_role_general import prepare_calibration
    else:
        import cardinality_calibration as formal
        from typed_role import prepare_calibration
        from evaluation_helpers import (ARMS, factorized_lift, shuffle16, normalized_within)

    os.chdir(backbone)
    module_spec = importlib.util.spec_from_file_location("camp_frozen_final_test", model_path)
    q = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(q)
    print("START_TRAIN_ONLY_CALIBRATION", name, seed, flush=True)
    env = prepare_calibration(q, name) if calib_mode == "pilot" else prepare_calibration(q)
    device = torch.device("cuda:0")
    buf = env["as_buffers"](device)
    role = torch.as_tensor(env["real_score"], device=device, dtype=torch.float32)
    if calib_mode != "pilot":
        null = torch.as_tensor(env["null_score"], device=device, dtype=torch.float32)
        factor = {**buf, "lift16": torch.as_tensor(factorized_lift(env), device=device,
                                                   dtype=torch.float32)}
        shuffled = {**buf, "cell16": torch.as_tensor(shuffle16(env, 20261108),
                                                     device=device, dtype=torch.long)}

    test_rows, test_source, test_sha = original_test(name, spec)
    must(len(test_rows) == spec["test"], "OFFICIAL_TEST_TRIPLE_COUNT")
    train_source = backbone / "data" / data_dir / "train.tsv"
    valid_source = backbone / "data" / data_dir / (
        "valid.tsv" if name == "FB15K237" else "valid_filter.tsv")
    train_rows = collect_rows(train_source)
    valid_rows = collect_rows(valid_source)
    must(len(valid_rows) == spec["valid"], "VALID_SPLIT_TRIPLE_COUNT")
    if spec["train"] is not None:
        must(len(train_rows) == spec["train"], "TRAIN_SPLIT_TRIPLE_COUNT")
    must(not (set(test_rows) & set(train_rows)) and
         not (set(test_rows) & set(valid_rows)), "TEST_OVERLAPS_TRAIN_OR_VALID")

    catalog = q.read_entity(str(backbone / "data" / data_dir / "entities.txt"))
    relations = q.read_entity(str(backbone / "data" / data_dir / "reverse_relations.txt"))
    must(len(catalog) == spec["entities"] and len(relations) == 2 * spec["relations"],
         "FROZEN_CATALOG_COUNTS_CHANGED")
    must(all(h in catalog and t in catalog and r in relations for h, r, t in test_rows),
         "OFFICIAL_TEST_TOKENS_OUTSIDE_FROZEN_VOCAB")
    print("OFFICIAL_CLEAN_TEST_PASS" if name in ("WN18RR", "FB15K237")
          else "OFFICIAL_NELL_TEST_PASS", name, seed, test_source,
          "triples", len(test_rows), "SHA256", test_sha, flush=True)

    # Reuse the already-performed one-shot seed57 FULL TEST; evaluate only RAW there.
    legacy = None
    if name in ("NELL995", "NELL23K") and seed == 57:
        old_path = run / "TEST_LOCKED_M5_ONCE.json"
        legacy = read_json(old_path)
        must("PASS" in str(legacy.get("status")) and
             legacy.get("checkpoint_sha256") == meta["checkpoint_sha256"] and
             legacy.get("metrics", {}).get("MRR", 0) > 0,
             "SEED57_PREEXISTING_M5_TEST_NOT_VERIFIED")
        prior_test_sha = (legacy.get("test_source_sha256") if name == "NELL995"
                          else legacy.get("test_member_sha256"))
        must(prior_test_sha == test_sha, "SEED57_PREEXISTING_M5_TEST_SHA_MISMATCH")

    invoked = [False]
    report_result = {}

    def capture(model, bert, train_loader, valid_loader, test_loader, cfg, dev,
                tokenizer, original_groundtruth, ids, query2positives, complex_weight, qnc_loo):
        must(not invoked[0], "MODEL_CAPTURE_CALLED_TWICE")
        invoked[0] = True
        must(test_loader is None and cfg.smoke_batches == 0 and not cfg.use_test_as_valid,
             "BACKBONE_TEST_OR_SMOKE_ACCESS")
        must(len(ids) == spec["entities"] and len(valid_loader.dataset) == 2 * spec["valid"],
             "MODEL_OR_VALID_QUERY_COUNT_CHANGED")
        state = torch.load(ck, map_location="cpu", weights_only=True)
        must(tuple(state["relation_profiles"].shape) == (2 * spec["relations"], 4),
             "CHECKPOINT_NOT_NATIVE4D")
        must(set(state) == set(model.state_dict()), "CHECKPOINT_STATE_KEYS_CHANGED")
        must(all(not torch.is_tensor(v) or bool(torch.isfinite(v).all())
                 for v in state.values()), "NONFINITE_CHECKPOINT")
        model.load_state_dict(state, strict=True)
        del state
        model.eval()
        bert.eval()
        cand_scale = float(meta["best_cand_scale"])
        all_relations = q.read_entity(cfg.relation2id)

        def rank_loader(loader, groundtruth, labels, phase):
            ranks = {arm: [] for arm in labels}
            relids = []
            mass_error = 0.0
            with torch.inference_mode():
                for batch_no, (tok, h, r, t) in enumerate(loader, 1):
                    tok, h, r, t = [value.to(device) for value in (tok, h, r, t)]
                    embeddings = q.v11.build_input_embeddings(bert, tok, device)
                    raw, _, _ = model(embeddings, tok, h, r, t,
                                      camp_scale=cfg.eval_camp_scale,
                                      ctx_scale=cfg.eval_ctx_scale,
                                      cand_scale=cand_scale)
                    scores = {"M0_RAW": raw}
                    if len(labels) > 1:
                        fp, _ = formal.apply_16(raw, h, r, t, False, buf)
                        if "M1_FP16" in labels:
                            scores["M1_FP16"] = fp
                        if "M5_FULL" in labels:
                            full = env["cell_normalized"](fp, r, buf, role)
                            scores["M5_FULL"] = full
                            mass_error = max(mass_error, max_mass_error(fp, full, r,
                                                                       buf["cell16"], 16))
                        if calib_mode == "strict9":
                            nox, _ = formal.apply_16(raw, h, r, t, False, buf, no_cross=True)
                            fact, _ = formal.apply_16(raw, h, r, t, False, factor)
                            shuffled_fp, _ = formal.apply_16(raw, h, r, t, False, shuffled)
                            group4 = buf["cell16"] // 4
                            m3 = normalized_within(nox, r, group4, role, 4)
                            matched = env["cell_normalized"](nox, r, buf, role)
                            m4 = env["cell_normalized"](fact, r, buf, role)
                            m6 = env["cell_normalized"](fp, r, buf, null)
                            m7 = env["cell_normalized"](shuffled_fp, r, shuffled, role)
                            scores.update({
                                "M2_ROLE_ONLY": raw.to(torch.float64) + role[r].to(torch.float64),
                                "M3_NOX_ROLE_4BIN": m3, "M4_FACTOR_G_ROLE": m4,
                                "M6_SHUFFLED_ROLE": m6, "M7_SHUFFLED16": m7,
                                "M3_MATCHED_16BIN": matched})
                            for before, after, groups, n in (
                                (nox, m3, group4, 4), (nox, matched, buf["cell16"], 16),
                                (fact, m4, buf["cell16"], 16),
                                (fp, m6, buf["cell16"], 16),
                                (shuffled_fp, m7, shuffled["cell16"], 16)):
                                mass_error = max(mass_error, max_mass_error(before, after,
                                                                           r, groups, n))
                        must(mass_error < 3e-6, "16_CELL_MASS_CONSERVATION")
                    keys = q.v11.batch_r_h_from_input_ids(tok, tokenizer)
                    for label in labels:
                        score = scores[label]
                        must(bool(torch.isfinite(score).all()), "NONFINITE_" + label)
                        rr, _ = q.filtered_ranks_raw_logits(score.detach(), groundtruth, ids,
                                                              keys, t, modes="tail", return_ties=True)
                        ranks[label].extend(rr.detach().cpu().tolist())
                    relids.extend(r.cpu().tolist())
                    if batch_no % 20 == 0 or batch_no == len(loader):
                        print("EVAL_PROGRESS", name, seed, phase, batch_no, "/", len(loader),
                              flush=True)
            must(all(len(ranks[k]) == len(loader.dataset) for k in labels),
                 "EVALUATION_DID_NOT_COVER_ALL_QUERIES")
            return ranks, mass_error, relids

        # The existing standalone NELL evaluator was limited to seed57.
        # Verify other seeds' RAW MRR on VALID before opening the TEST split.
        nonlocal_valid = valid_report
        if calib_mode == "pilot" and nonlocal_valid is None:
            r_valid, err_valid, _ = rank_loader(
                valid_loader, original_groundtruth,
                ("M0_RAW", "M1_FP16", "M5_FULL"), "VALID")
            mv = {k: score_metrics(x, 2 * spec["valid"], spec["entities"])
                  for k, x in r_valid.items()}
            must(abs(mv["M0_RAW"]["MRR"] - meta["best_raw_valid_mrr"]) <= 1e-4,
                 "VALID_RAW_BEST_CHECKPOINT_REPLAY_MISMATCH")
            nonlocal_valid = {
                "status": "PILOT_VALID_M0_M1_M5_PASS", "dataset": name, "seed": seed,
                "split": "VALID_ONLY_TRAIN_PLUS_VALID_FILTER", "queries": 2 * spec["valid"],
                "train_only_calibration": True, "test_access": "forbidden",
                "checkpoint_sha256": meta["checkpoint_sha256"],
                "source_model_sha256": meta[source_field],
                "best_epoch": meta["best_epoch"], "max_16cell_mass_error": err_valid,
                "metrics": mv,
            }
            with report_path.open("x", encoding="utf-8") as out:
                json.dump(nonlocal_valid, out, indent=2, ensure_ascii=False)
            print("PILOT_NEW_SEED_VALID_CERTIFIED", name, seed,
                  "M0", mv["M0_RAW"]["MRR"], "M5", mv["M5_FULL"]["MRR"], flush=True)

        known = q.count_groundtruth(
            q.v11.add_reverse_triples(train_rows),
            q.v11.add_reverse_triples(valid_rows),
            q.v11.add_reverse_triples(test_rows))
        directed = q.v11.add_reverse_triples(test_rows)
        tok, heads, rels, tails = q.get_data_from_rawdata_fusion(
            tokenizer, directed, ids, all_relations, "tail-batch")
        dataset = q.OnlyTailDataset_fusion(tok, heads, rels, tails)
        must(len(dataset) == 2 * spec["test"], "OFFICIAL_DIRECTED_TEST_QUERIES")
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)
        labels = (ARMS if calib_mode == "strict9" else
                  ("M0_RAW",) if legacy is not None else ("M0_RAW", "M5_FULL"))
        rank_test, mass_test, relids = rank_loader(loader, known, labels, "TEST")
        test_metrics = {k: score_metrics(r, 2 * spec["test"], spec["entities"])
                        for k, r in rank_test.items()}
        if legacy is not None:
            test_metrics["M5_FULL"] = dict(legacy["metrics"])
            print("SEED57_M5_REUSED_FROM_EXISTING_LOCKED_TEST", name, flush=True)
        report_result.update({
            "status": "FROZEN_NATIVE4D_OFFICIAL_TEST_PASS", "dataset": name,
            "seed": seed, "checkpoint_sha256": meta["checkpoint_sha256"],
            "model_source_sha256": meta[source_field], "best_epoch": meta["best_epoch"],
            "best_cand_scale_selected_on_valid": cand_scale,
            "test_source": test_source, "test_sha256": test_sha,
            "test_triples": len(test_rows), "test_queries": len(dataset),
            "filtered": "TRAIN+VALID+TEST;both_directions;mean_tied_rank",
            "train_only_calibration": True, "test_used_for_selection": False,
            "M5_seed57_legacy_reused": legacy is not None,
            "max_probability_mass_error": mass_test,
            "valid_mrr": {k: val["MRR"] for k, val in nonlocal_valid["metrics"].items()},
            "metrics": test_metrics,
        })
        if calib_mode == "strict9":
            # WN strict nine-arm TEST: relation-level reproducibility evidence.
            rid_array = np.asarray(relids, dtype=np.int32)
            report_result["per_relation_mrr"] = {
                str(int(rid)): {k: float(np.mean(1.0 / np.asarray(rank_test[k],
                                dtype=np.float64)[rid_array == rid])) for k in labels}
                for rid in np.unique(rid_array)
            }


        if calib_mode == "strict9":

            original_path = (
                run / "TEST_CLEAN_9ARMS.json"
            )

            original = read_json(original_path)

            must(
                original["seed"] == seed
                and original["test_sha256"] == test_sha,
                "REPLAY_REFERENCE_SOURCE_OR_SEED"
            )

            must(
                tuple(original["metrics"]) == tuple(labels),
                "REPLAY_NINE_ARM_ORDER"
            )

            for arm in labels:

                reference = original["metrics"][arm]
                reproduced = report_result["metrics"][arm]

                for key in reference:

                    if (
                        key not in reproduced
                        or not isinstance(reference[key], (int, float))
                    ):
                        continue

                    if key == "MR":
                        print(
                            "REPLAY_MR_NUMERICAL_DELTA",
                            seed,
                            arm,
                            "REFERENCE",
                            reference[key],
                            "REPLAY",
                            reproduced[key],
                            "DELTA",
                            float(reproduced[key]) - float(reference[key]),
                            flush=True
                        )

                    tolerance = (
                        1e-3 if key == "MR" else 1e-9
                    )

                    must(
                        abs(
                            float(reproduced[key])
                            - float(reference[key])
                        ) <= tolerance,
                        f"REPLAY_METRIC_MISMATCH_{seed}_{arm}_{key}"
                    )

            original_rel = original["per_relation_mrr"]
            reproduced_rel = report_result["per_relation_mrr"]

            must(
                set(original_rel) == set(reproduced_rel),
                "REPLAY_RELATION_IDS"
            )


            # Verify weighted absolute error without cancellation.
            rid_array = np.asarray(
                relids,
                dtype=np.int32
            )

            for arm in labels:

                weighted_abs = 0.0

                for rid in original_rel:

                    n = int(
                        np.count_nonzero(
                            rid_array == int(rid)
                        )
                    )

                    must(
                        n > 0,
                        "REPLAY_RELATION_EMPTY"
                    )

                    difference = (
                        float(reproduced_rel[rid][arm])
                        - float(original_rel[rid][arm])
                    )

                    weighted_abs += n * abs(difference)

                    if abs(difference) > 1e-10:

                        print(
                            "REPLAY_RELATION_NUMERICAL_DELTA",
                            seed,
                            arm,
                            "RELATION",
                            rid,
                            "QUERIES",
                            n,
                            "DELTA",
                            difference,
                            flush=True
                        )

                weighted_abs /= len(relids)

                print(
                    "REPLAY_RELATION_WEIGHTED_ABS_ERROR",
                    seed,
                    arm,
                    weighted_abs,
                    flush=True
                )

                must(
                    weighted_abs <= 1e-9,
                    f"REPLAY_RELATION_WEIGHTED_ABS_TOO_LARGE_{seed}_{arm}"
                )

            rank_path = result_path.with_name(
                "TEST_REPLAY_FLOAT32_RANKS_9ARMS.npz"
            )

            must(
                not rank_path.exists()
                and not result_path.exists(),
                "REPLAY_OUTPUT_EXISTS"
            )

            must(
                len(relids) == 5848
                and all(
                    len(rank_test[arm]) == 5848
                    for arm in labels
                ),
                "REPLAY_QUERY_COUNT"
            )

            result_path.parent.mkdir(
                parents=True,
                exist_ok=False
            )

            temporary_path = rank_path.with_suffix(
                ".npz.tmp"
            )

            with temporary_path.open("xb") as f:

                np.savez_compressed(
                    f,
                    **{
                        arm: np.asarray(
                            rank_test[arm],
                            dtype=np.float32
                        )
                        for arm in labels
                    },
                    relation_ids=np.asarray(
                        relids,
                        dtype=np.int16
                    ),
                )

            os.replace(
                temporary_path,
                rank_path
            )

            print(
                "WN_REPLAY_9ARM_NUMERIC_PARITY_PASS",
                seed,
                rank_path,
                flush=True
            )

    # Crucially: q.main must still see TEST as inaccessible. The capture callback
    # injects official TEST solely for ranking after model + calibration are frozen.
    # --use_test_as_valid is a store_true switch; OMIT it (never pass 'False').
    flags.pop("--use_test_as_valid", None)
    flags.update({
        "--val_batch_size": str(args.batch_size),
        "--smoke_batches": "0", "--base_weight_path": "", "--resume_path": "",
        "--freeze_base_epochs": "0",
        "--weight_path": str(run / "UNUSED_FINAL_EVAL.pth"),
        "--record_file": str(run / "UNUSED_FINAL_EVAL.jsonl"),
        "--train_result_json_path": "", "--valid_result_json_path": "",
        "--test_data_path": "/__FINAL_TEST_FORBIDDEN_IN_BACKBONE__/test.tsv",
        "--test_result_json_path": "", "--audit_init_path": "", "--audit_init_json": "",
    })
    sys.argv = [MAIN_NAME] + [s for k, v in flags.items() for s in (k, str(v))]
    q.train = capture
    q.main()
    must(invoked[0] and report_result.get("status") == "FROZEN_NATIVE4D_OFFICIAL_TEST_PASS",
         "TEST_CAPTURE_FAILED")
    must(sha(ck) == meta["checkpoint_sha256"] and
         sha(model_path) == meta[source_field], "FROZEN_SOURCES_CHANGED_DURING_EVAL")
    with result_path.open("x", encoding="utf-8") as stream:
        json.dump(report_result, stream, indent=2, ensure_ascii=False)
    print("FINAL_TEST_PASS", name, seed,
          json.dumps({k: m["MRR"] for k, m in report_result["metrics"].items()}),
          "RESULT", str(result_path), flush=True)


if __name__ == "__main__":
    main()
