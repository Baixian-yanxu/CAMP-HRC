#!/usr/bin/env python3
import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import torch
import yaml
from easydict import EasyDict

from common import (
    ROOT, DATA_DIR, CONFIG_FILE, RUNS_DIR, SEEDS, sha256,
    write_json, seed_everything, require_single_visible_gpu,
    astarnet_repo, upstream_commit,
)
from clean_dataset import CleanWN18RR


def scalar(x):
    return float(x.item()) if torch.is_tensor(x) else float(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if not args.smoke and args.seed not in SEEDS:
        raise RuntimeError(f"Seed {args.seed} is not in the preregistered set {SEEDS}")
    if not args.smoke and (ROOT / "test_sealed" / "test_filter.tsv").exists():
        raise RuntimeError("TEST payload must remain off-server until all VALID runs are frozen")
    if not args.smoke and (ROOT / "FROZEN_VALID_MANIFEST.json").exists():
        raise RuntimeError("VALID is already frozen; refusing to append or retrain a seed")

    visible_gpu, device = require_single_visible_gpu()
    seed_everything(args.seed)
    repo, util = astarnet_repo()

    cfg = EasyDict(yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8")))
    dataset = CleanWN18RR(DATA_DIR, include_test=False)

    if args.smoke:
        solver = util.build_solver(cfg, dataset)
        solver.train(num_epoch=1, batch_per_epoch=2)
        task = solver.model
        backbone = task.model
        backbone.eval()
        task.eval()
        task.split = "valid"  # TorchDrug predict() needs eval-mode scoring after smoke training.
        e = dataset.num_entity
        valid_h, valid_r, valid_t = dataset.valid_rows[0]
        h = torch.tensor([dataset.entity2id[valid_h]], device=device)
        t = torch.tensor([dataset.entity2id[valid_t]], device=device)
        r = torch.tensor([dataset.relation2id[valid_r]], device=device)
        all_t = torch.arange(e, device=device).view(1, e)
        hmat = h[:, None].expand_as(all_t)
        tmat = t[:, None].expand_as(all_t)
        rmat = r[:, None].expand_as(all_t)
        irmat = (r + 11)[:, None].expand_as(all_t)
        sample = torch.stack([h, t, r], dim=-1)
        with torch.inference_mode():
            task_scores = task.predict(sample, all_loss=None, metric={})
            tail_scores = backbone(task.fact_graph, hmat, all_t, rmat, all_loss=None, metric=None)
            head_scores = backbone(task.fact_graph, tmat, all_t, irmat, all_loss=None, metric=None)
        if tuple(task_scores.shape) != (1, 2, e):
            raise RuntimeError(f"A*Net task full-batch shape mismatch: {tuple(task_scores.shape)}")
        if tuple(tail_scores.shape) != (1, e) or tuple(head_scores.shape) != (1, e):
            raise RuntimeError("A*Net direct tail/head full-candidate shape mismatch")
        if not bool(torch.isfinite(task_scores).all() and torch.isfinite(tail_scores).all() and torch.isfinite(head_scores).all()):
            raise RuntimeError("A*Net full-candidate smoke returned non-finite scores")
        if not torch.allclose(task_scores[:, 0, :].to(device), tail_scores, rtol=1e-5, atol=1e-6):
            raise RuntimeError("A*Net direct tail scoring does not match TorchDrug task.predict")
        if not torch.allclose(task_scores[:, 1, :].to(device), head_scores, rtol=1e-5, atol=1e-6):
            raise RuntimeError("A*Net inverse-relation head scoring does not match TorchDrug task.predict")
        from hrc_bridge import prepare_env, formal
        from evaluation_helpers import max_mass_error
        env = prepare_env()
        buf = env["as_buffers"](device)
        active_ids = set(int(x) for x in env["active"].nonzero()[0])
        chosen = None
        # Exercise HRC with a real A*Net score vector on an active TRAIN relation.
        for vh, vr, vt in dataset.train_rows:
            direct_rid = dataset.relation2id[vr]
            if direct_rid in active_ids:
                chosen = (vh, direct_rid, vt)
                break
            if direct_rid + 11 in active_ids:
                chosen = (vt, direct_rid + 11, vh)
                break
        if chosen is None:
            raise RuntimeError("No TRAIN query found for an active HRC relation")
        h_name, relation_id, t_name = chosen
        h0 = torch.tensor([dataset.entity2id[h_name]], device=device, dtype=torch.long)
        r0 = torch.tensor([relation_id], device=device, dtype=torch.long)
        t0 = torch.tensor([dataset.entity2id[t_name]], device=device, dtype=torch.long)
        all_entities = torch.arange(e, device=device).view(1, e)
        h0mat = h0[:, None].expand_as(all_entities)
        r0mat = r0[:, None].expand_as(all_entities)
        with torch.inference_mode():
            raw_hrc = backbone(
                task.fact_graph, h0mat, all_entities, r0mat,
                all_loss=None, metric=None
            )
            prior, _ = formal.apply_16(raw_hrc, h0, r0, t0, False, buf)
            role = torch.as_tensor(env["real_score"], device=device, dtype=torch.float32)
            full = env["cell_normalized"](prior, r0, buf, role)
            mass_error = max_mass_error(prior, full, r0, buf["cell16"], 16)
        if not bool(torch.isfinite(full).all()) or mass_error >= 3e-6:
            raise RuntimeError(
                f"HRC real-score smoke failed: finite={bool(torch.isfinite(full).all())}, "
                f"mass_error={mass_error}"
            )
        marker = {
            "status": "ASTARNET_HRC_SMOKE_PASS",
            "seed": args.seed,
            "visible_gpu": visible_gpu,
            "gpu_name": torch.cuda.get_device_name(0),
            "candidate_score_shape": list(tail_scores.shape),
            "head_tail_mapping_parity_pass": True,
            "active_1_to_n_relations": int(env["active"].sum()),
            "pos16_count": int(env["stats"]["pos16_count"]),
            "real_score_mass_error": float(mass_error),
            "test_read": False,
        }
        write_json(ROOT / "logs" / "SMOKE_PASS.json", marker)
        print("ASTARNET_HRC_SMOKE_PASS", json.dumps(marker), flush=True)
        return

    run_dir = RUNS_DIR / f"seed_{args.seed}"
    if run_dir.exists():
        raise RuntimeError(f"Refusing to overwrite existing run: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    os.chdir(run_dir)

    solver = util.build_solver(cfg, dataset)
    total_epochs = int(cfg.train.num_epoch)
    step = math.ceil(total_epochs / 10)
    best_mrr = float("-inf")
    best_epoch = -1
    history = []

    start_time = time.time()
    start_meta = {
        "status": "STARTED",
        "seed": args.seed,
        "visible_physical_gpu": visible_gpu,
        "logical_device": str(device),
        "gpu_name": torch.cuda.get_device_name(0),
        "epochs": total_epochs,
        "validation": "Clean VALID: 2824 triples / 5648 directed queries",
        "test_access": "forbidden during training and checkpoint selection",
        "checkpoint_selection": "mean-tie filtered RAW VALID MRR; evaluate every 2 epochs; strict earlier-checkpoint tie break",
        "config": str(CONFIG_FILE),
        "config_sha256": sha256(CONFIG_FILE),
        "train_sha256": sha256(DATA_DIR / "train.tsv"),
        "valid_sha256": sha256(DATA_DIR / "valid_filter.tsv"),
        "astarnet_commit": upstream_commit(repo),
        "torch_version": torch.__version__,
        "torch_cuda": torch.version.cuda,
    }
    write_json(run_dir / "TRAINING_START.json", start_meta)

    for epoch_start in range(0, total_epochs, step):
        this_step = min(step, total_epochs - epoch_start)
        solver.train(num_epoch=this_step)
        epoch = int(solver.epoch)
        if epoch != epoch_start + this_step:
            raise RuntimeError(
                f"Checkpoint epoch mismatch: got {epoch}, expected {epoch_start + this_step}"
            )
        epoch_ckpt = run_dir / f"checkpoint_epoch_{epoch:02d}.pth"
        solver.save(str(epoch_ckpt))

        # RAW checkpoint selection uses only VALID, scored one small batch at a time.
        # Keep official 64-example TRAIN batch size; use 1–2 during full-entity VALID.
        train_batch_size = int(solver.batch_size)
        selection_batch_size = int(os.environ.get("ASTARNET_SELECTION_BATCH_SIZE", "1"))
        if not (1 <= selection_batch_size <= 2):
            raise RuntimeError("ASTARNET_SELECTION_BATCH_SIZE must be 1 or 2")
        try:
            solver.batch_size = selection_batch_size
            valid_metric = solver.evaluate("valid")
        finally:
            solver.batch_size = train_batch_size
        if "mrr" not in valid_metric:
            raise RuntimeError(f"TorchDrug VALID metrics missing mrr: {valid_metric}")
        valid_mrr = scalar(valid_metric["mrr"])
        row = {
            "epoch": epoch,
            "valid_mrr_mean_tie": valid_mrr,
            "metrics": {k: scalar(v) for k, v in valid_metric.items()},
            "checkpoint_sha256": sha256(epoch_ckpt),
        }
        history.append(row)
        with (run_dir / "VALID_SELECTION.jsonl").open("a", encoding="utf-8") as fout:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

        # Match official run.py's strict '>' checkpoint selection.
        if valid_mrr > best_mrr:
            best_mrr = valid_mrr
            best_epoch = epoch
            shutil.copy2(epoch_ckpt, run_dir / "best.pth")
        print(
            f"SEED={args.seed} EPOCH={epoch}/{total_epochs} "
            f"RAW_VALID_MRR={valid_mrr:.8f} BEST={best_mrr:.8f}@{best_epoch}",
            flush=True,
        )

    if best_epoch < 1 or not (run_dir / "best.pth").is_file():
        raise RuntimeError("No best checkpoint was selected")

    solver.load(str(run_dir / "best.pth"), load_optimizer=False)
    best_hash = sha256(run_dir / "best.pth")
    backbone_state = {
        key: value.detach().cpu()
        for key, value in solver.model.model.state_dict().items()
    }
    backbone_state_path = run_dir / "backbone_state.pth"
    torch.save(backbone_state, backbone_state_path)
    backbone_state_hash = sha256(backbone_state_path)
    complete = {
        **start_meta,
        "status": "ASTARNET_CLEAN_VALID_TRAIN_PASS",
        "epochs_complete": total_epochs,
        "best_epoch": best_epoch,
        "best_raw_valid_mrr_mean_tie": best_mrr,
        "checkpoint_sha256": best_hash,
        "backbone_state_sha256": backbone_state_hash,
        "epoch_history": history,
        "wall_seconds": round(time.time() - start_time, 3),
        "test_read": False,
    }
    write_json(run_dir / "COMPLETE_VALID.json", complete)
    print("ASTARNET_CLEAN_VALID_TRAIN_PASS", json.dumps(complete), flush=True)


if __name__ == "__main__":
    main()
