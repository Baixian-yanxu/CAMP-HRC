#!/usr/bin/env python3
"""CPU-only frozen-asset, dataset, and protocol inspection. Never opens TEST."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
EXPECTED = {"train.tsv": 17367, "valid_filter.tsv": 2824,
            "entities.txt": 40943, "reverse_relations.txt": 22}
EXPSHA = {
    "train.tsv":"9f694fce388b7024eba9fd7305d9531f6b350f6e31a2f0c0999d0d40172076a2",
    "valid_filter.tsv":"d52fd1af091ece91e3e762d89af6e0db5a60e4b0a0b96dabcf057bd4514ff008",
}
SEEDS = tuple(range(57,72))
def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1<<22), b''):
            h.update(block)
    return h.hexdigest()

def validate_dataset():
    base = ROOT/"backbone/data/WN18RR"
    results={}
    for name, n in EXPECTED.items():
        p=base/name
        if not p.is_file():
            raise RuntimeError("STOP_MISSING_WN_DATA "+str(p))
        with p.open(encoding="utf-8") as f:
            if name.endswith(".tsv"):
                rows=[tuple(line.rstrip("\r\n").split("\t")) for line in f]
                if any(len(row)!=3 or not all(row) for row in rows):
                    raise RuntimeError("STOP_BAD_TSV "+name)
                if len(rows)!=len(set(rows)):
                    raise RuntimeError("STOP_DUPLICATES "+name)
            else:
                rows=[line.strip() for line in f]
                if any(not x for x in rows) or len(rows)!=len(set(rows)):
                    raise RuntimeError("STOP_BAD_MAPPING "+name)
        if len(rows)!=n:
            raise RuntimeError(f"STOP_DATA_SIZE {name} got={len(rows)} expected={n}")
        if name in EXPSHA and digest(p)!=EXPSHA[name]:
            raise RuntimeError("STOP_WN_DATA_HASH "+name)
        results[name]=len(rows)
    return results

def candidates(relative):
    if relative.startswith("backbone/local_models/"):
        yield PARENT/"local_models/bert-base-uncased/pytorch_model.bin"
        yield PARENT/"model/bert-base-uncased/._____temp/AI-ModelScope/bert-base-uncased/pytorch_model.bin"
        yield PARENT/"PEMLM_ORIGINAL_PROJECT_COMPLETE_20260812_164126/model/bert-base-uncased/._____temp/AI-ModelScope/bert-base-uncased/pytorch_model.bin"
    elif relative.startswith("backbone/model/"):
        yield PARENT/"model/WN18RR_word_embeddings.pt"
        yield PARENT/"PEMLM_ORIGINAL_PROJECT_COMPLETE_20260812_164126/model/WN18RR_word_embeddings.pt"

def validate_assets(link):
    manifest=json.loads((ROOT/"EXTERNAL_ASSET_SHA256.json").read_text(encoding="utf-8"))
    entries=[x for x in manifest["large_assets_excluded"] if x.get("role")=="frozen_foundation_asset"]
    if len(entries)!=2:
        raise RuntimeError("STOP_BAD_FOUNDATION_MANIFEST")
    verified={}
    for entry in entries:
        relative=entry["path"]
        dest=ROOT/relative
        if dest.exists() or dest.is_symlink():
            if not dest.is_file() or dest.stat().st_size!=entry["bytes"] or digest(dest)!=entry["sha256"]:
                raise RuntimeError("STOP_EXISTING_WRONG_FOUNDATION_ASSET "+str(dest))
        else:
            chosen=None
            for candidate in candidates(relative):
                if candidate.is_file() and candidate.stat().st_size==entry["bytes"] and digest(candidate)==entry["sha256"]:
                    chosen=candidate.resolve()
                    break
            if chosen is None:
                raise RuntimeError(
                    "STOP_MISSING_FOUNDATION_ASSET "+str(dest)+"\n"
                    "Expected sha256="+entry["sha256"]+"\n"
                    "Place the exact pretrained asset there or under the standard PEMLM root.")
            if link:
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.symlink_to(chosen)
                print("FOUNDATION_LINKED",dest,"->",chosen)
            else:
                print("FOUNDATION_FOUND_NEEDS_LINK",chosen,"->",dest)
        verified[relative]=entry["sha256"]
    return verified

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--link-assets",action="store_true",
                        help="Symlink only SHA256-matching foundation assets into THIS new project.")
    args=parser.parse_args()
    counts=validate_dataset()
    assets=validate_assets(args.link_assets)
    if SEEDS!=tuple(range(SEEDS[0],SEEDS[-1]+1)) or len(SEEDS)!=len(set(SEEDS)):
        raise RuntimeError("STOP_SEEDS_NOT_INDEPENDENT")
    from training_settings import get_flags
    for seed in SEEDS:
        flags=get_flags(seed,ROOT/"runs"/f"FORMAL_seed{seed}")
        assert flags["--seed"]==str(seed)
        assert flags["--test_data_path"].startswith("/__")
        assert flags["--test_result_json_path"]==""
        assert flags["--mp_target_mode"]=="uniform"
        assert flags["--lambda_mp_target"]=="0.015"
        assert flags["--freeze_base_epochs"]=="0"
        assert flags["--resume_path"]==""
        assert flags["--base_weight_path"]==""
        assert flags["--valid_data_path"]=="data/WN18RR/valid_filter.tsv"
        assert flags["--train_data_path"]=="data/WN18RR/train.tsv"
    code_hashes={p: digest(ROOT/p) for p in [
        "training_settings.py","TRAINING_CONFIG_MP_UNIFORM.json",
        "backbone/WN18RRmain-F-RCP-GATE-MP-v141.py",
        "backbone/WN18RRmain-F-RCP-GATE-MP-v11.py",
        "backbone/qnc_leave_one_out_v1.py",
        "cardinality_calibration.py","typed_role.py"
    ]}
    report={"status":"WN15_CPU_PREFLIGHT_PASS","seeds":list(SEEDS),
            "validation_protocol":"Clean VALID 2824 triples (not raw official 3034)",
            "test_triples_read":False,"fresh_training":True,"wn_dataset":counts,
            "frozen_assets_sha256":assets,"source_sha256":code_hashes,
            "free_disk_gb":round(shutil.disk_usage(ROOT).free/1e9,2)}
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if args.link_assets:
        from train_wn import check_assets
        check_assets()
        print("WN15_ASSETS_AND_PROTOCOL_PASS")
    else:
        print("WN15_PREFLIGHT_AUDIT_PASS_NO_LINK")
if __name__=="__main__":
    main()
