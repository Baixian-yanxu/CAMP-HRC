#!/usr/bin/env python3
"""FB15k-237 native4D unified-five preflight; TRAIN + VALID only, no TEST."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent
DATA=ROOT/"backbone/data/FB15k-237"
SPLITS={"train.tsv":(272115,"61099230e4439f90885ca9767739e31e8e32f54736fa1c35952b27997bc7c08a"),
        "valid.tsv":(17535,"749cbe9d923bac7b9354da5614ecfed2e0220256d442c3e04a6b303db1f273d9"),
        "entities.txt":(14541,"7341cc8e03b3b0293d2a3cf7b355513e76a70558a804ad8572bb9847a51fdec1"),
        "reverse_relations.txt":(474,"cb3bfaff126c2ab073afb476f6a5fb667f14c4234e9438aa99ce26293e4994d7")}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1<<22),b""):
            h.update(block)
    return h.hexdigest()

def read_triples(p):
    rows=[]
    with Path(p).open(encoding="utf8") as f:
        for line_no,line in enumerate(f,1):
            x=tuple(line.rstrip("\r\n").split("\t"))
            if len(x)!=3 or not all(x):
                raise RuntimeError("STOP_BAD_TRIPLE:"+str(p)+":"+str(line_no))
            rows.append(x)
    if len(set(rows))!=len(rows):
        raise RuntimeError("STOP_DUPLICATE_TRIPLES:"+str(p))
    return rows

def read_ids(path):
    with Path(path).open(encoding="utf8") as f:
        ids=[line.strip() for line in f]
    if any(not x for x in ids) or len(ids)!=len(set(ids)):
        raise RuntimeError("STOP_BAD_IDS:"+str(path))
    return ids

def validate_dataset():
    for name,(count,digest) in SPLITS.items():
        p=DATA/name
        if not p.is_file() or sha(p)!=digest:
            raise RuntimeError("STOP_FB_FROZEN_DATA_SHA:"+name)
        with p.open(encoding="utf8") as f:
            if sum(1 for _ in f)!=count:
                raise RuntimeError("STOP_FB_FROZEN_DATA_COUNT:"+name)
    train=read_triples(DATA/"train.tsv")
    valid=read_triples(DATA/"valid.tsv")
    if set(train)&set(valid):
        raise RuntimeError("STOP_TRAIN_VALID_OVERLAP")
    entities=read_ids(DATA/"entities.txt")
    relations=read_ids(DATA/"reverse_relations.txt")
    E=set(entities);R=set(relations)
    if any(h not in E or t not in E or r not in R for h,r,t in train+valid):
        raise RuntimeError("STOP_FB_CATALOG_MISSING_TRIPLE")
    originals={r for _,r,_ in train}
    if len(originals)!=237 or any("/be"+r not in R for r in originals):
        raise RuntimeError("STOP_FB_INVERSE_RELATION_MAPPING")
    if any(r.startswith("/be") for r in originals):
        raise RuntimeError("STOP_FB_ORIGINAL_RELATION_COLLISION")
    # SAFE61 serialization puts all entity/relation and special tokens in added_tokens.
    tokpath=ROOT/"backbone/model/FB15k237_tokenizer_SAFE61.json"
    tok=json.loads(tokpath.read_text(encoding="utf8"))
    added=tok.get("added_tokens",[])
    vocab={x["content"]:int(x["id"]) for x in added}
    if not(len(added)==15020 and len(vocab)==15020 and set(vocab.values())==set(range(15020))):
        raise RuntimeError("STOP_SAFE61_TOKENIZER_LAYOUT")
    if not E.issubset(vocab) or not R.issubset(vocab):
        raise RuntimeError("STOP_SAFE61_VOCAB_MISSING_ENTITY_OR_RELATION")
    for special in ("[CLS]","[SEP]","[MASK]","[PAD]","[UNK]"):
        if special not in vocab:
            raise RuntimeError("STOP_SAFE61_SPECIAL_TOKEN_MISSING:"+special)
    return {"train":len(train),"valid":len(valid),"train_directed":len(train)*2,
            "valid_directed":len(valid)*2,"entities":len(entities),"original_relations":len(originals),
            "directed_relations":len(relations),"tokenizer_items":len(added)}

def validate_assets(link:bool):
    entries=json.loads((ROOT/"FB_FOUNDATION_SHA256.json").read_text(encoding="utf8"))["assets"]
    results={}
    for entry in entries:
        dst=ROOT/entry["path"]
        expected=entry["sha256"]
        if dst.exists() or dst.is_symlink():
            if not dst.is_file() or dst.stat().st_size!=entry["expected_bytes"] or sha(dst)!=expected:
                raise RuntimeError("STOP_EXISTING_FOUNDATION_ASSET_WRONG:"+str(dst))
        else:
            src=None
            for item in entry["candidates"]:
                choice=PARENT/item
                if choice.is_file() and choice.stat().st_size==entry["expected_bytes"] and sha(choice)==expected:
                    src=choice.resolve()
                    break
            if src is None:
                raise RuntimeError("STOP_REQUIRED_FOUNDATION_ASSET_NOT_FOUND:"+str(dst)+
                                   " expected SHA256 "+expected+
                                   " provide the exact file from previous FB frozen project")
            if link:
                dst.parent.mkdir(parents=True,exist_ok=True)
                dst.symlink_to(src)
                print("FB_FOUNDATION_VERIFIED_LINK",dst,"->",src,flush=True)
            else:
                print("FB_FOUNDATION_FOUND_WOULD_LINK",src,flush=True)
        results[entry["path"]]=expected
    return results

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--link-assets",action="store_true")
    a=parser.parse_args()
    dataset=validate_dataset()
    assets=validate_assets(a.link_assets)
    config=json.loads((ROOT/"FROZEN_FB5_PROTOCOL.json").read_text(encoding="utf8"))
    assert config["seeds"]==[42,43,44,45,46]
    assert config["mp_target_mode"]=="uniform"
    f=config["model_flags"]
    assert f["--lambda_mp_target"]=="0.015"
    assert f["--mp_target_mode"]=="uniform"
    assert f["--freeze_base_epochs"]=="0" and f["--resume_path"]=="" and f["--base_weight_path"]==""
    assert f["--test_data_path"].startswith("/__FB15K237_TEST_FORBIDDEN__")
    assert not (DATA/"test.tsv").exists() and not (DATA/"test.txt").exists()
    hashes={}
    for filename in ["backbone/FB15k237main_native4d.py","backbone/FB15k237core_native4d.py",
                     "backbone/qnc_leave_one_out_v1.py",
                     "cardinality_calibration.py","typed_role.py",
                     "FROZEN_FB5_PROTOCOL.json"]:
        hashes[filename]=sha(ROOT/filename)
    report={"status":"FB5_PREFLIGHT_PASS","dataset":dataset,
            "assets":assets,"source_sha256":hashes,
            "test_read":False,
            "available_disk_GB":round(shutil.disk_usage(ROOT).free/1e9,2)}
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    if a.link_assets:
        print("FB5_ASSETS_AND_PROTOCOL_PASS",flush=True)
    else:
        print("FB5_CPU_PREFLIGHT_NO_LINK_PASS",flush=True)
if __name__=="__main__":main()
