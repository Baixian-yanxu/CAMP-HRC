from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hrc"))

import cardinality_calibration as formal
import typed_role


def read_triplets_from_txt(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as fin:
        for line_no, line in enumerate(fin, 1):
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) != 3 or not all(parts):
                raise RuntimeError(f"Malformed TRAIN triple at {path}:{line_no}")
            rows.append(tuple(parts))
    return rows


def read_entity(path):
    return {
        line.strip(): i
        for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines())
    }


def add_reverse_triples(rows):
    return list(rows) + [(t, "be" + r, h) for h, r, t in rows]


def build_relation_type_profile(train_triples, relation2id):
    """Exact uploaded CAMP relation-type definition; TRAIN-only."""
    head_to_tails = [defaultdict(set) for _ in range(len(relation2id))]
    tail_to_heads = [defaultdict(set) for _ in range(len(relation2id))]
    for h, r, t in train_triples:
        if r in relation2id:
            rid = relation2id[r]
            head_to_tails[rid][h].add(t)
            tail_to_heads[rid][t].add(h)

    types = np.zeros((len(relation2id), 4), dtype=np.float32)
    for rid, (h2t, t2h) in enumerate(zip(head_to_tails, tail_to_heads)):
        tph = (
            np.asarray([len(v) for v in h2t.values()], dtype=np.float32).mean()
            if h2t else 0.0
        )
        hpt = (
            np.asarray([len(v) for v in t2h.values()], dtype=np.float32).mean()
            if t2h else 0.0
        )
        type_id = int(tph >= 1.5) + 2 * int(hpt >= 1.5)
        types[rid, type_id] = 1.0
    return torch.tensor(types, dtype=torch.float32)


def prepare_env():
    # typed_role.py deliberately uses the same relative TRAIN-only paths as the uploaded package.
    import os
    old = Path.cwd()
    os.chdir(ROOT)
    try:
        qmod = SimpleNamespace(
            read_triplets_from_txt=read_triplets_from_txt,
            read_entity=read_entity,
            v11=SimpleNamespace(
                add_reverse_triples=add_reverse_triples,
                build_relation_type_profile=build_relation_type_profile,
            ),
        )
        env = typed_role.prepare_calibration(qmod)
    finally:
        os.chdir(old)
    return env
