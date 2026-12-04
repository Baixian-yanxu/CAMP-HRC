import gc
import hashlib
import json
import os
import sys
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

ROOT = Path(os.environ["SIM_BRIDGE_ROOT"]).resolve()
D = ROOT / "CAMP_SIMKGC_WN18RR_XBACKBONE_5SEED_20261112"
N = D / "STRICT_SIMKGC_5SEEDS_B512"
DATA = D / "STRICT_TRAIN_VALID_ONLY"
CODE = D / "SimKGC_official"
OUT = Path(os.environ["SIM_BRIDGE_OUTPUT"]).resolve()
TEST_JSON = OUT / "isolated_data/test.txt.json"

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "5"
assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1
assert OUT.is_dir()
assert not (DATA / "test.txt.json").exists()

assert {
    p.name for p in DATA.glob("*.txt.json")
} == {"train.txt.json", "valid.txt.json"}

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for part in iter(
            lambda: f.read(4 * 1024 * 1024), b""
        ):
            h.update(part)
    return h.hexdigest()

F = ROOT / (
    "DCRCP16_WN_GPU01_NEW_CONTROLS_20261107/"
    "rcp16_dc_formal50_five_gpu.py"
)
T = ROOT / "typedrole_fp_locked_five_valid_fp64.py"
Q = ROOT / (
    "B1_B2_B4_CONTROLLED_20261016/pemlm/"
    "CAMP_WN_QUERY_PILOT_20261102/method_v1/"
    "rcp_cardinality_surprise_v2/Q_query_surprise"
)

assert sha(F) == (
    "78676847535bf3931c96e5b568a3a18273954456d65"
    "aad9d95f124151791ced7"
)
assert sha(T) == (
    "979f57bf788643aadaaaf992f7cf49f2f55b95ebff1d"
    "86f61174b431b98bbac6"
)

for name, expected in (
    ("train.txt.json", 86835),
    ("valid.txt.json", 2824),
    ("entities.json", 40943),
):
    assert len(json.loads(
        (DATA / name).read_text()
    )) == expected, ("DATA_COUNT", name)

# Extract the exact frozen TRAIN-only setup.
# Do not execute the original experiment/output loop.
lines = T.read_text(
    encoding="utf-8-sig"
).splitlines()

assert len(lines) == 316
assert lines[215].startswith("def as_buffers")
assert lines[224].startswith("OUT.mkdir")

fragment = "\n".join(
    lines[:10] + lines[14:223]
) + "\n"

saved_argv = sys.argv[:]
sys.argv = [str(T), str(ROOT)]

env = {
    "__name__": "frozen_train_only_setup",
    "__file__": str(T),
}

exec(
    compile(fragment, str(T) + ":TRAIN_ONLY", "exec"),
    env,
)

sys.argv = saved_argv
os.chdir(CODE)

assert env["LAM"] == 0.25
assert env["formal"].GAMMA == 0.30
assert env["stats"]["pos16_count"] == 16259
assert env["E"] == 40943
assert env["R"] == 22
assert int(env["active"].sum()) == 7

print("FROZEN_FP16_TYPED_ROLE_SETUP_PASS", flush=True)

# Original official SimKGC inference interfaces.
sys.path.insert(0, str(CODE))
from config import args
from predict import BertPredictor
from doc import load_data
from dict_hub import get_entity_dict, get_all_triplet_dict
from rerank import rerank_by_graph

edict = get_entity_dict()
lookup = get_all_triplet_dict()

assert Path(args.valid_path).resolve() == TEST_JSON.resolve()
assert Path(args.train_path).resolve() == (
    DATA / "train.txt.json"
).resolve()
assert {
    Path(x).name for x in lookup.path_list
} == {"train.txt.json", "valid.txt.json", "test.txt.json"}
print("CLEAN_TEST_FILTER_THREE_SPLITS_PASS", flush=True)

ids_sim = [x.entity_id for x in edict.entity_exs]
e2id = env["e2id"]
r2id = env["r2id"]

assert len(set(ids_sim)) == 40943
assert set(ids_sim) == set(e2id), (
    "STOP_ENTITY_MAPPING_BIJECTION"
)

sim_index = {e: i for i, e in enumerate(ids_sim)}

q4_order = [
    k for k, v in sorted(
        e2id.items(), key=lambda kv: kv[1]
    )
]

assert sorted(e2id.values()) == list(range(40943))

col_idx = torch.tensor(
    [sim_index[e] for e in q4_order],
    device="cuda:0",
)

def canonical_relation(s):
    inverse = s.startswith("inverse ")
    raw = s[len("inverse "):] if inverse else s
    base = raw.strip().replace(" ", "_")
    base = base if base.startswith("_") else "_" + base
    key = "be" + base if inverse else base
    assert key in r2id, (
        "STOP_RELATION_MAPPING", s, key
    )
    return key

def rel_id(s):
    return r2id[canonical_relation(s)]

# Verify both implementations use exactly the
# same TRAIN and clean VALID triples.
sim_train = json.loads(
    (DATA / "train.txt.json").read_text()
)
sim_valid = json.loads(
    (DATA / "valid.txt.json").read_text()
)

qvalid = env["qmod0"].read_triplets_from_txt(
    str(Q / "data/WN18RR/valid_filter.tsv")
)

assert len(qvalid) == 2824

from collections import Counter

def normalized_sim_triples(rows):
    return Counter(
        (
            x["head_id"],
            canonical_relation(x["relation"]),
            x["tail_id"],
        )
        for x in rows
    )

assert Counter(tuple(x) for x in env["train"]) == normalized_sim_triples(
    sim_train
), "STOP_TRAIN_SPLIT_MISMATCH"

assert Counter(tuple(x) for x in qvalid) == normalized_sim_triples(
    sim_valid
), "STOP_VALID_SPLIT_MISMATCH"

for x in sim_valid:
    rel_id(x["relation"])
    rel_id("inverse " + x["relation"])

print("TRAIN_VALID_SPLITS_EXACT_PARITY_PASS", flush=True)
print("ENTITY_RELATION_MAPPING_PASS", flush=True)

# Explicitly authorized final TEST evaluation.
# Do not modify the TRAIN/VALID-only Q4 safe_reader.
clean_test_tsv = Q / "data/WN18RR/test_filter.tsv"
with clean_test_tsv.open(encoding="utf-8-sig") as f:
    clean_q4 = [
        tuple(line.rstrip("\r\n").split("\t"))
        for line in f if line.strip()
    ]

assert len(clean_q4) == 2924
assert all(len(row) == 3 for row in clean_q4)
sim_clean = json.loads(TEST_JSON.read_text())

assert len(clean_q4) == len(sim_clean) == 2924
assert Counter(tuple(x) for x in clean_q4) == Counter(
    (
        x["head_id"],
        canonical_relation(x["relation"]),
        x["tail_id"],
    )
    for x in sim_clean
), "STOP_CLEAN_TEST_DATA_PARITY"

for ex in sim_clean:
    assert ex["tail_id"] in lookup.get_neighbors(
        ex["head_id"], ex["relation"]
    ), "STOP_TEST_FILTER_MISSING_FORWARD"
    assert ex["head_id"] in lookup.get_neighbors(
        ex["tail_id"], "inverse " + ex["relation"]
    ), "STOP_TEST_FILTER_MISSING_BACKWARD"

print("CLEAN_TEST_2924_FILTER_AND_MAPPING_PASS", flush=True)

expected_ck = {
    42: "97caa540345cb4b0c79f08511af38c9c7adc59c661e85c639078ccb72875d3be",
    43: "12b243e12be8bc75b56e12a03aa56d8f8381b9ad208c2605de1ab949039889c5",
    44: "80e788eba431a960d9d2ae1a33a5ecc8fbe3979d0beb97f1989a8ca581f56214",
    45: "dc58b6ae94f2ac979bf8adc64da7e903a42ffac558cc7f437a05eb0ef72cd71c",
    46: "448090d32ab0ccce0d68b1ddb118b84341179c0409fd32e080f16ba20136eb41",
}

def checkpoint(seed):
    name = (
        "seed46_RETRAIN_B512"
        if seed == 46 else f"seed{seed}"
    )
    return N / name / "model_best.mdl"

for seed, digest in expected_ck.items():
    assert sha(checkpoint(seed)) == digest, (
        "STOP_CHECKPOINT_SHA", seed
    )

print("SIMKGC_5_BEST_SHA256_PASS", flush=True)

buffers = env["as_buffers"]("cuda:0")
role = torch.as_tensor(
    env["real_score"],
    device="cuda:0",
    dtype=torch.float32,
)

formal = env["formal"]
cell_normalized = env["cell_normalized"]

ARMS = [
    "RAW", "FP16", "FULL",
    "GRAPH", "GRAPH_FP16", "GRAPH_FULL",
]

def filtered_midrank(scores, examples, tails):
    ranks = []

    for i, ex in enumerate(examples):
        gold = tails[i]
        s = scores[i]
        target = s[gold].clone()

        assert bool(torch.isfinite(target))

        neighbors = lookup.get_neighbors(
            ex.head_id, ex.relation
        )

        masked = [
            e2id[e] for e in neighbors
            if e != ex.tail_id
        ]

        if masked:
            s = s.clone()
            s[masked] = -float("inf")

        higher = int((s > target).sum().item())
        equal = int((s == target).sum().item())

        assert equal >= 1

        rank = 1.0 + higher + 0.5 * (equal - 1)
        assert 1.0 <= rank <= 40943

        ranks.append(rank)

    return ranks

def metrics(ranks):
    x = np.asarray(ranks, dtype=np.float64)

    assert len(x) == 5848
    assert x.min() >= 1
    assert x.max() <= 40943

    return {
        "MRR": float(np.mean(1 / x)),
        "Hits@1": float(np.mean(x <= 1)),
        "Hits@3": float(np.mean(x <= 3)),
        "Hits@10": float(np.mean(x <= 10)),
        "MR": float(np.mean(x)),
    }

def official_mrr(mode, seed):
    p = D / (
        "STRICT_FULLCAND_VALID_5SEED_20261113/"
        f"{mode}_seed{seed}/"
        "metrics_valid.txt.json_model_best.mdl.json"
    )
    assert p.is_file()

    lines = [
        s for s in p.read_text().splitlines()
        if s.startswith("average metrics: ")
    ]

    assert len(lines) == 1
    return float(
        json.loads(lines[0].split(": ", 1)[1])["mrr"]
    )

@torch.inference_mode()
def evaluate_seed(seed):
    save = OUT / f"CLEAN_TEST_seed{seed}.json"

    predictor = BertPredictor()
    predictor.load(str(checkpoint(seed)))

    inv_t = float(
        predictor.model.log_inv_t.exp().item()
    )

    assert np.isfinite(inv_t)
    assert 0.1 < inv_t < 1000

    entities = predictor.predict_by_entities(
        edict.entity_exs
    )
    assert tuple(entities.shape) == (40943, 768)

    result = {arm: [] for arm in ARMS}
    max_mass_error = 0.0

    for forward in (True, False):
        examples = load_data(
            str(TEST_JSON),
            add_forward_triplet=forward,
            add_backward_triplet=not forward,
        )

        assert len(examples) == 2924

        hr, _ = predictor.predict_by_examples(examples)

        heads = [e2id[x.head_id] for x in examples]
        rels = [rel_id(x.relation) for x in examples]
        tails = [e2id[x.tail_id] for x in examples]

        for start in range(0, len(examples), 32):
            end = min(start + 32, len(examples))

            exb = examples[start:end]
            h = torch.tensor(
                heads[start:end],
                device="cuda:0",
                dtype=torch.long,
            )
            r = torch.tensor(
                rels[start:end],
                device="cuda:0",
                dtype=torch.long,
            )
            t = torch.tensor(
                tails[start:end],
                device="cuda:0",
                dtype=torch.long,
            )

            cosine = hr[start:end].mm(entities.T)

            for mode in ("RAW", "GRAPH"):
                score = cosine.clone()

                if mode == "GRAPH":
                    args.neighbor_weight = 0.05
                    args.rerank_n_hop = 5
                    rerank_by_graph(score, exb, edict)

                logits = (
                    score * inv_t
                ).index_select(1, col_idx)

                fp, _ = formal.apply_16(
                    logits, h, r, t,
                    False, buffers,
                )

                full = cell_normalized(
                    fp, r, buffers, role
                )

                if start >= 0:
                    cells = buffers["cell16"][r]

                    p0 = fp.to(
                        torch.float64
                    ).softmax(-1)

                    p1 = full.softmax(-1)

                    m0 = torch.zeros(
                        (len(exb), 16),
                        dtype=torch.float64,
                        device="cuda:0",
                    ).scatter_add_(1, cells, p0)

                    m1 = torch.zeros_like(
                        m0
                    ).scatter_add_(1, cells, p1)

                    error = float(
                        (m0 - m1).abs().max()
                    )
                    max_mass_error = max(
                        max_mass_error, error
                    )

                if mode == "RAW":
                    names = ("RAW", "FP16", "FULL")
                else:
                    names = (
                        "GRAPH",
                        "GRAPH_FP16",
                        "GRAPH_FULL",
                    )

                for name, sc in zip(
                    names, (logits, fp, full)
                ):
                    result[name].extend(
                        filtered_midrank(
                            sc,
                            exb,
                            tails[start:end],
                        )
                    )

                args.neighbor_weight = 0.0

        print(
            "VALID_DIRECTION_DONE",
            seed,
            "FORWARD" if forward else "BACKWARD",
            flush=True,
        )

    assert max_mass_error < 3e-6, (
        "STOP_ROLE_CELL_MASS",
        seed,
        max_mass_error,
    )

    ms = {
        arm: metrics(result[arm])
        for arm in ARMS
    }

    assert all(
        len(result[arm]) == 5848 for arm in ARMS
    ), "STOP_INCOMPLETE_TEST_QUERY_RESULTS"

    print(
        "CLEAN_TEST_SIX_ARMS_5848_RANKS_PASS",
        seed,
        flush=True,
    )

    record = {
        "seed": seed,
        "checkpoint_sha256": expected_ck[seed],
        "bridge_source_sha256": sha(Path(__file__)),
        "source_fp_sha256": sha(F),
        "source_role_sha256": sha(T),
        "inverse_temperature": inv_t,
        "queries": 5848,
        "entity_count": 40943,
        "ranking": "filtered_midrank",
        "max_role_cell_mass_error": max_mass_error,
        "no_training": True,
        "test_access": True,
        "metrics": ms,
    }

    with save.open("x") as f:
        json.dump(record, f, indent=2)

    print(
        "CLEAN_TEST_SEED_PASS",
        seed,
        json.dumps({
            k: round(v["MRR"], 8)
            for k, v in ms.items()
        }),
        flush=True,
    )

    del predictor, entities, hr
    gc.collect()
    torch.cuda.empty_cache()

    return record

records = []

for seed in range(42, 47):
    output = OUT / f"CLEAN_TEST_seed{seed}.json"

    if output.is_file():
        item = json.loads(output.read_text())

        assert item["checkpoint_sha256"] == expected_ck[seed]
        assert item["bridge_source_sha256"] == sha(Path(__file__))
        assert set(item["metrics"]) == set(ARMS)

        print(
            "CLEAN_TEST_ALREADY_COMPLETE",
            seed,
            flush=True,
        )
    else:
        item = evaluate_seed(seed)

    records.append(item)

assert len(records) == 5

summary = {
    arm: {
        "mean": mean(
            x["metrics"][arm]["MRR"]
            for x in records
        ),
        "sample_std": stdev(
            x["metrics"][arm]["MRR"]
            for x in records
        ),
    }
    for arm in ARMS
}

for arm, value in summary.items():
    print(
        "CLEAN_TEST_5SEED_SUMMARY",
        arm,
        json.dumps(value),
        flush=True,
    )

gate = {
    "status": "CLEAN_TEST_FINAL_5SEED_PASS",
    "seeds": list(range(42, 47)),
    "seed_count": 5,
    "bridge_source_sha256": sha(Path(__file__)),
    "fp_source_sha256": sha(F),
    "role_source_sha256": sha(T),
    "checkpoint_sha256": {
        str(k): v for k, v in expected_ck.items()
    },
    "files_sha256": {
        str(s): sha(
            OUT / f"CLEAN_TEST_seed{s}.json"
        )
        for s in range(42, 47)
    },
    "summary": summary,
    "test_access": True,
}

with (OUT / "CLEAN_TEST_FINAL_5SEED_GATE.json").open("x") as f:
    json.dump(gate, f, indent=2)

print(
    "SIM5_DCRCP16_CROSSBACKBONE_CLEAN_TEST_PASS",
    flush=True,
)
print("CLEAN_TEST_5848_QUERIES_COMPLETED", flush=True)
