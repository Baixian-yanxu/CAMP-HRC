from pathlib import Path
from collections import defaultdict
from itertools import product
import csv
import hashlib
import json
import statistics
import zipfile
import numpy as np

P = Path.cwd().resolve()
W = P / "CAMP_WN18RR_NATIVE4D_15SEED"
R = W / "runs"

REPLAY = R / "WN18RR_TOP5_TEST_FLOAT_RANK_REPLAY_20261117"
OUT = R / "WN18RR_TOP5_NINEARM_4TYPE_SIGNIFICANCE_20261117"

DEST = (
    P / "CAMP_FINAL_5SEED_ARCHIVES_20261116"
    / "CAMP_WN18RR_TOP5_NINEARM_4TYPE_SIGNIFICANCE_20261117.zip"
)

SEEDS = (70, 60, 59, 61, 71)

ARMS = (
    "M0_RAW",
    "M1_FP16",
    "M2_ROLE_ONLY",
    "M3_NOX_ROLE_4BIN",
    "M4_FACTOR_G_ROLE",
    "M5_FULL",
    "M6_SHUFFLED_ROLE",
    "M7_SHUFFLED16",
    "M3_MATCHED_16BIN",
)

GROUPS = ("ALL", "1-1", "1-N", "N-1", "N-N")

METRICS = (
    "MR",
    "MRR",
    "Hits@1",
    "Hits@3",
    "Hits@10",
)

TSHA = "3a02fae810e33d05930996eca1edf5529c5f5c4af98d736339051087b677e412"
TRSHA = "038612e783c215ee5f3ca9fbfca27b8d0739be1028fe4ee7c174aecf0b83d5df"

N = 2924
B = 4000
PERM = 10000
RANDOM_SEED = 20261117


def must(ok, reason):
    if not ok:
        raise RuntimeError("STOP_" + reason)


def readj(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def triples(path):
    rows = [
        tuple(line.rstrip("\r\n").split("\t"))
        for line in path.open(encoding="utf-8")
    ]
    must(all(len(row) == 3 for row in rows),
         "BAD_TRIPLE_FORMAT_" + path.name)
    return rows


def csvwrite(name, rows):
    with (OUT / name).open(
        "x", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0

    for j, i in enumerate(order):
        running = max(
            running,
            float(p[i]) * (len(p) - j)
        )
        adjusted[i] = min(1.0, running)

    return adjusted


def ci(values):
    return [
        float(x)
        for x in np.quantile(values, [0.025, 0.975])
    ]


def metric_values(ranks):
    return {
        "MR": float(np.mean(ranks)),
        "MRR": float(np.mean(1.0 / ranks)),
        "Hits@1": float(np.mean(ranks <= 1)),
        "Hits@3": float(np.mean(ranks <= 3)),
        "Hits@10": float(np.mean(ranks <= 10)),
    }


print("=" * 78)
print("WN18RR TOP5 NINE-ARM FOUR-TYPE PAIRED SIGNIFICANCE")
print("=" * 78)

must(P.name == "PEMLM-KGC-main", "WRONG_PROJECT")
must(
    not OUT.exists() and not DEST.exists(),
    "STATISTICS_OUTPUT_ALREADY_EXISTS"
)

trainp = W / "backbone/data/WN18RR/train.tsv"
testp = P / "data/WN18RR/test_filter.tsv"

must(
    digest(trainp) == TRSHA,
    "TRAIN_SHA256_MISMATCH"
)
must(
    digest(testp) == TSHA,
    "OFFICIAL_TEST_SHA256_MISMATCH"
)

train = triples(trainp)
test = triples(testp)

must(
    len(train) == 86835 and len(test) == N,
    "DATA_COUNT_MISMATCH"
)

import sys
sys.path.insert(0, str(W))

from analyze_4types_wn15 import (
    build_relation_types,
    relation_dictionary,
)

relations = relation_dictionary(
    W / "backbone/data/WN18RR/reverse_relations.txt"
)

types = build_relation_types(train, relations)

must(
    [list(types.values()).count(i) for i in range(4)]
    == [4, 7, 7, 4],
    "RELATION_TYPE_COUNTS"
)

expected_rel = np.asarray(
    [relations[r] for _, r, _ in test]
    + [relations["be" + r] for _, r, _ in test],
    dtype=np.int32
)

directed_types = np.asarray(
    [types[r] for _, r, _ in test]
    + [types["be" + r] for _, r, _ in test],
    dtype=np.int8
)

typepair = np.stack(
    (
        directed_types[:N],
        directed_types[N:]
    ),
    axis=-1
)

masks = np.stack(
    (
        np.ones((N, 2)),
        *((typepair == i).astype(float) for i in range(4))
    )
)

denom = masks.sum(axis=(1, 2))

must(
    denom.astype(int).tolist()
    == [5848, 84, 1752, 1752, 2260],
    "FOUR_TYPE_TEST_QUERY_COUNTS"
)

by_relation = defaultdict(list)

for i, (_, r, _) in enumerate(test):
    by_relation[r].append(i)

strata = [
    np.asarray(v, dtype=np.int32)
    for v in by_relation.values()
]

must(len(strata) == 11, "BASE_RELATION_COUNT")

rank_runs = []
audit = []
weight_refs = []

print()
print("[1] OFFICIAL REPORT AND FLOAT32 RANK AUDIT")

for seed in SEEDS:

    run = R / f"FORMAL_seed{seed}"

    meta = readj(run / "COMPLETE_VALID.json")
    original = readj(run / "TEST_CLEAN_9ARMS.json")

    must(
        meta["mode"] == "formal"
        and meta["seed"] == seed
        and meta["epochs_complete"] == 50,
        f"CHECKPOINT_METADATA_{seed}"
    )

    must(
        original["status"] == "FROZEN_NATIVE4D_OFFICIAL_TEST_PASS"
        and original["seed"] == seed
        and original["test_sha256"] == TSHA
        and original["test_queries"] == 2 * N,
        f"OFFICIAL_REPORT_{seed}"
    )

    must(
        original["checkpoint_sha256"]
        == meta["checkpoint_sha256"]
        and original["model_source_sha256"]
        == meta["backbone_sha256"],
        f"SOURCE_IDENTITY_{seed}"
    )

    must(
        tuple(original["metrics"]) == ARMS,
        f"NINE_ARMS_{seed}"
    )

    ck = run / "best.pth"

    must(ck.is_file(), f"CHECKPOINT_MISSING_{seed}")
    must(
        digest(ck) == meta["checkpoint_sha256"],
        f"CHECKPOINT_SHA256_{seed}"
    )

    weight_refs.append({
        "seed": seed,
        "path": str(ck),
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "bytes": ck.stat().st_size,
        "included_in_archive": False,
    })

    path = (
        REPLAY / f"seed{seed}"
        / "TEST_REPLAY_FLOAT32_RANKS_9ARMS.npz"
    )

    with np.load(path, allow_pickle=False) as z:

        must(
            set(ARMS).issubset(z.files)
            and "relation_ids" in z.files,
            f"RANK_FIELDS_{seed}"
        )

        rel = np.asarray(
            z["relation_ids"],
            dtype=np.int32
        )

        must(
            np.array_equal(rel, expected_rel),
            f"QUERY_ORDER_{seed}"
        )

        values = []

        for arm in ARMS:

            v = z[arm]

            must(
                v.shape == (2 * N,)
                and v.dtype == np.float32
                and np.isfinite(v).all()
                and (v >= 1).all()
                and (v <= 40943).all(),
                f"RANK_DATA_{seed}_{arm}"
            )

            x = v.astype(np.float64)

            fresh = metric_values(x)
            official = original["metrics"][arm]

            row = {
                "seed": seed,
                "arm": arm,
            }

            for key, value in fresh.items():

                refkey = (
                    key
                    if key in official
                    else key.replace("Hits@", "Hit@")
                )

                delta = value - float(official[refkey])

                row[key + "_delta"] = delta

                limit = (
                    0.001 if key == "MR"
                    else 5e-9 if key == "MRR"
                    else 1e-12
                )

                must(
                    abs(delta) <= limit,
                    f"METRIC_PARITY_{seed}_{arm}_{key}"
                )

            relation_error = 0.0

            for rid, rs in original["per_relation_mrr"].items():

                selected = rel == int(rid)

                must(
                    selected.any(),
                    f"RELATION_EMPTY_{seed}_{rid}"
                )

                observed = float(
                    np.mean(1.0 / x[selected])
                )

                reference = float(rs[arm])

                relation_error += (
                    selected.sum()
                    * abs(observed - reference)
                )

            relation_error /= 2 * N

            must(
                relation_error <= 5e-9,
                f"RELATION_PARITY_{seed}_{arm}"
            )

            row["relation_weighted_abs_MRR_error"] = (
                relation_error
            )

            audit.append(row)
            values.append(x)

    rank_runs.append(np.stack(values))

    print(
        "CERTIFIED_SEED",
        seed,
        "NINE_ARMS_PASS",
        flush=True
    )

rank = np.stack(rank_runs)

print()
print("[2] ALL NINE ARMS / FOUR TYPES: MEAN +/- SD")

per_seed = []
summary = []

for gi, group in enumerate(GROUPS):

    selected = (
        np.ones(2 * N, dtype=bool)
        if gi == 0
        else directed_types == gi - 1
    )

    for ai, arm in enumerate(ARMS):

        rows = []

        for si, seed in enumerate(SEEDS):

            values = metric_values(
                rank[si, ai, selected]
            )

            rows.append(values)

            per_seed.append({
                "group": group,
                "seed": seed,
                "arm": arm,
                "queries": int(selected.sum()),
                **values,
            })

        rec = {
            "group": group,
            "arm": arm,
            "queries": int(selected.sum()),
        }

        for key in METRICS:

            observations = [
                item[key] for item in rows
            ]

            mean = statistics.mean(observations)
            sd = statistics.stdev(observations)

            rec[key + "_mean"] = mean
            rec[key + "_sd"] = sd
            rec[key + "_mean_plusminus_sd"] = (
                f"{mean:.6f} ± {sd:.6f}"
            )

        summary.append(rec)

print()
print("[3] PAIRED BOOTSTRAP AND SIGNIFICANCE TESTS")

recip = 1.0 / rank

paired = np.stack(
    (
        recip[:, :, :N],
        recip[:, :, N:]
    ),
    axis=-1
)

others = [
    i for i, arm in enumerate(ARMS)
    if arm != "M5_FULL"
]

diff = (
    paired[:, 5:6, :, :]
    - paired[:, others, :, :]
)

weighted = np.einsum(
    "sant,gnt->sgan",
    diff,
    masks,
    optimize=True
)

seed_obs = (
    weighted.sum(axis=-1)
    / denom[None, :, None]
)

obs = seed_obs.mean(axis=0)

rng = np.random.default_rng(RANDOM_SEED)


def sample_triples():
    return np.concatenate([
        s[rng.integers(0, len(s), len(s))]
        for s in strata
    ])


fixed = weighted.mean(axis=0)

boot_fixed = np.empty((B, 5, 8))
boot_hier = np.empty((B, 5, 8))

for b in range(B):

    ix = sample_triples()

    boot_fixed[b] = (
        fixed[:, :, ix].sum(axis=2)
        / denom[:, None]
    )

    ix = sample_triples()

    draw = rng.integers(0, 5, 5)

    boot_hier[b] = (
        weighted[draw].mean(axis=0)[:, :, ix].sum(axis=2)
        / denom[:, None]
    )

    if (b + 1) % 1000 == 0:
        print(
            "BOOTSTRAP_DONE",
            b + 1,
            "/",
            B,
            flush=True
        )

# Exact five-seed sign-flip: 2^5 = 32 possibilities.

signs = np.asarray(
    list(product((-1.0, 1.0), repeat=5))
)

seed_null = (
    signs @ seed_obs.reshape(5, 40)
) / 5

obs_flat = obs.reshape(40)

seed_p = np.mean(
    abs(seed_null)
    >= abs(obs_flat)[None, :] - 1e-14,
    axis=0
)

# Paired permutation:
# one common sign per original triple,
# keeping its two directed queries together.

cluster = fixed.reshape(40, N)

norm = np.repeat(denom, 8)

perm_counter = np.zeros(
    40,
    dtype=np.int64
)

for start in range(0, PERM, 200):

    count = min(200, PERM - start)

    flips = (
        rng.integers(
            0, 2,
            size=(N, count),
            dtype=np.int8
        ) * 2 - 1
    ).astype(float)

    null = (
        cluster @ flips
    ) / norm[:, None]

    perm_counter += np.sum(
        abs(null)
        >= abs(obs_flat)[:, None] - 1e-14,
        axis=1
    )

perm_p = (
    perm_counter + 1
) / (PERM + 1)

holm40 = holm(perm_p)

holm8 = np.concatenate([
    holm(perm_p[i * 8:(i + 1) * 8])
    for i in range(5)
])

# Sensitivity analysis:
# exact sign-flip on 11 original relation families.

family = np.stack([
    cluster[:, s].sum(axis=1) / norm
    for s in strata
], axis=1)

family_signs = np.asarray(
    list(product((-1.0, 1.0), repeat=11))
)

family_p = np.mean(
    abs(family @ family_signs.T)
    >= abs(obs_flat)[:, None] - 1e-14,
    axis=1
)

tests = []

for gi, group in enumerate(GROUPS):

    for ai, reference in enumerate(others):

        pos = gi * 8 + ai

        low, high = ci(
            boot_fixed[:, gi, ai]
        )

        hierarchical_low, hierarchical_high = ci(
            boot_hier[:, gi, ai]
        )

        tests.append({
            "group": group,
            "directed_queries": int(denom[gi]),
            "comparison": (
                "M5_FULL - " + ARMS[reference]
            ),
            "paired_MRR_delta_mean": float(
                obs[gi, ai]
            ),
            "paired_MRR_delta_seed_sd": float(
                np.std(
                    seed_obs[:, gi, ai],
                    ddof=1
                )
            ),
            "fixed_seeds_triple_cluster_CI95_low": low,
            "fixed_seeds_triple_cluster_CI95_high": high,
            "seed_plus_triple_CI95_low": hierarchical_low,
            "seed_plus_triple_CI95_high": hierarchical_high,
            "five_seed_exact_two_sided_signflip_p": float(
                seed_p[pos]
            ),
            "paired_triple_two_sided_permutation_p": float(
                perm_p[pos]
            ),
            "paired_triple_permutation_Holm8_within_type_p": float(
                holm8[pos]
            ),
            "paired_triple_permutation_Holm40_all_tests_p": float(
                holm40[pos]
            ),
            "base_relation_11family_exact_two_sided_signflip_p": float(
                family_p[pos]
            ),
        })

print()
print("[4] SAVING COMPLETE STATISTICS")

OUT.mkdir(parents=True)

csvwrite(
    "01_ALL9_FOURTYPE_MEAN_SD.csv",
    summary
)

csvwrite(
    "02_ALL9_FOURTYPE_PER_SEED.csv",
    per_seed
)

csvwrite(
    "03_ALL40_PAIRED_P_CI.csv",
    tests
)

csvwrite(
    "04_ALL45_RANK_REPLAY_AUDIT.csv",
    audit
)

np.savez_compressed(
    OUT / "05_BOOTSTRAP_DRAWS.npz",
    fixed_seed_conditional=boot_fixed,
    seed_plus_triple=boot_hier,
    observed_deltas=obs,
)

method = {
    "dataset": "WN18RR",
    "split": "Clean official TEST",
    "seeds": SEEDS,
    "arms": ARMS,
    "groups": GROUPS,
    "training": (
        "Frozen checkpoints; no model retraining; "
        "no TEST-based calibration"
    ),
    "test_sha256": TSHA,
    "train_sha256": TRSHA,
    "n_test_original_triples": N,
    "n_test_directed_queries": 2 * N,
    "directed_group_query_counts": dict(
        zip(
            GROUPS,
            denom.astype(int).tolist()
        )
    ),
    "relation_types": (
        "Train-only directed relation; "
        "mean distinct tails/head and heads/tail cutoff 1.5"
    ),
    "metric_std": (
        "Unbiased sample standard deviation "
        "across five selected checkpoint seeds"
    ),
    "bootstrap_draws": B,
    "permutation_draws": PERM,
    "random_seed": RANDOM_SEED,
    "bootstrap_unit": (
        "Original test triple; head and tail "
        "prediction queries remain paired"
    ),
    "bootstrap_stratification": (
        "11 original forward relations"
    ),
    "fixed_seed_CI": (
        "2.5th and 97.5th percentiles "
        "of triple-cluster bootstrap, "
        "averaged over fixed five seeds"
    ),
    "two_level_CI": (
        "Resample seeds and test triples "
        "with replacement"
    ),
    "seed_p": (
        "Exact two-sided sign-flip across five "
        "paired seed differences, 32 permutations"
    ),
    "triple_p": (
        "Two-sided paired randomization; "
        "shared sign-flip for both directions "
        "of each test triple; 10000 draws"
    ),
    "holm8": (
        "Holm adjustment over eight comparisons "
        "within each relation type"
    ),
    "holm40": (
        "Holm adjustment over all 40 comparisons"
    ),
    "relation_family_p": (
        "11 original relation clusters; "
        "exact 2048-pattern sign-flip sensitivity test"
    ),
    "inferential_scope": (
        "Conditional on the five selected checkpoints "
        "and this benchmark; KG triples can share entities"
    ),
    "checkpoint_weights": (
        "Excluded; retain paths and SHA256 references"
    ),
}

(OUT / "06_METHOD_AND_PROVENANCE.json").write_text(
    json.dumps(
        method,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

(OUT / "07_WEIGHT_PATHS_SHA256.json").write_text(
    json.dumps(
        weight_refs,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

(OUT / "08_FINAL_RESULT.json").write_text(
    json.dumps(
        {
            "status": "WN18RR_TOP5_NINEARM_PAIRED_STATISTICS_PASS",
            "all_arm_by_type": summary,
            "paired_tests": tests,
            "method": method,
        },
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print()
print("========== MAIN EIGHT PAIRED COMPARISONS ==========")

for t in tests[:8]:

    print(
        t["comparison"],
        "DELTA",
        f'{t["paired_MRR_delta_mean"]:+.6f}',
        "CI95",
        (
            f'[{t["fixed_seeds_triple_cluster_CI95_low"]:+.6f},'
            f'{t["fixed_seeds_triple_cluster_CI95_high"]:+.6f}]'
        ),
        "P_TRIPLE",
        f'{t["paired_triple_two_sided_permutation_p"]:.6g}',
        "P_HOLM8",
        f'{t["paired_triple_permutation_Holm8_within_type_p"]:.6g}',
        "P_SEED",
        f'{t["five_seed_exact_two_sided_signflip_p"]:.6g}',
    )

print()
print("========== FOUR TYPES: FULL VS RAW ==========")

for gi, group in enumerate(GROUPS):

    t = tests[gi * 8]

    print(
        group,
        "N",
        t["directed_queries"],
        "DELTA",
        f'{t["paired_MRR_delta_mean"]:+.6f}',
        "CI95",
        (
            f'[{t["fixed_seeds_triple_cluster_CI95_low"]:+.6f},'
            f'{t["fixed_seeds_triple_cluster_CI95_high"]:+.6f}]'
        ),
        "P_TRIPLE",
        f'{t["paired_triple_two_sided_permutation_p"]:.6g}',
    )

print()
print("========== ALL NINE ARMS BY RELATION TYPE ==========")

for t in summary:

    print(
        t["group"],
        t["arm"],
        f'{t["MRR_mean"]:.6f}',
        "+/-",
        f'{t["MRR_sd"]:.6f}',
    )

print()
print("[5] PACKAGING COMPLETE SCIENTIFIC EVIDENCE")

files = []

for path in sorted(OUT.iterdir()):

    files.append((
        path,
        "01_STATISTICS/" + path.name
    ))

for seed in SEEDS:

    files.extend([
        (
            R / f"FORMAL_seed{seed}/TEST_CLEAN_9ARMS.json",
            f"02_ORIGINAL_TEST/seed{seed}/TEST_CLEAN_9ARMS.json"
        ),
        (
            R / f"FORMAL_seed{seed}/COMPLETE_VALID.json",
            f"02_ORIGINAL_TEST/seed{seed}/COMPLETE_VALID.json"
        ),
        (
            REPLAY
            / f"seed{seed}/TEST_REPLAY_FLOAT32_RANKS_9ARMS.npz",
            f"03_FLOAT32_RANKS/seed{seed}/TEST_REPLAY_FLOAT32_RANKS_9ARMS.npz"
        ),
    ])

source_paths = [
    Path(__file__).resolve(),
    P / "CAMP_FINAL_FOUR_DATASET_TEST_20261116.py",
    P / "CAMP_WN18RR_NINEARM_TEST_RANK_CAPTURE_20261117.py",
    P / "CAMP_WN18RR_NINEARM_TEST_RANK_CAPTURE_V2_20261117.py",
    P / "CAMP_WN18RR_NINEARM_TEST_RANK_CAPTURE_V3_20261117.py",
    P / "CAMP_WN18RR_NINEARM_TEST_RANK_CAPTURE_V4_20261117.py",
    W / "analyze_4types_wn15.py",
    W / "training_settings.py",
    W / "typed_role.py",
    W / "cardinality_calibration.py",
    W / "evaluation_helpers.py",
    W / "backbone/WN18RRmain-F-RCP-GATE-MP-v141.py",
]

for path in source_paths:

    if path.is_file():

        files.append((
            path,
            "04_SOURCE/" + path.name
        ))

for path in (
    testp,
    trainp,
    W / "backbone/data/WN18RR/reverse_relations.txt"
):

    files.append((
        path,
        "05_DATA/" + path.name
    ))

previous_dirs = [
    "WN18RR_TOP5_TEST_STATISTICS_20261117",
    "WN15_4TYPE_VALID_TIE_SAFE_20261117",
]

for dirname in previous_dirs:

    folder = R / dirname

    if folder.is_dir():

        for path in folder.iterdir():

            if (
                path.is_file()
                and path.suffix in (".json", ".csv", ".tex")
            ):

                files.append((
                    path,
                    "06_PREVIOUS_FOURTYPE/"
                    + dirname + "/"
                    + path.name
                ))

must(
    all(
        path.is_file() and not path.is_symlink()
        for path, _ in files
    ),
    "ARCHIVE_SOURCE_INVALID"
)

must(
    len(set(name for _, name in files))
    == len(files),
    "ARCHIVE_NAME_COLLISION"
)

manifest = {
    "status": "WN18RR_TOP5_PAIRED_SIGNIFICANCE_ARCHIVE_PASS",
    "included_files": [],
    "excluded_large_weights": weight_refs,
}

for path, name in files:

    manifest["included_files"].append({
        "archive_path": name,
        "source_absolute_path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": digest(path),
    })

DEST.parent.mkdir(
    parents=True,
    exist_ok=True
)

with zipfile.ZipFile(
    DEST,
    "x",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=6
) as z:

    z.writestr(
        "00_SHA256_MANIFEST.json",
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2
        )
    )

    for path, name in files:
        z.write(path, name)

with zipfile.ZipFile(DEST) as z:

    must(
        z.testzip() is None,
        "ZIP_CRC_VALIDATION"
    )

    for entry in manifest["included_files"]:

        actual = hashlib.sha256(
            z.read(entry["archive_path"])
        ).hexdigest()

        must(
            actual == entry["sha256"],
            "ZIP_SHA256_" + entry["archive_path"]
        )

print()
print("=" * 78)
print("WN18RR_TOP5_NINEARM_4TYPE_PAIRED_STATISTICS_AND_ARCHIVE_PASS")
print("=" * 78)

print("STATS_DIRECTORY:", OUT)
print("ARCHIVE:", DEST)
print("ARCHIVE_SHA256:", digest(DEST))
print("EVIDENCE_FILES:", len(files))
print("LARGE_WEIGHT_FILES_INCLUDED: 0")
print("ORIGINAL_MODELS_AND_TEST_REPORTS_UNCHANGED")
