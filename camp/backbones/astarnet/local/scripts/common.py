import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "WN18RR"
TEST_FILE = ROOT / "test_sealed" / "test_filter.tsv"
CONFIG_FILE = ROOT / "config" / "wn18rr_astarnet_clean.yaml"
RUNS_DIR = ROOT / "runs"
SEEDS = (3101, 3102, 3103, 3104, 3105)
EXPECTED_SHA = {
    "train.tsv": "038612e783c215ee5f3ca9fbfca27b8d0739be1028fe4ee7c174aecf0b83d5df",
    "valid_filter.tsv": "d52fd1af091ece91e3e762d89af6e0db5a60e4b0a0b96dabcf057bd4514ff008",
    "entities.txt": "178f3020f4a4dd7a2b51a93d8f4e95b38f7b431b0eadb5d317a2ce2f0b3097f0",
    "reverse_relations.txt": "19bbc2197fa766728badba20962d8c25caaacb3165b675ab6b91f9c3acc9426f",
    "test_filter.tsv": "3a02fae810e33d05930996eca1edf5529c5f5c4af98d736339051087b677e412",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fin:
        for block in iter(lambda: fin.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def astarnet_repo():
    repo = ROOT / "vendor" / "AStarNet"
    if not (repo / "reasoning" / "model.py").is_file():
        raise RuntimeError(
            "Official A*Net source is missing. Run: bash scripts/clone_astarnet.sh"
        )
    dirty = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain"], text=True
    ).strip()
    if dirty:
        raise RuntimeError("Official A*Net checkout is dirty; restore a clean upstream tree before running")
    sys.path.insert(0, str(repo))
    # Import these modules to register official A*Net model/layer/task classes.
    import reasoning.dataset  # noqa: F401
    import reasoning.layer    # noqa: F401
    import reasoning.model    # noqa: F401
    import reasoning.task     # noqa: F401
    from reasoning import util
    # Register the HRC-compatible mean-tie evaluator before Configurable builds the task.
    scripts_dir = ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import hrc_mean_tie_task  # noqa: F401
    return repo, util


def upstream_commit(repo):
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "UNKNOWN"


def seed_everything(seed):
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def require_single_visible_gpu():
    import torch
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to one physical GPU (recommended 7, 6 or 5)")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            f"Expected exactly one visible CUDA GPU; visible={visible}, "
            f"available={torch.cuda.is_available()}, count={torch.cuda.device_count()}"
        )
    return visible, torch.device("cuda:0")
