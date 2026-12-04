"""Launch a NEW native-4D WN18RR MP-Uniform training run. This is not a reproduction of frozen original 20D checkpoint bytes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

from training_settings import MAIN_NAME, get_flags

ROOT = Path(__file__).resolve().parent
BACKBONE = ROOT / "backbone"


def check_assets():
    assets = json.loads((ROOT / "EXTERNAL_ASSET_SHA256.json").read_text())
    required = [a for a in assets['large_assets_excluded'] if a.get('role') == 'frozen_foundation_asset']
    if len(required) != 2:
        raise ValueError('STOP_FOUNDATION_ASSET_MANIFEST')
    for entry in required:
        path = ROOT / entry['path']
        if not path.is_file():
            raise FileNotFoundError(f'Place the frozen server asset at {path}')
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(4 << 20), b''):
                h.update(chunk)
        digest = h.hexdigest()
        if digest != entry['sha256']:
            raise ValueError(f'Frozen server asset has the wrong SHA256: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=48)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume-weights", type=Path)
    args = parser.parse_args()
    if os.environ.get("RCP_CARD_SMOKE_ONLY") == "1":
        parser.error("Unset the historical smoke flag")
    if not (os.environ.get("CUDA_VISIBLE_DEVICES") or "").isdigit():
        parser.error("Set CUDA_VISIBLE_DEVICES to one free GPU index")
    check_assets()
    out = args.out.resolve()
    flags = get_flags(args.seed, out)
    if args.resume_weights:
        flags["--resume_path"] = str(args.resume_weights.resolve(strict=True))
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(BACKBONE)
    sys.path.insert(0, str(BACKBONE))
    sys.argv = [MAIN_NAME] + [part for item in flags.items() for part in item]
    runpy.run_path(str(BACKBONE / MAIN_NAME), run_name="__main__")


if __name__ == "__main__":
    main()
