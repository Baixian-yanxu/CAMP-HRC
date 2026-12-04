"""Copy the WN18RR source tree and overlay an exact experimental variant."""
import argparse
from pathlib import Path
import shutil
root = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("variant", choices=['mp/MP_FULL','mp/MP_OFF','mp/MP_CURRENT_LABEL','low_resource/LR20','low_resource/LR40','low_resource/LR60','low_resource/LR80'])
p.add_argument("destination", type=Path)
a = p.parse_args()
shutil.copytree(root / "camp/wn18rr", a.destination, ignore=shutil.ignore_patterns("runs","__pycache__"))
overlay = root / "camp/variants" / a.variant
if overlay.exists():
    shutil.copytree(overlay, a.destination, dirs_exist_ok=True)
print(a.destination.resolve())
