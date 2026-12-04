import sys
import runpy
from pathlib import Path
import torch

script = str(Path(sys.argv.pop(1)).resolve())
sys.path.insert(0, str(Path(script).parent))

original_load = torch.load

def trusted_checkpoint_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return original_load(*args, **kwargs)

torch.load = trusted_checkpoint_load
runpy.run_path(script, run_name="__main__")
