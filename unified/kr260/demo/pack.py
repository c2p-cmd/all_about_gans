"""On the PC: collect what the demo needs into one folder for the board.

python pack.py ../../export_final ../../deploy_final model
"""

import os
import shutil
import sys

import numpy as np
from safetensors.numpy import load_file

export, deploy, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
w = load_file(os.path.join(export, "unigen.safetensors"))
np.savez(os.path.join(out, "cond.npz"), **{k[5:]: v for k, v in w.items() if k.startswith("cond.")})
g = np.load(os.path.join(export, "golden.npz"))
np.savez(os.path.join(out, "cond_golden.npz"), **{k: g[k] for k in ("style", "a", "b", "mix", "t", "r", "c")})
shutil.copy(os.path.join(export, "config.json"), out)
shutil.copy(os.path.join(deploy, "unetcore.xmodel"), out)
print(sorted(os.listdir(out)))
