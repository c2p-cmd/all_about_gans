"""Files for the Swift app, from export.py's folder.   python export_app.py export_final ../GANs/GANs/Weights
Half precision for the convolutions (what the app ships), full precision for the small CondEncoder."""

import shutil
import sys

import numpy as np
from safetensors.numpy import load_file, save_file

src, app = sys.argv[1:3]
w = load_file(f"{src}/unigen.safetensors")
w = {k: v.astype(np.float16) if k.startswith("core.") else v for k, v in w.items()}
assert all(np.isfinite(v).all() for v in w.values())
save_file(w, f"{src}/unigen_app.safetensors")
shutil.copy(f"{src}/unigen_app.safetensors", f"{app}/unigen.safetensors")
shutil.copy(f"{src}/config.json", f"{app}/unigen_config.json")
z = np.load(f"{src}/golden.npz")
save_file(
    {k: np.ascontiguousarray(z[k].astype(np.int32) if z[k].dtype == np.int64 else z[k]) for k in z.files},
    f"{src}/golden.safetensors",
)
