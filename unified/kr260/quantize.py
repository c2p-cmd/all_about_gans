"""Inside the Vitis AI 2.5 docker: quantize the trained UNetCore and compile it (see compile.sh).

python quantize.py <deploy dir> <size>
"""

import os
import subprocess
import sys

import numpy as np
import torch
from pytorch_nndct.apis import torch_quantizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from core import SIZES, UNetCore  # noqa: E402

ARCH = "/opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json"
d, size = sys.argv[1], sys.argv[2]
q = os.path.join(d, "q")
net = UNetCore(SIZES[size])
z = np.load(os.path.join(d, "weights.npz"))
net.load_state_dict({k: torch.from_numpy(np.array(z[k])) for k in z.files})
net.eval()
z = np.load(os.path.join(d, "calib.npz"))
t = {k: torch.from_numpy(z[k]) for k in z.files}
c4 = lambda c: c[:, :, None, None]
one = (t["x"][:1], c4(t["c"][:1]))


def batches(x, c, bs=64):
    for i in range(0, len(x), bs):
        yield x[i : i + bs], c4(c[i : i + bs])


with torch.no_grad():
    qz = torch_quantizer("calib", net, one, output_dir=q)
    for b in batches(t["x"], t["c"]):
        qz.quant_model(*b)
    qz.export_quant_config()
    qz = torch_quantizer("test", net, one, output_dir=q)
    y1 = qz.quant_model(*one)  # first: the export keeps the first batch size it sees, and the DPU needs 1
    err, ref = 0.0, 0.0
    for b in batches(t["x_test"], t["c_test"]):
        yq, yf = qz.quant_model(*b), net(*b)
        err += float((yq - yf).abs().sum())
        ref += float(yf.abs().sum())
    print(
        "RESULT velocity error, INT8 vs float, on %d unseen sampler inputs: %.2f%%"
        % (len(t["x_test"]), 100 * err / ref)
    )
    qz.export_xmodel(output_dir=q, deploy_check=False)
np.savez(os.path.join(d, "check.npz"), x=one[0].numpy(), c=one[1].numpy(), y_sim=y1.numpy())
r = subprocess.run(
    ["vai_c_xir", "-x", os.path.join(q, "UNetCore_int.xmodel"), "-a", ARCH, "-o", d, "-n", "unetcore"],
    capture_output=True,
    text=True,
)
print(
    "\n".join(
        "RESULT " + l for l in (r.stdout + r.stderr).splitlines() if "subgraph number" in l or "assigned to CPU" in l
    )
)
