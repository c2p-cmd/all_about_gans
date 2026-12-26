"""On the KR260: run the full sampler, UNetCore on the DPU and everything else in float on the ARM CPU.

python3 run_board.py <deploy dir>        # needs unetcore.xmodel, check.npz, board.npz; writes board_out.npz
python3 run_board.py <deploy dir> fid    # the 48k images for scoring, into fid/ (hours; resumable)
"""

import os
import sys
import time

import numpy as np
import vart
import xir

d = sys.argv[1]
graph = xir.Graph.deserialize(os.path.join(d, "unetcore.xmodel"))  # must outlive the runner
dpu = [
    s
    for s in graph.get_root_subgraph().toposort_child_subgraph()
    if s.has_attr("device") and s.get_attr("device").upper() == "DPU"
]
assert len(dpu) == 1
runner = vart.Runner.create_runner(dpu[0], "run")
its, ot = runner.get_input_tensors(), runner.get_output_tensors()[0]
names = ["x" if "input_0" in t.name else "c" for t in its]
assert sorted(names) == ["c", "x"], [t.name for t in its]
scale = {n: 2.0 ** t.get_attr("fix_point") for n, t in zip(names, its)}
buf = {n: np.zeros(tuple(t.dims), np.int8) for n, t in zip(names, its)}
out, oscale = np.zeros(tuple(ot.dims), np.int8), 2.0 ** -ot.get_attr("fix_point")
dpu_s = 0.0


def core(x, c):
    """x (32,32,3), c (128,) float -> v (32,32,3) float"""
    global dpu_s
    for n, v in (("x", x), ("c", c)):
        buf[n][0] = np.clip(np.round(v * scale[n]), -128, 127).reshape(buf[n].shape[1:])
    t0 = time.perf_counter()
    runner.wait(runner.execute_async([buf[n] for n in names], [out]))
    dpu_s += time.perf_counter() - t0
    return out[0].astype(np.float32) * oscale


z = np.load(os.path.join(d, "check.npz"))
y = core(z["x"][0].transpose(1, 2, 0), z["c"].reshape(-1))
print(
    "one pass vs quantizer simulation, max difference in INT8 steps:",
    np.abs(y - z["y_sim"][0].transpose(1, 2, 0)).max() / oscale,
)

b = np.load(os.path.join(d, "board.npz"))
noise, idx, c_cls, c_none, ts, w = b["noise"].transpose(0, 2, 3, 1), b["idx"], b["c_cls"], b["c_none"], b["ts"], b["w"]


def generate(x, row):
    for i in range(len(ts) - 1):
        v = core(x, c_cls[i, row])
        if w[row] != 1:
            v0 = core(x, c_none[i, row])
            v = v0 + w[row] * (v - v0)
        x = x + (ts[i + 1] - ts[i]) * v
    return np.clip(x, -1, 1)


if len(sys.argv) > 2 and sys.argv[2] == "fid":
    from fid_jobs import CHUNK, jobs, noise_for

    os.makedirs(os.path.join(d, "fid"), exist_ok=True)
    t0, done = time.time(), 0
    for name, k, rows in jobs([str(r) for r in b["rows"]]):
        path = os.path.join(d, "fid", "%s_%03d.npy" % (name, k))
        if os.path.exists(path):
            continue
        z = noise_for(name, k).transpose(0, 2, 3, 1)
        im = np.stack([generate(z[n], r) for n, r in enumerate(rows)])
        np.save(path + ".tmp.npy", np.round((im + 1) * 127.5).astype(np.uint8))
        os.replace(path + ".tmp.npy", path)
        done += len(rows)
        print("%s %d: %d images, %.3f s per image" % (name, k, done, (time.time() - t0) / done), flush=True)
    print("FID IMAGES COMPLETE")
    sys.exit()

imgs = np.empty_like(noise)
dpu_s, t0 = 0.0, time.perf_counter()
for n in range(len(noise)):
    imgs[n] = generate(noise[n], idx[n])
s = time.perf_counter() - t0
print("%d images, %.3f s per image (DPU %.3f s)" % (len(noise), s / len(noise), dpu_s / len(noise)))
np.savez(os.path.join(d, "board_out.npz"), img=imgs.transpose(0, 3, 1, 2))
