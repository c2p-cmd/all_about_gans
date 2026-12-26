"""UniGen on the KR260 without PyTorch: UNetCore on the DPU, the rest in NumPy on the ARM CPU."""

import glob
import json
import math
import os
import threading
import time

import numpy as np

N_FREQ = 64


def time_features(t):
    """(N,) -> (N, 128), the same waves as cond.py"""
    f = np.exp(-math.log(1000.0) * np.arange(N_FREQ, dtype=np.float32) / (N_FREQ - 1))
    a = 1000.0 * t[:, None] * f[None]
    return np.concatenate([np.cos(a), np.sin(a)], 1).astype(np.float32)


def silu(x):
    return x / (1 + np.exp(-x))


class CondEncoder:
    """NumPy copy of cond.py. (N,) labels and times -> (N, 128)"""

    def __init__(self, path):
        with np.load(path) as z:
            self.w = {k: z[k] for k in z.files}

    def linear(self, name, x):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def __call__(self, style, a, b, mix, t, r):
        ea, eb = self.w["cls.weight"][a], self.w["cls.weight"][b]
        h = [
            self.w["style.weight"][style],
            ea + mix[:, None] * (eb - ea),
            self.linear("time_t", time_features(t)),
            self.linear("time_dt", time_features(t - r)),
        ]
        h = silu(self.linear("fc1", np.concatenate(h, 1)))
        h = silu(self.linear("fc2", h))
        return np.tanh(self.linear("fc3", h))


class DPUCore:
    """UNetCore as one INT8 DPU subgraph. Not thread-safe: hold Engine.lock."""

    def __init__(self, xmodel):
        import vart
        import xir

        self.graph = xir.Graph.deserialize(xmodel)  # must outlive the runner
        subs = self.graph.get_root_subgraph().toposort_child_subgraph()
        dpu = [s for s in subs if s.has_attr("device") and s.get_attr("device").upper() == "DPU"]
        assert len(dpu) == 1, "expected one DPU subgraph, found %d" % len(dpu)
        self.runner = vart.Runner.create_runner(dpu[0], "run")
        its, ot = self.runner.get_input_tensors(), self.runner.get_output_tensors()[0]
        self.names = ["x" if "input_0" in t.name else "c" for t in its]
        assert sorted(self.names) == ["c", "x"], [t.name for t in its]
        self.scale = {n: 2.0 ** t.get_attr("fix_point") for n, t in zip(self.names, its)}
        self.buf = {n: np.zeros(tuple(t.dims), np.int8) for n, t in zip(self.names, its)}
        self.out, self.oscale = np.zeros(tuple(ot.dims), np.int8), 2.0 ** -ot.get_attr("fix_point")
        self.seconds = 0.0

    def __call__(self, x, c):
        """x (32, 32, 3), c (128,) -> velocity (32, 32, 3)"""
        for n, v in (("x", x), ("c", c)):
            self.buf[n][0] = np.clip(np.round(v * self.scale[n]), -128, 127).reshape(self.buf[n].shape[1:])
        t0 = time.perf_counter()
        self.runner.wait(self.runner.execute_async([self.buf[n] for n in self.names], [self.out]))
        self.seconds += time.perf_counter() - t0
        return self.out[0].astype(np.float32) * self.oscale


class PowerMeter:
    """Whole-board power from the KR260's INA260 sensor, averaged while the `with` block runs."""

    def __init__(self):
        self.path = None
        for name in glob.glob("/sys/class/hwmon/hwmon*/name"):
            with open(name) as f:
                if f.read().startswith("ina260"):
                    self.path = os.path.join(os.path.dirname(name), "power1_input")

    def read(self):
        """watts, or None without a sensor"""
        try:
            with open(self.path) as f:
                return int(f.read()) / 1e6
        except (OSError, TypeError, ValueError):
            return None

    def __enter__(self):
        self.samples, self.stop = [], threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def _run(self):
        while not self.stop.is_set():
            self.samples.append(self.read())
            self.stop.wait(0.05)

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    @property
    def watts(self):
        s = [v for v in self.samples if v is not None]
        return sum(s) / len(s) if s else None


class Engine:
    def __init__(self, folder, core=None):
        with open(os.path.join(folder, "config.json")) as f:
            self.cfg = json.load(f)
        self.cond = CondEncoder(os.path.join(folder, "cond.npz"))
        self.core = core or DPUCore(os.path.join(folder, "unetcore.xmodel"))
        self.lock = threading.Lock()  # one picture request on the DPU at a time

    def passes(self, style, mixed):
        """network passes per step"""
        return 3 if mixed else 1 if self.cfg["guidance"][style] == 1 else 2

    def sample(self, style, first, second=None, noise=None, steps=None):
        """noise: (N, 32, 32, 3). Yields (step, x, seconds so far), first for the noise itself, then after
        every step. The seconds leave out whatever the caller does between steps."""
        cfg, w = self.cfg, self.cfg["guidance"][style]
        steps = steps or cfg["steps"]
        labels = [cfg["classes"].index(first)] + ([cfg["classes"].index(second)] if second else [])
        if self.passes(style, bool(second)) > 1:
            labels = [cfg["no_class"]] + labels
        k, x, spent = len(labels), noise.astype(np.float32), 0.0
        ts = np.linspace(1, 0, steps + 1, dtype=np.float32)
        yield 0, x, spent
        for i in range(steps):
            t0 = time.perf_counter()
            t, ids = np.full(k, ts[i], np.float32), np.array(labels)
            c = self.cond(np.full(k, cfg["styles"].index(style)), ids, ids, np.zeros(k, np.float32), t, t)
            new = np.empty_like(x)
            for n in range(len(x)):
                v = [self.core(x[n], c[j]) for j in range(k)]
                g = v[0] if k == 1 else v[0] + sum(w * (vi - v[0]) for vi in v[1:])
                new[n] = x[n] + (ts[i + 1] - ts[i]) * g
            x = new
            spent += time.perf_counter() - t0
            yield i + 1, x, spent

    def to_pixels(self, x, style):
        """(..., 3) in [-1, 1] -> uint8, grey for the styles that have no colour"""
        x = np.clip(x, -1, 1)
        if style in self.cfg["grey_styles"]:
            x = np.repeat(x.mean(-1, keepdims=True), 3, -1)
        return np.round((x + 1) * 127.5).astype(np.uint8)
