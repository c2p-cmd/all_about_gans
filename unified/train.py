"""Train by clock, resumable, logged to Weights & Biases.

    python train.py --name m_bn --hours 8                 # new run, or resumes runs/m_bn if it exists
    python train.py --name overfit --hours 0.03 --overfit 64

wandb: run `wandb login` once. Without a login the run is logged offline into runs/<name>/wandb and
can be uploaded later with `wandb sync`. --wandb disabled turns it off.
"""

import argparse
import copy
import json
import math
import netrc
import os
import signal
import time
from urllib.parse import urlparse

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from data import CID, CLASSES, STYLE_CLASSES, STYLES, GPUData, to_model
from flow import UniGen, make_training_input, sample

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--hours", type=float, default=8.0)
p.add_argument("--size", default="M")
p.add_argument("--norm", default="bn", choices=["bn", "gn"])
p.add_argument("--hswish", action="store_true")
p.add_argument("--drop", type=float, default=0.0, help="dropout in every block (training only)")
p.add_argument("--keep-min", type=float, default=60.0, help="keep a numbered EMA checkpoint every this many minutes")
p.add_argument("--batch", type=int, default=1024)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--warmup", type=int, default=500, help="steps")
p.add_argument("--ema", type=float, default=0.9999)
p.add_argument("--freeze", type=float, default=0.8, help="freeze BatchNorm statistics after this fraction of the time")
p.add_argument("--ckpt-min", type=float, default=30.0)
p.add_argument("--eval-min", type=float, default=0.0, help="score every this many minutes (0: only at the end)")
p.add_argument("--no-final-eval", action="store_true")
p.add_argument("--overfit", type=int, default=0)
p.add_argument("--seed", type=int, default=0)
p.add_argument(
    "--w", type=float, default=None, help="guidance for samples and scores (default: evaluate.GUIDE per style)"
)
p.add_argument("--data", default="data")
p.add_argument("--raw", default="raw")
p.add_argument("--wandb", default="auto", choices=["auto", "online", "offline", "disabled"])
p.add_argument("--project", default="unigen")
p.add_argument("--entity", default=None)
p.add_argument("--group", default=None)
a = p.parse_args()

torch.manual_seed(a.seed)
torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True
out = f"runs/{a.name}"
os.makedirs(out, exist_ok=True)
CKPT = f"{out}/last.pt"

# With dropout, frozen statistics would be the ones measured with units dropped, which is not the network we
# deploy. So never freeze then: eval_model() recomputes them with dropout off.
if a.drop:
    a.freeze = 2.0
arch = dict(size=a.size, norm=a.norm, hswish=a.hswish, drop=a.drop)
model = UniGen(**arch).cuda().to(memory_format=torch.channels_last)
# torch.compile (2.16) crashes on a channels_last ConvTranspose2d here; with only that weight in the normal
# layout it runs, 18% faster than without channels_last (7085 vs 6014 images/s on the RTX PRO 6000).
w0 = model.core.condmap.stem.weight
w0.data = w0.data.clone(memory_format=torch.contiguous_format)
ema = copy.deepcopy(model).eval().requires_grad_(False)
decay, plain = [], []
for m in model.modules():
    for n, q in m.named_parameters(recurse=False):
        (decay if n == "weight" and isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)) else plain).append(q)
opt = torch.optim.AdamW(
    [dict(params=decay, weight_decay=0.01), dict(params=plain, weight_decay=0.0)],
    lr=a.lr,
    betas=(0.9, 0.99),
    fused=True,
)
data = GPUData(a.data, overfit=a.overfit)
params, ema_params = list(model.parameters()), list(ema.parameters())
bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
ema_bns = [m for m in ema.modules() if isinstance(m, nn.BatchNorm2d)]

step, elapsed, frozen, wandb_id = 0, 0.0, False, None
if os.path.exists(CKPT):
    ck = torch.load(CKPT, map_location="cuda", weights_only=True)
    ck["arch"].setdefault("drop", 0.0)
    assert ck["arch"] == arch, f"{CKPT} has a different architecture: {ck['arch']}"
    model.load_state_dict(ck["model"])
    ema.load_state_dict(ck["ema"])
    opt.load_state_dict(ck["opt"])
    step, elapsed, frozen, wandb_id = ck["step"], ck["elapsed"], ck["frozen"], ck["wandb_id"]
    print(f"resumed {CKPT}: step {step}, {elapsed / 60:.1f} min done, BatchNorm frozen: {frozen}", flush=True)


# --- wandb -------------------------------------------------------------------------------------
import wandb  # noqa: E402


def logged_in():
    """True only if the server accepts the stored key: a revoked key must not kill a run at start."""
    try:
        return bool(wandb.login(prompt=False, verify=True, timeout=20)) if has_key() else False
    except Exception as e:
        print(f"wandb: login refused ({type(e).__name__}: {str(e)[:120]}), logging offline", flush=True)
        return False


def has_key():
    host = urlparse(wandb.Settings().base_url).hostname
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        return netrc.netrc().authenticators(host) is not None
    except (OSError, netrc.NetrcParseError):
        return False


mode = a.wandb if a.wandb != "auto" else ("online" if logged_in() else "offline")
# Only metrics, settings and sample images are sent: no code, git remote or machine/host details.
run = wandb.init(
    project=a.project,
    entity=a.entity,
    group=a.group,
    name=a.name,
    id=wandb_id,
    resume="allow",
    dir=out,
    mode=mode,
    config={**vars(a), "params_core": sum(q.numel() for q in model.core.parameters())},
    settings=wandb.Settings(
        disable_git=True,
        save_code=False,
        disable_code=True,
        disable_job_creation=True,
        x_disable_meta=True,
        host="gpu",
        console="off",
    ),
)
wandb_id = run.id
run.define_metric("train/images")
run.define_metric("*", step_metric="train/images")
print(f"wandb: {mode} {run.url or ''}", flush=True)


# --- helpers -----------------------------------------------------------------------------------
@torch.no_grad()
def recompute_bn(net, layers, n=60):
    """Exact BatchNorm statistics of `net` over the training distribution."""
    if not layers:
        return
    saved = [m.momentum for m in layers]
    for m in layers:
        m.reset_running_stats()
        m.momentum = None
        m.train()
    for _ in range(n):
        x, s, y = data.batch(a.batch)
        x, _, s, y, t = make_training_input(x, s, y)
        with torch.autocast("cuda", torch.bfloat16):
            net(x, s, y, y, torch.zeros_like(t), t, t)
    for m, v in zip(layers, saved):
        m.momentum = v
        m.eval()


def eval_model():
    """EMA weights with matching BatchNorm statistics: the frozen ones once frozen, else recomputed."""
    if frozen:
        for m, e in zip(bns, ema_bns):
            e.running_mean.copy_(m.running_mean)
            e.running_var.copy_(m.running_var)
    else:
        recompute_bn(ema, ema_bns)
    return ema.eval()


def grid(net, per=12):
    """One row per (style, class), fixed noise. The last rows are pairs that never occur in training."""
    rows = [(s, c) for s in STYLES for c in STYLE_CLASSES[s]]
    rows += [("quickdraw", "deer"), ("cifar10", "mug"), ("cifar10", "basketball"), ("mnist", "cat")]
    s = torch.tensor([STYLES.index(r[0]) for r in rows], device="cuda").repeat_interleave(per)
    y = torch.tensor([CID[r[1]] for r in rows], device="cuda").repeat_interleave(per)
    noise = torch.randn(len(s), 3, 32, 32, device="cuda", generator=torch.Generator("cuda").manual_seed(1234))
    from evaluate import GUIDE

    w = torch.tensor([GUIDE[r[0]] if a.w is None else a.w for r in rows], device="cuda")
    with torch.autocast("cuda", torch.bfloat16):
        x = sample(net, s, y, noise=noise, w=w.repeat_interleave(per)[:, None, None, None])
    x = ((x + 1) * 127.5).round().clamp(0, 255).byte().reshape(len(rows), per, 3, 32, 32)
    n = (len(rows) + 1) // 2  # two columns of rows
    x = torch.cat([x, x.new_zeros(2 * n - len(rows), per, 3, 32, 32)]).reshape(2, n, per, 3, 32, 32)
    return x.permute(1, 4, 0, 2, 5, 3).reshape(n * 32, 2 * per * 32, 3).cpu().numpy()


def save(net=None):
    ck = dict(
        model=model.state_dict(),
        ema=ema.state_dict(),
        opt=opt.state_dict(),
        step=step,
        elapsed=elapsed,
        frozen=frozen,
        wandb_id=wandb_id,
        arch=arch,
        classes=CLASSES,
        styles=STYLES,
    )
    ck["ema_eval"] = (net or eval_model()).state_dict()
    torch.save(ck, CKPT + ".tmp")
    os.replace(CKPT + ".tmp", CKPT)


def snapshot():
    net = eval_model()
    save(net)
    g = grid(net)
    path = f"{out}/grid_{step:07d}.png"
    Image.fromarray(g).save(path)
    run.log({"samples": wandb.Image(g, caption=f"step {step}"), "train/images": step * a.batch})
    return net


@torch.no_grad()
def heldout_gap(net):
    """Loss on held-out vs training images, same noise and times. A growing gap means overfitting."""
    r = {}
    for i, s in enumerate(STYLES):
        m = {}
        for part, (x, y) in (
            (
                "train",
                (
                    data.x[s][:: max(1, len(data.x[s]) // 5000)][:5000],
                    data.y[s][:: max(1, len(data.y[s]) // 5000)][:5000],
                ),
            ),
            ("heldout", data.held[s]),
        ):
            g, tot = torch.Generator("cuda").manual_seed(5), []
            x = to_model(x)
            for t in (0.3, 0.5, 0.7):
                e = torch.randn(x.shape, device="cuda", generator=g)
                tt = torch.full((len(x),), t, device="cuda")
                with torch.autocast("cuda", torch.bfloat16):
                    v = net((1 - t) * x + t * e, torch.full_like(y, i), y, y, tt * 0, tt, tt)
                tot.append((v.float() - (e - x)).square().mean())
            m[part] = torch.stack(tot).mean().item()
        r[f"heldout/{s}"], r[f"gap_percent/{s}"] = m["heldout"], 100 * (m["heldout"] / m["train"] - 1)
    return r


scorer = None


def score(net, tag="eval"):
    global scorer
    from evaluate import Scorer, model_generator

    scorer = scorer or Scorer(a.data, a.raw)
    r = {f"{tag}/{k}": v for k, v in scorer(model_generator(net, w=a.w)).items()}
    r.update(heldout_gap(net))
    run.log({**r, "train/images": step * a.batch})
    print(json.dumps({"step": step, **{k: round(v, 3) for k, v in r.items()}}), flush=True)
    return r


stop = False


def on_signal(*_):
    global stop
    stop = True


signal.signal(signal.SIGTERM, on_signal)
signal.signal(signal.SIGINT, on_signal)

# --- loop --------------------------------------------------------------------------------------
compiled = torch.compile(model)
total = a.hours * 3600
model.train()
if frozen:
    for m in bns:
        m.eval()
acc, last, since = [], time.time(), step
next_ckpt = elapsed + a.ckpt_min * 60
next_eval = elapsed + a.eval_min * 60 if a.eval_min else math.inf
next_keep = elapsed + a.keep_min * 60
clock = time.time()  # only training time counts: scoring and compiling BatchNorm stats do not
while elapsed < total and not stop:
    frac = elapsed / total
    if bns and not frozen and frac >= a.freeze:
        torch.cuda.synchronize()
        recompute_bn(model, bns)
        frozen = True  # recompute_bn leaves the layers in eval mode: fixed statistics from here on
        print(f"step {step}: BatchNorm statistics frozen", flush=True)
        clock = time.time()
    lr = (
        a.lr
        * min(1.0, (step + 1) / a.warmup)
        * (0.5 * (1 + math.cos(math.pi * max(0.0, (frac - 0.5) / 0.5))) * 0.98 + 0.02)
    )
    for g in opt.param_groups:
        g["lr"] = lr
    x, s, y = data.batch(a.batch)
    x, v, s, y, t = make_training_input(x, s, y)
    x = x.contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", torch.bfloat16):
        pred = compiled(x, s, y, y, torch.zeros_like(t), t, t)
    each = (pred.float() - v).square().mean((1, 2, 3))
    loss = each.mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    step += 1
    d = min(a.ema, (1 + step) / (10 + step))
    with torch.no_grad():
        torch._foreach_lerp_(ema_params, params, 1 - d)
    acc.append(torch.stack([loss.detach(), gn.detach()] + [each[data.slices[k]].detach().mean() for k in STYLES]))
    if step % 100 == 0:
        q = torch.stack(acc).mean(0).tolist()  # waits for the GPU, so the clock below is honest
        now = time.time()
        elapsed += now - clock
        clock = now
        if not all(map(math.isfinite, q)):
            print(f"step {step}: loss is not finite, stopping. {CKPT} is the last good state.", flush=True)
            run.alert("Training stopped", f"{a.name}: non-finite loss at step {step}")
            run.finish(exit_code=1)
            raise SystemExit(1)
        ips = (step - since) * a.batch / (now - last)
        run.log(
            {
                "train/loss": q[0],
                "train/grad_norm": q[1],
                "train/lr": lr,
                "train/images_per_s": ips,
                "train/hours": elapsed / 3600,
                "train/bn_frozen": int(frozen),
                "train/step": step,
                "train/gpu_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
                **{f"loss/{k}": q[2 + i] for i, k in enumerate(STYLES)},
                "train/images": step * a.batch,
            }
        )
        if step % 500 == 0 or a.overfit:
            print(f"step {step} {elapsed / 60:.1f}min loss {q[0]:.4f} gn {q[1]:.2f} {ips:.0f} img/s", flush=True)
        acc, last, since = [], now, step
        if elapsed >= next_ckpt or elapsed >= next_eval:
            net = snapshot()
            if elapsed >= next_keep:
                torch.save(
                    dict(ema_eval=net.state_dict(), arch=arch, step=step, elapsed=elapsed), f"{out}/ema_{step:07d}.pt"
                )
                next_keep = elapsed + a.keep_min * 60
            if elapsed >= next_eval:
                score(net)
                next_eval = elapsed + a.eval_min * 60
            next_ckpt = elapsed + a.ckpt_min * 60
            clock = last = time.time()

net = snapshot()
print(f"{'interrupted' if stop else 'finished'} at step {step}, {elapsed / 60:.1f} min of training", flush=True)
if not stop and not a.no_final_eval:
    run.summary.update(score(net, "final"))
run.finish()
