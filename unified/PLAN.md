# One image model, trained in PyTorch, deployed to Mac (MLX) and KR260 (DPU)

Written 2026-12-24, updated 2026-12-25 with measured KR260 results. This is the starting point for a new session. Gradient descent is allowed here.

**Hardware:** NVIDIA RTX PRO 6000 (Blackwell) for training. KR260 with Ubuntu 22.04, Vitis AI 2.5 and DPU `DPUCZDX8G_ISA1_B4096`. What the DPU can run is measured in [`kr260/SUPPORTED_OPS.md`](kr260/SUPPORTED_OPS.md). **Where this plan and that file disagree, that file wins.**

## Goal

One network that takes a **style** (QuickDraw, CIFAR-10, MNIST, Fashion-MNIST) and a **class**, or two classes to mix, and generates a 32×32 image. Train it overnight on a Blackwell GPU, then run the same weights on:

- **Mac / iPhone**: MLX, inside the existing `GANs` app
- **KR260**: INT8 on the DPUCZDX8G, driven from the board's ARM CPU

**Success means:**

| Check | Target |
|---|---|
| QuickDraw quality, 8 original classes | Beats the hand-tuned CVAE: kNN > 0.872 and FD < 1.67 (`quick_draw/vae/hand_tuned`) |
| Other styles | FID per style, better than this repo's existing model for that dataset |
| MLX vs PyTorch | Same inputs, max output difference < 1e-3 in fp32 |
| DPU | The whole U-Net core compiles to **one** DPU subgraph |
| INT8 vs float | Per-style FID/FD no more than 15% worse |

## The rule that shapes everything: the DPU decides the architecture

MLX can run almost anything. The DPU is a fixed convolution engine, so the network is designed for the DPU and MLX gets it for free. Attention, GroupNorm, LayerNorm, SiLU and GELU, the usual parts of a diffusion U-Net, all fall back to the CPU or crash the quantizer, so they are left out.

**Compile the untrained network for the board before training it.** Every layer below passed on its own, but in tiny 16-channel networks. The full network has not been tested, and some layers compile, run and still give wrong numbers.

## Architecture

The model is split in two. The split is the same on every platform.

```
style, class A, class B, mix, t, r
        │
   CondEncoder   small float MLP + embeddings     → KR260: ARM CPU    Mac: MLX
        │  one vector c, shape (N, 128, 1, 1)
        ▼
x_t ─► UNetCore   convolutions only                → KR260: DPU INT8   Mac: MLX
        │
        ▼
   velocity ─► sampler loop (float)                → KR260: ARM CPU    Mac: Swift
```

**UNetCore**

- Resolutions 32 → 16 → 8 → 4, channels 96 / 192 / 288 / 384, two residual blocks per level.
- At 4×4 a 3×3 conv sees nearly the whole image, which stands in for attention.
- The last layer is a plain conv with no tanh or sigmoid.
- Flat layer names (`enc32_a_conv1`), not `blocks.0.conv1`: the app's `loadSafetensorsVAE` builds dictionaries, not arrays.

**Residual block**, always in this order:

```
h = ReLU(BN(conv3x3(x)))
h = h * hardsigmoid(conv1x1(c))        # gate: after the ReLU, never before one
h = BN(conv3x3(h))
out = ReLU(h + skip(x))                # skip: identity, or conv1x1 + BN
```

**How the conditioning gets in.** The DPU can't add a per-channel shift, so the usual scale-and-shift is out. Two routes that do run on the DPU replace it:

1. **Gates:** the `hardsigmoid(conv1x1(c))` multiply in every block. Start its bias at +3 so the gates begin open.
2. **Condition map:** `ConvTranspose2d(128, 64, 4)` turns `c` into a 4×4 map, nearest upsampling takes it to 8, 16 and 32, and it is concatenated onto the features at the start of each level. This does the job of the missing shift.

**Allowed layers and traps** (from the measurements):

| Need | Use | Don't use |
|---|---|---|
| Downsample | `Conv2d` 3×3 stride 2 | `PixelUnshuffle` |
| Upsample | nearest ×2 + conv | `ConvTranspose2d` with `output_padding` (wrong size) |
| Normalise | `BatchNorm2d`, after a conv | GroupNorm, LayerNorm; BN-ReLU-conv order (43% off) |
| Activation | ReLU, or `x * F.hardsigmoid(x)` | SiLU, GELU, `nn.Hardswish` |
| Combine | residual add, channel concat | any slicing, adding a constant |
| Cheaper convs | depthwise | grouped convs (**run, but give wrong numbers**) |

| Size | Channels | Params | GFLOPs per pass | DPU time per pass (estimate) |
|---|---|---|---|---|
| S | 64/128/192/256 | 11.5M | 2.54 | 2–5 ms |
| **M (start here)** | 96/192/288/384 | 25.2M | 5.54 | 5–11 ms |
| L | 128/256/384/512 | 44.1M | 9.66 | 8–20 ms |

The times are arithmetic, not measurements: one B4096 core at 300 MHz, at 100% and 40% efficiency. Phase 1 replaces them with real numbers. The GPU can train any of these easily, so the board's speed decides the size.

**Why flow matching:** it trains with one stable regression loss, handles several datasets in one model, and allows two-class mixing at sampling time. `r` is a second time input, used only by the few-step stage (phase 7). Include it from day one and set `r = t`, so the architecture never changes.

**Main risk: BatchNorm.** Flow models normally use GroupNorm, because feature statistics change with the noise level. Mitigations, in order:

1. Freeze BatchNorm statistics for the last ~20% of training, so the network trains with exactly the layers it is deployed with.
2. If BatchNorm still loses clearly to a GroupNorm control run in phase 3, switch to weight-standardised convs. They fold into plain convs at export, so the DPU never sees them.

## Data

Everything becomes 32×32×3 in [-1, 1]. The 28×28 sets are padded by 2 pixels; grey images are repeated over 3 channels and averaged back on output.

| Style | Images | Share of each batch | Note |
|---|---|---|---|
| CIFAR-10 | 50k | 50% | Hardest. Horizontal flips on |
| QuickDraw | 20 classes × up to 100k | 25% | First 100k rows only; rows 100k+ stay held out |
| Fashion-MNIST | 60k | 15% | |
| MNIST | 60k | 10% | No flips |

**Share class names across styles.** This is what makes it one general model instead of four models in one file. If "cat" is one embedding used by both QuickDraw and CIFAR, style and class become separate controls.

QuickDraw's 20 classes (all confirmed to exist, each with about 120k drawings or more):

- **Original 8:** cat, basketball, bird, sword, ice cream, mug, fish, stop sign
- **Shared with CIFAR:** airplane, car, truck, dog, frog, horse, cruise ship (= ship), plus cat and bird above
- **Shared with Fashion:** t-shirt, pants (= trouser), sweater (= pullover), shoe (= sneaker), purse (= bag)

No QuickDraw match, so they keep their own label: deer, dress, coat, sandal, shirt, ankle boot, and the ten digits. That makes 36 classes in total.

**Generality test:** ask for pairs that never appear in training, such as a QuickDraw *deer* or a CIFAR *mug*. Report the result, but don't make it a pass/fail target. With four small datasets it may well fail.

**Two classes at once**, at sampling time with no extra training:
`v = v_none + w1·(v_A − v_none) + w2·(v_B − v_none)`
To make this possible, drop the class label in 10% of training examples and the style in another 10%. Expect blends more often than clean hybrids.

**A doodle as input** also needs no extra training: partly noise the drawing, then denoise it with a different style (doodle cat → CIFAR cat).

## Phases

Each phase ends in a gate. Don't start the overnight run until 1–3 pass.

### 0. Prove the board works (KR260): done
- Ubuntu 22.04, VART 2.5, DPU fingerprint `0x101000016010407`.
- Quantize and compile with the matching docker image, `xilinx/vitis-ai-cpu:2.5` (PyTorch 1.10), and `/opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json`. **Don't mix in Vitis AI 3.x tools.**

### 1. Compile the untrained network
- Write `core.py` using only `torch.nn` layers that exist in PyTorch 1.10. Training uses a much newer version, and both must import the same file.
- First add these cases to the existing `op_support` tests, because the measurements don't cover them:
  - a model with **two inputs** (`x_t` and `c`)
  - the condition map: ConvTranspose → upsample ×2 → concat with image features
  - the gated residual block at 32×32 with 96+ channels
- Then the full core at S, M and L with random weights: quantize → compile → run on the KR260.
- If two inputs fail, tile `c` into extra channels of `x_t` to make one input, and recover the vector inside the network with a 1×1 conv and global average pooling.
- **Gate:** `DPU subgraph number 1`, and board output bit-identical to the quantizer's simulation. Record real ms per pass for S, M and L, then choose the size.

### 2. Data and scoring
- Build one `uint8` file per style and load it straight onto the GPU.
- Reuse `quick_draw/vae/hand_tuned/metrics.py` for QuickDraw (centre-crop to 28×28) and add FID per style.
- **Gate:** scoring real held-out images against real images reproduces the known floor (QuickDraw FD ≈ 1.0).

### 3. One-hour rehearsal (RTX PRO 6000)
- PyTorch 2.7 or newer with CUDA 12.8 or newer; older builds don't support Blackwell. Confirm `sm_120` appears in `torch.cuda.get_arch_list()`.
- Overfit 64 images first, then train BatchNorm and GroupNorm versions for equal time. Also try `x * F.hardsigmoid(x)` in place of ReLU.
- Kill the run and resume it from a checkpoint once, to prove that works.
- **Gate:** all four styles recognisable, BatchNorm decision made, images/second measured.

### 4. Overnight run
- Stop by clock, not by step count: `train.py --hours 8` by default. The learning-rate schedule and the BatchNorm freeze follow the clock too.
- Starting settings: AdamW, lr 2e-4 with warmup, batch 1024, bf16, `torch.compile`, gradient clipping at 1.0, weight EMA 0.9999.
- Checkpoint and save a fixed-seed sample grid every 30 minutes. Stop automatically on NaN.
- Recompute BatchNorm statistics for the EMA weights before scoring.
- **Gate:** the success table, in float, with 20 sampling steps.

### 5. One export for both targets
- Fold BatchNorm into the convs, leaving conv, transposed conv, ReLU, hard-sigmoid, multiply, add, concat and upsample. Folding it ourselves also avoids the quantizer's folding bug.
- Save `unigen.safetensors` (for MLX), the same weights as `unigen.npz` (for the Vitis container), `config.json` (classes, styles, sampler steps) and `golden.npz` (fixed inputs with PyTorch outputs for CondEncoder, UNetCore and a full sample).
- **Gate:** folded and original outputs agree to 1e-4. Both deployments start from these files and test against the same goldens.

### 6a. MLX, then Swift
- Python MLX first, because it is quick to debug. Write hard-sigmoid as `clip(x/6 + 0.5, 0, 1)` to match PyTorch. Conv weights go from (out, in, H, W) to (out, H, W, in), and images from NCHW to NHWC.
- Then add a `UniGen` model beside the others in `GANs/GANs/MyModels`, reusing `upsampleNearest`. The app needs style and class pickers; `DomainModel` only knows `latentDim` today.
- Pin `mlx-swift` to a release. It currently follows the `main` branch.
- **Gate:** goldens pass in Python and in Swift. Ship fp16 (about 50 MB for size M).

### 6b. KR260
- Calibrate INT8 on real sampler inputs from **all** timesteps, styles and classes. Calibrating on one noise level is the easiest way to ruin this step.
- The sampler state stays in float on the ARM CPU; only UNetCore's inputs and outputs are INT8.
- Pass weights from the new PyTorch to the 1.10 container as `.npz`, not as a pickled checkpoint.
- On the board: feed `np.ascontiguousarray` in NHWC, scale by each tensor's `fix_point`, look up the two inputs **by name**, and keep the `xir.Graph` alive as long as the runner.
- If quality drops more than 15%, do quantization-aware training **in our own PyTorch code on the RTX PRO 6000**, simulating the DPU's INT8 power-of-two scales, then quantize again. The Vitis AI 2.5 container is CPU-only here, and its PyTorch 1.10 predates Blackwell, so it can't fine-tune on this GPU.
- **Gate:** board output matches the quantized model on the PC, INT8 target met, images/second and power measured.

### 7. Second night: fewer steps
- Fine-tune the same network with a MeanFlow objective, using the `r` input and guidance built in, to reach 1–4 passes per image.
- Before this, 20 steps with guidance is 40 passes per image, or 60 when mixing two classes. At 5–11 ms per pass that is roughly 0.2–0.45 s, or 0.3–0.7 s.
- Two-class mixing may weaken once guidance is built in, so keep the phase 4 model as well.
- Re-run phases 5 and 6. Nothing in the deployment code changes except the sampler.

Phases 6a and 6b can run in parallel.

## Which machine does what

| Machine | Phases |
|---|---|
| RTX PRO 6000 | 2, 3, 4, 5, 7, and quantization-aware training if needed |
| x86 Linux PC with Docker (can be the same one) | 1, 6b quantize and compile |
| KR260 | 1, 6b |
| Mac with Xcode | 6a |

Run the new session on the GPU machine itself. A cloud session has no GPU and can't reach the board.

## Files to create

```
unified/
  core.py          UNetCore, old-PyTorch-safe     cond.py    CondEncoder
  data.py          four datasets, one format      flow.py    loss, sampler, two-class mixing
  train.py         resumable training             evaluate.py  per-style scores
  export.py        fold BatchNorm, write goldens
  mlx_port/        Python port and parity test (not `mlx/`, which would hide the real package)
  kr260/           SUPPORTED_OPS.md (here already), quantize.py, compile.sh, run_board.py
```

## Not confirmed yet

- **The full network on the DPU.** The single layers are measured; two inputs, the condition map and the full depth are not. Phase 1 settles it.
- **INT8 error over a deep network.** Small test networks show 1–3% error. It builds up with depth and again over sampling steps, and no published example of flow matching on this DPU turned up. This is the least proven part of the plan. Phase 7 reduces the risk by cutting the number of steps.
- **BatchNorm in a flow model.** Phase 3 settles it.

## Needed before starting

- The `op_support` folder (`cases.py`, `run_compile.py`, `run_board.py`) must be on the training machine. It isn't in this repo.
- SSH access from that machine to the KR260.

## Prompt for the new chat

> Read `unified/PLAN.md` and `unified/kr260/SUPPORTED_OPS.md` on branch `claude/nifty-wright-bysf74`. Gradient descent is allowed. This machine has an RTX PRO 6000. The KR260 runs Ubuntu 22.04 with Vitis AI 2.5, and phase 0 is done. Start with phase 1: write `core.py`, add the three missing cases to `op_support`, and get the untrained network running on the KR260 before any training. Stop at each gate and show me the result.
>
> `op_support` folder: … · KR260 SSH: …

## Sources

- [`kr260/SUPPORTED_OPS.md`](kr260/SUPPORTED_OPS.md): layer support measured on this KR260
- [PyTorch forum](https://discuss.pytorch.org/t/rtx-5050-sm-120-support-timeline-when-in-stable-pytorch/224288): Blackwell needs PyTorch 2.7+ with CUDA 12.8+
- [Improved Mean Flows](https://arxiv.org/pdf/2512.02012): few-step training
- [Composable Diffusion](https://arxiv.org/pdf/2206.01714v2): mixing classes at sampling time
