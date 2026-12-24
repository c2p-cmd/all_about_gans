# One image model, trained in PyTorch, deployed to Mac (MLX) and KR260 (DPU)

Written 2026-12-24 as the starting point for a new session. Gradient descent is allowed here.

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

MLX can run almost anything. The DPU is a fixed convolution engine, so the network is designed for the DPU and MLX gets it for free. Attention, GroupNorm, LayerNorm, SiLU and GELU, the usual parts of a diffusion U-Net, are all left out.

**So compile the untrained network for the board before training it.** Finding an unsupported layer after an overnight run would waste the run.

## Architecture

The model is split in two. The split is the same on every platform.

```
style, class A, class B, mix, t, r
        │
   CondEncoder   small float MLP + embeddings     → KR260: ARM CPU    Mac: MLX
        │  one vector per resolution, tiled to 4 maps
        ▼
x_t ─► UNetCore   convolutions only                → KR260: DPU INT8   Mac: MLX
        │
        ▼
   velocity ─► sampler loop (float)                → KR260: ARM CPU    Mac: Swift
```

**UNetCore**

- Resolutions 32 → 16 → 8 → 4, channels 96 / 192 / 288 / 384, two residual blocks per level.
- Only these ops: 3×3 and 1×1 conv, stride-2 conv, BatchNorm, ReLU, add, concat, nearest ×2 upsample. If upsample doesn't compile, use transposed conv.
- At 4×4 a 3×3 conv sees nearly the whole image, which stands in for attention.
- Conditioning is **added** to the features once per level, as four extra inputs of the same shape as the features. This avoids relying on broadcasting.
- The last layer is a plain conv with no tanh or sigmoid.
- Flat layer names (`enc32_a_conv1`), not `blocks.0.conv1`: the app's `loadSafetensorsVAE` builds dictionaries, not arrays.

| Size | Channels | Params | GMAC per pass | DPU time per pass (estimate) |
|---|---|---|---|---|
| S | 64/128/192/256 | 10.5M | 1.13 | 2–5 ms |
| **M (start here)** | 96/192/288/384 | 23.6M | 2.54 | 4–10 ms |
| L | 128/256/384/512 | 41.9M | 4.52 | 7–18 ms |

The times are arithmetic, not measurements: one B4096 core at 300 MHz, at 100% and 40% efficiency. Phase 1 replaces them with real numbers.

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

Each phase ends in a gate. Don't start the overnight run until 0–3 pass.

### 0. Prove the board works (KR260)
- Run any stock model on the DPU, then save the output of `xdputil query` (or the overlay's equivalent) and its `arch.json`.
- Start with the prebuilt DPU-PYNQ overlay. Its README lists KR260 as verified (B4096, 1 core) with **Vitis AI 2.5**. The repo was archived in August 2025, but a working overlay saves building one in Vivado. Community projects also run Vitis AI 3.5 on the KR260; use that only if 2.5 blocks something.
- **Gate:** stock model runs. The Vitis AI version is now fixed, and the compiler, runtime and overlay must all match it.

### 1. Compile the untrained network
- Write `core.py` using only old, basic `torch.nn` layers, because the Vitis AI container ships a much older PyTorch than the training machine.
- Random weights → quantize → compile with the board's own `arch.json` → run on the KR260.
- **Gate:** one DPU subgraph, and output matches the quantized model on the PC. Record real ms per pass for S, M and L, then choose the size.

### 2. Data and scoring
- Build one `uint8` file per style and load it straight onto the GPU.
- Reuse `quick_draw/vae/hand_tuned/metrics.py` for QuickDraw (centre-crop to 28×28) and add FID per style.
- **Gate:** scoring real held-out images against real images reproduces the known floor (QuickDraw FD ≈ 1.0).

### 3. One-hour rehearsal (Blackwell GPU)
- PyTorch 2.7 or newer with CUDA 12.8 or newer; older builds don't support Blackwell.
- Overfit 64 images first, then train BatchNorm and GroupNorm versions for equal time.
- Kill the run and resume it from a checkpoint once, to prove that works.
- **Gate:** all four styles recognisable, BatchNorm decision made, images/second measured.

### 4. Overnight run
- Set the step count from measured speed × hours available, not from a guess.
- Starting settings: AdamW, lr 2e-4 with warmup, batch 512, bf16, `torch.compile`, gradient clipping at 1.0, weight EMA 0.9999.
- Checkpoint and save a fixed-seed sample grid every 30 minutes. Stop automatically on NaN.
- Recompute BatchNorm statistics for the EMA weights before scoring.
- **Gate:** the success table, in float, with 20 sampling steps.

### 5. One export for both targets
- Fold BatchNorm into the convs, giving a network of only conv, ReLU, add, concat and upsample.
- Save `unigen.safetensors`, `config.json` (classes, styles, sampler steps) and `golden.npz` (fixed inputs with PyTorch outputs for CondEncoder, UNetCore and a full sample).
- **Gate:** folded and original outputs agree to 1e-4. Both deployments start from these files and test against the same goldens.

### 6a. MLX, then Swift
- Python MLX first, because it is quick to debug. Conv weights go from (out, in, H, W) to (out, H, W, in), and images from NCHW to NHWC.
- Then add a `UniGen` model beside the others in `GANs/GANs/MyModels`, reusing `upsampleNearest`. The app needs style and class pickers; `DomainModel` only knows `latentDim` today.
- Pin `mlx-swift` to a release. It currently follows the `main` branch.
- **Gate:** goldens pass in Python and in Swift. Ship fp16 (about 47 MB for size M).

### 6b. KR260
- Calibrate INT8 on real sampler inputs from **all** timesteps, styles and classes. Calibrating on one noise level is the easiest way to ruin this step.
- The sampler state stays in float on the ARM CPU; only UNetCore's inputs and outputs are INT8.
- If quality drops more than 15%: try the quantizer's fast fine-tuning, then quantization-aware training.
- **Gate:** board output matches the quantized model on the PC, INT8 target met, images/second and power measured.

### 7. Second night: fewer steps
- Fine-tune the same network with a MeanFlow objective, using the `r` input and guidance built in, to reach 1–4 passes per image.
- Before this, 20 steps with guidance is 40 passes per image, or 60 when mixing two classes. At 4–10 ms per pass that is roughly 0.2–0.4 s, or 0.25–0.6 s.
- Two-class mixing may weaken once guidance is built in, so keep the phase 4 model as well.
- Re-run phases 5 and 6. Nothing in the deployment code changes except the sampler.

Phases 6a and 6b can run in parallel.

## Which machine does what

| Machine | Phases |
|---|---|
| Blackwell GPU | 2, 3, 4, 5, 7 |
| x86 Linux PC with Docker (can be the same one) | 1, 6b quantize and compile |
| KR260 | 0, 1, 6b |
| Mac with Xcode | 6a |

Run the new session on the GPU machine itself. A cloud session has no GPU and can't reach the board.

## Files to create

```
unified/
  core.py          UNetCore, old-PyTorch-safe     cond.py    CondEncoder
  data.py          four datasets, one format      flow.py    loss, sampler, two-class mixing
  train.py         resumable training             evaluate.py  per-style scores
  export.py        fold BatchNorm, write goldens
  mlx/             Python port and parity test
  kr260/           quantize.py, compile.sh, run_board.py
```

## Not confirmed yet

- **DPU operator list.** AMD's documentation was unreachable when this was written. Conv, transposed conv, ReLU, element-wise add and hard-swish were confirmed only through search summaries. Nearest upsample, multi-input models and exact limits were not. Phase 1 settles all of it.
- **Which Vitis AI version suits the KR260 best.** Sources disagree between 2.5, 3.0 and 3.5. Phase 0 settles it.
- **Flow matching on this DPU.** No published example turned up. GANs and U-Nets have been deployed on it, but INT8 over many sampling steps is the least proven part of this plan. Phase 7 reduces that risk by cutting the number of steps.

## Needed from you before starting

1. Which Blackwell card, and how much memory?
2. Does the KR260 already boot, and with which image (Ubuntu + PYNQ, or PetaLinux)?
3. How many hours is "overnight"?

## Prompt for the new chat

> Read `unified/PLAN.md` on branch `claude/nifty-wright-bysf74`. Gradient descent is allowed. Start with phases 0 and 1: write `core.py`, and get the untrained network compiled and running on the KR260 before any training. Stop at each gate and show me the result.
>
> GPU: … · KR260 image: … · Hours overnight: …

## Sources

- [DPU-PYNQ](https://github.com/Xilinx/DPU-PYNQ): KR260 support and Vitis AI 2.5
- [SparkyEye](https://github.com/DrFuzzy/SparkyEye): a KR260 project on Vitis AI 3.5
- [vai_q_pytorch README](https://github.com/Xilinx/Vitis-AI/blob/master/src/vai_quantizer/vai_q_pytorch/README.md): supports PyTorch up to 2.0
- [PyTorch forum](https://discuss.pytorch.org/t/rtx-5050-sm-120-support-timeline-when-in-stable-pytorch/224288): Blackwell needs PyTorch 2.7+ with CUDA 12.8+
- [Improved Mean Flows](https://arxiv.org/pdf/2512.02012): few-step training
- [Composable Diffusion](https://arxiv.org/pdf/2206.01714v2): mixing classes at sampling time
