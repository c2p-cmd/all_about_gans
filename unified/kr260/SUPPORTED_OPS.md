# What runs on the Kria KR260 DPU from PyTorch

Measured on this setup, not copied from the docs: board DPU `DPUCZDX8G_ISA1_B4096`
(fingerprint `0x101000016010407`, firmware `kv260-benchmark-b4096`, VART 2.5 on the board),
models quantized and compiled with the **Vitis AI 2.5** docker (`xilinx/vitis-ai-cpu:2.5`,
PyTorch 1.10, `arch.json` = `/opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json`), the same
version as the board's runtime. `SUPPORTED_OPS_v35.md` has the earlier Vitis AI 3.5 results.

Each op was tested in the middle of a small network (`conv3x3 -> op -> conv3x3`, 16 channels,
16x16), quantized, compiled, then **run on the board** and compared with the quantizer's
simulation and with float PyTorch. Re-run everything with the steps at the end.

| | Meaning |
|---|---|
| ✅ | Runs on the DPU. Board output is bit-identical to the quantizer's simulation; the % is the normal INT8 error vs float PyTorch. |
| ⚠️ | Runs on the DPU, but does not compute what PyTorch computes. |
| 🟡 | Compiles, but this op (and sometimes its neighbours) runs on the ARM CPU. Splits the model into several DPU pieces: slower, and our run scripts expect one piece. |
| ❌ | Does not work, including "runs but gives wrong numbers". |


## Convolutions

| | PyTorch | Result | Note |
|---|---|---|---|
| ✅ | `Conv2d 3x3 s1` | DPU, 1.9% INT8 error |  |
| ✅ | `Conv2d 1x1` | DPU, 2.2% INT8 error |  |
| ✅ | `Conv2d 5x5` | DPU, 2.4% INT8 error |  |
| ✅ | `Conv2d 7x7` | DPU, 2.1% INT8 error |  |
| ✅ | `Conv2d 3x3 stride 2` | DPU, 2.6% INT8 error | downsampling |
| ✅ | `Conv2d 4x4 stride 2` | DPU, 2.4% INT8 error | DCGAN discriminator style |
| ✅ | `Conv2d dilation 2` | DPU, 2.5% INT8 error |  |
| ✅ | `Conv2d depthwise 3x3` | DPU, 1.8% INT8 error | groups=channels |
| ❌ | `Conv2d grouped (groups=4)` | runs, but gives wrong numbers (118% off) | the Vitis AI 2.5 compiler produces wrong DPU code for grouped convs (it was correct with 3.5); depthwise is fine. Use groups=1 or groups=channels |
| ✅ | `Conv2d no bias` | DPU, 2.2% INT8 error |  |
| 🟡 | `Conv2d padding_mode=reflect` | CPU fallback (aten::reflection_pad2d) | the reflection padding runs on the CPU; use zero padding |

## Upsampling

| | PyTorch | Result | Note |
|---|---|---|---|
| ✅ | `ConvTranspose2d 4x4 s2 p1` | DPU, 1.9% INT8 error | classic DCGAN upsampler, exact 2x |
| ✅ | `ConvTranspose2d 2x2 s2` | DPU, 2.0% INT8 error | exact 2x |
| ✅ | `ConvTranspose2d 3x3 s1 p1` | DPU, 2.3% INT8 error |  |
| ❌ | `ConvTranspose2d 5x5 s2 p2 output_padding=1` | wrong output size | `output_padding` is silently dropped (31x31 instead of 32x32); use `padding=p-1` and crop, or k4 s2 p1 |
| ❌ | `ConvTranspose2d 3x3 s2 p1 output_padding=1` | wrong output size | same `output_padding` problem |
| ✅ | `Upsample nearest x2` | DPU, 1.9% INT8 error |  |
| ✅ | `Upsample nearest x4` | DPU, 1.9% INT8 error |  |
| ✅ | `Upsample bilinear x2` | DPU, 2.1% INT8 error | align_corners=False |
| 🟡 | `Upsample bilinear x2 align_corners` | CPU fallback (upsample-fix) | use `align_corners=False` |
| ✅ | `PixelShuffle x2` | DPU, 2.0% INT8 error | sub-pixel conv |
| 🟡 | `PixelUnshuffle x2` | CPU fallback (pixel-shuffle) | the space-to-depth step runs on the CPU |

## Normalization

| | PyTorch | Result | Note |
|---|---|---|---|
| ✅ | `BatchNorm2d` | DPU, 2.1% INT8 error | folded into the conv |
| 🟡 | `InstanceNorm2d` | CPU fallback (aten::instance_norm) | use BatchNorm2d |
| 🟡 | `GroupNorm` | CPU fallback (aten::group_norm) | use BatchNorm2d |
| ❌ | `LayerNorm (channels)` | quantizer error | the quantizer crashes on it |

## Activations

| | PyTorch | Result | Note |
|---|---|---|---|
| ✅ | `ReLU` | DPU, 1.4% INT8 error |  |
| ✅ | `ReLU6` | DPU, 1.7% INT8 error |  |
| ✅ | `LeakyReLU 0.1` | DPU, 1.9% INT8 error |  |
| ⚠️ | `LeakyReLU 0.2` | DPU, but 9% off from PyTorch | runs, but the DPU always uses slope ~0.1 (26/256): train with LeakyReLU(0.1) |
| ⚠️ | `LeakyReLU 0.01` | DPU, but 10% off from PyTorch | same: slope is forced to ~0.1 |
| 🟡 | `PReLU` | CPU fallback (aten::prelu) | runs on the CPU |
| ✅ | `Hardsigmoid` | DPU, 0.8% INT8 error |  |
| ❌ | `Hardswish` | quantizer error | the Vitis AI 2.5 quantizer crashes on nn.Hardswish (NameError inside pytorch_nndct); write it as x * F.hardsigmoid(x) |
| 🟡 | `Hardtanh (-1, 1)` | CPU fallback (conv2d, hardtanh) | the op and the conv after it fall back to the CPU; use ReLU6 or put tanh/clip on the CPU at the end |
| 🟡 | `Sigmoid` | CPU fallback (sigmoid) | fine as the last op (apply it on the CPU after the DPU); mid-network it splits the model |
| 🟡 | `Tanh` | CPU fallback (tanh) | fine as the last op (apply it on the CPU after the DPU); mid-network it splits the model |
| 🟡 | `SiLU / Swish` | CPU fallback (aten::silu) | use x * F.hardsigmoid(x) (Hardswish) |
| 🟡 | `GELU` | CPU fallback (aten::gelu) | use ReLU or x * F.hardsigmoid(x) |
| 🟡 | `ELU` | CPU fallback (aten::elu) |  |
| 🟡 | `Mish` | CPU fallback (aten::mish) | use x * F.hardsigmoid(x) (Hardswish) |
| 🟡 | `Softplus` | CPU fallback (aten::softplus) |  |
| 🟡 | `Softmax (channels)` | CPU fallback (conv2d, softmax) | the softmax and the conv after it run on the CPU |
| ✅ | `Hardswish written as x * hardsigmoid(x)` | DPU, 2.4% INT8 error | use this instead of nn.Hardswish / F.hardswish |

## Pooling

| | PyTorch | Result | Note |
|---|---|---|---|
| ✅ | `MaxPool2d 2x2` | DPU, 1.6% INT8 error |  |
| ✅ | `MaxPool2d 3x3 s2 p1` | DPU, 1.2% INT8 error |  |
| ✅ | `AvgPool2d 2x2` | DPU, 1.9% INT8 error |  |
| ✅ | `AdaptiveAvgPool2d(1)` | DPU, 0.9% INT8 error | global average pool |

## Combining tensors

| | PyTorch | Result | Note |
|---|---|---|---|
| ✅ | `Add (residual)` | DPU, 2.1% INT8 error | x + f(x) |
| ✅ | `Concat (channels)` | DPU, 1.9% INT8 error | U-Net skip |
| 🟡 | `Mul (x * sigmoid(gate))` | CPU fallback (sigmoid) | the sigmoid is the problem; with Hardsigmoid the gate runs on the DPU (see squeeze-excitation) |
| ✅ | `Squeeze-excitation (pool, 1x1, hardsigmoid, mul)` | DPU, 2.2% INT8 error |  |
| ✅ | `Mul by constant` | DPU, 1.8% INT8 error |  |
| 🟡 | `Add constant` | CPU fallback (add) | x + 1.0 runs on the CPU; fold constants into a conv bias or BatchNorm instead |

## Shape, Linear, slicing

| | PyTorch | Result | Note |
|---|---|---|---|
| 🟡 | `Linear -> view NHWC + permute -> ReLU` | CPU fallback (matmul, relu, reshape) | an activation after the reshape pushes the Linear to the CPU (float, slow) |
| 🟡 | `Linear -> view NCHW -> ReLU` | CPU fallback (matmul, relu, reshape) | same, plus a CPU transpose |
| ✅ | `Conv -> flatten -> Linear` | DPU, 2.1% INT8 error | classifier / encoder head |
| ✅ | `Linear -> ReLU -> Linear (MLP)` | DPU, 1.3% INT8 error |  |
| 🟡 | `Slice x[:, :, 1:, 1:]` | CPU fallback (strided_slice) | runs on the CPU; crop with a fixed 2x2 depthwise conv instead (see mnist_dcgan/model.py) |
| ✅ | `ZeroPad2d(1)` | DPU, 2.0% INT8 error |  |
| 🟡 | `Channel slice x[:, :8]` | CPU fallback (strided_slice) | runs on the CPU; use a 1x1 conv that outputs fewer channels |
| ✅ | `Linear -> view NHWC + permute, no activation` | DPU, 1.4% INT8 error | generator stem |
| ✅ | `Linear -> ReLU -> view NHWC + permute` | DPU, 1.7% INT8 error | generator stem |

## Other

| | PyTorch | Result | Note |
|---|---|---|---|
| ✅ | `Dropout (eval)` | DPU, 1.9% INT8 error | removed at inference |
| ✅ | `Identity` | DPU, 2.0% INT8 error |  |

## BigGAN-style generator blocks (for a U-Net GAN generator)

| | PyTorch | Result | Note |
|---|---|---|---|
| ⚠️ | `BigGAN ResBlock-up (plain BatchNorm)` | DPU, but 43% off from PyTorch | pre-activation order (BN-ReLU-conv): the quantizer folds the first BN into the previous conv although the skip needs the un-normalized tensor. Use the post-activation block |
| ❌ | `Mini BigGAN, self-modulated BN (scale + shift from z)` | quantizer error | BatchNorm2d(affine=False) crashes the quantizer; with affine=True the Linear(z).view(N,C,1,1) broadcast crashes the xmodel export |
| ❌ | `Mini BigGAN, self-modulated BN (scale only)` | quantizer error | same crash |
| 🟡 | `Mini BigGAN, self-modulated BN via 1x1 conv (scale + shift)` | CPU fallback (add, relu) | gamma/beta from 1x1 convs on z and a ConvTranspose stem compile, but a mul followed by ReLU and the beta add run on the CPU |
| 🟡 | `Mini BigGAN, self-modulated BN via 1x1 conv (scale only)` | CPU fallback (mul, relu) | the mul followed by ReLU runs on the CPU |
| ✅ | `ResBlock-up, post-activation (conv-BN-ReLU)` | DPU, 2.9% INT8 error | up-conv-BN-ReLU-conv-BN + up-conv1x1-BN skip, add, ReLU: use this block |
| 🟡 | `Mini generator, z-gated post-activation ResBlock-up` | CPU fallback (mul, relu) | gate = 2*hardsigmoid(..): the mul before ReLU runs on the CPU |
| 🟡 | `Mini generator, z-gated, gate = hardsigmoid(Conv1x1(z))` | CPU fallback (mul, relu) | the gate before the ReLU still runs on the CPU |
| ✅ | `Mini generator, z-gates after ReLU / before add` | DPU, 2.9% INT8 error | **the DPU-friendly z modulation**: h * hardsigmoid(Conv1x1(z)) placed after a ReLU or right before the residual add; ConvTranspose2d(zdim, C, 4) stem on z viewed as (N, zdim, 1, 1) |

## Channel-estimator ops (14 x 288 OFDM grid: frequency-only sampling, time-only dilation)

| | PyTorch | Result | Note |
|---|---|---|---|
| ✅ | `Conv2d 3x3 stride (1,2)` | DPU, 2.3% INT8 error | frequency-only downsampling |
| ✅ | `Upsample nearest (1,2)` | DPU, 2.0% INT8 error | frequency-only upsampling |
| ❌ | `Conv2d dilation (2,1)` | runs, but gives wrong numbers (105% off) | time-only dilation |
| ❌ | `Conv2d dilation (4,1)` | runs, but gives wrong numbers (98% off) | time-only dilation |
| ✅ | `ConvTranspose2d k=s=(7,2)` | DPU, 1.5% INT8 error | pilots 2x144 -> 14x288 |
| ✅ | `U-Net level, frequency-only` | DPU, 2.2% INT8 error | down (1,2) + up (1,2) + cat skip |
| ✅ | `U-Net 3 levels, mid dilation 2 (= unet_style now)` | DPU, 1.8% INT8 error |  |
| ❌ | `U-Net 3 levels, mid dilation (2,1)/(4,1) (first unet_style)` | runs, but gives wrong numbers (3% off) |  |
| ✅ | `U-Net 3 levels, no mid` | DPU, 1.4% INT8 error |  |
| ✅ | `U-Net 2 levels, no mid` | DPU, 2.9% INT8 error |  |
| ✅ | `U-Net 1 level, no mid` | DPU, 1.4% INT8 error |  |


## Rules for designing a generator

1. **Build it from:** `Conv2d` (any kernel 1-7, stride 1/2 incl. (1,2), dilation only if equal in both directions, depthwise; *not* grouped, *not* dilation (2,1)),
   `ConvTranspose2d` without `output_padding` (e.g. `k=4, s=2, p=1` or `k=2, s=2`),
   `Upsample(mode="nearest")` or `Upsample(mode="bilinear", align_corners=False)`,
   `PixelShuffle`, `BatchNorm2d`, `ReLU`, `ReLU6`, `LeakyReLU(0.1)`, `F.hardsigmoid`,
   Hardswish written as `x * F.hardsigmoid(x)`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d(1)`,
   residual `+`, `torch.cat` on channels, `Linear`, multiply by a constant, zero padding.
2. **Output activation (`tanh`, `sigmoid`)**: leave it out of the network and apply it with numpy
   on the CPU after the DPU. It costs almost nothing there.
3. **Linear -> feature map stem:** `self.fc(z).view(-1, H, W, C).permute(0, 3, 1, 2)` and either no
   activation before the first conv or the activation *before* the `view`. An activation after
   the reshape moves the `Linear` to the CPU.
4. **LeakyReLU: only 0.1.** Any other slope runs as 0.1, so train with 0.1.
5. **Avoid:** grouped convs (`1 < groups < channels`: wrong results!), `output_padding`,
   `nn.Hardswish`, `InstanceNorm`/`GroupNorm`/`LayerNorm`, `SiLU`/`GELU`/`Mish`/`ELU`/`Softplus`,
   `PReLU`, `Hardtanh`, `sigmoid`/`tanh`/`softmax` inside the network, reflect padding,
   any slicing (`x[:, :, a:b]`, `x[:, :k]`), adding a constant.
6. **Conditioning** (class labels): build the one-hot / embedding vector on the CPU and concatenate
   it to `z` before the DPU, as in the Quick Draw CVAE.
7. **BigGAN-style generators** (see the last table): use post-activation ResBlocks
   (conv-BN-ReLU, never BN-ReLU-conv), a `ConvTranspose2d(zdim, C, 4)` stem on `z.view(N, zdim, 1, 1)`,
   and inject z per block as a squeeze-excitation-style gate `h * F.hardsigmoid(conv1x1(z4))`
   placed *after* a ReLU or right before the residual add (a gate followed by ReLU runs on the CPU;
   it is equivalent after the ReLU since the gate is >= 0). No per-channel shift (beta) from z,
   no `BatchNorm2d(affine=False)`, no self-attention.

## Rules for the board script

- Feed VART **contiguous** arrays: `np.ascontiguousarray(...)`. A `transpose` to NHWC only
  creates a strided view, and VART reads the raw memory, giving garbage without any error.
- The DPU is **NHWC** (channels last). Inputs/outputs of shape `(1, C, H, W)` in PyTorch are
  `(1, H, W, C)` on the board.
- Keep the `xir.Graph` object alive as long as the runner, or VART segfaults.
- Scale with the tensors' `fix_point`: input `int8 = round(x * 2**fix_point)`,
  output `x = int8 * 2**-fix_point`.
- The compiler must report `DPU subgraph number 1`. A vector input gets a free int8 reshape
  before the DPU (e.g. 100 -> `(1, 10, 2, 5)`): reshape your input to the runner's input dims.
- Always compare the board's output with the quantizer's simulation once (as `run_board.py`
  does): a layer can compile and run and still compute the wrong thing (grouped convs).

## Re-running the tests

```bash
cd op_support
# 1. quantize + compile all cases (Vitis AI 2.5 docker)
docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v "$PWD":/w -w /w xilinx/vitis-ai-cpu:2.5 \
  bash -c 'source /opt/vitis_ai/conda/etc/profile.d/conda.sh; conda activate vitis-ai-pytorch; python run_compile.py'
# 2. copy work/*/model.xmodel + io.npz and run_board.py to the board, then on the board:
python3 run_board.py work          # writes results_board.json; copy it back
# 3. on the PC
python3 make_report.py
```

Add a case to `cases.py` (name, group, note, builder, input shape) to test another layer:
`python run_compile.py <index>` compiles only that one.
