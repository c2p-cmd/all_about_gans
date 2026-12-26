# Phases 2 and 3: scoring and rehearsal (2026-12-25)

Size M, 30 minutes of training each, same seed and settings, EMA 0.999, RTX PRO 6000 Blackwell Max-Q. 20 Euler steps.
FID: 10k samples against up to 50k training images. kNN / FD: the 8 original QuickDraw classes, same protocol as `quick_draw/vae/hand_tuned`.

| | guidance | steps | FID CIFAR-10 | FID QuickDraw | FID MNIST | FID Fashion | kNN | FD |
|---|---|---|---|---|---|---|---|---|
| real held-out images | - | - | 3.15 | 0.89 | 1.18 | 1.46 | 0.879 | 1.00 |
| hand-tuned CVAE (target) | - | - | - | - | - | - | 0.872 | 1.67 |
| GroupNorm | 2.0 | 10,300 | 26.67 | 4.59 | 6.36 | 10.20 | 0.953 | 4.05 |
| **BatchNorm** | 2.0 | 12,300 | 19.91 | 3.49 | 4.81 | 9.33 | 0.957 | 3.71 |
| BatchNorm | 1.5 | | 22.10 | 3.22 | 3.24 | 7.16 | 0.922 | 2.24 |
| BatchNorm | 1.25 | | 24.65 | 3.53 | 2.71 | 6.50 | 0.891 | 1.62 |
| BatchNorm | 1.0 | | 28.26 | 4.51 | 2.86 | 6.43 | 0.828 | 1.34 |

Guidance was picked on the same rows it is reported on, so the best rows are slightly optimistic.

INT8 on the KR260 (BatchNorm model, guidance 1.5): one DPU subgraph, bit-identical to the simulation, 3.6% velocity error,
0.301 s per image (0.280 s DPU). Mean pixel difference from the float model, same noise: QuickDraw 3.9, CIFAR-10 7.0,
MNIST 2.2, Fashion 4.8 (out of 255). FID of INT8 images is not measured yet.

Not tried yet from the plan's phase 3: `x * hardsigmoid(x)` in place of ReLU.

# Phase 4: the two 8-hour runs (2026-12-25 and 26)

Same scoring as above, guidance chosen per style (CIFAR-10 2.0, MNIST and Fashion 1.0; QuickDraw 1.25 for the first run, 1.1 for the second).

| | FID CIFAR-10 | FID QuickDraw | FID MNIST | FID Fashion | kNN | FD | CIFAR-10 held-out loss gap |
|---|---|---|---|---|---|---|---|
| no dropout, BatchNorm frozen at 80% | 13.26 | 1.77 | 1.49 | 4.01 | 0.922 | 1.46 | +11.2% |
| **dropout 0.13, no freeze (deployed)** | 12.33 | 1.70 | 1.35 | 4.36 | 0.901 | 1.31 | +4.3% |

The first run overfitted CIFAR-10 (its FID at guidance 1.5 went 13.6 -> 14.7 between hours 4 and 8). Neither run copies training
images in general (`memcheck.py`: 51-52% of samples are closer to training than to held-out photos, 50% = none).

# Phases 5 and 6a: export and MLX

Folding BatchNorm changes the output by at most 1.1e-5. On an M3 Pro, max difference from PyTorch: UNetCore 2.1e-5 (Python and
Swift, fp32), full 20-step sample 1.0e-4 (Swift), UNetCore 0.039 in fp16.

# Phase 6b: INT8 on the KR260 (2026-12-26)

Dropout model, 48,000 images made on the board, against the float model from the same noise (`score_board.py`):

| | FID CIFAR-10 | FID QuickDraw | FID MNIST | FID Fashion | kNN | FD |
|---|---|---|---|---|---|---|
| float | 12.31 | 1.62 | 1.43 | 4.31 | 0.909 | 1.31 |
| **INT8 on the board (deployed)** | 16.02 | 16.94 | 32.11 | 8.04 | 0.905 | 1.34 |
| change | +30% | +942% | +2152% | +86% | | +2% |

**The plan's target (at most 15% worse) is missed for FID in all four styles** and met for FD on the 8 original QuickDraw classes.
Accepted as good enough on 2026-12-26: the pictures differ from float by 2-5 levels out of 255 on average and look alike.

Speed and power, whole board: photo 0.296 s and 2.6 J, digit 0.147 s and 1.3 J, two-class doodle 0.445 s and 4.0 J per image;
8.9 W while generating, 5.2 W idle.

What was tried without training, in a GPU simulation of the DPU's arithmetic (bit-identical to the quantizer for one pass; FID
within 0.1 of the board's). None of it is deployed:

| simulated | CIFAR-10 | QuickDraw | MNIST | Fashion |
|---|---|---|---|---|
| current setup | 16.07 | 16.95 | 32.19 | 8.03 |
| sampler continues from the rounded image, input steps of 1/32 | 10.21 | 13.88 | 26.13 | 7.18 |
| the same, with separate scales for steps 1-10, 11-17 and 18-20 | 10.38 | 10.91 | 19.41 | 6.04 |
| only the weights in INT8 | 12.06 | 1.96 | 1.76 | 3.73 |

The loss comes from rounding the values between layers, mostly in the last three steps: with only those in float, MNIST is 3.0.
An extra small last step, or averaging the last steps over two roundings, doesn't help. Next would be quantization-aware training.
