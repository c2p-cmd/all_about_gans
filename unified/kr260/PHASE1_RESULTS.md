# Phase 1: the untrained network on the KR260 (2026-12-25)

Random weights, Vitis AI 2.5, one B4096 core, VART 2.5. Time is the median of 50 passes, one thread, DPU call only.

| Case | DPU subgraphs | Board vs quantizer simulation (max INT8 steps) | INT8 vs float error | ms per pass |
|---|---|---|---|---|
| Two inputs (image + vector gate) | 1 | 0 | 1.6% | 0.19 |
| Condition map, concat at 32x32 | 1 | 0 | 3.0% | 0.30 |
| Gated residual blocks, 32x32, 96 ch | 1 | 0 | 5.2% | 0.83 |
| Gated residual blocks, 32x32, 96 ch, x*hardsigmoid(x) | 1 | 0 | 5.6% | 1.00 |
| UNetCore S | 1 | 0 | 21.4% | 3.67 |
| UNetCore M | 1 | 0 | 18.1% | 7.04 |
| UNetCore L | 1 | 0 | 22.6% | 11.34 |

- Two inputs work. The runner's inputs are `UNetCore__input_0_fix` (image) and `UNetCore__input_1_fix` (c, 1x1x1x128).
- The INT8 vs float error is for random weights calibrated on 8 random inputs. Measure it again on trained weights.
- Re-run: `op_support/compile_unified.sh <tag> 85 ... 91`, then `run_board.py work_unified` on the board.
