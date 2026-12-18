# 1D-Justo-LiuNet (`justoliunet`)

Per-pixel classifier: each pixel's spectrum alone, convolved along the bands. The BatchNorm
variant (`justoliunet_bn.md`) uses the same hardware.

## Model and flow

```
raw cube (H x W x 120 uint16)
 └ keep bands 8-117, z-score                     110 bands
 └ conv1 1→6,  k=6, valid → ReLU → maxpool 2     105 → 52
 └ conv2 6→12  ...                               47 → 23
 └ conv3 12→18 ...                               18 → 9
 └ conv4 18→24 ...                               4 → 2
 └ flatten (channel-major) 48 → dense → 3 scores, class = argmax
```

Work per pixel, counting only outputs the pools keep (conv1 uses 102 of 105, conv2 46 of 47):

| | conv1 | conv2 | conv3 | conv4 | dense | total |
|---|---|---|---|---|---|---|
| positions P | 102 | 46 | 18 | 4 | 1 | |
| weights W | 36 | 432 | 1 296 | 2 592 | 144 | 4 500 |
| MACs P × W | 3 672 | 19 872 | 23 328 | 10 368 | 144 | **57 384** |

## Kernels

| Kernel | Board | Clock | Status |
|---|---|---|---|
| `justoliunet` | ZCU104 (any) | 5 ns | golden baseline: float, plain loops, `n` pixels per start; **measured 1 041.7 s** for a whole capture (1.595 ms a pixel), 1 066.9 s wall clock, 97.04 % |
| `justoliunet_opt` | ZCU104 | 214 MHz | **measured 54.86 ms** per 598 × 1092 capture, FPGA alone (62.9 ms at 187.5 MHz); 128 ms wall clock |
| `justoliunet_opt_zynq7020` | ZedBoard (board `zedboard`) | 78.1 MHz (PLL: 76.189 MHz) | **measured 925.7 ms** on the ZedBoard, FPGA alone (108.0 cycles/pixel) |
| `justoliunet_opt_zynq7030` | Zynq-7030 (board `picobob`) | 100 MHz | built in C++, bit-exact; cycle model only |

All optimized kernels give the same answers bit for bit (`classify_fixed` in
`tools/justoliunet_model.py`). Accuracy on the labelled aegean pixels: fixed point 96.73 %,
fp32 96.61 %; same class as fp32 on 99.66 %.

## Optimizations used

| Technique | ZCU104 | 7030 | ZedBoard (7020) |
|---|---|---|---|
| Pixel as the tile: no patches, halos or padding; the image is one run of pixels | ✓ | ✓ | ✓ |
| Preprocessing in hardware: band drop + integer z-score (12-bit, 8 fraction bits) | ✓ | ✓ | ✓ |
| Integer fixed point: int8 weights, uint8 activations after ReLU, int32 sums, shifts for scales | ✓ | ✓ | ✓ |
| Receptive-field pruning: unused conv outputs never computed | ✓ | ✓ | ✓ |
| DATAFLOW: every layer a process, intermediate maps never leave the chip | ✓ | ✓ | ✓ |
| Stages balanced to the same cycles per pixel | ✓ (≤ 18) | ✓ (≤ 74) | ✓ (≤ 108) |
| Two multiplies per DSP (packed weights, shared uint8 activation) | conv2, conv3 (DSP48E2, groups of 4) | conv2, conv3 (DSP48E1, groups of 1) | conv2, conv3 (DSP48E1, groups of 1) |
| DSPs on the heaviest layers, LUT multipliers on the light ones | ✓ | ✓ | ✓ |
| Loop flattening (pixels × steps in one II=1 loop: no pipeline drain per pixel) | ✓ | ✓ | ✓ |
| Shift-register windows, every index a constant | ✓ | ✓ | ✓ |
| Weights loaded once into registers/ROM (no weight traffic) | ✓ | ✓ | ✓ |
| Burst reads requested ahead (`hls::burst_maxi`) | 2 ports, 16 pixels/burst | 1 port, 8 pixels/burst | 1 port, 8 pixels/burst |
| Whole feature map per pixel, several positions per cycle (`conv1d_map`) | every layer | conv1 (2 positions) | – |
| Spectral streaming: one position at a time, 6-position line buffer (`conv1d_positions`) | – | conv2-4 | conv2-4 |
| Folding over output/input channels with an accumulator | – | ✓ | ✓ |
| Next pixel's first positions read during the last output's idle steps | – | ✓ | ✓ |
| FIFO depths from the cycle model | – | depth 8 (93 → 74 cycles) | depth 8 (134 → 113 cycles) |
| Cycle counter register (`count_cycles`) | ✓ | ✓ | ✓ |

## Latency per stage

One stage processes one pixel at a time; with II = 1 a loop iteration is one cycle, so
cycles per pixel = iterations per pixel. The slowest stage sets the pace, T.

- Every chip (`conv1d`): S = ceil(P / POS) × (OC / OCP) × (IC / ICP), steps a window times
  windows a pixel; ZCU104 IC / ICP = 1, 7030 and ZedBoard POS = 1 from conv2 on. The
  window's 5 fill positions cost no conv steps: its windows process reads them while the
  conv is on the pixel before. A streamed layer takes in at most one position a cycle
  (`position_windows`), so S ≥ its input positions: conv1's 102 outputs are why the
  7020 cannot go below ~102, and why the 7030's conv1 does 2 positions a cycle.

ZCU104 (per cycle, S, multipliers):

| Stage | per cycle | S | DSP / LUT |
|---|---|---|---|
| read | 2 ports × 1 word | ~7.5 | – |
| z-score | 1 word (8 bands) | 15 | 8 DSP |
| conv1 | 6 pos × 6 ch × 6 | 17 | 216 LUT mult |
| conv2 | 3 pos × 12 ch × 36 | 16 | 648 DSP |
| conv3 | 1 pos × 18 ch × 72 | **18** | 648 DSP |
| conv4 | 1 pos × 6 ch × 108 | 16 | 648 LUT mult |
| dense | 3 features × 3 | 16 | 9 LUT mult |
| **Total** | | **T = 18** | ~1 304 DSP |

Zynq-7000s (packed DSPs: OCP / 2 × ICP × 6):

| Stage | 7030: per cycle | S | DSP / LUT | ZedBoard: per cycle | S | DSP / LUT |
|---|---|---|---|---|---|---|
| read | 1 port × 1 word | 30 | – | 1 port × 1 word | 30 | – |
| z-score | 1 word (4 bands) | 30 | 4 LUT mult | 1 word (4 bands) | 30 | 4 LUT mult |
| conv1 | 2 pos × 6 ch × 6 | 51 | 72 LUT mult | 1 pos × 6 ch × 6 | 102 | 36 LUT mult |
| conv2 | 12 out × 6 in × 6 (G×C = 1) | 46 (51 positions in) | 216 DSP | 6 out × 6 in × 6 (2) | 92 | 108 DSP |
| conv3 | 18 out × 3 in × 6 (4) | **72** (measured 74 with the read-ahead) | 162 DSP | 6 out × 6 in × 6 (6) | **108** | 108 DSP |
| conv4 | 4 out × 6 in × 6 (18) | **72** | 144 LUT mult | 2 out × 9 in × 6 (24) | 96 | 108 LUT mult |
| dense | 1 × 3 | 48 | 3 LUT mult | 1 × 3 | 48 | 3 LUT mult |
| **Total** | | **T = 72** predicted (74 measured before 2026-11-04) | 378 of 400 DSP | | **T = 108** | 216 of 220 DSP |

Utilization of a layer's multipliers: u = MACs / (T × multipliers).
ZCU104: conv3 100 %, conv1 94 %, conv4 89 %, conv2 85 %. 7030: conv3 97 %, conv4 97 %,
conv1 69 %, conv2 62 % (conv2 has no step count between 51 and 96: all channels at once, or half). Routed totals (2026-10-30): ZCU104 1 313 DSPs,
91.7 k LUTs; ZedBoard 216 DSPs, 32.7 k LUTs; per block in `speed_zcu104.md` / `speed_zedboard.md`.

## Inference time

time = (pixels × T + fill) / clock, fill a few hundred cycles. For a 598 × 1092 capture
(653 016 pixels):

| Board | T | clock | time |
|---|---|---|---|
| ZCU104 | 18 | 187.5 MHz | 62.7 ms predicted, **62.9 ms measured** (18.0 cycles/pixel) |
| ZCU104 | 18 | 214 MHz | 54.9 ms predicted, **54.86 ms measured** (18.00 cycles/pixel) |
| ZCU104 | 18 | 250 MHz | 47.0 ms predicted, **47.02 ms measured** (18.00 cycles/pixel) |
| Zynq-7030 | 74 | 100 MHz | **0.48 s** (cycle model) |
| ZedBoard | 108 | 78.1 MHz | **0.90 s** (cycle model) |
| ZedBoard | 108 | 76.189 MHz | 925.7 ms predicted, **925.7 ms measured** (108.0 cycles/pixel) |

Measured cycles per pixel = FPGA time × clock ÷ pixels (or the `cycles` register ÷ pixels).

## Boards: limits, differences and why

| | ZCU104 | Zynq-7030 | ZedBoard (Zynq-7020) |
|---|---|---|---|
| Limit | DSPs (compute-bound: 224 MACs per byte read) | DSPs (378 of 400) | DSPs and LUTs |
| DSPs / LUTs | 1 728 DSP48E2 / 230 k | 400 DSP48E1 / 79 k | 220 DSP48E1 / 53 k |
| Packing | shift 18: 4 uint8 products summed before splitting | shift 16: each product split on its own (more LUT adders) | as the 7030 |
| HP port | 128 bit: 15 words a pixel | 64 bit: 30 words a pixel | 64 bit: 30 words a pixel |
| Why the engines differ | room for wide layers and whole maps in registers | folded and streamed as the 7020, but wider; conv1 whole-map at 2 positions (its 112 bands are small) to get under 102 | too few DSPs for wide layers (fold instead), too few LUTs for whole-map FIFOs (stream positions instead) |
| Memory a limit? | only below ~9.4 cycles/pixel (2 ports) | no (one port: 37.5 cycles/pixel) | no (one port: 37.5 cycles/pixel) |
| Clock | 214 MHz (was 187.5 MHz) | 10 ns | 12.8 ns (try 10 ns) |

## Utilization

<!-- utilization.py: justoliunet -->
Routed, kernel alone (without the interconnects); by process in
[utilization.md](utilization.md). Written by `python tools/utilization.py`.

| Kernel | Board | LUTs | FFs | BRAM36 | URAM | DSPs |
|---|---|---|---|---|---|---|
| `justoliunet` | ZCU104 | 25 222 (10.9 %) | 32 926 (7.1 %) | 9.5 (3.0 %) | 0 | 259 (15.0 %) |
| `justoliunet_opt` | ZCU104 | 96 403 (41.8 %) | 88 508 (19.2 %) | 10 (3.2 %) | 0 | 1 306 (75.6 %) |
| `justoliunet_opt_zynq7020` | Zynq-7020 | 34 331 (64.5 %) | 32 548 (30.6 %) | 8 (5.7 %) | – | 216 (98.2 %) |
| `justoliunet_opt_zynq7030` | Zynq-7030 | 43 581 (55.4 %) | 45 412 (28.9 %) | 8 (3.0 %) | – | 378 (94.5 %) |
<!-- /utilization.py -->

## Changes

- 2026-10-14: golden kernel and 1D golden modules.
- 2026-10-16: `justoliunet_opt` (ZCU104).
- 2026-10-19: `justoliunet_opt_zynq7020` (ZedBoard); measured ZCU104: 62.9 ms at 187.5 MHz.
- 2026-10-19: ZedBoard read-ahead of the next pixel's window: 113 → 108 cycles/pixel.
- 2026-10-19: `justoliunet_opt_zynq7030` (the ZedBoard design, wider): conv1 at 2 positions a
  cycle (`pool_adjacent`), conv2 12×6, conv3 18×3, conv4 4×6: 74 cycles/pixel, 0.48 s (paper
  design: 81, 0.53 s).
- 2026-10-30: ZCU104 at 214 MHz: 18.00 cycles a pixel, 54.86 ms by the kernel's count, the same
  cycles as at 187.5 MHz (logic-bound). Host timer 84.6 ms (strips of 128 rows), wall clock 127.6 ms:
  the ARM's copies and Python are more than the FPGA. `justoliunet_bn_opt` the same (54.86 ms, wall
  115.3 ms). All ZCU104 runs side by side in `speed_zcu104.md`.
- 2026-10-30: ZedBoard (zb05) at 76.189 MHz (the PLL's nearest to the 77.777 built for):
  `justoliunet_opt_zynq7020` and `_bn_opt_zynq7020` both 925.7 ms, 108.0 cycles a pixel, the cycle
  model exactly. Wall clock 3.4 s / 5.9 s, mostly the SD card. In `speed_zedboard.md`.
- Open ideas (not implemented): faster clock; ZCU104 rebalance to 16 cycles; hard-wired
  weights (ZCU104); BRAM multipliers (Zynq-7000); fast FIR; see `docs/justoliunet_opt_design.md`.
- 2026-10-29: the board notebooks are now two for every model, `software/pynq/shared/classify.ipynb`
  (optimized) and `classify_golden.ipynb`, one image folder for every model. They, and the ZedBoard's
  classify, check the classes against the image's labels only (labels.npy is required); no PC answers.
- 2026-10-31: golden `justoliunet` on the ZCU104: 1 041.7 s on the FPGA (1.595 ms a pixel), 1 066.9 s wall
  clock; 97.04 % against the labels, IoU 0.927 / 0.905 / 0.975 (the optimized kernel: 97.00 %).
  justoliunet_opt is ~19 000× faster on the FPGA (54.86 ms). In `speed_zcu104.md`.
- 2026-10-31: the DATAFLOW chain moved from the shared `justoliunet_opt*_dataflow.hpp` into each
  kernel's `.cpp`, after its INTERFACE pragmas, as in justounetsimple_opt. The same code: every
  kernel bit-exact in `main.py native`; csynth not yet rerun.
- 2026-11-01: `justoliunet_bn_opt` at 250 MHz: 47.02 ms, 18.00 cycles a pixel, as predicted; in one
  start the wall clock is 48.1 ms (`speed_zcu104.md`).
- 2026-11-01: `justoliunet_opt` at 250 MHz: the same, 47.02 ms, 18.00 cycles a pixel; host timer
  47.19 ms, wall clock 48.10 ms in one start; 97.00 %, IoU 0.926 / 0.904 / 0.975, as at 214 MHz.
  Against the golden kernel ~22 000× on the FPGA and on the wall clock.
- 2026-11-02: routed utilization of every kernel in "Utilization" (from `tools/utilization.py`; by
  process in `utilization.md`). `justoliunet_opt`'s 2026-10-31 build: 1 313 DSPs (~1 304 predicted),
  89.6 k LUTs in the kernel; `justoliunet_opt_zynq7020` 216 DSPs, 31.0 k LUTs.
- 2026-11-03: modules renamed for what they are (the answers bit for bit the same):
  `conv3x3_grouped` -> `conv3x3_tiled`, `conv3x3_lines` -> `conv3x3_tiled_ram`, `conv3x3_packed_layer` ->
  `conv3x3_2mul`, `conv3x3_narrow` -> `conv3x3_all_in` (its `STEPS` now `OUT_PER_CYCLE`), `pointwise` ->
  `conv1x1`, `conv1d_engine` / `conv1d_stream` -> `conv1d_map` /
  `conv1d_positions`, `dense_scores` / `dense_stream` -> `dense_map` / `dense_positions`,
  `read_rows_ahead` -> `read_patch_rows`, `acc_t` / `wgt_t` -> `sum_t` / `weight_t`, and others;
  `RELU_SHIFT` is now `bool RELU, int ROUND_BITS`. `tools/utilization.py` maps the old names in older
  reports to the new ones.
- 2026-11-03: kernels moved to `src/models/`. The golden layers are one file, `src/golden/layers.hpp`
  (one template each for float and quantized weights); the golden kernel's ReLU is now done in its
  conv, one map buffer fewer a layer, the same answers. Golden kernel not rebuilt yet.
- 2026-11-04: the FIFO depths moved from `#pragma HLS STREAM` into the stream types, `hls::stream<T, D>`
  (the same depths); arrays of streams (`cube_words`) keep the pragma. The same answers bit for bit; not
  rebuilt: check csynth's FIFO depths.
- 2026-11-04: the two-multiplies-per-DSP code is in one place, `src/optimized/dsp_pack.hpp` (pack at
  load, the DSP multiply, the split), used by conv1d_map / conv1d_positions (conv2, conv3). Each kernel
  sets `DSP_PACK_SHIFT` (18 / 16) and passes it; the group size follows (4 / 1, as before). conv1d_map no longer fixes
  18 itself, and conv1d_positions no longer takes 16 / 1 as defaults.
  The same expressions, the same answers bit for bit; not built: check csynth's DSP count and the
  Bind Op Report.
- 2026-11-04: `conv1d_map` and `conv1d_positions` are one `conv1d` (`src/optimized/conv1d.hpp`): a
  window in, `POSITIONS` × `OUT_PER_CYCLE` × `IN_PER_CYCLE` a step, the bias at a window's first input
  chunk, the rounding at its last; a loop nest windows → groups → chunks instead of counters. The
  windows come from their own process, `map_windows` (a pixel's whole map: ZCU104, and conv1 on the
  7000s) or `position_windows` (positions one at a time: 7000s conv2-conv4), so the read-ahead and its
  fill / trailing / fetch logic are gone: the fill positions are read while the conv is on the pixel
  before. `pool1d_wide` is `pool1d` with two positions a window; the 7000s pool in their own `pool1d`
  process. The same answers bit for bit (mutation-tested). Predicted: ZCU104 18, ZedBoard 108, 7030
  72 cycles a pixel (was 74: conv3 filled 2). Not built: check csynth's Final II = 1 for each
  `conv1d` and windows process, the cycles a pixel in cosim, DSPs unchanged (1 304 / 378 / 216), and
  the LUTs/FFs of the new windows FIFOs (on the 7020: three 36-108-byte windows a FIFO).
- 2026-11-06: `justoliunet_opt` with `conv1d` at 250 MHz on five other images (`benchmark.ipynb`, speed_zcu104.md "Five images"): 18.00 cycles
  a pixel, 47.02 ms, as before: the merged conv costs the ZCU104 nothing. 90.82 % against the labels
  (79.50 % on saldanha), as classify_fixed on the images checked. The 7030 and ZedBoard versions are not measured yet.
- 2026-12-18: the code's names matched to the thesis report (no change to what is computed): per-step channels `CHP_IN` / `CHP_OUT` (were `PI` / `PO`, `*_IN_PER_CYCLE` / `*_OUT_PER_CYCLE`, the simple kernels' `UI` / `UO`), groups `G_IN` / `G_OUT`, `B_CHUNK` / `N_CHUNKS` / `N_PASS`, `N_PPOS` / `N_OUTPOS`, `N_READ_PORTS`, `N_WORDS_PER_PIXEL`, `ROUND_BITS` (was `SHIFT` / `OUTPUT_SHIFT`), `iterating_sum`, `line_buffer`, `PACK_GROUP`, `TAPS_PER_STEP` (was `KT`); the pixel buffer's strips are row groups; `read_patch_rows_simple` is now `read_patch_rows` (the old one, unused, deleted).
