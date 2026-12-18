# SpecPW-UNet (`sp_unet_small`, `sp_unet_medium`, `sp_unet_large`)

Patch classifier: a spectral stem of 1x1 convs mixes each pixel's 110 bands on its own,
then a two-level U-Net with one skip connection looks at the neighbours. A score per
pixel, over 32 × 32 patches of the capture. Three widths of the same network.

## Model and flow

```
raw cube (H x W x 120 uint16) → patches of 32 x 32 (edge rows/columns repeated)
 └ keep bands 8-117, z-score                                32 x 32 x 110
 └ stem: 1x1 conv → ReLU, three times (BN folded into the first)  → 32 x 32 x S3
 └ double1: (3x3 conv → ReLU) x 2                          → 32 x 32 x C1  = skip
 └ maxpool 2 → double2: (3x3 conv → ReLU) x 2 → maxpool 2  → 8 x 8 x C2
 └ up1: nearest x2 → 3x3 conv → ReLU                       → 16 x 16 x C2
 └ double3                                                 → 16 x 16 x C3
 └ up2: nearest x2 → 3x3 conv → ReLU                       → 32 x 32 x C3
 └ cat([up2, skip]) → double4                              → 32 x 32 x C4
 └ final: 1x1 conv                                         → 32 x 32 x 3 scores, class = argmax
```

Every BatchNorm is folded into the conv before it (`tools/quantize_weights.py`). The
UpBlock's conv is 3x3 in the checkpoints, though the architecture figure draws a 1x1. The
skip goes second in the concat (the other order: 27-40 % on the aegean pixels).

| Size | Stem S1-S2-S3 | C1 / C2 / C3 / C4 | Parameters | MACs per patch | aegean: fp32 / int8 weights / fixed point |
|---|---|---|---|---|---|
| small | 24-12-12 | 12 / 24 / 12 / 8 | 26 k | 13.8 M | 94.03 / 94.02 / 93.94 % |
| medium | 24-16-12 | 24 / 48 / 24 / 12 | 90 k | 40.5 M | 95.20 / 95.11 / 95.03 % |
| large | 32-16-16 | 32 / 64 / 32 / 16 | 159 k | 70.5 M | 95.76 / 95.78 / 95.80 % |

The stem is a small part of the work (3-4 M MACs per patch); the 3x3 convs at full
resolution (double1, up2, double4) are most of it. justounetsimple, by comparison, is 6.6 M
MACs per patch, 92 % of it its first conv.

## Kernels

| Kernel | Board | Clock | Status |
|---|---|---|---|
| `sp_unet_small` | ZCU104 | 5 ns | golden baseline: float, int8 weights, n patches per start; **measured 416.5 s** for a whole capture (626.4 ms a patch), 97.48 % |
| `sp_unet_medium` | ZCU104 | 5 ns | the same; **measured 1 239.3 s** for a whole capture (1 863.6 ms a patch), 97.33 % |
| `sp_unet_large` | ZCU104 | 5 ns | the same; **measured 2 164.5 s** for a whole capture (3 254.9 ms a patch), 97.55 % |
| `sp_unet_small_opt` | ZCU104 | 250 MHz | whole raw capture per start, integer fixed point, direct 3x3 convs; **measured 26.23 ms** for a whole capture, FPGA alone: 9 859 cycles a patch (model 9 839), 97.48 %; 30.6 ms at 214 MHz |
| `sp_unet_medium_opt` | ZCU104 | 250 MHz | the same; measured 93.12 ms (35 006 cycles a patch), 97.32 %; 108.64 ms at 214 MHz |
| `sp_unet_large_opt` | ZCU104 | 250 MHz | the same; measured 186.22 ms (70 007 cycles a patch), 97.55 %; 217.25 ms at 214 MHz |
| `sp_unet_small_opt_u8` | ZCU104 | 5 ns (run at 250 MHz) | uint8 activations, every 3x3 conv two multiplies per DSP; **measured 19.31 ms** at 250 MHz, five images (7 258 cycles a patch; predicted ~6 700, DDR-bound: the reads), 1.36x `_opt`; 1 387 DSPs routed; 93.68 % on the five images |
| `sp_unet_medium_opt_u8` | ZCU104 | 5 ns (run at 250 MHz) | the same; **measured 46.56 ms** (17 503 cycles a patch; model 17 472), 2.00x `_opt`; 1 310 DSPs routed; 93.78 % |
| `sp_unet_large_opt_u8` | ZCU104 | 5 ns (run at 250 MHz) | the same; **measured 93.08 ms** (34 993 cycles a patch; model 34 944), 2.00x `_opt`; 1 213 DSPs routed; 93.87 % |
| `sp_unet_small_opt_zynq7020` | Zynq-7020 / ZedBoard (board `pynqz2` / `zedboard`) | 12.8 ns (PLL: 76.189 MHz) | the direct kernel sized for the 7020, 195 DSPs designed (205 routed); **measured 665.7 ms** on the ZedBoard (76 270 cycles a patch; model 76 176), 97.48 % |
| `sp_unet_medium_opt_zynq7020` | Zynq-7020 / ZedBoard | 12.8 ns | **does not fit the 7020** (csynth: ~59 k LUTs of 53.2 k, see below); removed 2026-10-29 |
| `sp_unet_large_opt_zynq7020` | Zynq-7020 / ZedBoard | 12.8 ns | **does not fit the 7020** (csynth: ~69 k LUTs, 117-129 % of the BRAM); removed 2026-10-29 |
| `sp_unet_small_opt_u8_zynq7020` | Zynq-7020 / ZedBoard (board `pynqz2` / `zedboard`) | 12.8 ns | uint8 activations, every 3x3 conv two multiplies per DSP48E1; 198 DSPs designed (208 routed); **measured 437.8 ms** on the ZedBoard at 76.189 MHz (50 156 cycles a patch; predicted 39 456, +27 %), 93.68 % on the five images |
| `sp_unet_small_opt_u8_zynq7030` | Zynq-7030 (board `picobob`) | 10 ns | the same for the 7030, two read ports; 364 DSPs designed; **measured 180.7 ms** on the HYPSO-2 flatsat (PicoBoB) at 100.0 MHz, a 598 x 1092 capture (27 168 cycles a patch; predicted 22 194, +22 %) |
| `sp_unet_medium_opt_u8_zynq7030` | Zynq-7030 | 10 ns | the same; **predicted** 78 912 cycles a patch, ~526 ms, 287 DSPs; built (routed: 291 DSPs, 60 % of the LUTs, see Utilization); not measured |
| `sp_unet_large_opt_u8_zynq7030` | Zynq-7030 | 10 ns | the same; **predicted** 152 352 cycles a patch, ~1.01 s, 303 DSPs; built (routed: 303 DSPs, 64 % of the LUTs, see Utilization); not measured |

The optimized kernels give the bit-exact model's answers, bit for bit: `classify_fixed` in
`tools/specpw_unet_model.py`, the same as the plain C++ loops in
`tb/sp_unet_small_opt/specpw_unet_fixed_golden.hpp`, which the testbench checks every output against
(`tb/sp_unet_small_opt/sp_unet_opt_check.hpp`, shared by every optimized kernel). Same class as the
float golden kernel on the testbench's 2 000 random pixels, scores within 0.01. On the aegean
pixels the fixed point keeps 99.85 / 99.85 / 99.94 % of the int8 model's classes (below).

The design: `src/models/SpecPW-UNet/Small/sp_unet_small_opt/sp_unet_opt.hpp`; the DATAFLOW chain and each
size's table of layer widths (CHP_IN x CHP_OUT, DSP or LUTs): its `.cpp`. On the board, the notebook every optimized kernel shares
(`software/pynq/classify.ipynb`), and on the ZedBoard `classify`, both checked
against the image's labels.

## Golden kernels: what they do

The golden kernels are plain loops, one multiply at a time, in float. Only what they
need to fit on the chip:

| Technique | Golden |
|---|---|
| n patches per start (one start for the whole image when the buffers fit in CMA) | ✓ |
| Stem pixel by pixel straight from DDR: the 110-band patch is never stored | ✓ |
| ReLU fused into each conv's write (no buffer per ReLU) | ✓ |
| Maps of 32 x 32 x 32 floats and more in UltraRAM, BRAM left for the float weight ROM | ✓ |
| Weights as float ROM holding the int8 values (no int-to-float converter, see justounetsimple.cpp) | ✓ |

## Memory (predicted, golden kernels)

| Size | Weights (float ROM, BRAM) | Maps in UltraRAM | Maps in BRAM |
|---|---|---|---|
| small | 103 KB | 31 of 96 URAM blocks | 90 KB |
| medium | 353 KB | 56 of 96 | 120 KB |
| large | 622 KB | 74 of 96 | 156 KB |

Counted at 4 096 floats per URAM block. The ZCU104 has 1.4 MB of BRAM, so large's weights
take about half of it. To be replaced by the csynth reports' utilization.

## Flow of the optimized kernels

```
DDR ─► read_patch_rows x 4 (HP0-3, 128 bit, every 4th patch row, a burst a row)
     └ pixel_buffer: z-score (int8), 4-row group ping-pong in BRAM, raster order
     └ convsp1 (packed, 2 multiplies per DSP) ─► convsp2 ─► convsp3
     └ double1: conv ─► conv ─► duplicate ─► max_pool, and ─► skip FIFO (UltraRAM, a patch) ──┐
     └ double2: conv ─► conv ─► max_pool (to 8 x 8) ─► upsample (to 16 x 16)                  │
     └ up1: conv ─► double3: conv ─► conv ─► upsample (to 32 x 32)                            │
     └ up2: conv ─► concat_pixels ◄─────────────────────────────────────────────────────────┘
     └ double4: conv ─► conv ─► final 1x1 ─► store (HPC0, 3 scores + class)
```

Every 3x3 conv is `conv3x3_tiled` (CHP_IN inputs x CHP_OUT outputs a cycle, 9 multipliers each), with its
ReLU and rounding inside (`activation::relu`): activations on every FIFO.

The ZCU104 has 1 728 DSP48E2, 312 BRAM36, 96 URAM and 230 k LUTs.

## The optimized kernels (`sp_unet_SIZE_opt`)

Built only from techniques the other models already use. A Winograd version
(`sp_unet_SIZE_opt`: F(2x2, 3x3), 2.3x fewer multiplies, the maps in 2x2-block order,
predicted 14.5 / 43.6 / 58.2 ms) was written first; only small worked, and it was removed
2026-10-31 (in git before that date).

| | How |
|---|---|
| 3x3 convs | `conv3x3_tiled`: 9 per pixel, CHP_IN inputs x CHP_OUT outputs a cycle |
| UpBlocks | `upsample`, then a plain 3x3 conv |
| Map order | raster, one pixel a vector |
| ReLU + rounding | in every conv (`activation::relu`); `duplicate` (to the skip) and `max_pool` after double1 |
| Skip FIFO | 2 048 pixels, UltraRAM (a patch at most, each patch is done on its own) |
| Window | per patch, W + 1 steps of bubble (in the cycle counts below) |
| FIFOs between the processes | 16 deep, in LUTs (SRL): the layers run at the same rate with no time to spare (below) |
| convsp1 | int8 bands, two multiplies per DSP48E2 (`pointwise_packed`, 18-bit spacing) |
| convsp2 / convsp3 multipliers | DSPs (`STEM_DSP`), for the LUTs the deeper FIFOs take |
| A conv's weights | one wide memory a layer: block RAM when > 64 steps deep, LUTRAM when shallow |
| Preprocessing | band drop and integer z-score in `pixel_buffer`, its multipliers in LUTs |

| Layer (CHP_IN x CHP_OUT) | small | medium | large |
|---|---|---|---|
| convsp1 (P1) | 7 168 (16) | 14 336 (8) | 14 336 (8) |
| double1 a / b | 9 513 (4×4) / 9 513 (4×4) | 33 824 (3×3) / 33 824 (6×3) | 67 648 (8×1) / 67 648 (16×1) |
| double2 a / b | **9 828** (4×2) / **9 828** (8×2) | **34 944** (3×3) / **34 944** (6×3) | **69 888** (8×1) / **69 888** (16×1) |
| up1 | **9 828** (8×2) | **34 944** (6×3) | **69 888** (16×1) |
| double3 a / b | **9 828** (8×1) / **9 828** (4×1) | **34 944** (3×3) / 26 208 (6×1) | **69 888** (8×1) / **69 888** (4×1) |
| up2 | 9 513 (4×4) | 33 824 (6×3) | 67 648 (16×1) |
| double4 a / b | 8 456 (24×1) / 8 456 (8×1) | 33 824 (6×3) / 25 368 (6×1) | 67 648 (16×1) / 67 648 (4×1) |
| **T** | **9 828** | **34 944** | **69 888** |
| DSPs (convs + convsp1 + convsp2/3) | 1 188 + 192 + 72 = **1 452** (84 %) | 1 161 + 96 + 40 = **1 297** (75 %) | 1 008 + 128 + 48 = **1 184** (69 %) |
| predicted, 665 patches at 187.5 MHz | 34.9 ms | 124 ms | 248 ms |
| predicted, 665 patches at 214 MHz | 30.6 ms (9 839 cycles a patch) | 109 ms (34 960) | 218 ms (69 900) |
| **measured, FPGA alone, 214 MHz** | **30.6 ms** (9 856 cycles a patch; 41 ms / 11 503 with 2-deep FIFOs) | **as predicted** | **as predicted** |

A conv layer takes (H x W + W + 1) x IN/CHP_IN x OUT/CHP_OUT cycles a patch, with 9 x CHP_IN x CHP_OUT
multipliers. Large has every channel count a power of two, so its only table between 1 136
and 1 604 DSPs is this one; the next faster (33 824 cycles, 120 ms) needs ~2 100.

### Predicted and measured times, and how the predictions are made

| Kernel | Predicted cycles a patch | Predicted, 665 patches at 214 MHz | Measured |
|---|---|---|---|
| `sp_unet_small_opt` | 9 839 | 30.6 ms | **9 856 cycles, 30.6 ms** (with 2-deep FIFOs: 11 503, 35.7 ms); at 250 MHz 9 859 cycles, 26.23 ms (2026-11-01) |
| `sp_unet_medium_opt` | 34 960 | 109 ms | **35 006 cycles, 108.64 ms** (2026-10-30; 97.32 % against the labels); at 250 MHz 35 006 cycles, 93.12 ms (2026-11-01) |
| `sp_unet_large_opt` | 69 900 | 218 ms | **70 004 cycles, 217.25 ms** (2026-10-30; 97.55 % against the labels); at 250 MHz 70 007 cycles, 186.22 ms (2026-11-01) |

Why these are predictions: they come from a model of the design, made before the kernel ran,
not from a run.
- **Cycles a patch:** every process works on one patch after another, so the slowest one sets the
  pace, T. A conv layer takes (H x W + W + 1) x IN/CHP_IN x OUT/CHP_OUT cycles a patch (its pixels plus the
  W + 1 steps its 3x3 window trails the input, IN/CHP_IN x OUT/CHP_OUT steps each, one a cycle at II = 1),
  plus its loop's exit (~12-15 cycles). HLS's csynth report gives the same per process (an interval
  of 9 842 a patch for small).
- **That the processes do not slow each other down:** checked with a cycle model of the whole chain
  that stalls the way HLS pipelines do (reads at issue, writes at the loop depth from hls.log, the
  whole pipeline frozen while one read or write waits). It reproduced the board within 0.3 % both
  with the 2-deep FIFOs (11 472 against 11 503) and with the 16-deep ones (9 839 against 9 856).
- **That memory is not the limit:** the reads needed at T (245 KB a patch: 5.3 / 1.5 / 0.75 GB/s for
  small / medium / large at 214 MHz) are below what the four ports get from DDR (~9.2 GB/s measured
  with justounetsimple_opt).
- **Time:** (patches + 1) x T / clock; the + 1 is the first patch's way through the chain. The clock
  is the one the bitstream was built for: 214 MHz.

### Equal-rate processes need deep FIFOs between them

The first board run was 17 % slower than every process's own time (11 503 cycles a patch against
9 841), although HLS reported II = 1 everywhere and an interval of 9 842 a patch, and DDR was not the
limit (the same cycle count at 187.5 and 214 MHz).

The cause: most layers are sized for the same T (here 9 828), so none has time to spare, and an HLS
pipeline freezes *all* of its stages whenever one read finds its FIFO empty or one write finds it
full. A conv reads at the start of its pipeline and writes ~12 stages later, so a short wait on its
input also holds back outputs already in flight. With the default 2-deep FIFOs one conv's few-cycle
freeze froze the next one, and the next, and since every one of them runs at exactly T, none could
win the cycles back: each freeze went straight onto T.

The fix: every FIFO between the processes 16 deep (`#pragma HLS STREAM depth = 16`, `impl = srl`), so a
producer can run a few pixels ahead and a short freeze on either side is absorbed. In shift-register
LUTs (SRL16) 16 deep costs what 8 deep does, about one LUT per bit of width (~8 k LUTs here); to pay
for them, convsp2/convsp3 moved from LUT multipliers (~25 k LUTs) to DSPs.

| | cycles a patch | 665 patches |
|---|---|---|
| HLS interval (every process alone) | 9 842 | — |
| board, 2-deep FIFOs | 11 503 | 41 ms (187.5 MHz), 35.7 ms (214 MHz) |
| cycle model with HLS's pipeline stalls, 2 / 8 / 16 deep | 11 472 / 9 939 / 9 839 | — |
| board, 16-deep FIFOs | **9 856** | **30.6 ms** (214 MHz) |

The simple cycle model (an iteration's read and write in the same cycle) missed this: it gave 9 841
with 2-deep FIFOs. Only the model with the real pipeline behaviour (reads at issue, writes at the
loop depth from hls.log, the whole pipeline frozen on any wait, loops drained at their exit)
reproduced the board, within 0.3 %. Deeper FIFOs in front of the DDR readers (`cube_words`, tried first)
changed nothing.

## The Zynq-7020 kernels (`sp_unet_SIZE_opt_zynq7020`)

The direct kernels sized for the PYNQ-Z2's Zynq-7020 (board `pynqz2`): the same
arithmetic, the same answers bit for bit (the same testbench checks, the same notebook), on a
chip with 220 DSP48E1 (these use at most 205), 53 k LUTs, 106 k flip-flops, 140 BRAM36, no
UltraRAM and 64-bit HP ports. The design: `src/models/SpecPW-UNet/Small/sp_unet_small_opt_zynq7020/
sp_unet_opt_zynq7000.hpp` (shared with the uint8 Zynq kernels below); the chain and its sizes
table: its `.cpp`.

On this chip the DSPs set the pace (the reads need 30 720 cycles a patch through one port, far
below), and the LUTs and flip-flops are what is short. So:

| | ZCU104 direct | Zynq-7020 direct |
|---|---|---|
| DSPs | 1 184-1 452 | **195 / 200 / 184** (small / medium / large), at most 205 |
| A conv's 3x3 window | in registers (9 x IN activations), picked by multiplexers | **in three row memories** (`conv3x3_tiled_ram`): a step reads one column of the window at one address; no window registers |
| A conv's step | CHP_IN x CHP_OUT x the whole window (9 multipliers a unit) | CHP_IN x CHP_OUT x **one tap or one column** of the window (`TAPS_PER_STEP` = 1 or 3): sized in units of 1-3 DSPs, not 9 |
| ReLU and rounding | inside every conv since 2026-11-04 (before: `relu_act` / ReLU modules, 32-bit sums on the FIFOs) | **inside every conv** (`activation::relu`), rounded as each output group finishes (CHP_OUT rounding units, not OUT): int16 activations on every FIFO, 7 processes fewer, the pooling only takes maxima (SHIFT 0) |
| convsp1 | packed for the DSP48E2 (18 bits apart, groups of 8) | packed for the DSP48E1 (16 bits apart, groups of 2), the pairs in passes (`OPASS`), a pass's pairs rounded at a time |
| convsp2 / convsp3 / final, z-score | DSPs / DSPs / LUTs, LUTs | CHP_IN inputs a step (`conv1x1`'s `CHP_IN`) on 1-4 DSPs each, z-score on DSPs (small, large) |
| Read ports | 4 x 128 bit | **1 x 64 bit** (30 720 cycles a patch; T is 76 000 or more) |
| FIFOs between the processes | 16 deep, shift registers | **2 deep** (16 deep: 7 % faster, but the LUTs are not there) |
| Skip FIFO | UltraRAM | block RAM, 2 048 deep |
| Clock | 214 MHz | the board's 12.8 ns (78.1 MHz) |

Finer steps were worth it: with whole-window steps the fastest tables within 205 DSPs were
78 624 / 304 416 / 541 184 cycles a patch; a tap or a column a step gives 76 176 / 228 528 / 420 864
(-3 %, -25 %, -22 %). The window in memory: in registers, the ten convs' windows alone would take
23.6 k / 45 k / 60 k of the 106 k flip-flops (small / medium / large), and multiplexers to pick each
step's channels out of them, on top of the rest (small's first csynth: 92.5 k flip-flops estimated). The 16-deep FIFOs were checked with the pipeline-stall model for the 7020 small
table: 81 386 cycles a patch with 2-deep FIFOs (+7 %), 79 190 with 4, 76 202 with 16.

| Layer (CHP_IN x CHP_OUT x TAPS_PER_STEP, cycles a patch) | small | medium | large |
|---|---|---|---|
| convsp1 (P1, passes) | 73 728 (20, 12) | 172 032 (4, 6) | 229 376 (4, 8) |
| double1 a / b | **76 176** (6x3x1) / **76 176** (6x3x1) | **228 528** (12x1x1) / **228 528** (24x1x1) | 406 272 (4x1x3) / 406 272 (8x1x3) |
| double2 a / b | 59 184 (12x1x1) / 59 184 (24x1x1) | 157 824 (8x2x1) / 210 432 (3x3x3) | **420 864** (4x1x3) / **420 864** (8x1x3) |
| up1 | 59 184 (24x1x1) | 210 432 (3x3x3) | **420 864** (8x1x3) |
| double3 a / b | 59 184 (12x1x1) / 59 184 (6x1x1) | 157 824 (16x1x1) / 157 824 (8x1x1) | **420 864** (4x1x3) / **420 864** (2x1x3) |
| up2 | **76 176** (6x3x1) | **228 528** (24x1x1) | 406 272 (8x1x3) |
| double4 a / b | **76 176** (24x1x1) / **76 176** (8x1x1) | **228 528** (24x1x1) / **228 528** (6x1x1) | 406 272 (8x1x3) / 406 272 (2x1x3) |
| **T** | **76 176** | **228 528** | **420 864** |
| DSPs (convs + convsp1 + convsp2/3, final + z-score) | 164 + 20 + 7 + 4 = **195** | 184 + 8 + 4 + 4 = **200** | 168 + 8 + 4 + 4 = **184** |
| Block RAM (rough: weights as ROM and copy, row memories, skip FIFO) | ~35 of 140 BRAM36 | ~75 | ~115 |

A conv layer takes (H x W + W + 2) x 9/TAPS_PER_STEP x IN/CHP_IN x OUT/CHP_OUT cycles a patch, with TAPS_PER_STEP x CHP_IN x CHP_OUT
multipliers (the window trails the input by a row and two pixels).

### Predicted times

| Kernel | Cycles a patch | 665 patches at 78.1 MHz | at 100 MHz, if it closes |
|---|---|---|---|
| `sp_unet_small_opt_zynq7020` | 76 176 (+ ~7 %: ~81 400) | ~694 ms; **measured 665.7 ms** at 76.189 MHz (76 270 cycles a patch: the convs' 76 176, +0.13 %) | ~542 ms |
| `sp_unet_medium_opt_zynq7020` | 228 528 (+ ~7 %) | **~2.1 s** | ~1.6 s |
| `sp_unet_large_opt_zynq7020` | 420 864 (+ ~7 %) | **~3.8 s** | ~3.0 s |

The + 7 % is the 2-deep FIFOs between the processes (the cycle model of small: 81 386 cycles a
patch against 76 202 with 16 deep); for medium and large it is assumed the same. Predicted the same way as the ZCU104 direct kernels' (see "Predicted and measured times"): the
slowest process's cycles a patch, from the table; the pipeline-stall model for the FIFOs;
(patches + 1) x T / clock. On the ZCU104 that came within 0.2 % of the board. To be replaced by
measurements.

### Medium and large do not fit the 7020 (decided 2026-10-28)

Only small runs on the 7020 (665 ms measured). Medium and large run on the ZCU104; on a Zynq-7000,
the 7030 (HYPSO-2: 400 DSPs, 79 k LUTs) is the place to size them for. Their 7020 kernels stay in the
repository, bit-exact in C++, as the starting point if that changes, but they do not fit:

| | LUT, HLS estimate (~real at 0.55) | BRAM18 | FF |
|---|---|---|---|
| small (built, 665 ms) | 95 489 before the 2-deep FIFOs | 172 | 67 602 |
| medium | 107 943 (~59 k of 53.2 k) | 257 of 280 | 71 503 |
| large | 124 987 (~69 k) | 328-362 of 280 | 56 862-76 445 |

Why: large's csynth report puts 65 % of the LUTs in the 10 conv engines (5.6-10 k each) and 8 %
in `relu_pool_up`. Each engine has a fixed cost (its row memories, input buffer, step control,
rounding) whatever its number of multipliers; small's narrow channels keep it inside the chip,
medium needs ~20 % less, large ~30 %. Trimming single modules does not get there.

What would: one shared conv engine running the layers one after another for each patch, the maps
in block RAM between them: the same DSPs busy all the time, one engine's overhead instead of ten.
Not built.

Tried on the way and undone: the row memories reshaped into one word per row (ARRAY_RESHAPE): HLS
made each lane's write its own cycle, 5-13x slower (intervals 1 399 385 553 / 1 975 644 694).



- **DSPs**: the next faster table needs more than 205 on every size.
- **LUTs**: the first small build needed 66 239 LUTs as logic of 53 200. Its csynth report put
  57 % of them in the 10 convs, 7 % in convsp2's 24 LUT multipliers, 11 % in the three ReLU
  modules' 32-bit rounding. Cut (the same answers): every conv rounds only its PO lanes as each
  output group finishes and sends activations; the pooling modules then only take maxima; convsp2/3,
  the final layer and the z-score on 1-4 DSPs (`conv1x1`'s `CHP_IN`); convsp1 rounds a pass at a time.
- **LUTs and flip-flops**: the windows are in memory now; what is left in LUTs are the FIFOs
  between the processes (16 deep, wider on the larger models), the reader and pixel buffer, and
  each conv's adder tree and control. If one does not fit, the FIFOs can go back to 2 deep (+7 %
  time, a few thousand LUTs less).
- **Block RAM** is the next to watch on large (~115 of 140): the weights are stored twice (the
  ROM and the copy each conv reads), and the skip FIFO is 2 048 deep. Generated weight memories
  (once) or a 1 024-deep skip FIFO would free ~35 and ~15.
- **Speed**: Winograd would need 2.3x fewer multiplies, but more LUTs, which this chip has least of;
  not tried here.

On the ZedBoard (board `zedboard`, the same chip, the OPU system's PetaLinux) the build packs
`K_opu.tar.gz` with the generic `classify` program (`software/opu/`):
`classify --input cube.npy --labels labels.npy --output labels.bin` (docs/opu.md).

## The uint8 kernels (`sp_unet_SIZE_opt_u8`)

The direct kernels with every activation in uint8 instead of int16, so that every 3x3 conv takes
two multiplies per DSP48E2 (`dsp_pack.hpp`), not only convsp1. The same chain, the same FIFO
depths and storage (each FIFO and line buffer half as wide), the skip FIFO 2 048 deep in
UltraRAM. Bit for bit `classify_fixed(..., fracs=act8_fracs(SIZE), act_max=U8_MAX)` in
`tools/specpw_unet_model.py`, the same as the plain C++ loops of
`tb/sp_unet_small_opt/specpw_unet_fixed_golden.hpp` with each layer's fraction bits
(`tests/test_specpw_unet.py`). The design: `src/models/SpecPW-UNet/Small/sp_unet_small_opt_u8/`
(`sp_unet_opt_u8_common.hpp`, shared), each size's table in its `.hpp`. Why uint8 costs so
little accuracy: `docs/experiments/specpw_unet_8bit_activations.md`.

| | `sp_unet_SIZE_opt` | `sp_unet_SIZE_opt_u8` |
|---|---|---|
| Activations | int16, 10 fraction bits in every layer | **uint8 (0 .. 255), each layer its own fraction bits**, fixed for every image |
| 3x3 convs | `conv3x3_tiled`, one multiply per DSP: 9 x CHP_IN x CHP_OUT DSPs | `conv3x3_tiled` with `PACKED`: output channels 2j and 2j + 1 share each activation, **9 x CHP_IN x CHP_OUT / 2 DSPs**; a pair's 9 x CHP_IN products in groups of 4 (the last shorter), each group's sum split in two |
| convsp1 | `pointwise_packed`, int16 out | the same, `activation::relu8`: uint8 out |
| convsp2/3, final | `conv1x1`, int16 in | `conv1x1`, uint8 in (and out, but final's sums) |
| final's rounding | 17 fraction bits to 16 (SHIFT 1) | 12 to 16: **SHIFT -4**, a shift left, exact (`round_shift`) |

**The fraction bits.** Layer L's activation a means a x 2^-F(L). F(L) is the largest that fits
the layer's largest float activation (int8 weights) on the calibration capture (saldanha,
p100) in 255; up2.1 and the skip (double1.block.3) share one, for the concat. They are constants,
the same for every image, generated once (`python tools/specpw_unet_act8.py --write`) into
`src/models/SpecPW-UNet/specpw_unet_act8_fracs.hpp` (in git, so a build needs no capture; a test
checks it is current when the capture is there). F is 4 to 8 (ranges 0 .. 15.9 down to
0 .. 0.996). A new image whose activations go past a layer's range saturates at 255:
`python tools/specpw_unet_act8.py --check` measures that on every capture (below).

**Tables** (DSPs per packed conv: CHP_OUT / 2 x CHP_IN x 9; cycles a patch (H x W + W + 1) x IN/CHP_IN x OUT/CHP_OUT;
at equal DSPs, CHP_IN with 9 x CHP_IN a multiple of 4, so the groups come out whole):

| Layer (CHP_IN x CHP_OUT) | small | medium | large |
|---|---|---|---|
| convsp1 (P1) | 4 096 (32) | 14 336 (8) | 14 336 (8) |
| double1 a / b | 6 342 (12×2) / 6 342 (12×2) | 16 912 (3×6) / 16 912 (6×6) | 33 824 (8×2) / 33 824 (16×2) |
| double2 a / b | **6 552** (6×2) / **6 552** (12×2) | **17 472** (3×6) / **17 472** (6×6) | **34 944** (8×2) / **34 944** (16×2) |
| up1 | **6 552** (12×2) | **17 472** (6×6) | **34 944** (16×2) |
| double3 a / b | **6 552** (6×2) / **6 552** (3×2) | **17 472** (3×6) / 13 104 (6×2) | **34 944** (8×2) / **34 944** (4×2) |
| up2 | 6 342 (12×2) | 16 912 (6×6) | 33 824 (16×2) |
| double4 a / b | 6 342 (8×4) / 4 228 (8×2) | 16 912 (6×6) / 12 684 (6×2) | 33 824 (16×2) / 33 824 (4×2) |
| **T (convs)** | **6 552** | **17 472** | **34 944** |
| DSPs (convs + convsp1 + convsp2/3) | 891 + 384 + 72 = **1 347** | 1 161 + 96 + 40 = **1 297** | 1 008 + 128 + 48 = **1 184** |
| **predicted**, 666 x T at 250 MHz | **~17.9 ms** (DDR: ~6 700 cycles a patch) | **46.5 ms** | **93.1 ms** |
| measured today (`_opt`, 250 MHz) | 26.23 ms | 93.12 ms | 186.22 ms |
| **measured** (`_opt_u8`, 250 MHz, five images, 2026-11-09) | **19.31 ms** (7 258 cycles a patch) | **46.56 ms** (17 503) | **93.08 ms** (34 993) |

- **medium, large:** the same DSPs as `_opt` at half the cycles: about 2x. Large is `_opt`'s
  table with CHP_OUT 1 → 2; its next faster table (33 824) would need 1 652 DSPs.
- **small is DDR-bound:** 245 760 bytes a patch at the ~9.2 GB/s the four ports get
  (justounetsimple_opt, measured) is ~26.7 us, ~6 700 cycles at 250 MHz; the convs are sized just
  under that (6 552) and convsp1 at 32 bands (4 096). So ~1.47x, not 2x.
- **Weight memories** are wider: a packed weight is 27 bits for two (16 unpacked), so a step's
  word is ~1.7x wider. Estimated (not from a report): large ~176 BRAM36 (today ~52), small and
  medium ~24 k and ~31 k LUTs as LUTRAM (today ~10 k and ~5 k + 60 BRAM36). Within the ZU7EV
  (312 BRAM36, 230 k LUTs); to check in the csynth/route reports.
- **Measured (2026-11-09, `benchmark.ipynb`, five images):** medium and large within 0.18 % and 0.14 %
  of T, exactly 2.00x `_opt`. Small 7 258 cycles a patch, 8 % over the ~6 700 predicted: DDR-bound as
  predicted, but its four ports got 8.5 GB/s (245 760 bytes ÷ 29.0 us), not the 9.2 assumed (that was
  the read-ahead reader's; `read_patch_rows` gets less). `justounetsimple_opt_tiled`, with the
  same reads, takes the same 7 259. So 1.36x, not 1.47x. Accuracy 0.02-0.03 points under `_opt`
  (93.68 / 93.78 / 93.87 %).
- The predictions were the performance model above, made before the build. On the build, check: the
  DSP count (convs as the table: 891 / 1 161 / 1 008, and the Bind Op Report's `mul` on DSPs,
  one per packed product), Final II = 1 on every conv, and the cycles a patch with cosim.

**Testbench.** `tb/sp_unet_SIZE_opt_u8/` with the shared `sp_unet_opt_check.hpp`
(`check_kernel_u8`): every output bit for bit against the plain-loop uint8 reference, on z-scores
-4 .. 4 (which saturate ~1 500 activations, so the clipping at 255 is checked too), and again on
-1 .. 1, where none saturate, with every score within 0.25 of the float golden kernel (worst
0.19 / 0.15 / 0.12). The packed conv on its own, with the worst-case weights (-128, 127) that
the networks never come near: `tests/test_conv3x3_packed.py`. Mutation-tested: swapping a pair's
channels, groups of 8, the borrow in the split, the padding, one layer's input fraction bits,
the final left shift, saturating at 127 and dropping the last short group each fail.

**Accuracy** (the bit-exact models, whole captures against their labels, measured 2026-11-06 with
`python tools/specpw_unet_act8.py --check`; the int16 column is what the `_opt` boards measured).
The run stopped (the laptop ran out of memory) after these rows; maputo, saldanha, trondheim
and lakeAlexandria/large are still to do:

| Capture | Size | int16 | uint8 | difference | same class as int16 | saturated |
|---|---|---|---|---|---|---|
| aegantsea1 | small | 97.48 % | 97.48 % | +0.00 pp | 99.92 % | 0.0000 % |
| aegantsea1 | medium | 97.32 % | 97.30 % | -0.02 pp | 99.91 % | 0.0000 % |
| aegantsea1 | large | 97.55 % | 97.54 % | -0.01 pp | 99.93 % | 0.0000 % |
| hawkebay | small | 95.93 % | 95.92 % | -0.01 pp | 99.85 % | 0.0000 % |
| hawkebay | medium | 96.02 % | 96.01 % | -0.01 pp | 99.86 % | 0.0000 % |
| hawkebay | large | 96.23 % | 96.21 % | -0.02 pp | 99.87 % | 0.0000 % |
| lakeAlexandria | small | 95.45 % | 95.44 % | -0.00 pp | 99.90 % | 0.0000 % |
| lakeAlexandria | medium | 96.12 % | 96.11 % | -0.01 pp | 99.89 % | 0.0000 % |

## The uint8 Zynq-7000 kernels (`sp_unet_small_opt_u8_zynq7020`, `sp_unet_SIZE_opt_u8_zynq7030`)

The Zynq-7020 kernel's chain with the `_u8` kernels' arithmetic: every activation uint8 with each
layer's fixed fraction bits, so every 3x3 conv takes two multiplies per DSP48E1. Bit for bit the
`_u8` kernels (`classify_fixed(..., fracs=act8_fracs(SIZE), act_max=U8_MAX)`), checked by the same
testbench (`check_kernel_u8`) and, on a real crop, by `tests/test_specpw_unet.py`. Small on the 7020;
small, medium and large on the 7030 (400 DSPs, 79 k LUTs, 265 BRAM36), the place for the larger
sizes on a Zynq-7000. Medium and large are not made for the 7020: its LUTs, not its DSPs, stopped
their int16 kernels (above), and packing does not shrink the conv engines' fixed cost.

| | `sp_unet_small_opt_zynq7020` | `_u8_zynq7020` / `_u8_zynq7030` |
|---|---|---|
| Activations | int16, 10 fraction bits | uint8, each layer its own (`specpw_unet_act8_fracs.hpp`) |
| 3x3 convs | `conv3x3_tiled_ram`, TAPS_PER_STEP x CHP_IN x CHP_OUT multipliers | `conv3x3_tiled_ram` with `PACKED`: output channels 2j and 2j + 1 share each tap, **TAPS_PER_STEP x CHP_IN x CHP_OUT / 2 DSPs** |
| A DSP's group | — | **one product**: on the DSP48E1 the low channel has 16 bits, and one uint8 x int8 product (up to 32 640) fills them, so each product is split into its two channels on its own (`pack_group<16, 255>` = 1; the ZCU104's DSP48E2 adds 4) |
| convsp1 | `pointwise_packed`, int16 out | the same, `activation::relu8` |
| convsp2/3, final | `conv1x1`, a few DSPs | the same on uint8; the smallest (7020 convsp3 and final, 7030 small's too) as LUT multipliers, 8 x 8 bits |
| Weight memories | 8 bits a multiplier | 25 bits a DSP (two weights packed at load, `DSP_PACK_SHIFT` 16) |
| Read ports | 1 x 64 bit | 1; 2 on the 7030 small (HP0, HP1; the writer on HP2) |

**Tables** (cycles a patch (H x W + W + 2) x 9/TAPS_PER_STEP x IN/CHP_IN x OUT/CHP_OUT; DSPs TAPS_PER_STEP x CHP_IN x CHP_OUT / 2; at equal
DSPs the fewest output lanes, since each needs a rounding unit):

| Layer (CHP_IN x CHP_OUT x TAPS_PER_STEP) | small, 7020 | small, 7030 | medium, 7030 | large, 7030 |
|---|---|---|---|---|
| convsp1 (bands a chunk, passes) | 36 864 (20, 6) | 21 504 (16, 3) | 73 728 (20, 12) | 114 688 (16, 16) |
| double1 a / b | 38 088 (6x2x3) / 38 088 (6x2x3) | 19 044 (12x2x3) / 19 044 (12x2x3) | 76 176 (6x2x3) / 76 176 (12x2x3) | **152 352** (16x2x1) / **152 352** (32x2x1) |
| double2 a / b | **39 456** (3x2x3) / **39 456** (6x2x3) | **22 194** (4x8x1) / **22 194** (8x8x1) | **78 912** (6x2x3) / **78 912** (12x2x3) | 105 216 (8x2x3) / 105 216 (16x2x3) |
| up1 | **39 456** (6x2x3) | **22 194** (8x8x1) | **78 912** (12x2x3) | 105 216 (16x2x3) |
| double3 a / b | **39 456** (3x2x3) / 29 592 (2x2x3) | **22 194** (8x4x1) / **22 194** (4x4x1) | **78 912** (6x2x3) / **78 912** (3x2x3) | 105 216 (8x2x3) / 105 216 (4x2x3) |
| up2 | 38 088 (6x2x3) | 19 044 (12x2x3) | 76 176 (12x2x3) | **152 352** (32x2x1) |
| double4 a / b | 38 088 (8x2x3) / 38 088 (8x2x1) | 19 044 (8x4x3) / 19 044 (8x4x1) | 76 176 (12x2x3) / 76 176 (3x2x3) | **152 352** (32x2x1) / **152 352** (8x2x1) |
| **T** | **39 456** | **22 194** | **78 912** | **152 352** |
| DSPs (convs + convsp1 + convsp2/3, final + z-score) | 146 + 40 + 8 + 4 = **198** | 276 + 64 + 16 + 8 = **364** | 252 + 20 + 11 + 4 = **287** | 276 + 16 + 7 + 4 = **303** |
| Weight memories (rough, BRAM36) | ~58 (int16 table: ~21) | ~101 | ~94 | ~102 |
| **predicted**, 666 x T | **~345 ms** at 76.189 MHz | **~148 ms** at 100 MHz | **~526 ms** | **~1.01 s** |
| today | 665.7 ms (int16, measured) | — | — | — |

- **7020 small:** the int16 kernel's 164 conv DSPs gave T = 76 176; packed, 146 give 39 456 (1.9x).
  The stem had to follow: convsp1 40 DSPs (20 bands x 2 pairs a pass, 6 passes), convsp2 8. 198
  designed; the int16 kernel routed 10 over its table (the z-score's 4 multipliers, 16 x 32 bits,
  take 8), so ~208 of 220 expected. The read port's 30 720 cycles a patch stay below T.
- **7030 small:** two read ports (15 360 cycles a patch); 364 DSPs designed, ~380 expected routed
  (the z-score's 8 take 16). The next faster table (19 728) needs 403.
- **7030 medium:** 287 DSPs; the next faster table (76 176, 3.5 % faster) needs 326, not worth its LUTs.
- **7030 large:** kept to 303 DSPs. The next table, 105 216 cycles a patch (~701 ms, 1.45x
  faster), needs 373: within the DSPs, but large's int16 7020 kernel was estimated at ~69 k LUTs
  with 168 conv multipliers, and packed it has 552 products a cycle to add up. Build this one
  first; if the route leaves LUTs, the faster table is only its `.hpp`'s ten lines.
- **Block RAM** is wider per DSP than in the int16 kernels (25 bits a packed pair, not 8 a weight),
  so the weight memories are ~3x; the row memories and the skip FIFO are half as wide. Within
  140 / 265 BRAM36 by this estimate; to check in the reports.
- **On the build, check:** the DSP count (convs as the tables: 146 / 276 / 252 / 276, the Bind Op
  Report's `mul` on DSPs, one per packed product), Final II = 1 on every conv, LUTs (large first),
  and the cycles a patch with cosim (`scripts/hls.sh K B cosim`): the packed
  split is new RTL on the DSP48E1, and csim passing does not prove it.

**Testbench.** `tb/sp_unet_SIZE_opt_u8_zynq70X0/` with the shared `check_kernel_u8`: bit for bit
on z-scores -4 .. 4 (with saturation) and -1 .. 1, scores within 0.25 of float (worst 0.19 / 0.15 /
0.12, as the `_u8` kernels). The packed `conv3x3_tiled_ram` on its own, with the worst-case
weights: `tests/test_conv3x3_packed.py` (a group of two uint8 products fails there).
Mutation-tested on the 7020 small and 7030 large kernels: swapping a pair's channels, swapping
the packed weights at load, groups of 2, dropping the borrow in the split, dropping a product,
the activation read as int8, a tap's weight from the wrong row, the wrong row memory, the next
lane's weight: each fails.

## Integer formats (the bit-exact model)

| Value | Format |
|---|---|
| input | z-score × 2^5, int8, saturated at ±127 (justounetsimple_opt's integer z-score) |
| weights, biases | int8, a power-of-two scale per tensor |
| sums | exact; at most 2^23.7 on the aegean pixels, so int32 holds them |
| activations | int16 with 10 fraction bits (up to 32.0), ReLU, rounded half up, saturated; the largest on the aegean pixels is 9.1. The `_u8` kernels: uint8, each layer its own fraction bits (4-8), saturated at 255 |
| scores | int32 with 16 fraction bits |

Fixed point gives the same class as the int8-weight float model on 99.85 / 99.85 / 99.94 % of
the aegean pixels (small / medium / large).

## Utilization

<!-- utilization.py: sp_unet_small sp_unet_medium sp_unet_large -->
Routed, kernel alone (without the interconnects); by process in
[utilization.md](utilization.md). Written by `python tools/utilization.py`.

| Kernel | Board | LUTs | FFs | BRAM36 | URAM | DSPs |
|---|---|---|---|---|---|---|
| `sp_unet_small` | ZCU104 | 16 617 (7.2 %) | 23 692 (5.1 %) | 32 (10.3 %) | 88 (91.7 %) | 129 (7.5 %) |
| `sp_unet_small_opt` | ZCU104 | 76 415 (33.2 %) | 98 967 (21.5 %) | 34 (10.9 %) | 3 (3.1 %) | 1 550 (89.7 %) |
| `sp_unet_small_opt_u8` | ZCU104 | 98 303 (42.7 %) | 73 440 (15.9 %) | 42 (13.5 %) | 2 (2.1 %) | 1 387 (80.3 %) |
| `sp_unet_small_opt_u8_zynq7020` | Zynq-7020 | 39 422 (74.1 %) | 36 188 (34.0 %) | 72 (51.4 %) | – | 207 (94.1 %) |
| `sp_unet_small_opt_u8_zynq7030` | Zynq-7030 | 48 570 (61.8 %) | 47 957 (30.5 %) | 93.5 (35.3 %) | – | 374 (93.5 %) |
| `sp_unet_small_opt_zynq7020` | Zynq-7020 | 41 819 (78.6 %) | 45 350 (42.6 %) | 82.5 (58.9 %) | – | 199 (90.5 %) |
| `sp_unet_medium` | ZCU104 | 18 270 (7.9 %) | 24 413 (5.3 %) | 153 (49.0 %) | 96 (100.0 %) | 129 (7.5 %) |
| `sp_unet_medium_opt` | ZCU104 | 93 034 (40.4 %) | 129 403 (28.1 %) | 89 (28.5 %) | 6 (6.2 %) | 1 372 (79.4 %) |
| `sp_unet_medium_opt_u8` | ZCU104 | 127 411 (55.3 %) | 95 444 (20.7 %) | 34 (10.9 %) | 3 (3.1 %) | 1 310 (75.8 %) |
| `sp_unet_medium_opt_u8_zynq7030` | Zynq-7030 | 47 133 (60.0 %) | 50 943 (32.4 %) | 123.5 (46.6 %) | – | 291 (72.8 %) |
| `sp_unet_large` | ZCU104 | 20 548 (8.9 %) | 28 967 (6.3 %) | 264.5 (84.8 %) | 96 (100.0 %) | 169 (9.8 %) |
| `sp_unet_large_opt` | ZCU104 | 109 789 (47.7 %) | 149 914 (32.5 %) | 85 (27.2 %) | 8 (8.3 %) | 1 273 (73.7 %) |
| `sp_unet_large_opt_u8` | ZCU104 | 118 755 (51.5 %) | 103 467 (22.5 %) | 132.5 (42.5 %) | 4 (4.2 %) | 1 213 (70.2 %) |
| `sp_unet_large_opt_u8_zynq7030` | Zynq-7030 | 50 432 (64.2 %) | 57 730 (36.7 %) | 116.5 (44.0 %) | – | 303 (75.8 %) |
<!-- /utilization.py -->

## Changes

- 2026-10-26: golden modules (spectral stem, conv block, up block, concat for the skip),
  the float golden model, the golden kernels for the three sizes, their testbench and
  notebook, and the bit-exact integer model (numpy and C++).
- 2026-10-26: optimized kernels `sp_unet_small_opt`, `sp_unet_medium_opt`, `sp_unet_large_opt` (ZCU104):
  integer Winograd F(2x2, 3x3) (`wino_conv3x3`) and UpBlocks from the low-res maps
  (`wino_up_conv3x3`), maps in 2x2-block order (`pool_blocks`, `blocks_to_rows`, `concat_blocks`),
  `pixel_buffer` in block order, packed convsp1 (`pointwise_wide`), skip FIFO in UltraRAM; layers
  sized for T = 4 096 / 9 216 / 16 384 cycles a patch (predicted 14.5 / 32.7 / 58.2 ms for 665
  patches); `specpw_unet_model.py fixed`; their notebook.
- 2026-10-26: DSPs kept at 1 200-1 500 for the clock: small 1 506 → 1 474 (z-score in LUTs), medium
  1 632 → 1 368 (T 9 216 → 12 288, 32.7 → 43.6 ms, no Winograd multiplier in LUTs), large 1 568 →
  1 440 (double1a in LUTs, same T).
- 2026-10-26: direct kernels `sp_unet_SIZE_opt` (no Winograd): `conv3x3_grouped` (PI x PO a
  cycle), `relu_act`, `relu_pool_skip`, `concat_pixels`, justounetsimple_opt's `relu_pool_up` and
  `relu_up`; raster order; T = 9 828 / 34 944 / 69 888 cycles a patch, 1 380 / 1 257 / 1 136 DSPs
  (predicted 34.9 / 124 / 248 ms). The shared checks, channel counts and fraction bits moved to
  `sp_unet_opt_common.hpp`.
- 2026-10-27: `sp_unet_small_opt` on the board: 41 ms for a whole capture, FPGA alone, at
  187.5 MHz, against 34.9 ms predicted (≈ 11 560 cycles a patch against 9 828). A cycle simulation
  puts only ~3 % of it on `relu_pool_up`'s and `relu_up`'s take-then-give; with ideal memory the chain
  runs at 9 841, so the rest is not in its model of the chain.
- 2026-10-27: rebuilt with `cube_words` 512 deep and at 214 MHz: again exactly 11 503 cycles a patch (35.7 ms).
  The same count at another clock means the limit is in the kernel's logic, not DDR (DDR-bound, the
  faster clock would have needed more cycles a patch). `cube_words` back to 64.
- 2026-10-27: csynth: interval 6 545 040 cycles for 665 patches (9 842 a patch, the 16 x 16 convs; every
  other process below), clock estimate 3.65 ns, LUT 189 k (82 %), DSP 1 380, BRAM18 102, URAM 3. Cosim:
  RTL bit-exact (8 000 outputs), cycles register 52 558 for the testbench's 4 patches, against 49 062 in
  a cycle simulation of the chain with its weight loads: ~875 cycles a patch of stalls the simulation
  does not have, even with cosim's fast memory. Next: `--dataflow-profile` to see which process waits.
- 2026-10-27: the cause found: equal-rate processes freezing each other. An HLS pipeline freezes all
  its stages when one read or write must wait; the convs run at the same rate with no time to spare,
  so with 2-deep FIFOs one conv's short wait froze the next and neither caught up. A cycle model with
  these pipeline stalls (reads at issue, writes at the depth from hls.log, the loops' exits) gives
  11 472 cycles a patch, against 11 503 measured. Every FIFO between the processes now 16 deep, in
  SRL: the model gives 9 839 (the convs' own 9 828 + loop exits); predicted ~35 ms at 187.5 MHz,
  ~30.6 ms at 214 MHz. convsp2/convsp3 moved to DSPs (`STEM_DSP`) for the LUTs the FIFOs take (they
  were ~25 k of the 189 k): DSPs 1 452 / 1 297 / 1 184 (small / medium / large).
- 2026-10-27: measured with the 16-deep FIFOs: 9 856 cycles a patch, 30.6 ms at 214 MHz (model 9 839).
  The fix is described under "Equal-rate processes need deep FIFOs between them".
- 2026-10-27: `sp_unet_large_opt` never finished routing: Vivado stayed in Phase 5.2/5.3 (global
  iterations), estimated congestion level 6 (5 and up reduce routability). `conv3x3_grouped` kept its
  weights in one memory per (PO, PI, tap): 1 008 memories up to 256 deep on large. Now one wide memory a
  layer, a step's PO x PI x 9 weights a word, block RAM when deeper than 64 steps (~52 BRAM36 on large,
  ~60 on medium, none on small), LUTRAM otherwise; the same reads, so the same speed. Bit-exact on the
  three sizes; not yet routed.
- 2026-10-28: `sp_unet_medium_opt` and `sp_unet_large_opt` on the board at 214 MHz: at the
  predicted ~109 ms and ~218 ms. Predicted and measured times, and how the predictions are made, in
  "Predicted and measured times".
- 2026-10-28: Zynq-7020 kernels `sp_unet_SIZE_opt_zynq7020`: one 64-bit read port, convs with a
  row of the window a step (`conv3x3_grouped`'s `KR`) and their ReLU inside (`RELU_SHIFT`), convsp1
  packed for the DSP48E1 in passes (`pointwise_packed`'s `OPASS`, `zynq7020/pointwise_wide.hpp`), FIFOs
  16 deep in LUTRAM, the skip in block RAM; 197 / 197 / 192 DSPs, T = 76 104 / 228 312 / 419 328
  cycles a patch (predicted 649 ms / 1.95 s / 3.58 s at 78.1 MHz). `sp_unet_opt_common.hpp` no longer
  includes the ZCU104 header (each kernel's .cpp includes its own first).
- 2026-10-28: first 7020 build (small, `--board zedboard`): HLS and Vivado synthesis pass, placement
  refused: 66 239 LUTs as logic needed, 53 200 on the chip (124 %). To cut. OPU program for the
  ZedBoard: the generic `classify.c` (`software/opu/sp_unet_SIZE_opt_zynq7020/include.txt`).
- 2026-10-28: 7020 LUT cuts after the first build: convs round PO lanes as each output group finishes
  and every conv sends activations (double1b/2b/3b too: `relu_pool_skip` / `relu_pool_up` / `relu_up`
  take activations, SHIFT 0, `relu_in`); `pointwise` takes PI inputs a step (convsp2/3 and final on 1-4
  DSPs instead of up to 32 LUT multipliers); `pointwise_packed` rounds a pass's pairs at a time; z-score
  on DSPs on small and large. DSPs 196 / 201 / 184, the same T. Bit-exact; the other kernels unchanged.
- 2026-10-28: csynth of the cut small 7020 kernel: HLS's LUT estimate 121 293 -> 93 231 (-23 %); the first
  build's real count was 66 239 for HLS's 121 293, so ~51 000 of 53 200 expected (~96 %). DSP 201 (5 more
  than the table: HLS put something else on DSPs), FF 92 496 estimated (87 %), BRAM18 116 / 280; interval
  76 119 cycles a patch, as predicted; clock estimate 9.93 ns (~100 MHz) against the 12.8 ns target.
- 2026-10-28: 7020 convs keep their 3x3 window in three row memories (`conv3x3_lines`: a step reads one
  column of the window at one address; one tap or a column a step, `KT`): the window registers would
  have taken 45 k / 60 k of the 106 k flip-flops on medium / large. New tables: DSPs 195 / 200 / 184,
  T = 76 176 / 228 528 / 420 864 cycles a patch (the window trails by W + 2). Bit-exact; 9 injected
  bugs caught. The small build running when this was made is of the earlier engine (`conv3x3_grouped`).
- 2026-10-28: second small 7020 build (the LUT cuts, still `conv3x3_grouped`): past the LUT check, but
  placement failed: 7 816 slices needed, 6 321 free of 13 300 (LUTs ~96 %, flip-flops ~87 %, too many
  to pack into slices together). The row-memory engine (`conv3x3_lines`) removes the window registers,
  ~23.6 k of small's flip-flops, and the multiplexers on them: to be built.
- 2026-10-28: first csynth with `conv3x3_lines`: Vitis HLS 2025.2 crashed (segfault) generating the RTL of
  a 24 -> 24 conv; the conv before it had a 36-cycle signed divider in its loop, from turning the step
  into a tap row and column with / 3 and % 3. Now counters (the tap's column and row, the weight
  address), and nested loops for the weight load: no dividers. Bit-exact; the counters' bugs caught.
- 2026-10-28: the HLS crash again, in the same 24 -> 24 conv, without the divider. The row memories were
  arrays of a struct declared inside the function template, packed with AGGREGATE; now plain arrays
  (`act_t rows[3][PI][W * IN/PI]`, a small memory per row and lane), as the synthesized kernels use.
  Bit-exact.
- 2026-10-28: csynth of small with `conv3x3_lines`: interval 76 193 cycles a patch, FF 67 602 estimated
  (63 %, was 92 496), but LUT 95 489 estimated (~52 k real at the earlier ratio, ~98 %) and BRAM18 172.
  To be sure it places: the FIFOs between the processes 2 deep instead of 16 (s_pool1 16, s_pool2 32,
  s_dec3 64 for their bursts): a few thousand LUTs, ~7 % more time (small ~694 ms predicted).
- 2026-10-28: `sp_unet_small_opt_zynq7020` built and ran on the ZedBoard: 665 ms for a whole capture
  at 78.1 MHz, ≈ 78 100 cycles a patch: 2.6 % over the convs' 76 176, not the 7 % the cycle model gave the
  2-deep FIFOs (predicted ~694 ms). Its design: `conv3x3_lines` (the window in row memories), the ReLU in
  every conv, convsp2/3 and final on a few DSPs, 2-deep FIFOs between the processes.
- 2026-10-28: csynth of medium and large (7020): LUT 107 943 / 124 987 estimated (~59 k / ~69 k real of
  53 200), BRAM18 257 / 362 of 280. The row memories, split into a memory per channel lane to get past the
  HLS crash, were 3 x PI small memories a conv (168 on large), a block RAM or a few LUTs each: now one
  memory per row again, with ARRAY_RESHAPE on the lanes (plain arrays, no struct). Skip FIFO 1 024 deep on
  medium and large (a patch, the most it holds; `cfg::SKIP_DEPTH`), 2 048 on small. Bit-exact.
- 2026-10-28: the reshape undone: HLS made each lane's write to the reshaped word its own cycle, and the
  intervals went from 151 982 571 / 279 885 962 to 1 975 644 694 / 1 399 385 553 cycles (medium / large);
  medium's BRAM18 rose to 407. Back to a memory per (row, lane); the 1 024-deep skip FIFOs stay.
- 2026-10-28: decided: the 7020 runs small only; medium and large stay on the ZCU104 (their 7020 kernels
  do not fit: ~59 k / ~69 k LUTs of 53.2 k; see "Medium and large do not fit the 7020").
- 2026-10-29: `sp_unet_medium_opt_zynq7020` and `sp_unet_large_opt_zynq7020` removed (they do
  not fit; in git before this date). The z-score constants come from `src/optimized/zscore_int8.hpp`
  (`python tools/preprocessing.py`), the same values as justounetsimple_prep.hpp before.
- 2026-10-29: the board notebooks are now two for every model, `software/pynq/shared/classify.ipynb`
  (optimized) and `classify_golden.ipynb`, one image folder for every model. They, and the ZedBoard's
  classify, check the classes against the image's labels only (labels.npy is required); no PC answers.
- 2026-10-30: the ZedBoard's PLL makes 76.189 MHz, not 78.1 (`load.sh` prints it; seen on zb05). If the
  2026-10-28 run had that clock, its 665 ms is ≈ 76 100 cycles a patch: the convs' own 76 176, nothing
  lost to the 2-deep FIFOs. In `speed_zedboard.md`.
- 2026-10-30: `sp_unet_large_opt` on the ZCU104 at 214 MHz: 70 004 cycles a patch (69 900
  predicted), 217.25 ms, wall clock 218.4 ms; 97.55 % against the labels, IoU cloud / land / sea
  0.945 / 0.923 / 0.973. In `speed_zcu104.md`.
- 2026-10-30: `sp_unet_small_opt` and `sp_unet_medium_opt` run again at 214 MHz: 9 858 /
  35 006 cycles a patch, 30.59 / 108.64 ms, wall clock 32.1 / 109.8 ms; 97.48 / 97.32 % against the
  labels. In `speed_zcu104.md`.
- 2026-10-31: golden `sp_unet_large` on the ZCU104: 2 164.5 s on the FPGA (3 254.9 ms a patch, one patch a
  start), 2 172.4 s wall clock; 97.55 % against the labels, IoU 0.945 / 0.923 / 0.973, the same as
  `sp_unet_large_opt`'s, which is ~10 000× faster (217.25 ms). In `speed_zcu104.md`.
- 2026-10-31: golden `sp_unet_medium` on the ZCU104: 1 239.3 s on the FPGA (1 863.6 ms a patch), 1 247.3 s
  wall clock; 97.33 % against the labels, IoU 0.939 / 0.919 / 0.970 (`sp_unet_medium_opt`: 97.32 %,
  ~11 400× faster at 108.64 ms). In `speed_zcu104.md`.
- 2026-10-31: golden `sp_unet_small` on the ZCU104: 416.5 s on the FPGA (626.4 ms a patch), 424.5 s wall
  clock; 97.48 % against the labels, IoU 0.944 / 0.914 / 0.976, the same as `sp_unet_small_opt`'s,
  which is ~13 600× faster (30.59 ms). In `speed_zcu104.md`.
- 2026-10-31: `sp_unet_small_opt_zynq7020` again on zb05, 76.189 MHz (`load.sh`): 665.7 ms, 76 270
  cycles a patch (the convs' 76 176, +0.13 %: the 2-deep FIFOs lose next to nothing), wall clock
  3.622 s; 97.48 % against the labels, IoU 0.944 / 0.914 / 0.976, the same as the ZCU104 kernel's.
  In `speed_zedboard.md`.
- 2026-10-31: the DATAFLOW chain moved from the shared `*_dataflow.hpp` into each kernel's `.cpp`,
  after its INTERFACE pragmas, as in justounetsimple_opt. The same code: every kernel bit-exact in
  `main.py native`; csynth not yet rerun.
- 2026-10-31: the Winograd kernels `sp_unet_SIZE_opt` removed (only small worked; not to be used), with
  `wino_conv3x3`, `pool_blocks`, `blocks_to_rows`, `concat_blocks` and the block-order options of
  `pixel_buffer` and `pointwise`. `sp_unet_opt.hpp`, `sp_unet_opt_common.hpp` and the testbench check
  moved to `sp_unet_small_opt/`. The direct kernels bit-exact in `main.py native`.
- 2026-11-01: `sp_unet_large_opt` on the ZCU104 at 250 MHz, one start: 186.22 ms by the kernel's
  count (70 007 cycles a patch, 280.0 us), host timer 186.45 ms, wall clock 187.33 ms; 97.55 %, IoU
  0.945 / 0.923 / 0.973, as at 214 MHz. Logic-bound: the same cycles, 186.2 ms as predicted.
- 2026-11-01: `sp_unet_medium_opt` at 250 MHz, one start: 93.12 ms by the kernel's count (35 006
  cycles a patch, 140.0 us), host timer 93.37 ms, wall clock 94.22 ms; 97.32 %, IoU 0.939 / 0.919 /
  0.970, as at 214 MHz. The same cycles, 93.1 ms as predicted.
- 2026-11-01: `sp_unet_small_opt` at 250 MHz, one start: 26.23 ms by the kernel's count (9 859
  cycles a patch, 39.4 us), host timer 26.44 ms, wall clock 27.28 ms; 97.48 %, IoU 0.944 / 0.914 /
  0.976, as at 214 MHz. The same cycles, 26.2 ms as predicted: all three sizes logic-bound.
- 2026-11-02: routed utilization of every kernel in "Utilization" (from `tools/utilization.py`; by
  process in `utilization.md`). The direct kernels take more DSPs than their tables count: 1 549 / 1 372 /
  1 277 against 1 452 / 1 297 / 1 184, nearly all in the convs (small: `conv3x3_grouped` 1 274 against
  1 188). `sp_unet_small_opt_zynq7020` 205 against 195 (the convs 170 of 164, the z-score's 8 in
  `pixel_buffer`), 39.1 k LUTs (73.6 %) and 69 BRAM36. The golden kernels fill the UltraRAM (88 / 96 /
  96 of 96); large takes 262.5 of the 312 BRAM36.
- 2026-11-03: shared modules merged (the answers bit for bit the same): `conv3x3_serial` is now
  `conv3x3_grouped` with one output channel a cycle; the line-buffer and window shift is one helper
  (`window3x3.hpp`); `conv3x3_wide` / `pointwise_wide` and the board copies of `patch_buffer` gave way
  to each chip's `chip.hpp` (DSP packing, UltraRAM), passed to `conv3x3_packed_layer`,
  `pointwise_packed` and `patch_buffer`. The csynth DSP counts and II should not change: not yet built.
- 2026-11-03: modules renamed for what they are (the answers bit for bit the same):
  `conv3x3_grouped` -> `conv3x3_tiled`, `conv3x3_lines` -> `conv3x3_tiled_ram`, `conv3x3_packed_layer` ->
  `conv3x3_2mul`, `conv3x3_narrow` -> `conv3x3_all_in` (its `STEPS` now `OUT_PER_CYCLE`), `pointwise` ->
  `conv1x1`, `conv1d_engine` / `conv1d_stream` -> `conv1d_map` /
  `conv1d_positions`, `dense_scores` / `dense_stream` -> `dense_map` / `dense_positions`,
  `read_rows_ahead` -> `read_patch_rows`, `acc_t` / `wgt_t` -> `sum_t` / `weight_t`, and others;
  `RELU_SHIFT` is now `bool RELU, int ROUND_BITS`. `tools/utilization.py` maps the old names in older
  reports to the new ones.
- 2026-11-03: kernels moved to `src/models/`. The golden layers are one file, `src/golden/layers.hpp`
  (one template each for float and quantized weights); the golden kernels compute the same, not
  rebuilt yet.
- 2026-11-03: `src/optimized/*/chip.hpp` removed: each optimized kernel sets its chip's DSP packing (and
  UltraRAM) at the top of its `.cpp`, under "Chip variables for implementation". Same values.
- 2026-11-03: `conv3x3_tiled`, `conv3x3_tiled_ram` and `conv1x1` take `activation::relu` / `none` instead of
  `bool RELU` (one option for every conv, `fixed_point.hpp`). The same answers bit for bit; not rebuilt.
- 2026-11-03: the constants (the `sizes` table, chip variables) moved to each kernel's .hpp; those
  from the weights' fractions, `sp_unet_opt_common.hpp` and the layer macros stay in the .cpp. The same
  answers bit for bit.
- 2026-11-04: the FIFO depths moved from `#pragma HLS STREAM` into the stream types, `hls::stream<T, D>`
  (the same depths); arrays of streams (`cube_words`) keep the pragma. The same answers bit for bit; not
  rebuilt: check csynth's FIFO depths.
- 2026-11-04: every 3x3 conv ReLUs and rounds inside (`activation::relu`), also on the ZCU104, so the
  nine `relu_act` processes and their 32-bit FIFOs are gone; `relu_pool_skip` is now `max_pool_skip`,
  `relu_pool_up` is `max_pool` + `upsample`, `relu_up` is `upsample`. The `CONV_LAYER` /
  `TILED_RAM_LAYER` macros are written out at each conv. The same answers bit for bit; not built: check
  csynth's cycles a patch (T) and LUTs (fewer processes on the ZCU104, one more for the pool/upsample).
- 2026-11-04: `max_pool_skip` split in two: `duplicate` copies double1's output to the skip and to
  `max_pool`, the same module as after double2 (one process and one FIFO more, 16 deep on the ZCU104,
  2 on the 7020). The modules moved from `src/optimized/shared/` to `src/optimized/`. The same answers
  bit for bit; not built: check csynth's T and that the new FIFO does not stall double1.
- 2026-11-04: the kernels renamed: `sp_unet_SIZE_opt_direct` is now `sp_unet_SIZE_opt`, and
  `sp_unet_small_opt_direct_zynq7020` is `sp_unet_small_opt_zynq7020` (files, testbench folders, tools/models.py,
  the tests); the old Winograd version is gone, so "direct" told nothing apart. Builds go to `build/sp_unet_SIZE_opt/`.
- 2026-11-04: the two-multiplies-per-DSP code is in one place, `src/optimized/dsp_pack.hpp` (pack at load,
  the DSP multiply, the split), used by pointwise_packed (convsp1); the kernel sets only `DSP_PACK_SHIFT`, the
  group size follows from it (8 on the ZCU104, 2 on the 7020, as before). The same expressions, the same answers bit for bit;
  not built: check csynth's DSP count and the Bind Op Report.
- 2026-11-04: `conv1x1` takes which pixels it walks as a type, `patch_pixels<PATCH_SIZE, PATCH_SIZE, PIXELS>`,
  so the 1D networks use it too. The same hardware and answers; nothing to rebuild for it alone.
- 2026-11-04: `conv3x3_tiled_patch` is a perfect loop nest (pixels -> output groups -> input groups,
  pipelined at the bottom, HLS flattening it to one pipeline a patch) instead of one flat loop with a
  hand-written counter chain; the window centre's y and x come from p - W - 1 by shifts. Its unused
  `ROWS_PER_STEP` (always 3) is gone. The same answers bit for bit; **not built yet**: check csynth that
  the nest flattened at II = 1 and T stays 9 828 / 34 944 / 69 888 cycles a patch (the 7020 kernel uses
  `conv3x3_tiled_ram`, not changed).
- 2026-11-04: every kernel reads with `read_patch_rows` (a plain `m_axi` pointer, one burst a
  patch row that HLS infers), as `justounetsimple_opt` since 2026-11-03; `read_patch_rows` (the
  read-ahead `burst_maxi` reader) is kept but unused. Each row now waits for DDR's first word: on
  `justounetsimple_opt` that cost 17.87 → 20 ms. Not built: check hls.log for the inferred read
  bursts (no "could not be inferred") and compare the cycles a patch with the last run.
- 2026-11-06: the three ZCU104 kernels with `read_patch_rows` at 250 MHz on five other images
  (`benchmark.ipynb`, speed_zcu104.md "Five images"): 9 856 / 34 994 / 69 976 cycles a patch (small / medium / large), against 9 859 / 35 006 /
  70 007 before: the simple reader costs them nothing. 93.70 / 93.81 / 93.89 % against the labels,
  as classify_fixed on the images checked.
- 2026-11-06: `sp_unet_small_opt_u8`, `sp_unet_medium_opt_u8`, `sp_unet_large_opt_u8` (ZCU104): uint8
  activations with each layer's fixed fraction bits (`specpw_unet_act8_fracs.hpp`, from
  `tools/specpw_unet_act8.py --write`), every 3x3 conv two multiplies per DSP (`conv3x3_tiled`'s new
  `PACKED` mode), the tables above: **predicted** T = 6 552 (DDR ~6 700) / 17 472 / 34 944 cycles a
  patch, 1 347 / 1 297 / 1 184 DSPs. Bit-exact against the uint8 model (native); not built. The
  `_opt` kernels are unchanged (bit-exact, native); the shared modules (`max_pool`, `upsample`,
  `duplicate`, `concat_pixels`) take the element type, `pointwise_packed` its activation, and
  `round_shift` a negative shift.
- 2026-11-06: `sp_unet_small_opt_u8` and `sp_unet_large_opt_u8` built; `sp_unet_medium_opt_u8`'s csynth
  failed (HLS 214-256: its 6 x 6 packed layers' weight words, 4 374 bits, are over HLS's 4 096-bit
  aggregate limit). `conv3x3_tiled` now keeps a wider word as slices of its input channels, a memory
  each (`tiled_slices`): those layers are 2 slices of 2 187 bits; every other layer is one slice, as
  before. Same arithmetic; every `_opt` and `_opt_u8` kernel bit-exact (native). Not built.
- 2026-11-07: uint8 Zynq-7000 kernels: `sp_unet_small_opt_u8_zynq7020` and `sp_unet_small_opt_u8_zynq7030`,
  `sp_unet_medium_opt_u8_zynq7030`, `sp_unet_large_opt_u8_zynq7030` (tables in "The uint8 Zynq-7000
  kernels"): `conv3x3_tiled_ram` has a `PACKED` mode (two multiplies per DSP48E1, a group of one uint8
  product, the weights packed at load) and takes uint8 inputs; **predicted** T = 39 456 / 22 194 /
  78 912 / 152 352 cycles a patch, 198 / 364 / 287 / 303 DSPs. Bit-exact against the uint8 model
  (native, and on a real crop in the tests); not built. `sp_unet_opt_zynq7020.hpp` is now
  `sp_unet_opt_zynq7000.hpp`, shared, with `READ_PORTS` in each kernel's header;
  `sp_unet_small_opt_zynq7020` is bit-exact as before (native). `input_max` moved to `dsp_pack.hpp`.
- 2026-11-09: the three ZCU104 `_opt_u8` kernels measured at 250 MHz on five images (`benchmark.ipynb`,
  builds of 2026-11-08, speed_zcu104.md): 19.31 / 46.56 / 93.08 ms, 7 258 / 17 503 / 34 993 cycles a patch
  (predicted ~6 700 / 17 472 / 34 944): medium and large 2.00x `_opt`, small 1.36x, held by its reads
  (8.5 GB/s). 93.68 / 93.78 / 93.87 %, 0.02-0.03 points under `_opt`. `_opt` the same as on 2026-11-06.
- 2026-11-10: measured. `sp_unet_small_opt_u8_zynq7020` on the ZedBoard (benchmark.sh, five images):
  437.8 ms, 50 156 cycles a patch at 76.189 MHz (predicted 39 456), 93.68 %, as the ZCU104's
  `_u8` kernel. `sp_unet_small_opt_u8_zynq7030` on the HYPSO-2 flatsat, loaded with `obip fpga reload`
  and run by `classify` on a capture's `binned_cube.bip` (598 x 1092, no labels): 180.7 ms, 27 168
  cycles a patch at 100.0 MHz (predicted 22 194); the cube from the SD card into memory 6.7 s, 7.1 s
  in all. Both with the earlier flow (main.py, classify.c).
- 2026-11-14: `sp_unet_small_opt_u8_zynq7030` on the HYPSO-2 flatsat with cnn_accelerator, on
  balticAlgae_2026-08-25 (598 x 1092): 180.7 ms, 18 066 698 cycles at 100 MHz (27 168 a patch);
  7.30 s in all, 6.8 s of it the cube off the SD card. No pixel came out sea: a capture's `.bip`
  stores each pixel's bands in the reverse order to the `.nc` cubes every model was trained and
  tested on. The bit-exact model on the raw cube gives the board's labels 100 %; with the bands
  reversed, 24.8 % sea and 94.4 % the same as the OPU's cnn-1d. cnn_accelerator now reverses the
  bands on load (every kernel, no rebuild of the bitstream). Measured on the flatsat the same day:
  the reversal 19.7 s (cnn_accelerator was built with no -O, as cnn-1d's), 23.0 s in all; now built
  with -O3 (Release, software/opu/CMakeLists.txt): the reversal 663 ms, the cube loaded in 3.36 s,
  3.66 s in all (the file likely cached: the third run in a row), the kernel 18 066 900 cycles.
- 2026-12-18: the code's names matched to the thesis report (no change to what is computed): per-step channels `CHP_IN` / `CHP_OUT` (were `PI` / `PO`, `*_IN_PER_CYCLE` / `*_OUT_PER_CYCLE`, the simple kernels' `UI` / `UO`), groups `G_IN` / `G_OUT`, `B_CHUNK` / `N_CHUNKS` / `N_PASS`, `N_PPOS` / `N_OUTPOS`, `N_READ_PORTS`, `N_WORDS_PER_PIXEL`, `ROUND_BITS` (was `SHIFT` / `OUTPUT_SHIFT`), `iterating_sum`, `line_buffer`, `PACK_GROUP`, `TAPS_PER_STEP` (was `KT`); the pixel buffer's strips are row groups; `read_patch_rows_simple` is now `read_patch_rows` (the old one, unused, deleted).
