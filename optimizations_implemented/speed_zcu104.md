# Measured speed on the ZCU104

Every optimized ZCU104 kernel on the board at 250 MHz, one start for a whole 598 × 1092 capture
(653 016 pixels, 665 patches of 32 × 32 for the 2D models). The design of each kernel is in its
model's file; this one only collects the runs, so the kernels and the clocks can be compared.

What the times are:
- **FPGA, own count:** the kernel's `cycles` register ÷ clock: the hardware alone.
- **FPGA, host timer:** the ARM's time from start to done. If the cube does not fit in CMA (512 MB,
  shared by every running notebook), the notebook falls back to strips of 128 rows, the ARM copying
  the next while the FPGA does one; the host timer then includes any copy that outlasted the FPGA,
  and the notebook says "(in strips of 128 rows ...)". The kernel is then slower too: the ARM's
  copies share DDR with it. Shut down the other notebooks before a run.
- **Wall clock:** the whole path on the board, Python included.

## Every optimized kernel (250 MHz, 2026-11-09)

`software/pynq/benchmark.ipynb` on five captures (trondheim, hawkebay, lakealexandria, saldanha,
maputo), builds of 2026-11-08; the mean over the images. Fastest first. The cycle model is each
kernel's T from its model's file; "held by" says what sets the time: the logic (within 1 % of the
model) or the reads from DDR (bytes read ÷ time).

| Kernel | Cycles (own count) | FPGA, own count | Wall clock | Cycle model | Over the model | Held by |
|---|---|---|---|---|---|---|
| `spectralpointwise1d_opt` | 4.64 a pixel | **12.11 ms** | 12.49 ms | 3.75 | +23.7 % | DDR, 12.9 GB/s |
| `sp_unet_small_opt_u8` | 7 258 a patch | **19.31 ms** | 19.71 ms | 6 552 | +10.8 % | its reads, 8.5 GB/s |
| `justounetsimple_opt_tiled` | 7 259 a patch | **19.31 ms** | 19.70 ms | 5 285 | +37.4 % | its reads, 8.5 GB/s |
| `justounetsimple_opt` | 7 524 a patch | **20.02 ms** | 20.41 ms | 4 129 | +82.2 % | its reads, 8.2 GB/s |
| `waveletcnn_opt` | 8 218 a patch | **21.86 ms** | 22.25 ms | 8 192 | +0.3 % | logic |
| `sp_unet_small_opt` | 9 857 a patch | **26.22 ms** | 26.61 ms | 9 839 | +0.2 % | logic |
| `sp_unet_medium_opt_u8` | 17 503 a patch | **46.56 ms** | 46.96 ms | 17 472 | +0.2 % | logic |
| `justoliunet_opt` | 18.00 a pixel | **47.02 ms** | 47.38 ms | 18.00 | as the model | logic |
| `justoliunet_bn_opt` | 18.00 a pixel | **47.02 ms** | 47.40 ms | 18.00 | as the model | logic |
| `sp_unet_large_opt_u8` | 34 993 a patch | **93.08 ms** | 93.54 ms | 34 944 | +0.1 % | logic |
| `sp_unet_medium_opt` | 34 996 a patch | **93.09 ms** | 93.55 ms | 34 960 | +0.1 % | logic |
| `sp_unet_large_opt` | 69 977 a patch | **186.14 ms** | 186.62 ms | 69 900 | +0.1 % | logic |

- **Every logic-bound kernel is within 0.32 % of its model.** The four held by their reads get
  8.2-8.5 GB/s with four 2D read ports (`read_patch_rows`), 12.9 GB/s reading rows end to
  end (spectralpointwise1d_opt): reading less would help them, more logic would not.
- **uint8 halves sp_unet medium and large** (exactly 2.00x `_opt`). `sp_unet_small_opt_u8` gains
  1.36x, not the 1.47x predicted: its reads give 8.5 GB/s, not the 9.2 assumed, the same as
  `justounetsimple_opt_tiled`, which reads the same way and takes the same 7 259 cycles.
- **`justounetsimple_opt_tiled` is 3.5 % faster than `justounetsimple_opt`**, with 212 fewer DSPs and
  no UltraRAM.
- **The wall clock is 0.35-0.5 ms over the kernel's count:** the notebook's register writes, polling
  and cache invalidation.

### Accuracy on the five images

The board's classes against the images' labels (5 × 653 016 pixels), most accurate first. The
board's count of correct pixels was the PC's `classify_fixed` count exactly on every run checked
(2026-11-06).

| Kernel | Accuracy | IoU cloud | IoU land | IoU sea | mIoU | trondheim / hawkebay / lakealexandria / saldanha / maputo |
|---|---|---|---|---|---|---|
| `spectralpointwise1d_opt` | 93.93 % | 0.845 | 0.918 | 0.889 | 0.884 | 93.69 / 95.89 / 96.45 / 89.59 / 94.01 |
| `sp_unet_large_opt` | 93.89 % | 0.844 | 0.922 | 0.884 | 0.883 | 95.89 / 96.23 / 95.25 / 87.52 / 94.55 |
| `sp_unet_large_opt_u8` | 93.87 % | 0.843 | 0.922 | 0.883 | 0.883 | 95.88 / 96.21 / 95.25 / 87.46 / 94.54 |
| `sp_unet_medium_opt` | 93.81 % | 0.845 | 0.918 | 0.883 | 0.882 | 94.92 / 96.02 / 96.12 / 87.73 / 94.28 |
| `sp_unet_medium_opt_u8` | 93.78 % | 0.844 | 0.918 | 0.882 | 0.881 | 94.90 / 96.01 / 96.11 / 87.62 / 94.27 |
| `waveletcnn_opt` | 93.72 % | 0.832 | 0.915 | 0.892 | 0.880 | 94.32 / 95.77 / 95.20 / 88.66 / 94.63 |
| `sp_unet_small_opt` | 93.70 % | 0.840 | 0.917 | 0.882 | 0.880 | 95.32 / 95.93 / 95.45 / 87.51 / 94.30 |
| `sp_unet_small_opt_u8` | 93.68 % | 0.840 | 0.917 | 0.881 | 0.880 | 95.31 / 95.92 / 95.44 / 87.42 / 94.29 |
| `justoliunet_bn_opt` | 92.90 % | 0.818 | 0.909 | 0.871 | 0.866 | 92.92 / 95.88 / 95.99 / 86.11 / 93.63 |
| `justounetsimple_opt` | 92.11 % | 0.811 | 0.881 | 0.866 | 0.853 | 93.94 / 91.92 / 95.33 / 89.07 / 90.32 |
| `justounetsimple_opt_tiled` | 92.11 % | 0.811 | 0.881 | 0.866 | 0.853 | 93.94 / 91.92 / 95.33 / 89.07 / 90.32 |
| `justoliunet_opt` | 90.82 % | 0.766 | 0.890 | 0.833 | 0.830 | 92.79 / 94.84 / 93.60 / 79.50 / 93.39 |

- **uint8 costs 0.02-0.03 points** against the same sp_unet with int8 activations; `_tiled` gives
  `justounetsimple_opt`'s labels exactly.
- **spectralpointwise1d_opt is the most accurate and the fastest**; sp_unet_large_opt needs 15x the
  time for 0.04 points less. saldanha is the hardest image for every model (79.4-89.6 %).
- **justoliunet_opt falls the most** from the aegean capture (97.00 → 90.82 %); its BatchNorm version
  holds better (92.90 %).

## The simple kernels (2026-11-30)

`software/pynq/benchmark.ipynb` (its kernel list cut to the `_simple` kernels) on the same five
captures; builds of 2026-11-17 and 2026-11-27, design in simple.md. They have no cycle counter, so
the time is the host timer's (about 0.35 ms over the kernel, as above). The three built at 5 ns run
at 187.5 MHz, the PS's nearest clock to 200. The model is T at that clock.

| Kernel | MHz | FPGA, host timer | Wall clock | Cycle model | Over the model | `_opt` / simple | DPU / simple |
|---|---|---|---|---|---|---|---|
| `spectralpointwise1d_simple` | 250 | **40.71 ms** | 41.04 ms | 39.18 ms (15 a pixel) | +3.9 % | 3.36x | 4.1x |
| `justounetsimple_simple` | 250 | **49.42 ms** | 49.70 ms | 49.03 ms (18 432 a patch) | +0.8 % | 2.47x | 3.8x |
| `sp_unet_small_simple` | 250 | **50.03 ms** | 50.31 ms | 49.03 ms (18 432) | +2.0 % | 1.91x | 4.7x |
| `waveletcnn_simple` | 250 | **98.35 ms** | 98.69 ms | 98.06 ms (36 864) | +0.3 % | 4.50x | – |
| `sp_unet_medium_simple` | 250 | **112.36 ms** | 112.71 ms | 110.32 ms (41 472) | +1.9 % | 1.21x | 2.4x |
| `justoliunet_simple` | 187.5 | **167.38 ms** | 167.76 ms | 167.17 ms (48 a pixel) | +0.1 % | 3.56x | – |
| `justoliunet_bn_simple` | 187.5 | **167.39 ms** | 167.73 ms | 167.17 ms (48) | +0.1 % | 3.56x | – |
| `sp_unet_large_simple` | 187.5 | **266.44 ms** | 266.80 ms | 261.49 ms (73 728) | +1.9 % | 1.43x | 1.09x |

- **Every run's count of correct pixels is `_opt`'s** (2026-11-13 run), all 40: the simple kernels
  are bit for bit the optimized ones on the board too, so their accuracy is the table above.
- **Every simple kernel beats the DPU**, from 4.7x (sp_unet small) to 1.09x (large, at 187.5 MHz;
  at 250 MHz it would be about 200 ms, 1.46x).
- **The optimizations are worth 1.2-4.5x:** most where the simple kernel is far from the reads
  (waveletcnn, the JustoLiuNets, spectralpointwise1d), least for sp_unet medium and large, whose
  simple kernels already spend as many multipliers per layer.

## Golden baselines

The plain-loop float kernels (int8 weights), from `software/pynq/classify_golden.ipynb`:
the ARM drops the bands, z-scores and cuts the patches; the FPGA computes the network
(justounetsimple and waveletcnn: one patch a start; sp_unet: the whole image or a row of 35
patches a start; the 1D kernels: the whole image or a band of 128 rows a start). They show what
the optimizations buy. FPGA time is the host timer over every start.

| Kernel | FPGA, host timer | Wall clock | Optimized kernel's FPGA / wall clock | Speed-up, FPGA / wall clock |
|---|---|---|---|---|
| `justounetsimple` | **194.4 s** (292.4 ms a patch, ~62.6 M cycles at 214 MHz) | 202.3 s | 17.87 ms / 18.84 ms (250 MHz) | **~10 900×** / ~10 700× |
| `justoliunet` | **1 041.7 s** (1.595 ms a pixel, ~341 400 cycles at 214 MHz) | 1 066.9 s | 47.02 ms / 48.10 ms (250 MHz) | **~22 000×** / ~22 000× |
| `justoliunet_bn` | **1 041.7 s** (1.595 ms a pixel, ~341 400 cycles at 214 MHz) | 1 049.1 s | 47.02 ms / 48.10 ms (250 MHz) | **~22 000×** / ~21 800× |
| `sp_unet_small` | **416.5 s** (626.4 ms a patch, ~134 M cycles at 214 MHz) | 424.5 s | 26.23 ms / 27.28 ms (250 MHz) | **~15 900×** / ~15 600× |
| `sp_unet_medium` | **1 239.3 s** (1 863.6 ms a patch, ~399 M cycles at 214 MHz) | 1 247.3 s | 93.12 ms / 94.22 ms (250 MHz) | **~13 300×** / ~13 200× |
| `sp_unet_large` | **2 164.5 s** (3 254.9 ms a patch, ~697 M cycles at 214 MHz) | 2 172.4 s | 186.22 ms / 187.33 ms (250 MHz) | **~11 600×** / ~11 600× |
| `spectralpointwise1d` | **82.18 s** (0.126 ms a pixel, ~26 900 cycles at 214 MHz) | 89.55 s | 12.02 ms / 12.95 ms (250 MHz) | **~6 800×** / ~6 900× |
| `waveletcnn` | **128.67 s** (193.5 ms a patch, ~41.4 M cycles at 214 MHz) | 136.55 s | 21.91 ms / 23.04 ms (250 MHz) | **~5 900×** / ~5 900× |

The ARM's part (the wall clock less the FPGA's) is the float z-score (and patch cutting) in numpy,
which the optimized kernels do in hardware:
- 7.4-8.0 s for every other golden kernel, in one start or in bands: justounetsimple and sp_unet_large
  7.9 s (19 bands), waveletcnn 7.9 s (one patch a start), sp_unet_small and _medium 8.0 s (one
  start), justoliunet_bn 7.4 s (5 bands),
  spectralpointwise1d 7.4 s (one start).
- 25.2 s for justoliunet (one start): the same work as justoliunet_bn, so the extra ~18 s is not
  explained; a rerun would tell.

The rows marked 250 MHz use those runs, in one start. justoliunet's 214 MHz
runs went in strips, which halved its speed-up on the wall clock.

## Earlier runs

Kept for the comparisons they show (the clock, the readers, strips against one start). The
kernels were older builds; the tables above are the current ones.

### 250 MHz, five images (2026-11-06)

Every kernel on five other captures (trondheim, hawkebay, lakealexandria, saldanha, maputo, each
598 × 1092 and labelled throughout), from `software/pynq/benchmark.ipynb`, one start an image.
Builds of 2026-11-04 (the `simple-reader` branch: every 2D kernel reads with
`read_patch_rows`, the 1D convs are `conv1d`). The board's count of correct pixels is the
PC's `classify_fixed` count exactly on the 13 runs checked (every kernel on trondheim, five on
hawkebay; the check of the rest stopped, the laptop short of memory). Times are the mean over the images.

| Kernel | Cycles (own count) | FPGA, own count | Wall clock | Before (aegean, 2026-11-01) |
|---|---|---|---|---|
| `justounetsimple_opt` | 7 563 a patch (7 535-7 601) | **20.12 ms** | 20.52 ms | 6 718 a patch, 17.87 ms: **+12.6 %, the simple reader** |
| `justoliunet_opt` | 18.00 a pixel | **47.02 ms** | 47.42 ms | the same: `conv1d` costs nothing |
| `justoliunet_bn_opt` | 18.00 a pixel | **47.02 ms** | 47.34 ms | the same |
| `sp_unet_small_opt` | 9 856 a patch | **26.22 ms** | 26.57 ms | 9 859: the simple reader costs nothing |
| `sp_unet_medium_opt` | 34 994 a patch | **93.09 ms** | 93.55 ms | 35 006 |
| `sp_unet_large_opt` | 69 976 a patch | **186.14 ms** | 186.63 ms | 70 007 |
| `spectralpointwise1d_opt` | 4.66 a pixel (4.62-4.69) | **12.16 ms** | 12.54 ms | 4.60-4.68: DDR-bound, as before |
| `waveletcnn_opt` | 8 219 a patch (8 213-8 227) | **21.86 ms** | 22.26 ms | 8 238: 19 cycles fewer |

- **The simple reader costs only `justounetsimple_opt`:** 12.6 % (8.1 GB/s for its four ports, from
  9.1), as predicted on 2026-11-03 (~20 ms). It is the one kernel held by its reads, and its time
  varies with the image (7 535-7 601 cycles a patch), as DDR's does. The logic-bound kernels read
  the same way at no cost: sp_unet and waveletcnn_opt take a few cycles fewer than with the
  read-ahead reader.
- **`conv1d` keeps the ZCU104 at 18.00 cycles a pixel**, the same as `conv1d_map`.
- **The wall clock is 0.3-0.5 ms over the kernel's count:** the notebook's own path (register
  writes, polling, invalidating the scores) without the float conversion `classify.ipynb` does.

### 250 MHz, the aegean capture (2026-11-01)

Every kernel closed timing at 250 MHz. Expected from the cycles at 214 MHz:

| Kernel | Expected | Why | Measured |
|---|---|---|---|
| `justounetsimple_opt` | ~17.8 ms | memory-bound: about the same microseconds a patch; 17.8 ms measured 2026-10-27 | **17.87 ms** (6 718 a patch, 26.87 us), host timer 18.10 ms, wall clock 18.84 ms, one start; 96.20 % |
| `justoliunet_opt` | 47.0 ms | logic-bound: 18 cycles a pixel, × 214 / 250 | **47.02 ms** (18.00 a pixel), host timer 47.19 ms, wall clock 48.10 ms, one start; 97.00 % |
| `justoliunet_bn_opt` | 47.0 ms | the same | **47.02 ms** (18.00 a pixel), host timer 47.22 ms, wall clock 48.10 ms, one start; 96.46 % |
| `sp_unet_small_opt` | 26.2 ms | logic-bound: 9 858 cycles a patch (reads 6.2 GB/s, well under DDR's 13) | **26.23 ms** (9 859 a patch, 39.4 us), host timer 26.44 ms, wall clock 27.28 ms, one start; 97.48 % |
| `sp_unet_medium_opt` | 93.1 ms | logic-bound: 35 006 cycles a patch | **93.12 ms** (35 006 a patch, 140.0 us), host timer 93.37 ms, wall clock 94.22 ms, one start; 97.32 % |
| `sp_unet_large_opt` | 186.2 ms | logic-bound: 70 004 cycles a patch | **186.22 ms** (70 007 a patch, 280.0 us), host timer 186.45 ms, wall clock 187.33 ms, one start; 97.55 % |
| `spectralpointwise1d_opt` | 10.5-12 ms | 10.5 ms if DDR gives the 16.0 GB/s T needs at 250 MHz; it gave 13.0 at 214, so likely ~12 | **12.02-12.21 ms** (4.60-4.68 a pixel), host timer 12.23-12.43 ms, wall clock 12.95-13.16 ms, one start, two runs; 97.32 % |
| `waveletcnn_opt` | 21.8 ms | logic-bound: 8 195 cycles a patch (reads 7.5 GB/s, under DDR's 13) | **21.91 ms** (8 238 a patch, 32.95 us), host timer 22.15 ms, wall clock 23.04 ms, one start; 97.22 % |

A logic-bound kernel must show the same cycle count as at 214 MHz; a memory-bound one shows more
cycles and about the same time.

- **justoliunet_opt / _bn_opt at 250 MHz:** 18.00 cycles a pixel, as at 187.5 and 214 MHz, so 47.02 ms,
  the predicted 47.0, both. In one start the host timer is 0.2 ms over the kernel's count and the
  wall clock 1.1 ms over: 48.1 ms, against 127.6 / 115.3 ms in strips at 214 MHz. The ~56 ms guessed
  for one start at 214 MHz holds; the ARM's 60-70 ms then was the strips, and the 12 ms between the
  two wall clocks is gone. Same classes as at 214 MHz: 97.00 % and 96.46 %.
- **justounetsimple_opt at 250 MHz:** 6 718 cycles a patch, 26.87 us, against 5 882 cycles and
  27.45 us at 214 MHz: more cycles, about the same time, as a memory-bound kernel should. Its ports
  get ~9.1 GB/s (245 760 bytes a patch ÷ 26.87 us), as before; the clock buys 2 %. The same classes:
  96.20 %.
- **The sp_unet direct kernels at 250 MHz:** 9 859 / 35 006 / 70 007 cycles a patch (small / medium /
  large), the same as at 214 MHz to a few cycles, so 26.23 / 93.12 / 186.22 ms, the predicted 26.2 /
  93.1 / 186.2: logic-bound. The wall clock is ~1.1 ms over the kernel's count. The same classes:
  97.48 / 97.32 / 97.55 %.
- **spectralpointwise1d_opt at 250 MHz:** 4.60-4.68 cycles a pixel (two runs) against 3.95-3.99 at
  214 MHz, so 12.02-12.21 ms, no faster than 12.05-12.17: memory-bound, as expected. DDR gives the
  four ports 12.8-13.0 GB/s (156.7 MB ÷ 12.02-12.21 ms), the 13.0 of 214 MHz, of the 16.0 T needs now. So ~13 GB/s
  is what this board's DDR gives four HP ports; only reading less (the kept words) would help.
  The same classes: 97.32 %.
- **waveletcnn_opt at 250 MHz:** 8 238 cycles a patch, 43 (0.5 %) more than at 214 MHz, so 21.91 ms
  against the predicted 21.8: logic-bound, with a few cycles of waiting, likely on its reads (~7.5
  GB/s now, still well under DDR's 13). The same classes: 97.22 %.
- **Fastest whole path at 250 MHz:** spectralpointwise1d_opt (12.95 ms), justounetsimple_opt
  (18.84 ms), waveletcnn_opt (23.04 ms), sp_unet_small_opt (27.28 ms), justoliunet_opt /
  _bn_opt (48.1 ms). Each wall clock is 0.9-1.1 ms over the kernel's count.

### Accuracy on the aegean capture (2026-10-30/31)

| Kernel | Accuracy (653 016 labelled pixels) | IoU cloud | IoU land | IoU sea |
|---|---|---|---|---|
| `justounetsimple_opt` | 96.20 % | 0.927 | 0.880 | 0.952 |
| `justoliunet_opt` | 97.00 % | 0.926 | 0.904 | 0.975 |
| `justoliunet_bn_opt` | 96.46 % | 0.912 | 0.900 | 0.965 |
| `sp_unet_small_opt` | 97.48 % | 0.944 | 0.914 | 0.976 |
| `sp_unet_medium_opt` | 97.32 % | 0.939 | 0.919 | 0.970 |
| `sp_unet_large_opt` | 97.55 % | 0.945 | 0.923 | 0.973 |
| `spectralpointwise1d_opt` | 97.32 % | 0.939 | 0.915 | 0.972 |
| `waveletcnn_opt` | 97.22 % | 0.933 | 0.911 | 0.975 |
| `justounetsimple` (golden, float) | 96.20 % | 0.927 | 0.880 | 0.952 |
| `justoliunet` (golden, float) | 97.04 % | 0.927 | 0.905 | 0.975 |
| `justoliunet_bn` (golden, float) | 96.52 % | 0.913 | 0.902 | 0.965 |
| `waveletcnn` (golden, float) | 97.23 % | 0.933 | 0.911 | 0.975 |
| `spectralpointwise1d` (golden, float) | 97.32 % | 0.939 | 0.915 | 0.972 |
| `sp_unet_small` (golden, float) | 97.48 % | 0.944 | 0.914 | 0.976 |
| `sp_unet_medium` (golden, float) | 97.33 % | 0.939 | 0.919 | 0.970 |
| `sp_unet_large` (golden, float) | 97.55 % | 0.945 | 0.923 | 0.973 |

The first three are the same to the last digit as the ZedBoard's (`speed_zedboard.md`): the two
boards' kernels give the same answers bit for bit, as their testbenches say.

- **The newer models are close together:** sp_unet small / medium / large, waveletcnn and
  spectralpointwise1d all score 97.22-97.55 %. sp_unet_large is the most accurate, but small is
  only 0.07 points behind at a seventh of the time. justounetsimple (96.20 %) and justoliunet_bn
  (96.46 %) are the lowest.
- **The fixed point costs at most 0.06 points:** the float golden kernels of justounetsimple,
  sp_unet_small, sp_unet_large and spectralpointwise1d score the same as their integer kernels to
  every digit shown (justounetsimple's two give the same class on 99.96 % of the aegean pixels).
  sp_unet_medium and waveletcnn lose 0.01 points (97.33 against 97.32 %, 97.23 against 97.22 %),
  justoliunet 0.04 (97.04 against 97.00 %) and justoliunet_bn 0.06 (96.52 against 96.46 %).

### 214 MHz, the aegean capture (2026-10-30/31)

| Kernel | Cycles | FPGA, own count | FPGA, host timer | Wall clock | Pixels a second (own count) |
|---|---|---|---|---|---|
| `justounetsimple_opt` | 5 882 a patch | **18.26 ms** (27.45 us a patch) | 18.46 ms | 19.20 ms | 35.8 M |
| `justoliunet_opt` | 18.00 a pixel | **54.86 ms** (0.084 us a pixel) | 84.56 ms (strips) | 127.6 ms | 11.9 M |
| `justoliunet_bn_opt` | 18.00 a pixel | **54.86 ms** (0.084 us a pixel) | 83.82 ms (strips) | 115.3 ms | 11.9 M |
| `sp_unet_small_opt` | 9 858 a patch | **30.59 ms** (46.00 us a patch) | 30.84 ms | 32.13 ms | 21.3 M |
| `sp_unet_medium_opt` | 35 006 a patch | **108.64 ms** (163.4 us a patch) | 108.86 ms | 109.75 ms | 6.0 M |
| `sp_unet_large_opt` | 70 004 a patch | **217.25 ms** (326.7 us a patch) | 217.48 ms | 218.38 ms | 3.0 M |
| `spectralpointwise1d_opt` | 3.95-3.99 a pixel | **12.05-12.17 ms** (0.019 us a pixel) | 12.33-12.40 ms | 12.99-13.10 ms | 53.6 M |
| `waveletcnn_opt` | 8 195 a patch | **25.43 ms** (38.25 us a patch) | 25.66 ms | 26.52 ms | 25.7 M |

#### Expected and measured

Expected: each kernel's cycle model (T, from its model's file) at 214 MHz, assuming DDR keeps up.

| Kernel | Cycle model | Expected | Measured | Difference |
|---|---|---|---|---|
| `justounetsimple_opt` | 4 129 a patch | 12.8 ms | 18.26 ms | **+42 %: its reads** (9.0 GB/s of the 12.7 T needs) |
| `justoliunet_opt` | 18 a pixel | 54.9 ms | 54.86 ms | as expected |
| `justoliunet_bn_opt` | 18 a pixel | 54.9 ms | 54.86 ms | as expected |
| `sp_unet_small_opt` | 9 839 a patch | 30.6 ms | 30.59 ms | +0.2 % |
| `sp_unet_medium_opt` | 34 960 a patch | 108.6 ms | 108.64 ms | +0.13 % |
| `sp_unet_large_opt` | 69 900 a patch | 217.2 ms | 217.25 ms | +0.15 % |
| `spectralpointwise1d_opt` | 3.75 a pixel | 11.4 ms | 12.05-12.17 ms | +5-6 %: DDR (13.0 GB/s of the 13.7 T needs) |
| `waveletcnn_opt` | 8 192 a patch | 25.5 ms | 25.43 ms | as expected |

Every logic-bound kernel is within 0.2 % of its model, and spectralpointwise1d_opt, which needs the
most from DDR, within 6 %: DDR gave its four ports 13.0 GB/s. justounetsimple_opt is the one far
off: it gets only 9.0 GB/s, so DDR's total is not what holds it (below).

What the runs show:
- **justoliunet_opt / _bn_opt are logic-bound:** exactly 18.00 cycles a pixel, the design's T, at
  187.5 MHz (62.9 ms) and at 214 MHz (54.86 ms): the time falls with the clock (×1.14 for ×1.14).
  The two are the same hardware with other weights, so the same FPGA count; the 12 ms between
  their wall clocks is the ARM, not the kernel.
- **The justoliunet runs went in strips** (the cube did not fit in CMA then; the host timer, 29 ms
  over the kernel's count, shows it): the wall clock is
  2.1-2.3 × the FPGA's own count, the host timer's extra ~29 ms the copies of the strips, the rest
  (~31-43 ms) Python around them. In one start, as spectralpointwise1d_opt's runs show, the wall
  clock should be ~1 ms over the FPGA's: ~56 ms. The 250 MHz runs, in one start, show it: 1.1 ms over
  (below).
- **justounetsimple_opt is held by its reads:** 5 882 cycles a patch, against conv1's 4 129. Its time
  in microseconds hardly depends on the clock: 27.45 us a patch at 214 MHz, 26.8 us (6 707 cycles)
  at 250 MHz on 2026-10-27. Its four ports get ~9.0 GB/s (245 760 bytes a patch ÷ 27.45 us), ~9.2
  at 250 MHz, though DDR gave spectralpointwise1d_opt 13.0: so it is how this kernel reads, not
  DDR's total. Likely its bursts: a port reads a 32-pixel piece of a row (7.7 KB) and then jumps
  to the next row, where spectralpointwise1d_opt reads its rows end to end. Not yet checked. The
  wall clock is only 0.9 ms over the FPGA's count: one start, no strips.
- **The sp_unet direct kernels and waveletcnn_opt are logic-bound:** each within 0.2 % of its T. They
  read 5.3 / 1.5 / 0.75 GB/s (sp_unet small / medium / large) and 6.4 GB/s (waveletcnn), well
  under what DDR gives. One start each, so the wall clock is only 1.1-1.5 ms over the FPGA's count.
- **spectralpointwise1d_opt is close to DDR's limit:** 3.95-3.99 cycles a pixel (two runs, 12.05 and
  12.17 ms; "usually 12-13 ms") against its T of 3.75: the four ports got 13.0 GB/s (the 156.7 MB
  cube ÷ 12.05 ms), the most measured on this board, of the 13.7 T needs. Reading only the 14 kept
  words of a pixel's 15 (7 % less) would close the gap.
- **Strips cost spectralpointwise1d_opt 36 % on the FPGA and 9 × on the wall clock:** its first run
  (2026-10-30) went in strips: 16.52 ms by its own count (5.42 cycles a pixel, 9.5 GB/s), host timer
  80.3 ms, wall clock 112.6 ms. The ARM's copies took DDR from the kernel, and the copies, not the
  kernel, set the time.
- **Fastest whole path:** spectralpointwise1d_opt (13.0 ms), then justounetsimple_opt (19.2 ms),
  waveletcnn_opt (26.5 ms) and sp_unet_small_opt (32.1 ms).

## Changes

- 2026-11-16: the page reordered: one table of every kernel's newest run (with the cycle model and
  what holds it) and one of their accuracy at the top; the older runs under "Earlier runs". The
  214 MHz utilization section removed: `utilization.md` has every kernel's newest build.
- 2026-11-09: every kernel on five images at 250 MHz (`benchmark.ipynb`), builds of 2026-11-08, with the
  new `sp_unet_SIZE_opt_u8` (19.31 / 46.56 / 93.08 ms; medium and large 2.00x `_opt`, small 1.36x, held
  by its reads at 8.5 GB/s) and `justounetsimple_opt_tiled` (19.31 ms, 3.5 % faster than `_opt`). The
  rest as on 2026-11-06.
- 2026-11-06: every kernel on five images at 250 MHz (`benchmark.ipynb`), builds of 2026-11-04:
  the simple reader costs `justounetsimple_opt` 12.6 % (20.12 ms) and no other kernel anything;
  `conv1d` keeps justoliunet at 18.00 cycles a pixel. Accuracy 90.82-93.93 % on these images,
  spectralpointwise1d_opt the most accurate; the 13 runs checked against the PC's classify_fixed
  give its count of correct pixels exactly.
- 2026-10-30: 214 MHz runs of `justounetsimple_opt`, `justoliunet_opt` and `justoliunet_bn_opt`;
  the sp_unet direct kernels' 214 MHz runs from `sp_unet.md`.
- 2026-10-30: routed utilization of the three 214 MHz builds.
- 2026-10-30: accuracy and IoU of the three runs; identical to the ZedBoard's.
- 2026-10-30: `sp_unet_large_opt` at 214 MHz: 70 004 cycles a patch, 217.25 ms, 97.55 %.
- 2026-10-30: `sp_unet_small_opt` and `_medium_opt` run again with the timers and
  accuracy; first runs of `spectralpointwise1d_opt` (memory-bound, 5.42 cycles a pixel) and
  `waveletcnn_opt` (8 195 cycles a patch), all at 214 MHz.
- 2026-10-31: golden `justounetsimple` on the ZCU104: 194.4 s on the FPGA (292.4 ms a patch), 202.3 s
  wall clock, 96.20 %: the optimized kernel is ~10 600× faster with the same accuracy.
- 2026-10-31: golden `justoliunet_bn` on the ZCU104: 1 041.7 s on the FPGA (1.595 ms a pixel), 1 049.1 s
  wall clock, 96.52 % (the integer kernel 96.46 %): justoliunet_bn_opt is ~19 000× faster on the FPGA.
- 2026-10-31: golden `justoliunet` on the ZCU104: 1 041.7 s on the FPGA (as `justoliunet_bn`), 1 066.9 s
  wall clock, 97.04 % (the integer kernel 97.00 %).
- 2026-10-31: golden `sp_unet_large` on the ZCU104: 2 164.5 s on the FPGA (3 254.9 ms a patch), 2 172.4 s
  wall clock, 97.55 %, as its integer kernel: sp_unet_large_opt is ~10 000× faster.
- 2026-10-31: golden `sp_unet_medium` on the ZCU104: 1 239.3 s on the FPGA (1 863.6 ms a patch), 1 247.3 s
  wall clock, 97.33 % (the integer kernel 97.32 %): sp_unet_medium_opt is ~11 400× faster.
- 2026-10-31: golden `sp_unet_small` on the ZCU104: 416.5 s on the FPGA (626.4 ms a patch), 424.5 s wall
  clock, 97.48 %, as its integer kernel: sp_unet_small_opt is ~13 600× faster.
- 2026-10-31: golden `spectralpointwise1d` on the ZCU104: 82.18 s on the FPGA (0.126 ms a pixel), 89.55 s
  wall clock, 97.32 %, as its integer kernel: ~5 000× on the FPGA, ~800× on the wall clock.
- 2026-10-31: golden `waveletcnn` on the ZCU104: 128.67 s on the FPGA (193.5 ms a patch), 136.55 s wall
  clock, 97.23 % (the integer kernel 97.22 %): waveletcnn_opt is ~5 100× faster. Every golden kernel run.
- 2026-10-31: "Expected and measured": every kernel's cycle model at 214 MHz against its run.
- 2026-10-31: `spectralpointwise1d_opt` again, in one start: 12.05-12.17 ms, 3.95-3.99 cycles a pixel (DDR
  13.0 GB/s), wall clock 13.0-13.1 ms. The 2026-10-30 run (16.52 ms, 112.6 ms wall clock) had gone in
  strips, the cube not fitting in CMA, and the ARM's copies had slowed the kernel. So DDR is not
  limited to ~9 GB/s: justounetsimple_opt's 9.0 is its own reads. The justoliunet runs went in strips
  too; to be rerun. Golden speed-up of spectralpointwise1d now ~6 800×.
- 2026-11-01: `justoliunet_bn_opt` at 250 MHz, one start: 47.02 ms (18.00 cycles a pixel), host timer
  47.22 ms, wall clock 48.10 ms; 96.46 %, the same classes as at 214 MHz.
- 2026-11-01: `justoliunet_opt` at 250 MHz, one start: 47.02 ms (18.00 cycles a pixel), host timer
  47.19 ms, wall clock 48.10 ms; 97.00 %. The justoliunet golden speed-ups now from the 250 MHz runs:
  ~22 000× on the FPGA and on the wall clock.
- 2026-11-01: `justounetsimple_opt` at 250 MHz, one start: 17.87 ms (6 718 cycles a patch, 26.87 us),
  host timer 18.10 ms, wall clock 18.84 ms; 96.20 %. Still memory-bound (~9.1 GB/s). Golden
  speed-up now from this run: ~10 900× on the FPGA, ~10 700× on the wall clock.
- 2026-11-01: `sp_unet_large_opt` at 250 MHz, one start: 186.22 ms (70 007 cycles a patch),
  host timer 186.45 ms, wall clock 187.33 ms; 97.55 %. Golden speed-up now ~11 600×.
- 2026-11-01: `sp_unet_medium_opt` at 250 MHz, one start: 93.12 ms (35 006 cycles a patch),
  host timer 93.37 ms, wall clock 94.22 ms; 97.32 %. Golden speed-up now ~13 300×.
- 2026-11-01: `sp_unet_small_opt` at 250 MHz, one start: 26.23 ms (9 859 cycles a patch),
  host timer 26.44 ms, wall clock 27.28 ms; 97.48 %. Golden speed-up now ~15 900×.
- 2026-11-01: `spectralpointwise1d_opt` at 250 MHz, one start: 12.21 ms (4.68 cycles a pixel), host
  timer 12.43 ms, wall clock 13.16 ms; 97.32 %. Memory-bound: DDR 12.8 GB/s, as at 214 MHz. A second
  run: 12.02 ms (4.60 cycles a pixel, 13.0 GB/s), wall clock 12.95 ms; the speed-up row uses it.
- 2026-11-01: `waveletcnn_opt` at 250 MHz, one start: 21.91 ms (8 238 cycles a patch), host timer
  22.15 ms, wall clock 23.04 ms; 97.22 %. Golden speed-up now ~5 900×. Every ZCU104 kernel now has a
  250 MHz run.
