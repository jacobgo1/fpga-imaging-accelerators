#pragma once

#include <stdint.h>
#include "../common/hls_stream_shim.hpp"
#include "fixed_point.hpp"
#include <type_traits>
#include "dsp_pack.hpp"
#include "pixel_io.hpp"

// The layers of a per-pixel (1D) network, one pixel after another. A conv layer
// is three processes, as the network reads:
//
//   windows (map_windows or position_windows) -> conv1d -> pool (pool_to_map or pool1d)
//
// The windows process cuts a pixel's input into the windows the conv needs, so
// the conv never waits to fill one; the conv computes each window; the pool is
// MaxPool1d(2). The conv is the same on every chip, sized by three numbers:
// N_PPOS outputs a step (along the spectrum), CHP_OUT output channels and
// CHP_IN input channels; a window takes G_OUT x G_IN steps, G_OUT =
// OUT_CHANNELS / CHP_OUT, G_IN = IN_CHANNELS / CHP_IN.
//
// The ZCU104 moves a pixel's whole map between layers (map_windows, pool_to_map);
// the small chips one position at a time, which needs far fewer registers
// (position_windows, pool1d). Every array index into the window is a constant
// (shift registers), so there are no multiplexers in front of the multipliers.

// A pixel's whole map in, its windows out: N_PPOS + KERNEL_SIZE - 1 positions each,
// N_PPOS apart, enough for the first N_OUTPOS outputs (no padding).
// Positions past IN_LENGTH are zero.
template<int IN_LENGTH, int CHANNELS, int KERNEL_SIZE, int N_OUTPOS, int N_PPOS, typename T>
void map_windows(hls::stream<map_t<T, IN_LENGTH, CHANNELS> >& in,
                 hls::stream<map_t<T, N_PPOS + KERNEL_SIZE - 1, CHANNELS> >& out, int height, int width) {
    constexpr int N_WINDOWS = (N_OUTPOS + N_PPOS - 1) / N_PPOS;
    constexpr int HELD = N_WINDOWS * N_PPOS + KERNEL_SIZE - 1;
    const uint32_t pixels = pixel_count(height, width);
    T held[HELD][CHANNELS];   // position 0: this window's first
    #pragma HLS ARRAY_PARTITION variable=held type=complete dim=0
    pixel: for (uint32_t px = 0; px < pixels; px++) {
        window: for (int w = 0; w < N_WINDOWS; w++) {
            #pragma HLS PIPELINE II=1
            if (w == 0) {
                const map_t<T, IN_LENGTH, CHANNELS> map = in.read();
                for (int pos = 0; pos < HELD; pos++)
                    for (int ch = 0; ch < CHANNELS; ch++) {
                        #pragma HLS UNROLL
                        held[pos][ch] = pos < IN_LENGTH ? map.v[pos < IN_LENGTH ? pos : 0][ch] : (T)0;
                    }
            } else {
                for (int pos = 0; pos < HELD; pos++)
                    for (int ch = 0; ch < CHANNELS; ch++) {
                        #pragma HLS UNROLL
                        const int next = pos + N_PPOS;
                        held[pos][ch] = next < HELD ? held[next < HELD ? next : 0][ch] : (T)0;
                    }
            }
            map_t<T, N_PPOS + KERNEL_SIZE - 1, CHANNELS> window;
            for (int pos = 0; pos < N_PPOS + KERNEL_SIZE - 1; pos++)
                for (int ch = 0; ch < CHANNELS; ch++) {
                    #pragma HLS UNROLL
                    window.v[pos][ch] = held[pos][ch];
                }
            out.write(window);
        }
    }
}

// Positions in one at a time, IN_LENGTH a pixel; out the windows of KERNEL_SIZE
// positions for the first N_OUTPOS outputs. The first KERNEL_SIZE - 1 positions of a
// pixel only fill the window, and they cost no conv steps: the conv is still on
// the pixel before.
template<int IN_LENGTH, int CHANNELS, int KERNEL_SIZE, int N_OUTPOS>
void position_windows(hls::stream<vec_t<uact_t, CHANNELS> >& in,
                      hls::stream<map_t<uact_t, KERNEL_SIZE, CHANNELS> >& out, int height, int width) {
    static_assert(KERNEL_SIZE - 1 + N_OUTPOS <= IN_LENGTH, "no padding");
    const uint32_t pixels = pixel_count(height, width);
    map_t<uact_t, KERNEL_SIZE, CHANNELS> window;
    #pragma HLS ARRAY_PARTITION variable=window.v type=complete dim=0
    pixel: for (uint32_t px = 0; px < pixels; px++) {
        position: for (int pos = 0; pos < IN_LENGTH; pos++) {
            #pragma HLS PIPELINE II=1
            const vec_t<uact_t, CHANNELS> value = in.read();
            for (int k = 0; k < KERNEL_SIZE; k++)
                for (int ch = 0; ch < CHANNELS; ch++) {
                    #pragma HLS UNROLL
                    window.v[k][ch] = k < KERNEL_SIZE - 1 ? window.v[k + 1 < KERNEL_SIZE ? k + 1 : 0][ch] : value.v[ch];
                }
            if (pos >= KERNEL_SIZE - 1 && pos < KERNEL_SIZE - 1 + N_OUTPOS) out.write(window);
        }
    }
}

// Conv1d without padding, then ReLU and requantization to uint8: one window in,
// its N_PPOS outputs with all their channels out. A step does N_PPOS x
// CHP_OUT outputs with CHP_IN input channels each, every tap of the
// kernel at once; a window takes G_OUT x G_IN steps, the bias added at its
// first input group and the output rounded at its last.
// PACKED: two output channels per DSP (dsp_pack.hpp), uint8 inputs only; PACK_SHIFT
// the chip's packing. Otherwise one multiply each, DSP or LUTs.
template<int IN_CHANNELS, int OUT_CHANNELS, int KERNEL_SIZE, int N_OUTPOS, int N_PPOS, int CHP_OUT,
         int CHP_IN, int BIAS_SHIFT, int ROUND_BITS, int ACT_MAX,
         const weight_t (&WEIGHT)[OUT_CHANNELS][IN_CHANNELS][KERNEL_SIZE], const weight_t (&BIAS)[OUT_CHANNELS],
         bool PACKED, bool DSP, int PACK_SHIFT, typename IN_T>
void conv1d(hls::stream<map_t<IN_T, N_PPOS + KERNEL_SIZE - 1, IN_CHANNELS> >& in,
            hls::stream<map_t<uact_t, N_PPOS, OUT_CHANNELS> >& out, int height, int width) {
    constexpr int N_WINDOWS = (N_OUTPOS + N_PPOS - 1) / N_PPOS;
    constexpr int G_OUT = OUT_CHANNELS / CHP_OUT, G_IN = IN_CHANNELS / CHP_IN;
    constexpr int TAPS = CHP_IN * KERNEL_SIZE;   // a step's taps for one output: tap = input * KERNEL_SIZE + k
    constexpr int PAIRS = CHP_OUT / 2 > 0 ? CHP_OUT / 2 : 1;
    constexpr int PACK_GROUP = pack_group<PACK_SHIFT, 255>();
    static_assert(G_OUT * CHP_OUT == OUT_CHANNELS && G_IN * CHP_IN == IN_CHANNELS, "whole steps");
    static_assert(!PACKED || std::is_same<IN_T, uact_t>::value, "packed: uint8 inputs");
    static_assert(!PACKED || (CHP_OUT % 2 == 0 && TAPS % PACK_GROUP == 0), "whole pairs and groups");

    // The weights a step: one wide word, at address output_group * G_IN + input_group.
    weight_t weight[G_OUT * G_IN][CHP_OUT][TAPS];
    packed_weight_t<PACK_SHIFT> packed[G_OUT * G_IN][PAIRS][TAPS];
    sum_t bias[G_OUT][CHP_OUT];
    #pragma HLS ARRAY_PARTITION variable=weight type=complete dim=2
    #pragma HLS ARRAY_PARTITION variable=weight type=complete dim=3
    #pragma HLS ARRAY_PARTITION variable=packed type=complete dim=2
    #pragma HLS ARRAY_PARTITION variable=packed type=complete dim=3
    #pragma HLS ARRAY_PARTITION variable=bias type=complete dim=2
    load_w: for (int output_group = 0; output_group < G_OUT; output_group++)
        for (int input_group = 0; input_group < G_IN; input_group++)
            for (int j = 0; j < CHP_OUT; j++)
                for (int tap = 0; tap < TAPS; tap++) {
                    #pragma HLS PIPELINE II=1
                    const int o = output_group * CHP_OUT + j, i = input_group * CHP_IN + tap / KERNEL_SIZE, k = tap % KERNEL_SIZE;
                    weight[output_group * G_IN + input_group][j][tap] = WEIGHT[o][i][k];
                    if (PACKED && j % 2 == 1)
                        packed[output_group * G_IN + input_group][j / 2][tap] = pack_weights<PACK_SHIFT>(WEIGHT[o][i][k], WEIGHT[o - 1][i][k]);
                    if (input_group == 0 && tap == 0) bias[output_group][j] = (sum_t)BIAS[o] * ((sum_t)1 << BIAS_SHIFT);
                }

    const uint32_t pixels = pixel_count(height, width);
    map_t<IN_T, N_PPOS + KERNEL_SIZE - 1, IN_CHANNELS> window;
    #pragma HLS ARRAY_PARTITION variable=window.v type=complete dim=0
    sum_t iterating_sum[N_PPOS][CHP_OUT];
    #pragma HLS ARRAY_PARTITION variable=iterating_sum type=complete dim=0
    map_t<uact_t, N_PPOS, OUT_CHANNELS> outputs;
    #pragma HLS ARRAY_PARTITION variable=outputs.v type=complete dim=0
    windows: for (uint32_t w = 0; w < pixels * N_WINDOWS; w++) {
        output_group_loop: for (int output_group = 0; output_group < G_OUT; output_group++) {
            input_group_loop: for (int input_group = 0; input_group < G_IN; input_group++) {
                #pragma HLS PIPELINE II=1
                if (output_group == 0 && input_group == 0) window = in.read();
                for (int p = 0; p < N_PPOS; p++) {
                    #pragma HLS UNROLL
                    // This input group's channels of position p's window.
                    IN_T taps[KERNEL_SIZE][CHP_IN];
                    for (int k = 0; k < KERNEL_SIZE; k++)
                        for (int i = 0; i < CHP_IN; i++)
                            for (int group = 0; group < G_IN; group++) {
                                #pragma HLS UNROLL
                                if (group == input_group) taps[k][i] = window.v[p + k][group * CHP_IN + i];
                            }
                    sum_t part[CHP_OUT];
                    if (PACKED) {
                        for (int pair = 0; pair < CHP_OUT / 2; pair++) {
                            #pragma HLS UNROLL
                            sum_t low = 0, high = 0;
                            for (int first = 0; first < TAPS; first += PACK_GROUP) {
                                #pragma HLS UNROLL
                                packed_sum_t sum = 0;
                                for (int tap = first; tap < first + PACK_GROUP; tap++) {
                                    #pragma HLS UNROLL
                                    sum += packed_mul<PACK_SHIFT>(packed[output_group * G_IN + input_group][pair][tap],
                                                                  taps[tap % KERNEL_SIZE][tap / KERNEL_SIZE]);
                                }
                                unpack_add<PACK_SHIFT>(sum, low, high);
                            }
                            part[2 * pair] = low;
                            part[2 * pair + 1] = high;
                        }
                    } else {
                        for (int j = 0; j < CHP_OUT; j++) {
                            #pragma HLS UNROLL
                            part[j] = 0;
                            for (int tap = 0; tap < TAPS; tap++) {
                                #pragma HLS UNROLL
                                part[j] += mul<DSP, sum_t>(taps[tap % KERNEL_SIZE][tap / KERNEL_SIZE], weight[output_group * G_IN + input_group][j][tap]);
                            }
                        }
                    }
                    for (int j = 0; j < CHP_OUT; j++) {
                        #pragma HLS UNROLL
                        iterating_sum[p][j] = (input_group == 0 ? bias[output_group][j] : iterating_sum[p][j]) + part[j];
                        // Indexed by output_group, not a loop with "if (gg == output_group)": Apple clang 15
                        // at -O2 (its SLP vectorizer) got that form wrong.
                        if (input_group == G_IN - 1)
                            outputs.v[p][output_group * CHP_OUT + j] = requant_relu8<ROUND_BITS, ACT_MAX>(iterating_sum[p][j]);
                    }
                }
                if (output_group == G_OUT - 1 && input_group == G_IN - 1) out.write(outputs);
            }
        }
    }
}

// conv1d's outputs to the pooled map the next layer reads: MaxPool1d(2) over the
// first 2 x POOLED_LENGTH positions. Each window's positions are shifted in at the
// end of a register array; after a pixel's last window the map goes out.
template<int N_OUTPOS, int N_PPOS, int CHANNELS, int POOLED_LENGTH>
void pool_to_map(hls::stream<map_t<uact_t, N_PPOS, CHANNELS> >& in,
                 hls::stream<map_t<uact_t, POOLED_LENGTH, CHANNELS> >& out, int height, int width) {
    constexpr int N_WINDOWS = (N_OUTPOS + N_PPOS - 1) / N_PPOS;
    constexpr int HELD = N_WINDOWS * N_PPOS;
    static_assert(2 * POOLED_LENGTH <= HELD, "enough positions");
    uact_t conv[HELD][CHANNELS];
    #pragma HLS ARRAY_PARTITION variable=conv type=complete dim=0
    const uint32_t pixels = pixel_count(height, width);
    pixel: for (uint32_t px = 0; px < pixels; px++) {
        window: for (int w = 0; w < N_WINDOWS; w++) {
            #pragma HLS PIPELINE II=1
            const map_t<uact_t, N_PPOS, CHANNELS> value = in.read();
            for (int pos = 0; pos < HELD; pos++)
                for (int ch = 0; ch < CHANNELS; ch++) {
                    #pragma HLS UNROLL
                    conv[pos][ch] = pos < HELD - N_PPOS ? conv[pos + N_PPOS < HELD ? pos + N_PPOS : 0][ch]
                                                           : value.v[pos >= HELD - N_PPOS ? pos - (HELD - N_PPOS) : 0][ch];
                }
            if (w == N_WINDOWS - 1) {
                map_t<uact_t, POOLED_LENGTH, CHANNELS> pooled;
                for (int pos = 0; pos < POOLED_LENGTH; pos++)
                    for (int ch = 0; ch < CHANNELS; ch++) {
                        #pragma HLS UNROLL
                        const uact_t a = conv[2 * pos][ch], b = conv[2 * pos + 1][ch];
                        pooled.v[pos][ch] = a > b ? a : b;
                    }
                out.write(pooled);
            }
        }
    }
}

// MaxPool1d(2) to a stream of positions, one out a cycle at most: conv1d's
// outputs one position a window (each second window sends a pooled position) or
// two (each window sends one).
template<int N_OUTPOS, int N_PPOS, int CHANNELS>
void pool1d(hls::stream<map_t<uact_t, N_PPOS, CHANNELS> >& in, hls::stream<vec_t<uact_t, CHANNELS> >& out,
            int height, int width) {
    static_assert(N_PPOS == 1 || N_PPOS == 2, "one or two positions a window");
    static_assert(N_OUTPOS % 2 == 0, "whole pairs");
    const uint32_t pixels = pixel_count(height, width);
    uact_t even[CHANNELS];
    #pragma HLS ARRAY_PARTITION variable=even type=complete
    window: for (uint32_t w = 0; w < pixels * (N_OUTPOS / N_PPOS); w++) {
        #pragma HLS PIPELINE II=1
        const map_t<uact_t, N_PPOS, CHANNELS> value = in.read();
        const bool second = N_PPOS == 2 || w % 2 == 1;   // the pair's second position is here
        vec_t<uact_t, CHANNELS> pooled;
        for (int ch = 0; ch < CHANNELS; ch++) {
            #pragma HLS UNROLL
            const uact_t a = N_PPOS == 2 ? value.v[0][ch] : even[ch], b = value.v[N_PPOS - 1][ch];
            pooled.v[ch] = a > b ? a : b;
            if (!second) even[ch] = value.v[0][ch];
        }
        if (second) out.write(pooled);
    }
}

// Flatten (channel-major, as torch.flatten) and the dense layer, CHP_IN
// features a cycle. Out: the scores, shifted left by OUT_SHIFT to their fraction bits.
template<int LENGTH, int CHANNELS, int CLASSES, int CHP_IN, int BIAS_SHIFT, int OUT_SHIFT,
         const weight_t (&WEIGHT)[CLASSES][LENGTH * CHANNELS], const weight_t (&BIAS)[CLASSES], bool DSP>
void dense_map(hls::stream<map_t<uact_t, LENGTH, CHANNELS> >& in, hls::stream<vec_t<sum_t, CLASSES> >& out,
               int height, int width) {
    constexpr int FEATURES = LENGTH * CHANNELS, G_IN = FEATURES / CHP_IN;
    weight_t weight[G_IN][CLASSES][CHP_IN];
    #pragma HLS ARRAY_PARTITION variable=weight type=complete dim=2
    #pragma HLS ARRAY_PARTITION variable=weight type=complete dim=3
    load_w: for (int s = 0; s < G_IN; s++)
        for (int c = 0; c < CLASSES; c++)
            for (int i = 0; i < CHP_IN; i++) {
                #pragma HLS PIPELINE II=1
                weight[s][c][i] = WEIGHT[c][s * CHP_IN + i];
            }

    const uint32_t pixels = pixel_count(height, width);
    uact_t flat[FEATURES];
    #pragma HLS ARRAY_PARTITION variable=flat type=complete
    sum_t sums[CLASSES];
    #pragma HLS ARRAY_PARTITION variable=sums type=complete
    int s = 0;
    step: for (uint32_t t = 0; t < pixels * G_IN; t++) {
        #pragma HLS PIPELINE II=1
        if (s == 0) {
            const map_t<uact_t, LENGTH, CHANNELS> map = in.read();
            for (int ch = 0; ch < CHANNELS; ch++)
                for (int pos = 0; pos < LENGTH; pos++) {
                    #pragma HLS UNROLL
                    flat[ch * LENGTH + pos] = map.v[pos][ch];
                }
        } else {
            for (int f = 0; f < FEATURES - CHP_IN; f++) {
                #pragma HLS UNROLL
                flat[f] = flat[f + CHP_IN];
            }
        }
        for (int c = 0; c < CLASSES; c++) {
            #pragma HLS UNROLL
            sum_t part = 0;
            for (int i = 0; i < CHP_IN; i++) {
                #pragma HLS UNROLL
                part += mul<DSP, sum_t>(flat[i], weight[s][c][i]);
            }
            sums[c] = (s == 0 ? (sum_t)BIAS[c] * ((sum_t)1 << BIAS_SHIFT) : sums[c]) + part;
        }
        if (s == G_IN - 1) {
            vec_t<sum_t, CLASSES> scores;
            for (int c = 0; c < CLASSES; c++) {
                #pragma HLS UNROLL
                scores.v[c] = sums[c] * ((sum_t)1 << OUT_SHIFT);
            }
            out.write(scores);
            s = 0;
        } else {
            s++;
        }
    }
}

// Flatten (channel-major, as torch.flatten) and the dense layer on positions
// arriving one at a time, CHP_IN channels a cycle. Out: the scores,
// shifted left by OUT_SHIFT, as dense_map.
template<int LENGTH, int CHANNELS, int CLASSES, int CHP_IN, int BIAS_SHIFT, int OUT_SHIFT,
         const weight_t (&WEIGHT)[CLASSES][LENGTH * CHANNELS], const weight_t (&BIAS)[CLASSES], bool DSP>
void dense_positions(hls::stream<vec_t<uact_t, CHANNELS> >& in, hls::stream<vec_t<sum_t, CLASSES> >& out,
                     int height, int width) {
    constexpr int STEPS_PER_POSITION = CHANNELS / CHP_IN, G_IN = LENGTH * STEPS_PER_POSITION;
    weight_t weight[G_IN][CLASSES][CHP_IN];
    #pragma HLS ARRAY_PARTITION variable=weight type=complete dim=2
    #pragma HLS ARRAY_PARTITION variable=weight type=complete dim=3
    load_w: for (int s = 0; s < G_IN; s++)
        for (int c = 0; c < CLASSES; c++)
            for (int i = 0; i < CHP_IN; i++) {
                #pragma HLS PIPELINE II=1
                const int pos = s / STEPS_PER_POSITION, ch = (s % STEPS_PER_POSITION) * CHP_IN + i;
                weight[s][c][i] = WEIGHT[c][ch * LENGTH + pos];
            }

    const uint32_t pixels = pixel_count(height, width);
    uact_t channels[CHANNELS];
    #pragma HLS ARRAY_PARTITION variable=channels type=complete
    sum_t sums[CLASSES];
    #pragma HLS ARRAY_PARTITION variable=sums type=complete
    int s = 0;
    step: for (uint32_t t = 0; t < pixels * G_IN; t++) {
        #pragma HLS PIPELINE II=1
        if (s % STEPS_PER_POSITION == 0) {
            const vec_t<uact_t, CHANNELS> value = in.read();
            for (int ch = 0; ch < CHANNELS; ch++) {
                #pragma HLS UNROLL
                channels[ch] = value.v[ch];
            }
        } else {
            for (int ch = 0; ch < CHANNELS - CHP_IN; ch++) {
                #pragma HLS UNROLL
                channels[ch] = channels[ch + CHP_IN];
            }
        }
        for (int c = 0; c < CLASSES; c++) {
            #pragma HLS UNROLL
            sum_t part = 0;
            for (int i = 0; i < CHP_IN; i++) {
                #pragma HLS UNROLL
                part += mul<DSP, sum_t>(channels[i], weight[s][c][i]);
            }
            sums[c] = (s == 0 ? (sum_t)BIAS[c] * ((sum_t)1 << BIAS_SHIFT) : sums[c]) + part;
        }
        if (s == G_IN - 1) {
            vec_t<sum_t, CLASSES> scores;
            for (int c = 0; c < CLASSES; c++) {
                #pragma HLS UNROLL
                scores.v[c] = sums[c] * ((sum_t)1 << OUT_SHIFT);
            }
            out.write(scores);
            s = 0;
        } else {
            s++;
        }
    }
}
