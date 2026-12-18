#pragma once

#include <type_traits>
#include "fixed_point.hpp"
#include "dsp_pack.hpp"
#include "patch_grid.hpp"

// A 3x3 conv for a chip short of flip-flops: the window lives in memory, not
// registers. The same streams and answers as conv3x3_tiled. The last three
// input rows are three memories (row r in memory r mod 3); a step reads one
// window column for CHP_IN channels and uses TAPS_PER_STEP of its taps
// (3: the column, 1: one tap) times CHP_OUT output channels.
//
// The input pixel is written to its row's memory a group a step. The window's
// centre trails the input by a row and two pixels, so a memory's write and
// read never meet. Taps outside the image are zeroed by the centre's position.
//
// IN_T: the input activations' type, int16 or uint8, multiplied as it is.
// PACKED: two multiplies per DSP (dsp_pack.hpp), as conv3x3_tiled's: 8-bit inputs,
// output channels 2j and 2j + 1 share every tap, so TAPS_PER_STEP x CHP_IN x CHP_OUT / 2 DSPs; a pair's
// TAPS_PER_STEP x CHP_IN products in groups of pack_group (uint8 on the
// DSP48E1: 1, each product split on its own). PACK_SHIFT: the kernel's DSP_PACK_SHIFT.

// A step's weights: CHP_OUT rows, or packed a row a pair (2j + 1's above 2j's,
// packed once at load, never next to the multiply).
template<int CHP_IN, int CHP_OUT, int TAPS_PER_STEP, bool PACKED = false, int PACK_SHIFT = 16>
struct tiled_ram_word_t {
    typename std::conditional<PACKED, packed_weight_t<PACK_SHIFT>, weight_t>::type
        v[PACKED ? CHP_OUT / 2 : CHP_OUT][CHP_IN][TAPS_PER_STEP];
};

template<int MAP_HEIGHT, int MAP_WIDTH, int IN_CHANNELS, int OUT_CHANNELS, int CHP_IN, int CHP_OUT,
         int TAPS_PER_STEP, activation A, int ROUND_BITS, bool DSP, bool PACKED, int PACK_SHIFT, typename IN_T>
void conv3x3_tiled_ram_patch(
    hls::stream<vec_t<IN_T, IN_CHANNELS> >& in,
    const tiled_ram_word_t<CHP_IN, CHP_OUT, TAPS_PER_STEP, PACKED, PACK_SHIFT>
        weight[(OUT_CHANNELS / CHP_OUT) * (IN_CHANNELS / CHP_IN) * (9 / TAPS_PER_STEP)],
    const sum_t bias[OUT_CHANNELS / CHP_OUT][CHP_OUT],
    hls::stream<vec_t<typename conv_out<A, ROUND_BITS>::type, OUT_CHANNELS> >& out) {
    constexpr int G_IN = IN_CHANNELS / CHP_IN, G_OUT = OUT_CHANNELS / CHP_OUT;
    constexpr int N_TAP_STEPS = 9 / TAPS_PER_STEP, STEPS_PER_PIXEL = G_OUT * G_IN * N_TAP_STEPS;
    constexpr int PIXELS = MAP_HEIGHT * MAP_WIDTH, LAG = MAP_WIDTH + 2;
    constexpr int ROWS = PACKED ? CHP_OUT / 2 : CHP_OUT;
    constexpr int TAPS = TAPS_PER_STEP * CHP_IN, PACK_GROUP = pack_group<PACK_SHIFT, input_max<IN_T>()>();
    static_assert(!PACKED || ((std::is_same<IN_T, uact_t>::value || std::is_same<IN_T, act8_t>::value)
                              && CHP_OUT % 2 == 0),
                  "packed: 8-bit inputs and whole pairs of output channels");
    typedef typename conv_out<A, ROUND_BITS>::type out_t;

    // [row memory][channel lane][column * G_IN + group]: plain arrays. A local
    // struct packed with AGGREGATE made Vitis HLS 2025.2 crash; reshaping the lanes
    // into one word made each lane's write its own cycle, 5-13x slower.
    IN_T row_memories[3][CHP_IN][MAP_WIDTH * G_IN];
    #pragma HLS ARRAY_PARTITION variable=row_memories type=complete dim=1
    #pragma HLS ARRAY_PARTITION variable=row_memories type=complete dim=2
    IN_T pixel_in[IN_CHANNELS];
    #pragma HLS ARRAY_PARTITION variable=pixel_in type=complete
    out_t outputs[OUT_CHANNELS];
    #pragma HLS ARRAY_PARTITION variable=outputs type=complete
    sum_t iterating_sum[CHP_OUT];
    #pragma HLS ARRAY_PARTITION variable=iterating_sum type=complete

    int in_col = 0, in_memory = 0;   // the input's column and its row's memory
    int y = 0, x = 0;                // the window's centre
    int top_memory = 2;              // the memory of the row above the centre
    // Counters, not tap / 3 and tap % 3, which HLS built as a 36-cycle divider.
    int output_group = 0, input_group = 0, tap_col = 0, tap_row = 0, word_address = 0;
    int inputs = 0;                  // input pixels so far, the last W + 2 without input

    conv: for (int t = 0; t < (PIXELS + LAG) * STEPS_PER_PIXEL; t++) {
        #pragma HLS PIPELINE II=1
        #pragma HLS DEPENDENCE variable=row_memories type=inter false
        const bool first_tap = tap_col == 0 && (TAPS_PER_STEP == 3 || tap_row == 0);
        const bool last_tap = tap_col == 2 && (TAPS_PER_STEP == 3 || tap_row == 2);
        const bool first_step = output_group == 0 && input_group == 0 && first_tap;
        const bool last_input = input_group == G_IN - 1 && last_tap;
        const bool last_step = output_group == G_OUT - 1 && last_input;
        const bool have = inputs < PIXELS;

        if (first_step && have) {
            const vec_t<IN_T, IN_CHANNELS> pixel = in.read();
            for (int ch = 0; ch < IN_CHANNELS; ch++) {
                #pragma HLS UNROLL
                pixel_in[ch] = pixel.v[ch];
            }
        }
        if (output_group == 0 && first_tap && have) {
            // Each memory has one write at a fixed place; the run-time choice is which runs.
            for (int i = 0; i < CHP_IN; i++) {
                #pragma HLS UNROLL
                const IN_T value = pixel_in[(G_IN == 1 ? 0 : input_group * CHP_IN) + i];
                for (int m = 0; m < 3; m++) {
                    #pragma HLS UNROLL
                    if (in_memory == m) row_memories[m][i][in_col * G_IN + input_group] = value;
                }
            }
        }

        if (inputs >= LAG) {
            const int col = x + tap_col - 1;
            const int address = (col < 0 ? 0 : col > MAP_WIDTH - 1 ? MAP_WIDTH - 1 : col) * G_IN + input_group;
            IN_T from_rows[3][CHP_IN];
            #pragma HLS ARRAY_PARTITION variable=from_rows type=complete dim=0
            for (int m = 0; m < 3; m++) {
                #pragma HLS UNROLL
                for (int i = 0; i < CHP_IN; i++) {
                    #pragma HLS UNROLL
                    from_rows[m][i] = row_memories[m][i][address];
                }
            }
            const bool row_inside[3] = {y > 0, true, y < MAP_HEIGHT - 1};
            const bool col_inside = (tap_col != 0 || x > 0) && (tap_col != 2 || x < MAP_WIDTH - 1);
            // Rows y - 1, y, y + 1 are in memories top_memory, + 1, + 2 (mod 3).
            IN_T taps[TAPS_PER_STEP][CHP_IN];
            #pragma HLS ARRAY_PARTITION variable=taps type=complete dim=0
            for (int r = 0; r < TAPS_PER_STEP; r++) {
                #pragma HLS UNROLL
                const int kernel_y = TAPS_PER_STEP == 3 ? r : tap_row;
                const int m = top_memory + kernel_y >= 3 ? top_memory + kernel_y - 3 : top_memory + kernel_y;
                for (int i = 0; i < CHP_IN; i++) {
                    #pragma HLS UNROLL
                    const IN_T value = m == 0 ? from_rows[0][i] : m == 1 ? from_rows[1][i] : from_rows[2][i];
                    taps[r][i] = (row_inside[kernel_y] && col_inside) ? value : (IN_T)0;
                }
            }
            const tiled_ram_word_t<CHP_IN, CHP_OUT, TAPS_PER_STEP, PACKED, PACK_SHIFT> word =
                weight[word_address];
            // This step's sum for each output channel of the group.
            sum_t sums[CHP_OUT];
            #pragma HLS ARRAY_PARTITION variable=sums type=complete
            if (PACKED) {
                for (int pair = 0; pair < ROWS; pair++) {
                    #pragma HLS UNROLL
                    sum_t low = 0, high = 0;
                    for (int first = 0; first < TAPS; first += PACK_GROUP) {
                        #pragma HLS UNROLL
                        packed_sum_t sum = 0;
                        for (int k = first; k < first + PACK_GROUP && k < TAPS; k++) {
                            #pragma HLS UNROLL
                            const int r = k / CHP_IN, i = k % CHP_IN;
                            sum += packed_mul<PACK_SHIFT>(word.v[pair][i][r], taps[r][i]);
                        }
                        unpack_add<PACK_SHIFT>(sum, low, high);
                    }
                    sums[2 * pair] = low;
                    sums[2 * pair + 1] = high;
                }
            } else {
                for (int j = 0; j < ROWS; j++) {
                    #pragma HLS UNROLL
                    sum_t sum = 0;
                    for (int r = 0; r < TAPS_PER_STEP; r++) {
                        #pragma HLS UNROLL
                        for (int i = 0; i < CHP_IN; i++) {
                            #pragma HLS UNROLL
                            sum += mul<DSP, sum_t>(taps[r][i], word.v[j][i][r]);
                        }
                    }
                    sums[j] = sum;
                }
            }
            for (int j = 0; j < CHP_OUT; j++) {
                #pragma HLS UNROLL
                const sum_t total = (input_group == 0 && first_tap ? bias[output_group][j] : iterating_sum[j]) + sums[j];
                iterating_sum[j] = total;
                const out_t done = conv_out<A, ROUND_BITS>::of(total);
                for (int group = 0; group < G_OUT; group++) {
                    #pragma HLS UNROLL
                    if (last_input && output_group == group) outputs[group * CHP_OUT + j] = done;
                }
            }
            if (last_step) {
                vec_t<out_t, OUT_CHANNELS> pixel_out;
                for (int c = 0; c < OUT_CHANNELS; c++) {
                    #pragma HLS UNROLL
                    pixel_out.v[c] = outputs[c];
                }
                out.write(pixel_out);
            }
        }

        // Next: the window's taps, then the input group, the output group, the pixel.
        word_address = last_step ? 0 : word_address + 1;
        if (tap_col < 2) {
            tap_col++;
        } else if (TAPS_PER_STEP == 1 && tap_row < 2) {
            tap_col = 0;
            tap_row++;
        } else {
            tap_col = 0;
            tap_row = 0;
            if (input_group < G_IN - 1) {
                input_group++;
            } else {
                input_group = 0;
                if (!last_step) {
                    output_group++;
                } else {
                    output_group = 0;
                    if (in_col < MAP_WIDTH - 1) in_col++;
                    else { in_col = 0; in_memory = in_memory == 2 ? 0 : in_memory + 1; }
                    if (inputs >= LAG) {
                        if (x < MAP_WIDTH - 1) x++;
                        else { x = 0; top_memory = top_memory == 2 ? 0 : top_memory + 1; y = y < MAP_HEIGHT - 1 ? y + 1 : 0; }
                    }
                    inputs++;
                }
            }
        }
    }
}

// The weights a word a step, in the order the steps take them; nested loops, so
// no dividers even at load time. Packed, channel 2j + 1's above 2j's.
template<int IN_CHANNELS, int OUT_CHANNELS, int CHP_IN, int CHP_OUT, int TAPS_PER_STEP, int BIAS_SHIFT,
         const weight_t (&WEIGHT)[OUT_CHANNELS][IN_CHANNELS][3][3], const weight_t (&BIAS)[OUT_CHANNELS],
         bool PACKED, int PACK_SHIFT>
void load_tiled_ram_weights(
    tiled_ram_word_t<CHP_IN, CHP_OUT, TAPS_PER_STEP, PACKED, PACK_SHIFT>
        weight[(OUT_CHANNELS / CHP_OUT) * (IN_CHANNELS / CHP_IN) * (9 / TAPS_PER_STEP)],
    sum_t bias[OUT_CHANNELS / CHP_OUT][CHP_OUT]) {
    constexpr int G_IN = IN_CHANNELS / CHP_IN, N_TAP_STEPS = 9 / TAPS_PER_STEP;
    constexpr int ROWS = PACKED ? CHP_OUT / 2 : CHP_OUT;
    int step = 0;
    load_w: for (int output_group = 0; output_group < OUT_CHANNELS / CHP_OUT; output_group++)
        for (int input_group = 0; input_group < G_IN; input_group++)
            for (int tap = 0; tap < N_TAP_STEPS; tap++) {
                #pragma HLS PIPELINE
                tiled_ram_word_t<CHP_IN, CHP_OUT, TAPS_PER_STEP, PACKED, PACK_SHIFT> word;
                for (int j = 0; j < ROWS; j++) {
                    #pragma HLS UNROLL
                    for (int i = 0; i < CHP_IN; i++) {
                        #pragma HLS UNROLL
                        for (int r = 0; r < TAPS_PER_STEP; r++) {
                            #pragma HLS UNROLL
                            // A column a step: rows 0-2 of column tap. A tap a step: row tap / 3, column tap % 3.
                            const int kernel_y = TAPS_PER_STEP == 3 ? r : tap >= 6 ? 2 : tap >= 3 ? 1 : 0;
                            const int kernel_x = TAPS_PER_STEP == 3 ? tap : tap - 3 * kernel_y;
                            const int in_ch = input_group * CHP_IN + i;
                            if (PACKED) {
                                const int low = PACKED ? output_group * CHP_OUT + 2 * j : 0;   // in range either way
                                word.v[j][i][r] = pack_weights<PACK_SHIFT>(WEIGHT[low + 1][in_ch][kernel_y][kernel_x],
                                                                           WEIGHT[low][in_ch][kernel_y][kernel_x]);
                            } else {
                                word.v[j][i][r] = WEIGHT[output_group * CHP_OUT + j][in_ch][kernel_y][kernel_x];
                            }
                        }
                    }
                }
                weight[step] = word;
                step++;
            }
    load_b: for (int o = 0; o < OUT_CHANNELS; o++) {
        #pragma HLS PIPELINE II=1
        bias[o / CHP_OUT][o % CHP_OUT] = (sum_t)BIAS[o] * ((sum_t)1 << BIAS_SHIFT);
    }
}

// PACKED, PACK_SHIFT, IN_T: see conv3x3_tiled_ram_patch (IN_T follows from in).
template<int PATCH_HEIGHT, int PATCH_WIDTH, int MAP_HEIGHT, int MAP_WIDTH, int IN_CHANNELS, int OUT_CHANNELS,
         int CHP_IN, int CHP_OUT, int BIAS_SHIFT,
         const weight_t (&WEIGHT)[OUT_CHANNELS][IN_CHANNELS][3][3], const weight_t (&BIAS)[OUT_CHANNELS], bool DSP,
         int TAPS_PER_STEP, activation A, int ROUND_BITS, bool PACKED = false, int PACK_SHIFT = 16,
         typename IN_T = act_t>
void conv3x3_tiled_ram(hls::stream<vec_t<IN_T, IN_CHANNELS> >& in,
                       hls::stream<vec_t<typename conv_out<A, ROUND_BITS>::type, OUT_CHANNELS> >& out,
                       int height, int width) {
    constexpr int STEPS_PER_PIXEL = (OUT_CHANNELS / CHP_OUT) * (IN_CHANNELS / CHP_IN) * (9 / TAPS_PER_STEP);
    tiled_ram_word_t<CHP_IN, CHP_OUT, TAPS_PER_STEP, PACKED, PACK_SHIFT> weight[STEPS_PER_PIXEL];
    #pragma HLS AGGREGATE variable=weight compact=bit
    #pragma HLS BIND_STORAGE variable=weight type=ram_2p impl=bram
    sum_t bias[OUT_CHANNELS / CHP_OUT][CHP_OUT];
    #pragma HLS ARRAY_PARTITION variable=bias type=complete dim=2
    load_tiled_ram_weights<IN_CHANNELS, OUT_CHANNELS, CHP_IN, CHP_OUT, TAPS_PER_STEP, BIAS_SHIFT,
                           WEIGHT, BIAS, PACKED, PACK_SHIFT>(weight, bias);
    const int patches = patch_count<PATCH_HEIGHT, PATCH_WIDTH>(height, width);
    patches: for (int k = 0; k < patches; k++) {
        conv3x3_tiled_ram_patch<MAP_HEIGHT, MAP_WIDTH, IN_CHANNELS, OUT_CHANNELS, CHP_IN, CHP_OUT,
                                TAPS_PER_STEP, A, ROUND_BITS, DSP, PACKED, PACK_SHIFT>(in, weight, bias, out);
    }
}
