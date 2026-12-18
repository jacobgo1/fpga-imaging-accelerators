#pragma once

#include <type_traits>
#include "fixed_point.hpp"
#include "dsp_pack.hpp"
#include "window3x3.hpp"
#include "patch_grid.hpp"

// A same-padded 3x3 conv of one map, streamed: pixels in raster order in, their
// outputs out, the same order. Two rows of input are kept on chip (the line buffer), the window in
// registers; its centre trails the input by a row and a pixel, so the loop runs
// W + 1 pixels past the last input, and taps outside the map are zeroed by the
// centre's position.
//
// Sized for any time a pixel: a step is the whole window for CHP_IN input
// channels times CHP_OUT output channels (CHP_IN = IN_CHANNELS for a
// small layer); a pixel takes G_OUT x G_IN steps, output group outer.
// Out the sums, or with activation::relu ReLU'd and rounded off ROUND_BITS bits
// to activations, so no ReLU module is needed after it.
//
// The input stream's width says how a pixel comes in: all its channels in one word
// (IN_CHANNELS wide, read at the pixel's first step), or, for a first layer of many
// bands (from pixel_buffer), G_IN chunks of CHP_IN, one a step of the
// first output group, the step that first uses it. Chunked, IN_CHANNELS need not
// divide: the last chunk's channels past it get zero weights.
//
// IN_T: the input activations' type, int16, int8 or uint8, multiplied as it is.
// PACKED: two multiplies per DSP (dsp_pack.hpp), 8-bit inputs only: int8 in
// -127 .. 127 or uint8. Output channels 2j and 2j + 1 of a step share every
// activation, so a pair's CHP_IN x 9 products go in groups of pack_group
// (int8 8, uint8 4 on the DSP48E2; 2 and 1 on the DSP48E1), the last one shorter
// when they do not divide; each group's sum is split into the two channels.
// PACK_SHIFT: the chip's packing (the kernel's DSP_PACK_SHIFT).
//
// The weights are one wide memory word a step: few memories a layer, since a
// thousand small ones made sp_unet_large_opt too congested to route. HLS packs a
// word at most 4096 bits wide, so a wider one is kept as a few slices of its input
// channels, a memory each (tiled_slices).

// Input groups a pixel, the last one padded.
constexpr int tiled_groups(int channels, int per_cycle) { return (channels + per_cycle - 1) / per_cycle; }

template<int CHP_IN, int CHP_OUT>
struct tiled_word_t {
    weight_t v[CHP_OUT][CHP_IN][3][3];
};

// Packed: channel 2j + 1's weight above 2j's, packed once at load, never next to the
// multiply (see dsp_pack.hpp).
template<int CHP_IN, int CHP_OUT, int SHIFT>
struct tiled_packed_word_t {
    packed_weight_t<SHIFT> v[CHP_OUT / 2][CHP_IN][3][3];
};

template<bool PACKED, int CHP_IN, int CHP_OUT, int SHIFT>
struct tiled_word_of {
    typedef tiled_word_t<CHP_IN, CHP_OUT> type;
};
template<int CHP_IN, int CHP_OUT, int SHIFT>
struct tiled_word_of<true, CHP_IN, CHP_OUT, SHIFT> {
    typedef tiled_packed_word_t<CHP_IN, CHP_OUT, SHIFT> type;
};

// The most input channels a slice of BITS_PER_INPUT bits each can hold within HLS's
// 4096-bit word, dividing CHP_IN so the slices are alike.
constexpr int tiled_slice_inputs(int chp_in, int bits_per_input) {
    int best = 1;
    for (int d = 1; d <= chp_in; d++)
        if (chp_in % d == 0 && d * bits_per_input <= 4096) best = d;
    return best;
}

// A step's word as SLICES memories: slice s holds input channels
// s * IN_PER_SLICE .. (s + 1) * IN_PER_SLICE - 1. One slice when the word fits.
template<bool PACKED, int CHP_IN, int CHP_OUT, int SHIFT>
struct tiled_slices {
    static constexpr int ROWS = PACKED ? CHP_OUT / 2 : CHP_OUT;
    static constexpr int WEIGHT_BITS = PACKED ? SHIFT + 9 : 8;
    static constexpr int IN_PER_SLICE = tiled_slice_inputs(CHP_IN, ROWS * 9 * WEIGHT_BITS);
    static constexpr int SLICES = CHP_IN / IN_PER_SLICE;
    typedef typename tiled_word_of<PACKED, CHP_IN, CHP_OUT, SHIFT>::type word_t;
    typedef typename tiled_word_of<PACKED, IN_PER_SLICE, CHP_OUT, SHIFT>::type slice_t;
};

// A step's word from its slices, and back; every index a constant, so only wires.
template<typename S>
typename S::word_t tiled_gather(const typename S::slice_t slices[S::SLICES]) {
    #pragma HLS INLINE
    typename S::word_t word;
    for (int j = 0; j < S::ROWS; j++)
        for (int i = 0; i < S::SLICES * S::IN_PER_SLICE; i++)
            for (int kernel_y = 0; kernel_y < 3; kernel_y++)
                for (int kernel_x = 0; kernel_x < 3; kernel_x++) {
                    #pragma HLS UNROLL
                    word.v[j][i][kernel_y][kernel_x] = slices[i / S::IN_PER_SLICE].v[j][i % S::IN_PER_SLICE][kernel_y][kernel_x];
                }
    return word;
}
template<typename S>
void tiled_scatter(const typename S::word_t& word, typename S::slice_t slices[S::SLICES]) {
    #pragma HLS INLINE
    for (int s = 0; s < S::SLICES; s++) {
        #pragma HLS UNROLL
        typename S::slice_t slice;
        for (int j = 0; j < S::ROWS; j++)
            for (int i = 0; i < S::IN_PER_SLICE; i++)
                for (int kernel_y = 0; kernel_y < 3; kernel_y++)
                    for (int kernel_x = 0; kernel_x < 3; kernel_x++) {
                        #pragma HLS UNROLL
                        slice.v[j][i][kernel_y][kernel_x] = word.v[j][s * S::IN_PER_SLICE + i][kernel_y][kernel_x];
                    }
        slices[s] = slice;
    }
}

// A tap of a step's word. Each mode has its own word, so both branches of the step
// compile for either; the other mode's tap is never used.
template<int CHP_IN, int CHP_OUT>
weight_t plain_tap(const tiled_word_t<CHP_IN, CHP_OUT>& w, int j, int i, int kernel_y, int kernel_x) {
    #pragma HLS INLINE
    return w.v[j][i][kernel_y][kernel_x];
}
template<int CHP_IN, int CHP_OUT, int SHIFT>
weight_t plain_tap(const tiled_packed_word_t<CHP_IN, CHP_OUT, SHIFT>&, int, int, int, int) {
    #pragma HLS INLINE
    return 0;
}
template<int SHIFT, int CHP_IN, int CHP_OUT>
packed_weight_t<SHIFT> packed_tap(const tiled_packed_word_t<CHP_IN, CHP_OUT, SHIFT>& w,
                                  int pair, int i, int kernel_y, int kernel_x) {
    #pragma HLS INLINE
    return w.v[pair][i][kernel_y][kernel_x];
}
template<int SHIFT, int CHP_IN, int CHP_OUT>
packed_weight_t<SHIFT> packed_tap(const tiled_word_t<CHP_IN, CHP_OUT>&, int, int, int, int) {
    #pragma HLS INLINE
    return 0;
}

// ... and its setters, for the load.
template<int CHP_IN, int CHP_OUT>
void set_plain_tap(tiled_word_t<CHP_IN, CHP_OUT>& w, int j, int i, int kernel_y, int kernel_x, weight_t value) {
    #pragma HLS INLINE
    w.v[j][i][kernel_y][kernel_x] = value;
}
template<int CHP_IN, int CHP_OUT, int SHIFT>
void set_plain_tap(tiled_packed_word_t<CHP_IN, CHP_OUT, SHIFT>&, int, int, int, int, weight_t) {}
template<int SHIFT, int CHP_IN, int CHP_OUT>
void set_packed_tap(tiled_packed_word_t<CHP_IN, CHP_OUT, SHIFT>& w, int pair, int i, int kernel_y, int kernel_x,
                    packed_weight_t<SHIFT> value) {
    #pragma HLS INLINE
    w.v[pair][i][kernel_y][kernel_x] = value;
}
template<int SHIFT, int CHP_IN, int CHP_OUT>
void set_packed_tap(tiled_word_t<CHP_IN, CHP_OUT>&, int, int, int, int, packed_weight_t<SHIFT>) {}

// Output channel j of the step's group done with this step's sum: added to the bias
// or the earlier input groups' sums, and rounded as its output group finishes
// (CHP_OUT rounding units, not OUT_CHANNELS).
template<int G_OUT, int G_IN, int CHP_OUT, int OUT_CHANNELS, activation A, int ROUND_BITS>
void accumulate_and_activate(int j, sum_t sum, int output_group, int input_group, const sum_t bias[G_OUT][CHP_OUT],
                  sum_t iterating_sum[CHP_OUT], typename conv_out<A, ROUND_BITS>::type outputs[OUT_CHANNELS]) {
    #pragma HLS INLINE
    const sum_t total = (input_group == 0 ? bias[output_group][j] : iterating_sum[j]) + sum;
    iterating_sum[j] = total;
    const typename conv_out<A, ROUND_BITS>::type done = conv_out<A, ROUND_BITS>::of(total);
    for (int g = 0; g < G_OUT; g++) {
        #pragma HLS UNROLL
        if (input_group == G_IN - 1 && output_group == g) outputs[g * CHP_OUT + j] = done;
    }
}

template<int MAP_HEIGHT, int MAP_WIDTH, int IN_CHANNELS, int OUT_CHANNELS, int CHP_IN, int CHP_OUT,
         activation A, int ROUND_BITS, bool DSP, bool PACKED, int PACK_SHIFT, typename IN_T, int IN_WIDTH>
void conv3x3_tiled_patch(
    hls::stream<vec_t<IN_T, IN_WIDTH> >& in,
    const typename tiled_slices<PACKED, CHP_IN, CHP_OUT, PACK_SHIFT>::slice_t
        weight[(OUT_CHANNELS / CHP_OUT) * tiled_groups(IN_CHANNELS, CHP_IN)]
              [tiled_slices<PACKED, CHP_IN, CHP_OUT, PACK_SHIFT>::SLICES],
    const sum_t bias[OUT_CHANNELS / CHP_OUT][CHP_OUT],
    hls::stream<vec_t<typename conv_out<A, ROUND_BITS>::type, OUT_CHANNELS> >& out) {
    constexpr int G_IN = tiled_groups(IN_CHANNELS, CHP_IN), G_OUT = OUT_CHANNELS / CHP_OUT;
    constexpr int PADDED_IN_CHANNELS = G_IN * CHP_IN;
    constexpr int N_IN_WORDS = PADDED_IN_CHANNELS / IN_WIDTH;   // words a pixel: 1 whole, G_IN chunked
    constexpr int PIXELS = MAP_HEIGHT * MAP_WIDTH, LAG = MAP_WIDTH + 1;
    constexpr int TAPS = CHP_IN * 9, PACK_GROUP = pack_group<PACK_SHIFT, input_max<IN_T>()>();
    static_assert((MAP_WIDTH & (MAP_WIDTH - 1)) == 0, "a power of two: the centre's y and x are shifts");
    static_assert(IN_WIDTH == PADDED_IN_CHANNELS || IN_WIDTH == CHP_IN,
                  "a pixel whole (CHP_IN dividing IN_CHANNELS) or in chunks of CHP_IN");
    static_assert(!PACKED || ((std::is_same<IN_T, uact_t>::value || std::is_same<IN_T, act8_t>::value)
                              && CHP_OUT % 2 == 0),
                  "packed: 8-bit inputs and whole pairs of output channels");
    typedef typename conv_out<A, ROUND_BITS>::type out_t;
    typedef typename tiled_word_of<PACKED, CHP_IN, CHP_OUT, PACK_SHIFT>::type word_t;

    // The line buffer: a word's channels a memory each, the word of the pixel in the address
    // (a bank chosen at run time would duplicate the stores).
    IN_T line_buffer[2][N_IN_WORDS * MAP_WIDTH][IN_WIDTH];
    #pragma HLS ARRAY_PARTITION variable=line_buffer type=complete dim=1
    #pragma HLS ARRAY_PARTITION variable=line_buffer type=complete dim=3
    IN_T window[3][3][PADDED_IN_CHANNELS];
    #pragma HLS ARRAY_PARTITION variable=window type=complete dim=0
    out_t outputs[OUT_CHANNELS];
    #pragma HLS ARRAY_PARTITION variable=outputs type=complete
    sum_t iterating_sum[CHP_OUT];
    #pragma HLS ARRAY_PARTITION variable=iterating_sum type=complete
    int in_col = 0;

    // A perfect loop nest, pipelined at the bottom: HLS flattens it into one
    // pipeline for the patch, so a pixel of few steps costs no flush.
    pixel_loop: for (int pixel = 0; pixel < PIXELS + LAG; pixel++)
        output_group_loop: for (int output_group = 0; output_group < G_OUT; output_group++)
            input_group_loop: for (int input_group = 0; input_group < G_IN; input_group++) {
                #pragma HLS PIPELINE II=1
                #pragma HLS DEPENDENCE variable=line_buffer type=inter false
                // The first output group's first N_IN_WORDS steps take the input pixel in,
                // a word each (whole: step 0 only); past the last pixel, zeros.
                if (output_group == 0 && input_group < N_IN_WORDS) {
                    const bool have = pixel < PIXELS;
                    vec_t<IN_T, IN_WIDTH> value;
                    if (have) value = in.read();
                    const int address = (N_IN_WORDS == 1 ? 0 : input_group) * MAP_WIDTH + in_col;
                    for (int c = 0; c < IN_WIDTH; c++) {
                        #pragma HLS UNROLL
                        const IN_T two_up = line_buffer[0][address][c], one_up = line_buffer[1][address][c];
                        const IN_T now = have ? value.v[c] : (IN_T)0;
                        line_buffer[0][address][c] = one_up;
                        line_buffer[1][address][c] = now;
                        for (int w = 0; w < N_IN_WORDS; w++) {
                            #pragma HLS UNROLL
                            if (N_IN_WORDS == 1 || w == input_group) {
                                const int ch = w * IN_WIDTH + c;
                                for (int kernel_y = 0; kernel_y < 3; kernel_y++) {
                                    #pragma HLS UNROLL
                                    window[kernel_y][0][ch] = window[kernel_y][1][ch];
                                    window[kernel_y][1][ch] = window[kernel_y][2][ch];
                                }
                                window[0][2][ch] = two_up;
                                window[1][2][ch] = one_up;
                                window[2][2][ch] = now;
                            }
                        }
                    }
                    if (input_group == N_IN_WORDS - 1) in_col = (in_col == MAP_WIDTH - 1) ? 0 : in_col + 1;
                }

                // The window's centre is pixel - LAG.
                if (pixel >= LAG) {
                    const unsigned centre = pixel - LAG;
                    const int y = centre / MAP_WIDTH, x = centre % MAP_WIDTH;
                    const bool row_inside[3] = {y > 0, true, y < MAP_HEIGHT - 1};
                    const bool col_inside[3] = {x > 0, true, x < MAP_WIDTH - 1};
                    const word_t word = tiled_gather<tiled_slices<PACKED, CHP_IN, CHP_OUT, PACK_SHIFT> >(
                        weight[output_group * G_IN + input_group]);
                    if (PACKED) {
                        for (int pair = 0; pair < CHP_OUT / 2; pair++) {
                            #pragma HLS UNROLL
                            sum_t low = 0, high = 0;
                            for (int first = 0; first < TAPS; first += PACK_GROUP) {
                                #pragma HLS UNROLL
                                packed_sum_t sum = 0;
                                for (int t = first; t < first + PACK_GROUP && t < TAPS; t++) {
                                    #pragma HLS UNROLL
                                    const int i = t / 9, kernel_y = (t % 9) / 3, kernel_x = t % 3;
                                    const IN_T a = (row_inside[kernel_y] && col_inside[kernel_x])
                                                 ? window[kernel_y][kernel_x][input_group * CHP_IN + i] : (IN_T)0;
                                    sum += packed_mul<PACK_SHIFT>(packed_tap<PACK_SHIFT>(word, pair, i, kernel_y, kernel_x), a);
                                }
                                unpack_add<PACK_SHIFT>(sum, low, high);
                            }
                            accumulate_and_activate<G_OUT, G_IN, CHP_OUT, OUT_CHANNELS, A, ROUND_BITS>(
                                2 * pair, low, output_group, input_group, bias, iterating_sum, outputs);
                            accumulate_and_activate<G_OUT, G_IN, CHP_OUT, OUT_CHANNELS, A, ROUND_BITS>(
                                2 * pair + 1, high, output_group, input_group, bias, iterating_sum, outputs);
                        }
                    } else {
                        for (int j = 0; j < CHP_OUT; j++) {
                            #pragma HLS UNROLL
                            sum_t sum = 0;
                            for (int i = 0; i < CHP_IN; i++) {
                                #pragma HLS UNROLL
                                for (int kernel_y = 0; kernel_y < 3; kernel_y++) {
                                    #pragma HLS UNROLL
                                    for (int kernel_x = 0; kernel_x < 3; kernel_x++) {
                                        #pragma HLS UNROLL
                                        const IN_T a = (row_inside[kernel_y] && col_inside[kernel_x])
                                                     ? window[kernel_y][kernel_x][input_group * CHP_IN + i] : (IN_T)0;
                                        sum += mul<DSP, sum_t>(a, plain_tap(word, j, i, kernel_y, kernel_x));
                                    }
                                }
                            }
                            accumulate_and_activate<G_OUT, G_IN, CHP_OUT, OUT_CHANNELS, A, ROUND_BITS>(
                                j, sum, output_group, input_group, bias, iterating_sum, outputs);
                        }
                    }
                    if (output_group == G_OUT - 1 && input_group == G_IN - 1) {
                        vec_t<out_t, OUT_CHANNELS> pixel_out;
                        for (int c = 0; c < OUT_CHANNELS; c++) {
                            #pragma HLS UNROLL
                            pixel_out.v[c] = outputs[c];
                        }
                        out.write(pixel_out);
                    }
                }
            }
}

// The weights a word a step, in the order the steps take them, read from the
// ROM once, when the layer starts; packed, channel 2j + 1's above 2j's; zeros
// past IN_CHANNELS.
template<bool PACKED, int IN_CHANNELS, int OUT_CHANNELS, int CHP_IN, int CHP_OUT, int PACK_SHIFT,
         int BIAS_SHIFT, const weight_t (&WEIGHT)[OUT_CHANNELS][IN_CHANNELS][3][3], const weight_t (&BIAS)[OUT_CHANNELS]>
void load_tiled_weights(
    typename tiled_slices<PACKED, CHP_IN, CHP_OUT, PACK_SHIFT>::slice_t
        weight[(OUT_CHANNELS / CHP_OUT) * tiled_groups(IN_CHANNELS, CHP_IN)]
              [tiled_slices<PACKED, CHP_IN, CHP_OUT, PACK_SHIFT>::SLICES],
    sum_t bias[OUT_CHANNELS / CHP_OUT][CHP_OUT]) {
    constexpr int G_IN = tiled_groups(IN_CHANNELS, CHP_IN), G_OUT = OUT_CHANNELS / CHP_OUT;
    load_w: for (int output_group = 0; output_group < G_OUT; output_group++)
        for (int input_group = 0; input_group < G_IN; input_group++) {
            #pragma HLS PIPELINE
            typename tiled_word_of<PACKED, CHP_IN, CHP_OUT, PACK_SHIFT>::type word;
            for (int j = 0; j < (PACKED ? CHP_OUT / 2 : CHP_OUT); j++) {
                #pragma HLS UNROLL
                for (int i = 0; i < CHP_IN; i++) {
                    #pragma HLS UNROLL
                    for (int kernel_y = 0; kernel_y < 3; kernel_y++) {
                        #pragma HLS UNROLL
                        for (int kernel_x = 0; kernel_x < 3; kernel_x++) {
                            #pragma HLS UNROLL
                            const int in_ch = input_group * CHP_IN + i;
                            const bool real = in_ch < IN_CHANNELS;
                            const int source = real ? in_ch : IN_CHANNELS - 1;   // never read past the array
                            if (PACKED) {
                                const int low = PACKED ? output_group * CHP_OUT + 2 * j : 0;   // in range either way
                                set_packed_tap<PACK_SHIFT>(word, j, i, kernel_y, kernel_x, pack_weights<PACK_SHIFT>(
                                    real ? WEIGHT[low + 1][source][kernel_y][kernel_x] : (weight_t)0,
                                    real ? WEIGHT[low][source][kernel_y][kernel_x] : (weight_t)0));
                            } else {
                                set_plain_tap(word, j, i, kernel_y, kernel_x,
                                              real ? WEIGHT[output_group * CHP_OUT + j][source][kernel_y][kernel_x] : (weight_t)0);
                            }
                        }
                    }
                }
            }
            tiled_scatter<tiled_slices<PACKED, CHP_IN, CHP_OUT, PACK_SHIFT> >(word, weight[output_group * G_IN + input_group]);
        }
    load_b: for (int o = 0; o < OUT_CHANNELS; o++) {
        #pragma HLS PIPELINE II=1
        bias[o / CHP_OUT][o % CHP_OUT] = (sum_t)BIAS[o] * ((sum_t)1 << BIAS_SHIFT);
    }
}

// The layer once its weight memory is declared: the weights loaded, then every patch.
template<int PATCH_HEIGHT, int PATCH_WIDTH, int MAP_HEIGHT, int MAP_WIDTH, int IN_CHANNELS, int OUT_CHANNELS,
         int CHP_IN, int CHP_OUT, int BIAS_SHIFT,
         const weight_t (&WEIGHT)[OUT_CHANNELS][IN_CHANNELS][3][3], const weight_t (&BIAS)[OUT_CHANNELS], bool DSP,
         activation A, int ROUND_BITS, bool PACKED, int PACK_SHIFT, typename IN_T, int IN_WIDTH>
void conv3x3_tiled_layer(
    typename tiled_slices<PACKED, CHP_IN, CHP_OUT, PACK_SHIFT>::slice_t
        weight[(OUT_CHANNELS / CHP_OUT) * tiled_groups(IN_CHANNELS, CHP_IN)]
              [tiled_slices<PACKED, CHP_IN, CHP_OUT, PACK_SHIFT>::SLICES],
    hls::stream<vec_t<IN_T, IN_WIDTH> >& in,
    hls::stream<vec_t<typename conv_out<A, ROUND_BITS>::type, OUT_CHANNELS> >& out, int height, int width) {
    #pragma HLS INLINE
    sum_t bias[OUT_CHANNELS / CHP_OUT][CHP_OUT];
    #pragma HLS ARRAY_PARTITION variable=bias type=complete dim=2
    load_tiled_weights<PACKED, IN_CHANNELS, OUT_CHANNELS, CHP_IN, CHP_OUT, PACK_SHIFT, BIAS_SHIFT,
                       WEIGHT, BIAS>(weight, bias);
    const int patches = patch_count<PATCH_HEIGHT, PATCH_WIDTH>(height, width);
    patches: for (int k = 0; k < patches; k++) {
        conv3x3_tiled_patch<MAP_HEIGHT, MAP_WIDTH, IN_CHANNELS, OUT_CHANNELS, CHP_IN, CHP_OUT,
                            A, ROUND_BITS, DSP, PACKED, PACK_SHIFT>(in, weight, bias, out);
    }
}

// The weight memory is block RAM when deep, LUTs when shallow (block RAM would
// be mostly empty). impl takes only a literal word: one declaration each.
// PACKED, PACK_SHIFT, IN_T, IN_WIDTH: see conv3x3_tiled_patch (IN_T and IN_WIDTH,
// whole pixel or chunk, follow from in).
template<int PATCH_HEIGHT, int PATCH_WIDTH, int MAP_HEIGHT, int MAP_WIDTH, int IN_CHANNELS, int OUT_CHANNELS,
         int CHP_IN, int CHP_OUT, int BIAS_SHIFT,
         const weight_t (&WEIGHT)[OUT_CHANNELS][IN_CHANNELS][3][3], const weight_t (&BIAS)[OUT_CHANNELS], bool DSP,
         activation A = activation::none, int ROUND_BITS = 0, bool PACKED = false, int PACK_SHIFT = 18,
         typename IN_T = act_t, int IN_WIDTH = IN_CHANNELS>
void conv3x3_tiled(hls::stream<vec_t<IN_T, IN_WIDTH> >& in,
                   hls::stream<vec_t<typename conv_out<A, ROUND_BITS>::type, OUT_CHANNELS> >& out,
                   int height, int width) {
    constexpr int STEPS_PER_PIXEL = (OUT_CHANNELS / CHP_OUT) * tiled_groups(IN_CHANNELS, CHP_IN);
    typedef tiled_slices<PACKED, CHP_IN, CHP_OUT, PACK_SHIFT> slices;
    typedef typename slices::slice_t slice_t;
    if (STEPS_PER_PIXEL > 64) {
        slice_t weight[STEPS_PER_PIXEL][slices::SLICES];
        #pragma HLS ARRAY_PARTITION variable=weight type=complete dim=2
        #pragma HLS AGGREGATE variable=weight compact=bit
        #pragma HLS BIND_STORAGE variable=weight type=ram_2p impl=bram
        conv3x3_tiled_layer<PATCH_HEIGHT, PATCH_WIDTH, MAP_HEIGHT, MAP_WIDTH, IN_CHANNELS, OUT_CHANNELS, CHP_IN,
                            CHP_OUT, BIAS_SHIFT, WEIGHT, BIAS, DSP, A, ROUND_BITS, PACKED, PACK_SHIFT>(
            weight, in, out, height, width);
    } else {
        slice_t weight[STEPS_PER_PIXEL][slices::SLICES];
        #pragma HLS ARRAY_PARTITION variable=weight type=complete dim=2
        #pragma HLS AGGREGATE variable=weight compact=bit
        #pragma HLS BIND_STORAGE variable=weight type=ram_2p impl=lutram
        conv3x3_tiled_layer<PATCH_HEIGHT, PATCH_WIDTH, MAP_HEIGHT, MAP_WIDTH, IN_CHANNELS, OUT_CHANNELS, CHP_IN,
                            CHP_OUT, BIAS_SHIFT, WEIGHT, BIAS, DSP, A, ROUND_BITS, PACKED, PACK_SHIFT>(
            weight, in, out, height, width);
    }
}
