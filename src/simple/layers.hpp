#pragma once

// The simple kernels' layers: the golden kernels' plain loops (src/golden/layers.hpp) in
// integers, made fast with pragmas only. A kernel calls them once per patch (or block of
// pixels) inside a DATAFLOW loop, so every layer works on a different patch at the same time.
//
// A pixel's channels travel together as one pixel word (an hls::vector). Between two layers
// they go a pixel at a time, in raster order, through a stream; only a 3x3 conv's input is a
// map ([row][col] of pixel words, a ping-pong buffer), since its taps read the neighbours.
// The 1D networks' pixel word holds the whole spectrum, position by position.
//
// The arithmetic is the optimized kernels', so the answers are the same bit for bit: exact
// int32 sums, the bias shifted up to the sums' fraction bits, then rounded half up and the
// activation (see finish).
//
// No element of a pixel word is written conditionally: HLS chains such writes into one
// select after another across the whole word (it missed 250 MHz by 1.3-1.7 ns that way).
// A value chosen at run time lives in a partitioned array, its own register, and the
// word is put together from them.

#include <stdint.h>
#include "../common/hls_vector_shim.hpp"
#include "../common/hls_stream_shim.hpp"

// The maps between the layers are locals of the DATAFLOW loop body (HLS's canonical
// form, so consecutive patches overlap). On the PC they are static: the large network's
// would overflow its 1 MB stack. Vitis's C simulation does not define __SYNTHESIS__.
#ifdef __SYNTHESIS__
#define SIMPLE_MAP
#else
#define SIMPLE_MAP static
#endif

namespace simple {

template<typename T, int N>
using word = hls::vector<T, N>;

// The pixels between two layers. A few deep, so a short wait in one layer does not
// stop the next.
template<typename T, int N>
using stream = hls::stream<word<T, N>, 4>;

typedef hls::vector<uint16_t, 8> cube_word_t;   // 8 raw bands, 128 bits
typedef hls::vector<int32_t, 4> score_word_t;   // 3 scores and the class

// What a layer does to its rounded sums.
enum activation {
    NONE,             // the scores: as they are
    RELU,             // 0 .. ACT_MAX
    CLAMP16,          // saturated to int16
    LEAKY,            // LeakyReLU(0.01) as 41 * 2^-12, rounded half up
    LEAKY_CLAMP16     // both
};

// sum * 2^-ROUND_BITS rounded half up (a negative ROUND_BITS shifts left, exactly), then ACT.
template<int ACT, int ACT_MAX, int ROUND_BITS>
int32_t finish(int32_t sum) {
    #pragma HLS INLINE
    const int64_t r = ROUND_BITS <= 0 ? (int64_t)sum * ((int64_t)1 << (ROUND_BITS < 0 ? -ROUND_BITS : 0))
                                 : ((int64_t)sum + ((int64_t)1 << (ROUND_BITS > 0 ? ROUND_BITS - 1 : 0))) >> ROUND_BITS;
    const int64_t v = (ACT == LEAKY || ACT == LEAKY_CLAMP16) && r < 0 ? (r * 41 + 2048) >> 12 : r;
    if (ACT == RELU) return v < 0 ? 0 : v > ACT_MAX ? ACT_MAX : (int32_t)v;
    if (ACT == CLAMP16 || ACT == LEAKY_CLAMP16) return v < -32768 ? -32768 : v > 32767 ? 32767 : (int32_t)v;
    return (int32_t)v;
}

// Where a conv reads a pixel: a map, at any tap; a stream (a 1x1 conv only), once a pixel
// on its first step, then held.
template<typename W, int N>
W fetch(const W (*map)[N], int y, int x, bool, const W&) {
    #pragma HLS INLINE
    return map[y][x];
}
template<typename W>
W fetch(hls::stream<W>& from, int, int, bool next, const W& held) {
    #pragma HLS INLINE
    return next ? from.read() : held;
}

// Where a layer puts a pixel: a map or a stream.
template<typename W, int N>
void put(W (*map)[N], int y, int x, const W& v) {
    #pragma HLS INLINE
    map[y][x] = v;
}
template<typename W>
void put(hls::stream<W>& to, int, int, const W& v) {
    #pragma HLS INLINE
    to.write(v);
}

// Conv2d, same padding, KERNEL_SIZE = 1 or 3: OUT_CHANNELS channels from IN_A channels of a, then IN_B of b
// (torch.cat([a, b], dim=1); IN_B = 0 for one input, b is then never read). UPSAMPLED:
// the inputs are half the size and read at (y/2, x/2), nearest-neighbour upsampling.
//
// One pipelined loop over pixel, output chunk, tap and input chunk: CHP_IN inputs times
// CHP_OUT outputs a step, MAP_HEIGHT*MAP_WIDTH*KERNEL_SIZE*KERNEL_SIZE*(IN_CHANNELS/CHP_IN)*(OUT_CHANNELS/CHP_OUT) steps a patch. The taps are not
// unrolled: a step reads one input pixel, so there is no 3x3 window to build.
template<int MAP_HEIGHT, int MAP_WIDTH, int IN_A, int IN_B, int OUT_CHANNELS, int KERNEL_SIZE, int CHP_IN, int CHP_OUT, int ACT, int ACT_MAX,
         int BIAS_SHIFT, int ROUND_BITS, bool UPSAMPLED,
         const int8_t (&WEIGHT)[OUT_CHANNELS][IN_A + IN_B][KERNEL_SIZE][KERNEL_SIZE], const int8_t (&BIAS)[OUT_CHANNELS],
         typename TI, typename TO, typename WORD_A, typename WORD_B, typename SRC_A, typename SRC_B, typename SINK>
void conv_body(SRC_A& a, SRC_B& b, SINK& out) {
    #pragma HLS INLINE
    constexpr int IN_CHANNELS = IN_A + IN_B, PAD = (KERNEL_SIZE - 1) / 2, TAPS = KERNEL_SIZE * KERNEL_SIZE;
    constexpr int G_IN = IN_CHANNELS / CHP_IN, G_IN_A = IN_A / CHP_IN, G_OUT = OUT_CHANNELS / CHP_OUT;
    constexpr int STEPS_PER_PIXEL = G_OUT * TAPS * G_IN;   // a pixel's steps
    static_assert(IN_A % CHP_IN == 0 && IN_B % CHP_IN == 0, "an input group must come from one input");
    static_assert(OUT_CHANNELS % CHP_OUT == 0, "CHP_OUT must divide the output channels");

    // The weights in the order the steps use them, CHP_OUT x CHP_IN a step, and the biases at the
    // sums' fraction bits. Static and loaded on the first patch only: reloading every
    // patch would take as long as the conv itself in the big layers.
    static int8_t weights[G_OUT * TAPS * G_IN][CHP_OUT][CHP_IN];
    #pragma HLS ARRAY_PARTITION variable=weights type=complete dim=2
    #pragma HLS ARRAY_PARTITION variable=weights type=complete dim=3
    static int32_t bias[G_OUT][CHP_OUT];
    #pragma HLS ARRAY_PARTITION variable=bias type=complete dim=2
    static bool loaded = false;
    if (!loaded) {
        load: for (int o = 0; o < OUT_CHANNELS; o++) {
            for (int i = 0; i < IN_CHANNELS; i++)
                for (int t = 0; t < TAPS; t++) {
                    #pragma HLS PIPELINE II=1
                    weights[((o / CHP_OUT) * TAPS + t) * G_IN + i / CHP_IN][o % CHP_OUT][i % CHP_IN] = WEIGHT[o][i][t / KERNEL_SIZE][t % KERNEL_SIZE];
                }
            bias[o / CHP_OUT][o % CHP_OUT] = (int32_t)BIAS[o] * ((int32_t)1 << BIAS_SHIFT);
        }
        loaded = true;
    }

    int32_t iterating_sum[CHP_OUT] = {};   // each pixel's first step starts from the bias
    #pragma HLS ARRAY_PARTITION variable=iterating_sum type=complete
    TO outputs[OUT_CHANNELS];            // the pixel's outputs, a register each
    #pragma HLS ARRAY_PARTITION variable=outputs type=complete
    WORD_A pa = WORD_A();   // the pixel read, held while a stream's pixel is worked on
    WORD_B pb = WORD_B();
    int row = 0, col = 0, output_group = 0, tap = 0, input_group = 0;
    steps: for (int step = 0; step < MAP_HEIGHT * MAP_WIDTH * STEPS_PER_PIXEL; step++) {
        #pragma HLS PIPELINE II=1
        const int y = row + tap / KERNEL_SIZE - PAD, x = col + tap % KERNEL_SIZE - PAD;
        const bool inside = y >= 0 && y < MAP_HEIGHT && x >= 0 && x < MAP_WIDTH;
        const int sy = inside ? (UPSAMPLED ? y / 2 : y) : 0, sx = inside ? (UPSAMPLED ? x / 2 : x) : 0;
        const bool next = output_group == 0 && tap == 0 && input_group == 0;   // a new pixel

        // This step's CHP_IN inputs; a border tap reads zeros. Each chunk at a fixed place in
        // the word, the run-time choice which of them: a multiplexer.
        pa = fetch(a, sy, sx, next, pa);
        if (IN_B > 0) pb = fetch(b, sy, sx, next, pb);
        TI taps[CHP_IN];
        #pragma HLS ARRAY_PARTITION variable=taps type=complete
        for (int i = 0; i < CHP_IN; i++) {
            #pragma HLS UNROLL
            TI group_values[G_IN];
            #pragma HLS ARRAY_PARTITION variable=group_values type=complete
            for (int group = 0; group < G_IN; group++) {
                #pragma HLS UNROLL
                group_values[group] = group < G_IN_A ? pa[group * CHP_IN + i] : pb[(IN_B > 0 ? group - G_IN_A : 0) * CHP_IN + i];
            }
            taps[i] = inside ? group_values[input_group] : (TI)0;
        }

        const int weight_index = (output_group * TAPS + tap) * G_IN + input_group;
        const bool first = tap == 0 && input_group == 0, last = tap == TAPS - 1 && input_group == G_IN - 1;
        for (int j = 0; j < CHP_OUT; j++) {
            #pragma HLS UNROLL
            int32_t sum = first ? bias[output_group][j] : iterating_sum[j];
            for (int i = 0; i < CHP_IN; i++) {
                #pragma HLS UNROLL
                sum += (int32_t)taps[i] * (int32_t)weights[weight_index][j][i];
            }
            iterating_sum[j] = sum;
            const TO done = (TO)finish<ACT, ACT_MAX, ROUND_BITS>(sum);
            for (int group = 0; group < G_OUT; group++) {
                #pragma HLS UNROLL
                if (last && output_group == group) outputs[group * CHP_OUT + j] = done;
            }
        }
        if (last && output_group == G_OUT - 1) {
            word<TO, OUT_CHANNELS> result;
            for (int k = 0; k < OUT_CHANNELS; k++) {
                #pragma HLS UNROLL
                result[k] = outputs[k];
            }
            put(out, row, col, result);
        }

        // The next step: input chunk, then tap, then output chunk, then pixel.
        if (input_group < G_IN - 1) { input_group++; continue; }
        input_group = 0;
        if (tap < TAPS - 1) { tap++; continue; }
        tap = 0;
        if (output_group < G_OUT - 1) { output_group++; continue; }
        output_group = 0;
        if (col < MAP_WIDTH - 1) { col++; continue; }
        col = 0;
        row++;
    }
}

// The usual conv, one input (passed as b too, never read there): from a map or (1x1)
// a stream, to a map or a stream.
#define SIMPLE_CONV_TEMPLATE                                                                         \
    template<int MAP_HEIGHT, int MAP_WIDTH, int IN_CHANNELS, int OUT_CHANNELS, int KERNEL_SIZE, int CHP_IN, int CHP_OUT, int ACT, int ACT_MAX,              \
             int BIAS_SHIFT, int ROUND_BITS, bool UPSAMPLED,                                               \
             const int8_t (&WEIGHT)[OUT_CHANNELS][IN_CHANNELS][KERNEL_SIZE][KERNEL_SIZE], const int8_t (&BIAS)[OUT_CHANNELS], typename TI, typename TO>
#define SIMPLE_CONV_BODY                                                                             \
    conv_body<MAP_HEIGHT, MAP_WIDTH, IN_CHANNELS, 0, OUT_CHANNELS, KERNEL_SIZE, CHP_IN, CHP_OUT, ACT, ACT_MAX, BIAS_SHIFT, ROUND_BITS, UPSAMPLED, WEIGHT, BIAS,  \
              TI, TO, word<TI, IN_CHANNELS>, word<TI, IN_CHANNELS> >(in, in, out)
#define SIMPLE_IN_MAP const word<TI, IN_CHANNELS> in[UPSAMPLED ? MAP_HEIGHT / 2 : MAP_HEIGHT][UPSAMPLED ? MAP_WIDTH / 2 : MAP_WIDTH]

SIMPLE_CONV_TEMPLATE
void conv(SIMPLE_IN_MAP, word<TO, OUT_CHANNELS> out[MAP_HEIGHT][MAP_WIDTH]) { SIMPLE_CONV_BODY; }
SIMPLE_CONV_TEMPLATE
void conv(SIMPLE_IN_MAP, hls::stream<word<TO, OUT_CHANNELS> >& out) { SIMPLE_CONV_BODY; }
SIMPLE_CONV_TEMPLATE
void conv(hls::stream<word<TI, IN_CHANNELS> >& in, word<TO, OUT_CHANNELS> out[MAP_HEIGHT][MAP_WIDTH]) {
    static_assert(KERNEL_SIZE == 1 && !UPSAMPLED, "a 3x3 or upsampled conv reads a map");
    SIMPLE_CONV_BODY;
}
SIMPLE_CONV_TEMPLATE
void conv(hls::stream<word<TI, IN_CHANNELS> >& in, hls::stream<word<TO, OUT_CHANNELS> >& out) {
    static_assert(KERNEL_SIZE == 1 && !UPSAMPLED, "a 3x3 or upsampled conv reads a map");
    SIMPLE_CONV_BODY;
}
#undef SIMPLE_CONV_TEMPLATE
#undef SIMPLE_CONV_BODY
#undef SIMPLE_IN_MAP

// The conv after a concat: a's channels, then b's.
template<int MAP_HEIGHT, int MAP_WIDTH, int IN_A, int IN_B, int OUT_CHANNELS, int KERNEL_SIZE, int CHP_IN, int CHP_OUT, int ACT, int ACT_MAX,
         int BIAS_SHIFT, int ROUND_BITS, bool UPSAMPLED,
         const int8_t (&WEIGHT)[OUT_CHANNELS][IN_A + IN_B][KERNEL_SIZE][KERNEL_SIZE], const int8_t (&BIAS)[OUT_CHANNELS], typename TI, typename TO>
void conv_concat(const word<TI, IN_A> a[UPSAMPLED ? MAP_HEIGHT / 2 : MAP_HEIGHT][UPSAMPLED ? MAP_WIDTH / 2 : MAP_WIDTH],
                 const word<TI, IN_B> b[UPSAMPLED ? MAP_HEIGHT / 2 : MAP_HEIGHT][UPSAMPLED ? MAP_WIDTH / 2 : MAP_WIDTH], word<TO, OUT_CHANNELS> out[MAP_HEIGHT][MAP_WIDTH]) {
    conv_body<MAP_HEIGHT, MAP_WIDTH, IN_A, IN_B, OUT_CHANNELS, KERNEL_SIZE, CHP_IN, CHP_OUT, ACT, ACT_MAX, BIAS_SHIFT, ROUND_BITS, UPSAMPLED, WEIGHT, BIAS,
              TI, TO, word<TI, IN_A>, word<TI, IN_B> >(a, b, out);
}

// 2 x 2 max pooling, stride 2, a pixel a cycle in raster order: the maxima of an even row's
// pairs wait in a half row for the odd row's.
template<int MAP_HEIGHT, int MAP_WIDTH, int C, typename T>
void maxpool2(hls::stream<word<T, C> >& in, word<T, C> out[MAP_HEIGHT / 2][MAP_WIDTH / 2]) {
    word<T, C> half[MAP_WIDTH / 2];
    // Written on even rows, read on odd ones: MAP_WIDTH steps apart.
    #pragma HLS DEPENDENCE variable=half type=inter false
    T pair[C];   // the larger of this pair so far
    #pragma HLS ARRAY_PARTITION variable=pair type=complete
    pool: for (int s = 0; s < MAP_HEIGHT * MAP_WIDTH; s++) {
        #pragma HLS PIPELINE II=1
        const int row = s / MAP_WIDTH, col = s % MAP_WIDTH;
        const word<T, C> v = in.read();
        const word<T, C> above = half[col / 2];
        word<T, C> pairs, largest;
        for (int c = 0; c < C; c++) {
            #pragma HLS UNROLL
            const T m = col % 2 == 0 || v[c] > pair[c] ? v[c] : pair[c];
            pair[c] = m;
            pairs[c] = m;
            largest[c] = m > above[c] ? m : above[c];
        }
        if (col % 2 == 1) {
            if (row % 2 == 0) half[col / 2] = pairs;
            else out[row / 2][col / 2] = largest;
        }
    }
}

// One stream to two: a map for the skip connection, a stream for the next layer.
template<int MAP_HEIGHT, int MAP_WIDTH, int C, typename T>
void duplicate(hls::stream<word<T, C> >& in, word<T, C> first[MAP_HEIGHT][MAP_WIDTH], hls::stream<word<T, C> >& second) {
    copy: for (int s = 0; s < MAP_HEIGHT * MAP_WIDTH; s++) {
        #pragma HLS PIPELINE II=1
        const word<T, C> v = in.read();
        first[s / MAP_WIDTH][s % MAP_WIDTH] = v;
        second.write(v);
    }
}

// Conv1d, no padding, on a pixel word: N_INPOS positions x IN_CHANNELS channels in (element l * IN_CHANNELS + i),
// N_OUTPOS positions x OUT_CHANNELS channels out, N_PIXELS pixels. One pipelined loop over pixel, position chunk,
// output chunk and input chunk: N_PPOS positions x CHP_OUT outputs x CHP_IN inputs x all KERNEL_SIZE taps a step,
// (N_OUTPOS/N_PPOS)*(OUT_CHANNELS/CHP_OUT)*(IN_CHANNELS/CHP_IN) steps a pixel.
//
// The weights' two layouts: a conv's [OUT_CHANNELS][IN_CHANNELS][KERNEL_SIZE]; the dense layer's [OUT_CHANNELS][IN_CHANNELS*KERNEL_SIZE], its input
// flattened channel by channel (torch's flatten of [IN_CHANNELS][KERNEL_SIZE]).
template<int IN_CHANNELS, int O, int I, int KERNEL_SIZE>
int8_t weight_tap(const int8_t (&weights)[O][I][KERNEL_SIZE], int o, int i, int k) {
    return weights[o][i][k];
}
template<int IN_CHANNELS, int O, int F>
int8_t weight_tap(const int8_t (&weights)[O][F], int o, int i, int k) {
    return weights[o][i * (F / IN_CHANNELS) + k];
}

// POOL: the outputs max-pooled by 2 along the positions (an odd last one dropped) before
// they go out. A pixel word may be at most 4096 bits in HLS, and conv1's and conv2's whole
// outputs are wider (5040 and 4512 bits); pooled they are half.
template<int N_PIXELS, int N_INPOS, int IN_CHANNELS, int OUT_CHANNELS, int KERNEL_SIZE, int N_OUTPOS, int N_PPOS, int CHP_IN, int CHP_OUT, int ACT, int ACT_MAX,
         int BIAS_SHIFT, int ROUND_BITS, typename WT, const WT& WEIGHT, const int8_t (&BIAS)[OUT_CHANNELS],
         typename TI, typename TO, bool POOL>
void conv1d_body(hls::stream<word<TI, N_INPOS * IN_CHANNELS> >& in, hls::stream<word<TO, (POOL ? N_OUTPOS / 2 : N_OUTPOS) * OUT_CHANNELS> >& out) {
    #pragma HLS INLINE
    constexpr int N_WINDOWS = N_OUTPOS / N_PPOS, G_OUT = OUT_CHANNELS / CHP_OUT, G_IN = IN_CHANNELS / CHP_IN, WINDOW_LENGTH = N_PPOS + KERNEL_SIZE - 1;
    static_assert(N_OUTPOS % N_PPOS == 0 && OUT_CHANNELS % CHP_OUT == 0 && IN_CHANNELS % CHP_IN == 0, "N_PPOS, CHP_OUT, CHP_IN must divide N_OUTPOS, OUT_CHANNELS, IN_CHANNELS");
    static_assert(N_OUTPOS + KERNEL_SIZE - 1 <= N_INPOS, "the outputs need inputs past the end");

    // The weights in the order the steps use them, the biases at the sums' fraction bits;
    // loaded on the first block only.
    static int8_t weights[G_OUT * G_IN][CHP_OUT][CHP_IN][KERNEL_SIZE];
    #pragma HLS ARRAY_PARTITION variable=weights type=complete dim=2
    #pragma HLS ARRAY_PARTITION variable=weights type=complete dim=3
    #pragma HLS ARRAY_PARTITION variable=weights type=complete dim=4
    static int32_t bias[G_OUT][CHP_OUT];
    #pragma HLS ARRAY_PARTITION variable=bias type=complete dim=2
    static bool loaded = false;
    if (!loaded) {
        load: for (int o = 0; o < OUT_CHANNELS; o++) {
            for (int i = 0; i < IN_CHANNELS; i++)
                for (int k = 0; k < KERNEL_SIZE; k++) {
                    #pragma HLS PIPELINE II=1
                    weights[(o / CHP_OUT) * G_IN + i / CHP_IN][o % CHP_OUT][i % CHP_IN][k] = weight_tap<IN_CHANNELS>(WEIGHT, o, i, k);
                }
            bias[o / CHP_OUT][o % CHP_OUT] = (int32_t)BIAS[o] * ((int32_t)1 << BIAS_SHIFT);
        }
        loaded = true;
    }

    word<TI, N_INPOS * IN_CHANNELS> pixel = word<TI, N_INPOS * IN_CHANNELS>();   // the pixel, held for its steps
    int32_t iterating_sum[N_PPOS][CHP_OUT];
    #pragma HLS ARRAY_PARTITION variable=iterating_sum type=complete
    TO outputs[N_OUTPOS * OUT_CHANNELS];                          // its outputs, a register each
    #pragma HLS ARRAY_PARTITION variable=outputs type=complete
    int window = 0, output_group = 0, input_group = 0;
    steps: for (int step = 0; step < N_PIXELS * N_WINDOWS * G_OUT * G_IN; step++) {
        #pragma HLS PIPELINE II=1
        if (window == 0 && output_group == 0 && input_group == 0) pixel = in.read();

        // This step's WINDOW_LENGTH positions from window * N_PPOS, CHP_IN channels from input_group * CHP_IN: each chunk at a
        // fixed place in the word, the run-time choice which of them.
        TI taps[WINDOW_LENGTH][CHP_IN];
        #pragma HLS ARRAY_PARTITION variable=taps type=complete
        for (int pos = 0; pos < WINDOW_LENGTH; pos++) {
            #pragma HLS UNROLL
            for (int i = 0; i < CHP_IN; i++) {
                #pragma HLS UNROLL
                TI group_values[N_WINDOWS][G_IN];
                #pragma HLS ARRAY_PARTITION variable=group_values type=complete
                for (int window_idx = 0; window_idx < N_WINDOWS; window_idx++) {
                    #pragma HLS UNROLL
                    for (int group = 0; group < G_IN; group++) {
                        #pragma HLS UNROLL
                        group_values[window_idx][group] = pixel[(window_idx * N_PPOS + pos) * IN_CHANNELS + group * CHP_IN + i];
                    }
                }
                taps[pos][i] = group_values[window][input_group];
            }
        }

        const int weight_index = output_group * G_IN + input_group;
        const bool first = input_group == 0, last = input_group == G_IN - 1;
        for (int p = 0; p < N_PPOS; p++) {
            #pragma HLS UNROLL
            for (int j = 0; j < CHP_OUT; j++) {
                #pragma HLS UNROLL
                int32_t sum = first ? bias[output_group][j] : iterating_sum[p][j];
                for (int i = 0; i < CHP_IN; i++) {
                    #pragma HLS UNROLL
                    for (int k = 0; k < KERNEL_SIZE; k++) {
                        #pragma HLS UNROLL
                        sum += (int32_t)taps[p + k][i] * (int32_t)weights[weight_index][j][i][k];
                    }
                }
                iterating_sum[p][j] = sum;
                const TO done = (TO)finish<ACT, ACT_MAX, ROUND_BITS>(sum);
                for (int window_idx = 0; window_idx < N_WINDOWS; window_idx++) {
                    #pragma HLS UNROLL
                    for (int group = 0; group < G_OUT; group++) {
                        #pragma HLS UNROLL
                        if (last && window == window_idx && output_group == group) outputs[(window_idx * N_PPOS + p) * OUT_CHANNELS + group * CHP_OUT + j] = done;
                    }
                }
            }
        }
        if (last && output_group == G_OUT - 1 && window == N_WINDOWS - 1) {
            constexpr int LP = POOL ? N_OUTPOS / 2 : N_OUTPOS;
            word<TO, LP * OUT_CHANNELS> result;
            for (int l = 0; l < LP; l++) {
                #pragma HLS UNROLL
                for (int c = 0; c < OUT_CHANNELS; c++) {
                    #pragma HLS UNROLL
                    if (POOL) {
                        const TO a = outputs[2 * l * OUT_CHANNELS + c], b = outputs[(2 * l + 1) * OUT_CHANNELS + c];
                        result[l * OUT_CHANNELS + c] = a > b ? a : b;
                    } else {
                        result[l * OUT_CHANNELS + c] = outputs[l * OUT_CHANNELS + c];
                    }
                }
            }
            out.write(result);
        }

        // The next step: input chunk, then output chunk, then position chunk, then pixel.
        if (input_group < G_IN - 1) { input_group++; continue; }
        input_group = 0;
        if (output_group < G_OUT - 1) { output_group++; continue; }
        output_group = 0;
        window = window < N_WINDOWS - 1 ? window + 1 : 0;
    }
}

// Conv1d (no padding) and max pooling by 2 on N_PIXELS pixel words: N_INPOS positions x IN_CHANNELS channels to
// N_INPOS-KERNEL_SIZE+1 x OUT_CHANNELS, then (N_INPOS-KERNEL_SIZE+1)/2 x OUT_CHANNELS.
template<int N_PIXELS, int N_INPOS, int IN_CHANNELS, int OUT_CHANNELS, int KERNEL_SIZE, int N_PPOS, int CHP_IN, int CHP_OUT, int ACT, int ACT_MAX, int BIAS_SHIFT, int ROUND_BITS,
         const int8_t (&WEIGHT)[OUT_CHANNELS][IN_CHANNELS][KERNEL_SIZE], const int8_t (&BIAS)[OUT_CHANNELS], typename TI, typename TO>
void conv1d_pool(hls::stream<word<TI, N_INPOS * IN_CHANNELS> >& in, hls::stream<word<TO, ((N_INPOS - KERNEL_SIZE + 1) / 2) * OUT_CHANNELS> >& out) {
    conv1d_body<N_PIXELS, N_INPOS, IN_CHANNELS, OUT_CHANNELS, KERNEL_SIZE, N_INPOS - KERNEL_SIZE + 1, N_PPOS, CHP_IN, CHP_OUT, ACT, ACT_MAX, BIAS_SHIFT, ROUND_BITS,
                int8_t[OUT_CHANNELS][IN_CHANNELS][KERNEL_SIZE], WEIGHT, BIAS, TI, TO, true>(in, out);
}

// Flatten (channel by channel) and a dense layer, on N_PIXELS pixel words of N_INPOS positions x IN_CHANNELS
// channels: a conv1d whose KERNEL_SIZE taps are all N_INPOS positions. The scores, no activation.
template<int N_PIXELS, int N_INPOS, int IN_CHANNELS, int OUT_CHANNELS, int CHP_IN, int CHP_OUT, int BIAS_SHIFT, int ROUND_BITS,
         const int8_t (&WEIGHT)[OUT_CHANNELS][N_INPOS * IN_CHANNELS], const int8_t (&BIAS)[OUT_CHANNELS], typename TI>
void dense(hls::stream<word<TI, N_INPOS * IN_CHANNELS> >& in, hls::stream<word<int32_t, OUT_CHANNELS> >& out) {
    conv1d_body<N_PIXELS, N_INPOS, IN_CHANNELS, OUT_CHANNELS, N_INPOS, 1, 1, CHP_IN, CHP_OUT, NONE, 0, BIAS_SHIFT, ROUND_BITS,
                int8_t[OUT_CHANNELS][N_INPOS * IN_CHANNELS], WEIGHT, BIAS, TI, int32_t, false>(in, out);
}

// One level of a 1D wavelet transform along each pixel's BANDS bands (golden::dwt1d_concat):
// [x * 2^FRAC, low, high], S = (BANDS + TAPS - 1) / 2 of each, the bands padded with zeros
// at both ends, stride 2. CHP_OUT low and high outputs a step, S / CHP_OUT steps a pixel. The filters
// are constants, so their multiplies are shifts and adds. N_PIXELS pixels.
template<int N_PIXELS, int BANDS, int TAPS, int CHP_OUT, int FRAC, const int8_t (&LOW)[1][1][TAPS],
         const int8_t (&HIGH)[1][1][TAPS], typename TI, typename TO>
void dwt(hls::stream<word<TI, BANDS> >& in, hls::stream<word<TO, BANDS + 2 * ((BANDS + TAPS - 1) / 2)> >& out) {
    constexpr int S = (BANDS + TAPS - 1) / 2, PAD = (2 * (S - 1) - BANDS + TAPS) / 2;
    constexpr int N_STEPS = S / CHP_OUT, WINDOW_LENGTH = 2 * CHP_OUT + TAPS - 2;
    static_assert(S % CHP_OUT == 0, "CHP_OUT must divide the outputs");
    word<TI, BANDS> pixel = word<TI, BANDS>();
    TO low[S], high[S];
    #pragma HLS ARRAY_PARTITION variable=low type=complete
    #pragma HLS ARRAY_PARTITION variable=high type=complete
    int step_in_pixel = 0;
    steps: for (int step = 0; step < N_PIXELS * N_STEPS; step++) {
        #pragma HLS PIPELINE II=1
        if (step_in_pixel == 0) pixel = in.read();

        // This step's WINDOW_LENGTH bands from 2 * CHP_OUT * step_in_pixel - PAD (zero outside), each chunk at a
        // fixed place, the run-time choice which of them.
        int32_t taps[WINDOW_LENGTH];
        #pragma HLS ARRAY_PARTITION variable=taps type=complete
        for (int pos = 0; pos < WINDOW_LENGTH; pos++) {
            #pragma HLS UNROLL
            int32_t group_values[N_STEPS];
            #pragma HLS ARRAY_PARTITION variable=group_values type=complete
            for (int group = 0; group < N_STEPS; group++) {
                #pragma HLS UNROLL
                const int band = 2 * CHP_OUT * group + pos - PAD;
                group_values[group] = band >= 0 && band < BANDS ? (int32_t)pixel[band >= 0 && band < BANDS ? band : 0] : 0;
            }
            taps[pos] = group_values[step_in_pixel];
        }
        for (int u = 0; u < CHP_OUT; u++) {
            #pragma HLS UNROLL
            int32_t lo = 0, hi = 0;
            for (int k = 0; k < TAPS; k++) {
                #pragma HLS UNROLL
                lo += taps[2 * u + k] * LOW[0][0][k];
                hi += taps[2 * u + k] * HIGH[0][0][k];
            }
            for (int group = 0; group < N_STEPS; group++) {
                #pragma HLS UNROLL
                if (step_in_pixel == group) {
                    low[group * CHP_OUT + u] = (TO)lo;
                    high[group * CHP_OUT + u] = (TO)hi;
                }
            }
        }
        if (step_in_pixel == N_STEPS - 1) {
            word<TO, BANDS + 2 * S> y;
            for (int c = 0; c < BANDS; c++) {
                #pragma HLS UNROLL
                y[c] = (TO)((int32_t)pixel[c] * (1 << FRAC));
            }
            for (int m = 0; m < S; m++) {
                #pragma HLS UNROLL
                y[BANDS + m] = low[m];
                y[BANDS + S + m] = high[m];
            }
            out.write(y);
        }
        step_in_pixel = step_in_pixel < N_STEPS - 1 ? step_in_pixel + 1 : 0;
    }
}

// INSIDE consecutive pixels of the raw cube from DDR in one burst, z-scored into the
// line's pixels 0 .. INSIDE - 1; the rest of the line's N_PIXELS repeat the last of them. Words
// before FIRST_WORD are dropped; kept band k is (dn * A[k] + B[k]) >> FRAC, saturated to
// +-IN_MAX. B_T: B's type, int32 or int64. LINE: a map row (a pointer) or a stream.
template<typename W>
void store(W* line, int c, const W& v) {
    #pragma HLS INLINE
    line[c] = v;
}
template<typename W>
void store(hls::stream<W>& line, int, const W& v) {
    #pragma HLS INLINE
    line.write(v);
}

template<int N_PIXELS, int BANDS, int N_WORDS_PER_PIXEL, int FIRST_WORD, int FRAC, int IN_MAX, typename B_T,
         const int32_t (&A)[(N_WORDS_PER_PIXEL - FIRST_WORD) * 8], const B_T (&B)[(N_WORDS_PER_PIXEL - FIRST_WORD) * 8],
         typename T, typename LINE>
void read_line(const cube_word_t* from, int inside, LINE& line) {
    #pragma HLS INLINE
    constexpr int KEPT_WORDS = N_WORDS_PER_PIXEL - FIRST_WORD;
    T band_value[BANDS];   // the pixel's z-scores, a register each
    #pragma HLS ARRAY_PARTITION variable=band_value type=complete
    word<T, BANDS> pixel = word<T, BANDS>();
    int word_in_pixel = 0, col = 0;
    take: for (int k = 0; k < inside * N_WORDS_PER_PIXEL; k++) {
        #pragma HLS PIPELINE II=1
        const cube_word_t raw = from[k];
        for (int b = 0; b < 8; b++) {
            #pragma HLS UNROLL
            // Kept word kw at the fixed place kw: the run-time choice is which runs.
            for (int kw = 0; kw < KEPT_WORDS; kw++) {
                #pragma HLS UNROLL
                const int band = kw * 8 + b;
                if (band < BANDS && word_in_pixel == FIRST_WORD + kw) {
                    const int64_t z = ((int64_t)raw[b] * A[band] + B[band]) >> FRAC;
                    band_value[band < BANDS ? band : 0] = (T)(z > IN_MAX ? IN_MAX : z < -IN_MAX ? -IN_MAX : z);
                }
            }
        }
        if (word_in_pixel == N_WORDS_PER_PIXEL - 1) {
            for (int c = 0; c < BANDS; c++) {
                #pragma HLS UNROLL
                pixel[c] = band_value[c];
            }
            store(line, col, pixel);
            col++;
            word_in_pixel = 0;
        } else {
            word_in_pixel++;
        }
    }
    edge: for (int c = inside; c < N_PIXELS; c++) {
        #pragma HLS PIPELINE II=1
        store(line, c, pixel);
    }
}

// Each of INSIDE pixels' scores, then its class (the first highest score), to DDR in one burst.
template<int N_PIXELS, int CLASSES>
void write_line(const word<int32_t, CLASSES> line[N_PIXELS], score_word_t* to, int inside) {
    #pragma HLS INLINE
    put: for (int c = 0; c < inside; c++) {
        #pragma HLS PIPELINE II=1
        const word<int32_t, CLASSES> s = line[c];
        score_word_t out;
        int best = 0;
        for (int k = 0; k < CLASSES; k++) {
            #pragma HLS UNROLL
            out[k] = s[k];
        }
        for (int k = 1; k < CLASSES; k++) {
            #pragma HLS UNROLL
            if (s[k] > s[best]) best = k;
        }
        out[CLASSES] = best;
        to[c] = out;
    }
}

// N_PIXELS pixels' scores from a stream into a line, so the write is one burst.
template<int N_PIXELS, int CLASSES>
void take_line(hls::stream<word<int32_t, CLASSES> >& from, word<int32_t, CLASSES> line[N_PIXELS]) {
    #pragma HLS INLINE
    take: for (int c = 0; c < N_PIXELS; c++) {
        #pragma HLS PIPELINE II=1
        line[c] = from.read();
    }
}

// Where patch p (in raster order) starts in the image: its row and its left column, and how
// many of its columns are inside.
template<int PATCH_SIZE>
void patch_place(int p, int width, int& top, int& left, int& inside) {
    #pragma HLS INLINE
    const int cols = (width + PATCH_SIZE - 1) / PATCH_SIZE;
    top = (p / cols) * PATCH_SIZE;
    left = (p % cols) * PATCH_SIZE;
    inside = width - left < PATCH_SIZE ? width - left : PATCH_SIZE;
}

// Patch p of the image, z-scored, a burst a patch row, into a map or a stream. Where the
// patch sticks out of the image, the last row and pixel are repeated (as the optimized
// kernels' read_patch_rows).
template<int PATCH_SIZE, int BANDS, int N_WORDS_PER_PIXEL, int FIRST_WORD, int FRAC, int IN_MAX, typename B_T,
         const int32_t (&A)[(N_WORDS_PER_PIXEL - FIRST_WORD) * 8], const B_T (&B)[(N_WORDS_PER_PIXEL - FIRST_WORD) * 8],
         typename T>
void read_zscore(const cube_word_t* din, int p, int height, int width, word<T, BANDS> patch[PATCH_SIZE][PATCH_SIZE]) {
    int top, left, inside;
    patch_place<PATCH_SIZE>(p, width, top, left, inside);
    rows: for (int r = 0; r < PATCH_SIZE; r++) {
        const int y = top + r < height ? top + r : height - 1;
        word<T, BANDS>* row = patch[r];
        read_line<PATCH_SIZE, BANDS, N_WORDS_PER_PIXEL, FIRST_WORD, FRAC, IN_MAX, B_T, A, B, T>(
            din + ((int64_t)y * width + left) * N_WORDS_PER_PIXEL, inside, row);
    }
}
template<int PATCH_SIZE, int BANDS, int N_WORDS_PER_PIXEL, int FIRST_WORD, int FRAC, int IN_MAX, typename B_T,
         const int32_t (&A)[(N_WORDS_PER_PIXEL - FIRST_WORD) * 8], const B_T (&B)[(N_WORDS_PER_PIXEL - FIRST_WORD) * 8],
         typename T>
void read_zscore(const cube_word_t* din, int p, int height, int width, hls::stream<word<T, BANDS> >& patch) {
    int top, left, inside;
    patch_place<PATCH_SIZE>(p, width, top, left, inside);
    rows: for (int r = 0; r < PATCH_SIZE; r++) {
        const int y = top + r < height ? top + r : height - 1;
        read_line<PATCH_SIZE, BANDS, N_WORDS_PER_PIXEL, FIRST_WORD, FRAC, IN_MAX, B_T, A, B, T>(
            din + ((int64_t)y * width + left) * N_WORDS_PER_PIXEL, inside, patch);
    }
}

// Patch p's scores to DDR, the pixels inside the image only (the others are read and dropped).
template<int PATCH_SIZE, int CLASSES>
void write_scores(hls::stream<word<int32_t, CLASSES> >& scores, score_word_t* dout, int p, int height, int width) {
    int top, left, inside;
    patch_place<PATCH_SIZE>(p, width, top, left, inside);
    rows: for (int r = 0; r < PATCH_SIZE; r++) {
        word<int32_t, CLASSES> line[PATCH_SIZE];
        take_line<PATCH_SIZE, CLASSES>(scores, line);
        if (top + r < height)
            write_line<PATCH_SIZE, CLASSES>(line, dout + (int64_t)(top + r) * width + left, inside);
    }
}

// The 1D networks: block b of N_PIXELS consecutive pixels (the last one may be short), z-scored.
template<int N_PIXELS, int BANDS, int N_WORDS_PER_PIXEL, int FIRST_WORD, int FRAC, int IN_MAX, typename B_T,
         const int32_t (&A)[(N_WORDS_PER_PIXEL - FIRST_WORD) * 8], const B_T (&B)[(N_WORDS_PER_PIXEL - FIRST_WORD) * 8],
         typename T>
void read_block(const cube_word_t* din, int b, int pixels, hls::stream<word<T, BANDS> >& block) {
    const int inside = pixels - b * N_PIXELS < N_PIXELS ? pixels - b * N_PIXELS : N_PIXELS;
    read_line<N_PIXELS, BANDS, N_WORDS_PER_PIXEL, FIRST_WORD, FRAC, IN_MAX, B_T, A, B, T>(
        din + (int64_t)b * N_PIXELS * N_WORDS_PER_PIXEL, inside, block);
}

// Block b's scores to DDR, the pixels of the image only.
template<int N_PIXELS, int CLASSES>
void write_block(hls::stream<word<int32_t, CLASSES> >& scores, score_word_t* dout, int b, int pixels) {
    const int inside = pixels - b * N_PIXELS < N_PIXELS ? pixels - b * N_PIXELS : N_PIXELS;
    word<int32_t, CLASSES> line[N_PIXELS];
    take_line<N_PIXELS, CLASSES>(scores, line);
    write_line<N_PIXELS, CLASSES>(line, dout + (int64_t)b * N_PIXELS, inside);
}

// The grid of PATCH_SIZE x PATCH_SIZE patches over the image; the last row and column may stick out.
template<int PATCH_SIZE>
int patch_count(int height, int width) {
    return ((height + PATCH_SIZE - 1) / PATCH_SIZE) * ((width + PATCH_SIZE - 1) / PATCH_SIZE);
}

// The blocks of N_PIXELS pixels over the image; the last may be short.
template<int N_PIXELS>
int block_count(int pixels) {
    return (pixels + N_PIXELS - 1) / N_PIXELS;
}

}  // namespace simple
