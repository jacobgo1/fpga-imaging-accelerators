#pragma once

#include "fixed_point.hpp"
#include "dsp_pack.hpp"
#include "window3x3.hpp"
#include "patch_grid.hpp"

// A 3x3 conv on int8 activations, two multiplies per DSP (dsp_pack.hpp): output
// channels 2j and 2j + 1 share each activation. SHIFT: the chip's packing.
//
// CHP_IN input channels a cycle, chunk by chunk: a pixel's sums are done
// in the last chunk, the earlier chunks' wait in iterating_sum.

// Packs channels 2j and 2j + 1 into packed[j]; input channels past IN_CHANNELS get
// zero weights, up to PADDED_IN_CHANNELS.
template<int OUT_CHANNELS, int IN_CHANNELS, int PADDED_IN_CHANNELS, int SHIFT, int BIAS_SHIFT>
void load_packed_weights(const weight_t weight[OUT_CHANNELS][IN_CHANNELS][3][3], const weight_t bias[OUT_CHANNELS],
                         packed_weight_t<SHIFT> packed[OUT_CHANNELS / 2][PADDED_IN_CHANNELS][3][3],
                         sum_t local_bias[OUT_CHANNELS]) {
    load_w: for (int j = 0; j < OUT_CHANNELS / 2; j++)
        for (int in = 0; in < PADDED_IN_CHANNELS; in++)
            for (int ky = 0; ky < 3; ky++)
                for (int kx = 0; kx < 3; kx++) {
                    #pragma HLS PIPELINE II=1
                    const int source = in < IN_CHANNELS ? in : IN_CHANNELS - 1;   // never read past the array
                    const weight_t high = in < IN_CHANNELS ? weight[2 * j + 1][source][ky][kx] : (weight_t)0;
                    const weight_t low = in < IN_CHANNELS ? weight[2 * j][source][ky][kx] : (weight_t)0;
                    packed[j][in][ky][kx] = pack_weights<SHIFT>(high, low);
                }
    load_b: for (int o = 0; o < OUT_CHANNELS; o++) {
        #pragma HLS PIPELINE II=1
        local_bias[o] = (sum_t)bias[o] * ((sum_t)1 << BIAS_SHIFT);
    }
}

template<int MAP_HEIGHT, int MAP_WIDTH, int IN_CHANNELS, int OUT_CHANNELS, int CHP_IN,
         activation A, int ROUND_BITS, int SHIFT>
void conv3x3_2mul_patch(hls::stream<vec_t<act8_t, CHP_IN> >& in,
                        const packed_weight_t<SHIFT> packed[OUT_CHANNELS / 2][IN_CHANNELS][3][3],
                        const sum_t bias[OUT_CHANNELS],
                        hls::stream<vec_t<typename conv_out<A, ROUND_BITS>::type, OUT_CHANNELS> >& out) {
    typedef conv_out<A, ROUND_BITS> output;
    constexpr int G_IN = IN_CHANNELS / CHP_IN;
    constexpr int INPUTS = G_IN * MAP_HEIGHT * MAP_WIDTH, LAG = MAP_WIDTH + 1;
    constexpr int PACK_GROUP = pack_group<SHIFT, 127>();
    static_assert(CHP_IN % PACK_GROUP == 0, "whole groups a cycle");

    sum_t iterating_sum[G_IN > 1 ? MAP_HEIGHT : 1][G_IN > 1 ? MAP_WIDTH : 1][OUT_CHANNELS];
    #pragma HLS ARRAY_PARTITION variable=iterating_sum type=complete dim=3
    act8_t line_buffer[2][MAP_WIDTH][CHP_IN];
    #pragma HLS ARRAY_PARTITION variable=line_buffer type=complete dim=1
    #pragma HLS ARRAY_PARTITION variable=line_buffer type=complete dim=3
    act8_t window[3][3][CHP_IN];
    #pragma HLS ARRAY_PARTITION variable=window type=complete dim=0

    int in_col = 0;
    int chunk_now = 0, y = 0, x = 0;   // the window centre's chunk and position
    int inputs = 0;                    // input steps so far, the last W + 1 without input

    conv: for (int t = 0; t < INPUTS + LAG; t++) {
        #pragma HLS PIPELINE II=1
        #pragma HLS DEPENDENCE variable=iterating_sum type=inter false
        #pragma HLS DEPENDENCE variable=line_buffer type=inter false
        // Spelled out so that with one chunk they are constants.
        const bool first_chunk = G_IN == 1 || chunk_now == 0;
        const bool last_chunk = G_IN == 1 || chunk_now == G_IN - 1;
        const int chunk = G_IN == 1 ? 0 : chunk_now;

        const bool have = inputs < INPUTS;
        vec_t<act8_t, CHP_IN> pixel;
        if (have) pixel = in.read();
        shift_window<MAP_WIDTH, CHP_IN>(line_buffer, window, in_col, pixel, have);

        if (inputs >= LAG) {
            const bool row_inside[3] = {y > 0, true, y < MAP_HEIGHT - 1};
            const bool col_inside[3] = {x > 0, true, x < MAP_WIDTH - 1};
            vec_t<typename output::type, OUT_CHANNELS> pixel_out;
            for (int j = 0; j < OUT_CHANNELS / 2; j++) {
                #pragma HLS UNROLL
                sum_t low = 0, high = 0;
                for (int first = 0; first < CHP_IN; first += PACK_GROUP) {
                    #pragma HLS UNROLL
                    for (int ky = 0; ky < 3; ky++) {
                        #pragma HLS UNROLL
                        for (int kx = 0; kx < 3; kx++) {
                            #pragma HLS UNROLL
                            packed_sum_t sum = 0;
                            for (int ch = first; ch < first + PACK_GROUP; ch++) {
                                #pragma HLS UNROLL
                                const act8_t a = (row_inside[ky] && col_inside[kx]) ? window[ky][kx][ch] : (act8_t)0;
                                sum += packed_mul<SHIFT>(packed[j][chunk * CHP_IN + ch][ky][kx], a);
                            }
                            unpack_add<SHIFT>(sum, low, high);
                        }
                    }
                }
                const sum_t low_total = (first_chunk ? bias[2 * j] : iterating_sum[y][x][2 * j]) + low;
                const sum_t high_total = (first_chunk ? bias[2 * j + 1] : iterating_sum[y][x][2 * j + 1]) + high;
                if (last_chunk) {
                    pixel_out.v[2 * j] = output::of(low_total);
                    pixel_out.v[2 * j + 1] = output::of(high_total);
                } else {
                    iterating_sum[y][x][2 * j] = low_total;
                    iterating_sum[y][x][2 * j + 1] = high_total;
                }
            }
            if (last_chunk) out.write(pixel_out);
            if (x < MAP_WIDTH - 1) x++;
            else if (y < MAP_HEIGHT - 1) { x = 0; y++; }
            else { x = 0; y = 0; chunk_now++; }
        }
        inputs++;
    }
}

// The layer: the input channels padded with zero weights to a multiple of
// CHP_IN, which the producer sends. A: its activation (conv_out), ROUND_BITS
// what that rounds off. The weights stay a ROM inside this process.
template<int PATCH_HEIGHT, int PATCH_WIDTH, int MAP_HEIGHT, int MAP_WIDTH, int IN_CHANNELS, int OUT_CHANNELS,
         int CHP_IN, int BIAS_SHIFT,
         const weight_t (&WEIGHT)[OUT_CHANNELS][IN_CHANNELS][3][3], const weight_t (&BIAS)[OUT_CHANNELS],
         int SHIFT, activation A = activation::none, int ROUND_BITS = 0>
void conv3x3_2mul(hls::stream<vec_t<act8_t, CHP_IN> >& in,
                  hls::stream<vec_t<typename conv_out<A, ROUND_BITS>::type, OUT_CHANNELS> >& out,
                  int height, int width) {
    constexpr int PADDED_IN_CHANNELS = (IN_CHANNELS + CHP_IN - 1) / CHP_IN * CHP_IN;
    packed_weight_t<SHIFT> packed[OUT_CHANNELS / 2][PADDED_IN_CHANNELS][3][3];
    #pragma HLS ARRAY_PARTITION variable=packed type=complete dim=1
    #pragma HLS ARRAY_PARTITION variable=packed type=cyclic factor=CHP_IN dim=2
    #pragma HLS ARRAY_PARTITION variable=packed type=complete dim=3
    #pragma HLS ARRAY_PARTITION variable=packed type=complete dim=4
    sum_t bias[OUT_CHANNELS];
    #pragma HLS ARRAY_PARTITION variable=bias type=complete

    load_packed_weights<OUT_CHANNELS, IN_CHANNELS, PADDED_IN_CHANNELS, SHIFT, BIAS_SHIFT>(WEIGHT, BIAS, packed, bias);
    const int patches = patch_count<PATCH_HEIGHT, PATCH_WIDTH>(height, width);
    patches: for (int k = 0; k < patches; k++) {
        conv3x3_2mul_patch<MAP_HEIGHT, MAP_WIDTH, PADDED_IN_CHANNELS, OUT_CHANNELS, CHP_IN, A, ROUND_BITS, SHIFT>(
            in, packed, bias, out);
    }
}
