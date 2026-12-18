#pragma once

#include "fixed_point.hpp"
#include "patch_grid.hpp"

// A 1x1 conv: CHP_IN input channels times CHP_OUT output channels a
// cycle, so a layer with time to spare uses fewer multipliers. A: its activation
// (conv_out), or the sums for the scores. PIXELS_OF: the pixels it walks, a 2D
// network's patches (patch_pixels) or a 1D one's lane (pixel_lane). IN_T: the
// activations' type, int16 or uint8, multiplied as it is.
template<typename PIXELS_OF, int IN_CHANNELS, int OUT_CHANNELS, int CHP_OUT,
         activation A, int BIAS_SHIFT, int ROUND_BITS,
         const weight_t (&WEIGHT)[OUT_CHANNELS][IN_CHANNELS][1][1], const weight_t (&BIAS)[OUT_CHANNELS], bool DSP,
         int CHP_IN = IN_CHANNELS, typename IN_T>
void conv1x1(hls::stream<vec_t<IN_T, IN_CHANNELS> >& in,
             hls::stream<vec_t<typename conv_out<A, ROUND_BITS>::type, OUT_CHANNELS> >& out,
             int height, int width) {
    typedef typename conv_out<A, ROUND_BITS>::type out_t;
    constexpr int G_OUT = OUT_CHANNELS / CHP_OUT, G_IN = IN_CHANNELS / CHP_IN;
    constexpr int STEPS_PER_PIXEL = G_OUT * G_IN;   // per pixel: output group outer, input group inner
    weight_t weight[STEPS_PER_PIXEL][CHP_OUT][CHP_IN];
    #pragma HLS ARRAY_PARTITION variable=weight type=complete dim=2
    #pragma HLS ARRAY_PARTITION variable=weight type=complete dim=3
    sum_t bias[G_OUT][CHP_OUT];
    #pragma HLS ARRAY_PARTITION variable=bias type=complete dim=2
    load: for (int o = 0; o < OUT_CHANNELS; o++) {
        for (int i = 0; i < IN_CHANNELS; i++) {
            #pragma HLS PIPELINE II=1
            weight[(o / CHP_OUT) * G_IN + i / CHP_IN][o % CHP_OUT][i % CHP_IN] =
                WEIGHT[o][i][0][0];
        }
        bias[o / CHP_OUT][o % CHP_OUT] = (sum_t)BIAS[o] * ((sum_t)1 << BIAS_SHIFT);
    }

    IN_T pixel[IN_CHANNELS];
    #pragma HLS ARRAY_PARTITION variable=pixel type=complete
    sum_t iterating_sum[CHP_OUT];
    #pragma HLS ARRAY_PARTITION variable=iterating_sum type=complete
    out_t outputs[OUT_CHANNELS];
    #pragma HLS ARRAY_PARTITION variable=outputs type=complete
    const uint32_t pixels = PIXELS_OF::count(height, width);
    int output_group = 0, input_group = 0;
    px: for (uint32_t t = 0; t < pixels * STEPS_PER_PIXEL; t++) {
        #pragma HLS PIPELINE II=1
        if (output_group == 0 && input_group == 0) {
            const vec_t<IN_T, IN_CHANNELS> value = in.read();
            for (int i = 0; i < IN_CHANNELS; i++) {
                #pragma HLS UNROLL
                pixel[i] = value.v[i];
            }
        }
        const int step = output_group * G_IN + input_group;
        for (int j = 0; j < CHP_OUT; j++) {
            #pragma HLS UNROLL
            sum_t sum = input_group == 0 ? bias[output_group][j] : iterating_sum[j];
            for (int i = 0; i < CHP_IN; i++) {
                #pragma HLS UNROLL
                sum += mul<DSP, sum_t>(pixel[(G_IN == 1 ? 0 : input_group * CHP_IN) + i], weight[step][j][i]);
            }
            iterating_sum[j] = sum;
            const out_t result = conv_out<A, ROUND_BITS>::of(sum);
            // Written at fixed places, the run-time choice in which statement runs.
            for (int group = 0; group < G_OUT; group++) {
                #pragma HLS UNROLL
                if (input_group == G_IN - 1 && output_group == group) outputs[group * CHP_OUT + j] = result;
            }
        }
        if (output_group == G_OUT - 1 && input_group == G_IN - 1) {
            vec_t<out_t, OUT_CHANNELS> word;
            for (int i = 0; i < OUT_CHANNELS; i++) {
                #pragma HLS UNROLL
                word.v[i] = outputs[i];
            }
            out.write(word);
        }
        if (input_group < G_IN - 1) {
            input_group++;
        } else {
            input_group = 0;
            output_group = output_group < G_OUT - 1 ? output_group + 1 : 0;
        }
    }
}
