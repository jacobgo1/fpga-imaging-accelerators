#pragma once

// One lane: a copy of the network, its three layers as processes on lane LANE's
// pixels. Shared by every board's kernel; the kernel's header comes first.

#include "../../../../weights/quantized/spectralpointwise1d/spectralpointwise1d_int8.hpp"
#include "../../1D-Justo-LiuNet/justoliunet_opt/justoliunet_opt_formats.hpp"
#include "spectralpointwise1d_opt_formats.hpp"
#include "../../../optimized/pixel_io.hpp"
#include "../../../optimized/zscore_pointwise.hpp"
#include "../../../optimized/conv1x1.hpp"
#include "../../../optimized/count_cycles.hpp"

namespace weights = spectralpointwise1d_int8;
namespace shared_formats = justoliunet_opt_formats;    // the input and the scores, as 1D-Justo-LiuNet's
namespace model_formats = spectralpointwise1d_formats; // the activations

// A layer's sums have its input's fraction bits plus its weights'.
constexpr int CONVSP1_SUM_FRAC_BITS = shared_formats::IN_FRAC + weights::convsp1_weight_frac;
constexpr int CONVSP2_SUM_FRAC_BITS = model_formats::ACT_FRAC1 + weights::convsp2_weight_frac;
constexpr int CONVSP3_SUM_FRAC_BITS = model_formats::ACT_FRAC2 + weights::convsp3_weight_frac;
// The head's sums to the scores' fraction bits, in store_pixels_lanes.
constexpr int SCORE_SHIFT = shared_formats::OUT_FRAC - CONVSP3_SUM_FRAC_BITS;
static_assert(shared_formats::ACT_MAX == 255, "activation::relu8 saturates at 255");

// The channels: 110 bands in, then the outputs of convsp1 and convsp2 (int8: a byte each).
constexpr int MODEL_BANDS = sizeof(weights::convsp1_weight) / sizeof(weights::convsp1_bias);
constexpr int CONVSP1_CHANNELS = sizeof(weights::convsp1_bias), CONVSP2_CHANNELS = sizeof(weights::convsp2_bias);

template<int LANE> using lane_pixels = pixel_lane<BLOCK_PIXELS, LANES, LANE>;

// INLINE: the wrapper goes, the module stays its own process.
template<int LANE>
void lane_convsp1(hls::stream<cube_word_t>& in, hls::stream<vec_t<uact_t, CONVSP1_CHANNELS> >& out, int height, int width) {
    #pragma HLS INLINE
    zscore_pointwise<N_WORDS_PER_PIXEL, FIRST_KEPT_WORD, BANDS_PER_WORD, shared_formats::PREP_FRAC,
                     shared_formats::IN_MAX, shared_formats::A, shared_formats::B, MODEL_BANDS, CONVSP1_CHANNELS,
                     CONVSP1_SUM_FRAC_BITS - weights::convsp1_bias_frac, CONVSP1_SUM_FRAC_BITS - model_formats::ACT_FRAC1,
                     shared_formats::ACT_MAX, weights::convsp1_weight, weights::convsp1_bias,
                     ZSCORE_ON_DSPS, CONVSP1_ON_DSPS, lane_pixels<LANE> >(in, out, height, width);
}

template<int LANE>
void lane_convsp2(hls::stream<vec_t<uact_t, CONVSP1_CHANNELS> >& in, hls::stream<vec_t<uact_t, CONVSP2_CHANNELS> >& out, int height, int width) {
    #pragma HLS INLINE
    conv1x1<lane_pixels<LANE>, CONVSP1_CHANNELS, CONVSP2_CHANNELS, CONVSP2_CHP_OUT, activation::relu8,
            CONVSP2_SUM_FRAC_BITS - weights::convsp2_bias_frac, CONVSP2_SUM_FRAC_BITS - model_formats::ACT_FRAC2,
            weights::convsp2_weight, weights::convsp2_bias, CONVSP2_ON_DSPS>(in, out, height, width);
}

// The head: its sums, shifted to the scores in store_pixels_lanes.
template<int LANE>
void lane_convsp3(hls::stream<vec_t<uact_t, CONVSP2_CHANNELS> >& in, hls::stream<vec_t<sum_t, CLASSES> >& out,
                  int height, int width) {
    #pragma HLS INLINE
    conv1x1<lane_pixels<LANE>, CONVSP2_CHANNELS, CLASSES, CONVSP3_CHP_OUT, activation::none,
            CONVSP3_SUM_FRAC_BITS - weights::convsp3_bias_frac, 0,
            weights::convsp3_weight, weights::convsp3_bias, CONVSP3_ON_DSPS>(in, out, height, width);
}
