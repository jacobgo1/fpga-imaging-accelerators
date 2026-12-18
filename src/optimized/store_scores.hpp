#pragma once

#include <stdint.h>
#include "../common/hls_stream_shim.hpp"
#include "../common/hls_burst_maxi_shim.hpp"
#include "fixed_point.hpp"
#include "patch_grid.hpp"

// Stream to DDR: each pixel's CLASSES scores (ROUND_BITS bits rounded off), then its
// class, the first highest score. One burst per patch row, the pixels inside the
// image only. Each burst's acknowledgement is collected BURSTS_IN_FLIGHT rows
// later instead of waited for (about 200 cycles a row on the ZCU104); the last
// ones at the end, so the kernel is done only when every word is in memory.
template<int ROUND_BITS, int CLASSES, typename WORD_T>
WORD_T scores_and_class(const vec_t<sum_t, CLASSES>& sums) {
    #pragma HLS INLINE
    WORD_T word;
    int best = 0;
    for (int c = 0; c < CLASSES; c++) {
        #pragma HLS UNROLL
        word[c] = round_shift<ROUND_BITS>(sums.v[c]);
    }
    for (int c = 1; c < CLASSES; c++) {
        #pragma HLS UNROLL
        if (word[c] > word[best]) best = c;
    }
    word[CLASSES] = best;
    return word;
}

template<int PATCH_HEIGHT, int PATCH_WIDTH, int ROUND_BITS, int CLASSES, int BURSTS_IN_FLIGHT, typename WORD_T>
void store_rows(hls::stream<vec_t<sum_t, CLASSES> >& in, hls::burst_maxi<WORD_T> dout, int height, int width) {
    #pragma HLS INLINE
    const int n_patch_rows = patch_rows<PATCH_HEIGHT>(height), n_patch_cols = patch_cols<PATCH_WIDTH>(width);
    int unacknowledged = 0;
    patch_row_loop: for (int patch_row = 0; patch_row < n_patch_rows; patch_row++) {
        patch_col_loop: for (int patch_col = 0; patch_col < n_patch_cols; patch_col++) {
            row_in_patch_loop: for (int row_in_patch = 0; row_in_patch < PATCH_HEIGHT; row_in_patch++) {
                const int image_row = patch_row * PATCH_HEIGHT + row_in_patch, patch_first_col = patch_col * PATCH_WIDTH;
                const int pixels_in_image = image_row >= height ? 0
                                          : width - patch_first_col < PATCH_WIDTH ? width - patch_first_col : PATCH_WIDTH;
                if (pixels_in_image > 0) {
                    if (unacknowledged == BURSTS_IN_FLIGHT) dout.write_response();
                    else unacknowledged++;
                    dout.write_request(mul<false, uint32_t>((uint16_t)image_row, (uint16_t)width) + patch_first_col,
                                       pixels_in_image);
                }
                put: for (int x = 0; x < pixels_in_image; x++) {
                    #pragma HLS PIPELINE II=1
                    dout.write(scores_and_class<ROUND_BITS, CLASSES, WORD_T>(in.read()));
                }
                drop: for (int x = pixels_in_image; x < PATCH_WIDTH; x++) {
                    #pragma HLS PIPELINE II=1
                    in.read();
                }
            }
        }
    }
    drain: for (int k = 0; k < unacknowledged; k++) {
        dout.write_response();
    }
}

template<int PATCH_HEIGHT, int PATCH_WIDTH, int ROUND_BITS, int CLASSES, typename WORD_T, int BURSTS_IN_FLIGHT = 8>
void store_scores(hls::stream<vec_t<sum_t, CLASSES> >& in, hls::burst_maxi<WORD_T> dout, int height, int width) {
    store_rows<PATCH_HEIGHT, PATCH_WIDTH, ROUND_BITS, CLASSES, BURSTS_IN_FLIGHT>(in, dout, height, width);
}

// The same, then a word on finished once everything is in memory, for count_cycles.
template<int PATCH_HEIGHT, int PATCH_WIDTH, int ROUND_BITS, int CLASSES, typename WORD_T, int BURSTS_IN_FLIGHT = 8>
void store_scores(hls::stream<vec_t<sum_t, CLASSES> >& in, hls::burst_maxi<WORD_T> dout, int height, int width,
                  hls::stream<bool>& finished) {
    store_rows<PATCH_HEIGHT, PATCH_WIDTH, ROUND_BITS, CLASSES, BURSTS_IN_FLIGHT>(in, dout, height, width);
    finished.write(true);
}
