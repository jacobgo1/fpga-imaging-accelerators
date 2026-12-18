#pragma once

#include "fixed_point.hpp"
#include "patch_grid.hpp"

// 2x2 max pool, raster order in and out. A pooled pixel leaves as soon as its
// block's last value arrives. T: the activations' type, int16 or uint8.
template<int MAP_HEIGHT, int MAP_WIDTH, int CHANNELS, typename T = act_t>
void max_pool_patch(hls::stream<vec_t<T, CHANNELS> >& in, hls::stream<vec_t<T, CHANNELS> >& out) {
    T line_buffer[MAP_WIDTH / 2][CHANNELS];   // the even row, pooled in pairs
    #pragma HLS ARRAY_PARTITION variable=line_buffer type=complete dim=2
    T pair_left[CHANNELS];                    // the even column's value
    #pragma HLS ARRAY_PARTITION variable=pair_left type=complete
    row_loop: for (int row = 0; row < MAP_HEIGHT; row++)
        col_loop: for (int col = 0; col < MAP_WIDTH; col++) {
            #pragma HLS PIPELINE II=1
            #pragma HLS DEPENDENCE variable=line_buffer type=inter false
            const vec_t<T, CHANNELS> input_pixel = in.read();
            vec_t<T, CHANNELS> block_max;
            for (int ch = 0; ch < CHANNELS; ch++) {
                #pragma HLS UNROLL
                const T value = input_pixel.v[ch];
                if (col % 2 == 0) {
                    pair_left[ch] = value;
                } else {
                    const T pair_max = max2(pair_left[ch], value);
                    if (row % 2 == 0) line_buffer[col / 2][ch] = pair_max;
                    else block_max.v[ch] = max2(line_buffer[col / 2][ch], pair_max);
                }
            }
            if (row % 2 == 1 && col % 2 == 1) out.write(block_max);
        }
}

template<int PATCH_HEIGHT, int PATCH_WIDTH, int MAP_HEIGHT, int MAP_WIDTH, int CHANNELS, typename T = act_t>
void max_pool(hls::stream<vec_t<T, CHANNELS> >& in, hls::stream<vec_t<T, CHANNELS> >& out,
              int height, int width) {
    const int patches = patch_count<PATCH_HEIGHT, PATCH_WIDTH>(height, width);
    patches: for (int k = 0; k < patches; k++) {
        max_pool_patch<MAP_HEIGHT, MAP_WIDTH>(in, out);
    }
}
