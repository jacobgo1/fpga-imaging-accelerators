#pragma once

#include "fixed_point.hpp"
#include "patch_grid.hpp"

// Upsample by 2 (nearest): each row is taken in, then sent twice, every pixel twice.
// T: the activations' type, int16 or uint8.
template<int MAP_HEIGHT, int MAP_WIDTH, int CHANNELS, typename T = act_t>
void upsample_patch(hls::stream<vec_t<T, CHANNELS> >& in, hls::stream<vec_t<T, CHANNELS> >& out) {
    T row_buffer[MAP_WIDTH][CHANNELS];
    #pragma HLS ARRAY_PARTITION variable=row_buffer type=complete dim=2
    row_loop: for (int row = 0; row < MAP_HEIGHT; row++) {
        read_loop: for (int col = 0; col < MAP_WIDTH; col++) {
            #pragma HLS PIPELINE II=1
            const vec_t<T, CHANNELS> input_pixel = in.read();
            for (int ch = 0; ch < CHANNELS; ch++) {
                #pragma HLS UNROLL
                row_buffer[col][ch] = input_pixel.v[ch];
            }
        }
        write_loop: for (int out_idx = 0; out_idx < 4 * MAP_WIDTH; out_idx++) {
            #pragma HLS PIPELINE II=1
            const int src_col = (out_idx % (2 * MAP_WIDTH)) / 2;
            vec_t<T, CHANNELS> out_pixel;
            for (int ch = 0; ch < CHANNELS; ch++) {
                #pragma HLS UNROLL
                out_pixel.v[ch] = row_buffer[src_col][ch];
            }
            out.write(out_pixel);
        }
    }
}

// MAP_HEIGHT x MAP_WIDTH in, twice that out.
template<int PATCH_HEIGHT, int PATCH_WIDTH, int MAP_HEIGHT, int MAP_WIDTH, int CHANNELS, typename T = act_t>
void upsample(hls::stream<vec_t<T, CHANNELS> >& in, hls::stream<vec_t<T, CHANNELS> >& out,
              int height, int width) {
    const int patches = patch_count<PATCH_HEIGHT, PATCH_WIDTH>(height, width);
    patches: for (int k = 0; k < patches; k++) {
        upsample_patch<MAP_HEIGHT, MAP_WIDTH>(in, out);
    }
}
