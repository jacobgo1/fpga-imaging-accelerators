#pragma once

#include <stdint.h>
#include "../common/hls_stream_shim.hpp"
#include "patch_grid.hpp"

// DDR to stream, from a plain m_axi pointer: rows PORT, PORT + N_READ_PORTS, ... of each
// patch, N_WORDS_PER_PIXEL words a pixel, in memory order. Each patch row is consecutive
// in memory, so HLS makes it one burst by itself; the cost is that every row waits for
// DDR's first word. Below the image the last row is read again, right of it the last
// pixel is repeated, so every patch is whole.
template<int PATCH_HEIGHT, int PATCH_WIDTH, int N_WORDS_PER_PIXEL, int N_READ_PORTS, int PORT, typename WORD_T>
void read_patch_rows(const WORD_T* cube_start_ptr, hls::stream<WORD_T>& out, int height, int width) {
    constexpr int N_ROWS_PER_PORT = PATCH_HEIGHT / N_READ_PORTS;
    const int n_patch_rows = patch_rows<PATCH_HEIGHT>(height), n_patch_cols = patch_cols<PATCH_WIDTH>(width);

    patch_row_loop: for (int patch_row = 0; patch_row < n_patch_rows; patch_row++) {
        patch_col_loop: for (int patch_col = 0; patch_col < n_patch_cols; patch_col++) {
            // This port's rows of the patch.
            port_row_loop: for (int port_row = 0; port_row < N_ROWS_PER_PORT; port_row++) {
                const int row_in_patch = N_READ_PORTS * port_row + PORT;
                const int image_row = patch_row * PATCH_HEIGHT + row_in_patch;
                const int read_row = image_row < height ? image_row : height - 1;
                const int patch_first_col = patch_col * PATCH_WIDTH;
                const int pixels_in_image = width - patch_first_col < PATCH_WIDTH ? width - patch_first_col : PATCH_WIDTH;
                const uint32_t image_row_start = mul<false, uint32_t>((uint16_t)read_row, (uint16_t)width);
                const WORD_T* segment_start = cube_start_ptr + (image_row_start + patch_first_col) * N_WORDS_PER_PIXEL;
                WORD_T last_pixel[N_WORDS_PER_PIXEL];
                #pragma HLS ARRAY_PARTITION variable=last_pixel type=complete
                int word_in_pixel = 0;
                read_loop: for (int word_idx = 0; word_idx < pixels_in_image * N_WORDS_PER_PIXEL; word_idx++) {
                    #pragma HLS PIPELINE II=1
                    const WORD_T word = segment_start[word_idx];
                    out.write(word);
                    last_pixel[word_in_pixel] = word;
                    word_in_pixel = (word_in_pixel == N_WORDS_PER_PIXEL - 1) ? 0 : word_in_pixel + 1;
                }
                pad_loop: for (int pad_idx = 0; pad_idx < (PATCH_WIDTH - pixels_in_image) * N_WORDS_PER_PIXEL; pad_idx++) {
                    #pragma HLS PIPELINE II=1
                    out.write(last_pixel[word_in_pixel]);
                    word_in_pixel = (word_in_pixel == N_WORDS_PER_PIXEL - 1) ? 0 : word_in_pixel + 1;
                }
            }
        }
    }
}
