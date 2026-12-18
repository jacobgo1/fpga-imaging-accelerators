#pragma once

#include <stdint.h>
#include "../common/hls_stream_shim.hpp"
#include "patch_buffer.hpp"

// The z-score and a ping-pong buffer of one row group (N_READ_PORTS rows of a patch),
// for a first layer that wants all bands of a pixel before the next pixel. The
// readers fetch a row group's rows at once, so one row group is enough to put their
// words in raster order. Out: each pixel's N_CHUNKS chunks of B_CHUNK
// bands; chunks past the kept words are zeros and take no memory.
template<int PATCH_HEIGHT, int PATCH_WIDTH, int N_WORDS_PER_PIXEL, int FIRST_KEPT_WORD, int BANDS_PER_WORD,
         int B_CHUNK, int N_READ_PORTS, int N_CHUNKS, int ZSCORE_SHIFT, int ZSCORE_MAX,
         const int32_t (&ZSCORE_SCALE)[(N_WORDS_PER_PIXEL - FIRST_KEPT_WORD) * BANDS_PER_WORD],
         const int32_t (&ZSCORE_OFFSET)[(N_WORDS_PER_PIXEL - FIRST_KEPT_WORD) * BANDS_PER_WORD],
         bool DSP, typename WORD_T>
void pixel_buffer(hls::stream<WORD_T> raw[N_READ_PORTS], hls::stream<vec_t<act8_t, B_CHUNK> >& out,
                  int height, int width) {
    constexpr int KEPT_WORDS = N_WORDS_PER_PIXEL - FIRST_KEPT_WORD;
    constexpr int N_WORDS_PER_CHUNK = B_CHUNK / BANDS_PER_WORD;
    constexpr int STORED_CHUNKS = (KEPT_WORDS + N_WORDS_PER_CHUNK - 1) / N_WORDS_PER_CHUNK;
    constexpr int N_ROW_GROUPS_PER_PATCH = PATCH_HEIGHT / N_READ_PORTS;
    constexpr int N_FILL_STEPS = PATCH_WIDTH * N_WORDS_PER_PIXEL;
    constexpr int N_EMIT_STEPS = N_READ_PORTS * PATCH_WIDTH * N_CHUNKS;
    constexpr int N_ROUND_STEPS = N_FILL_STEPS > N_EMIT_STEPS ? N_FILL_STEPS : N_EMIT_STEPS;
    constexpr int BUFFER_SIZE = STORED_CHUNKS * PATCH_WIDTH;
    typedef vec_t<act8_t, BANDS_PER_WORD> word_t;

    word_t pixel_buffer[N_READ_PORTS][N_WORDS_PER_CHUNK][2 * BUFFER_SIZE];
    #pragma HLS ARRAY_PARTITION variable=pixel_buffer type=complete dim=1
    #pragma HLS ARRAY_PARTITION variable=pixel_buffer type=complete dim=2
    #pragma HLS AGGREGATE variable=pixel_buffer compact=bit
    #pragma HLS BIND_STORAGE variable=pixel_buffer type=ram_2p impl=bram

    int32_t scale[KEPT_WORDS][BANDS_PER_WORD], offset[KEPT_WORDS][BANDS_PER_WORD];
    #pragma HLS ARRAY_PARTITION variable=scale type=complete dim=2
    #pragma HLS ARRAY_PARTITION variable=offset type=complete dim=2
    load_z: for (int k = 0; k < KEPT_WORDS * BANDS_PER_WORD; k++) {
        #pragma HLS PIPELINE II=1
        scale[k / BANDS_PER_WORD][k % BANDS_PER_WORD] = ZSCORE_SCALE[k];
        offset[k / BANDS_PER_WORD][k % BANDS_PER_WORD] = ZSCORE_OFFSET[k];
    }

    const int n_row_groups = patch_count<PATCH_HEIGHT, PATCH_WIDTH>(height, width) * N_ROW_GROUPS_PER_PATCH;
    int filling_second_pipo = 0;
    row_group_loop: for (int row_group = 0; row_group <= n_row_groups; row_group++) {
        const bool fill = row_group < n_row_groups, emit = row_group > 0;
        int fill_col = 0, word_in_pixel = 0;
        int emit_row = 0, emit_col = 0, emit_chunk = 0;
        step_loop: for (int step = 0; step < N_ROUND_STEPS; step++) {
            #pragma HLS PIPELINE II=1
            #pragma HLS DEPENDENCE variable=pixel_buffer type=inter false
            #pragma HLS DEPENDENCE variable=pixel_buffer type=intra false
            const bool take = fill && step < N_FILL_STEPS;
            WORD_T words[N_READ_PORTS];
            for (int port = 0; port < N_READ_PORTS; port++) {
                #pragma HLS UNROLL
                if (take) words[port] = raw[port].read();
            }
            const int kept_word = word_in_pixel >= FIRST_KEPT_WORD ? word_in_pixel - FIRST_KEPT_WORD : 0;
            const bool store = take && word_in_pixel >= FIRST_KEPT_WORD;
            const int write_address = (filling_second_pipo ? BUFFER_SIZE : 0)
                                    + (kept_word / N_WORDS_PER_CHUNK) * PATCH_WIDTH + fill_col;
            for (int port = 0; port < N_READ_PORTS; port++) {
                #pragma HLS UNROLL
                word_t zscores;
                for (int b = 0; b < BANDS_PER_WORD; b++) {
                    #pragma HLS UNROLL
                    zscores.v[b] = zscore_8<ZSCORE_SHIFT, ZSCORE_MAX, DSP>(
                        words[port][b], scale[kept_word][b], offset[kept_word][b]);
                }
                for (int word_in_chunk = 0; word_in_chunk < N_WORDS_PER_CHUNK; word_in_chunk++) {
                    #pragma HLS UNROLL
                    if (store && kept_word % N_WORDS_PER_CHUNK == word_in_chunk) pixel_buffer[port][word_in_chunk][write_address] = zscores;
                }
            }
            if (take) {
                if (word_in_pixel < N_WORDS_PER_PIXEL - 1) word_in_pixel++;
                else { word_in_pixel = 0; fill_col++; }
            }

            if (emit && step < N_EMIT_STEPS) {
                const int stored_chunk = emit_chunk < STORED_CHUNKS ? emit_chunk : 0;
                const int read_address = (filling_second_pipo ? 0 : BUFFER_SIZE) + stored_chunk * PATCH_WIDTH + emit_col;
                vec_t<act8_t, B_CHUNK> chunk;
                for (int word_in_chunk = 0; word_in_chunk < N_WORDS_PER_CHUNK; word_in_chunk++) {
                    #pragma HLS UNROLL
                    word_t from_port[N_READ_PORTS];
                    for (int port = 0; port < N_READ_PORTS; port++) {
                        #pragma HLS UNROLL
                        from_port[port] = pixel_buffer[port][word_in_chunk][read_address];
                    }
                    const word_t picked = from_port[emit_row];
                    const bool kept = emit_chunk * N_WORDS_PER_CHUNK + word_in_chunk < KEPT_WORDS;
                    for (int b = 0; b < BANDS_PER_WORD; b++) {
                        #pragma HLS UNROLL
                        chunk.v[word_in_chunk * BANDS_PER_WORD + b] = kept ? picked.v[b] : (act8_t)0;
                    }
                }
                out.write(chunk);
                if (emit_chunk < N_CHUNKS - 1) emit_chunk++;
                else {
                    emit_chunk = 0;
                    if (emit_col < PATCH_WIDTH - 1) emit_col++;
                    else { emit_col = 0; emit_row++; }
                }
            }
        }
        filling_second_pipo = 1 - filling_second_pipo;
    }
}
