#ifndef JUSTOLIUNET_OPT_ZYNQ7020_HLS_HPP
#define JUSTOLIUNET_OPT_ZYNQ7020_HLS_HPP

#include <stdint.h>
#include "../../../common/hls_vector_shim.hpp"
#include "../../../common/hls_burst_maxi_shim.hpp"

// justoliunet_opt for the Zynq-7020 (board zedboard): the same answers, bit for bit.
// 220 DSPs cannot compute positions side by side, so each layer takes one output
// position at a time, folded over steps, and its input arrives one position at a
// time (position_windows, conv1d.hpp). One pixel every 108 cycles, one read port.

constexpr int CUBE_BANDS = 120;
constexpr int BANDS_PER_WORD = 4;                                  // one 64-bit word
constexpr int N_WORDS_PER_PIXEL = CUBE_BANDS / BANDS_PER_WORD;
constexpr int FIRST_KEPT_WORD = 2;                                 // raw bands 0-7 are dropped
constexpr int KEPT_BANDS = (N_WORDS_PER_PIXEL - FIRST_KEPT_WORD) * BANDS_PER_WORD;   // 110 and 111 are zero
constexpr int KERNEL_SIZE = 6;
constexpr int CLASSES = 3;
constexpr int N_READ_PORTS = 1;
constexpr int BLOCK_PIXELS = 8;                                    // pixels a burst

// Each conv's outputs (N_outpos) and their pooled length: only those the next layer
// reads, so conv n+1 = pool n - KERNEL_SIZE + 1, down to the dense layer's 2 positions.
constexpr int CONV1_N_OUTPOS = 102, POOL1_LENGTH = CONV1_N_OUTPOS / 2;
constexpr int CONV2_N_OUTPOS = POOL1_LENGTH - KERNEL_SIZE + 1, POOL2_LENGTH = CONV2_N_OUTPOS / 2;
constexpr int CONV3_N_OUTPOS = POOL2_LENGTH - KERNEL_SIZE + 1, POOL3_LENGTH = CONV3_N_OUTPOS / 2;
constexpr int CONV4_N_OUTPOS = POOL3_LENGTH - KERNEL_SIZE + 1, POOL4_LENGTH = CONV4_N_OUTPOS / 2;
static_assert(POOL4_LENGTH == 2, "the dense layer reads 2 positions");

constexpr int CONV1_N_PPOS = 1;
constexpr int CONV2_CHP_OUT = 6, CONV2_CHP_IN = 6;   constexpr bool CONV2_PACKED = true;
constexpr int CONV3_CHP_OUT = 6, CONV3_CHP_IN = 6;   constexpr bool CONV3_PACKED = true;
constexpr int CONV4_CHP_OUT = 2, CONV4_CHP_IN = 9;   constexpr bool CONV4_PACKED = false;
constexpr int DENSE_CHP_IN = 1;
constexpr bool ZSCORE_ON_DSPS = false;

// Chip variables for implementation:
constexpr int DSP_PACK_SHIFT = 16;   // DSP48E1, 25-bit input: two weights 16 bits apart (dsp_pack.hpp)

typedef hls::vector<uint16_t, BANDS_PER_WORD> cube_word_t;
typedef hls::vector<int32_t, 4> score_word_t;   // 3 scores and the class

// The argument names become the kernel's register names: keep them.
void justoliunet_opt_zynq7020(hls::burst_maxi<cube_word_t> din0, hls::burst_maxi<score_word_t> dout,
                              int height, int width, uint32_t& cycles);

#endif
