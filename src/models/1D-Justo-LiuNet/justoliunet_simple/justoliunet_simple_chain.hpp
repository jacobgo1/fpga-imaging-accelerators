// The 1D-Justo-LiuNet chain of the simple kernels, shared by justoliunet_simple and
// justoliunet_bn_simple. The kernel's .cpp first includes its header, its weights as
// namespace weights and its activations' fraction bits as namespace fmt, then this. The
// layers are justoliunet_golden's (src/models/1D-Justo-LiuNet/justoliunet_golden/), the
// integer formats justoliunet_opt's.

#include "../justoliunet_opt/justoliunet_opt_formats.hpp"
namespace jf = justoliunet_opt_formats;
typedef int16_t z_t;     // the 12-bit z-scores
typedef uint8_t act_t;   // the uint8 activations

// A layer's sums have its input's fraction bits plus its weights'; the bias is shifted up
// to them, the sums to the output's (the scores: up to OUT_FRAC, exactly).
template<int IN_FRAC, int WEIGHT_FRAC, int BIAS_FRAC, int OUT_FRAC>
struct fracs {
    static constexpr int BIAS_SHIFT = IN_FRAC + WEIGHT_FRAC - BIAS_FRAC;
    static constexpr int ROUND_BITS = IN_FRAC + WEIGHT_FRAC - OUT_FRAC;
};
typedef fracs<jf::IN_FRAC, weights::conv1_weight_frac, weights::conv1_bias_frac, fmt::ACT_FRAC1> F1;
typedef fracs<fmt::ACT_FRAC1, weights::conv2_weight_frac, weights::conv2_bias_frac, fmt::ACT_FRAC2> F2;
typedef fracs<fmt::ACT_FRAC2, weights::conv3_weight_frac, weights::conv3_bias_frac, fmt::ACT_FRAC3> F3;
typedef fracs<fmt::ACT_FRAC3, weights::conv4_weight_frac, weights::conv4_bias_frac, fmt::ACT_FRAC4> F4;
typedef fracs<fmt::ACT_FRAC4, weights::fc_weight_frac, weights::fc_bias_frac, jf::OUT_FRAC> FD;

// The spectrum's length through the blocks: 110 -> conv 105 -> pool 52 -> 47 -> 23 -> 18 -> 9
// -> 4 -> 2; the channels 1 -> 6 -> 12 -> 18 -> 24.
constexpr int CONV1_N_OUTPOS = MODEL_BANDS - KERNEL_SIZE + 1, POOL1_LENGTH = CONV1_N_OUTPOS / 2;
constexpr int CONV2_N_OUTPOS = POOL1_LENGTH - KERNEL_SIZE + 1, POOL2_LENGTH = CONV2_N_OUTPOS / 2;
constexpr int CONV3_N_OUTPOS = POOL2_LENGTH - KERNEL_SIZE + 1, POOL3_LENGTH = CONV3_N_OUTPOS / 2;
constexpr int CONV4_N_OUTPOS = POOL3_LENGTH - KERNEL_SIZE + 1, POOL4_LENGTH = CONV4_N_OUTPOS / 2;

// Each layer's positions (N_PPOS), inputs (CHP_IN) and outputs (CHP_OUT) a step, all 6 taps at once, the
// fewest multipliers that keep it within 48 cycles a pixel (N_PPOS x CHP_IN x CHP_OUT x 6 multipliers;
// cycles a pixel = positions/N_PPOS * IN/CHP_IN * OUT/CHP_OUT):
//            in -> out   positions  N_PPOS  CHP_IN  CHP_OUT  cycles  multipliers
// conv1       1 ->  6      105       7   1   2    45       84
// conv2       6 -> 12       47       1   6  12    47      432
// conv3      12 -> 18       18       3   3   9    48      486
// conv4      18 -> 24        4       1   3  12    48      216
// dense      48 ->  3        1       1   2   1    36        4
// The read takes 15 cycles a pixel (15 words).
// Each conv pools its outputs before they go out (conv1d_pool): conv1's and conv2's whole
// outputs would be wider than the 4096 bits HLS allows a stream word.
#define SIMPLE_CONV1D(N_INPOS, IN, OUT, N_PPOS, CHP_IN, CHP_OUT, F, layer, input, output) \
    simple::conv1d_pool<BLOCK, N_INPOS, IN, OUT, KERNEL_SIZE, N_PPOS, CHP_IN, CHP_OUT, simple::RELU, jf::ACT_MAX, F::BIAS_SHIFT, F::ROUND_BITS, \
                   weights::layer##_weight, weights::layer##_bias>(input, output)

static void justoliunet_simple_chain(const cube_word_t* din0, score_word_t* dout, int height, int width) {
    // A DATAFLOW loop: each layer a process, a pixel at a time through streams.
    const int pixels = height * width;
    const int count = simple::block_count<BLOCK>(pixels);
    blocks: for (int b = 0; b < count; b++) {
        #pragma HLS DATAFLOW
        simple::stream<z_t, MODEL_BANDS> zscores;   // 110 positions of 1 channel
        simple::stream<act_t, POOL1_LENGTH * 6> pool1;
        simple::stream<act_t, POOL2_LENGTH * 12> pool2;
        simple::stream<act_t, POOL3_LENGTH * 18> pool3;
        simple::stream<act_t, POOL4_LENGTH * 24> pool4;
        simple::stream<int32_t, CLASSES> scores;

        simple::read_block<BLOCK, MODEL_BANDS, N_WORDS_PER_PIXEL, jf::FIRST_BAND / BANDS_PER_WORD, jf::PREP_FRAC, jf::IN_MAX,
                           int64_t, jf::A, jf::B>(din0, b, pixels, zscores);
        SIMPLE_CONV1D(MODEL_BANDS, 1, 6, 7, 1, 2, F1, conv1, zscores, pool1);
        SIMPLE_CONV1D(POOL1_LENGTH, 6, 12, 1, 6, 12, F2, conv2, pool1, pool2);
        SIMPLE_CONV1D(POOL2_LENGTH, 12, 18, 3, 3, 9, F3, conv3, pool2, pool3);
        SIMPLE_CONV1D(POOL3_LENGTH, 18, 24, 1, 3, 12, F4, conv4, pool3, pool4);
        // Flatten channel by channel and the dense layer: the scores, at OUT_FRAC fraction bits.
        simple::dense<BLOCK, POOL4_LENGTH, 24, CLASSES, 2, 1, FD::BIAS_SHIFT, FD::ROUND_BITS, weights::fc_weight, weights::fc_bias>(
            pool4, scores);
        simple::write_block<BLOCK, CLASSES>(scores, dout, b, pixels);
    }
}

#undef SIMPLE_CONV1D
