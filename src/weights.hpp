#pragma once
#include <array>
#include <filesystem>
#include <vector>

namespace dfn::detail {
using Tensor = std::vector<float>;

struct Affine {
    Tensor weight, bias;
};
struct Separable {
    Tensor depth;
    Affine point;
};
struct Gru {
    Tensor input, recurrent, bias;
};

// All matrices used for vector projections are stored input-major.
// The model is immutable and shared across the channels of a stream.
struct Weights {
    explicit Weights(const std::filesystem::path& directory);
    Affine erb_input, complex_point, snr;
    Tensor complex_input, complex_embed;
    Separable down1, down2, middle, complex_down;
    Tensor enc_in, enc_out, erb_in, erb_out, df_in, df_skip, df_out;
    Gru encoder, erb1, erb2, df1, df2, df3;
    bool low_latency = false;
    std::array<Affine, 4> skip;
    Separable decode3, up2, up1;
    Affine mask, coeff_point;
    Tensor coeff_time;
};
} // namespace dfn::detail
