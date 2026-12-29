#pragma once
#include "weights.hpp"

namespace dfn::detail {
template<size_t N> using Vec = std::array<float, N>;
using Hidden = Vec<512>; // First 256 elements for the standard model, all for LL.
using Embedding = Vec<512>;
using ComplexMap = Vec<96 * 64>;

struct Network {
    // All feature maps have channels last. Keep history across calls.
    std::array<Vec<32>, 3> erb_history{};
    std::array<Vec<192>, 3> complex_history{};
    std::array<ComplexMap, 5> df_history{};
    size_t cursor = 0;
    Hidden enc{}, erb1{}, erb2{}, df1{}, df2{}, df3{};
    // Extra causal convolutions in DeepFilterNet3 LL.
    Vec<32 * 64> prev_e0{}, prev_d0{};
    Vec<16 * 64> prev_e1{};
    Vec<8 * 64> prev_e2{}, prev_a{};
    ComplexMap prev_c0{};
    Vec<32 * 64> e0{};
    Vec<16 * 64> e1{};
    Vec<8 * 64> e2{}, e3{};
    ComplexMap c0{};
    Embedding embedding{};

    float encode(const Weights& w, const Vec<32>& bands, const Vec<192>& spectrum);
    void decode_mask(const Weights& w, Vec<32>& gains);
    void decode_coefficients(const Weights& w, Vec<960>& coefficients);
};
} // namespace dfn::detail
