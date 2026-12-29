#pragma once
#include "network.hpp"
#include <complex>

namespace dfn::detail {
using Complex = std::complex<float>;
using Spectrum = std::array<Complex, 481>;

struct Transform {
    Vec<960> window;
    std::array<Complex, 960> roots;
    std::array<size_t, 32> widths;
    Transform();
};

struct Thresholds {
    float minimum = -15, max_erb = 35, max_df = 35;
};

struct Channel {
    Network net;
    Vec<480> previous{}, overlap{};
    Vec<32> mean{}, gains{};
    Vec<96> magnitude{};
    Vec<960> coefficients{};
    std::array<Spectrum, 5> spectra{};
    size_t cursor = 0, lookahead = 2;
    bool use_mask = false, use_df = false;
    Channel();
    void analyze(const Transform& tr, const float* samples, size_t stride);
    float predict(const Transform& tr, const Weights& w, const Spectrum& spectrum,
                  Thresholds limits);
    void synthesize(const Transform& tr, float dry, float beta, float* output, size_t stride);
};
} // namespace dfn::detail
