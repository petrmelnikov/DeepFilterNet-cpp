#include "network.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace dfn::detail {
namespace {
float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

// Input-major matrix-vector products keep the inner loop independent and
// contiguous so compilers can vectorize across output neurons.
template<size_t In, size_t Out>
void project(const float* x, const float* w, float* __restrict y) {
    for (size_t i = 0; i < In; ++i, w += Out) {
        const float xi = x[i];
        for (size_t j = 0; j < Out; ++j) y[j] += xi * w[j];
    }
}

template<size_t Groups, size_t In, size_t Out, bool Relu = true, size_t X, size_t Y>
void grouped(const Vec<X>& x, const Tensor& w, Vec<Y>& y) {
    static_assert(X >= Groups * In && Y >= Groups * Out);
    y.fill(0);
    for (size_t i = 0; i < Groups; ++i)
        project<In, Out>(x.data() + i * In, w.data() + i * In * Out, y.data() + i * Out);
    if constexpr (Relu) for (auto& v : y) v = std::max(v, 0.f);
}

template<size_t N>
void recurrent(const Hidden& input, const Gru& layer, Hidden& state) {
    // ONNX GRU, z/r/h gate order, linear_before_reset = 1.
    Vec<3 * N> a, b;
    std::copy_n(layer.bias.data(), 3 * N, a.data());
    std::copy_n(layer.bias.data() + 3 * N, 3 * N, b.data());
    project<N, 3 * N>(input.data(), layer.input.data(), a.data());
    project<N, 3 * N>(state.data(), layer.recurrent.data(), b.data());
    for (size_t i = 0; i < N; ++i) {
        const float z = sigmoid(a[i] + b[i]);
        const float r = sigmoid(a[i + N] + b[i + N]);
        const float h = std::tanh(a[i + 2 * N] + r * b[i + 2 * N]);
        state[i] = (1.f - z) * h + z * state[i];
    }
}

template<size_t N>
void point(const float* x, const Affine& layer, float* y) {
    std::copy_n(layer.bias.data(), N, y);
    project<N, N>(x, layer.weight.data(), y);
    for (size_t i = 0; i < N; ++i) y[i] = std::max(y[i], 0.f);
}

// Causal 3x3 convolution. For the complex input, the first 32 filters
// operate on the real component, the next 32 on the imaginary component.
template<size_t F, size_t Components>
void initial(std::array<Vec<F * Components>, 3>& history, const Vec<F * Components>& x,
             const Tensor& w, const Affine& affine, Vec<F * 64>& out) {
    history[0] = history[1];
    history[1] = history[2];
    history[2] = x;
    for (size_t f = 0; f < F; ++f) {
        Vec<64> sum{};
        for (size_t c = 0; c < 64; ++c) {
            const size_t component = c / (64 / Components);
            const auto* kernel = w.data() + c * 9;
            for (size_t t = 0; t < 3; ++t) {
                const auto* row = history[t].data() + component * F;
                if (f > 0) sum[c] += row[f - 1] * kernel[t * 3];
                sum[c] += row[f] * kernel[t * 3 + 1];
                if (f + 1 < F) sum[c] += row[f + 1] * kernel[t * 3 + 2];
            }
        }
        if constexpr (Components == 1) {
            for (size_t c = 0; c < 64; ++c)
                out[f * 64 + c] = std::max(sum[c] + affine.bias[c], 0.f);
        } else {
            point<64>(sum.data(), affine, out.data() + f * 64);
        }
    }
}

// Depthwise frequency convolution and pointwise channel mixing.
// Upsampling is ConvTranspose with stride 2, padding 1 and output padding 1.
template<size_t Input, size_t Output>
void separable(const Vec<Input>& x, const Separable& layer, Vec<Output>& y,
               Vec<Input>* previous = nullptr) {
    constexpr size_t in = Input / 64, out = Output / 64;
    static_assert(in == out || in == 2 * out || out == 2 * in);
    for (size_t f = 0; f < out; ++f) {
        Vec<64> conv;
        for (size_t c = 0; c < 64; ++c) {
            const auto* k = layer.depth.data() + c * (previous ? 6 : 3);
            if constexpr (out > in) {
                const size_t i = f / 2 * 64 + c;
                if (f % 2 == 0) conv[c] = x[i] * k[1];
                else conv[c] = x[i] * k[2] + (i + 64 < Input ? x[i + 64] * k[0] : 0.f);
            } else {
                const size_t i = f * (in / out) * 64 + c;
                auto dot = [i](const Vec<Input>& data, const float* kernel) {
                    return (i >= 64 ? data[i - 64] * kernel[0] : 0.f) + data[i] * kernel[1]
                         + (i + 64 < Input ? data[i + 64] * kernel[2] : 0.f);
                };
                conv[c] = previous ? dot(*previous, k) + dot(x, k + 3) : dot(x, k);
            }
        }
        point<64>(conv.data(), layer.point, y.data() + f * 64);
    }
    if (previous) *previous = x;
}

template<size_t N>
void add_skip(Vec<N>& x, const Vec<N>& features, const Affine& layer) {
    for (size_t i = 0; i < N; ++i)
        x[i] += std::max(features[i] * layer.weight[i % 64] + layer.bias[i % 64], 0.f);
}
} // namespace

float Network::encode(const Weights& w, const Vec<32>& bands, const Vec<192>& spectrum) {
    initial<32, 1>(erb_history, bands, w.erb_input.weight, w.erb_input, e0);
    separable(e0, w.down1, e1, w.low_latency ? &prev_e0 : nullptr);
    separable(e1, w.down2, e2, w.low_latency ? &prev_e1 : nullptr);
    separable(e2, w.middle, e3, w.low_latency ? &prev_e2 : nullptr);
    initial<96, 2>(complex_history, spectrum, w.complex_input, w.complex_point, c0);
    Vec<48 * 64> c1;
    separable(c0, w.complex_down, c1, w.low_latency ? &prev_c0 : nullptr);
    Embedding combined;
    if (w.low_latency) grouped<16, 192, 32>(c1, w.complex_embed, combined);
    else grouped<32, 96, 16>(c1, w.complex_embed, combined);
    for (size_t i = 0; i < combined.size(); ++i) combined[i] += e3[i];
    auto run = [&]<size_t N>() {
        Hidden input;
        grouped<16, 32, N / 16>(combined, w.enc_in, input);
        recurrent<N>(input, w.encoder, enc);
        grouped<16, N / 16, 32>(enc, w.enc_out, embedding);
    };
    if (w.low_latency) run.operator()<512>();
    else run.operator()<256>();
    const float snr = std::inner_product(embedding.begin(), embedding.end(),
                                         w.snr.weight.begin(), w.snr.bias[0]);
    return 50.f * sigmoid(snr) - 15.f;
}

void Network::decode_mask(const Weights& w, Vec<32>& gains) {
    Embedding a, b;
    auto run = [&]<size_t N>() {
        Hidden input;
        grouped<16, 32, N / 16>(embedding, w.erb_in, input);
        recurrent<N>(input, w.erb1, erb1);
        recurrent<N>(erb1, w.erb2, erb2);
        grouped<16, N / 16, 32>(erb2, w.erb_out, a);
    };
    if (w.low_latency) run.operator()<512>();
    else run.operator()<256>();
    add_skip(a, e3, w.skip[3]);
    separable(a, w.decode3, b, w.low_latency ? &prev_a : nullptr);
    add_skip(b, e2, w.skip[2]);
    Vec<16 * 64> d1;
    Vec<32 * 64> d0;
    separable(b, w.up2, d1);
    add_skip(d1, e1, w.skip[1]);
    separable(d1, w.up1, d0);
    add_skip(d0, e0, w.skip[0]);
    for (size_t f = 0; f < 32; ++f) {
        float sum = w.mask.bias[0];
        for (size_t c = 0; c < 64; ++c) {
            const size_t i = f * 64 + c;
            const size_t times = w.low_latency ? 2 : 1;
            for (size_t t = 0; t < times; ++t) {
                const auto* k = w.mask.weight.data() + 3 * (c * times + t);
                const auto& data = t + 1 == times ? d0 : prev_d0;
                if (f > 0) sum += data[i - 64] * k[0];
                sum += data[i] * k[1];
                if (f < 31) sum += data[i + 64] * k[2];
            }
        }
        gains[f] = sigmoid(sum);
    }
    if (w.low_latency) prev_d0 = d0;
}

void Network::decode_coefficients(const Weights& w, Vec<960>& coefficients) {
    auto run = [&]<size_t N>() {
        Hidden input, combined;
        grouped<8, 64, N / 8>(embedding, w.df_in, input);
        recurrent<N>(input, w.df1, df1);
        recurrent<N>(df1, w.df2, df2);
        if constexpr (N == 512) recurrent<N>(df2, w.df3, df3);
        grouped<16, 32, N / 16, false>(embedding, w.df_skip, combined);
        const auto& last = N == 512 ? df3 : df2;
        for (size_t i = 0; i < N; ++i) combined[i] += last[i];
        grouped<16, N / 16, 60, false>(combined, w.df_out, coefficients);
    };
    if (w.low_latency) run.operator()<512>();
    else run.operator()<256>();

    df_history[cursor] = c0;
    cursor = (cursor + 1) % 5;
    for (size_t f = 0; f < 96; ++f) {
        Vec<10> conv{}, residual;
        for (size_t o = 0; o < 10; ++o) {
            const auto* k = w.coeff_time.data() + o * 32 * 5;
            for (size_t t = 0; t < 5; ++t) {
                const auto* x = df_history[(cursor + t) % 5].data() + f * 64 + (o / 5) * 32;
                for (size_t c = 0; c < 32; ++c) conv[o] += x[c] * k[c * 5 + t];
            }
        }
        point<10>(conv.data(), w.coeff_point, residual.data());
        for (size_t i = 0; i < 10; ++i) {
            auto& v = coefficients[f * 10 + i];
            v = std::tanh(v) + residual[i];
        }
    }
}
} // namespace dfn::detail
