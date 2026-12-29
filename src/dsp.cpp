#include "dsp.hpp"
#include <algorithm>
#include <cmath>
#include <numbers>

namespace dfn::detail {
namespace {
constexpr size_t nfft = 960;
constexpr float alpha = 0.99f; // exp(-480 / 48000), rounded to three decimal places
using Block = std::array<Complex, nfft>;

// Out-of-place, mixed-radix Cooley-Tukey transform, 960 = 2^6 * 3 * 5.
// Conjugate the input of the same transform for real-valued synthesis.
template<size_t N>
void fft(const Complex* input, Complex* out, const Block& roots) {
    if constexpr (N == 1) {
        *out = *input;
    } else {
        constexpr size_t radix = N % 2 == 0 ? 2 : (N % 3 == 0 ? 3 : 5);
        constexpr size_t stride = nfft / N;
        constexpr size_t m = N / radix;
        for (size_t r = 0; r < radix; ++r)
            fft<m>(input + r * stride, out + r * m, roots);
        for (size_t k = 0; k < m; ++k) {
            if constexpr (radix == 2) {
                const auto a = out[k], b = out[k + m] * roots[k * stride];
                out[k] = a + b;
                out[k + m] = a - b;
            } else {
                Complex lane[radix];
                for (size_t r = 0; r < radix; ++r) lane[r] = out[k + r * m];
                for (size_t j = 0; j < radix; ++j) {
                    const size_t index = k + j * m;
                    auto sum = lane[0];
                    for (size_t r = 1; r < radix; ++r)
                        sum += lane[r] * roots[(r * index % N) * stride];
                    out[index] = sum;
                }
            }
        }
    }
}

float post_gain(Complex noisy, Complex enhanced, float beta) {
    const float g = std::clamp(std::abs(enhanced) / (std::abs(noisy) + 1e-12f), 1e-12f, 1.f);
    const float s = std::sin(g * std::numbers::pi_v<float> / 2.f);
    return (beta + 1.f) * (s * s) / (s * s + beta);
}
} // namespace

Transform::Transform() {
    constexpr double pi = std::numbers::pi;
    for (size_t i = 0; i < nfft; ++i) {
        const double s = std::sin(pi * (static_cast<double>(i) + 0.5) / nfft);
        window[i] = static_cast<float>(std::sin(pi * 0.5 * s * s));
        const double phi = -2 * pi * static_cast<double>(i) / nfft;
        roots[i] = Complex(static_cast<float>(std::cos(phi)), static_cast<float>(std::sin(phi)));
    }
    // Equally spaced ERB edges from DC to Nyquist, at least two bins per band.
    constexpr double scale = 24.7 * 9.265;
    const double step = std::log1p(24000.0 / scale) / 32.0;
    size_t start = 0;
    for (size_t i = 0; i < 32; ++i) {
        const double edge = scale * std::expm1((i + 1.) * step);
        const auto end = std::max(start + 2, static_cast<size_t>(std::round(edge / 50.)));
        widths[i] = end - start;
        start = end;
    }
    ++widths.back(); // Include the Nyquist bin.
}

Channel::Channel() {
    for (size_t i = 0; i < 32; ++i) mean[i] = -60.f + float(i) * (-30.f / 31.f);
    for (size_t i = 0; i < 96; ++i)
        magnitude[i] = .001f + float(i) * ((.0001f - .001f) / 95.f);
}

void Channel::analyze(const Transform& tr, const float* samples, size_t stride) {
    Block time, freq;
    for (size_t i = 0; i < 480; ++i) {
        time[i] = previous[i] * tr.window[i];
        previous[i] = samples[i * stride];
        time[480 + i] = previous[i] * tr.window[480 + i];
    }
    fft<nfft>(time.data(), freq.data(), tr.roots);
    auto& spectrum = spectra[cursor];
    for (size_t i = 0; i < spectrum.size(); ++i) spectrum[i] = freq[i] * (1.f / nfft);
    cursor = (cursor + 1) % 5; // Points at the oldest of five spectra.
}

float Channel::predict(const Transform& tr, const Weights& w, const Spectrum& spectrum,
                       Thresholds limits) {
    Vec<32> erb;
    size_t bin = 0;
    for (size_t b = 0; b < 32; ++b) {
        const float scale = 1.f / float(tr.widths[b]);
        float energy = 0;
        for (size_t j = 0; j < tr.widths[b]; ++j) energy += std::norm(spectrum[bin++]) * scale;
        const float db = 10.f * std::log10(energy + 1e-10f);
        mean[b] = db * (1.f - alpha) + mean[b] * alpha;
        erb[b] = (db - mean[b]) / 40.f;
    }
    Vec<192> features;
    for (size_t i = 0; i < 96; ++i) {
        magnitude[i] = std::abs(spectrum[i]) * (1.f - alpha) + magnitude[i] * alpha;
        const float divisor = std::sqrt(std::max(magnitude[i], 1e-30f));
        features[i] = spectrum[i].real() / divisor;
        features[96 + i] = spectrum[i].imag() / divisor;
    }
    lookahead = w.low_latency ? 0 : 2;
    const float snr = net.encode(w, erb, features);
    use_mask = snr >= limits.minimum && snr <= limits.max_erb;
    use_df = use_mask && snr <= limits.max_df;
    if (use_mask) net.decode_mask(w, gains);
    else gains.fill(snr < limits.minimum ? 0.f : 1.f);
    if (use_df) net.decode_coefficients(w, coefficients);
    return snr;
}

void Channel::synthesize(const Transform& tr, float dry, float beta, float* output, size_t stride) {
    const auto& noisy = spectra[(cursor + 4 - lookahead) % 5];
    Spectrum enhanced;
    size_t bin = 0;
    for (size_t b = 0; b < 32; ++b) {
        for (size_t j = 0; j < tr.widths[b]; ++j, ++bin)
            enhanced[bin] = noisy[bin] * gains[b];
    }
    if (use_df) {
        for (size_t f = 0; f < 96; ++f) {
            Complex sum{};
            for (size_t t = 0; t < 5; ++t) {
                const auto* c = coefficients.data() + f * 10 + t * 2;
                sum += spectra[(cursor + t) % 5][f] * Complex(c[0], c[1]);
            }
            enhanced[f] = sum;
        }
    }
    Block freq, time;
    for (size_t i = 0; i <= 480; ++i) {
        auto x = enhanced[i];
        if (use_mask && beta > 0 && i < 480) x *= post_gain(noisy[i], x, beta);
        x = x * (1.f - dry) + noisy[i] * dry;
        if (i == 0 || i == 480) freq[i] = x.real();
        else {
            freq[i] = std::conj(x);
            freq[nfft - i] = x;
        }
    }
    fft<nfft>(freq.data(), time.data(), tr.roots);
    for (size_t i = 0; i < 480; ++i) {
        output[i * stride] = time[i].real() * tr.window[i] + overlap[i];
        overlap[i] = time[480 + i].real() * tr.window[480 + i];
    }
}
} // namespace dfn::detail
