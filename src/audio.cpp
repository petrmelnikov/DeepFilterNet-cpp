#include "audio.hpp"
#include <algorithm>
#include <cstring>
#include <numbers>
#include <numeric>

namespace audio {
namespace {
// Pull-based rational resampler. The history buffer holds just one read block
// and the Blackman-windowed sinc filter's left/right support.
class Converter {
    Format source;
    unsigned rate;
    Reader read;
    size_t radius = 0, phases = 0;
    std::vector<float> taps, buffer;
    std::uint64_t position = 0, begin = 0, end = 0;

    void fill(std::uint64_t center) {
        const auto first = center > radius ? center - radius : 0;
        const auto retained = end - first;
        std::memmove(buffer.data(), buffer.data() + (first - begin) * source.channels,
                     retained * source.channels * sizeof(float));
        begin = first;
        const auto count = std::min<std::uint64_t>(4096, source.frames - end);
        read(std::span(buffer).subspan(retained * source.channels, count * source.channels));
        end += count;
    }

public:
    Converter(Format input, unsigned output_rate, Reader reader)
        : source(input), rate(output_rate), read(std::move(reader)) {
        if (rate == source.rate) return;
        const double ratio = std::min(1., double(rate) / source.rate);
        radius = static_cast<size_t>(std::ceil(24. / ratio));
        phases = std::min(2048u, rate / std::gcd(rate, source.rate));
        buffer.resize((4096 + 2 * radius) * source.channels);
        taps.resize((phases + 1) * 2 * radius);
        constexpr auto pi = std::numbers::pi;
        for (size_t p = 0; p <= phases; ++p) {
            double sum = 0;
            auto* weights = taps.data() + p * 2 * radius;
            for (size_t j = 0; j < 2 * radius; ++j) {
                const double x = double(j) + 1. - double(radius) - double(p) / double(phases);
                const double a = pi * x / double(radius);
                const double window = 0.42 + 0.5 * std::cos(a) + 0.08 * std::cos(2 * a);
                const double b = pi * x * ratio * .96;
                const double value = window * (b == 0 ? 1. : std::sin(b) / b);
                weights[j] = static_cast<float>(value);
                sum += value;
            }
            for (size_t j = 0; j < 2 * radius; ++j) weights[j] /= static_cast<float>(sum);
        }
    }

    void pull(std::span<float> out) {
        if (rate == source.rate) return read(out);
        const size_t channels = source.channels;
        while (!out.empty()) {
            const auto center = position / rate;
            const auto phase = (position % rate * phases + rate / 2) / rate;
            position += source.rate;
            if (end < source.frames && center + radius >= end) fill(center);
            const auto* kernel = taps.data() + phase * 2 * radius;
            const auto first = center >= radius ? center - radius + 1 : 0;
            const auto last = std::min(end, center + radius + 1);
            std::fill_n(out.data(), channels, 0.f);
            for (auto i = first; i < last; ++i) {
                const auto* x = buffer.data() + (i - begin) * channels;
                const float weight = kernel[i + radius - 1 - center];
                for (size_t c = 0; c < channels; ++c) out[c] += x[c] * weight;
            }
            out = out.subspan(channels);
        }
    }
};
} // namespace

void enhance(dfn::Filter& filter, Format format, const Reader& input,
             WaveOutput& output, bool compensate) {
    const auto channels = format.channels;
    const auto total = (format.frames * DF_SAMPLE_RATE + format.rate - 1) / format.rate;
    Converter to_model(format, DF_SAMPLE_RATE, input);
    std::vector<float> block(DF_FRAME * channels);
    auto remaining = total;
    auto next = [&] {
        const auto n = std::min<std::uint64_t>(DF_FRAME, remaining);
        remaining -= n;
        auto samples = std::span(block).first(n * channels);
        if (n) to_model.pull(samples);
        std::fill(block.begin() + samples.size(), block.end(), 0.f);
        filter.process(block, block);
    };

    // Skip the startup delay and flush with zero-padded hops at EOF.
    if (compensate) {
        for (size_t i = 0; i < filter.delay(); i += DF_FRAME) next();
    }
    size_t pos = block.size();
    Converter from_model({DF_SAMPLE_RATE, channels, total}, format.rate, [&](std::span<float> data) {
        while (!data.empty()) {
            if (pos == block.size()) {
                next();
                pos = 0;
            }
            const auto count = std::min(data.size(), block.size() - pos);
            std::copy_n(block.data() + pos, count, data.data());
            data = data.subspan(count);
            pos += count;
        }
    });

    std::vector<float> samples(DF_FRAME * channels);
    for (auto left = format.frames; left;) {
        const auto n = std::min<std::uint64_t>(DF_FRAME, left);
        auto part = std::span(samples).first(n * channels);
        if (filter.delay() == 0) input(part); // Bit-preserving bypass for PCM16 at any rate.
        else from_model.pull(part);
        output.write(part);
        left -= n;
    }
    output.finish();
}
} // namespace audio
