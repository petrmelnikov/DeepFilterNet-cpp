#include "audio.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace {
namespace fs = std::filesystem;
using Frame = std::array<float, DF_FRAME>;
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Integer-only fixture generator. reference*.wav were produced by the official
// 0.5.6 CLI with this input encoded as PCM16 and delay compensation disabled.
std::vector<float> signal() {
    std::uint32_t state = 12345678;
    std::vector<float> samples(60 * DF_FRAME);
    for (int i = 0; i < int(samples.size()); ++i) {
        state = 1664525u * state + 1013904223u;
        const int period = 210 + (i / 2400) * 3;
        const int ramp = (i % period) * 24000 / period - 12000;
        const int x = int(state >> 20) - 2048 + ((i / 4800) % 3 ? ramp : 0);
        samples[i] = float(x) / 32767.f;
    }
    return samples;
}

void reference(const fs::path& model, const fs::path& wav, size_t delay) {
    dfn::Filter filter(model);
    require(filter.delay() == delay, "Wrong algorithmic delay");
    auto samples = signal();
    audio::WaveInput input(wav);
    require(input.format.frames == samples.size() && input.format.rate == DF_SAMPLE_RATE &&
            input.format.channels == 1, "Invalid reference format");
    std::vector<float> original(samples.size());
    input.read(original);

    auto process = [&](std::vector<float>& data) {
        for (size_t pos = 0; pos < data.size(); pos += DF_FRAME) {
            auto frame = std::span(data).subspan(pos, DF_FRAME);
            const float snr = filter.process(frame, frame);
            require(snr >= -15 && snr <= 35, "Invalid local SNR");
        }
    };
    process(samples);
    double sum = 0, peak = 0;
    for (size_t i = 0; i < samples.size(); ++i) {
        require(std::isfinite(samples[i]), "Non-finite samples");
        const auto error = std::abs(std::trunc(samples[i] * 32767.) - std::round(original[i] * 32767.));
        sum += error;
        peak = std::max(peak, error);
    }
    std::cout << "Peak and mean PCM16 error " << peak << " " << sum / samples.size() << '\n';
    require(peak <= 2 && sum / samples.size() < .02, "Reference mismatch");
    filter.reset();
    auto again = signal();
    process(again);
    require(samples == again, "Reset did not restore the initial state");
}

void api(const fs::path& model) {
    require(!df_create("missing-directory", 100, nullptr) && *df_last_error(), "Missing model accepted");
    require(!df_create_multi(nullptr, 100, 0, 0), "Invalid channel count accepted");
    require(std::isnan(df_process_frame(nullptr, nullptr, nullptr)), "Invalid arguments accepted");
    const auto path = model.u8string();
    auto state = std::unique_ptr<DFState, decltype(&df_free)>(
        df_create(reinterpret_cast<const char*>(path.c_str()), 100, "info"), df_free);
    auto* f = state.get();
    require(f && df_get_frame_length(f) == DF_FRAME, "Wrong frame length");
    auto* message = df_next_log_msg(f);
    require(message && !df_next_log_msg(f), "Startup log");
    df_free_log_msg(message);
    Frame silence{}, out{};
    for (int i = 0; i < 10; ++i) {
        df_process_frame(f, silence.data(), out.data());
        require(out == silence, "Silence generated audio");
    }
    out[0] = std::numeric_limits<float>::quiet_NaN();
    require(std::isnan(df_process_frame(f, out.data(), out.data())), "NaN accepted");
    const auto data = signal();
    df_set_atten_lim(f, 0);
    df_process_frame(f, data.data(), out.data());
    require(df_get_delay(f) == 0 && std::equal(out.begin(), out.end(), data.begin()), "Bypass");
    df_set_atten_lim(f, 100);
    df_reset(f);
    df_set_thresholds(f, -15, -20, -20);
    for (int i = 0; i < 16; ++i) {
        df_process_frame(f, data.data() + i * DF_FRAME, out.data());
        for (size_t j = 0; j < out.size(); ++j) {
            const auto x = i < 3 ? 0.f : data[(i - 3) * DF_FRAME + j];
            require(std::abs(x - out[j]) < 2e-6f, "STFT reconstruction or delay");
        }
    }
    df_set_atten_lim(f, 0);
    df_process_frame(f, data.data(), out.data());
    df_set_atten_lim(f, 100);
    df_process_frame(f, silence.data(), out.data());
    require(out == silence, "Played stale samples after bypass");
    df_reset(f);
    std::array<float, 962> spectrum{};
    std::array<float, 32> gains{};
    std::array<float, 960> coefficients{};
    auto* g = gains.data();
    auto* c = coefficients.data();
    df_process_frame_raw(f, spectrum.data(), &g, &c);
    require(!g && !c, "Skipped spectral stages");
    df_set_thresholds(f, -15, 35, 35);
    g = gains.data();
    c = coefficients.data();
    spectrum[10] = .01f;
    const auto snr = df_process_frame_raw(f, spectrum.data(), &g, &c);
    require(std::isfinite(snr) && g && c && *std::max_element(g, g + 32) <= 1.f &&
            *std::min_element(g, g + 32) >= 0.f, "Raw gains invalid");
    require(std::inner_product(c, c + 960, c, 0.f) > 0, "Empty DF coefficients");
}

void stereo(const fs::path& model) {
    dfn::Filter mono(model), pair(model, 2, 100, DF_MASK_INDEPENDENT);
    auto data = signal();
    Frame out{};
    std::array<float, 2 * DF_FRAME> stereo_frame{};
    for (int i = 0; i < 40; ++i) {
        auto frame = std::span(data).subspan(i * DF_FRAME, DF_FRAME);
        mono.process(frame, out);
        for (size_t j = 0; j < frame.size(); ++j) stereo_frame[2 * j] = frame[j];
        pair.process(stereo_frame, stereo_frame);
        for (size_t j = 0; j < frame.size(); ++j) {
            require(stereo_frame[2 * j] == out[j], "Independent channel mismatch");
            require(stereo_frame[2 * j + 1] == 0, "Stereo crosstalk");
        }
    }
    bool rejected = false;
    try { pair.process(out, out); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Wrong-sized block accepted");
}

void files(const fs::path& model) {
    dfn::Filter filter(model, 2);
    filter.set_thresholds(-15, -20, -20); // Identity transform with actual overlap/add.
    for (unsigned rate : {8000u, 16000u, 44100u, 48000u, 96000u, 192000u}) {
        filter.reset();
        const size_t count = rate / 4 + 17;
        const audio::Format format{rate, 2, count};
        std::vector<float> x(2 * count), y(2 * count);
        for (size_t i = 0; i < count; ++i) x[2 * i] = .4f * std::sin(float(i) * 1234.f / rate);
        const auto path = fs::path("roundtrip-" + std::to_string(rate) + ".wav");
        size_t pos = 0;
        {
            audio::WaveOutput output(path, format);
            audio::enhance(filter, format, [&](std::span<float> part) {
                require(pos + part.size() <= x.size(), "Read past end");
                std::copy_n(x.data() + pos, part.size(), part.data());
                pos += part.size();
            }, output, true);
            require(pos == x.size(), "Incomplete read");
            audio::WaveInput input(path);
            require(input.format.channels == 2 && input.format.rate == rate &&
                    input.format.frames == count, "Changed WAV format or length");
            input.read(y);
        }
        fs::remove(path);
        for (size_t i = 200; i < count - 200; ++i) {
            require(std::abs(x[2 * i] - y[2 * i]) < .0003f, "Resampling error");
            require(y[2 * i + 1] == 0, "Crosstalk during resampling");
        }
        require(std::abs(y[y.size() - 2]) > .001f, "Dropped final partial frame");
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 3, "Expected test name and source directory");
        const std::string name = argv[1];
        const fs::path root = argv[2];
        const auto model = root / "models/DeepFilterNet3";
        if (name == "reference") reference(model, root / "tests/reference.wav", 1440);
        else if (name == "low_latency")
            reference(root / "models/DeepFilterNet3_ll", root / "tests/reference-ll.wav", 480);
        else if (name == "api") api(model);
        else if (name == "stereo") stereo(model);
        else if (name == "wav") files(model);
        else throw std::runtime_error("Unknown test");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
