#include "deep_filter.h"
#include "dsp.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>

using namespace dfn::detail;

struct DFState {
    Weights weights;
    Transform transform;
    std::vector<Channel> channels;
    int reduction;
    float dry = 0, beta = 0;
    Thresholds limits;
    bool log_ready = false;

    DFState(const std::filesystem::path& dir, size_t count, int mode)
        : weights(dir), channels(count), reduction(mode) {}
};

namespace {
thread_local char error[512]{};

float fail(const char* message) {
    std::snprintf(error, sizeof(error), "%s", message);
    return std::numeric_limits<float>::quiet_NaN();
}

void reduce(DFState& state) {
    auto& channels = state.channels;
    if (channels.size() == 1 || state.reduction == DF_MASK_INDEPENDENT) return;
    Vec<32> mask{};
    for (const auto& ch : channels) {
        for (size_t i = 0; i < mask.size(); ++i) {
            if (state.reduction == DF_MASK_MAX) mask[i] = std::max(mask[i], ch.gains[i]);
            else mask[i] += ch.gains[i] / static_cast<float>(channels.size());
        }
    }
    for (auto& ch : channels) ch.gains = mask;
}
} // namespace

extern "C" {
const char* df_last_error() { return error; }

DFState* df_create_multi(const char* directory, float db, size_t count, int mode) {
    if (!count || count > 64 || mode < 0 || mode > 2 || !std::isfinite(db)) {
        fail("Invalid number of channels, mask mode or attenuation");
        return nullptr;
    }
    try {
        const auto text = directory ? directory : "models/DeepFilterNet3";
        std::u8string utf8(std::strlen(text), u8'\0');
        std::memcpy(utf8.data(), text, utf8.size());
        auto state = std::make_unique<DFState>(std::filesystem::path(utf8), count, mode);
        df_set_atten_lim(state.get(), db);
        return state.release();
    } catch (const std::exception& e) {
        fail(e.what());
    } catch (...) {
        fail("Could not initialize DeepFilterNet3");
    }
    return nullptr;
}

DFState* df_create(const char* directory, float db, const char* level) {
    auto* state = df_create_multi(directory, db, 1, DF_MASK_MAX);
    if (state && level)
        state->log_ready = !std::strcmp(level, "info") || !std::strcmp(level, "debug")
                        || !std::strcmp(level, "trace");
    return state;
}

char* df_next_log_msg(DFState* state) {
    if (!state || !state->log_ready) return nullptr;
    constexpr char message[] = "DeepFilterNet3 initialized (48000 Hz, 480 samples per frame)";
    auto* result = new (std::nothrow) char[sizeof(message)];
    if (result) {
        std::memcpy(result, message, sizeof(message));
        state->log_ready = false;
    }
    return result;
}

void df_free_log_msg(char* message) { delete[] message; }
void df_free(DFState* state) { delete state; }
void df_reset(DFState* state) {
    if (!state) return;
    for (auto& ch : state->channels) {
        std::destroy_at(&ch);
        std::construct_at(&ch);
    }
}

size_t df_get_frame_length(const DFState* state) { return state ? DF_FRAME : 0; }
size_t df_get_delay(const DFState* state) {
    if (!state || state->dry == 1.f) return 0;
    return state->weights.low_latency ? DF_FRAME : DF_DELAY;
}

void df_set_atten_lim(DFState* state, float db) {
    if (!state || !std::isfinite(db)) return;
    db = std::abs(db);
    // Bypass does not advance the FFT or GRUs. Never replay audio from
    // before bypass when the host re-enables noise suppression.
    if (state->dry == 1.f && db >= .01f) df_reset(state);
    state->dry = db >= 100 ? 0.f : db < .01f ? 1.f : std::pow(10.f, -db / 20.f);
}

void df_set_post_filter_beta(DFState* state, float beta) {
    if (state && std::isfinite(beta)) state->beta = std::max(0.f, beta);
}

void df_set_thresholds(DFState* state, float minimum, float erb, float df) {
    if (state && std::isfinite(minimum) && std::isfinite(erb) && std::isfinite(df))
        state->limits = {minimum, erb, df};
}

float df_process_frame(DFState* state, const float* input, float* output) {
    if (!state || !input || !output) return fail("Null state or audio buffer");
    const auto count = state->channels.size();
    for (size_t i = 0; i < count * DF_FRAME; ++i)
        if (!std::isfinite(input[i])) return fail("Non-finite audio sample");
    if (state->dry == 1.f) {
        std::memmove(output, input, count * DF_FRAME * sizeof(float));
        return 35.f;
    }
    float snr = 0;
    for (size_t c = 0; c < count; ++c) {
        auto& ch = state->channels[c];
        ch.analyze(state->transform, input + c, count);
        snr += ch.predict(state->transform, state->weights, ch.spectra[(ch.cursor + 4) % 5],
                          state->limits);
    }
    reduce(*state);
    for (size_t c = 0; c < count; ++c)
        state->channels[c].synthesize(state->transform, state->dry, state->beta, output + c, count);
    return snr / static_cast<float>(count);
}

float df_process_frame_raw(DFState* state, const float* input, float** gains, float** coeff) {
    if (!state || state->channels.size() != 1 || !input || !gains || !*gains || !coeff || !*coeff)
        return fail("Expected mono state and caller-owned spectral buffers");
    auto& ch = state->channels[0];
    Spectrum x;
    for (size_t i = 0; i < x.size(); ++i) {
        if (!std::isfinite(input[i * 2]) || !std::isfinite(input[i * 2 + 1]))
            return fail("Non-finite spectrum");
        x[i] = {input[i * 2], input[i * 2 + 1]};
    }
    const auto snr = ch.predict(state->transform, state->weights, x, state->limits);
    if (!ch.use_mask && snr >= state->limits.minimum) *gains = nullptr;
    else std::copy(ch.gains.begin(), ch.gains.end(), *gains);
    if (!ch.use_df) *coeff = nullptr;
    else {
        for (size_t f = 0; f < 96; ++f)
            for (size_t t = 0; t < 5; ++t)
                std::copy_n(ch.coefficients.data() + f * 10 + t * 2, 2, *coeff + (t * 96 + f) * 2);
    }
    return snr;
}
} // extern "C"
