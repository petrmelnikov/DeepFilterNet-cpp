#pragma once
#include "deep_filter.h"
#include <cmath>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>

namespace dfn {
class Filter {
    std::unique_ptr<DFState, decltype(&df_free)> state_{nullptr, df_free};
    size_t channels_;
public:
    explicit Filter(const std::filesystem::path& directory, size_t channels = 1,
                    float attenuation_db = 100.f, int reduction = DF_MASK_MAX)
        : channels_(channels) {
        const auto path = directory.u8string();
        state_.reset(df_create_multi(reinterpret_cast<const char*>(path.c_str()),
                                     attenuation_db, channels, reduction));
        if (!state_) throw std::runtime_error(df_last_error());
    }

    size_t channels() const noexcept { return channels_; }
    size_t delay() const noexcept { return df_get_delay(state_.get()); }
    void reset() noexcept { df_reset(state_.get()); }
    void set_attenuation(float db) noexcept { df_set_atten_lim(state_.get(), db); }
    void set_post_filter(float beta) noexcept { df_set_post_filter_beta(state_.get(), beta); }
    void set_thresholds(float minimum, float erb, float df) noexcept {
        df_set_thresholds(state_.get(), minimum, erb, df);
    }

    float process(std::span<const float> input, std::span<float> output) {
        if (input.size() != DF_FRAME * channels_ || output.size() != input.size())
            throw std::invalid_argument("Expected 480 samples per channel");
        const auto snr = df_process_frame(state_.get(), input.data(), output.data());
        if (!std::isfinite(snr)) throw std::runtime_error(df_last_error());
        return snr;
    }
};
} // namespace dfn
