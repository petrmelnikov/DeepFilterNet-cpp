#include "deep_filter.h"
#include <ladspa.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <memory>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {
namespace fs = std::filesystem;
constexpr int input = LADSPA_PORT_AUDIO | LADSPA_PORT_INPUT;
constexpr int output = LADSPA_PORT_AUDIO | LADSPA_PORT_OUTPUT;
constexpr int control = LADSPA_PORT_CONTROL | LADSPA_PORT_INPUT;
constexpr int bounds = LADSPA_HINT_BOUNDED_BELOW | LADSPA_HINT_BOUNDED_ABOVE;
constexpr int minimum = bounds | LADSPA_HINT_DEFAULT_MINIMUM;
constexpr int maximum = bounds | LADSPA_HINT_DEFAULT_MAXIMUM;
constexpr int mono_ports[] = {input, output, control, control, control, control, control, control};
constexpr int stereo_ports[] = {input, input, output, output, control, control, control, control, control, control};
constexpr const char* names[] = {"Audio In L", "Audio In R", "Audio Out L", "Audio Out R",
    "Attenuation Limit (dB)", "Min processing threshold (dB)", "Max ERB processing threshold (dB)",
    "Max DF processing threshold (dB)", "Min Processing Buffer (frames)", "Post Filter Beta"};
constexpr const char* mono_names[] = {"Audio In", "Audio Out", names[4], names[5], names[6],
                                       names[7], names[8], names[9]};
constexpr LADSPA_PortRangeHint hints[] = {{}, {}, {}, {}, {maximum, 0, 100}, {minimum, -15, 35},
    {maximum, -15, 35}, {maximum, -15, 35}, {minimum | LADSPA_HINT_INTEGER, 0, 10}, {minimum, 0, .05f}};

fs::path model_path() {
#ifdef _WIN32
    wchar_t text[32768];
    const auto n = GetEnvironmentVariableW(L"DF_MODEL_DIR", text, 32768);
    if (n && n < 32768) return text;
    HMODULE module = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(hints), &module) ||
        !GetModuleFileNameW(module, text, 32768)) return {};
    fs::path file = text;
#else
    if (const auto* path = std::getenv("DF_MODEL_DIR")) return path;
    Dl_info info{};
    if (!dladdr(hints, &info)) return {};
    fs::path file = info.dli_fname;
#endif
    const auto dir = file.parent_path();
    const auto local = dir / "models/DeepFilterNet3";
    if (fs::exists(local)) return local;
    return dir / "../../bin/models/DeepFilterNet3";
}

// Adapt any host block size to one 480-sample hop. One hop of buffering
// allows the host to use the same memory for its input and output ports.
struct Instance {
    std::unique_ptr<DFState, decltype(&df_free)> filter{nullptr, df_free};
    size_t channels = 1, position = 0, head = 0;
    float* ports[10]{};
    using Block = std::array<float, DF_FRAME * 2>;
    Block samples{};
    std::array<Block, 11> history{};

    void run(unsigned long frames) {
        const auto controls = ports + 2 * channels;
        df_set_atten_lim(filter.get(), *controls[0]);
        df_set_thresholds(filter.get(), *controls[1], *controls[2], *controls[3]);
        df_set_post_filter_beta(filter.get(), *controls[5]);
        const size_t extra = std::isfinite(*controls[4])
            ? static_cast<size_t>(std::clamp(*controls[4], 0.f, 10.f)) : 0;
        for (size_t i = 0; i < frames; ++i) {
            for (size_t c = 0; c < channels; ++c) samples[position * channels + c] = ports[c][i];
            const auto& out = history[(head + 10 - extra) % 11];
            for (size_t c = 0; c < channels; ++c) ports[channels + c][i] = out[position * channels + c];
            if (++position == DF_FRAME) {
                if (!std::isfinite(df_process_frame(filter.get(), samples.data(), history[head].data())))
                    history[head].fill(0);
                position = 0;
                head = (head + 1) % history.size();
            }
        }
    }
};

LADSPA_Handle create(const LADSPA_Descriptor* descriptor, unsigned long rate) {
    if (rate != DF_SAMPLE_RATE) return nullptr;
    try {
        auto inst = std::make_unique<Instance>();
        inst->channels = descriptor->UniqueID == 7843795 ? 1 : 2;
        const auto path = model_path().u8string();
        inst->filter.reset(df_create_multi(reinterpret_cast<const char*>(path.c_str()),
                                           100, inst->channels, DF_MASK_MAX));
        return inst->filter ? inst.release() : nullptr;
    } catch (...) {
        return nullptr;
    }
}

void connect(LADSPA_Handle h, unsigned long index, float* ptr) {
    static_cast<Instance*>(h)->ports[index] = ptr;
}
void activate(LADSPA_Handle h) {
    auto& inst = *static_cast<Instance*>(h);
    df_reset(inst.filter.get());
    inst.position = inst.head = 0;
    for (auto& block : inst.history) block.fill(0);
}
void run(LADSPA_Handle h, unsigned long n) { static_cast<Instance*>(h)->run(n); }
void cleanup(LADSPA_Handle h) { delete static_cast<Instance*>(h); }

const LADSPA_Descriptor descriptors[] = {
    {7843795, "deep_filter_mono", 0, "DeepFilter Mono", "DeepFilterNet C++", "MIT",
     8, mono_ports, mono_names, hints + 2, nullptr, create, connect, activate, run,
     nullptr, nullptr, nullptr, cleanup},
    {7843796, "deep_filter_stereo", 0, "DeepFilter Stereo", "DeepFilterNet C++", "MIT",
     10, stereo_ports, names, hints, nullptr, create, connect, activate, run,
     nullptr, nullptr, nullptr, cleanup}
};
} // namespace

extern "C" const LADSPA_Descriptor* ladspa_descriptor(unsigned long index) {
    return index < 2 ? &descriptors[index] : nullptr;
}
