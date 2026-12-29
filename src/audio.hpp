#pragma once
#include "deep_filter.hpp"
#include <cstdint>
#include <functional>
#include <fstream>
#include <vector>

namespace audio {
// read() fills exactly the requested interleaved samples. Callers track the
// number of remaining frames, including a possible partial final hop.
using Reader = std::function<void(std::span<float>)>;
struct Format {
    unsigned rate;
    size_t channels;
    std::uint64_t frames;
};

class WaveInput {
    std::ifstream file;
    unsigned encoding = 0, bytes = 0;
    std::vector<unsigned char> buffer;
public:
    Format format{};
    explicit WaveInput(const std::filesystem::path& path);
    void read(std::span<float> out);
};

class WaveOutput {
    std::ofstream file;
    std::vector<unsigned char> buffer;
public:
    WaveOutput(const std::filesystem::path& path, Format format);
    void write(std::span<const float> samples);
    void finish();
};

void enhance(dfn::Filter& filter, Format format, const Reader& input,
             WaveOutput& output, bool compensate);

#ifdef _WIN32
void record(dfn::Filter& filter, unsigned seconds, WaveOutput& output, bool compensate);
#endif
} // namespace audio
