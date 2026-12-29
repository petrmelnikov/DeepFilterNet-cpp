#include "audio.hpp"
#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>

namespace audio {
namespace {
using U32 = std::uint32_t;
using Byte = unsigned char;

U32 le(const Byte* src, unsigned bytes) {
    U32 x = 0;
    for (unsigned i = 0; i < bytes; ++i) x |= U32(src[i]) << (8 * i);
    return x;
}

void put(std::ostream& out, U32 value, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i) out.put(static_cast<char>((value >> (i * 8)) & 255));
}

void load(std::istream& in, Byte* data, size_t count) {
    if (!in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(count)))
        throw std::runtime_error("Truncated WAV file");
}
} // namespace

WaveInput::WaveInput(const std::filesystem::path& path)
    : file(path, std::ios::binary | std::ios::ate) {
    if (!file) throw std::runtime_error("Cannot open input WAV");
    const auto length = static_cast<std::streamoff>(file.tellg());
    file.seekg(0);
    Byte header[40];
    load(file, header, 12);
    if (std::memcmp(header, "RIFF", 4) || std::memcmp(header + 8, "WAVE", 4))
        throw std::runtime_error("Expected a RIFF/WAVE file");
    std::streamoff data_pos = -1;
    U32 data_size = 0;
    for (std::streamoff pos = 12; pos + 8 <= length; ) {
        file.seekg(pos);
        load(file, header, 8);
        const auto size = le(header + 4, 4);
        pos += 8;
        if (pos + size > length) throw std::runtime_error("Truncated WAV chunk");
        if (!std::memcmp(header, "fmt ", 4)) {
            if (size < 16) throw std::runtime_error("Invalid WAV format header");
            load(file, header, std::min<U32>(size, 40));
            encoding = le(header, 2);
            format.channels = le(header + 2, 2);
            format.rate = le(header + 4, 4);
            const auto bits = le(header + 14, 2);
            bytes = bits / 8;
            if (encoding == 0xfffe && size >= 40) encoding = le(header + 24, 4);
            if (!format.channels || format.channels > 64 || format.rate < 8000 ||
                format.rate > 192000 || bits % 8 || le(header + 12, 2) != format.channels * bytes ||
                !((encoding == 1 && bytes >= 1 && bytes <= 4) || (encoding == 3 && bytes == 4)))
                throw std::runtime_error("Expected PCM8/16/24/32 or float32 WAV, 8 to 192 kHz");
        } else if (!std::memcmp(header, "data", 4)) {
            data_pos = pos;
            data_size = size;
        }
        if (encoding && data_pos >= 0) break;
        pos += size;
        pos += size & 1;
    }
    if (data_pos < 0 || !encoding || data_size % (bytes * format.channels))
        throw std::runtime_error("Missing or incomplete WAV audio");
    format.frames = data_size / (bytes * format.channels);
    file.seekg(data_pos);
}

void WaveInput::read(std::span<float> out) {
    buffer.resize(out.size() * bytes);
    load(file, buffer.data(), buffer.size());
    const auto* src = buffer.data();
    const float scale = static_cast<float>((U32(1) << (bytes * 8 - 1)) - 1);
    for (auto& sample : out) {
        const auto x = le(src, bytes);
        if (encoding == 3) sample = std::bit_cast<float>(x);
        else if (bytes == 1) sample = (static_cast<int>(x) - 128) / 128.f;
        else {
            const unsigned shift = 32 - bytes * 8;
            sample = static_cast<float>(std::bit_cast<std::int32_t>(x << shift) >> shift) / scale;
        }
        src += bytes;
    }
}

WaveOutput::WaveOutput(const std::filesystem::path& path, Format format) {
    const auto size = format.frames * format.channels * 2;
    if (size > 0xffffffffu - 36) throw std::runtime_error("Output exceeds RIFF size limit");
    file.open(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot create output WAV");
    const auto channels = static_cast<U32>(format.channels);
    file.write("RIFF", 4);
    put(file, static_cast<U32>(36 + size), 4);
    file.write("WAVEfmt ", 8);
    put(file, 16, 4);
    put(file, 1, 2);
    put(file, channels, 2);
    put(file, format.rate, 4);
    put(file, format.rate * channels * 2, 4);
    put(file, channels * 2, 2);
    put(file, 16, 2);
    file.write("data", 4);
    put(file, static_cast<U32>(size), 4);
}

void WaveOutput::write(std::span<const float> samples) {
    buffer.resize(samples.size() * 2);
    auto* p = buffer.data();
    for (const float sample : samples) {
        if (!std::isfinite(sample)) throw std::runtime_error("Non-finite output sample");
        const auto x = static_cast<std::int16_t>(std::clamp(sample * 32767.f, -32768.f, 32767.f));
        *p++ = static_cast<Byte>(x);
        *p++ = static_cast<Byte>(static_cast<std::uint16_t>(x) >> 8);
    }
    if (!file.write(reinterpret_cast<const char*>(buffer.data()),
                    static_cast<std::streamsize>(buffer.size())))
        throw std::runtime_error("Could not write WAV data");
}

void WaveOutput::finish() {
    file.close();
    if (!file) throw std::runtime_error("Could not finalize WAV");
}
} // namespace audio
