#include "audio.hpp"
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <mmsystem.h>
#include <array>
#include <stdexcept>

namespace audio {
namespace {
void check(MMRESULT result) {
    if (result != MMSYSERR_NOERROR) {
        char message[MAXERRORLENGTH]{};
        waveInGetErrorTextA(result, message, sizeof(message));
        throw std::runtime_error(std::string("Microphone error: ") + message);
    }
}

// WinMM owns each buffer from waveInAddBuffer until WHDR_DONE. An event
// wakes the processing thread, so no inference or disk I/O runs in a callback.
class Microphone {
    HANDLE ready = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    HWAVEIN device = nullptr;
    std::array<std::array<std::int16_t, DF_FRAME>, 16> samples{};
    std::array<WAVEHDR, 16> buffers{};
    size_t cursor = 0;
public:
    void start() {
        if (!ready) throw std::runtime_error("Cannot create microphone event");
        WAVEFORMATEX fmt{WAVE_FORMAT_PCM, 1, DF_SAMPLE_RATE, DF_SAMPLE_RATE * 2, 2, 16, 0};
        check(waveInOpen(&device, WAVE_MAPPER, &fmt, reinterpret_cast<DWORD_PTR>(ready),
                         0, CALLBACK_EVENT));
        for (size_t i = 0; i < buffers.size(); ++i) {
            auto& header = buffers[i];
            header.lpData = reinterpret_cast<char*>(samples[i].data());
            header.dwBufferLength = DF_FRAME * 2;
            check(waveInPrepareHeader(device, &header, sizeof(header)));
            check(waveInAddBuffer(device, &header, sizeof(header)));
        }
        check(waveInStart(device));
    }

    void read(std::span<float> out) {
        auto& header = buffers[cursor];
        while (!(header.dwFlags & WHDR_DONE)) {
            if (WaitForSingleObject(ready, 5000) != WAIT_OBJECT_0)
                throw std::runtime_error("Microphone timeout");
        }
        if (header.dwBytesRecorded != DF_FRAME * 2 || out.size() != DF_FRAME)
            throw std::runtime_error("Incomplete microphone frame");
        for (size_t i = 0; i < DF_FRAME; ++i) out[i] = samples[cursor][i] / 32767.f;
        check(waveInAddBuffer(device, &header, sizeof(header)));
        cursor = (cursor + 1) % buffers.size();
    }

    ~Microphone() {
        if (device) {
            waveInReset(device);
            for (auto& header : buffers)
                if (header.dwFlags & WHDR_PREPARED) waveInUnprepareHeader(device, &header, sizeof(header));
            waveInClose(device);
        }
        if (ready) CloseHandle(ready);
    }
};
} // namespace

void record(dfn::Filter& filter, unsigned seconds, WaveOutput& output, bool compensate) {
    Microphone mic;
    mic.start();
    enhance(filter, {DF_SAMPLE_RATE, 1, std::uint64_t(seconds) * DF_SAMPLE_RATE},
            [&](std::span<float> part) { mic.read(part); }, output, compensate);
}
} // namespace audio
