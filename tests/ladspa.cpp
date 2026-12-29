#include <ladspa.h>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("LADSPA host test failed");
}

void exercise(const LADSPA_Descriptor* desc, unsigned channels) {
    require(desc && desc->PortCount == channels * 2 + 6);
    require(!desc->instantiate(desc, 44100));
    auto inst = desc->instantiate(desc, 48000);
    require(inst);
    // Keep STFT/ISTFT active but skip mask and DF. Expect an unaltered
    // impulse after 3 algorithmic hops + 1 host hop + 2 extra hops.
    float controls[] = {100, -15, -15, -15, 2, 0};
    for (unsigned i = 0; i < 6; ++i)
        desc->connect_port(inst, 2 * channels + i, controls + i);
    std::array<float, 4096> left{}, right{};
    left[71] = .25f;
    right[151] = -.125f;
    desc->activate(inst);
    unsigned offset = 0;
    for (unsigned n : {1u, 137u, 512u, 480u, 65u, 2048u, 853u}) {
        for (unsigned c = 0; c < channels; ++c) {
            auto* p = (c == 0 ? left : right).data() + offset;
            desc->connect_port(inst, c, p);
            desc->connect_port(inst, channels + c, p); // In-place
        }
        desc->run(inst, n);
        offset += n;
    }
    desc->cleanup(inst);
    require(offset == left.size());
    for (unsigned i = 0; i < offset; ++i) {
        require(std::abs(left[i] - (i == 2951 ? .25f : 0.f)) < 1e-6f);
        if (channels == 2) require(std::abs(right[i] - (i == 3031 ? -.125f : 0.f)) < 1e-6f);
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2);
#ifdef _WIN32
        auto lib = LoadLibraryA(argv[1]);
        require(lib);
        auto get = reinterpret_cast<LADSPA_Descriptor_Function>(
            reinterpret_cast<void*>(GetProcAddress(lib, "ladspa_descriptor")));
#else
        auto lib = dlopen(argv[1], RTLD_NOW);
        require(lib);
        auto get = reinterpret_cast<LADSPA_Descriptor_Function>(dlsym(lib, "ladspa_descriptor"));
#endif
        require(get && !get(2));
        exercise(get(0), 1);
        exercise(get(1), 2);
#ifdef _WIN32
        FreeLibrary(lib);
#else
        dlclose(lib);
#endif
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
