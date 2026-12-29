#include "audio.hpp"
#include <charconv>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <optional>
#include <string>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace fs = std::filesystem;
namespace {
void usage() {
    std::cout << R"(DeepFilterNet3 | C++20 | 48 kHz CPU
Usage: deep-filter [options] input.wav [other.wav ...]
  -o, --output-dir DIR    Destination directory (default out)
  -m, --model DIR         Folder with enc.onnx, erb_dec.onnx and df_dec.onnx
      --low-latency       DeepFilterNet3 LL, 10 ms instead of 30 ms delay
  -a, --atten-lim-db DB   Maximum attenuation, 0 bypasses processing (default 100)
      --pf                Enable post-filter
      --pf-beta VALUE     Post-filter strength (default 0.02, implies --pf)
  -D, --compensate-delay  Align WAV and flush final samples (default)
      --keep-delay        Keep the real-time delay, truncate at input duration
      --min-db-thresh DB  Mute below this local SNR (default -15)
      --max-db-erb-thresh DB  Skip both stages above this SNR (default 35)
      --max-db-df-thresh DB   Skip deep filtering above this SNR (default 35)
      --reduce-mask N     0 independent, 1 maximum (default), 2 mean
      --force             Replace existing output files
  -v, --verbose           Show elapsed time and real-time factor
)";
#ifdef _WIN32
    std::cout << "      --mic SECONDS       Record default microphone to microphone.wav (mono)\n";
#endif
}

std::string utf8(const fs::path& path) {
    auto u = path.u8string();
    return {reinterpret_cast<const char*>(u.data()), u.size()};
}

fs::path default_model(const fs::path& program) {
    auto executable = fs::absolute(program);
#ifdef _WIN32
    std::wstring path(32768, L'\0');
    auto length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (length && length < path.size()) executable = path.substr(0, length);
#elif defined(__linux__)
    std::error_code ec;
    auto path = fs::read_symlink("/proc/self/exe", ec);
    if (!ec) executable = path;
#endif
    return executable.parent_path() / "models" / "DeepFilterNet3";
}

template<class T>
T number(const fs::path& value) {
    const auto s = utf8(value);
    T n{};
    auto [end, err] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (err != std::errc{} || end != s.data() + s.size() || !std::isfinite(n))
        throw std::invalid_argument("Invalid number: " + s);
    return n;
}

struct Options {
    fs::path model, output = "out";
    std::vector<fs::path> files;
    float db = 100, beta = 0, minimum = -15, max_erb = 35, max_df = 35;
    int mask = DF_MASK_MAX;
    unsigned seconds = 0;
    bool force = false, compensate = true, verbose = false;
};

Options parse(const std::vector<fs::path>& args) {
    Options opts;
    opts.model = default_model(args[0]);
    bool positional = false;
    for (size_t i = 1; i < args.size(); ++i) {
        const auto key = utf8(args[i]);
        auto value = [&]() -> const fs::path& {
            if (++i == args.size()) throw std::invalid_argument("Missing value for " + key);
            return args[i];
        };
        if (positional || !key.starts_with("-")) opts.files.push_back(args[i]);
        else if (key == "--") positional = true;
        else if (key == "-o" || key == "--output-dir") opts.output = value();
        else if (key == "-m" || key == "--model") opts.model = value();
        else if (key == "--low-latency") opts.model = default_model(args[0]).parent_path() / "DeepFilterNet3_ll";
        else if (key == "-a" || key == "--atten-lim-db") opts.db = number<float>(value());
        else if (key == "--pf") { if (opts.beta == 0) opts.beta = .02f; }
        else if (key == "--pf-beta") opts.beta = number<float>(value());
        else if (key == "-D" || key == "--compensate-delay") opts.compensate = true;
        else if (key == "--keep-delay") opts.compensate = false;
        else if (key == "--min-db-thresh") opts.minimum = number<float>(value());
        else if (key == "--max-db-erb-thresh") opts.max_erb = number<float>(value());
        else if (key == "--max-db-df-thresh") opts.max_df = number<float>(value());
        else if (key == "--reduce-mask") opts.mask = number<int>(value());
        else if (key == "--force") opts.force = true;
        else if (key == "-v" || key == "--verbose" || key == "-vv") opts.verbose = true;
#ifdef _WIN32
        else if (key == "--mic") {
            opts.seconds = number<unsigned>(value());
            if (!opts.seconds || opts.seconds > 43200)
                throw std::invalid_argument("Microphone duration must be 1 to 43200 seconds");
        }
#endif
        else throw std::invalid_argument("Unknown option: " + key);
    }
    if ((opts.seconds != 0) == !opts.files.empty())
        throw std::invalid_argument("Choose one input mode. See --help");
    if (opts.db < 0 || opts.db > 100 || opts.beta < 0 || opts.mask < 0 || opts.mask > 2)
        throw std::invalid_argument("Invalid attenuation, beta or mask setting");
    return opts;
}

// Complete the new WAV before touching an existing destination.
template<class Write>
void save(const Options& opts, const fs::path& name, audio::Format format, Write write) {
    const auto dest = opts.output / name;
    if (fs::exists(dest)) {
        for (const auto& file : opts.files) {
            if (fs::equivalent(file, dest)) throw std::runtime_error("Refusing to overwrite an input WAV");
        }
        if (!opts.force) throw std::runtime_error("Already exists, use --force: " + utf8(dest));
    }
    auto temp = dest;
    temp += ".partial-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    try {
        audio::WaveOutput output(temp, format);
        write(output);
        fs::rename(temp, dest);
    } catch (...) {
        std::error_code ec;
        fs::remove(temp, ec);
        throw;
    }
    std::cout << "Saved " << utf8(dest) << '\n';
}

int run(const std::vector<fs::path>& args) {
    if (args.size() == 1 || args[1] == "--help" || args[1] == "-h") {
        usage();
        return 0;
    }
    const auto opts = parse(args);
    fs::create_directories(opts.output);
    std::optional<dfn::Filter> filter;
    auto prepare = [&](size_t channels) {
        if (filter && filter->channels() == channels) filter->reset();
        else filter.emplace(opts.model, channels, opts.db, opts.mask);
        filter->set_post_filter(opts.beta);
        filter->set_thresholds(opts.minimum, opts.max_erb, opts.max_df);
    };
#ifdef _WIN32
    if (opts.seconds) {
        prepare(1);
        save(opts, "microphone.wav", {DF_SAMPLE_RATE, 1, std::uint64_t(opts.seconds) * DF_SAMPLE_RATE},
             [&](auto& out) {
                 std::cout << "Recording " << opts.seconds << " seconds...\n" << std::flush;
                 audio::record(*filter, opts.seconds, out, opts.compensate);
             });
    }
#endif
    for (const auto& file : opts.files) {
        audio::WaveInput input(file);
        prepare(input.format.channels);
        const auto start = std::chrono::steady_clock::now();
        save(opts, file.filename(), input.format, [&](auto& out) {
            audio::enhance(*filter, input.format, [&](auto part) { input.read(part); },
                           out, opts.compensate);
        });
        if (opts.verbose && input.format.frames) {
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
            const double seconds = double(input.format.frames) / input.format.rate;
            std::cout << std::fixed << std::setprecision(4) << seconds << " s audio in "
                      << elapsed.count() << " s, RTF " << elapsed.count() / seconds << '\n';
        }
    }
    return 0;
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    try {
        return run(std::vector<fs::path>(argv, argv + argc));
    } catch (const std::exception& e) {
        std::cerr << "deep-filter: " << e.what() << '\n';
        return 1;
    }
}
