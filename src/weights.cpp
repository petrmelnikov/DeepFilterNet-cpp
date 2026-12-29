#include "weights.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <span>
#include <stdexcept>
#include <string>

namespace dfn::detail {
namespace {
using Bytes = std::span<const unsigned char>;
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);

[[noreturn]] void malformed() {
    throw std::runtime_error("Malformed or unsupported DeepFilterNet3 ONNX file");
}

// Only reads protobuf fields required for the float weights in this export.
// The computation graph itself is implemented in network.cpp.
struct Message {
    Bytes rest;
    std::uint64_t number{};
    Bytes bytes{};

    Bytes take(std::uint64_t n) {
        if (n > rest.size()) malformed();
        auto result = rest.first(static_cast<size_t>(n));
        rest = rest.subspan(result.size());
        return result;
    }

    std::uint64_t varint() {
        std::uint64_t value = 0;
        for (int shift = 0; shift <= 63; shift += 7) {
            const auto c = take(1)[0];
            if (shift == 63 && c > 1) malformed();
            value |= std::uint64_t(c & 127) << shift;
            if (!(c & 128)) return value;
        }
        malformed();
    }

    unsigned next() {
        if (rest.empty()) return 0;
        const auto key = varint();
        if (key < 8 || key > 0xffffffffu) malformed();
        bytes = {};
        number = 0;
        switch (key & 7) {
        case 0: number = varint(); break;
        case 1: take(8); break;
        case 2: bytes = take(varint()); break;
        case 5: take(4); break;
        default: malformed();
        }
        return static_cast<unsigned>(key >> 3);
    }

    std::string text() const {
        if (bytes.empty() || bytes.size() > 1024) malformed();
        return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
    }
};

struct Array {
    std::vector<std::uint64_t> shape;
    Bytes data;
};

class Graph {
    std::vector<unsigned char> file;
    std::map<std::string, Array> arrays;

    void tensor(Message t, std::string name = {}) {
        Array a;
        bool fp32 = false;
        while (auto id = t.next()) {
            switch (id) {
            case 1:
                if (a.shape.size() >= 8) malformed();
                a.shape.push_back(t.number);
                break;
            case 2: fp32 = t.number == 1; break;
            case 8: if (name.empty()) name = t.text(); break;
            case 9: a.data = t.bytes; break;
            }
        }
        if (fp32 && !name.empty() && !arrays.emplace(name, a).second) malformed();
    }

    void constant(Message node) {
        // PyTorch exported some GRU tensors as Constant nodes instead of initializers.
        std::string output, op;
        Bytes value;
        while (auto id = node.next()) {
            if (id == 2 && output.empty() && !node.bytes.empty()) output = node.text();
            if (id == 4) op = node.text();
            if (id == 5) {
                Message attr{node.bytes};
                while (auto field = attr.next())
                    if (field == 5) value = attr.bytes;
            }
        }
        if (op == "Constant" && !value.empty()) tensor({value}, output);
    }

public:
    explicit Graph(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        const auto length = in.tellg();
        if (length <= 0 || length > 32 * 1024 * 1024)
            throw std::runtime_error("Missing or invalid model file: " + path.filename().string());
        file.resize(static_cast<size_t>(length));
        if (!in.seekg(0).read(reinterpret_cast<char*>(file.data()), length)) malformed();
        Message model{file};
        while (auto id = model.next()) {
            if (id != 7) continue; // ModelProto.graph
            Message graph{model.bytes};
            while (auto field = graph.next()) {
                if (field == 1) constant({graph.bytes});
                if (field == 5) tensor({graph.bytes});
            }
        }
    }

    Tensor get(const std::string& name, std::initializer_list<std::uint64_t> shape) const {
        const auto it = arrays.find(name);
        if (it == arrays.end() || !std::ranges::equal(it->second.shape, shape))
            throw std::runtime_error("Missing or incompatible model tensor: " + name);
        size_t count = 1;
        for (auto dim : shape) count *= static_cast<size_t>(dim);
        if (it->second.data.size() != count * sizeof(float)) malformed();
        Tensor result(count);
        std::memcpy(result.data(), it->second.data.data(), count * sizeof(float));
        for (float x : result) if (!std::isfinite(x)) malformed();
        return result;
    }

    static Tensor transpose(const Tensor& data, size_t columns) {
        const size_t rows = data.size() / columns;
        Tensor out(data.size());
        for (size_t r = 0; r < rows; ++r)
            for (size_t c = 0; c < columns; ++c)
                out[c * rows + r] = data[r * columns + c];
        return out;
    }

    Affine conv(int id, std::uint64_t out, std::uint64_t in, std::uint64_t t = 1,
                std::uint64_t f = 1) const {
        auto w = get("onnx::Conv_" + std::to_string(id), {out, in, t, f});
        if (t == 1 && f == 1 && in > 1) w = transpose(w, static_cast<size_t>(in));
        return {std::move(w), get("onnx::Conv_" + std::to_string(id + 1), {out})};
    }

    bool has(const char* name) const { return arrays.contains(name); }

    Separable sep(const std::string& base, int point, bool temporal = false) const {
        auto name = base + (temporal ? ".1.weight" : ".0.weight");
        return {get(name, {64, 1, temporal ? 2u : 1u, 3}), conv(point, 64, 64)};
    }

    Gru gru(int id, size_t width, bool df = false) const {
        auto name = [df](int i) {
            return df ? "onnx::GRU_" + std::to_string(i)
                      : "/emb_gru/Constant_" + std::to_string(i) + "_output_0";
        };
        return {transpose(get(name(id), {1, 3 * width, width}), width),
                transpose(get(name(id + 1), {1, 3 * width, width}), width),
                get(name(id + 2), {1, 6 * width})};
    }
};
} // namespace

Weights::Weights(const std::filesystem::path& directory) {
    // The two upstream exports have different PyTorch node identifiers,
    // GRU widths and temporal kernels. Validate every tensor before inference.
    size_t width;
    {
        Graph enc(directory / "enc.onnx");
        low_latency = enc.has("erb_conv1.1.weight");
        width = low_latency ? 512 : 256;
        const size_t groups = low_latency ? 16 : 32;
        const int base = low_latency ? 375 : 282;
        erb_input = enc.conv(base, 64, 1, 3, 3);
        down1 = enc.sep("erb_conv1", base + 3, low_latency);
        down2 = enc.sep("erb_conv2", base + 6, low_latency);
        middle = enc.sep("erb_conv3", base + 9, low_latency);
        complex_input = enc.get("df_conv0.1.weight", {64, 1, 3, 3});
        complex_point = enc.conv(base + 12, 64, 64);
        complex_down = enc.sep("df_conv1", base + 15, low_latency);
        complex_embed = enc.get("df_fc_emb.0.weight", {groups, 3072 / groups, 512 / groups});
        enc_in = enc.get("emb_gru.linear_in.0.weight", {16, 32, width / 16});
        encoder = enc.gru(3, width);
        enc_out = enc.get("emb_gru.linear_out.0.weight", {16, width / 16, 32});
        snr = {enc.get(low_latency ? "onnx::MatMul_450" : "onnx::MatMul_337", {512, 1}),
               enc.get("lsnr_fc.0.bias", {1})};
    }
    {
        Graph erb(directory / "erb_dec.onnx");
        const int base = low_latency ? 335 : 288;
        erb_in = erb.get("emb_gru.linear_in.0.weight", {16, 32, width / 16});
        erb1 = erb.gru(3, width);
        erb2 = erb.gru(9, width);
        erb_out = erb.get("emb_gru.linear_out.0.weight", {16, width / 16, 32});
        for (int i = 0; i < 4; ++i) skip[i] = erb.conv(base + 18 - 6 * i, 64, 1);
        decode3 = erb.sep("convt3", base + 3, low_latency);
        up2 = erb.sep("convt2", base + 9);
        up1 = erb.sep("convt1", base + 15);
        mask = erb.conv(base + 21, 1, 64, low_latency ? 2 : 1, 3);
    }
    {
        Graph df(directory / "df_dec.onnx");
        const int base = low_latency ? 358 : 291;
        df_in = df.get("df_gru.linear_in.0.weight", {8, 64, width / 8});
        df1 = df.gru(base, width, true);
        df2 = df.gru(base + 20, width, true);
        if (low_latency) df3 = df.gru(base + 40, width, true);
        df_skip = df.get("df_skip.weight", {16, 32, width / 16});
        df_out = df.get("df_out.0.weight", {16, width / 16, 60});
        coeff_time = df.get("df_convp.1.weight", {10, 32, 5, 1});
        coeff_point = df.conv(low_latency ? 335 : 268, 10, 10);
    }
}
} // namespace dfn::detail
