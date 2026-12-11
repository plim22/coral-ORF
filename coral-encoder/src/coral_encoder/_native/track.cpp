// Whole-molecule thinning uses a class-specific stream, so a molecule receives
// the same draw wherever it appears in overlapping transcript tiles.
#include <Python.h>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

struct Generator {
    using result_type = uint64_t;
    uint64_t state;

    static constexpr uint64_t min() { return 0; }
    static constexpr uint64_t max() { return UINT64_MAX; }

    uint64_t operator()() {
        auto x = (state += 0x9e3779b97f4a7c15ULL);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }
};

extern "C" int project_tile(
    const uint32_t* rows, int count, const double* kernels, int shapes, int width,
    const uint8_t* mask, int length, int left, int size, double fraction,
    uint64_t seed, double* raw, double* visible
) {
    std::vector<std::vector<std::pair<int, double>>> weights(shapes);
    for (int shape = 0; shape < shapes; ++shape) {
        for (int offset = 0; offset < width; ++offset) {
            double weight = kernels[static_cast<size_t>(shape) * width + offset];
            if (weight > 0) weights[shape].emplace_back(offset, weight);
        }
    }

    for (int r = 0; r < count; ++r) {
        const auto* row = rows + static_cast<size_t>(r) * 6;
        if (row[1] >= static_cast<uint32_t>(length) ||
            row[2] >= static_cast<uint32_t>(shapes) || row[3] > INT32_MAX) return 1;
        const int start = row[1], copies = row[3];
        const auto& support = weights[row[2]];
        if (row[4] == 0 || support.empty()) return 1;

        bool hidden = false;
        for (auto [offset, weight] : support) {
            if (offset >= length - start) return 2;
            const int pos = start + offset;
            hidden |= mask[pos] != 0;
            const int64_t local = int64_t(pos) - left;
            if (local >= 0 && local < size) raw[local] += copies * weight;
        }
        if (hidden || fraction == 0) continue;

        Generator generator{seed ^ (uint64_t(row[5]) * 0xd1342543de82ef95ULL)};
        const int retained = fraction == 1 ? copies :
            std::binomial_distribution<int>(copies, fraction)(generator);
        for (auto [offset, weight] : support) {
            const int64_t local = int64_t(start) + offset - left;
            if (local >= 0 && local < size) visible[local] += retained * weight;
        }
    }
    return 0;
}

// ctypes calls project_tile. The extension module locates the compiled library
// inside the installed wheel.
static PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_track", "Native molecule projection", -1, nullptr
};
PyMODINIT_FUNC PyInit__track() { return PyModule_Create(&module); }
