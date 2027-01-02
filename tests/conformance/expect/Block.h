// SPDX-License-Identifier: BSD-2-Clause-Patent
// Decoders of 4x4 compressed blocks, from the Khronos Data Format Specification 1.3, chapters 18 to 23. Of the formats with many
// block modes each has one: BC7 mode 6, BC6H mode 11 (one region, 10-bit endpoints), ETC2 individual mode, ASTC void extent.
#pragma once
#include "Format.h"
#include <algorithm>
#include <vector>

namespace expect {

using Block = std::array<Texel, 16>;                       // row by row from the top left

inline uint64_t littleEndian(const uint8_t *bytes, int count) {
    uint64_t value = 0;
    while (count--) value = value << 8 | bytes[count];
    return value;
}
inline uint64_t bigEndian(const uint8_t *bytes) {
    uint64_t value = 0;
    for (int i = 0; i < 8; i++) value = value << 8 | bytes[i];
    return value;
}
// Consecutive bit fields, the least significant bit first.
struct BitReader {
    const uint8_t *bytes;
    int position;
    uint32_t next(int bits) {
        uint32_t value = 0;
        for (int i = 0; i < bits; i++, position++) value |= uint32_t(bytes[position / 8] >> position % 8 & 1) << i;
        return value;
    }
};

inline Texel color565(uint32_t bits) { return {(bits >> 11) / 31., (bits >> 5 & 63) / 63., (bits & 31) / 31., 1}; }
inline Texel mix(const Texel &a, const Texel &b, double weight) {
    Texel result;
    for (int i = 0; i < 4; i++) result[i] = a[i] + (b[i] - a[i]) * weight;
    return result;
}

// BC1, or the colour half of BC2 and BC3, which has no transparent mode.
inline Block decodeBC1(const uint8_t *bytes, bool transparent = true) {
    uint32_t first = uint32_t(littleEndian(bytes, 2)), second = uint32_t(littleEndian(bytes + 2, 2));
    Texel a = color565(first), b = color565(second);
    Texel palette[4] = {a, b, mix(a, b, 1 / 3.), mix(a, b, 2 / 3.)};
    if (transparent && first <= second) palette[2] = mix(a, b, 0.5), palette[3] = {0, 0, 0, 0};
    Block block;
    for (int i = 0; i < 16; i++) block[i] = palette[bytes[4 + i / 4] >> i % 4 * 2 & 3];
    return block;
}

// One channel of BC4 and BC5, or the alpha of BC3.
inline std::array<double, 16> decodeBC4(const uint8_t *bytes, bool isSigned = false) {
    double a = isSigned ? std::max(int8_t(bytes[0]) / 127., -1.) : bytes[0] / 255.;
    double b = isSigned ? std::max(int8_t(bytes[1]) / 127., -1.) : bytes[1] / 255.;
    double palette[8] = {a, b};
    int steps = a > b ? 7 : 5;
    for (int i = 1; i < steps; i++) palette[i + 1] = a + (b - a) * i / steps;
    if (steps == 5) palette[6] = isSigned ? -1 : 0, palette[7] = 1;
    std::array<double, 16> values;
    uint64_t indices = littleEndian(bytes + 2, 6);
    for (int i = 0; i < 16; i++) values[i] = palette[indices >> 3 * i & 7];
    return values;
}

inline Block decodeBC2(const uint8_t *bytes) {
    Block block = decodeBC1(bytes + 8, false);
    for (int i = 0; i < 16; i++) block[i][3] = (bytes[i / 2] >> i % 2 * 4 & 15) / 15.;
    return block;
}

inline Block decodeBC3(const uint8_t *bytes) {
    Block block = decodeBC1(bytes + 8, false);
    std::array<double, 16> alpha = decodeBC4(bytes);
    for (int i = 0; i < 16; i++) block[i][3] = alpha[i];
    return block;
}

inline int interpolated(int a, int b, int index) {         // BC6H and BC7 with four index bits
    constexpr int weights[16] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};
    return (a * (64 - weights[index]) + b * weights[index] + 32) >> 6;
}

inline Block decodeBC7Mode6(const uint8_t *bytes) {
    BitReader reader{bytes, 7};
    int ends[4][2];
    for (auto &channel : ends)
        for (int &end : channel) end = int(reader.next(7)) << 1;
    for (int end = 0; end < 2; end++) {
        int shared = int(reader.next(1));
        for (auto &channel : ends) channel[end] |= shared;
    }
    Block block;
    for (int i = 0; i < 16; i++) {
        int index = int(reader.next(i ? 4 : 3));
        for (int c = 0; c < 4; c++) block[i][c] = interpolated(ends[c][0], ends[c][1], index) / 255.;
    }
    return block;
}

inline int widenBC6H(int value, bool isSigned) {
    if (!isSigned) return value == 0 ? 0 : value == 1023 ? 0xffff : ((value << 16) + 0x8000) >> 10;
    int magnitude = value & 512 ? 1024 - value : value;
    int wide = magnitude == 0 ? 0 : magnitude >= 511 ? 0x7fff : ((magnitude << 15) + 0x4000) >> 9;
    return value & 512 ? -wide : wide;
}

inline Block decodeBC6HMode11(const uint8_t *bytes, bool isSigned) {
    BitReader reader{bytes, 5};
    int ends[2][3];
    for (auto &end : ends)
        for (int &channel : end) channel = widenBC6H(int(reader.next(10)), isSigned);
    Block block;
    for (int i = 0; i < 16; i++) {
        int index = int(reader.next(i ? 4 : 3));
        for (int c = 0; c < 3; c++) {
            int value = interpolated(ends[0][c], ends[1][c], index);
            uint32_t half = !isSigned ? uint32_t(value * 31) >> 6
                          : value < 0 ? 0x8000u | uint32_t(-value * 31) >> 5 : uint32_t(value * 31) >> 5;
            block[i][c] = floatFromBits(half, 16);
        }
        block[i][3] = 1;
    }
    return block;
}

inline Block decodeETC2Individual(const uint8_t *bytes) {
    constexpr int modifiers[8][2] = {{2, 8}, {5, 17}, {9, 29}, {13, 42}, {18, 60}, {24, 80}, {33, 106}, {47, 183}};
    uint64_t word = bigEndian(bytes);
    bool stacked = word >> 32 & 1;
    Block block;
    for (int i = 0; i < 16; i++) {                         // the indices run down the columns
        int x = i / 4, y = i % 4, half = (stacked ? y : x) / 2;
        int modifier = modifiers[word >> (half ? 34 : 37) & 7][word >> i & 1];
        if (word >> (16 + i) & 1) modifier = -modifier;
        Texel &texel = block[y * 4 + x];
        for (int c = 0; c < 3; c++) {
            int base = int(word >> (60 - 8 * c - 4 * half) & 15) * 17;
            texel[c] = std::clamp(base + modifier, 0, 255) / 255.;
        }
        texel[3] = 1;
    }
    return block;
}

// EAC: eight bits for the alpha of ETC2, eleven for R11 and RG11.
inline std::array<double, 16> decodeEAC(const uint8_t *bytes, bool elevenBits) {
    constexpr int modifiers[16][4] = {{3, 6, 9, 15}, {3, 7, 10, 13}, {2, 5, 8, 13}, {2, 4, 6, 13}, {3, 6, 8, 12}, {3, 7, 9, 11},
                                      {4, 7, 8, 11}, {3, 5, 8, 11}, {2, 6, 8, 10}, {2, 5, 8, 10}, {2, 4, 8, 10}, {2, 5, 7, 10},
                                      {3, 4, 7, 10}, {1, 2, 3, 10}, {4, 6, 8, 9}, {3, 5, 7, 9}};
    uint64_t word = bigEndian(bytes);
    int base = int(word >> 56), multiplier = int(word >> 52 & 15);
    std::array<double, 16> values;
    for (int i = 0; i < 16; i++) {
        int index = int(word >> (45 - 3 * i) & 7), modifier = modifiers[word >> 48 & 15][index & 3];
        modifier = index & 4 ? modifier - 1 : -modifier;
        double value = elevenBits ? std::clamp(base * 8 + 4 + modifier * (multiplier ? multiplier * 8 : 1), 0, 2047) / 2047.
                                  : std::clamp(base + modifier * multiplier, 0, 255) / 255.;
        values[size_t(i % 4 * 4 + i / 4)] = value;
    }
    return values;
}

// An ASTC block of one colour, whatever its footprint.
inline std::array<uint8_t, 16> astcVoidExtent(const std::array<uint8_t, 4> &color) {
    std::array<uint8_t, 16> bytes{0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
    for (size_t i = 0; i < 4; i++) bytes[8 + 2 * i] = bytes[9 + 2 * i] = color[i];
    return bytes;
}

// Bit 9 says that the colour is four half floats. HALVES are their bits.
inline std::array<uint8_t, 16> astcVoidExtentHdr(const std::array<uint16_t, 4> &halves) {
    std::array<uint8_t, 16> bytes{0xfc, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
    for (size_t i = 0; i < 4; i++) bytes[8 + 2 * i] = uint8_t(halves[i]), bytes[9 + 2 * i] = uint8_t(halves[i] >> 8);
    return bytes;
}

// PVRTC1 (2bpp and 4bpp, RGB and RGBA), from the Khronos Data Format Specification 1.3, chapter 22.
inline uint32_t pvrtcTwiddle(uint32_t x, uint32_t y, uint32_t width, uint32_t height) {
    uint32_t limit = std::min(width, height), extra = width < height ? y : x, out = 0, shift = 0;
    for (uint32_t bit = 1; bit < limit; bit <<= 1, shift++) {
        if (y & bit) out |= 1u << (2 * shift);
        if (x & bit) out |= 1u << (2 * shift + 1);
    }
    return out | ((extra >> shift) << (2 * shift));
}

inline std::vector<Texel> decodePVRTC(const uint8_t *bytes, uint32_t width, uint32_t height, bool is2bpp, bool hasAlpha, bool srgb = false) {
    const uint32_t bw = is2bpp ? 8u : 4u, cx = std::max((width + bw - 1u) / bw, 2u), cy = std::max((height + 3u) / 4u, 2u);
    const uint32_t gridW = cx * bw, gridH = cy * 4u;
    const auto wordAt = [&](uint32_t bx, uint32_t by) {
        const uint8_t *at = bytes + size_t(pvrtcTwiddle(bx, by, cx, cy)) * 8u;
        return std::pair(uint32_t(littleEndian(at, 4)), uint32_t(littleEndian(at + 4, 4)));
    };
    const auto colorA = [](uint32_t c) -> std::array<uint32_t, 4> {
        if (c & 0x8000u) {
            uint32_t b4 = c >> 1 & 15;
            return {c >> 10 & 31, c >> 5 & 31, b4 << 1 | b4 >> 3, 15};
        }
        uint32_t r4 = c >> 8 & 15, g4 = c >> 4 & 15, b3 = c >> 1 & 7;
        return {r4 << 1 | r4 >> 3, g4 << 1 | g4 >> 3, b3 << 2 | b3 >> 1, c >> 11 & 14};
    };
    const auto colorB = [](uint32_t c) -> std::array<uint32_t, 4> {
        if (c & 0x80000000u) return {c >> 26 & 31, c >> 21 & 31, c >> 16 & 31, 15};
        uint32_t r4 = c >> 24 & 15, g4 = c >> 20 & 15, b4 = c >> 16 & 15;
        return {r4 << 1 | r4 >> 3, g4 << 1 | g4 >> 3, b4 << 1 | b4 >> 3, c >> 27 & 14};
    };
    const auto direct2bpp = [&](uint32_t x, uint32_t y) -> uint32_t {
        uint32_t wx = x % gridW, wy = y % gridH, lx = wx & 7, ly = wy & 3;
        auto [mod, col] = wordAt(wx / 8, wy / 4);
        if (!(col & 1u)) return (mod >> (ly * 8 + lx) & 1u) ? 8u : 0u;
        if (lx == 0 && ly == 0) return (mod & 2u) ? 8u : 0u;
        if (lx == 4 && ly == 2 && (mod & 1u)) return (mod & (1u << 21)) ? 8u : 0u;
        constexpr uint32_t weights[4] = {0, 3, 5, 8};
        return weights[mod >> (ly * 8 + (lx & ~1u)) & 3u];
    };
    std::vector<Texel> out(size_t(width) * height);
    for (uint32_t y = 0; y < height; y++)
        for (uint32_t x = 0; x < width; x++) {
            uint32_t sx = x + gridW - bw / 2, sy = y + gridH - 2;
            uint32_t px = (sx / bw) % cx, qx = (px + 1) % cx, py = (sy / 4) % cy, qy = (py + 1) % cy;
            uint32_t u = sx % bw, v = sy % 4;
            uint32_t w00 = (bw - u) * (4 - v), w10 = u * (4 - v), w01 = (bw - u) * v, w11 = u * v;
            uint32_t cp = wordAt(px, py).second, cq = wordAt(qx, py).second, cr = wordAt(px, qy).second, cs = wordAt(qx, qy).second;
            auto upscale = [&](auto extract) {
                auto a = extract(cp), b = extract(cq), c = extract(cr), d = extract(cs);
                std::array<uint32_t, 4> res;
                for (int i = 0; i < 4; i++) {
                    uint32_t sum = a[i] * w00 + b[i] * w10 + c[i] * w01 + d[i] * w11;
                    if (is2bpp) sum >>= 1;
                    res[i] = i < 3 ? (sum >> 1) + (sum >> 6) : sum + (sum >> 4);
                }
                return res;
            };
            auto a = upscale(colorA), b = upscale(colorB);
            auto [mod, col] = wordAt(x / bw, y / 4);
            uint32_t lx = x % bw, ly = y % 4, weight = 0;
            bool punchthrough = false;
            if (!is2bpp) {
                uint32_t code = mod >> (2 * (ly * 4 + lx)) & 3u;
                if (col & 1u) weight = code == 0 ? 0 : code == 3 ? 8 : 4, punchthrough = code == 2;
                else weight = code == 0 ? 0 : code == 1 ? 3 : code == 2 ? 5 : 8;
            } else if (!(col & 1u) || ((lx ^ ly) & 1u) == 0) {
                weight = direct2bpp(x, y);
            } else if (!(mod & 1u)) {
                weight = (direct2bpp(x + gridW - 1, y) + direct2bpp(x + 1, y) + direct2bpp(x, y + gridH - 1) + direct2bpp(x, y + 1) + 2) >> 2;
            } else if (!(mod & (1u << 20))) {
                weight = (direct2bpp(x + gridW - 1, y) + direct2bpp(x + 1, y) + 1) >> 1;
            } else {
                weight = (direct2bpp(x, y + gridH - 1) + direct2bpp(x, y + 1) + 1) >> 1;
            }
            Texel &texel = out[size_t(y) * width + x];
            for (int i = 0; i < 3; i++) {
                double value = ((a[i] * (8 - weight) + b[i] * weight) >> 3) / 255.;
                texel[i] = srgb ? linearFromSrgb(value) : value;
            }
            texel[3] = !hasAlpha ? 1. : punchthrough ? 0. : ((a[3] * (8 - weight) + b[3] * weight) >> 3) / 255.;
        }
    return out;
}

}  // namespace expect
