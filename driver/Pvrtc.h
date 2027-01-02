// SPDX-License-Identifier: BSD-2-Clause-Patent
// PVRTC1 (2bpp and 4bpp, RGB and RGBA) decoding, from the Khronos Data Format Specification 1.3, chapter 22.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace pvrtc {

inline uint32_t blocksX(uint32_t width, bool is2bpp) {
    const uint32_t blockWidth = is2bpp ? 8u : 4u;
    return std::max((width + blockWidth - 1u) / blockWidth, 2u);
}

inline uint32_t blocksY(uint32_t height) { return std::max((height + 3u) / 4u, 2u); }

inline size_t encodedBytes(uint32_t width, uint32_t height, bool is2bpp) {
    return size_t(blocksX(width, is2bpp)) * blocksY(height) * 8u;
}

// Morton (Z-order) index of block (x, y) in a power-of-two width x height block grid: y in even bits, x in odd bits.
inline uint32_t twiddle(uint32_t x, uint32_t y, uint32_t width, uint32_t height) {
    const uint32_t minDim = std::min(width, height);
    const uint32_t maxCoord = width < height ? y : x;
    uint32_t index = 0, src = 1, dst = 1, shift = 0;
    while (src < minDim) {
        if (y & src) index |= dst;
        if (x & src) index |= dst << 1;
        src <<= 1;
        dst <<= 2;
        shift++;
    }
    return index | ((maxCoord >> shift) << (shift * 2));
}

struct Block {
    uint32_t modulation, colors;
};

inline Block loadBlock(const uint8_t *source, uint32_t bx, uint32_t by, uint32_t countX, uint32_t countY) {
    const uint32_t index = twiddle(bx, by, countX, countY);
    Block block;
    std::memcpy(&block, source + size_t(index) * 8u, sizeof block);
    return block;
}

// Unpacks Color A (bits 1..15) or Color B (bits 16..31) to 5-5-5-4 (R, G, B in 0..31, A in 0..15).
inline std::array<uint32_t, 4> colorA(uint32_t colors) {
    if (colors & 0x8000u) {
        const uint32_t b4 = (colors >> 1) & 0xfu;
        return {(colors >> 10) & 0x1fu, (colors >> 5) & 0x1fu, (b4 << 1) | (b4 >> 3), 0xfu};
    }
    const uint32_t r4 = (colors >> 8) & 0xfu, g4 = (colors >> 4) & 0xfu, b3 = (colors >> 1) & 0x7u;
    return {(r4 << 1) | (r4 >> 3), (g4 << 1) | (g4 >> 3), (b3 << 2) | (b3 >> 1), (colors >> 11) & 0xeu};
}

inline std::array<uint32_t, 4> colorB(uint32_t colors) {
    if (colors & 0x80000000u) {
        return {(colors >> 26) & 0x1fu, (colors >> 21) & 0x1fu, (colors >> 16) & 0x1fu, 0xfu};
    }
    const uint32_t r4 = (colors >> 24) & 0xfu, g4 = (colors >> 20) & 0xfu, b4 = (colors >> 16) & 0xfu;
    return {(r4 << 1) | (r4 >> 3), (g4 << 1) | (g4 >> 3), (b4 << 1) | (b4 >> 3), (colors >> 27) & 0xeu};
}

inline uint32_t directWeight2bpp(const Block &block, uint32_t lx, uint32_t ly) {
    if (!(block.colors & 1u)) return ((block.modulation >> (ly * 8u + lx)) & 1u) ? 8u : 0u;
    if (lx == 0 && ly == 0) return (block.modulation & 2u) ? 8u : 0u;
    if (lx == 4 && ly == 2 && (block.modulation & 1u)) return (block.modulation & (1u << 21)) ? 8u : 0u;
    static constexpr uint32_t weights[4] = {0, 3, 5, 8};
    return weights[(block.modulation >> (ly * 8u + (lx & ~1u))) & 3u];
}

inline uint32_t directWeight2bpp(const uint8_t *source, uint32_t x, uint32_t y, uint32_t countX, uint32_t countY) {
    const uint32_t wx = x & (countX * 8u - 1u), wy = y & (countY * 4u - 1u);
    return directWeight2bpp(loadBlock(source, wx >> 3, wy >> 2, countX, countY), wx & 7u, wy & 3u);
}

inline uint32_t decodeTexel(const uint8_t *source, uint32_t x, uint32_t y, uint32_t countX, uint32_t countY, bool is2bpp, bool hasAlpha) {
    const uint32_t bw = is2bpp ? 8u : 4u, shiftX = is2bpp ? 3u : 2u;
    const uint32_t gridW = countX << shiftX, gridH = countY << 2;
    const uint32_t sx = x + gridW - (bw >> 1), sy = y + gridH - 2u;
    const uint32_t px = (sx >> shiftX) & (countX - 1u), qx = (px + 1u) & (countX - 1u);
    const uint32_t py = (sy >> 2) & (countY - 1u), qy = (py + 1u) & (countY - 1u);
    const uint32_t u = sx & (bw - 1u), v = sy & 3u;
    const uint32_t w00 = (bw - u) * (4u - v), w10 = u * (4u - v), w01 = (bw - u) * v, w11 = u * v;

    const Block p = loadBlock(source, px, py, countX, countY);
    const Block q = loadBlock(source, qx, py, countX, countY);
    const Block r = loadBlock(source, px, qy, countX, countY);
    const Block s = loadBlock(source, qx, qy, countX, countY);

    const auto upscale = [&](auto extract) {
        const auto cp = extract(p.colors), cq = extract(q.colors), cr = extract(r.colors), cs = extract(s.colors);
        std::array<uint32_t, 4> out;
        for (int c = 0; c < 4; c++) {
            uint32_t sum = cp[c] * w00 + cq[c] * w10 + cr[c] * w01 + cs[c] * w11;
            if (is2bpp) sum >>= 1;
            out[c] = c < 3 ? (sum >> 1) + (sum >> 6) : sum + (sum >> 4);
        }
        return out;
    };
    const auto a = upscale(colorA), b = upscale(colorB);

    const Block own = loadBlock(source, x >> shiftX, y >> 2, countX, countY);
    const uint32_t lx = x & (bw - 1u), ly = y & 3u;
    uint32_t weight = 0;
    bool punchthrough = false;
    if (!is2bpp) {
        const uint32_t code = (own.modulation >> (2u * (ly * 4u + lx))) & 3u;
        if (own.colors & 1u) {
            static constexpr uint32_t weights[4] = {0, 4, 4, 8};
            weight = weights[code];
            punchthrough = code == 2u;
        } else {
            static constexpr uint32_t weights[4] = {0, 3, 5, 8};
            weight = weights[code];
        }
    } else if (!(own.colors & 1u) || (((lx ^ ly) & 1u) == 0u)) {
        weight = directWeight2bpp(own, lx, ly);
    } else {
        const uint32_t xm = x + gridW - 1u, xp = x + 1u;
        const uint32_t ym = y + gridH - 1u, yp = y + 1u;
        if (!(own.modulation & 1u)) {
            const uint32_t left = directWeight2bpp(source, xm, y, countX, countY);
            const uint32_t right = directWeight2bpp(source, xp, y, countX, countY);
            const uint32_t up = directWeight2bpp(source, x, ym, countX, countY);
            const uint32_t down = directWeight2bpp(source, x, yp, countX, countY);
            weight = (left + right + up + down + 2u) >> 2;
        } else if (!(own.modulation & (1u << 20))) {
            const uint32_t left = directWeight2bpp(source, xm, y, countX, countY);
            const uint32_t right = directWeight2bpp(source, xp, y, countX, countY);
            weight = (left + right + 1u) >> 1;
        } else {
            const uint32_t up = directWeight2bpp(source, x, ym, countX, countY);
            const uint32_t down = directWeight2bpp(source, x, yp, countX, countY);
            weight = (up + down + 1u) >> 1;
        }
    }

    const uint32_t red = (a[0] * (8u - weight) + b[0] * weight) >> 3;
    const uint32_t green = (a[1] * (8u - weight) + b[1] * weight) >> 3;
    const uint32_t blue = (a[2] * (8u - weight) + b[2] * weight) >> 3;
    const uint32_t alpha = !hasAlpha ? 255u : punchthrough ? 0u : (a[3] * (8u - weight) + b[3] * weight) >> 3;
    return red | (green << 8) | (blue << 16) | (alpha << 24);
}

inline void decode(const uint8_t *source, uint32_t width, uint32_t height, bool is2bpp, bool hasAlpha, uint32_t *destination) {
    const uint32_t cx = blocksX(width, is2bpp), cy = blocksY(height);
    for (uint32_t y = 0; y < height; y++)
        for (uint32_t x = 0; x < width; x++)
            destination[size_t(y) * width + x] = decodeTexel(source, x, y, cx, cy, is2bpp, hasAlpha);
}

}  // namespace pvrtc
