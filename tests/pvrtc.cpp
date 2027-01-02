// SPDX-License-Identifier: BSD-2-Clause-Patent
// PVRTC1 decoding: Morton block addressing, 2bpp/4bpp color upscaling, modulation modes, punch-through alpha, and small mips.
#include "../driver/Pvrtc.h"

#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

namespace {

#define CHECK(condition) \
    do { \
        if (!(condition)) { \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
            std::exit(1); \
        } \
    } while (0)

uint32_t packOpaqueA(uint32_t r5, uint32_t g5, uint32_t b4) { return 0x8000u | (r5 << 10) | (g5 << 5) | (b4 << 1); }
uint32_t packOpaqueB(uint32_t r5, uint32_t g5, uint32_t b5) { return 0x80000000u | (r5 << 26) | (g5 << 21) | (b5 << 16); }
uint32_t packTranslucentA(uint32_t a3, uint32_t r4, uint32_t g4, uint32_t b3) { return (a3 << 12) | (r4 << 8) | (g4 << 4) | (b3 << 1); }
uint32_t packTranslucentB(uint32_t a3, uint32_t r4, uint32_t g4, uint32_t b4) { return (a3 << 28) | (r4 << 24) | (g4 << 20) | (b4 << 16); }

void putBlock(std::vector<uint8_t> &bytes, uint32_t bx, uint32_t by, uint32_t cx, uint32_t cy, uint32_t mod, uint32_t colors) {
    const uint32_t index = pvrtc::twiddle(bx, by, cx, cy);
    const pvrtc::Block block = {mod, colors};
    std::memcpy(bytes.data() + size_t(index) * 8u, &block, sizeof block);
}

uint8_t chan(uint32_t rgba, int c) { return uint8_t((rgba >> (8 * c)) & 0xffu); }

void testSizesAndTwiddle() {
    CHECK(pvrtc::encodedBytes(1, 1, false) == 32 && pvrtc::encodedBytes(4, 4, false) == 32 && pvrtc::encodedBytes(8, 8, false) == 32);
    CHECK(pvrtc::encodedBytes(16, 16, false) == 128 && pvrtc::encodedBytes(16, 8, true) == 32 && pvrtc::encodedBytes(32, 16, true) == 128);
    CHECK(pvrtc::twiddle(0, 0, 2, 2) == 0 && pvrtc::twiddle(0, 1, 2, 2) == 1 && pvrtc::twiddle(1, 0, 2, 2) == 2 && pvrtc::twiddle(1, 1, 2, 2) == 3);
    for (auto [cx, cy] : {std::pair(2u, 2u), {4u, 4u}, {4u, 2u}, {2u, 4u}, {8u, 4u}, {4u, 8u}}) {
        std::set<uint32_t> seen;
        for (uint32_t y = 0; y < cy; y++)
            for (uint32_t x = 0; x < cx; x++) {
                const uint32_t idx = pvrtc::twiddle(x, y, cx, cy);
                CHECK(idx < cx * cy && seen.insert(idx).second);
            }
    }
}

void test4bppModesAndAlpha() {
    // 8x8 (2x2 blocks): identical opaque endpoints across all 4 blocks -> exact 554/555 expansion and {0, 3, 5, 8} modulation.
    std::vector<uint8_t> data(pvrtc::encodedBytes(8, 8, false));
    const uint32_t colors = packOpaqueA(31, 0, 0) | packOpaqueB(0, 31, 31);  // A=(255,0,0,255), B=(0,255,255,255)
    const uint32_t mod = 0u | (1u << 2) | (2u << 4) | (3u << 6);             // row 0: weights 0, 3, 5, 8
    for (uint32_t by = 0; by < 2; by++)
        for (uint32_t bx = 0; bx < 2; bx++) putBlock(data, bx, by, 2, 2, mod, colors);
    std::vector<uint32_t> out(64);
    pvrtc::decode(data.data(), 8, 8, false, true, out.data());
    CHECK(chan(out[0], 0) == 255 && chan(out[0], 1) == 0 && chan(out[0], 2) == 0 && chan(out[0], 3) == 255);
    CHECK(chan(out[1], 0) == ((255 * 5) >> 3) && chan(out[1], 1) == ((255 * 3) >> 3) && chan(out[1], 3) == 255);
    CHECK(chan(out[2], 0) == ((255 * 3) >> 3) && chan(out[2], 1) == ((255 * 5) >> 3) && chan(out[2], 3) == 255);
    CHECK(chan(out[3], 0) == 0 && chan(out[3], 1) == 255 && chan(out[3], 2) == 255 && chan(out[3], 3) == 255);

    // Mode 1 punch-through alpha: code 2 sets alpha=0 for RGBA, but stays 255 for RGB formats.
    const uint32_t punchColors = packTranslucentA(4, 15, 0, 0) | packTranslucentB(6, 0, 15, 15) | 1u;
    for (uint32_t by = 0; by < 2; by++)
        for (uint32_t bx = 0; bx < 2; bx++) putBlock(data, bx, by, 2, 2, mod, punchColors);
    pvrtc::decode(data.data(), 8, 8, false, true, out.data());
    // Translucent alpha: a3=4 -> a4=8 -> a8=136; a3=6 -> a4=12 -> a8=204.
    CHECK(chan(out[0], 3) == 136 && chan(out[1], 3) == ((136 * 4 + 204 * 4) >> 3) && chan(out[2], 3) == 0 && chan(out[3], 3) == 204);
    pvrtc::decode(data.data(), 8, 8, false, false, out.data());
    for (uint32_t i = 0; i < 4; i++) CHECK(chan(out[i], 3) == 255);
}

void testBilinearWrap() {
    // 8x8 4bpp: block (0,0) has Color A = red (31,0,0), all other blocks have Color A = black (0,0,0), weight = 0 everywhere.
    std::vector<uint8_t> data(pvrtc::encodedBytes(8, 8, false));
    for (uint32_t by = 0; by < 2; by++)
        for (uint32_t bx = 0; bx < 2; bx++)
            putBlock(data, bx, by, 2, 2, 0u, packOpaqueA(bx == 0 && by == 0 ? 31 : 0, 0, 0) | packOpaqueB(0, 0, 0));
    std::vector<uint32_t> out(64);
    pvrtc::decode(data.data(), 8, 8, false, true, out.data());
    // Center of block (0,0) is pixel (2,2): full red 255. Center of block (1,1) is pixel (6,6): 0.
    // Corner pixel (0,0) sits halfway between all 4 blocks: sum = 31 * 4 = 124 -> (124>>1)+(124>>6) = 62+1 = 63.
    CHECK(chan(out[2 * 8 + 2], 0) == 255 && chan(out[6 * 8 + 6], 0) == 0 && chan(out[0], 0) == 63);
}

void test2bppModulationModes() {
    // 16x8 (2x2 blocks of 8x4): Color A = (0,0,0,255), Color B = (255,255,255,255).
    const uint32_t baseColors = packOpaqueA(0, 0, 0) | packOpaqueB(31, 31, 31);
    std::vector<uint8_t> data(pvrtc::encodedBytes(16, 8, true));
    std::vector<uint32_t> out(16 * 8);

    // Mode 0 (1-bit per pixel): bit 0 -> pixel (0,0)=255, bit 1 -> pixel (1,0)=0, bit 8 -> pixel (0,1)=255.
    const uint32_t mod0 = (1u << 0) | (1u << 8);
    for (uint32_t by = 0; by < 2; by++)
        for (uint32_t bx = 0; bx < 2; bx++) putBlock(data, bx, by, 2, 2, mod0, baseColors);
    pvrtc::decode(data.data(), 16, 8, true, true, out.data());
    CHECK(chan(out[0], 0) == 255 && chan(out[1], 0) == 0 && chan(out[16], 0) == 255 && chan(out[17], 0) == 0);

    // Mode 1 HV (bit 0 = 0): (0,0) gets bit1=1 -> weight 8; (2,0) gets bits [3:2]=0 -> weight 0;
    // (1,1) gets bits [9:8]=3 -> weight 8; (1,3) gets bits [25:24]=0 -> weight 0.
    // Odd pixel (1,0) averages left=(0,0):8, right=(2,0):0, up=(1,7):0, down=(1,1):8 -> (8+0+0+8+2)>>2 = 4 -> 127.
    const uint32_t modHV = (1u << 1) | (3u << 8);
    for (uint32_t by = 0; by < 2; by++)
        for (uint32_t bx = 0; bx < 2; bx++) putBlock(data, bx, by, 2, 2, modHV, baseColors | 1u);
    pvrtc::decode(data.data(), 16, 8, true, true, out.data());
    CHECK(chan(out[0], 0) == 255 && chan(out[2], 0) == 0 && chan(out[1], 0) == ((255 * 4) >> 3));

    // Mode 1 H-only (bit 0 = 1, bit 20 = 0): (0,0) bit1=1 -> 8, (2,0) bits[3:2]=0 -> 0 -> odd (1,0) = (8+0+1)>>1 = 4.
    // (4,2) bit21=1 -> 8, (6,2) bits[23:22]=0 -> 0 -> odd (5,2) = (8+0+1)>>1 = 4.
    const uint32_t modH = 1u | (1u << 1) | (1u << 21);
    for (uint32_t by = 0; by < 2; by++)
        for (uint32_t bx = 0; bx < 2; bx++) putBlock(data, bx, by, 2, 2, modH, baseColors | 1u);
    pvrtc::decode(data.data(), 16, 8, true, true, out.data());
    CHECK(chan(out[0], 0) == 255 && chan(out[1], 0) == ((255 * 4) >> 3));
    CHECK(chan(out[2 * 16 + 4], 0) == 255 && chan(out[2 * 16 + 5], 0) == ((255 * 4) >> 3));

    // Mode 1 V-only (bit 0 = 1, bit 20 = 1): (1,1) bits[9:8]=3 -> 8, (1,3) bits[25:24]=0 -> 0 -> odd (1,2) = (8+0+1)>>1 = 4,
    // while horizontal neighbors (0,2)=0 and (2,2)=0 do not affect (1,2).
    const uint32_t modV = 1u | (1u << 20) | (3u << 8);
    for (uint32_t by = 0; by < 2; by++)
        for (uint32_t bx = 0; bx < 2; bx++) putBlock(data, bx, by, 2, 2, modV, baseColors | 1u);
    pvrtc::decode(data.data(), 16, 8, true, true, out.data());
    CHECK(chan(out[2 * 16 + 1], 0) == ((255 * 4) >> 3) && chan(out[2 * 16 + 0], 0) == 0);
}

void testSmallMips() {
    // 1x1, 2x2, 4x4 mips still read a 32-byte 2x2 block grid cleanly without out-of-bounds accesses.
    std::vector<uint8_t> data(32);
    const uint32_t colors = packOpaqueA(0, 31, 0) | packOpaqueB(0, 31, 0);
    for (uint32_t by = 0; by < 2; by++)
        for (uint32_t bx = 0; bx < 2; bx++) putBlock(data, bx, by, 2, 2, 0u, colors);
    for (bool is2bpp : {false, true})
        for (uint32_t side : {1u, 2u, 4u}) {
            std::vector<uint32_t> out(side * side);
            pvrtc::decode(data.data(), side, side, is2bpp, true, out.data());
            for (uint32_t px : out) CHECK(chan(px, 0) == 0 && chan(px, 1) == 255 && chan(px, 2) == 0 && chan(px, 3) == 255);
        }
}

}  // namespace

int main() {
    testSizesAndTwiddle();
    test4bppModesAndAlpha();
    testBilinearWrap();
    test2bppModulationModes();
    testSmallMips();
    puts("pvrtc: ok");
}
