// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "../Gpu.h"
#include "../expect/Block.h"

using expect::Block;

namespace {

struct BlockFormat {
    MTLPixelFormat metal;
    const char *name;
    NSUInteger bytes;
    double tolerance;
    void (*prepare)(uint8_t *);                            // from random bits to a block mode the decoder knows
    Block (*decode)(const uint8_t *);
};

void asIs(uint8_t *) {}
// The endpoint -128 means -127, and whether it is smaller than -127 is moot.
template <int channels> void withoutMinus128(uint8_t *bytes) {
    for (int i = 0; i < channels * 8; i += 8)
        for (int end : {0, 1})
            if (bytes[i + end] == 0x80) bytes[i + end] = 0x81;
}

template <bool isSigned, bool two> Block channels(const uint8_t *bytes) {
    std::array<double, 16> red = expect::decodeBC4(bytes, isSigned), green{};
    if (two) green = expect::decodeBC4(bytes + 8, isSigned);
    Block block;
    for (size_t i = 0; i < 16; i++) block[i] = {red[i], green[i], 0, 1};
    return block;
}
template <bool two> Block eacChannels(const uint8_t *bytes) {
    std::array<double, 16> red = expect::decodeEAC(bytes, true), green{};
    if (two) green = expect::decodeEAC(bytes + 8, true);
    Block block;
    for (size_t i = 0; i < 16; i++) block[i] = {red[i], green[i], 0, 1};
    return block;
}

const BlockFormat bcFormats[] = {
    {MTLPixelFormatBC1_RGBA, "BC1", 8, 0.009, asIs, [](const uint8_t *b) { return expect::decodeBC1(b); }},
    {MTLPixelFormatBC2_RGBA, "BC2", 16, 0.009, asIs, expect::decodeBC2},
    {MTLPixelFormatBC3_RGBA, "BC3", 16, 0.009, asIs, expect::decodeBC3},
    {MTLPixelFormatBC4_RUnorm, "BC4", 8, 0.005, asIs, channels<false, false>},
    {MTLPixelFormatBC4_RSnorm, "BC4 signed", 8, 0.009, withoutMinus128<1>, channels<true, false>},
    {MTLPixelFormatBC5_RGUnorm, "BC5", 16, 0.005, asIs, channels<false, true>},
    {MTLPixelFormatBC5_RGSnorm, "BC5 signed", 16, 0.009, withoutMinus128<2>, channels<true, true>},
    {MTLPixelFormatBC6H_RGBUfloat, "BC6H", 16, 1e-5, [](uint8_t *b) { b[0] = (b[0] & 0xe0) | 3; },
     [](const uint8_t *b) { return expect::decodeBC6HMode11(b, false); }},
    {MTLPixelFormatBC6H_RGBFloat, "BC6H signed", 16, 1e-5, [](uint8_t *b) { b[0] = (b[0] & 0xe0) | 3; },
     [](const uint8_t *b) { return expect::decodeBC6HMode11(b, true); }},
    {MTLPixelFormatBC7_RGBAUnorm, "BC7", 16, 1e-5, [](uint8_t *b) { b[0] = (b[0] & 0x80) | 0x40; }, expect::decodeBC7Mode6},
};
const BlockFormat appleFormats[] = {
    {MTLPixelFormatETC2_RGB8, "ETC2", 8, 1e-5, [](uint8_t *b) { b[3] &= 0xfd; }, expect::decodeETC2Individual},
    {MTLPixelFormatEAC_RGBA8, "EAC RGBA8", 16, 1e-5, [](uint8_t *b) { b[11] &= 0xfd; },
     [](const uint8_t *b) {
         Block block = expect::decodeETC2Individual(b + 8);
         std::array<double, 16> alpha = expect::decodeEAC(b, false);
         for (size_t i = 0; i < 16; i++) block[i][3] = alpha[i];
         return block;
     }},
    {MTLPixelFormatEAC_R11Unorm, "EAC R11", 8, 1e-3, asIs, eacChannels<false>},
    {MTLPixelFormatEAC_RG11Unorm, "EAC RG11", 16, 1e-3, asIs, eacChannels<true>},
};

id<MTLBuffer> readAll(id<MTLTexture> image) {
    static id<MTLComputePipelineState> reader = kernel(@R"metal(
kernel void run(texture2d<float> image [[texture(0)]], device float4 *out [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {
    out[at.y * image.get_width() + at.x] = image.read(at);
}
)metal");
    id<MTLBuffer> out = buffer(image.width * image.height * 16);
    dispatch(reader, MTLSizeMake(image.width, image.height, 1), ^(id<MTLComputeCommandEncoder> encoder) {
        [encoder setTexture:image atIndex:0];
        [encoder setBuffer:out offset:0 atIndex:0];
    });
    return out;
}

template <size_t count> void expectDecoded(const BlockFormat (&formats)[count]) {
    constexpr NSUInteger across = 8, down = 6;
    std::mt19937 random(9);
    for (const BlockFormat &tested : formats) {
        std::vector<uint8_t> blocks(across * down * tested.bytes);
        for (uint8_t &byte : blocks) byte = uint8_t(random());
        for (size_t i = 0; i < across * down; i++) tested.prepare(&blocks[i * tested.bytes]);
        id<MTLTexture> image = texture(textureDescriptor(tested.metal, across * 4, down * 4, MTLTextureUsageShaderRead));
        id<MTLBuffer> source = buffer(blocks);
        blit(^(id<MTLBlitCommandEncoder> encoder) {
            [encoder copyFromBuffer:source sourceOffset:0 sourceBytesPerRow:across * tested.bytes sourceBytesPerImage:blocks.size()
                         sourceSize:MTLSizeMake(across * 4, down * 4, 1) toTexture:image destinationSlice:0 destinationLevel:0
                  destinationOrigin:MTLOriginMake(0, 0, 0)];
        });
        const Color *seen = contents<Color>(readAll(image));
        int wrong = 0;
        for (size_t i = 0; i < across * down * 16; i++) {
            size_t x = i % (across * 4), y = i / (across * 4);
            Block block = tested.decode(&blocks[(y / 4 * across + x / 4) * tested.bytes]);
            for (size_t c = 0; c < 4; c++) {
                double want = block[y % 4 * 4 + x % 4][c], got = seen[i][c];
                if (fabs(got - want) <= tested.tolerance * fmax(1, fabs(want)) || !std::isfinite(want)) continue;
                if (!wrong++) mismatch(@"%s: channel %zu at (%zu, %zu) is %g, not %g", tested.name, c, x, y, got, want);
            }
        }
    }
}

struct Footprint {
    MTLPixelFormat format;
    NSUInteger width, height;
};

// Three blocks in each of two rows.
void expectOneColorABlock(const Footprint &tested, const std::vector<std::array<uint8_t, 16>> &blocks, const std::vector<Color> &colorOf) {
    id<MTLTexture> image = texture(textureDescriptor(tested.format, tested.width * 3, tested.height * 2, MTLTextureUsageShaderRead));
    id<MTLBuffer> source = buffer(blocks);
    blit(^(id<MTLBlitCommandEncoder> encoder) {
        [encoder copyFromBuffer:source sourceOffset:0 sourceBytesPerRow:48 sourceBytesPerImage:96
                     sourceSize:MTLSizeMake(tested.width * 3, tested.height * 2, 1) toTexture:image destinationSlice:0 destinationLevel:0
              destinationOrigin:MTLOriginMake(0, 0, 0)];
    });
    const Color *seen = contents<Color>(readAll(image));
    for (size_t i = 0; i < image.width * image.height; i++) {
        size_t x = i % image.width, y = i / image.width;
        Color want = colorOf[y / tested.height * 3 + x / tested.width];
        if (near(seen[i], want, 0.004f)) continue;
        mismatch(@"%lux%lu at (%zu, %zu): %@, not %@", tested.width, tested.height, x, y, text(seen[i]), text(want));
        break;
    }
}

}  // namespace

CASE("compressed.bc") {
    if (!device.supportsBCTextureCompression) refused(@"supportsBCTextureCompression is NO");
    expectDecoded(bcFormats);
}

CASE("compressed.etc2-and-eac") {
    if (![device supportsFamily:MTLGPUFamilyApple2]) refused(@"not of the family Apple2");
    expectDecoded(appleFormats);
}

CASE("compressed.astc") {
    if (![device supportsFamily:MTLGPUFamilyApple2]) refused(@"not of the family Apple2");
    std::vector<std::array<uint8_t, 16>> blocks;
    std::vector<Color> colorOf;
    for (int i = 0; i < 6; i++) {
        std::array<uint8_t, 4> color = {uint8_t(i * 40), uint8_t(255 - i * 9), uint8_t(i), uint8_t(200 + i)};
        blocks.push_back(expect::astcVoidExtent(color));
        colorOf.push_back({color[0] / 255.f, color[1] / 255.f, color[2] / 255.f, color[3] / 255.f});
    }
    const Footprint footprints[] = {{MTLPixelFormatASTC_4x4_LDR, 4, 4}, {MTLPixelFormatASTC_5x4_LDR, 5, 4}, {MTLPixelFormatASTC_6x6_LDR, 6, 6},
                                    {MTLPixelFormatASTC_8x8_LDR, 8, 8}, {MTLPixelFormatASTC_10x5_LDR, 10, 5}, {MTLPixelFormatASTC_12x12_LDR, 12, 12}};
    for (const Footprint &tested : footprints) expectOneColorABlock(tested, blocks, colorOf);
}

CASE("compressed.astc-hdr") {
    if (![device supportsFamily:MTLGPUFamilyApple6]) refused(@"not of the family Apple6");
    // 0, 0.5, 1, 1.5, 4, 1024 and 65504, the largest
    const uint16_t halves[] = {0, 0x3800, 0x3c00, 0x3e00, 0x4400, 0x6400, 0x7bff};
    const float values[] = {0, 0.5, 1, 1.5, 4, 1024, 65504};
    // WebGL has every ASTC texture in these formats, also those of the low range.
    std::vector<std::array<uint8_t, 16>> blocks{expect::astcVoidExtent({0, 51, 102, 255})};
    std::vector<Color> colorOf{{0, 0.2, 0.4, 1}};
    for (size_t i = 1; i < 6; i++) {
        blocks.push_back(expect::astcVoidExtentHdr({halves[i], halves[6 - i], halves[(i + 3) % 7], 0x3c00}));
        colorOf.push_back({values[i], values[6 - i], values[(i + 3) % 7], 1});
    }
    const Footprint footprints[] = {{MTLPixelFormatASTC_4x4_HDR, 4, 4}, {MTLPixelFormatASTC_8x5_HDR, 8, 5}, {MTLPixelFormatASTC_12x12_HDR, 12, 12}};
    for (const Footprint &tested : footprints) expectOneColorABlock(tested, blocks, colorOf);
}

CASE("compressed.levels-below-a-block") {
    // Levels smaller than a block still take a whole one, in and out of the texture.
    MTLPixelFormat format = device.supportsBCTextureCompression ? MTLPixelFormatBC1_RGBA : MTLPixelFormatETC2_RGB8;
    MTLTextureDescriptor *descriptor = textureDescriptor(format, 16, 16, MTLTextureUsageShaderRead);
    descriptor.mipmapLevelCount = 5;
    id<MTLTexture> image = texture(descriptor);
    std::vector<uint8_t> blocks(16 * 8);
    for (size_t i = 0; i < blocks.size(); i++) blocks[i] = uint8_t(i * 29 + 1);
    id<MTLBuffer> source = buffer(blocks), out = buffer(5 * 16 * 8);
    blit(^(id<MTLBlitCommandEncoder> encoder) {
        for (NSUInteger level = 0; level < 5; level++) {
            NSUInteger side = 16 >> level, rows = MAX(side / 4, 1);
            [encoder copyFromBuffer:source sourceOffset:level * 8 sourceBytesPerRow:rows * 8 sourceBytesPerImage:rows * rows * 8
                         sourceSize:MTLSizeMake(side, side, 1) toTexture:image destinationSlice:0 destinationLevel:level
                  destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
        for (NSUInteger level = 0; level < 5; level++) {
            NSUInteger side = 16 >> level, rows = MAX(side / 4, 1);
            [encoder copyFromTexture:image sourceSlice:0 sourceLevel:level sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(side, side, 1) toBuffer:out destinationOffset:level * 128 destinationBytesPerRow:rows * 8
            destinationBytesPerImage:rows * rows * 8];
        }
    });
    for (NSUInteger level = 0; level < 5; level++) {
        NSUInteger rows = MAX((16u >> level) / 4, 1);
        expect(!memcmp(contents<char>(out) + level * 128, &blocks[level * 8], rows * rows * 8), @"level %lu came back changed", level);
    }
}

CASE("compressed.volume") {
    // Compressed 3D volume texture (ASTC 4x4 LDR), three slices of distinct solid blocks read in a compute shader.
    if (![device supportsFamily:MTLGPUFamilyApple3]) refused(@"not of the family Apple3");
    constexpr NSUInteger side = 8, depth = 3;
    MTLTextureDescriptor *descriptor = textureDescriptor(MTLPixelFormatASTC_4x4_LDR, side, side, MTLTextureUsageShaderRead);
    descriptor.textureType = MTLTextureType3D;
    descriptor.depth = depth;
    id<MTLTexture> volume = texture(descriptor);
    const std::array<uint8_t, 4> sliceBytes[depth] = {{240, 40, 20, 255}, {30, 220, 60, 255}, {50, 80, 250, 255}};
    std::vector<std::array<uint8_t, 16>> blocks;
    for (NSUInteger z = 0; z < depth; z++)
        for (NSUInteger b = 0; b < 4; b++) blocks.push_back(expect::astcVoidExtent(sliceBytes[z]));
    id<MTLBuffer> source = buffer(blocks);
    blit(^(id<MTLBlitCommandEncoder> encoder) {
        [encoder copyFromBuffer:source sourceOffset:0 sourceBytesPerRow:32 sourceBytesPerImage:64
                     sourceSize:MTLSizeMake(side, side, depth) toTexture:volume destinationSlice:0 destinationLevel:0
              destinationOrigin:MTLOriginMake(0, 0, 0)];
    });
    id<MTLComputePipelineState> state = kernel(@R"metal(
kernel void run(texture3d<float> volume [[texture(0)]], device float4 *out [[buffer(0)]], uint3 at [[thread_position_in_grid]]) {
    constexpr sampler s(filter::nearest);
    float3 uv = (float3(at) + 0.5) / float3(8, 8, 3);
    out[(at.z * 8 + at.y) * 8 + at.x] = volume.sample(s, uv, level(0));
}
)metal");
    id<MTLBuffer> out = buffer(side * side * depth * sizeof(Color));
    dispatch(state, MTLSizeMake(side, side, depth), ^(id<MTLComputeCommandEncoder> encoder) {
        [encoder setTexture:volume atIndex:0];
        [encoder setBuffer:out offset:0 atIndex:0];
    });
    const Color *seen = contents<Color>(out);
    for (NSUInteger z = 0; z < depth; z++) {
        const Color want = {sliceBytes[z][0] / 255.f, sliceBytes[z][1] / 255.f, sliceBytes[z][2] / 255.f, 1};
        for (NSUInteger i = 0; i < side * side; i++)
            require(near(seen[z * side * side + i], want, 0.005f), @"slice %lu texel %lu: %@, not %@", z, i, text(seen[z * side * side + i]),
                    text(want));
    }
}
