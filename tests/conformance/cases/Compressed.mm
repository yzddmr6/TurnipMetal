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

CASE("compressed.pvrtc") {
    if (![device supportsFamily:MTLGPUFamilyApple1]) refused(@"not of the family Apple1");
    constexpr MTLPixelFormat pvrtcRGB2 = MTLPixelFormat(160), pvrtcRGB2sRGB = MTLPixelFormat(161), pvrtcRGB4 = MTLPixelFormat(162),
                             pvrtcRGB4sRGB = MTLPixelFormat(163), pvrtcRGBA2 = MTLPixelFormat(164), pvrtcRGBA2sRGB = MTLPixelFormat(165),
                             pvrtcRGBA4 = MTLPixelFormat(166), pvrtcRGBA4sRGB = MTLPixelFormat(167);
    struct PvrtcFormat {
        MTLPixelFormat metal, viewTwin;
        const char *name;
        bool is2bpp, hasAlpha, srgb;
    };
    const PvrtcFormat formats[] = {
        {pvrtcRGB2, pvrtcRGB2sRGB, "PVRTC RGB 2bpp", true, false, false},
        {pvrtcRGB2sRGB, pvrtcRGB2, "PVRTC RGB 2bpp sRGB", true, false, true},
        {pvrtcRGB4, pvrtcRGB4sRGB, "PVRTC RGB 4bpp", false, false, false},
        {pvrtcRGB4sRGB, pvrtcRGB4, "PVRTC RGB 4bpp sRGB", false, false, true},
        {pvrtcRGBA2, pvrtcRGBA2sRGB, "PVRTC RGBA 2bpp", true, true, false},
        {pvrtcRGBA2sRGB, pvrtcRGBA2, "PVRTC RGBA 2bpp sRGB", true, true, true},
        {pvrtcRGBA4, pvrtcRGBA4sRGB, "PVRTC RGBA 4bpp", false, true, false},
        {pvrtcRGBA4sRGB, pvrtcRGBA4, "PVRTC RGBA 4bpp sRGB", false, true, true},
    };
    std::mt19937 random(19);
    auto checkTexture = [&](const char *label, id<MTLTexture> image, const std::vector<expect::Texel> &want) {
        const Color *seen = contents<Color>(readAll(image));
        for (size_t i = 0; i < want.size(); i++) {
            Color expected = {float(want[i][0]), float(want[i][1]), float(want[i][2]), float(want[i][3])};
            if (near(seen[i], expected, 0.002f)) continue;
            size_t x = i % image.width, y = i / image.width;
            mismatch(@"%s at (%zu, %zu): %@, not %@", label, x, y, text(seen[i]), text(expected));
            break;
        }
    };
    for (const PvrtcFormat &tested : formats) {
        const NSUInteger width = tested.is2bpp ? 32 : 16, height = 16;
        const size_t blockBytes = (width / (tested.is2bpp ? 8 : 4)) * (height / 4) * 8;
        std::vector<uint8_t> data(blockBytes);
        for (uint8_t &byte : data) byte = uint8_t(random());
        const auto want = expect::decodePVRTC(data.data(), uint32_t(width), uint32_t(height), tested.is2bpp, tested.hasAlpha, tested.srgb);

        MTLTextureDescriptor *desc = textureDescriptor(tested.metal, width, height, MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView);
        id<MTLTexture> fromCpu = texture(desc);
        [fromCpu replaceRegion:MTLRegionMake2D(0, 0, width, height) mipmapLevel:0 withBytes:data.data() bytesPerRow:0];
        checkTexture(tested.name, fromCpu, want);

        id<MTLTexture> fromGpu = texture(desc);
        id<MTLBuffer> source = buffer(data);
        blit(^(id<MTLBlitCommandEncoder> encoder) {
            [encoder copyFromBuffer:source sourceOffset:0 sourceBytesPerRow:0 sourceBytesPerImage:0 sourceSize:MTLSizeMake(width, height, 1)
                          toTexture:fromGpu destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        });
        checkTexture(tested.name, fromGpu, want);

        id<MTLTexture> copied = texture(desc);
        blit(^(id<MTLBlitCommandEncoder> encoder) { [encoder copyFromTexture:fromGpu toTexture:copied]; });
        checkTexture(tested.name, copied, want);

        // Linear <-> sRGB pixel format view reinterprets the same decoded RGBA8 texels.
        id<MTLTexture> twinView = [fromGpu newTextureViewWithPixelFormat:tested.viewTwin];
        expect(twinView != nil, @"%s: twin view refused", tested.name);
        if (twinView) {
            const auto wantTwin = expect::decodePVRTC(data.data(), uint32_t(width), uint32_t(height), tested.is2bpp, tested.hasAlpha, !tested.srgb);
            checkTexture(tested.name, twinView, wantTwin);
        }
    }

    // Rectangular block grids (4x2 blocks) exercise the non-square Morton layout on both CPU and GPU paths.
    for (const PvrtcFormat &tested : {formats[4], formats[6]}) {
        const NSUInteger width = tested.is2bpp ? 32 : 16, height = 8;
        const size_t blockBytes = (width / (tested.is2bpp ? 8 : 4)) * (height / 4) * 8;
        std::vector<uint8_t> data(blockBytes);
        for (uint8_t &byte : data) byte = uint8_t(random());
        const auto want = expect::decodePVRTC(data.data(), uint32_t(width), uint32_t(height), tested.is2bpp, tested.hasAlpha, tested.srgb);
        MTLTextureDescriptor *desc = textureDescriptor(tested.metal, width, height, MTLTextureUsageShaderRead);
        id<MTLTexture> fromCpu = texture(desc);
        [fromCpu replaceRegion:MTLRegionMake2D(0, 0, width, height) mipmapLevel:0 withBytes:data.data() bytesPerRow:0];
        checkTexture("PVRTC rect cpu", fromCpu, want);
        id<MTLTexture> fromGpu = texture(desc);
        id<MTLBuffer> source = buffer(data);
        blit(^(id<MTLBlitCommandEncoder> encoder) {
            [encoder copyFromBuffer:source sourceOffset:0 sourceBytesPerRow:0 sourceBytesPerImage:0 sourceSize:MTLSizeMake(width, height, 1)
                          toTexture:fromGpu destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        });
        checkTexture("PVRTC rect gpu", fromGpu, want);
    }

    // Mipmap chain down to 1x1, where levels smaller than two blocks still take 32 bytes.
    MTLTextureDescriptor *mipped = textureDescriptor(pvrtcRGBA4, 16, 16, MTLTextureUsageShaderRead);
    mipped.mipmapLevelCount = 5;
    id<MTLTexture> mipImage = texture(mipped);
    for (NSUInteger level = 0; level < 5; level++) {
        NSUInteger side = 16u >> level;
        size_t bx = MAX(side / 4, 2u), by = MAX(side / 4, 2u);
        std::vector<uint8_t> data(bx * by * 8);
        for (uint8_t &byte : data) byte = uint8_t(random());
        if (level == 1) {
            [mipImage replaceRegion:MTLRegionMake2D(0, 0, side, side) mipmapLevel:level withBytes:data.data() bytesPerRow:0];
        } else {
            id<MTLBuffer> source = buffer(data);
            blit(^(id<MTLBlitCommandEncoder> encoder) {
                [encoder copyFromBuffer:source sourceOffset:0 sourceBytesPerRow:0 sourceBytesPerImage:0 sourceSize:MTLSizeMake(side, side, 1)
                              toTexture:mipImage destinationSlice:0 destinationLevel:level destinationOrigin:MTLOriginMake(0, 0, 0)];
            });
        }
        id<MTLTexture> levelView = [mipImage newTextureViewWithPixelFormat:pvrtcRGBA4
                                                               textureType:MTLTextureType2D
                                                                    levels:NSMakeRange(level, 1)
                                                                    slices:NSMakeRange(0, 1)];
        expect(levelView != nil, @"PVRTC mip level %lu view refused", level);
        if (levelView) checkTexture("PVRTC mip", levelView, expect::decodePVRTC(data.data(), uint32_t(side), uint32_t(side), false, true, false));
    }

    // Render pass with a PVRTC color attachment must be refused.
    id<MTLCommandBuffer> badPass = [queue commandBuffer];
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = mipImage;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    [[badPass renderCommandEncoderWithDescriptor:pass] endEncoding];
    [badPass commit];
    [badPass waitUntilCompleted];
    expect(badPass.status == MTLCommandBufferStatusError && badPass.error.localizedDescription.length,
           @"PVRTC color attachment in render pass was accepted");
}
