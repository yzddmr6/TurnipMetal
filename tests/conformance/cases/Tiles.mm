// SPDX-License-Identifier: BSD-2-Clause-Patent
// Tile functions: kernels that run between the draws of a render pass, for every tile, on the pixels the pass has so far.
#include <cstdlib>
#import "../Gpu.h"
#import "../Metal4.h"

namespace {

NSString *const everywhere = @"vertex float4 v(uint id [[vertex_id]]) { return cover(id); }\n";

// A tile pipeline for these color attachments.
id<MTLRenderPipelineState> tilePipeline(id<MTLLibrary> functions, NSString *name, const std::vector<MTLPixelFormat> &formats, bool wholeTile = true,
                                        NSUInteger samples = 1) {
    MTLTileRenderPipelineDescriptor *descriptor = [MTLTileRenderPipelineDescriptor new];
    descriptor.tileFunction = function(functions, name);
    descriptor.threadgroupSizeMatchesTileSize = wholeTile;
    descriptor.rasterSampleCount = samples;
    for (size_t i = 0; i < formats.size(); i++) descriptor.colorAttachments[i].pixelFormat = formats[i];
    NSError *error;
    id<MTLRenderPipelineState> state = [device newRenderPipelineStateWithTileDescriptor:descriptor options:MTLPipelineOptionNone reflection:nil
                                                                                  error:&error];
    if (!state && ![device supportsFamily:MTLGPUFamilyApple4] && error.localizedDescription.length) refused(@"%@", error.localizedDescription);
    require(state, @"no pipeline for %@: %@", name, error.localizedDescription);
    return state;
}

id<MTLRenderPipelineState> drawing(id<MTLLibrary> functions, NSString *fragment, const std::vector<MTLPixelFormat> &formats, bool adds = false,
                                  NSUInteger samples = 1) {
    MTLRenderPipelineDescriptor *descriptor = renderDescriptor(functions);
    descriptor.fragmentFunction = function(functions, fragment);
    descriptor.rasterSampleCount = samples;
    descriptor.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    for (size_t i = 0; i < formats.size(); i++) descriptor.colorAttachments[i].pixelFormat = formats[i];
    descriptor.colorAttachments[0].blendingEnabled = adds;
    descriptor.colorAttachments[0].destinationRGBBlendFactor = descriptor.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
    return pipeline(descriptor);
}

void draw(id<MTLRenderCommandEncoder> encoder, id<MTLRenderPipelineState> state) {
    [encoder setRenderPipelineState:state];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
}

void dispatchTiles(id<MTLRenderCommandEncoder> encoder, id<MTLRenderPipelineState> state) {
    [encoder setRenderPipelineState:state];
    [encoder dispatchThreadsPerTile:MTLSizeMake(encoder.tileWidth, encoder.tileHeight, 1)];
}

id<MTLTexture> memoryless(NSUInteger width, NSUInteger height, MTLPixelFormat format) {
    MTLTextureDescriptor *descriptor = textureDescriptor(format, width, height, MTLTextureUsageRenderTarget);
    descriptor.storageMode = MTLStorageModeMemoryless;
    return texture(descriptor);
}

// More than fits into the memory for tiles of any GPU at once, and no whole number of tiles.
constexpr int width = 1500, height = 1000;

// Draws, trades every pixel for the one across its tile, blends over a part, and changes every pixel by what it holds then.
void trade() {
    id<MTLLibrary> functions = library([everywhere stringByAppendingString:@R"metal(
struct Pixel {
    float4 color [[color(0)]];
    uint count [[color(1)]];
};
fragment float4 place(float4 position [[position]]) { return float4(floor(position.xy), 1, 0); }
fragment float4 more() { return float4(0, 0, 0.25, 0); }
kernel void trade(imageblock<Pixel, imageblock_layout_implicit> block, constant uint2 &size [[buffer(0)]], device atomic_uint *ran [[buffer(1)]],
                  ushort2 at [[thread_position_in_threadgroup]], uint2 tile [[threadgroup_position_in_grid]],
                  uint2 tiles [[threadgroups_per_grid]]) {
    ushort2 extent = ushort2(min(size - tile * uint2(block.get_width(), block.get_height()), uint2(block.get_width(), block.get_height())));
    bool drawn = all(at < extent);
    Pixel pixel = block.read(drawn ? ushort2(extent - 1 - at) : at);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    pixel.count += uint(pixel.color.x);
    if (drawn) block.write(pixel, at);
    atomic_fetch_add_explicit(&ran[tile.y * tiles.x + tile.x], 1, memory_order_relaxed);
}
kernel void raise(imageblock<Pixel, imageblock_layout_implicit> block, constant float &by [[buffer(0)]],
                  ushort2 at [[thread_position_in_threadgroup]]) {
    Pixel pixel = block.read(at);
    pixel.count += uint(pixel.color.z * 4);
    pixel.color.w = pixel.color.y + by;
    block.write(pixel, at);
}
)metal"]);
    const std::vector<MTLPixelFormat> formats{MTLPixelFormatRGBA32Float, MTLPixelFormatR32Uint};
    id<MTLRenderPipelineState> trades = tilePipeline(functions, @"trade", formats), raises = tilePipeline(functions, @"raise", formats);
    id<MTLRenderPipelineState> places = drawing(functions, @"place", formats), adds = drawing(functions, @"more", formats, true);
    id<MTLTexture> image = target(width, height), counts = target(width, height, MTLPixelFormatR32Uint);
    id<MTLBuffer> ran = buffer(sizeof(uint32_t) * 128 * 128);
    MTLRenderPassDescriptor *pass = passTo(image);
    pass.colorAttachments[1].texture = counts;
    pass.colorAttachments[1].loadAction = MTLLoadActionClear;
    pass.colorAttachments[1].storeAction = MTLStoreActionStore;
    pass.colorAttachments[1].clearColor = MTLClearColorMake(5, 0, 0, 0);
    __block int tileWidth, tileHeight;
    render(pass, ^(id<MTLRenderCommandEncoder> encoder) {
        tileWidth = int(encoder.tileWidth);
        tileHeight = int(encoder.tileHeight);
        draw(encoder, places);
        [encoder setTileBytes:(const uint32_t[]){width, height} length:8 atIndex:0];
        [encoder setTileBuffer:ran offset:0 atIndex:1];
        dispatchTiles(encoder, trades);
        [encoder setScissorRect:{100, 100, 1000, 700}];
        draw(encoder, adds);
        [encoder setTileBytes:(const float[]){0.5} length:4 atIndex:0];
        dispatchTiles(encoder, raises);
    });
    require(tileWidth && tileHeight, @"the pass has tiles of %dx%d", tileWidth, tileHeight);
    auto across = [=](int at, int tile, int size) { return 2 * (at / tile * tile) + std::min(tile, size - at / tile * tile) - 1 - at; };
    auto blended = [](int x, int y) { return x >= 100 && x < 1100 && y >= 100 && y < 800; };
    expectPixels(image, @"color", ^Color(int x, int y) {
        float row = float(across(y, tileHeight, height));
        return {float(across(x, tileWidth, width)), row, blended(x, y) ? 1.25f : 1, row + 0.5f};
    });
    expectPixels(counts, @"count", ^Color(int x, int y) {
        return {float(5 + across(x, tileWidth, width) + 4 + blended(x, y)), 0, 0, 1};
    });
    int columns = (width + tileWidth - 1) / tileWidth, rows = (height + tileHeight - 1) / tileHeight;
    for (int i = 0; i < columns * rows; i++)
        if (contents<uint32_t>(ran)[i] != uint32_t(tileWidth * tileHeight))
            return mismatch(@"tile %d, %d runs %u threads of %d", i % columns, i / columns, contents<uint32_t>(ran)[i], tileWidth * tileHeight);
}

// Fragments and tile functions share a layout of their own: each surface that passes the depth test changes what the one before it left.
void defer() {
    id<MTLLibrary> functions = library([everywhere stringByAppendingString:@R"metal(
struct Surface {                                       // all that there is of a pixel
    half4 color [[raster_order_group(0)]];
    float depth [[raster_order_group(0)]];
    uint order [[raster_order_group(0)]];
};
struct Part {
    uint order;
    half4 color;
};
struct Changed { Part part [[imageblock_data(Surface)]]; };
struct Color { float4 value [[color(0)]]; };
vertex float4 at(uint id [[vertex_id]], constant float &depth [[buffer(0)]]) { return cover(id, depth); }
Changed next(Part old, float4 position, uint number) {
    return {{old.order * 5 + number, half4(uint(position.x) % 256, uint(position.y) % 256, number, 1)}};
}
fragment Changed change(Part old [[imageblock_data(Surface)]], float4 position [[position]], constant uint &number [[buffer(0)]]) {
    return next(old, position, number);
}
fragment Changed change_odd(Part old [[imageblock_data(Surface)]], float4 position [[position]], constant uint &number [[buffer(0)]]) {
    if (uint(position.x) + uint(position.y) & 1) discard_fragment();
    return next(old, position, number);
}
kernel void begin(imageblock<Surface, imageblock_layout_explicit> surfaces, ushort2 at [[thread_position_in_threadgroup]]) {
    threadgroup_imageblock Surface *surface = surfaces.data(at);
    surface->order = 1;
    surface->color = 0;
    surface->depth = 0.5;
}
kernel void finish(imageblock<Surface, imageblock_layout_explicit> surfaces, imageblock<Color, imageblock_layout_implicit> colors,
                   texture2d<uint, access::write> orders [[texture(0)]], ushort2 at [[thread_position_in_threadgroup]],
                   uint2 tile [[threadgroup_position_in_grid]]) {
    const ushort2 size = ushort2(surfaces.get_width(), surfaces.get_height()), corner = ushort2(tile) * size;
    threadgroup_imageblock Surface *surface = surfaces.data(at);
    colors.write({float4(float3(surface->color.xyz), surface->depth)}, at);
    surface->order += 1000000;
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    if (all(at == 0))
        orders.write(surfaces.slice(surfaces.data(ushort2(0))->order, min(size, ushort2(orders.get_width(), orders.get_height()) - corner)), corner);
}
fragment float4 last(Part part [[imageblock_data(Surface)]]) { return float4(0, 0, 0, part.order); }
)metal"]);
    const std::vector<MTLPixelFormat> formats{MTLPixelFormatRGBA32Float};
    auto surfaces = [&](NSString *name, bool adds) {
        MTLRenderPipelineDescriptor *descriptor = renderDescriptor(functions);
        descriptor.vertexFunction = function(functions, @"at");
        descriptor.fragmentFunction = function(functions, name);
        descriptor.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        descriptor.colorAttachments[0].blendingEnabled = adds;
        descriptor.colorAttachments[0].destinationRGBBlendFactor = descriptor.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
        return pipeline(descriptor);
    };
    id<MTLRenderPipelineState> begins = tilePipeline(functions, @"begin", formats), finishes = tilePipeline(functions, @"finish", formats);
    id<MTLRenderPipelineState> changes = surfaces(@"change", false), changesOdd = surfaces(@"change_odd", false), adds = surfaces(@"last", true);
    expect(begins.imageblockSampleLength >= 16, @"imageblockSampleLength is %lu, of a layout of 16 bytes", begins.imageblockSampleLength);
    struct Draw {
        float depth;
        int left, top, right, bottom;
        bool odd;                                      // discards every other pixel
    };
    static constexpr Draw draws[] = {{0.5, 0, 0, 700, height, false}, {0.75, 0, 0, width, height, false}, {0.25, 0, 0, width, 300, true},
                                     {0.4, 100, 100, width, 500, false}, {0.4, 0, 0, width, height, true}};
    id<MTLTexture> image = target(width, height), orders = texture(textureDescriptor(MTLPixelFormatR32Uint, width, height, anyUse));
    MTLRenderPassDescriptor *pass = withDepth(passTo(image), memoryless(width, height, MTLPixelFormatDepth32Float), 1);
    pass.depthAttachment.storeAction = MTLStoreActionDontCare;
    pass.imageblockSampleLength = std::max({begins.imageblockSampleLength, finishes.imageblockSampleLength, changes.imageblockSampleLength});
    render(pass, ^(id<MTLRenderCommandEncoder> encoder) {
        dispatchTiles(encoder, begins);
        [encoder setDepthStencilState:depthTest(MTLCompareFunctionLess, true)];
        uint32_t number = 0;
        for (const Draw &one : draws) {
            number++;
            [encoder setVertexBytes:&one.depth length:4 atIndex:0];
            [encoder setFragmentBytes:&number length:4 atIndex:0];
            [encoder setScissorRect:{NSUInteger(one.left), NSUInteger(one.top), NSUInteger(one.right - one.left), NSUInteger(one.bottom - one.top)}];
            draw(encoder, one.odd ? changesOdd : changes);
        }
        [encoder setTileTexture:orders atIndex:0];
        dispatchTiles(encoder, finishes);
        [encoder setDepthStencilState:depthTest(MTLCompareFunctionAlways, false)];
        [encoder setScissorRect:{0, 0, width, height}];
        draw(encoder, adds);
    });
    struct Pixel { uint32_t order, number; };
    auto drawn = [](int x, int y) {
        Pixel pixel = {1, 0};
        float nearest = 1;
        for (uint32_t number = 1; const Draw &one : draws) {
            const bool there = x >= one.left && x < one.right && y >= one.top && y < one.bottom && !(one.odd && ((x + y) & 1));
            if (there && one.depth < nearest) {
                nearest = one.depth;
                pixel = {pixel.order * 5 + number, number};
            }
            number++;
        }
        return pixel;
    };
    expectPixels(image, @"color", ^Color(int x, int y) {
        const Pixel pixel = drawn(x, y);
        const bool any = pixel.number;
        return {float(any ? x % 256 : 0), float(any ? y % 256 : 0), float(pixel.number), 0.5f + float(pixel.order + 1000000)};
    });
    expectPixels(orders, @"order", ^Color(int x, int y) { return {float(drawn(x, y).order + 1000000), 0, 0, 1}; });
}

// Every sample of every layer is one of its own. The first function turns their order around in one attachment, the second writes some of
// another, and the third passes one from the attachments to a layout of its own, whence fragments bring it back.
void everySample() {
    id<MTLLibrary> functions = library(@R"metal(
struct Pixel {
    half4 color [[color(0)]];
    uint number [[color(1)]];
};
struct Color { half4 value [[color(0)]]; };
struct Kept {
    half4 color [[raster_order_group(0)]];
    uint number [[raster_order_group(0)]];
};
struct Place {
    float4 position [[position]];
    uint layer [[render_target_array_index]];
};
vertex Place v(uint id [[vertex_id]], uint layer [[instance_id]]) { return {cover(id), layer}; }
fragment Pixel place(Place in [[stage_in]], uint sample [[sample_id]]) {
    return {half4(floor(in.position.x), floor(in.position.y), sample, in.layer), in.layer * 100 + sample};
}
kernel void turn(imageblock<Color, imageblock_layout_implicit> block, ushort2 at [[thread_position_in_threadgroup]]) {
    const ushort last = block.get_num_samples() - 1;
    for (ushort i = 0; i < last - i; i++) {
        const Color one = block.read(at, i, imageblock_data_rate::sample), other = block.read(at, last - i, imageblock_data_rate::sample);
        block.write(other, at, i, imageblock_data_rate::sample);
        block.write(one, at, last - i, imageblock_data_rate::sample);
    }
}
kernel void mark(imageblock<Pixel, imageblock_layout_implicit> block, ushort2 at [[thread_position_in_threadgroup]],
                 uint layer [[render_target_array_index]]) {
    Pixel pixel = block.read(at, 1, imageblock_data_rate::sample);
    pixel.number += 1000 * (layer + 1);
    if (at.x & 1) block.write(pixel, at, ushort(2));
}
kernel void keep(imageblock<Pixel, imageblock_layout_implicit> block, imageblock<Kept, imageblock_layout_explicit> kept,
                 ushort2 at [[thread_position_in_threadgroup]]) {
    for (ushort i = 0; i < block.get_num_samples(); i++) {
        const Pixel pixel = block.read(at, i, imageblock_data_rate::sample);
        threadgroup_imageblock Kept *one = kept.data(at, i, imageblock_data_rate::sample);
        one->color = pixel.color;
        one->number = pixel.number + 7;
    }
}
fragment Pixel bring(Kept kept [[imageblock_data]], uint sample [[sample_id]]) { return {half4(0, 0, 0, 16), kept.number + sample * 10000}; }
kernel void run(texture2d_ms_array<float> colors [[texture(0)]], texture2d_ms_array<uint> numbers [[texture(1)]], device float4 *out [[buffer(0)]],
                uint3 at [[thread_position_in_grid]]) {
    const uint samples = colors.get_num_samples(), i = (at.z * colors.get_height() + at.y) * colors.get_width() + at.x;
    for (uint s = 0; s < samples; s++) {
        out[2 * (i * samples + s)] = colors.read(at.xy, at.z, s);
        out[2 * (i * samples + s) + 1] = float4(numbers.read(at.xy, at.z, s));
    }
}
)metal");
    const std::vector<MTLPixelFormat> formats{MTLPixelFormatRGBA16Float, MTLPixelFormatR32Uint};
    constexpr NSUInteger across = 300, down = 200, layers = 2;
    for (NSUInteger samples : {2, 4, 8}) {
        if (![device supportsTextureSampleCount:samples]) continue;
        id<MTLRenderPipelineState> places = drawing(functions, @"place", formats, false, samples), brings = drawing(functions, @"bring", formats, true, samples);
        id<MTLRenderPipelineState> turns = tilePipeline(functions, @"turn", formats, true, samples), marks = tilePipeline(functions, @"mark", formats, true, samples);
        id<MTLRenderPipelineState> keeps = tilePipeline(functions, @"keep", formats, true, samples);
        std::vector<id<MTLTexture>> images(2);
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.renderTargetArrayLength = layers;
        pass.imageblockSampleLength = keeps.imageblockSampleLength;
        for (NSUInteger i = 0; i < 2; i++) {
            MTLTextureDescriptor *descriptor = textureDescriptor(formats[i], across, down);
            descriptor.textureType = MTLTextureType2DMultisampleArray;
            descriptor.sampleCount = samples;
            descriptor.arrayLength = layers;
            pass.colorAttachments[i].texture = images[i] = texture(descriptor);
            pass.colorAttachments[i].loadAction = MTLLoadActionClear;
            pass.colorAttachments[i].storeAction = MTLStoreActionStore;
        }
        uint64_t counted[2];
        for (bool tiles : {false, true}) {
            id<MTLBuffer> count = pass.visibilityResultBuffer = buffer(sizeof(uint64_t));
            render(pass, ^(id<MTLRenderCommandEncoder> encoder) {
                [encoder setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
                [encoder setRenderPipelineState:places];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:layers];
                if (tiles)
                    for (id<MTLRenderPipelineState> state in @[turns, marks, keeps]) dispatchTiles(encoder, state);
                [encoder setRenderPipelineState:brings];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:layers];
            });
            counted[tiles] = contents<uint64_t>(count)[0];
        }
        expect(counted[0] && counted[0] == counted[1], @"%llu samples pass, and beside tile functions %llu", counted[0], counted[1]);
        id<MTLBuffer> out = buffer(across * down * layers * samples * 2 * sizeof(Color));
        dispatch(kernel(functions, @"run"), MTLSizeMake(across, down, layers), ^(id<MTLComputeCommandEncoder> encoder) {
            for (NSUInteger i = 0; i < 2; i++) [encoder setTexture:images[i] atIndex:i];
            [encoder setBuffer:out offset:0 atIndex:0];
        });
        std::vector<Color> colors, numbers;
        for (size_t i = 0; i < across * down * layers * samples; i++) {
            colors.push_back(contents<Color>(out)[2 * i]);
            numbers.push_back(contents<Color>(out)[2 * i + 1]);
        }
        const int row = int(across * samples), each = int(samples);
        NSString *what = [NSString stringWithFormat:@"%lu samples", samples];
        expectPixels(colors, row, [what stringByAppendingString:@", color"], ^Color(int at, int y) {
            const int sample = at % each, x = at / each;
            return {float(x), float(y % int(down)), float(each - 1 - sample), float(y / int(down) + 16)};
        });
        expectPixels(numbers, row, [what stringByAppendingString:@", number"], ^Color(int at, int y) {
            const int sample = at % each, layer = y / int(down);
            const bool marked = at / each & 1 && sample == 1;
            return {float(layer * 100 + sample + (marked ? 1000 * (layer + 1) : 0) + 7 + sample * 10000), 0, 0, 1};
        });
    }
}

// Formats that hold less than what a function writes, which it reads back and leaves in another attachment: sixteen bits of more than two
// components and eight of each, in one sample and in several that become one.
void packed() {
    id<MTLLibrary> functions = library([everywhere stringByAppendingString:@R"metal(
struct Pixel {
    float4 color [[color(0)]];
    float4 copy [[color(1)]];
};
fragment float4 place(float4 position [[position]]) {
    const uint2 at = uint2(position.xy) % 16;
    return float4(at.x / 15., at.y / 4 / 3., (at.x ^ at.y) / 15., at.x & 1);
}
kernel void turn(imageblock<Pixel, imageblock_layout_implicit> block, ushort2 at [[thread_position_in_threadgroup]]) {
    if (at.y & 1) return;
    Pixel pixel = block.read(at);
    const ushort all = (1 << block.get_num_samples()) - 1;
    pixel.color = pixel.color.gbra * 2 - 0.25;
    block.write(pixel, at, all);
    pixel.copy = block.read(at).color;
    block.write(pixel, at, all);
}
)metal"]);
    for (MTLPixelFormat format : {MTLPixelFormatB5G6R5Unorm, MTLPixelFormatA1BGR5Unorm, MTLPixelFormatABGR4Unorm, MTLPixelFormatBGR5A1Unorm,
                                  MTLPixelFormatRGBA8Unorm, MTLPixelFormatBGRA8Unorm_sRGB})
        for (NSUInteger samples : {1, 4}) {
            const std::vector<MTLPixelFormat> formats{format, MTLPixelFormatRGBA16Float};
            id<MTLRenderPipelineState> places = drawing(functions, @"place", formats, false, samples), turns = tilePipeline(functions, @"turn", formats, true, samples);
            std::vector<id<MTLTexture>> images(2);
            MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
            for (NSUInteger i = 0; i < 2; i++) {
                images[i] = target(300, 200, formats[i]);
                pass.colorAttachments[i].texture = images[i];
                pass.colorAttachments[i].loadAction = MTLLoadActionClear;
                pass.colorAttachments[i].storeAction = MTLStoreActionStore;
                if (samples == 1) continue;
                MTLTextureDescriptor *descriptor = textureDescriptor(formats[i], 300, 200);
                descriptor.textureType = MTLTextureType2DMultisample;
                descriptor.sampleCount = samples;
                pass.colorAttachments[i].texture = texture(descriptor);
                pass.colorAttachments[i].resolveTexture = images[i];
                pass.colorAttachments[i].storeAction = MTLStoreActionMultisampleResolve;
            }
            render(pass, ^(id<MTLRenderCommandEncoder> encoder) {
                draw(encoder, places);
                dispatchTiles(encoder, turns);
            });
            auto held = [=](const expect::Texel &color) {
                uint8_t bytes[4];
                expect::encode(formatOf(format), color, bytes);
                const expect::Texel texel = expect::decode(formatOf(format), bytes);
                return Color{float(texel[0]), float(texel[1]), float(texel[2]), float(texel[3])};
            };
            auto left = [=](int x, int y) {
                x %= 16, y %= 16;
                const Color was = held({x / 15., y / 4 / 3., (x ^ y) / 15., double(x & 1)});
                return y & 1 ? was : held({was[1] * 2 - 0.25, was[2] * 2 - 0.25, was[0] * 2 - 0.25, was[3] * 2 - 0.25});
            };
            NSString *what = [NSString stringWithFormat:@"%s, %lu samples", formatOf(format).name, samples];
            expectPixels(images[0], what, ^Color(int x, int y) { return left(x, y); }, 1e-3f);
            expectPixels(images[1], [what stringByAppendingString:@", read back"], ^Color(int x, int y) { return y & 1 ? Color{0, 0, 0, 1} : left(x, y); }, 1e-3f);
        }
}

// The draws reach a corner of a pass that takes many parts of the tile memory. The function runs everywhere with what was set for it.
void corner() {
    id<MTLLibrary> functions = library(@R"metal(
struct Pixel { float4 color [[color(0)]]; };
vertex float4 v(uint id [[vertex_id]], constant float &part [[buffer(0)]]) { return float4((cover(id).xy + 1) * part - 1, 0, 1); }
fragment float4 more() { return float4(0, 0, 1, 0); }
kernel void place(imageblock<Pixel, imageblock_layout_implicit> block, constant float2 &scale [[buffer(0)]], device atomic_uint *ran [[buffer(1)]],
                  ushort2 at [[thread_position_in_threadgroup]], uint2 position [[thread_position_in_grid]]) {
    Pixel pixel = block.read(at);
    pixel.color.xy = float2(position) * scale;
    block.write(pixel, at);
    if (all(at == 0)) atomic_fetch_add_explicit(ran, 1, memory_order_relaxed);
}
)metal");
    const std::vector<MTLPixelFormat> formats{MTLPixelFormatRGBA32Float};
    id<MTLRenderPipelineState> adds = drawing(functions, @"more", formats, true), places = tilePipeline(functions, @"place", formats);
    constexpr int across = 3000, down = 2000;
    id<MTLTexture> image = target(across, down);
    id<MTLBuffer> ran = buffer(sizeof(uint32_t));
    render(passTo(image), ^(id<MTLRenderCommandEncoder> encoder) {
        const float scale[2] = {2, 3};
        [encoder setTileBytes:scale length:sizeof scale atIndex:0];
        [encoder setTileBuffer:ran offset:0 atIndex:1];
        for (float part : {0.125f, 0.0625f}) {
            [encoder setVertexBytes:&part length:sizeof part atIndex:0];
            draw(encoder, adds);
            if (part == 0.125f) dispatchTiles(encoder, places);
        }
    });
    const uint32_t tiles = (across + 31) / 32 * ((down + 31) / 32);
    expect(contents<uint32_t>(ran)[0] == tiles, @"%u of %u tiles", contents<uint32_t>(ran)[0], tiles);
    expectPixels(image, @"placed", ^Color(int x, int y) {
        const float from = (x + 0.5f) / across + (down - y - 0.5f) / down;       // the corner
        return {2.f * x, 3.f * y, float((from < 0.25f) + (from < 0.125f)), 0};
    });
}

// Explicit imageblocks that alias the implicit imageblock completely ([[alias_implicit_imageblock]]) or from a colour attachment on
// ([[alias_implicit_imageblock_color(n)]]): data flows across fragment and tile stages, unaliased attachments keep their values, and
// imageblockSampleLength reflects the overlap.
void aliased() {
    id<MTLLibrary> functions = library(@R"metal(
struct Large {
    float4 a [[raster_order_group(0)]];
    float4 b [[raster_order_group(0)]];
    float4 c [[raster_order_group(0)]];
    float4 d [[raster_order_group(0)]];
    float4 e [[raster_order_group(0)]];
};
struct Medium {
    float4 a [[raster_order_group(0)]];
    float4 b [[raster_order_group(0)]];
    float4 c [[raster_order_group(0)]];
    float4 d [[raster_order_group(0)]];
};
struct Surface {
    float4 value [[raster_order_group(0)]];
    uint tag [[raster_order_group(0)]];
};
struct Color0 { float4 base [[color(0)]]; };
struct Place {
    float4 position [[position]];
    uint layer [[render_target_array_index]];
};
struct OutAll { Large data [[imageblock_data, alias_implicit_imageblock]]; };
struct OutAllMedium { Medium data [[imageblock_data, alias_implicit_imageblock]]; };
struct OutC2Medium { Medium data [[imageblock_data, alias_implicit_imageblock_color(2)]]; };
struct OutPlainMedium { Medium data [[imageblock_data]]; };
struct OutC1Large { Large data [[imageblock_data, alias_implicit_imageblock_color(1)]]; };
struct OutPartial {
    float4 base [[color(0)]];
    Surface surface [[imageblock_data, alias_implicit_imageblock_color(1)]];
};
vertex Place v(uint id [[vertex_id]], uint layer [[instance_id]]) { return {cover(id), layer}; }

fragment OutAll write_all(Place in [[stage_in]]) {
    const float2 p = floor(in.position.xy);
    return {{float4(p, 1, 2), float4(p.x + 3, p.y + 4, 5, 6), float4(7, 8, 9, 10), float4(11, 12, 13, 14), float4(15, 16, 17, 18)}};
}
kernel void step_all(imageblock<Large, imageblock_layout_explicit> block [[alias_implicit_imageblock]],
                     ushort2 at [[thread_position_in_threadgroup]]) {
    const ushort2 size = ushort2(block.get_width(), block.get_height());
    const float4 other = block.data(size - 1 - at)->a;
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    threadgroup_imageblock Large *mine = block.data(at);
    mine->a = float4(other.xy, mine->b.x + mine->e.w, mine->c.z + mine->d.y);
}
fragment float4 read_all(Large data [[imageblock_data, alias_implicit_imageblock]]) { return data.a; }

fragment OutAllMedium write_med_all() { return {{float4(1), float4(2), float4(3), float4(4)}}; }
fragment OutC2Medium write_med_c2() { return {{float4(1), float4(2), float4(3), float4(4)}}; }
fragment OutPlainMedium write_med_plain() { return {{float4(1), float4(2), float4(3), float4(4)}}; }
fragment OutC1Large write_large_c1() { return {{float4(1), float4(2), float4(3), float4(4), float4(5)}}; }
kernel void tile_med_all(imageblock<Medium, imageblock_layout_explicit> b [[alias_implicit_imageblock]], ushort2 at [[thread_position_in_threadgroup]]) { b.data(at)->a = float4(1); }
kernel void tile_med_c2(imageblock<Medium, imageblock_layout_explicit> b [[alias_implicit_imageblock_color(2)]], ushort2 at [[thread_position_in_threadgroup]]) { b.data(at)->a = float4(1); }
kernel void tile_med_plain(imageblock<Medium, imageblock_layout_explicit> b, ushort2 at [[thread_position_in_threadgroup]]) { b.data(at)->a = float4(1); }

fragment OutPartial write_partial(Place in [[stage_in]], uint sample [[sample_id]]) {
    const float2 p = floor(in.position.xy);
    return {float4(p, float(sample), float(in.layer)), {float4(10, 20, float(sample + 1), float(in.layer + 2)), in.layer * 100 + sample}};
}
kernel void combine_partial(imageblock<Color0, imageblock_layout_implicit> colors,
                            imageblock<Surface, imageblock_layout_explicit> surfaces [[alias_implicit_imageblock_color(1)]],
                            ushort2 at [[thread_position_in_threadgroup]]) {
    for (ushort s = 0; s < colors.get_num_samples(); s++) {
        Color0 c = colors.read(at, s, imageblock_data_rate::sample);
        threadgroup_imageblock Surface *one = surfaces.data(at, s, imageblock_data_rate::sample);
        c.base += one->value;
        colors.write(c, at, s, imageblock_data_rate::sample);
        one->tag += 1000;
    }
}
fragment float4 read_partial(float4 base [[color(0)]], Surface surface [[imageblock_data, alias_implicit_imageblock_color(1)]]) {
    return base + float4(0, 0, float(surface.tag), 0);
}
kernel void read_ms(texture2d_ms_array<float> colors [[texture(0)]], device float4 *out [[buffer(0)]], uint3 at [[thread_position_in_grid]]) {
    const uint samples = colors.get_num_samples(), i = (at.z * colors.get_height() + at.y) * colors.get_width() + at.x;
    for (uint s = 0; s < samples; s++) out[i * samples + s] = colors.read(at.xy, at.z, s);
}
)metal");

    // 1. Sample-length budget checks: 4 x RGBA32Float (64 B) with 80 B aliased explicit stays <= 128 B, and aliasing strictly lowers length.
    const std::vector<MTLPixelFormat> four(4, MTLPixelFormatRGBA32Float);
    id<MTLRenderPipelineState> writesAll = drawing(functions, @"write_all", four), readsAll = drawing(functions, @"read_all", four);
    id<MTLRenderPipelineState> stepsAll = tilePipeline(functions, @"step_all", four);
    id<MTLRenderPipelineState> writesLargeC1 = drawing(functions, @"write_large_c1", four);
    expect(writesAll.imageblockSampleLength >= 80 && writesAll.imageblockSampleLength <= 128,
           @"aliased 80 B layout beside 64 B colours reports imageblockSampleLength %lu", writesAll.imageblockSampleLength);
    expect(stepsAll.imageblockSampleLength >= 80 && stepsAll.imageblockSampleLength <= 128,
           @"aliased 80 B tile layout beside 64 B colours reports imageblockSampleLength %lu", stepsAll.imageblockSampleLength);
    expect(writesLargeC1.imageblockSampleLength >= 96 && writesLargeC1.imageblockSampleLength <= 128,
           @"color(1)-aliased 80 B layout beside 64 B colours reports imageblockSampleLength %lu", writesLargeC1.imageblockSampleLength);
    id<MTLRenderPipelineState> medAll = drawing(functions, @"write_med_all", four), medC2 = drawing(functions, @"write_med_c2", four);
    id<MTLRenderPipelineState> medPlain = drawing(functions, @"write_med_plain", four);
    expect(medAll.imageblockSampleLength < medC2.imageblockSampleLength && medC2.imageblockSampleLength < medPlain.imageblockSampleLength,
           @"fragment imageblockSampleLength order: all=%lu, color(2)=%lu, plain=%lu",
           medAll.imageblockSampleLength, medC2.imageblockSampleLength, medPlain.imageblockSampleLength);
    id<MTLRenderPipelineState> tileMedAll = tilePipeline(functions, @"tile_med_all", four), tileMedC2 = tilePipeline(functions, @"tile_med_c2", four);
    id<MTLRenderPipelineState> tileMedPlain = tilePipeline(functions, @"tile_med_plain", four);
    expect(tileMedAll.imageblockSampleLength < tileMedC2.imageblockSampleLength && tileMedC2.imageblockSampleLength < tileMedPlain.imageblockSampleLength,
           @"tile imageblockSampleLength order: all=%lu, color(2)=%lu, plain=%lu",
           tileMedAll.imageblockSampleLength, tileMedC2.imageblockSampleLength, tileMedPlain.imageblockSampleLength);

    // 2. Full alias end-to-end: fragment write -> tile trade -> fragment read to color(0).
    constexpr int across = 256, down = 192;
    id<MTLTexture> image = target(across, down);
    MTLRenderPassDescriptor *allPass = passTo(image);
    for (NSUInteger i = 1; i < 4; i++) {
        allPass.colorAttachments[i].texture = memoryless(across, down, MTLPixelFormatRGBA32Float);
        allPass.colorAttachments[i].loadAction = MTLLoadActionDontCare;
        allPass.colorAttachments[i].storeAction = MTLStoreActionDontCare;
    }
    allPass.imageblockSampleLength = std::max({writesAll.imageblockSampleLength, stepsAll.imageblockSampleLength, readsAll.imageblockSampleLength});
    __block int tileWidth = 0, tileHeight = 0;
    render(allPass, ^(id<MTLRenderCommandEncoder> encoder) {
        tileWidth = int(encoder.tileWidth);
        tileHeight = int(encoder.tileHeight);
        draw(encoder, writesAll);
        dispatchTiles(encoder, stepsAll);
        draw(encoder, readsAll);
    });
    require(tileWidth && tileHeight, @"the pass has tiles of %dx%d", tileWidth, tileHeight);
    expectPixels(image, @"alias_implicit_imageblock", ^Color(int x, int y) {
        const int ox = x / tileWidth * tileWidth + tileWidth - 1 - x % tileWidth;
        const int oy = y / tileHeight * tileHeight + tileHeight - 1 - y % tileHeight;
        return {float(ox), float(oy), float(x + 3 + 18), float(9 + 12)};
    });

    // 3. Partial alias from color(1): unaliased color(0) stays intact alongside explicit imageblock, single-sample and MSAA + layers.
    const std::vector<MTLPixelFormat> two{MTLPixelFormatRGBA32Float, MTLPixelFormatRGBA32Float};
    for (NSUInteger samples : {1ul, 4ul}) {
        if (samples > 1 && ![device supportsTextureSampleCount:samples]) continue;
        const NSUInteger layers = samples > 1 ? 2 : 1;
        id<MTLRenderPipelineState> writes = drawing(functions, @"write_partial", two, false, samples);
        id<MTLRenderPipelineState> combines = tilePipeline(functions, @"combine_partial", two, true, samples);
        id<MTLRenderPipelineState> reads = drawing(functions, @"read_partial", two, false, samples);
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.renderTargetArrayLength = layers;
        pass.imageblockSampleLength = std::max({writes.imageblockSampleLength, combines.imageblockSampleLength, reads.imageblockSampleLength});
        id<MTLTexture> c0;
        if (samples == 1) {
            c0 = target(across, down);
            pass.colorAttachments[0].texture = c0;
            pass.colorAttachments[1].texture = memoryless(across, down, MTLPixelFormatRGBA32Float);
        } else {
            MTLTextureDescriptor *d = textureDescriptor(MTLPixelFormatRGBA32Float, across, down);
            d.textureType = MTLTextureType2DMultisampleArray;
            d.sampleCount = samples;
            d.arrayLength = layers;
            c0 = texture(d);
            pass.colorAttachments[0].texture = c0;
            MTLTextureDescriptor *m = [d copy];
            m.usage = MTLTextureUsageRenderTarget;
            m.storageMode = MTLStorageModeMemoryless;
            pass.colorAttachments[1].texture = texture(m);
        }
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[1].loadAction = MTLLoadActionDontCare;
        pass.colorAttachments[1].storeAction = MTLStoreActionDontCare;
        render(pass, ^(id<MTLRenderCommandEncoder> encoder) {
            [encoder setRenderPipelineState:writes];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:layers];
            dispatchTiles(encoder, combines);
            [encoder setRenderPipelineState:reads];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:layers];
        });
        if (samples == 1) {
            expectPixels(c0, @"alias_implicit_imageblock_color(1), 1 sample", ^Color(int x, int y) {
                return {float(x + 10), float(y + 20), float(1 + 1000), float(2)};
            });
            continue;
        }
        id<MTLBuffer> out = buffer(across * down * layers * samples * sizeof(Color));
        dispatch(kernel(functions, @"read_ms"), MTLSizeMake(across, down, layers), ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setTexture:c0 atIndex:0];
            [encoder setBuffer:out offset:0 atIndex:0];
        });
        std::vector<Color> got(contents<Color>(out), contents<Color>(out) + across * down * layers * samples);
        const int each = int(samples);
        expectPixels(got, across * each, @"alias_implicit_imageblock_color(1), 4 samples x 2 layers", ^Color(int at, int y) {
            const int sample = at % each, x = at / each, layer = y / down, py = y % down;
            return {float(x + 10), float(py + 20), float(sample + (sample + 1) + layer * 100 + sample + 1000), float(layer + (layer + 2))};
        });
    }
}

PARTNER(aliasedAgain) {
    aliased();
    channel.send(1);
}
PARTNER(cornerAgain) {
    corner();
    channel.send(1);
}
PARTNER(tradeAgain) {
    trade();
    channel.send(1);
}
PARTNER(deferAgain) {
    defer();
    channel.send(1);
}

PARTNER(everySampleAgain) {
    everySample();
    channel.send(1);
}
PARTNER(packedAgain) {
    packed();
    channel.send(1);
}

}  // namespace

CASE("tile.samples-and-layers", 60) {
    everySample();
    again("everySampleAgain");
}

CASE("tile.packed-formats", 60) {
    packed();
    again("packedAgain");
}

CASE("tile.imageblock", 60) {
    trade();
    again("tradeAgain");
}

CASE("tile.explicit-imageblock", 60) {
    defer();
    again("deferAgain");
}

CASE("tile.aliased-imageblock", 60) {
    aliased();
    again("aliasedAgain");
}

CASE("tile.threadgroup-memory") {
    // What each tile keeps: one function empties it, a second fills it, and the fragments of two draws read other parts of it.
    id<MTLLibrary> functions = library([everywhere stringByAppendingString:@R"metal(
struct Pixel { float4 color [[color(0)]]; };
fragment float4 number(float4 position [[position]]) { return float4(uint(position.x) * 3 + uint(position.y) * 7, 0, 0, 0); }
kernel void empty(threadgroup uint *all [[threadgroup(1)]], uint index [[thread_index_in_threadgroup]]) {
    if (index < 12) all[index] = 0;
}
kernel void gather(imageblock<Pixel, imageblock_layout_implicit> block, threadgroup atomic_uint *sums [[threadgroup(0)]],
                   threadgroup atomic_uint *most [[threadgroup(2)]], ushort2 at [[thread_position_in_threadgroup]]) {
    threadgroup uint own[1024];                        // beside it
    const uint value = uint(block.read(at).color.x), index = at.y * 32 + at.x;
    own[index] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_add_explicit(&sums[at.x & 1], own[index ^ 1], memory_order_relaxed);
    atomic_fetch_max_explicit(most, value, memory_order_relaxed);
}
fragment float4 show(const threadgroup uint *part [[threadgroup(3)]]) { return float4(0, part[0], part[1], 1); }
)metal"]);
    const std::vector<MTLPixelFormat> formats{MTLPixelFormatRGBA32Float};
    id<MTLRenderPipelineState> numbers = drawing(functions, @"number", formats), shows = drawing(functions, @"show", formats);
    id<MTLRenderPipelineState> empties = tilePipeline(functions, @"empty", formats), gathers = tilePipeline(functions, @"gather", formats);
    id<MTLTexture> image = target(640, 480);
    MTLRenderPassDescriptor *pass = passTo(image);
    pass.tileWidth = pass.tileHeight = 32;
    pass.threadgroupMemoryLength = 48;
    render(pass, ^(id<MTLRenderCommandEncoder> encoder) {
        draw(encoder, numbers);
        [encoder setThreadgroupMemoryLength:48 offset:0 atIndex:1];
        dispatchTiles(encoder, empties);
        [encoder setThreadgroupMemoryLength:16 offset:16 atIndex:0];
        [encoder setThreadgroupMemoryLength:16 offset:32 atIndex:2];
        dispatchTiles(encoder, gathers);
        dispatchTiles(encoder, gathers);
        for (NSUInteger half = 0; half < 2; half++) {
            [encoder setScissorRect:{320 * half, 0, 320, 480}];
            [encoder setThreadgroupMemoryLength:16 offset:16 + 16 * half atIndex:3];
            draw(encoder, shows);
        }
    });
    expectPixels(image, @"sums on the left, the greatest on the right", ^Color(int x, int y) {
        const int left = x / 32 * 32, top = y / 32 * 32;
        if (x >= 320) return {0, float((left + 31) * 3 + (top + 31) * 7), 0, 1};
        int sums[2] = {};
        for (int j = 0; j < 32; j++)
            for (int i = 0; i < 32; i++) sums[~i & 1] += 2 * ((left + i) * 3 + (top + j) * 7);
        return {0, float(sums[0]), float(sums[1]), 1};
    });
}

CASE("tile.indirect-commands") {
    // The draws on both sides of a tile function are commands: what they keep in a pixel and in its tile is the pass's.
    id<MTLLibrary> functions = library([everywhere stringByAppendingString:@R"metal(
struct Kept { uint number [[raster_order_group(0)]]; };
struct Placed { Kept kept [[imageblock_data]]; };
fragment Placed place(float4 position [[position]]) { return {{uint(position.x) * 3 + uint(position.y) * 7}}; }
kernel void gather(imageblock<Kept, imageblock_layout_explicit> block, threadgroup atomic_uint *most [[threadgroup(0)]],
                   ushort2 at [[thread_position_in_threadgroup]]) {
    if (all(at == 0)) atomic_store_explicit(most, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup_imageblock Kept *one = block.data(at);
    atomic_fetch_max_explicit(most, one->number, memory_order_relaxed);
    one->number += 5;
}
fragment float4 show(Kept kept [[imageblock_data]], const threadgroup uint *most [[threadgroup(0)]]) { return float4(kept.number, *most, 0, 1); }
)metal"]);
    id<MTLRenderPipelineState> draws[2], gathers = tilePipeline(functions, @"gather", {MTLPixelFormatRGBA32Float});
    MTLIndirectCommandBufferDescriptor *descriptor = [MTLIndirectCommandBufferDescriptor new];
    descriptor.commandTypes = MTLIndirectCommandTypeDraw;
    descriptor.inheritBuffers = YES;
    descriptor.inheritPipelineState = NO;
    id<MTLIndirectCommandBuffer> commands = [device newIndirectCommandBufferWithDescriptor:descriptor maxCommandCount:2 options:MTLResourceStorageModeShared];
    require(commands, @"no indirect command buffer");
    for (NSUInteger i = 0; i < 2; i++) {
        MTLRenderPipelineDescriptor *one = renderDescriptor(functions);
        one.fragmentFunction = function(functions, i ? @"show" : @"place");
        one.supportIndirectCommandBuffers = YES;
        draws[i] = pipeline(one);
        id<MTLIndirectRenderCommand> command = [commands indirectRenderCommandAtIndex:i];
        [command setRenderPipelineState:draws[i]];
        [command drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:0];
    }
    id<MTLTexture> image = target(640, 480);
    MTLRenderPassDescriptor *pass = passTo(image);
    pass.tileWidth = pass.tileHeight = 32;
    pass.threadgroupMemoryLength = 16;
    pass.imageblockSampleLength = std::max({draws[0].imageblockSampleLength, draws[1].imageblockSampleLength, gathers.imageblockSampleLength});
    render(pass, ^(id<MTLRenderCommandEncoder> encoder) {
        [encoder setThreadgroupMemoryLength:16 offset:0 atIndex:0];
        [encoder executeCommandsInBuffer:commands withRange:NSMakeRange(0, 1)];
        dispatchTiles(encoder, gathers);
        [encoder executeCommandsInBuffer:commands withRange:NSMakeRange(1, 1)];
    });
    expectPixels(image, @"each pixel's number, and the greatest of its tile", ^Color(int x, int y) {
        return {float(x * 3 + y * 7 + 5), float((x / 32 * 32 + 31) * 3 + (y / 32 * 32 + 31) * 7), 0, 1};
    });
}

CASE("tile.memoryless") {
    // What such functions are for: two images that never leave the pass, and a light over them. Tiles of 16x16.
    id<MTLLibrary> functions = library([everywhere stringByAppendingString:@R"metal(
struct Surface {
    half4 albedo [[color(1)]];
    float4 normal [[color(2)]];
};
struct Pixel {
    float4 color [[color(0)]];
    half4 albedo [[color(1)]];
    float4 normal [[color(2)]];
};
fragment Surface surface(float4 position [[position]]) { return {half4(1, 0.5, 0.25, 1), float4(position.xy, 2, 1)}; }
kernel void light(imageblock<Pixel, imageblock_layout_implicit> block, constant float4 &tint [[buffer(3)]],
                  ushort2 at [[thread_position_in_threadgroup]]) {
    Pixel pixel = block.read(at);
    pixel.color += float4(pixel.albedo) * pixel.normal * tint;
    block.write(pixel, at);
}
)metal"]);
    const std::vector<MTLPixelFormat> formats{MTLPixelFormatRGBA32Float, MTLPixelFormatRGBA16Float, MTLPixelFormatRGBA32Float};
    id<MTLRenderPipelineState> surfaces = drawing(functions, @"surface", formats), light = tilePipeline(functions, @"light", formats);
    id<MTLTexture> image = target(300, 200);
    MTLRenderPassDescriptor *pass = passTo(image, MTLClearColorMake(1, 1, 1, 1));
    pass.tileWidth = pass.tileHeight = 16;
    for (NSUInteger i = 1; i < 3; i++) {
        pass.colorAttachments[i].texture = memoryless(300, 200, formats[i]);
        pass.colorAttachments[i].loadAction = MTLLoadActionClear;
        pass.colorAttachments[i].storeAction = MTLStoreActionDontCare;
    }
    render(pass, ^(id<MTLRenderCommandEncoder> encoder) {
        expect(encoder.tileWidth == 16 && encoder.tileHeight == 16, @"tiles of %lux%lu", encoder.tileWidth, encoder.tileHeight);
        draw(encoder, surfaces);
        const float tints[2][4] = {{1, 1, 1, 0}, {0, 2, 4, 1}};
        for (int i = 0; i < 2; i++) {
            [encoder setTileBytes:tints[i] length:16 atIndex:3];
            dispatchTiles(encoder, light);
        }
    });
    expectPixels(image, @"lit twice", ^Color(int x, int y) { return {1 + x + 0.5f, 1 + 1.5f * (y + 0.5f), 1 + 2.5f, 2}; });
}

CASE("tile.same-pipeline") {
    // The draws in front of a tile function and behind it share a pipeline, whose fragments take what the vertices say.
    id<MTLLibrary> functions = library(@R"metal(
struct Corner { float4 position [[position]]; float2 at; };
struct Pixel { float4 color [[color(0)]]; };
vertex Corner v(uint id [[vertex_id]]) { return {cover(id), cover(id).xy}; }
fragment float4 say(Corner in [[stage_in]]) { return float4(in.at, 1, 1); }
kernel void scale(imageblock<Pixel, imageblock_layout_implicit> block, ushort2 at [[thread_position_in_threadgroup]]) {
    Pixel pixel = block.read(at);
    pixel.color *= 4;
    block.write(pixel, at);
}
)metal");
    id<MTLRenderPipelineState> says = drawing(functions, @"say", {MTLPixelFormatRGBA32Float}, true);
    id<MTLRenderPipelineState> scales = tilePipeline(functions, @"scale", {MTLPixelFormatRGBA32Float});
    for (int i = 0; i < 20; i++) {
        id<MTLTexture> image = target(width, height);
        render(passTo(image), ^(id<MTLRenderCommandEncoder> encoder) {
            draw(encoder, says);
            dispatchTiles(encoder, scales);
            draw(encoder, says);
        });
        expectPixels(image, @"said twice", ^Color(int x, int y) { return {5 * (2 * (x + 0.5f) / width - 1), 5 * (1 - 2 * (y + 0.5f) / height), 5, 5}; }, 1e-3f);
    }
}

CASE("tile.draws-in-a-corner", 60) {
    corner();
    again("cornerAgain");
}

CASE("tile.reduction") {
    // Fewer threads than pixels: each adds up a square of them, and the group its threads, in threadgroup memory.
    id<MTLLibrary> functions = library([everywhere stringByAppendingString:@R"metal(
struct Pixel { uint value [[color(0)]]; };
fragment uint number(float4 position [[position]]) { return uint(position.y) * 256 + uint(position.x); }
kernel void run(imageblock<Pixel, imageblock_layout_implicit> block, device uint *sums [[buffer(0)]],
                ushort2 at [[thread_position_in_threadgroup]], ushort2 threads [[threads_per_threadgroup]],
                uint index [[thread_index_in_threadgroup]], uint2 tile [[threadgroup_position_in_grid]],
                uint2 tiles [[threadgroups_per_grid]]) {
    threadgroup atomic_uint sum;
    if (!index) atomic_store_explicit(&sum, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ushort2 square = ushort2(block.get_width(), block.get_height()) / threads;
    uint own = 0;
    for (ushort y = 0; y < square.y; y++)
        for (ushort x = 0; x < square.x; x++) own += block.read(ushort2(at * square + ushort2(x, y))).value;
    atomic_fetch_add_explicit(&sum, own, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!index) sums[tile.y * tiles.x + tile.x] = atomic_load_explicit(&sum, memory_order_relaxed);
}
)metal"]);
    id<MTLRenderPipelineState> numbers = drawing(functions, @"number", {MTLPixelFormatR32Uint});
    id<MTLRenderPipelineState> sums = tilePipeline(functions, @"run", {MTLPixelFormatR32Uint}, false);
    id<MTLTexture> image = target(256, 128, MTLPixelFormatR32Uint);
    for (MTLSize side : {MTLSizeMake(32, 32, 1), MTLSizeMake(32, 16, 1), MTLSizeMake(16, 16, 1)}) {
        id<MTLBuffer> out = buffer(sizeof(uint32_t) * 1024);
        MTLRenderPassDescriptor *pass = passTo(image);
        pass.tileWidth = side.width;
        pass.tileHeight = side.height;
        render(pass, ^(id<MTLRenderCommandEncoder> encoder) {
            draw(encoder, numbers);
            [encoder setTileBuffer:out offset:0 atIndex:0];
            [encoder setRenderPipelineState:sums];
            [encoder dispatchThreadsPerTile:MTLSizeMake(8, 8, 1)];
        });
        const uint32_t tilesAcross = 256 / side.width;
        for (uint32_t i = 0; i < tilesAcross * (128 / side.height); i++) {
            uint32_t want = 0, column = i % tilesAcross * side.width, row = i / tilesAcross * side.height;
            for (uint32_t y = row; y < row + side.height; y++)
                for (uint32_t x = column; x < column + side.width; x++) want += y * 256 + x;
            if (contents<uint32_t>(out)[i] != want)
                return mismatch(@"tile %u of %lux%lu adds up to %u, not %u", i, side.width, side.height, contents<uint32_t>(out)[i], want);
        }
    }
}

namespace {

NSString *const steps = @R"metal(
struct Pixel { float4 color [[color(0)]]; };
fragment float4 f() { return float4(1); }
kernel void run(imageblock<Pixel, imageblock_layout_implicit> block, constant float2 &step [[buffer(0)]],
                ushort2 at [[thread_position_in_threadgroup]]) {
    Pixel pixel = block.read(at);
    pixel.color = pixel.color * step.x + step.y;
    block.write(pixel, at);
}
)metal";

}  // namespace

CASE("tile.parallel-encoders") {
    // Every encoder of the pass has tile functions of its own, and they run in the encoders' order.
    id<MTLLibrary> functions = library([everywhere stringByAppendingString:steps]);
    id<MTLRenderPipelineState> adds = drawing(functions, @"f", {MTLPixelFormatRGBA32Float}, true);
    id<MTLRenderPipelineState> step = tilePipeline(functions, @"run", {MTLPixelFormatRGBA32Float});
    id<MTLTexture> image = target(width, height);
    submit(^(id<MTLCommandBuffer> commands) {
        id<MTLParallelRenderCommandEncoder> parallel = [commands parallelRenderCommandEncoderWithDescriptor:passTo(image)];
        id<MTLRenderCommandEncoder> encoders[3];
        for (auto &encoder : encoders) encoder = [parallel renderCommandEncoder];
        for (int i = 2; i >= 0; i--) {
            draw(encoders[i], adds);
            [encoders[i] setTileBytes:(const float[]){2, float(i)} length:8 atIndex:0];
            dispatchTiles(encoders[i], step);
            [encoders[i] endEncoding];
        }
        [parallel endEncoding];
    });
    // ((0 + 1) * 2 + 0 + 1) * 2 + 1 = 7, and (7 + 1) * 2 + 2
    expectPixels(image, @"three times", ^Color(int, int) { return {18, 18, 18, 18}; });
}

CASE("tile.metal-4") {
    // A pass in two command buffers, with a tile function in either.
    id<MTLLibrary> functions = library([everywhere stringByAppendingString:steps]);
    tilePipeline(functions, @"run", {MTLPixelFormatRGBA32Float});
    MTL4TileRenderPipelineDescriptor *descriptor = [MTL4TileRenderPipelineDescriptor new];
    descriptor.tileFunctionDescriptor = named(functions, @"run");
    descriptor.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
    descriptor.threadgroupSizeMatchesTileSize = YES;
    NSError *error;
    id<MTLRenderPipelineState> step = [metal4().compiler newRenderPipelineStateWithDescriptor:descriptor compilerTaskOptions:nil error:&error];
    require(step, @"no pipeline: %@", error.localizedDescription);
    id<MTLRenderPipelineState> sheet = made(render4(functions));
    id<MTLTexture> image = used(target(width, height));
    std::vector<id<MTL4CommandBuffer>> both;
    for (int i = 0; i < 2; i++) {
        id<MTL4ArgumentTable> arguments = table(1);
        [arguments setAddress:usedBuffer(std::vector<float>{2, float(i)}).gpuAddress atIndex:0];
        both.push_back(recorded(^(id<MTL4CommandBuffer> commands) {
            MTL4RenderEncoderOptions half = i ? MTL4RenderEncoderOptionResuming : MTL4RenderEncoderOptionSuspending;
            id<MTL4RenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:onto(image) options:half];
            [encoder setRenderPipelineState:sheet];
            if (!i) [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [encoder setArgumentTable:arguments atStages:MTLRenderStageTile];
            [encoder setRenderPipelineState:step];
            [encoder dispatchThreadsPerTile:MTLSizeMake(encoder.tileWidth, encoder.tileHeight, 1)];
            [encoder endEncoding];
        }));
    }
    commit(both);
    expectPixels(image, @"twice", ^Color(int, int) { return {5, 5, 5, 5}; });
}
