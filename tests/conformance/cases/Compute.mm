// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "../Gpu.h"
#import "../Metal4.h"

namespace {

std::vector<uint32_t> numbers(size_t count, uint32_t from = 0) {
    std::vector<uint32_t> values(count);
    for (size_t i = 0; i < count; i++) values[i] = from + uint32_t(i);
    return values;
}

void expectWords(NSString *what, id<MTLBuffer> buffer, size_t count, uint32_t (^wanted)(uint32_t)) {
    const uint32_t *words = contents<uint32_t>(buffer);
    for (uint32_t i = 0; i < count; i++)
        if (words[i] != wanted(i)) return mismatch(@"%@: word %u is %u, not %u", what, i, words[i], wanted(i));
}

}  // namespace

CASE("compute.thread-positions") {
    // Grids that are not whole threadgroups, in one, two and three dimensions: each thread runs once and knows where it is.
    id<MTLComputePipelineState> state = kernel(@R"metal(
kernel void run(device atomic_uint *runs [[buffer(0)]], device atomic_uint &wrong [[buffer(1)]], constant uint3 *asked [[buffer(2)]],
                uint3 at [[thread_position_in_grid]], uint3 inGroup [[thread_position_in_threadgroup]],
                uint index [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]], uint3 grid [[threads_per_grid]],
                uint3 groupSize [[threads_per_threadgroup]], uint3 fullSize [[dispatch_threads_per_threadgroup]],
                uint3 groups [[threadgroups_per_grid]]) {
    uint3 size = asked[0], full = asked[1];
    // The specification does not say whether the index of a thread in a group at the edge counts by the size asked for or the group's own.
    uint byOwn = (inGroup.z * groupSize.y + inGroup.y) * groupSize.x + inGroup.x, byFull = (inGroup.z * full.y + inGroup.y) * full.x + inGroup.x;
    atomic_fetch_add_explicit(&runs[(at.z * size.y + at.y) * size.x + at.x], 1, memory_order_relaxed);
    bool good = all(grid == size) && all(fullSize == full) && all(at == group * full + inGroup) && all(inGroup < groupSize) &&
                all(groupSize == min(full, size - group * full)) && all(groups == (size + full - 1) / full) &&
                (index == byOwn || index == byFull);
    if (!good) atomic_fetch_add_explicit(&wrong, 1, memory_order_relaxed);
}
)metal");
    const MTLSize shapes[][2] = {{{1000, 1, 1}, {64, 1, 1}}, {{1, 1, 1}, {64, 1, 1}}, {{64, 64, 1}, {8, 8, 1}}, {{50, 33, 1}, {16, 8, 1}},
                                 {{7, 9, 11}, {4, 4, 4}},    {{130, 1, 3}, {128, 1, 2}}};
    for (auto &shape : shapes) {
        MTLSize size = shape[0], group = shape[1];
        size_t count = size.width * size.height * size.depth;
        id<MTLBuffer> runs = buffer(count * 4), wrong = buffer(4);
        compute(^(id<MTLComputeCommandEncoder> encoder) {
            simd_uint3 asked[] = {{uint32_t(size.width), uint32_t(size.height), uint32_t(size.depth)},
                                  {uint32_t(group.width), uint32_t(group.height), uint32_t(group.depth)}};
            [encoder setComputePipelineState:state];
            [encoder setBuffer:runs offset:0 atIndex:0];
            [encoder setBuffer:wrong offset:0 atIndex:1];
            [encoder setBytes:asked length:sizeof asked atIndex:2];
            [encoder dispatchThreads:size threadsPerThreadgroup:group];
        });
        NSString *what = [NSString stringWithFormat:@"%lux%lux%lu by %lux%lux%lu", size.width, size.height, size.depth, group.width, group.height,
                                                    group.depth];
        expectWords([what stringByAppendingString:@", runs"], runs, count, ^uint32_t(uint32_t) { return 1; });
        expect(!contents<uint32_t>(wrong)[0], @"%@: %u threads are told a wrong position or size", what, contents<uint32_t>(wrong)[0]);
    }
}

CASE("compute.whole-threadgroups") {
    id<MTLComputePipelineState> state = kernel(@R"metal(
kernel void run(device uint *out [[buffer(0)]], uint2 at [[thread_position_in_grid]], uint2 groups [[threadgroups_per_grid]]) {
    out[at.y * 40 + at.x] += at.y * 1000 + at.x + groups.x * 100000 + groups.y * 1000000;
}
)metal");
    id<MTLBuffer> out = buffer(40 * 12 * 4);
    compute(^(id<MTLComputeCommandEncoder> encoder) {
        [encoder setComputePipelineState:state];
        [encoder setBuffer:out offset:0 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(5, 3, 1) threadsPerThreadgroup:MTLSizeMake(8, 4, 1)];
    });
    expectWords(@"5x3 groups", out, 40 * 12, ^uint32_t(uint32_t i) { return i / 40 * 1000 + i % 40 + 3500000; });
}

CASE("compute.constant-tables") {
    // Tables with the addresses of others, two deep. One with its own address has Apple's compiler run without an end.
    id<MTLComputePipelineState> state = kernel(@R"metal(
constant uint line[] = {5, 6}, square[] = {11, 12, 13, 14};
struct Shape { uint count; constant uint *points; };
constant Shape shapes[] = {{2, line}, {3, square + 1}, {0, nullptr}};
struct Drawing { uint count; constant Shape *shapes; };
constant Drawing drawings[] = {{2, shapes}, {1, shapes + 1}, {1, shapes + 2}};
kernel void run(device uint *out [[buffer(0)]], uint at [[thread_position_in_grid]]) {
    uint sum = 0;
    for (uint i = 0; i < drawings[at].count; i++) {
        Shape shape = drawings[at].shapes[i];
        for (uint j = 0; j < shape.count; j++) sum = sum * 3 + shape.points[j];
    }
    out[at] = sum;
}
)metal");
    id<MTLBuffer> out = buffer(12);
    compute(^(id<MTLComputeCommandEncoder> encoder) {
        [encoder setComputePipelineState:state];
        [encoder setBuffer:out offset:0 atIndex:0];
        [encoder dispatchThreads:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(3, 1, 1)];
    });
    expectWords(@"sums", out, 3, ^uint32_t(uint32_t i) { return i == 0 ? 21 * 27 + 161 : i == 1 ? 161 : 0; });
}

// Pointers that lead to a table or to a buffer: one of the two, out of a structure, and from the one into the other.
CASE("compute.constant-tables-or-buffers") {
    id<MTLComputePipelineState> state = kernel(@R"metal(
constant uint table[] = {5, 6, 7};
struct Source { constant uint *words; uint at; };
__attribute__((noinline)) Source source(constant uint *bound, uint at) { return {at % 2 ? bound : table, at / 2 % 3}; }
kernel void run(constant uint *bound [[buffer(0)]], device uint *out [[buffer(1)]], uint at [[thread_position_in_grid]]) {
    constant uint *some = at % 2 ? bound : table, *next = table;
    Source other = source(bound, at);
    uint sum = 0;
    for (uint i = 0; i < 4; i++) {
        sum = sum * 100 + *next;
        next = i == at % 3 ? bound : next + 1;
    }
    out[at * 3] = some[at / 2 % 3];
    out[at * 3 + 1] = other.words[other.at];
    out[at * 3 + 2] = sum;
}
)metal");
    id<MTLBuffer> bound = buffer(std::vector<uint32_t>{21, 22, 23}), out = buffer(48 * 12);
    dispatch(state, MTLSizeMake(48, 1, 1), ^(id<MTLComputeCommandEncoder> encoder) {
        [encoder setBuffer:bound offset:0 atIndex:0];
        [encoder setBuffer:out offset:0 atIndex:1];
    });
    expectWords(@"words", out, 48 * 3, ^uint32_t(uint32_t i) {
        const uint32_t at = i / 3, sums[] = {5212223, 5062122, 5060721};
        return i % 3 == 2 ? sums[at % 3] : at / 2 % 3 + (at % 2 ? 21 : 5);
    });
}

// The memory of a reference is there where the function is called, which is no promise for threads that do not call it.
CASE("compute.references-behind-a-condition") {
    id<MTLComputePipelineState> state = kernel(@R"metal(
struct Options { uint4 others[32], gain; };
struct Arguments { constant Options *options; };
__attribute__((noinline)) uint4 gained(constant Options &options, uint at) { return options.gain * at; }
kernel void run(constant Arguments &arguments [[buffer(0)]], device uint4 *out [[buffer(1)]], uint at [[thread_position_in_grid]]) {
    out[at] = arguments.options ? gained(*arguments.options, at) : uint4(at);
}
)metal");
    std::vector<uint32_t> values(33 * 4, 1);
    for (uint32_t i = 0; i < 4; i++) values[32 * 4 + i] = i + 2;
    id<MTLBuffer> options = buffer(values), out = buffer(64 * 16);
    for (bool present : {false, true}) {
        id<MTLBuffer> arguments = buffer(std::vector<uint64_t>{present ? options.gpuAddress : 0});
        dispatch(state, MTLSizeMake(64, 1, 1), ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:arguments offset:0 atIndex:0];
            [encoder setBuffer:out offset:0 atIndex:1];
            [encoder useResource:options usage:MTLResourceUsageRead];
        });
        expectWords(present ? @"options" : @"none", out, 64 * 4, ^uint32_t(uint32_t i) { return i / 4 * (present ? i % 4 + 2 : 1); });
    }
}

// Metal has no limit to them, while Vulkan's is 65535: a compiler that knows a position to be short multiplies its low half only.
CASE("compute.many-threadgroups") {
    id<MTLComputePipelineState> state = kernel(@R"metal(
kernel void run(device uint *out [[buffer(0)]], constant uint4 &stride [[buffer(1)]], uint3 group [[threadgroup_position_in_grid]],
                uint3 at [[thread_position_in_grid]], uint3 groups [[threadgroups_per_grid]], uint index [[thread_index_in_threadgroup]]) {
    uint3 far = group * stride.xyz;
    if (index == 0) out[far.x + far.y + far.z] += (groups.x * stride.w + groups.y * stride.w + groups.z * stride.w) + at.x + at.y + at.z;
}
)metal");
    constexpr uint32_t many = 65840, stride = 3;
    for (int axis = 0; axis < 3; axis++) {
        id<MTLBuffer> out = buffer(many * stride * 4);
        compute(^(id<MTLComputeCommandEncoder> encoder) {
            const simd_uint4 strides = {stride, stride, stride, 7};
            [encoder setComputePipelineState:state];
            [encoder setBuffer:out offset:0 atIndex:0];
            [encoder setBytes:&strides length:sizeof strides atIndex:1];
            [encoder dispatchThreadgroups:MTLSizeMake(axis == 0 ? many : 1, axis == 1 ? many : 1, axis == 2 ? many : 1)
                    threadsPerThreadgroup:MTLSizeMake(2, 2, 1)];
        });
        expectWords([NSString stringWithFormat:@"%u threadgroups along %c", many, "xyz"[axis]], out, many * stride,
                    ^uint32_t(uint32_t i) { return i % stride ? 0 : (many + 2) * 7 + i / stride * (axis == 2 ? 1 : 2); });
    }
}

CASE("compute.threadgroup-memory") {
    // Memory the function declares and memory the encoder gives, at the size the device promises.
    id<MTLComputePipelineState> state = kernel(@R"metal(
kernel void run(device uint *out [[buffer(0)]], threadgroup uint *given [[threadgroup(0)]], threadgroup uint2 *more [[threadgroup(3)]],
                uint at [[thread_position_in_grid]], uint local [[thread_position_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    threadgroup uint own[64];
    own[local] = at;
    given[local] = at * 2;
    more[local] = uint2(at * 3, group);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint other = 63 - local;
    out[at] = own[other] + given[other] + more[other].x + more[other].y * 1000000;
}
)metal");
    id<MTLBuffer> out = buffer(64 * 50 * 4);
    compute(^(id<MTLComputeCommandEncoder> encoder) {
        [encoder setComputePipelineState:state];
        [encoder setBuffer:out offset:0 atIndex:0];
        [encoder setThreadgroupMemoryLength:64 * 4 atIndex:0];
        [encoder setThreadgroupMemoryLength:64 * 8 atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake(50, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    });
    expectWords(@"reversed", out, 64 * 50, ^uint32_t(uint32_t i) { return (i / 64 * 64 + 63 - i % 64) * 6 + i / 64 * 1000000; });

    NSUInteger most = device.maxThreadgroupMemoryLength;
    require(most >= 32768, @"maxThreadgroupMemoryLength is %lu; every Mac has 32768", most);
    id<MTLComputePipelineState> filling = kernel(@R"metal(
kernel void run(device uint *out [[buffer(0)]], constant uint &words [[buffer(1)]], threadgroup uint *given [[threadgroup(0)]],
                uint local [[thread_position_in_threadgroup]], uint group [[threadgroup_position_in_grid]],
                uint threads [[threads_per_threadgroup]]) {
    for (uint i = local; i < words; i += threads) given[i] = i + group;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint wrong = 0;
    for (uint i = threads - 1 - local; i < words; i += threads) wrong += given[i] != i + group;
    out[group * threads + local] = wrong;
}
)metal");
    id<MTLBuffer> wrong = buffer(64 * 40 * 4);
    compute(^(id<MTLComputeCommandEncoder> encoder) {
        uint32_t words = uint32_t(most / 4);
        [encoder setComputePipelineState:filling];
        [encoder setBuffer:wrong offset:0 atIndex:0];
        [encoder setBytes:&words length:4 atIndex:1];
        [encoder setThreadgroupMemoryLength:most atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(40, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    });
    expectWords(@"wrong words in all of the threadgroup memory", wrong, 64 * 40, ^uint32_t(uint32_t) { return 0; });
}

CASE("compute.imageblocks") {
    // Outside of render passes: memory that a threadgroup has together, of which a member goes to a texture at once.
    id<MTLLibrary> functions = library(@R"metal(
struct Pixel {
    half4 color;
    float value;
    uint number;
};
kernel void run(imageblock<Pixel, imageblock_layout_explicit> block, texture2d<half, access::write> colors [[texture(0)]],
                texture2d<float, access::write> values [[texture(1)]], texture2d_array<uint, access::write> numbers [[texture(2)]],
                threadgroup uint *beside [[threadgroup(0)]], ushort2 at [[thread_position_in_threadgroup]],
                ushort2 threads [[threads_per_threadgroup]], ushort2 group [[threadgroup_position_in_grid]],
                ushort thread_index [[thread_index_in_threadgroup]]) {
    const ushort2 size = ushort2(block.get_width(), block.get_height()), corner = group * size;
    beside[thread_index] = 7;
    for (ushort y = at.y; y < size.y; y += threads.y)
        for (ushort x = at.x; x < size.x; x += threads.x) {
            threadgroup_imageblock Pixel *pixel = block.data(ushort2(x, y));
            pixel->color = half4(x, y, group.x, group.y);
            pixel->number = (corner.y + y) * 1000 + corner.x + x;
        }
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock | mem_flags::mem_threadgroup);
    for (ushort y = at.y; y < size.y; y += threads.y)
        for (ushort x = at.x; x < size.x; x += threads.x)
            block.data(ushort2(x, y))->value = block.data(size - 1 - ushort2(x, y))->number + beside[threads.x * threads.y - 1 - thread_index];
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    if (thread_index != 3) return;
    const threadgroup_imageblock Pixel *first = block.data(ushort2(0));
    colors.write(block.slice(first->color), corner);
    values.write(block.slice(first->value, ushort2(5, 3)), corner + 1);
    numbers.write(block.slice(first->number), corner, 1);
}
)metal");
    id<MTLComputePipelineState> state = kernel(functions);
    const NSUInteger reserved = [state imageblockMemoryLengthForDimensions:MTLSizeMake(32, 32, 1)];
    expect(reserved >= 32 * 32 * 16, @"imageblockMemoryLengthForDimensions says %lu bytes for 32 by 32 pixels of 16", reserved);
    auto check = [&](NSString *name, int side, void (^encode)(id<MTLTexture>, id<MTLTexture>, id<MTLTexture>)) {
        const int wide = 3 * side, high = 2 * side;
        MTLTextureDescriptor *layered = textureDescriptor(MTLPixelFormatR32Uint, NSUInteger(wide), NSUInteger(high), anyUse);
        layered.textureType = MTLTextureType2DArray;
        layered.arrayLength = 2;
        id<MTLTexture> image = texture(textureDescriptor(MTLPixelFormatRGBA16Float, NSUInteger(wide), NSUInteger(high), anyUse)), numbers = texture(layered),
                       values = texture(textureDescriptor(MTLPixelFormatR32Float, NSUInteger(wide), NSUInteger(high), anyUse));
        fill(values, std::vector<float>(size_t(wide * high), -1).data(), 4);
        encode(image, values, numbers);
        expectPixels(image, [name stringByAppendingString:@", colors"], ^Color(int x, int y) {
            return {float(x % side), float(y % side), float(x / side), float(y / side)};
        });
        expectPixels(values, [name stringByAppendingString:@", values"], ^Color(int x, int y) {
            const int cornerX = x / side * side, cornerY = y / side * side, inX = x - cornerX - 1, inY = y - cornerY - 1;
            const bool written = inX >= 0 && inX < 5 && inY >= 0 && inY < 3;
            return {written ? float((cornerY + side - 1 - inY) * 1000 + cornerX + side - 1 - inX + 7) : -1, 0, 0, 1};
        });
        expectPixels(colors(numbers, 0, 1), wide, [name stringByAppendingString:@", numbers"], ^Color(int x, int y) {
            return {float(y * 1000 + x), 0, 0, 1};
        });
    };
    for (NSUInteger side : {8, 32, 16})                    // the first has the size of the threadgroup
        check([NSString stringWithFormat:@"%lu by %lu pixels", side, side], int(side), ^(id<MTLTexture> image, id<MTLTexture> values, id<MTLTexture> numbers) {
            compute(^(id<MTLComputeCommandEncoder> encoder) {
                const id<MTLTexture> all[] = {image, values, numbers};
                [encoder setComputePipelineState:state];
                [encoder setTextures:all withRange:NSMakeRange(0, 3)];
                [encoder setThreadgroupMemoryLength:64 * 4 atIndex:0];
                if (side > 8) [encoder setImageblockWidth:side height:side];
                [encoder dispatchThreadgroups:MTLSizeMake(3, 2, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            });
        });
    if (![device supportsFamily:MTLGPUFamilyMetal4]) return;
    check(@"Metal 4", 32, ^(id<MTLTexture> image, id<MTLTexture> values, id<MTLTexture> numbers) {
        id<MTLComputePipelineState> state4 = made(named(functions, @"run"));
        id<MTL4ArgumentTable> arguments = table(0, 3);
        [arguments setTexture:used(image).gpuResourceID atIndex:0];
        [arguments setTexture:used(values).gpuResourceID atIndex:1];
        [arguments setTexture:used(numbers).gpuResourceID atIndex:2];
        run(^(id<MTL4CommandBuffer> commands) {
            id<MTL4ComputeCommandEncoder> encoder = [commands computeCommandEncoder];
            [encoder setComputePipelineState:state4];
            [encoder setArgumentTable:arguments];
            [encoder setThreadgroupMemoryLength:64 * 4 atIndex:0];
            [encoder setImageblockWidth:32 height:32];
            [encoder dispatchThreadgroups:MTLSizeMake(3, 2, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [encoder endEncoding];
        });
    });
}

CASE("compute.barriers-in-a-threadgroup") {
    // A ring: each round every thread adds what its neighbour had the round before.
    id<MTLComputePipelineState> state = kernel(@R"metal(
kernel void run(device uint *shared [[buffer(0)]], threadgroup uint *rings [[threadgroup(0)]],
                uint local [[thread_position_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    rings[local] = local;
    for (uint round = 0; round < 32; round++) {
        threadgroup uint *from = rings + (round & 1) * 128, *to = rings + (~round & 1) * 128;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        to[local] = from[(local + 1) % 128] + 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint *mine = shared + group * 128;
    mine[local] = rings[local];
    threadgroup_barrier(mem_flags::mem_device);
    if (local != 0) return;
    for (uint i = 0; i < 128; i++)                         // what the others wrote is there for one of them to see
        if (mine[i] != rings[i]) mine[127] = 1000000;
}
)metal");
    require(state.maxTotalThreadsPerThreadgroup >= 128, @"at most %lu threads in a group", state.maxTotalThreadsPerThreadgroup);
    id<MTLBuffer> shared = buffer(128 * 20 * 4);
    compute(^(id<MTLComputeCommandEncoder> encoder) {
        [encoder setComputePipelineState:state];
        [encoder setBuffer:shared offset:0 atIndex:0];
        [encoder setThreadgroupMemoryLength:2 * 128 * 4 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(20, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    });
    expectWords(@"after 32 rounds", shared, 128 * 20, ^uint32_t(uint32_t i) { return (i % 128 + 32) % 128 + 32; });
}

CASE("compute.atomics") {
    id<MTLComputePipelineState> state = kernel(@R"metal(
kernel void run(device atomic_uint *a [[buffer(0)]], device atomic_int *s [[buffer(1)]], device uint *seen [[buffer(2)]],
                threadgroup atomic_uint &local [[threadgroup(0)]], uint at [[thread_position_in_grid]],
                uint index [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    const memory_order relaxed = memory_order_relaxed;
    uint ticket = atomic_fetch_add_explicit(&a[0], 1, relaxed);
    seen[ticket] = 1;
    atomic_fetch_sub_explicit(&a[1], 2, relaxed);
    atomic_fetch_or_explicit(&a[2], 1u << (at % 32), relaxed);
    atomic_fetch_and_explicit(&a[3], ~(1u << (at % 16)), relaxed);
    atomic_fetch_xor_explicit(&a[4], at, relaxed);
    atomic_fetch_max_explicit(&a[5], at * 3, relaxed);
    atomic_fetch_min_explicit(&a[6], at + 5, relaxed);
    atomic_fetch_min_explicit(&s[0], int(at) - 500, relaxed);
    atomic_fetch_max_explicit(&s[1], -int(at) - 7, relaxed);
    uint old = atomic_load_explicit(&a[7], relaxed);      // adds at to a[7] the hard way
    while (!atomic_compare_exchange_weak_explicit(&a[7], &old, old + at, relaxed, relaxed)) {}
    if (at == 77) atomic_store_explicit(&a[8], 1234, relaxed);
    if (atomic_exchange_explicit(&a[9], 1, relaxed) == 0) atomic_fetch_add_explicit(&a[10], 1, relaxed);
    if (index == 0) atomic_store_explicit(&local, 0, relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_add_explicit(&local, index + 1, relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&local, relaxed) == threads * (threads + 1) / 2) atomic_fetch_add_explicit(&a[11], 1, relaxed);
}
)metal");
    constexpr uint32_t threads = 4096;
    id<MTLBuffer> words = buffer(std::vector<uint32_t>{0, 100000, 0, ~0u, 0, 0, ~0u, 0, 0, 0, 0, 0});
    id<MTLBuffer> integers = buffer(std::vector<int32_t>{0, -100000}), seen = buffer(threads * 4);
    compute(^(id<MTLComputeCommandEncoder> encoder) {
        [encoder setComputePipelineState:state];
        [encoder setBuffer:words offset:0 atIndex:0];
        [encoder setBuffer:integers offset:0 atIndex:1];
        [encoder setBuffer:seen offset:0 atIndex:2];
        [encoder setThreadgroupMemoryLength:16 atIndex:0];
        [encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    });
    const uint32_t sum = threads * (threads - 1) / 2;
    const uint32_t wanted[] = {threads, 100000 - 2 * threads, ~0u, 0xffff0000, 0, (threads - 1) * 3, 5, sum, 1234, 1, 1, threads};
    const char *names[] = {"add", "sub", "or", "and", "xor", "max", "min", "compare and exchange", "store", "exchange", "first to exchange",
                           "threadgroup add"};
    for (size_t i = 0; i < std::size(wanted); i++)
        expect(contents<uint32_t>(words)[i] == wanted[i], @"%s: %u, not %u", names[i], contents<uint32_t>(words)[i], wanted[i]);
    expect(contents<int32_t>(integers)[0] == -500, @"signed min: %d, not -500", contents<int32_t>(integers)[0]);
    expect(contents<int32_t>(integers)[1] == -7, @"signed max: %d, not -7", contents<int32_t>(integers)[1]);
    expectWords(@"tickets", seen, threads, ^uint32_t(uint32_t) { return 1; });
}

// Values that mostly differ in one of their halves alone.
CASE("compute.atomics-of-64-bits") {
    constexpr uint32_t threads = 8192, cells = 37;
    id<MTLBuffer> most = buffer(std::vector<uint64_t>(cells, 5)), least = buffer(std::vector<uint64_t>(cells, ~0ull - 5));
    dispatch(kernel(@R"metal(
kernel void run(device atomic_ulong *most [[buffer(0)]], device atomic_ulong *least [[buffer(1)]], uint at [[thread_position_in_grid]]) {
    uint mixed = at * 2654435761u;
    ulong value = ulong(mixed >> 30) << 32 | mixed * 40503u;
    atomic_max_explicit(&most[at % 37], value, memory_order_relaxed);
    atomic_min_explicit(&least[at % 37], value, memory_order_relaxed);
}
)metal"), MTLSizeMake(threads, 1, 1), ^(id<MTLComputeCommandEncoder> encoder) {
        [encoder setBuffer:most offset:0 atIndex:0];
        [encoder setBuffer:least offset:0 atIndex:1];
    });
    uint64_t wanted[2][cells];
    std::fill_n(wanted[0], cells, 5);
    std::fill_n(wanted[1], cells, ~0ull - 5);
    for (uint32_t at = 0; at < threads; at++) {
        const uint32_t mixed = at * 2654435761u;
        const uint64_t value = uint64_t(mixed >> 30) << 32 | mixed * 40503u;
        wanted[0][at % cells] = std::max(wanted[0][at % cells], value);
        wanted[1][at % cells] = std::min(wanted[1][at % cells], value);
    }
    for (uint32_t i = 0; i < cells; i++) {
        expect(contents<uint64_t>(most)[i] == wanted[0][i], @"max %u: %#llx, not %#llx", i, contents<uint64_t>(most)[i], wanted[0][i]);
        expect(contents<uint64_t>(least)[i] == wanted[1][i], @"min %u: %#llx, not %#llx", i, contents<uint64_t>(least)[i], wanted[1][i]);
    }
}

CASE("compute.indirect") {
    id<MTLLibrary> functions = library(@R"metal(
kernel void sizes(device uint *arguments [[buffer(0)]]) {
    arguments[4] = 7; arguments[5] = 3; arguments[6] = 2;
}
kernel void run(device atomic_uint *runs [[buffer(0)]], uint3 at [[thread_position_in_grid]], uint3 groups [[threadgroups_per_grid]]) {
    atomic_fetch_add_explicit(&runs[(at.z * 6 + at.y) * 56 + at.x], groups.x * 100 + groups.y * 10 + groups.z, memory_order_relaxed);
}
)metal");
    // The size comes from an earlier dispatch of the same encoder, into memory the CPU never sees.
    id<MTLComputePipelineState> sizes = kernel(functions, @"sizes"), counting = kernel(functions);
    id<MTLBuffer> arguments = buffer(64, MTLResourceStorageModePrivate), runs = buffer(56 * 6 * 2 * 4 + 64);
    compute(^(id<MTLComputeCommandEncoder> encoder) {
        [encoder setComputePipelineState:sizes];
        [encoder setBuffer:arguments offset:0 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [encoder setComputePipelineState:counting];
        [encoder setBuffer:runs offset:0 atIndex:0];
        [encoder dispatchThreadgroupsWithIndirectBuffer:arguments indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(8, 2, 1)];
    });
    expectWords(@"7x3x2 groups", runs, 56 * 6 * 2, ^uint32_t(uint32_t) { return 732; });
    expect(contents<uint32_t>(runs)[56 * 6 * 2] == 0, @"it ran past the end");
}

CASE("compute.dependent-dispatches") {
    // Serial dispatches see each other's writes without a word from the program, across encoders too, and with offsets that move.
    id<MTLComputePipelineState> state = kernel(@R"metal(
kernel void run(device const uint *from [[buffer(0)]], device uint *to [[buffer(1)]], uint at [[thread_position_in_grid]]) {
    to[at] = from[(at + 1) % 256] + 1;
}
)metal");
    id<MTLBuffer> buffers[] = {buffer(numbers(256)), buffer(256 * 4)};
    id<MTLBuffer> a = buffers[0], b = buffers[1];
    submit(^(id<MTLCommandBuffer> commands) {
        for (int part = 0; part < 4; part++) {
            id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
            [encoder setComputePipelineState:state];
            for (int i = 0; i < 50; i++) {
                [encoder setBuffer:i % 2 ? b : a offset:0 atIndex:0];
                [encoder setBuffer:i % 2 ? a : b offset:0 atIndex:1];
                [encoder dispatchThreads:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            [encoder endEncoding];
        }
    });
    expectWords(@"after 200 dispatches", a, 256, ^uint32_t(uint32_t i) { return (i + 200) % 256 + 200; });
}

CASE("compute.concurrent-with-barriers") {
    id<MTLComputePipelineState> state = kernel(@R"metal(
kernel void run(device uint *to [[buffer(0)]], device const uint *from [[buffer(1)]], uint at [[thread_position_in_grid]]) {
    to[at] = from[at] * 3 + 1;
}
)metal");
    constexpr uint32_t count = 20000;
    std::vector<id<MTLBuffer>> chain;
    for (int i = 0; i < 7; i++) chain.push_back(buffer(i ? std::vector<uint32_t>(count) : numbers(count)));
    submit(^(id<MTLCommandBuffer> commands) {
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        expect(encoder.dispatchType == MTLDispatchTypeConcurrent, @"the encoder is not concurrent");
        [encoder setComputePipelineState:state];
        for (size_t i = 0; i < 6; i++) {
            [encoder setBuffer:chain[i + 1] offset:0 atIndex:0];
            [encoder setBuffer:chain[i] offset:0 atIndex:1];
            [encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            if (i % 2) {
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                id<MTLResource> written[] = {chain[i + 1]};
                [encoder memoryBarrierWithResources:written count:1];
            }
        }
        [encoder endEncoding];
    });
    expectWords(@"after six dispatches", chain[6], count, ^uint32_t(uint32_t i) {
        uint32_t value = i;
        for (int step = 0; step < 6; step++) value = value * 3 + 1;
        return value;
    });
}

CASE("compute.quad-groups") {
    if (![device supportsFamily:MTLGPUFamilyMac2] && ![device supportsFamily:MTLGPUFamilyApple7]) refused(@"neither Mac2 nor Apple7");
    id<MTLComputePipelineState> state = kernel(@R"metal(
struct Lane { uint quad, lane, sum, across; };
kernel void run(device Lane *out [[buffer(0)]], uint at [[thread_position_in_grid]], uint quad [[quadgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_quadgroup]]) {
    out[at] = Lane{quad, lane, quad_sum(at), quad_shuffle(at, ushort(3 - lane))};
}
)metal");
    struct Lane {
        uint32_t quad, lane, sum, across;
    };
    id<MTLBuffer> out = buffer(64 * sizeof(Lane));
    compute(^(id<MTLComputeCommandEncoder> encoder) {
        [encoder setComputePipelineState:state];
        [encoder setBuffer:out offset:0 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    });
    const Lane *lanes = contents<Lane>(out);
    for (uint32_t i = 0; i < 64; i++) {
        uint32_t sum = 0, across = 0;
        for (uint32_t j = 0; j < 64; j++) {
            if (lanes[j].quad != lanes[i].quad) continue;
            sum += j;
            if (lanes[j].lane == 3 - lanes[i].lane) across = j;
        }
        require(lanes[i].sum == sum && lanes[i].across == across, @"thread %u: sum %u and shuffle %u, not %u and %u", i, lanes[i].sum,
                lanes[i].across, sum, across);
    }
}

namespace {

// A kernel that takes two numbers for its column and one for its row from two buffers with these strides, and writes them out.
id<MTLComputePipelineState> stageInputPipeline(NSUInteger acrossStride, NSUInteger downStride) {
    MTLComputePipelineDescriptor *descriptor = [MTLComputePipelineDescriptor new];
    descriptor.computeFunction = function(library(@R"metal(
struct In {
    float2 across [[attribute(0)]];
    uint down [[attribute(1)]];
};
kernel void run(In in [[stage_in]], device float4 *out [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    out[at.y * 8 + at.x] = float4(in.across, in.down, 1);
}
)metal"), @"run");
    descriptor.supportIndirectCommandBuffers = YES;
    MTLStageInputOutputDescriptor *input = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
    input.attributes[0].format = MTLAttributeFormatUShort2Normalized;
    input.attributes[1].format = MTLAttributeFormatUChar;
    input.attributes[1].bufferIndex = 1;
    input.layouts[0].stride = acrossStride;
    input.layouts[0].stepFunction = MTLStepFunctionThreadPositionInGridX;
    input.layouts[1].stride = downStride;
    input.layouts[1].stepFunction = MTLStepFunctionThreadPositionInGridY;
    descriptor.stageInputDescriptor = input;
    NSError *error;
    id<MTLComputePipelineState> state = [device newComputePipelineStateWithDescriptor:descriptor options:MTLPipelineOptionNone reflection:nil
                                                                                error:&error];
    require(state, @"no pipeline: %@", error.localizedDescription);
    return state;
}

}  // namespace

CASE("compute.stage-input") {
    // A kernel that takes its input through a stage-in descriptor, over a part of the grid.
    id<MTLComputePipelineState> state = stageInputPipeline(4, 1);
    std::vector<uint16_t> across;
    std::vector<uint8_t> down;
    for (uint16_t i = 0; i < 16; i++) across.push_back(uint16_t(i * 4000));
    for (uint8_t i = 0; i < 8; i++) down.push_back(uint8_t(i * 30));
    id<MTLBuffer> first = buffer(across), second = buffer(down);
    // Threads beyond the region have the attributes of its last one.
    for (MTLRegion region : {MTLRegionMake2D(0, 0, 8, 8), MTLRegionMake2D(3, 2, 4, 3)}) {
        id<MTLBuffer> out = buffer(64 * 16);
        compute(^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setComputePipelineState:state];
            [encoder setBuffer:first offset:0 atIndex:0];
            [encoder setBuffer:second offset:0 atIndex:1];
            [encoder setBuffer:out offset:0 atIndex:2];
            [encoder setStageInRegion:region];
            [encoder dispatchThreads:MTLSizeMake(8, 8, 1) threadsPerThreadgroup:MTLSizeMake(4, 4, 1)];
        });
        for (size_t i = 0; i < 64; i++) {
            const size_t x = region.origin.x + std::min(i % 8, region.size.width - 1), y = region.origin.y + std::min(i / 8, region.size.height - 1);
            Color got = contents<Color>(out)[i];
            Color want = {across[x * 2] / 65535.f, across[x * 2 + 1] / 65535.f, float(down[y]), 1};
            require(near(got, want, 1e-6f), @"thread (%zu, %zu) of the region at (%lu, %lu) is given %@, not %@", i % 8, i / 8, region.origin.x,
                    region.origin.y, text(got), text(want));
        }
    }

    // The same from the GPU, which gives each of two dispatches another region in one place.
    id<MTLComputePipelineState> says = kernel(@R"metal(
kernel void run(device uint *region [[buffer(0)]], constant uint *wanted [[buffer(1)]], uint at [[thread_position_in_grid]]) {
    region[at] = wanted[at];
}
)metal");
    const std::vector<uint32_t> regions = {5, 1, 0, 2, 6, 1, 1, 3, 0, 7, 1, 1};
    id<MTLBuffer> region = buffer(32, MTLResourceStorageModePrivate), wanted = buffer(regions), out = buffer(2 * 64 * 16);
    compute(^(id<MTLComputeCommandEncoder> encoder) {
        [encoder setStageInRegionWithIndirectBuffer:region indirectBufferOffset:8];
        for (NSUInteger i = 0; i < 2; i++) {
            [encoder setComputePipelineState:says];
            [encoder setBuffer:region offset:8 atIndex:0];
            [encoder setBuffer:wanted offset:i * 24 atIndex:1];
            [encoder dispatchThreads:MTLSizeMake(6, 1, 1) threadsPerThreadgroup:MTLSizeMake(6, 1, 1)];
            [encoder setComputePipelineState:state];
            [encoder setBuffer:first offset:0 atIndex:0];
            [encoder setBuffer:second offset:0 atIndex:1];
            [encoder setBuffer:out offset:i * 64 * 16 atIndex:2];
            [encoder dispatchThreads:MTLSizeMake(8, 8, 1) threadsPerThreadgroup:MTLSizeMake(4, 4, 1)];
        }
    });
    for (size_t i = 0; i < 128; i++) {
        const uint32_t *in = &regions[i / 64 * 6];
        const size_t x = in[0] + std::min(i % 8, size_t(in[3]) - 1), y = in[1] + std::min(i % 64 / 8, size_t(in[4]) - 1);
        const Color got = contents<Color>(out)[i], want = {across[x * 2] / 65535.f, across[x * 2 + 1] / 65535.f, float(down[y]), 1};
        require(near(got, want, 1e-6f), @"thread (%zu, %zu) of the GPU's region %zu is given %@, not %@", i % 8, i % 64 / 8, i / 64,
                text(got), text(want));
    }
}

CASE("compute.stage-input-strides") {
    // The same with strides that come with the buffers, from the encoder and from a command.
    id<MTLComputePipelineState> state = stageInputPipeline(MTLBufferLayoutStrideDynamic, MTLBufferLayoutStrideDynamic);
    std::vector<uint16_t> across;
    std::vector<uint8_t> down;
    for (uint16_t i = 0; i < 64; i++) across.push_back(uint16_t(i * 1000));
    for (uint8_t i = 0; i < 64; i++) down.push_back(uint8_t(i * 3));
    id<MTLBuffer> first = buffer(across), second = buffer(down);
    const auto check = [&](id<MTLBuffer> out, size_t acrossStride, size_t downStride, NSString *what) {
        for (size_t i = 0; i < 64; i++) {
            const size_t x = i % 8 * acrossStride / 2;
            const Color got = contents<Color>(out)[i], want = {across[x] / 65535.f, across[x + 1] / 65535.f, float(down[i / 8 * downStride]), 1};
            require(near(got, want, 1e-6f), @"%@: thread (%zu, %zu) is given %@, not %@", what, i % 8, i / 8, text(got), text(want));
        }
    };
    NSArray<id<MTLBuffer>> *outs = @[buffer(64 * 16), buffer(64 * 16), buffer(64 * 16)];
    MTLIndirectCommandBufferDescriptor *descriptor = [MTLIndirectCommandBufferDescriptor new];
    descriptor.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    descriptor.inheritBuffers = descriptor.inheritPipelineState = NO;
    descriptor.maxKernelBufferBindCount = 3;
    descriptor.supportDynamicAttributeStride = YES;
    id<MTLIndirectCommandBuffer> commands = [device newIndirectCommandBufferWithDescriptor:descriptor maxCommandCount:1 options:0];
    id<MTLIndirectComputeCommand> command = [commands indirectComputeCommandAtIndex:0];
    [command setComputePipelineState:state];
    [command setKernelBuffer:first offset:0 attributeStride:12 atIndex:0];
    [command setKernelBuffer:second offset:0 attributeStride:5 atIndex:1];
    [command setKernelBuffer:outs[2] offset:0 atIndex:2];
    [command setStageInRegion:MTLRegionMake2D(0, 0, 8, 8)];
    [command concurrentDispatchThreads:MTLSizeMake(8, 8, 1) threadsPerThreadgroup:MTLSizeMake(4, 4, 1)];
    compute(^(id<MTLComputeCommandEncoder> encoder) {
        [encoder setComputePipelineState:state];
        [encoder setStageInRegion:MTLRegionMake2D(0, 0, 8, 8)];
        [encoder setBuffer:first offset:0 attributeStride:4 atIndex:0];
        [encoder setBuffer:second offset:0 attributeStride:7 atIndex:1];
        [encoder setBuffer:outs[0] offset:0 atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(8, 8, 1) threadsPerThreadgroup:MTLSizeMake(4, 4, 1)];
        [encoder setBufferOffset:0 attributeStride:16 atIndex:0];
        [encoder setBuffer:outs[1] offset:0 atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(8, 8, 1) threadsPerThreadgroup:MTLSizeMake(4, 4, 1)];
        [encoder useResource:first usage:MTLResourceUsageRead];
        [encoder useResource:second usage:MTLResourceUsageRead];
        [encoder useResource:outs[2] usage:MTLResourceUsageWrite];
        [encoder executeCommandsInBuffer:commands withRange:NSMakeRange(0, 1)];
    });
    check(outs[0], 4, 7, @"strides 4 and 7");
    check(outs[1], 16, 7, @"strides 16 and 7");
    check(outs[2], 12, 5, @"a command's strides, 12 and 5");
}

CASE("compute.stage-input-of-scenekit") {
    // The kernels that SceneKit deforms meshes with. A stage-in descriptor has to make a pipeline of each, whatever it leaves constant.
    NSError *error;
    NSURL *url = [NSURL fileURLWithPath:@"/System/Library/Frameworks/SceneKit.framework/Resources/default.metallib"];
    id<MTLLibrary> functions = [device newLibraryWithURL:url error:&error];
    require(functions, @"no library: %@", error.localizedDescription);
    const float zeros[4] = {};
    NSUInteger made = 0;
    for (NSString *name in functions.functionNames) {
        id<MTLFunction> general = [functions newFunctionWithName:name];
        if (general.functionType != MTLFunctionTypeKernel || !general.stageInputAttributes.count) continue;
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        for (MTLFunctionConstant *constant in general.functionConstantsDictionary.allValues) [values setConstantValue:zeros type:constant.type atIndex:constant.index];
        MTLComputePipelineDescriptor *descriptor = [MTLComputePipelineDescriptor new];
        descriptor.computeFunction = [functions newFunctionWithName:name constantValues:values error:&error];
        require(descriptor.computeFunction, @"%@: %@", name, error.localizedDescription);
        MTLStageInputOutputDescriptor *input = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
        for (MTLAttribute *attribute in general.stageInputAttributes) {
            const MTLDataType type = attribute.attributeType;
            const bool half = type >= MTLDataTypeHalf && type <= MTLDataTypeHalf4, whole = type >= MTLDataTypeUInt && type <= MTLDataTypeUInt4;
            require(half || whole || (type >= MTLDataTypeFloat && type <= MTLDataTypeFloat4), @"%@ takes an attribute of type %lu", name, type);
            const NSUInteger index = attribute.attributeIndex;
            input.attributes[index].format = MTLAttributeFormat(whole ? MTLAttributeFormatUInt + (type - MTLDataTypeUInt)
                                                                      : MTLAttributeFormatFloat + (type - (half ? MTLDataTypeHalf : MTLDataTypeFloat)));
            input.attributes[index].offset = index * 16;
            input.attributes[index].bufferIndex = 30;
        }
        input.layouts[30].stride = 31 * 16;
        input.layouts[30].stepFunction = MTLStepFunctionThreadPositionInGridX;
        descriptor.stageInputDescriptor = input;
        id<MTLComputePipelineState> state = [device newComputePipelineStateWithDescriptor:descriptor options:MTLPipelineOptionNone reflection:nil error:&error];
        expect(state, @"%@: %@", name, error.localizedDescription);
        made++;
    }
    expect(made > 0, @"the library has no kernel with a stage input");
}

CASE("compute.required-and-largest-threadgroups") {
    id<MTLLibrary> functions = library(@R"metal(
[[max_total_threads_per_threadgroup(96)]] kernel void few(device uint *out [[buffer(0)]], uint at [[thread_position_in_grid]]) { out[at] = at; }
kernel void run(device uint *out [[buffer(0)]], uint at [[thread_position_in_grid]], uint local [[thread_position_in_threadgroup]]) {
    out[at] = local;
}
)metal");
    expect(kernel(functions, @"few").maxTotalThreadsPerThreadgroup <= 96, @"the function's limit of 96 threads is ignored");
    id<MTLComputePipelineState> state = kernel(functions);
    uint32_t most = uint32_t(state.maxTotalThreadsPerThreadgroup);
    expect(most <= device.maxThreadsPerThreadgroup.width, @"the pipeline allows %u threads, the device %lu", most,
           device.maxThreadsPerThreadgroup.width);
    expect(most % state.threadExecutionWidth == 0, @"%u threads are no whole SIMD groups of %lu", most, state.threadExecutionWidth);
    id<MTLBuffer> out = buffer(most * 3 * 4);
    compute(^(id<MTLComputeCommandEncoder> encoder) {
        [encoder setComputePipelineState:state];
        [encoder setBuffer:out offset:0 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(most, 1, 1)];
    });
    expectWords(@"the largest threadgroup", out, most * 3, ^uint32_t(uint32_t i) { return i % most; });

    // A bigger one is an error of this command buffer and not a GPU that waits for ever.
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:state];
    [encoder setBuffer:out offset:0 atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(most + 1, 1, 1)];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    expect(commands.status == MTLCommandBufferStatusError && commands.error.localizedDescription.length, @"%u threads were dispatched", most + 1);
}

CASE("compute.threadgroups-and-registers") {
    // 32 values wait for the others of the group at a barrier: more than 1024 threads have registers for, not more than 256 have.
    id<MTLLibrary> functions = library(@R"metal(
#define VALUES(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) \
                  X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(24) X(25) X(26) X(27) X(28) X(29) X(30) X(31)
#define LOAD(n) const uint4 v##n = in[(at * 7 + n) % 64];
#define ADD(n) sum = sum * 31 + (v##n ^ next);
kernel void together(device uint4 *in [[buffer(0)]], device uint4 *out [[buffer(1)]], threadgroup uint *seen [[threadgroup(0)]],
                     uint at [[thread_position_in_grid]], uint local [[thread_position_in_threadgroup]], uint size [[threads_per_threadgroup]]) {
    VALUES(LOAD)
    uint4 sum = 0;
    seen[local] = at;
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint next = seen[(local + 1) % size];
    VALUES(ADD)
    out[at] = sum;
}
kernel void alone(device uint4 *in [[buffer(0)]], device uint4 *out [[buffer(1)]], uint at [[thread_position_in_grid]]) {
    VALUES(LOAD)
    uint4 sum = out[at];
    const uint next = 0;
    VALUES(ADD)
    out[at] = sum;
}
)metal");
    std::vector<simd_uint4> values(64);
    for (uint32_t i = 0; i < 64; i++) values[i] = simd_uint4{1, 3, 5, 7} * (i + 1);
    const auto sum = [&](uint32_t at, uint32_t next) {
        simd_uint4 all = {};
        for (uint32_t n = 0; n < 32; n++) all = all * 31 + (values[(at * 7 + n) % 64] ^ next);
        return all;
    };
    id<MTLBuffer> in = buffer(values);

    id<MTLComputePipelineState> alone = kernel(functions, @"alone"), together = kernel(functions, @"together");
    const uint32_t few = uint32_t(together.maxTotalThreadsPerThreadgroup);
    expect(alone.maxTotalThreadsPerThreadgroup == 1024, @"threads that wait for nobody: at most %lu in a group", alone.maxTotalThreadsPerThreadgroup);
    expect(few >= 256 && few < 1024, @"threads that wait for each other: at most %u in a group", few);

    // A program may have written 1024 down all the same, between two dispatches that ask.
    const std::array<uint32_t, 4> sizes = {few, 1024, few, 768};
    std::array<id<MTLBuffer>, 4> outs;
    for (auto &out : outs) out = buffer(1024 * 2 * sizeof(simd_uint4));
    compute(^(id<MTLComputeCommandEncoder> encoder) {
        [encoder setComputePipelineState:together];
        [encoder setBuffer:in offset:0 atIndex:0];
        [encoder setThreadgroupMemoryLength:1024 * 4 atIndex:0];
        for (int i = 0; i < 4; i++) {
            [encoder setBuffer:outs[i] offset:0 atIndex:1];
            [encoder dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(sizes[i], 1, 1)];
        }
    });
    for (int i = 0; i < 4; i++)
        for (uint32_t at = 0; at < sizes[i] * 2; at++) {
            const uint32_t group = at / sizes[i] * sizes[i], next = group + (at - group + 1) % sizes[i];
            const simd_uint4 got = contents<simd_uint4>(outs[i])[at], want = sum(at, next);
            require(simd_equal(got, want), @"dispatch %d, groups of %u: thread %u has %u, not %u", i, sizes[i], at, got.x, want.x);
        }
    id<MTLBuffer> out = buffer(1024 * 2 * sizeof(simd_uint4));
    compute(^(id<MTLComputeCommandEncoder> encoder) {
        [encoder setComputePipelineState:alone];
        [encoder setBuffer:in offset:0 atIndex:0];
        [encoder setBuffer:out offset:0 atIndex:1];
        [encoder dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    });
    for (uint32_t at = 0; at < 2048; at++)
        require(simd_equal(contents<simd_uint4>(out)[at], sum(at, 0)), @"thread %u of a whole group is wrong", at);

    // A descriptor's limit is the one the pipeline reports.
    MTLComputePipelineDescriptor *descriptor = [MTLComputePipelineDescriptor new];
    descriptor.computeFunction = [functions newFunctionWithName:@"together"];
    descriptor.maxTotalThreadsPerThreadgroup = 1024;
    id<MTLComputePipelineState> asked = [device newComputePipelineStateWithDescriptor:descriptor options:MTLPipelineOptionNone reflection:nil error:nil];
    expect(asked.maxTotalThreadsPerThreadgroup == 1024, @"asked for 1024 threads, the pipeline allows %lu", asked.maxTotalThreadsPerThreadgroup);
}

CASE("compute.endless-loops") {
    id<MTLLibrary> functions = library(@R"metal(
kernel void run(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]], device atomic_uint *rounds [[buffer(2)]],
                uint at [[thread_position_in_grid]]) {
    uint value = in[at] * 3 + at, other = value ^ in[at + 1];
    if (in[at] == 0)
        for (uint i = value;; i += other) atomic_fetch_add_explicit(&rounds[i % 64], value + i, memory_order_relaxed);
    out[at] = value * 7 + other;
}
kernel void forever(device atomic_uint *rounds [[buffer(0)]]) {
    for (;;) atomic_fetch_add_explicit(rounds, 1, memory_order_relaxed);
}
)metal");
    // Only to be made: nothing could wait for it.
    kernel(functions, @"forever");

    std::vector<uint32_t> values = numbers(1001, 1);
    id<MTLBuffer> in = buffer(values), out = buffer(1000 * 4), rounds = buffer(64 * 4);
    dispatch(kernel(functions, @"run"), MTLSizeMake(1000, 1, 1), ^(id<MTLComputeCommandEncoder> encoder) {
        [encoder setBuffer:in offset:0 atIndex:0];
        [encoder setBuffer:out offset:0 atIndex:1];
        [encoder setBuffer:rounds offset:0 atIndex:2];
    });
    expectWords(@"threads that leave the loop out", out, 1000, ^uint32_t(uint32_t i) {
        const uint32_t value = (i + 1) * 3 + i;
        return value * 7 + (value ^ (i + 2));
    });
    expectWords(@"rounds", rounds, 64, ^uint32_t(uint32_t) { return 0; });
}

CASE("compute.quad-permute-and-reduce") {
    // Check every quad permute and quad reduction operation on 64 threads (16 quads).
    id<MTLComputePipelineState> state = kernel(@R"metal(
kernel void run(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                uint tid [[thread_position_in_grid]], ushort qid [[thread_index_in_quadgroup]]) {
    uint v = in[tid];
    uint o = tid * 18u;
    out[o + 0] = quad_broadcast(v, 2);
    out[o + 1] = quad_shuffle(v, uint(qid ^ 1));
    out[o + 2] = quad_shuffle_xor(v, 3);
    out[o + 3] = quad_shuffle_up(v, 1);
    out[o + 4] = quad_shuffle_down(v, 1);
    out[o + 5] = quad_shuffle_rotate_up(v, 1);
    out[o + 6] = quad_shuffle_rotate_down(v, 1);
    out[o + 7] = quad_sum(v);
    out[o + 8] = quad_product(v);
    out[o + 9] = quad_min(v);
    out[o + 10] = quad_max(v);
    out[o + 11] = quad_and(v);
    out[o + 12] = quad_or(v);
    out[o + 13] = quad_xor(v);
    out[o + 14] = quad_prefix_exclusive_sum(v);
    out[o + 15] = quad_prefix_inclusive_sum(v);
    out[o + 16] = quad_shuffle_and_fill_up(v, v + 100, 1);
    out[o + 17] = quad_shuffle_and_fill_down(v, v + 100, 1);
}
)metal");
    const uint32_t n = 64;
    std::vector<uint32_t> values(n);
    for (uint32_t i = 0; i < n; i++) values[i] = (i % 7) + 1;
    id<MTLBuffer> in = buffer(values), out = buffer(n * 18 * 4);
    dispatch(state, MTLSizeMake(n, 1, 1), ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:in offset:0 atIndex:0];
        [enc setBuffer:out offset:0 atIndex:1];
    });
    const uint32_t *got = contents<uint32_t>(out);
    for (uint32_t t = 0; t < n; t++) {
        const uint32_t base = t & ~3u, lane = t & 3u, o = t * 18u;
        const uint32_t q[4] = {values[base], values[base + 1], values[base + 2], values[base + 3]};
        const uint32_t sum = q[0] + q[1] + q[2] + q[3];
        const uint32_t prod = q[0] * q[1] * q[2] * q[3];
        const uint32_t mn = std::min({q[0], q[1], q[2], q[3]});
        const uint32_t mx = std::max({q[0], q[1], q[2], q[3]});
        const uint32_t an = q[0] & q[1] & q[2] & q[3];
        const uint32_t or_ = q[0] | q[1] | q[2] | q[3];
        const uint32_t xr = q[0] ^ q[1] ^ q[2] ^ q[3];
        uint32_t ex = 0;
        for (uint32_t k = 0; k < lane; k++) ex += q[k];
        require(got[o + 0] == q[2], @"t=%u quad_broadcast got %u want %u", t, got[o + 0], q[2]);
        require(got[o + 1] == q[lane ^ 1], @"t=%u quad_shuffle got %u want %u", t, got[o + 1], q[lane ^ 1]);
        require(got[o + 2] == q[lane ^ 3], @"t=%u quad_shuffle_xor got %u want %u", t, got[o + 2], q[lane ^ 3]);
        if (lane > 0) require(got[o + 3] == q[lane - 1], @"t=%u quad_shuffle_up got %u want %u", t, got[o + 3], q[lane - 1]);
        if (lane < 3) require(got[o + 4] == q[lane + 1], @"t=%u quad_shuffle_down got %u want %u", t, got[o + 4], q[lane + 1]);
        require(got[o + 5] == q[(lane + 3) & 3], @"t=%u quad_shuffle_rotate_up got %u want %u", t, got[o + 5], q[(lane + 3) & 3]);
        require(got[o + 6] == q[(lane + 1) & 3], @"t=%u quad_shuffle_rotate_down got %u want %u", t, got[o + 6], q[(lane + 1) & 3]);
        require(got[o + 7] == sum, @"t=%u quad_sum got %u want %u", t, got[o + 7], sum);
        require(got[o + 8] == prod, @"t=%u quad_product got %u want %u", t, got[o + 8], prod);
        require(got[o + 9] == mn, @"t=%u quad_min got %u want %u", t, got[o + 9], mn);
        require(got[o + 10] == mx, @"t=%u quad_max got %u want %u", t, got[o + 10], mx);
        require(got[o + 11] == an, @"t=%u quad_and got %u want %u", t, got[o + 11], an);
        require(got[o + 12] == or_, @"t=%u quad_or got %u want %u", t, got[o + 12], or_);
        require(got[o + 13] == xr, @"t=%u quad_xor got %u want %u", t, got[o + 13], xr);
        require(got[o + 14] == ex, @"t=%u quad_prefix_exclusive_sum got %u want %u", t, got[o + 14], ex);
        require(got[o + 15] == ex + q[lane], @"t=%u quad_prefix_inclusive_sum got %u want %u", t, got[o + 15], ex + q[lane]);
        const uint32_t up = lane ? q[lane - 1] : q[3] + 100, down = lane < 3 ? q[lane + 1] : q[0] + 100;
        require(got[o + 16] == up, @"t=%u quad_shuffle_and_fill_up got %u want %u", t, got[o + 16], up);
        require(got[o + 17] == down, @"t=%u quad_shuffle_and_fill_down got %u want %u", t, got[o + 17], down);
    }
}

CASE("compute.uniform-and-relaxed-math") {
    // Check uniform<T> values and a library compiled with MTLMathModeRelaxed.
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeRelaxed;
    NSError *error = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:@R"metal(
kernel void run(constant metal::uniform<uint> &k [[buffer(0)]], constant metal::uniform<float> &scale [[buffer(1)]],
                device float *out [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    float x = float(tid + uint(k));
    out[tid] = (x * float(scale)) + float(uint(k));
}
)metal" options:options error:&error];
    require(lib, @"relaxed math library failed: %@", error);
    id<MTLComputePipelineState> state = kernel(lib, @"run");
    const uint32_t k = 5;
    const float scale = 1.5f;
    id<MTLBuffer> bk = buffer(std::vector<uint32_t>{k}), bs = buffer(std::vector<float>{scale}), out = buffer(64 * 4);
    dispatch(state, MTLSizeMake(64, 1, 1), ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:bk offset:0 atIndex:0];
        [enc setBuffer:bs offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
    });
    const float *got = contents<float>(out);
    for (uint32_t i = 0; i < 64; i++) {
        const float want = float(i + k) * scale + float(k);
        require(fabsf(got[i] - want) < 1e-3f, @"tid=%u got %g want %g", i, got[i], want);
    }
}

CASE("compute.bfloat-values") {
    // Scalar and vector bfloat arithmetic and conversions. bfloat has 8 bits of precision, which every value here fits.
    id<MTLComputePipelineState> state = kernel(@R"metal(
kernel void run(device const float4 *in [[buffer(0)]], device float4 *out [[buffer(1)]],
                uint tid [[thread_position_in_grid]]) {
    bfloat4 v = bfloat4(in[tid]);
    bfloat s = bfloat(2.0f);
    bfloat4 r = v * s + bfloat4(float4(1.0f, -0.5f, 0.25f, 0.0f));
    out[tid] = float4(r);
}
)metal");
    const uint32_t n = 16;
    std::vector<Color> in(n);
    for (uint32_t i = 0; i < n; i++) in[i] = {float(i), float(i) * 0.5f, -float(i), 3.0f};
    id<MTLBuffer> bi = buffer(in), bo = buffer(n * 16);
    dispatch(state, MTLSizeMake(n, 1, 1), ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:bi offset:0 atIndex:0];
        [enc setBuffer:bo offset:0 atIndex:1];
    });
    const Color *got = contents<Color>(bo);
    for (uint32_t i = 0; i < n; i++) {
        const Color want = {in[i][0] * 2.0f + 1.0f, in[i][1] * 2.0f - 0.5f, in[i][2] * 2.0f + 0.25f, 6.0f};
        for (int c = 0; c < 4; c++)
            require(got[i][c] == want[c], @"row %u.%d got %g want %g", i, c, got[i][c], want[c]);
    }
}

CASE("compute.float-atomics") {
    // Floating-point atomic add and sub on device memory.
    id<MTLComputePipelineState> state = kernel(@R"metal(
kernel void run(device atomic_float *acc [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    float v = float(tid + 1);
    atomic_fetch_add_explicit(&acc[0], v, memory_order_relaxed);
    atomic_fetch_sub_explicit(&acc[1], v, memory_order_relaxed);
}
)metal");
    const std::vector<float> init = {0.0f, 1000.0f};
    id<MTLBuffer> acc = buffer(init);
    dispatch(state, MTLSizeMake(32, 1, 1), ^(id<MTLComputeCommandEncoder> enc) { [enc setBuffer:acc offset:0 atIndex:0]; });
    const float *got = contents<float>(acc);
    require(fabsf(got[0] - 528.0f) < 1e-2f, @"atomic float add got %g want 528", got[0]);
    require(fabsf(got[1] - 472.0f) < 1e-2f, @"atomic float sub got %g want 472", got[1]);
}

CASE("compute.cube-readwrite-and-texture-array") {
    // Read/write cube map texture and write to an array of 2D textures.
    MTLTextureDescriptor *cd = textureDescriptor(MTLPixelFormatR32Uint, 4, 4, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    cd.textureType = MTLTextureTypeCube;
    id<MTLTexture> cube = texture(cd);
    std::vector<uint32_t> faceData(16, 10);
    for (NSUInteger f = 0; f < 6; f++) fill(cube, faceData.data(), 4, 0, f);

    std::vector<id<MTLTexture>> arr(3);
    for (int i = 0; i < 3; i++) arr[i] = texture(textureDescriptor(MTLPixelFormatR32Uint, 4, 4, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite));
    id<MTLComputePipelineState> state = kernel(@R"metal(
kernel void run(texturecube<uint, access::read_write> cube [[texture(0)]],
                array<texture2d<uint, access::write>, 3> out [[texture(1)]],
                uint3 at [[thread_position_in_grid]]) {
    if (at.z < 6) {
        uint v = cube.read(at.xy, at.z).x;
        cube.write(uint4(v + at.z + at.x * 10u + at.y * 100u, 0, 0, 0), at.xy, at.z);
    }
    if (at.z < 3) {
        out[at.z].write(uint4((at.z + 1u) * 1000u + at.y * 10u + at.x, 0, 0, 0), at.xy);
    }
}
)metal");
    dispatch(state, MTLSizeMake(4, 4, 6), ^(id<MTLComputeCommandEncoder> enc) {
        [enc setTexture:cube atIndex:0];
        [enc setTextures:arr.data() withRange:NSMakeRange(1, 3)];
    });
    for (NSUInteger f = 0; f < 6; f++) {
        const auto got = read<uint32_t>(cube, 0, f);
        for (NSUInteger y = 0; y < 4; y++)
            for (NSUInteger x = 0; x < 4; x++)
                require(got[y * 4 + x] == uint32_t(10 + f + x * 10 + y * 100), @"cube f=%lu (%lu,%lu) got %u", f, x, y, got[y * 4 + x]);
    }
    for (int i = 0; i < 3; i++) {
        const auto got = read<uint32_t>(arr[i]);
        for (NSUInteger y = 0; y < 4; y++)
            for (NSUInteger x = 0; x < 4; x++)
                require(got[y * 4 + x] == uint32_t((i + 1) * 1000 + y * 10 + x), @"arr[%d] (%lu,%lu) got %u", i, x, y, got[y * 4 + x]);
    }
}

CASE("compute.texture-and-cube-atomics") {
    // 32-bit texture atomics on 2D, cube, and cube array textures.
    MTLTextureDescriptor *d2 = textureDescriptor(MTLPixelFormatR32Uint, 4, 4, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    MTLTextureDescriptor *dc = textureDescriptor(MTLPixelFormatR32Uint, 4, 4, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    dc.textureType = MTLTextureTypeCube;
    MTLTextureDescriptor *dca = textureDescriptor(MTLPixelFormatR32Uint, 4, 4, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    dca.textureType = MTLTextureTypeCubeArray;
    dca.arrayLength = 2;
    id<MTLTexture> t2 = texture(d2), tc = texture(dc), tca = texture(dca);
    std::vector<uint32_t> zeros(16, 0), big(16, 100);
    for (NSUInteger f = 0; f < 6; f++) fill(tc, zeros.data(), 4, 0, f);
    for (NSUInteger f = 0; f < 12; f++) fill(tca, zeros.data(), 4, 0, f);
    fill(t2, big.data(), 4);
    id<MTLComputePipelineState> state = kernel(@R"metal(
kernel void run(texture2d<uint, access::read_write> t2 [[texture(0)]],
                texturecube<uint, access::read_write> tc [[texture(1)]],
                texturecube_array<uint, access::read_write> tca [[texture(2)]],
                uint tid [[thread_position_in_grid]]) {
    uint2 p = uint2(0, 0);
    t2.atomic_fetch_add(p, 1u);
    t2.atomic_fetch_min(uint2(1, 0), tid + 5u);
    t2.atomic_fetch_max(uint2(2, 0), tid + 90u);
    t2.atomic_fetch_or(uint2(3, 0), 1u << (tid & 15u));
    t2.atomic_fetch_xor(uint2(0, 1), 1u << tid);
    t2.atomic_fetch_sub(uint2(1, 1), 1u);
    t2.atomic_fetch_and(uint2(2, 1), ~(1u << (tid & 3u)));
    t2.atomic_exchange(uint2(3, 1), tid + 1000u);
    tc.atomic_fetch_add(p, tid % 6u, 1u);
    tca.atomic_fetch_add(p, tid % 6u, (tid / 6u) % 2u, 1u);
}
)metal");
    dispatch(state, MTLSizeMake(24, 1, 1), ^(id<MTLComputeCommandEncoder> enc) {
        [enc setTexture:t2 atIndex:0];
        [enc setTexture:tc atIndex:1];
        [enc setTexture:tca atIndex:2];
    });
    const auto g2 = read<uint32_t>(t2);
    require(g2[0] == 124, @"t2 add got %u want 124", g2[0]);
    require(g2[1] == 5, @"t2 min got %u want 5", g2[1]);
    require(g2[2] == 113, @"t2 max got %u want 113", g2[2]);
    require(g2[3] == (100u | 0xffffu), @"t2 or got %x", g2[3]);
    require(g2[4] == (100u ^ 0xffffffu), @"t2 xor got %x", g2[4]);
    require(g2[5] == 76, @"t2 sub got %u want 76", g2[5]);
    require(g2[6] == (100u & ~15u), @"t2 and got %u want 96", g2[6]);
    require(g2[7] - 1000 < 24, @"t2 exchange got %u, which no thread wrote", g2[7]);
    for (NSUInteger f = 0; f < 6; f++) {
        const auto gc = read<uint32_t>(tc, 0, f);
        require(gc[0] == 4, @"tc face %lu got %u want 4", f, gc[0]);
    }
    for (NSUInteger s = 0; s < 12; s++) {
        const auto gca = read<uint32_t>(tca, 0, s);
        require(gca[0] == 2, @"tca slice %lu got %u want 2", s, gca[0]);
    }
}

CASE("compute.coherent-memory") {
    // Coherent buffer and texture accesses synchronized within a threadgroup and observed by neighbor threads.
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion(4 << 16 | 1);
    NSError *error = nil;
    id<MTLLibrary> made = [device newLibraryWithSource:@R"metal(
#include <metal_stdlib>
using namespace metal;
kernel void run(device uint *buf [[buffer(0), coherent(device)]],
                texture2d<uint, access::read_write> tex [[texture(0), coherent(device)]],
                device uint *out [[buffer(1)]],
                uint tid [[thread_index_in_threadgroup]]) {
    buf[tid] = tid * 17u + 3u;
    tex.write(uint4(tid * 29u + 7u, 0, 0, 0), uint2(tid % 8u, tid / 8u));
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_texture);
    uint peer = (tid + 13u) % 64u;
    out[tid * 2u] = buf[peer];
    out[tid * 2u + 1u] = tex.read(uint2(peer % 8u, peer / 8u)).x;
}
)metal" options:options error:&error];
    require(made, @"no Metal 4.1 coherent: %@", error.localizedDescription);
    id<MTLBuffer> buf = buffer(64 * 4), out = buffer(128 * 4);
    id<MTLTexture> tex = texture(textureDescriptor(MTLPixelFormatR32Uint, 8, 8, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite));
    dispatch(kernel(made), MTLSizeMake(64, 1, 1), ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:buf offset:0 atIndex:0];
        [enc setTexture:tex atIndex:0];
        [enc setBuffer:out offset:0 atIndex:1];
    });
    const uint32_t *got = contents<uint32_t>(out);
    for (uint32_t tid = 0; tid < 64; tid++) {
        uint32_t peer = (tid + 13u) % 64u;
        require(got[tid * 2u] == peer * 17u + 3u, @"buf[%u] saw %u want %u", tid, got[tid * 2u], peer * 17u + 3u);
        require(got[tid * 2u + 1u] == peer * 29u + 7u, @"tex[%u] saw %u want %u", tid, got[tid * 2u + 1u], peer * 29u + 7u);
    }
}

CASE("compute.acquire-release-atomics") {
    // Acquire, release, and acq_rel atomic operations plus device-scope fences on real hardware.
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion(4 << 16 | 1);
    NSError *error = nil;
    id<MTLLibrary> made = [device newLibraryWithSource:@R"metal(
#include <metal_stdlib>
using namespace metal;
kernel void run(device uint *payload [[buffer(0)]],
                device atomic_uint *flags [[buffer(1)]],
                device atomic_uint *counters [[buffer(2)]],
                device uint *out [[buffer(3)]],
                uint tid [[thread_index_in_threadgroup]]) {
    uint pair = tid / 2u;
    if ((tid & 1u) == 0u) {
        payload[pair] = pair * 101u + 42u;
        atomic_thread_fence(mem_flags::mem_device, memory_order_release, thread_scope_device);
        atomic_store_explicit(&flags[pair], 1u, memory_order_release, mem_flags::mem_device);
    }
    threadgroup_barrier(mem_flags::mem_none);
    if ((tid & 1u) == 1u) {
        uint seen = atomic_load_explicit(&flags[pair], memory_order_acquire, mem_flags::mem_device);
        atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
        out[pair] = seen ? payload[pair] : 0u;
    }
    atomic_fetch_add_explicit(&counters[0], 1u, memory_order_acq_rel, mem_flags::mem_device);
    uint expected = 0u;
    if (atomic_compare_exchange_weak_explicit(&counters[1], &expected, 1u, memory_order_acq_rel, memory_order_acquire, mem_flags::mem_device))
        atomic_exchange_explicit(&counters[2], 99u, memory_order_release, mem_flags::mem_device);
}
)metal" options:options error:&error];
    require(made, @"no Metal 4.1 acquire/release atomics: %@", error.localizedDescription);
    id<MTLBuffer> payload = buffer(32 * 4), flags = buffer(32 * 4), counters = buffer(4 * 4), out = buffer(32 * 4);
    dispatch(kernel(made), MTLSizeMake(64, 1, 1), ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:payload offset:0 atIndex:0];
        [enc setBuffer:flags offset:0 atIndex:1];
        [enc setBuffer:counters offset:0 atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
    });
    const uint32_t *got = contents<uint32_t>(out), *c = contents<uint32_t>(counters);
    for (uint32_t i = 0; i < 32; i++)
        require(got[i] == i * 101u + 42u, @"pair %u saw %u want %u", i, got[i], i * 101u + 42u);
    require(c[0] == 64u, @"acq_rel add got %u want 64", c[0]);
    require(c[1] == 1u && c[2] == 99u, @"cas/exchange got (%u, %u) want (1, 99)", c[1], c[2]);
}

CASE("compute.texture-atomic-offsets") {
    // 2D texture atomic operations with signed integer coordinate offsets.
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion(4 << 16 | 1);
    NSError *error = nil;
    id<MTLLibrary> made = [device newLibraryWithSource:@R"metal(
#include <metal_stdlib>
using namespace metal;
kernel void run(texture2d<uint, access::read_write> t [[texture(0)]],
                device uint *out [[buffer(0)]],
                uint tid [[thread_position_in_grid]]) {
    t.atomic_fetch_add(int2(2, 2), int2(-2, -2), uint4(1u));
    t.atomic_fetch_max(int2(0, 1), int2(1, -1), uint4(tid + 10u));
    t.atomic_fetch_min(int2(3, 3), int2(-1, -3), uint4(tid + 5u));
    t.atomic_fetch_or(int2(2, 1), int2(1, -1), uint4(1u << (tid & 7u)));
    uint4 expected = uint4(100u);
    if (t.atomic_compare_exchange_weak(int2(1, 2), int2(-1, -1), &expected, uint4(777u)))
        t.atomic_store(uint4(555u), int2(3, 2), int2(-2, -1));
    if (tid == 0u) out[0] = t.atomic_load(int2(1, 2), int2(1, -1)).x;
}
)metal" options:options error:&error];
    require(made, @"no Metal 4.1 texture atomic offsets: %@", error.localizedDescription);
    id<MTLTexture> t = texture(textureDescriptor(MTLPixelFormatR32Uint, 4, 4, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite));
    std::vector<uint32_t> init(16, 100u);
    init[6] = 4321u;                                   // (2, 1): read via atomic_load((1,2) + (1,-1))
    fill(t, init.data(), 4);
    id<MTLBuffer> out = buffer(4);
    dispatch(kernel(made), MTLSizeMake(16, 1, 1), ^(id<MTLComputeCommandEncoder> enc) {
        [enc setTexture:t atIndex:0];
        [enc setBuffer:out offset:0 atIndex:0];
    });
    const auto got = read<uint32_t>(t);
    require(got[0] == 116u, @"add offset got %u want 116", got[0]);
    require(got[1] == 100u, @"max offset got %u want 100", got[1]);
    require(got[2] == 5u, @"min offset got %u want 5", got[2]);
    require(got[3] == (100u | 0xffu), @"or offset got %#x want %#x", got[3], 100u | 0xffu);
    require(got[4] == 777u && got[5] == 555u, @"cas/store offset got (%u, %u) want (777, 555)", got[4], got[5]);
    require(*contents<uint32_t>(out) == 4321u, @"load offset got %u want 4321", *contents<uint32_t>(out));
}
