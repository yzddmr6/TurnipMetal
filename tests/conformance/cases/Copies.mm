// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "../Gpu.h"

namespace {

std::vector<uint8_t> noise(size_t bytes, unsigned seed = 1) {
    std::mt19937 random(seed);
    std::vector<uint8_t> values(bytes);
    for (uint8_t &value : values) value = uint8_t(random());
    return values;
}

bool holds(id<MTLBuffer> buffer, const std::vector<uint8_t> &wanted) { return !memcmp(buffer.contents, wanted.data(), wanted.size()); }

}  // namespace

CASE("copy.buffers") {
    // Ranges of all sizes, some across pages, chained so that the last copy needs the ones before it.
    constexpr size_t size = 5 << 20;
    std::vector<uint8_t> source = noise(size), wanted(size);
    id<MTLBuffer> from = buffer(source), hidden = buffer(size, MTLResourceStorageModePrivate), to = buffer(size);
    struct {
        NSUInteger from, to, bytes;
    } ranges[] = {{0, 0, 4}, {4096, 8192, 65536}, {12, 100000, 40}, {1 << 20, 2 << 20, 3 << 20}, {5242876, 65532 + 8192, 4}, {300, 200000, 16388}};
    auto *all = ranges;
    submit(^(id<MTLCommandBuffer> commands) {
        id<MTLBlitCommandEncoder> encoder = [commands blitCommandEncoder];
        [encoder fillBuffer:hidden range:NSMakeRange(0, size) value:0];
        for (int i = 0; i < 6; i++)
            [encoder copyFromBuffer:from sourceOffset:all[i].from toBuffer:hidden destinationOffset:all[i].to size:all[i].bytes];
        [encoder copyFromBuffer:hidden sourceOffset:0 toBuffer:to destinationOffset:0 size:size];
        [encoder endEncoding];
    });
    for (auto &range : ranges) std::copy_n(&source[range.from], range.bytes, &wanted[range.to]);
    for (size_t i = 0; i < size; i++)
        require(contents<uint8_t>(to)[i] == wanted[i], @"byte %zu is %#x, not %#x", i, contents<uint8_t>(to)[i], wanted[i]);
}

CASE("copy.fills") {
    id<MTLBuffer> filled = buffer(300000);
    std::vector<uint8_t> wanted(300000);
    struct {
        NSUInteger at, bytes;
        uint8_t value;
    } fills[] = {{0, 4, 1}, {4, 4096, 0xab}, {50000, 200000, 0x7f}, {60000, 12, 0}, {299996, 4, 0xff}};
    auto *all = fills;
    blit(^(id<MTLBlitCommandEncoder> encoder) {
        for (int i = 0; i < 5; i++) [encoder fillBuffer:filled range:NSMakeRange(all[i].at, all[i].bytes) value:all[i].value];
    });
    for (auto &one : fills) std::fill_n(&wanted[one.at], one.bytes, one.value);
    expect(holds(filled, wanted), @"the buffer is filled wrongly");
}

CASE("copy.buffer-and-texture") {
    // Regions in and out of images of every size of texel, with rows and offsets the program chooses.
    for (MTLPixelFormat pixels : {MTLPixelFormatR8Unorm, MTLPixelFormatRG8Unorm, MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA16Uint,
                                  MTLPixelFormatRGBA32Uint}) {
        const expect::Format &format = formatOf(pixels);
        NSUInteger texel = format.bytes, row = 256 * texel, width = 61, height = 23, plane = row * (height + 2);
        for (bool volume : {false, true}) {
            MTLTextureDescriptor *descriptor = textureDescriptor(pixels, 200, 100);
            descriptor.textureType = volume ? MTLTextureType3D : MTLTextureType2DArray;
            descriptor.mipmapLevelCount = 2;
            if (volume) descriptor.depth = 6;
            else descriptor.arrayLength = 3;
            id<MTLTexture> image = texture(descriptor);
            NSUInteger depth = volume ? 2 : 1, slice = volume ? 0 : 1, offset = 16 * 5;
            std::vector<uint8_t> source = noise(offset + plane * depth, unsigned(texel));
            id<MTLBuffer> from = buffer(source), to = buffer(source.size());
            MTLOrigin origin = {17, 9, volume ? 1u : 0};
            MTLSize size = {width, height, depth};
            blit(^(id<MTLBlitCommandEncoder> encoder) {
                [encoder copyFromBuffer:from sourceOffset:offset sourceBytesPerRow:row sourceBytesPerImage:plane sourceSize:size toTexture:image
                       destinationSlice:slice destinationLevel:1 destinationOrigin:origin];
                [encoder copyFromTexture:image sourceSlice:slice sourceLevel:1 sourceOrigin:origin sourceSize:size toBuffer:to
                       destinationOffset:offset destinationBytesPerRow:row destinationBytesPerImage:plane];
            });
            int wrong = 0;
            for (size_t i = 0; i < source.size(); i++) {
                size_t inPlane = i >= offset ? (i - offset) % plane : plane - 1;
                bool copied = inPlane % row < width * texel && inPlane / row < height;
                wrong += contents<uint8_t>(to)[i] != (copied ? source[i] : 0);
            }
            expect(!wrong, @"%s, %s: %d bytes are wrong", format.name, volume ? "3D" : "2D array", wrong);
        }
    }
}

CASE("copy.between-textures") {
    MTLTextureDescriptor *descriptor = textureDescriptor(MTLPixelFormatRGBA8Uint, 64, 64);
    descriptor.textureType = MTLTextureType2DArray;
    descriptor.arrayLength = 4;
    descriptor.mipmapLevelCount = 3;
    id<MTLTexture> from = texture(descriptor), to = texture(descriptor), whole = texture(descriptor);
    std::vector<uint32_t> texels(64 * 64);
    for (NSUInteger slice = 0; slice < 4; slice++)
        for (NSUInteger level = 0; level < 3; level++) {
            for (size_t i = 0; i < texels.size(); i++) texels[i] = uint32_t(slice << 28 | level << 24 | i);
            fill(from, texels.data(), 4, level, slice);
            std::fill(texels.begin(), texels.end(), ~0u);
            fill(to, texels.data(), 4, level, slice);
        }
    blit(^(id<MTLBlitCommandEncoder> encoder) {
        [encoder copyFromTexture:from sourceSlice:1 sourceLevel:1 sourceOrigin:MTLOriginMake(3, 5, 0) sourceSize:MTLSizeMake(20, 11, 1)
                       toTexture:to destinationSlice:3 destinationLevel:0 destinationOrigin:MTLOriginMake(40, 50, 0)];
        [encoder copyFromTexture:from sourceSlice:2 sourceLevel:1 toTexture:to destinationSlice:0 destinationLevel:1 sliceCount:2 levelCount:2];
        [encoder copyFromTexture:from toTexture:whole];
    });
    std::vector<uint32_t> part = read<uint32_t>(to, 0, 3);
    for (uint32_t i = 0; i < part.size(); i++) {
        uint32_t x = i % 64 - 40, y = i / 64 - 50, want = x < 20 && y < 11 ? 0x11000000 | ((y + 5) * 32 + x + 3) : ~0u;
        require(part[i] == want, @"region: (%u, %u) is %#x, not %#x", i % 64, i / 64, part[i], want);
    }
    for (NSUInteger slice = 0; slice < 4; slice++)
        for (NSUInteger level = 0; level < 3; level++) {
            std::vector<uint32_t> all = read<uint32_t>(whole, level, slice), some = read<uint32_t>(to, level, slice);
            bool copied = slice < 2 && level;
            for (uint32_t i = 0; i < all.size(); i++) {
                uint32_t want = uint32_t(slice << 28 | level << 24 | i);
                require(all[i] == want, @"whole: slice %lu, level %lu, texel %u is %#x, not %#x", slice, level, i, all[i], want);
                if (!level && slice == 3) continue;        // the region above
                uint32_t moved = copied ? uint32_t((slice + 2) << 28 | level << 24 | i) : ~0u;
                require(some[i] == moved, @"slices and levels: slice %lu, level %lu, texel %u is %#x, not %#x", slice, level, i, some[i], moved);
            }
        }

    // Whole-texture copies match mipmap levels by height and depth as well as width.
    MTLTextureDescriptor *tallDescriptor = textureDescriptor(MTLPixelFormatRGBA8Uint, 4, 16);
    tallDescriptor.mipmapLevelCount = 5;
    MTLTextureDescriptor *smallDescriptor = textureDescriptor(MTLPixelFormatRGBA8Uint, 1, 2);
    smallDescriptor.mipmapLevelCount = 2;
    id<MTLTexture> tall = texture(tallDescriptor), small = texture(smallDescriptor);
    for (NSUInteger level = 0; level < 5; level++) {
        NSUInteger w = MAX(4u >> level, 1), h = MAX(16u >> level, 1);
        std::vector<uint32_t> data(w * h);
        for (size_t i = 0; i < data.size(); i++) data[i] = uint32_t(level << 16 | i);
        fill(tall, data.data(), 4, level);
    }
    for (NSUInteger level = 0; level < 2; level++) {
        std::vector<uint32_t> blank(MAX(2u >> level, 1), ~0u);
        fill(small, blank.data(), 4, level);
    }
    blit(^(id<MTLBlitCommandEncoder> encoder) { [encoder copyFromTexture:tall toTexture:small]; });
    for (NSUInteger level = 0; level < 2; level++) {
        std::vector<uint32_t> got = read<uint32_t>(small, level);
        for (uint32_t i = 0; i < got.size(); i++) {
            uint32_t want = uint32_t((level + 3) << 16 | i);
            require(got[i] == want, @"tall to small: level %lu, texel %u is %#x, not %#x", level, i, got[i], want);
        }
    }
    for (NSUInteger level = 0; level < 5; level++) {
        std::vector<uint32_t> blank(MAX(4u >> level, 1) * MAX(16u >> level, 1), ~0u);
        fill(tall, blank.data(), 4, level);
    }
    blit(^(id<MTLBlitCommandEncoder> encoder) { [encoder copyFromTexture:small toTexture:tall]; });
    for (NSUInteger level = 0; level < 5; level++) {
        std::vector<uint32_t> got = read<uint32_t>(tall, level);
        for (uint32_t i = 0; i < got.size(); i++) {
            uint32_t want = level >= 3 ? uint32_t(level << 16 | i) : ~0u;
            require(got[i] == want, @"small to tall: level %lu, texel %u is %#x, not %#x", level, i, got[i], want);
        }
    }

    MTLTextureDescriptor *deepDescriptor = textureDescriptor(MTLPixelFormatRGBA8Uint, 2, 4);
    deepDescriptor.textureType = MTLTextureType3D;
    deepDescriptor.depth = 16;
    deepDescriptor.mipmapLevelCount = 5;
    deepDescriptor.storageMode = MTLStorageModeShared;
    MTLTextureDescriptor *shallowDescriptor = textureDescriptor(MTLPixelFormatRGBA8Uint, 1, 1);
    shallowDescriptor.textureType = MTLTextureType3D;
    shallowDescriptor.depth = 4;
    shallowDescriptor.mipmapLevelCount = 3;
    shallowDescriptor.storageMode = MTLStorageModeShared;
    id<MTLTexture> deep = texture(deepDescriptor), shallow = texture(shallowDescriptor);
    for (NSUInteger level = 0; level < 5; level++) {
        NSUInteger w = MAX(2u >> level, 1), h = MAX(4u >> level, 1), d = MAX(16u >> level, 1);
        std::vector<uint32_t> data(w * h * d);
        for (size_t i = 0; i < data.size(); i++) data[i] = uint32_t(0x50000000u | level << 16 | i);
        [deep replaceRegion:MTLRegionMake3D(0, 0, 0, w, h, d) mipmapLevel:level slice:0 withBytes:data.data() bytesPerRow:w * 4 bytesPerImage:w * h * 4];
    }
    blit(^(id<MTLBlitCommandEncoder> encoder) { [encoder copyFromTexture:deep toTexture:shallow]; });
    for (NSUInteger level = 0; level < 3; level++) {
        NSUInteger d = MAX(4u >> level, 1);
        std::vector<uint32_t> got(d, ~0u);
        [shallow getBytes:got.data() bytesPerRow:4 bytesPerImage:4 fromRegion:MTLRegionMake3D(0, 0, 0, 1, 1, d) mipmapLevel:level slice:0];
        for (uint32_t i = 0; i < d; i++) {
            uint32_t want = uint32_t(0x50000000u | (level + 2) << 16 | i);
            require(got[i] == want, @"deep to shallow: level %lu, texel %u is %#x, not %#x", level, i, got[i], want);
        }
    }
}

CASE("copy.mipmaps") {
    // Each texel of a level is the mean of the four above it; for sRGB the mean of the light, not of the numbers.
    for (bool srgb : {false, true}) {
        MTLPixelFormat pixels = srgb ? MTLPixelFormatRGBA8Unorm_sRGB : MTLPixelFormatRGBA16Float;
        const expect::Format &format = formatOf(pixels);
        MTLTextureDescriptor *descriptor = textureDescriptor(pixels, 32, 16);
        descriptor.textureType = MTLTextureType2DArray;
        descriptor.arrayLength = 2;
        descriptor.mipmapLevelCount = 6;
        id<MTLTexture> image = texture(descriptor);
        for (NSUInteger slice = 0; slice < 2; slice++) {
            std::vector<uint8_t> bytes(32 * 16 * format.bytes);
            for (size_t i = 0; i < 32 * 16; i++) {
                double value = double((i * 37 + slice * 11) % 64) / 64;
                encode(format, {value, 1 - value, double(slice), 1}, &bytes[i * format.bytes]);
            }
            fill(image, bytes.data(), format.bytes, 0, slice);
        }
        blit(^(id<MTLBlitCommandEncoder> encoder) { [encoder generateMipmapsForTexture:image]; });
        for (NSUInteger slice = 0; slice < 2; slice++)
            for (NSUInteger level = 1; level < 6; level++) {
                std::vector<Color> above = colors(image, level - 1, slice), here = colors(image, level, slice);
                int width = int(MAX(32u >> level, 1)), aboveWidth = int(MAX(32u >> (level - 1), 1)), aboveHeight = int(MAX(16u >> (level - 1), 1));
                const std::vector<Color> *source = &above;
                expectPixels(here, width, [NSString stringWithFormat:@"%s, slice %lu, level %lu", format.name, slice, level], ^Color(int x, int y) {
                    Color mean{};
                    for (int i = 0; i < 4; i++) {
                        int sx = MIN(x * 2 + i % 2, aboveWidth - 1), sy = MIN(y * 2 + i / 2, aboveHeight - 1);
                        for (size_t c = 0; c < 4; c++) mean[c] += (*source)[size_t(sy * aboveWidth + sx)][c] / 4;
                    }
                    return mean;
                }, srgb ? 0.009f : 0.001f);
            }
    }
}

CASE("copy.optimize-and-synchronize") {
    // Hints that move memory about without changing what it holds.
    std::vector<uint32_t> texels(64 * 64);
    for (size_t i = 0; i < texels.size(); i++) texels[i] = uint32_t(i * 2654435761u);
    MTLTextureDescriptor *descriptor = textureDescriptor(MTLPixelFormatRGBA8Unorm, 64, 64);
    descriptor.storageMode = MTLStorageModeShared;
    id<MTLTexture> image = texture(descriptor);
    fill(image, texels.data(), 4);
    blit(^(id<MTLBlitCommandEncoder> encoder) {
        [encoder optimizeContentsForGPUAccess:image];
        [encoder optimizeContentsForCPUAccess:image slice:0 level:0];
    });
    std::vector<uint32_t> out(64 * 64);
    [image getBytes:out.data() bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
    expect(out == texels, @"optimizing changed the image");

    id<MTLBuffer> managed = [device newBufferWithLength:4096 options:MTLResourceStorageModeManaged];
    require(managed, @"no managed buffer");
    memset(managed.contents, 0x11, 4096);
    [managed didModifyRange:NSMakeRange(0, 4096)];
    blit(^(id<MTLBlitCommandEncoder> encoder) {
        [encoder fillBuffer:managed range:NSMakeRange(1024, 1024) value:0x22];
        [encoder synchronizeResource:managed];
    });
    const uint8_t *bytes = contents<uint8_t>(managed);
    expect(bytes[1023] == 0x11 && bytes[1024] == 0x22 && bytes[2047] == 0x22 && bytes[2048] == 0x11, @"a managed buffer lost a write: %x %x %x %x",
           bytes[1023], bytes[1024], bytes[2047], bytes[2048]);
}

CASE("copy.fast-resource-loading") {
    // MTLIOCommandQueue loads raw and compressed files into CPU memory, shared/private buffers and private textures, ordered with GPU queues
    // through a shared event.
    struct TempFile {
        NSURL *url;
        explicit TempFile(NSString *suffix)
            : url([NSURL fileURLWithPath:[NSTemporaryDirectory()
                                             stringByAppendingPathComponent:[NSString stringWithFormat:@"turnipmetal-io-%d-%@", getpid(), suffix]]]) {}
        ~TempFile() { [[NSFileManager defaultManager] removeItemAtURL:url error:nil]; }
    };

    constexpr size_t fileBytes = 16384;
    std::vector<uint8_t> source = noise(fileBytes, 77);
    TempFile rawFile(@"raw.bin"), compressedFile(@"lzfse.bin");
    NSError *error = nil;
    require([[NSData dataWithBytes:source.data() length:source.size()] writeToURL:rawFile.url options:NSDataWritingAtomic error:&error],
            @"could not write raw fixture: %@", error);

    MTLIOCompressionContext compression =
        MTLIOCreateCompressionContext(compressedFile.url.fileSystemRepresentation, MTLIOCompressionMethodLZFSE, 65536);
    require(compression, @"could not create LZFSE compression context");
    MTLIOCompressionContextAppendData(compression, source.data(), source.size());
    require(MTLIOFlushAndDestroyCompressionContext(compression) == MTLIOCompressionStatusComplete, @"could not flush LZFSE fixture");

    id<MTLIOFileHandle> rawHandle = [device newIOFileHandleWithURL:rawFile.url error:&error];
    require(rawHandle, @"newIOFileHandleWithURL failed: %@", error);
    id<MTLIOFileHandle> compressedHandle = [device newIOFileHandleWithURL:compressedFile.url compressionMethod:MTLIOCompressionMethodLZFSE error:&error];
    require(compressedHandle, @"compressed newIOFileHandleWithURL failed: %@", error);

    // Default maxCommandsInFlight (0) exercises Metal's device-limit worker count.
    MTLIOCommandQueueDescriptor *concurrentDescriptor = [MTLIOCommandQueueDescriptor new];
    concurrentDescriptor.type = MTLIOCommandQueueTypeConcurrent;
    id<MTLIOCommandQueue> concurrentQueue = [device newIOCommandQueueWithDescriptor:concurrentDescriptor error:&error];
    require(concurrentQueue, @"concurrent IO queue failed: %@", error);

    MTLIOCommandQueueDescriptor *serialDescriptor = [MTLIOCommandQueueDescriptor new];
    serialDescriptor.type = MTLIOCommandQueueTypeSerial;
    id<MTLIOCommandQueue> serialQueue = [device newIOCommandQueueWithDescriptor:serialDescriptor error:&error];
    require(serialQueue, @"serial IO queue failed: %@", error);

    constexpr size_t sharedOffset = 128, sharedSize = 4096, sharedSrcOffset = 256;
    constexpr size_t privateSize = 4096, privateSrcOffset = 4096;
    constexpr size_t rawOffset = 1024, rawSize = 1536;
    constexpr NSUInteger texW = 32, texH = 16, regionX = 5, regionY = 3, regionW = 19, regionH = 9;
    constexpr size_t texSrcRow = 96, texSrcOffset = 8192;

    id<MTLBuffer> sharedBuffer = buffer(sharedOffset + sharedSize + 128);
    memset(sharedBuffer.contents, 0x5a, sharedBuffer.length);
    id<MTLBuffer> privateBuffer = buffer(privateSize, MTLResourceStorageModePrivate);
    id<MTLBuffer> statusBuffer = buffer(16);
    std::vector<uint8_t> rawMemory(rawSize, 0x3c);

    id<MTLTexture> privateTexture = texture(textureDescriptor(MTLPixelFormatRGBA8Uint, texW, texH));
    std::vector<uint32_t> sentinel(texW * texH, 0xdeadbeefu);
    fill(privateTexture, sentinel.data(), 4);

    id<MTLSharedEvent> event = [device newSharedEvent];
    require(event, @"no shared event");
    id<MTLCommandQueue> signalQueue = [device newCommandQueue];
    id<MTLCommandQueue> readbackQueue = [device newCommandQueue];
    require(signalQueue && readbackQueue, @"no GPU queues");

    // GPU queue 1 signals event=1 -> IO waits event=1, loads CPU/shared/private/texture, barrier, writes status, signals event=2 -> GPU queue 2
    // waits event=2 and copies the private resources out.
    id<MTLIOCommandBuffer> ioCommands = [concurrentQueue commandBuffer];
    require(ioCommands, @"no IO command buffer");
    [ioCommands waitForEvent:event value:1];
    [ioCommands loadBytes:rawMemory.data() size:rawSize sourceHandle:rawHandle sourceHandleOffset:rawOffset];
    [ioCommands loadBuffer:sharedBuffer offset:sharedOffset size:sharedSize sourceHandle:rawHandle sourceHandleOffset:sharedSrcOffset];
    [ioCommands loadBuffer:privateBuffer offset:0 size:privateSize sourceHandle:rawHandle sourceHandleOffset:privateSrcOffset];
    [ioCommands loadTexture:privateTexture slice:0 level:0 size:MTLSizeMake(regionW, regionH, 1) sourceBytesPerRow:texSrcRow
        sourceBytesPerImage:texSrcRow * regionH destinationOrigin:MTLOriginMake(regionX, regionY, 0) sourceHandle:rawHandle
         sourceHandleOffset:texSrcOffset];
    [ioCommands addBarrier];
    [ioCommands copyStatusToBuffer:statusBuffer offset:0];
    [ioCommands signalEvent:event value:2];
    [ioCommands commit];

    id<MTLBuffer> privateReadback = buffer(privateSize);
    id<MTLBuffer> textureReadback = buffer(texW * texH * 4);
    id<MTLCommandBuffer> readback = [readbackQueue commandBuffer];
    [readback encodeWaitForEvent:event value:2];
    id<MTLBlitCommandEncoder> encoder = [readback blitCommandEncoder];
    [encoder copyFromBuffer:privateBuffer sourceOffset:0 toBuffer:privateReadback destinationOffset:0 size:privateSize];
    [encoder copyFromTexture:privateTexture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(texW, texH, 1)
                    toBuffer:textureReadback destinationOffset:0 destinationBytesPerRow:texW * 4 destinationBytesPerImage:texW * texH * 4];
    [encoder endEncoding];
    [readback commit];

    id<MTLCommandBuffer> kickoff = [signalQueue commandBuffer];
    [kickoff encodeSignalEvent:event value:1];
    [kickoff commit];

    [readback waitUntilCompleted];
    [ioCommands waitUntilCompleted];
    require(ioCommands.status == MTLIOStatusComplete, @"IO command buffer status is %ld (%@)", long(ioCommands.status), ioCommands.error);
    require(readback.status == MTLCommandBufferStatusCompleted, @"readback failed: %@", readback.error);
    expect(*contents<uint64_t>(statusBuffer) == MTLIOStatusComplete, @"copied status is %llu, not %ld",
           (unsigned long long)*contents<uint64_t>(statusBuffer), long(MTLIOStatusComplete));
    expect(event.signaledValue == 2, @"shared event is %llu, not 2", (unsigned long long)event.signaledValue);

    expect(!memcmp(rawMemory.data(), source.data() + rawOffset, rawSize), @"loadBytes wrote wrong data");
    const uint8_t *sharedBytes = contents<uint8_t>(sharedBuffer);
    for (size_t i = 0; i < sharedBuffer.length; i++) {
        uint8_t want = i >= sharedOffset && i < sharedOffset + sharedSize ? source[sharedSrcOffset + (i - sharedOffset)] : 0x5a;
        require(sharedBytes[i] == want, @"shared buffer byte %zu is %#x, not %#x", i, sharedBytes[i], want);
    }
    expect(!memcmp(privateReadback.contents, source.data() + privateSrcOffset, privateSize), @"private buffer loadBuffer wrote wrong data");

    const uint32_t *texels = contents<uint32_t>(textureReadback);
    for (NSUInteger y = 0; y < texH; y++)
        for (NSUInteger x = 0; x < texW; x++) {
            uint32_t want = 0xdeadbeefu;
            if (x >= regionX && x < regionX + regionW && y >= regionY && y < regionY + regionH)
                memcpy(&want, source.data() + texSrcOffset + (y - regionY) * texSrcRow + (x - regionX) * 4, 4);
            require(texels[y * texW + x] == want, @"private texture (%lu, %lu) is %#x, not %#x", x, y, texels[y * texW + x], want);
        }

    // LZFSE-compressed file on the serial queue.
    id<MTLBuffer> compressedBuffer = buffer(4096);
    id<MTLIOCommandBuffer> serialCommands = [serialQueue commandBuffer];
    [serialCommands loadBuffer:compressedBuffer offset:0 size:4096 sourceHandle:compressedHandle sourceHandleOffset:2048];
    [serialCommands commit];
    [serialCommands waitUntilCompleted];
    require(serialCommands.status == MTLIOStatusComplete, @"compressed IO status is %ld (%@)", long(serialCommands.status), serialCommands.error);
    expect(!memcmp(compressedBuffer.contents, source.data() + 2048, 4096), @"compressed loadBuffer wrote wrong data");
}
