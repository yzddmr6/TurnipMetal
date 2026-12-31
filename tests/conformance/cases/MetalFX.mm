// SPDX-License-Identifier: BSD-2-Clause-Patent
// MetalFX runs its own shaders on the device, which it chooses by the family. The framework is asked by name, and what a picture of two
// colors becomes has to be a picture of the same two.
#import "../Gpu.h"
#include <array>
#include <cmath>
#include <dlfcn.h>

@protocol Effects
- (BOOL)supportsDevice:(id<MTLDevice>)device;              // of the descriptors' classes
- (id)newSpatialScalerWithDevice:(id<MTLDevice>)device;
- (id)newTemporalScalerWithDevice:(id<MTLDevice>)device;
- (id)newFrameInterpolatorWithDevice:(id<MTLDevice>)device;
- (void)encodeToCommandBuffer:(id<MTLCommandBuffer>)commands;
@end

namespace {

constexpr NSUInteger small = 128, large = 256;

id descriptorOf(NSString *name) {
    require(dlopen("/System/Library/Frameworks/MetalFX.framework/MetalFX", RTLD_LAZY), @"no MetalFX: %s", dlerror());
    Class made = NSClassFromString(name);
    require(made, @"MetalFX has no %@", name);
    if (![(id<Effects>)made supportsDevice:device]) {
        require(![device supportsFamily:MTLGPUFamilyApple7], @"the device is of the family Apple7, and %@ does not support it", name);
        refused(@"%@ does not support the device", name);
    }
    id descriptor = [made new];
    [descriptor setValuesForKeysWithDictionary:@{
        @"colorTextureFormat" : @(MTLPixelFormatRGBA16Float), @"outputTextureFormat" : @(MTLPixelFormatRGBA16Float),
        @"inputWidth" : @(small), @"inputHeight" : @(small), @"outputWidth" : @(large), @"outputHeight" : @(large),
    }];
    return descriptor;
}

// For EFFECT, which names the usage it needs under KEY.
id<MTLTexture> image(id effect, NSString *key, MTLPixelFormat format, NSUInteger side) {
    const MTLTextureUsage usage = [[effect valueForKey:key] unsignedIntegerValue];
    return texture(textureDescriptor(format, side, side, usage | MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget));
}

id<MTLTexture> twoColors(id effect, NSUInteger side) {
    std::vector<std::array<__fp16, 4>> texels(side * side);
    for (size_t i = 0; i < texels.size(); i++)
        if (i % side < side / 2) texels[i] = {0.75f, 0.25f, 0.125f, 1};
        else texels[i] = {0.125f, 0.25f, 0.75f, 1};
    id<MTLTexture> made = image(effect, @"colorTextureUsage", MTLPixelFormatRGBA16Float, side);
    fill(made, texels.data(), 8);
    return made;
}

// Depth and motion of a scene in which nothing moves.
void setScene(id effect, NSUInteger side) {
    id<MTLTexture> depth = image(effect, @"depthTextureUsage", MTLPixelFormatDepth32Float, side);
    id<MTLTexture> motion = image(effect, @"motionTextureUsage", MTLPixelFormatRG16Float, side);
    render(withDepth(passTo(target(side, side)), depth, 0.5), ^(id<MTLRenderCommandEncoder>) {});
    fill(motion, std::vector<uint32_t>(side * side).data(), 4);
    [effect setValue:depth forKey:@"depthTexture"];
    [effect setValue:motion forKey:@"motionTexture"];
}

void expectTwoColors(id<MTLTexture> output, NSString *what) {
    const std::vector<Color> got = colors(output);
    for (size_t i = 0; i < got.size(); i++) {
        const size_t x = i % large, y = i / large;
        if (x > large / 2 - 24 && x < large / 2 + 24) continue;            // the filters soften the edge
        const Color want = x < large / 2 ? Color{0.75f, 0.25f, 0.125f, 1} : Color{0.125f, 0.25f, 0.75f, 1};
        for (int channel = 0; channel < 3; channel++)
            require(std::abs(got[i][channel] - want[channel]) < 0.05f, @"%@: pixel (%zu, %zu) is %@, not %@", what, x, y, text(got[i]), text(want));
    }
}

}  // namespace

CASE("metalfx.spatial-scaler", 120) {
    id scaler = [(id<Effects>)descriptorOf(@"MTLFXSpatialScalerDescriptor") newSpatialScalerWithDevice:device];
    require(scaler, @"no spatial scaler");
    id<MTLTexture> output = image(scaler, @"outputTextureUsage", MTLPixelFormatRGBA16Float, large);
    [scaler setValue:twoColors(scaler, small) forKey:@"colorTexture"];
    [scaler setValue:output forKey:@"outputTexture"];
    submit(^(id<MTLCommandBuffer> commands) { [(id<Effects>)scaler encodeToCommandBuffer:commands]; });
    expectTwoColors(output, @"scaled");
}

CASE("metalfx.temporal-scaler", 120) {
    id descriptor = descriptorOf(@"MTLFXTemporalScalerDescriptor");
    [descriptor setValue:@(MTLPixelFormatDepth32Float) forKey:@"depthTextureFormat"];
    [descriptor setValue:@(MTLPixelFormatRG16Float) forKey:@"motionTextureFormat"];
    id scaler = [(id<Effects>)descriptor newTemporalScalerWithDevice:device];
    require(scaler, @"no temporal scaler");
    id<MTLTexture> output = image(scaler, @"outputTextureUsage", MTLPixelFormatRGBA16Float, large);
    setScene(scaler, small);
    [scaler setValue:twoColors(scaler, small) forKey:@"colorTexture"];
    [scaler setValue:output forKey:@"outputTexture"];
    for (int frame = 0; frame < 4; frame++) {
        [scaler setValue:@(frame == 0) forKey:@"reset"];
        render(passTo(output), ^(id<MTLRenderCommandEncoder>) {});         // so that no frame passes with the one before it
        submit(^(id<MTLCommandBuffer> commands) { [(id<Effects>)scaler encodeToCommandBuffer:commands]; });
        expectTwoColors(output, [NSString stringWithFormat:@"frame %d", frame]);
    }
}

CASE("metalfx.frame-interpolator", 120) {
    id descriptor = descriptorOf(@"MTLFXFrameInterpolatorDescriptor");
    [descriptor setValue:@(MTLPixelFormatDepth32Float) forKey:@"depthTextureFormat"];
    [descriptor setValue:@(MTLPixelFormatRG16Float) forKey:@"motionTextureFormat"];
    id interpolator = [(id<Effects>)descriptor newFrameInterpolatorWithDevice:device];
    require(interpolator, @"no frame interpolator");
    id<MTLTexture> output = image(interpolator, @"outputTextureUsage", MTLPixelFormatRGBA16Float, large);
    setScene(interpolator, small);
    [interpolator setValuesForKeysWithDictionary:@{
        @"colorTexture" : twoColors(interpolator, large), @"prevColorTexture" : twoColors(interpolator, large), @"outputTexture" : output,
        @"deltaTime" : @(1.0f / 60), @"nearPlane" : @0.1f, @"farPlane" : @100.0f, @"fieldOfView" : @60.0f, @"aspectRatio" : @1.0f,
    }];
    submit(^(id<MTLCommandBuffer> commands) { [(id<Effects>)interpolator encodeToCommandBuffer:commands]; });
    expectTwoColors(output, @"between two frames");
}
