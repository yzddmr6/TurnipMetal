// SPDX-License-Identifier: BSD-2-Clause-Patent
// MetalFX temporal scaling on Metal 3 and Metal 4, and refusal of frame interpolation without Apple7.
#import "../Metal4.h"
#import <MetalFX/MetalFX.h>
#include <cmath>

namespace {

// Left half red, right half green in BGRA8Unorm.
void fillSplit(id<MTLTexture> image) {
    const NSUInteger width = image.width, height = image.height;
    std::vector<uint32_t> pixels(width * height);
    for (NSUInteger y = 0; y < height; y++)
        for (NSUInteger x = 0; x < width; x++) pixels[y * width + x] = x < width / 2 ? 0xffff0000u : 0xff00ff00u;
    fill(image, pixels.data(), 4);
}

void clearInputs(id<MTLTexture> color, id<MTLTexture> depth, id<MTLTexture> motion) {
    fillSplit(color);
    render(withDepth(passTo(motion, MTLClearColorMake(0, 0, 0, 0)), depth, 0.5), ^(id<MTLRenderCommandEncoder>) {});
}

// Checks every pixel is finite and the interiors away from the centre edge match the red and green halves.
void expectSplit(id<MTLTexture> output, NSString *what) {
    const std::vector<Color> pixels = colors(output);
    const NSUInteger width = output.width, height = output.height;
    int nonFinite = 0, wrong = 0;
    NSString *first;
    for (NSUInteger y = 0; y < height; y++) {
        for (NSUInteger x = 0; x < width; x++) {
            const Color c = pixels[y * width + x];
            if (!std::isfinite(c[0]) || !std::isfinite(c[1]) || !std::isfinite(c[2]) || !std::isfinite(c[3])) {
                nonFinite++;
                continue;
            }
            if (y < height / 4 || y >= 3 * height / 4) continue;
            const bool inLeft = x >= width / 8 && x < 3 * width / 8;
            const bool inRight = x >= 5 * width / 8 && x < 7 * width / 8;
            if (!inLeft && !inRight) continue;
            const Color want = inLeft ? Color{1, 0, 0, 1} : Color{0, 1, 0, 1};
            if (fabsf(c[0] - want[0]) <= 0.15f && fabsf(c[1] - want[1]) <= 0.15f && fabsf(c[2] - want[2]) <= 0.15f) continue;
            if (!wrong++) first = [NSString stringWithFormat:@"(%lu, %lu) is %@, not %@", x, y, text(c), text(want)];
        }
    }
    expect(!nonFinite, @"%@: %d non-finite pixels", what, nonFinite);
    expect(!wrong, @"%@: %d interior pixels are wrong; %@", what, wrong, first);
}

MTLFXTemporalScalerDescriptor *scalerDescriptor(NSUInteger inW, NSUInteger inH, NSUInteger outW, NSUInteger outH) {
    MTLFXTemporalScalerDescriptor *descriptor = [MTLFXTemporalScalerDescriptor new];
    descriptor.colorTextureFormat = MTLPixelFormatBGRA8Unorm;
    descriptor.depthTextureFormat = MTLPixelFormatDepth32Float;
    descriptor.motionTextureFormat = MTLPixelFormatRG16Float;
    descriptor.outputTextureFormat = MTLPixelFormatBGRA8Unorm;
    descriptor.inputWidth = inW;
    descriptor.inputHeight = inH;
    descriptor.outputWidth = outW;
    descriptor.outputHeight = outH;
    return descriptor;
}

void configure(id<MTLFXTemporalScalerBase> scaler, id<MTLTexture> color, id<MTLTexture> depth, id<MTLTexture> motion,
               id<MTLTexture> output, int frame) {
    static constexpr float jitter[][2] = {{0.0f, 0.0f}, {0.25f, -0.25f}, {-0.25f, 0.25f}};
    scaler.colorTexture = color;
    scaler.depthTexture = depth;
    scaler.motionTexture = motion;
    scaler.outputTexture = output;
    scaler.inputContentWidth = color.width;
    scaler.inputContentHeight = color.height;
    scaler.reset = (frame == 0);
    scaler.jitterOffsetX = jitter[frame][0];
    scaler.jitterOffsetY = jitter[frame][1];
    scaler.motionVectorScaleX = 1.0f;
    scaler.motionVectorScaleY = 1.0f;
}

void scaleMetal3(NSUInteger inW, NSUInteger inH, NSUInteger outW, NSUInteger outH, NSString *what) {
    id<MTLFXTemporalScaler> scaler = [scalerDescriptor(inW, inH, outW, outH) newTemporalScalerWithDevice:device];
    require(scaler, @"%@: no Metal 3 temporal scaler", what);
    id<MTLTexture> color = texture(textureDescriptor(MTLPixelFormatBGRA8Unorm, inW, inH, scaler.colorTextureUsage));
    id<MTLTexture> depth = texture(textureDescriptor(MTLPixelFormatDepth32Float, inW, inH,
                                                     scaler.depthTextureUsage | MTLTextureUsageRenderTarget));
    id<MTLTexture> motion = texture(textureDescriptor(MTLPixelFormatRG16Float, inW, inH,
                                                      scaler.motionTextureUsage | MTLTextureUsageRenderTarget));
    id<MTLTexture> output = texture(textureDescriptor(MTLPixelFormatBGRA8Unorm, outW, outH, scaler.outputTextureUsage));
    clearInputs(color, depth, motion);
    for (int frame = 0; frame < 3; frame++) {
        configure(scaler, color, depth, motion, output, frame);
        submit(^(id<MTLCommandBuffer> commands) { [scaler encodeToCommandBuffer:commands]; });
        if (frame == 0 || frame == 2) expectSplit(output, [NSString stringWithFormat:@"%@ frame %d", what, frame]);
    }
}

void scaleMetal4(NSUInteger inW, NSUInteger inH, NSUInteger outW, NSUInteger outH, NSString *what) {
    id<MTL4FXTemporalScaler> scaler = [scalerDescriptor(inW, inH, outW, outH) newTemporalScalerWithDevice:device
                                                                                                 compiler:metal4().compiler];
    require(scaler, @"%@: no Metal 4 temporal scaler", what);
    id<MTLTexture> color = used(texture(textureDescriptor(MTLPixelFormatBGRA8Unorm, inW, inH, scaler.colorTextureUsage)));
    id<MTLTexture> depth = used(texture(textureDescriptor(MTLPixelFormatDepth32Float, inW, inH,
                                                          scaler.depthTextureUsage | MTLTextureUsageRenderTarget)));
    id<MTLTexture> motion = used(texture(textureDescriptor(MTLPixelFormatRG16Float, inW, inH,
                                                           scaler.motionTextureUsage | MTLTextureUsageRenderTarget)));
    id<MTLTexture> output = used(texture(textureDescriptor(MTLPixelFormatBGRA8Unorm, outW, outH, scaler.outputTextureUsage)));
    clearInputs(color, depth, motion);
    for (int frame = 0; frame < 3; frame++) {
        configure(scaler, color, depth, motion, output, frame);
        run(^(id<MTL4CommandBuffer> commands) { [scaler encodeToCommandBuffer:commands]; });
        if (frame == 0 || frame == 2) expectSplit(output, [NSString stringWithFormat:@"%@ frame %d", what, frame]);
    }
}

}  // namespace

CASE("metalfx.temporal-scaler", 90) {
    require([MTLFXTemporalScalerDescriptor supportsDevice:device], @"MTLFXTemporalScalerDescriptor does not support the device");
    const float minScale = [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:device];
    const float maxScale = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:device];
    expect(minScale >= 1.0f && maxScale >= 2.0f, @"temporal scale bounds are [%g, %g]", minScale, maxScale);
    if (![device supportsFamily:MTLGPUFamilyApple7]) {
        expect(![MTLFXFrameInterpolatorDescriptor supportsDevice:device],
               @"frame interpolation is reported without the family Apple7");
        expect(![MTLFXTemporalDenoisedScalerDescriptor supportsDevice:device],
               @"temporal denoised scaling is reported without the family Apple7");
        if ([device supportsFamily:MTLGPUFamilyMetal4]) {
            expect(![MTLFXFrameInterpolatorDescriptor supportsMetal4FX:device],
                   @"Metal 4 frame interpolation is reported without the family Apple7");
            expect(![MTLFXTemporalDenoisedScalerDescriptor supportsMetal4FX:device],
                   @"Metal 4 temporal denoised scaling is reported without the family Apple7");
        }
        MTLFXFrameInterpolatorDescriptor *interpolator = [MTLFXFrameInterpolatorDescriptor new];
        interpolator.colorTextureFormat = MTLPixelFormatBGRA8Unorm;
        interpolator.outputTextureFormat = MTLPixelFormatBGRA8Unorm;
        interpolator.depthTextureFormat = MTLPixelFormatDepth32Float;
        interpolator.motionTextureFormat = MTLPixelFormatRG16Float;
        interpolator.inputWidth = interpolator.outputWidth = 128;
        interpolator.inputHeight = interpolator.outputHeight = 128;
        expect(![interpolator newFrameInterpolatorWithDevice:device],
               @"a frame interpolator is made without the family Apple7");
    }
    scaleMetal3(160, 90, 320, 180, @"Metal 3 2x");
    if (maxScale >= 3.0f) scaleMetal3(160, 90, 480, 270, @"Metal 3 3x");
}

CASE("metalfx.temporal-scaler-metal4", 90) {
    if (![device supportsFamily:MTLGPUFamilyMetal4]) refused(@"it is not of the family Metal4");
    require([MTLFXTemporalScalerDescriptor supportsMetal4FX:device], @"MTLFXTemporalScalerDescriptor does not support Metal 4");
    const float maxScale = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:device];
    scaleMetal4(160, 90, 320, 180, @"Metal 4 2x");
    if (maxScale >= 3.0f) scaleMetal4(160, 90, 480, 270, @"Metal 4 3x");
}
