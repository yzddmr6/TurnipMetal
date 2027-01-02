// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal's pixel and vertex formats as this GPU holds them.
#pragma once
#import "MetalSPI.h"
#include "../shader_abi.h"

#include <vector>

namespace format {

// The formats Metal's public header does not name.
constexpr MTLPixelFormat YCBCR8_420_2P = MTLPixelFormat(500), YCBCR8_422_2P = MTLPixelFormat(502), YCBCR8_444_2P = MTLPixelFormat(503),
                         YCBCR10_420_2P = MTLPixelFormat(505), YCBCR10_422_2P = MTLPixelFormat(506), YCBCR10_444_2P = MTLPixelFormat(507),
                         RGB8_420_2P = MTLPixelFormat(540), RGB8_422_2P = MTLPixelFormat(541), RGB8_444_2P = MTLPixelFormat(542),
                         RGB10_420_2P = MTLPixelFormat(543), RGB10_422_2P = MTLPixelFormat(544), RGB10_444_2P = MTLPixelFormat(545),
                         YCBCR8_420_2P_sRGB = MTLPixelFormat(520), YCBCR8_422_2P_sRGB = MTLPixelFormat(522),
                         YCBCR8_444_2P_sRGB = MTLPixelFormat(523),
                         RGB10A8_2P_XR10 = MTLPixelFormat(550), RGB10A8_2P_XR10_sRGB = MTLPixelFormat(551);
// Deprecated in the macOS 15 SDK headers, still used by Apple1-Apple7 clients.
constexpr MTLPixelFormat PVRTC_RGB_2BPP = MTLPixelFormat(160), PVRTC_RGB_2BPP_sRGB = MTLPixelFormat(161),
                         PVRTC_RGB_4BPP = MTLPixelFormat(162), PVRTC_RGB_4BPP_sRGB = MTLPixelFormat(163),
                         PVRTC_RGBA_2BPP = MTLPixelFormat(164), PVRTC_RGBA_2BPP_sRGB = MTLPixelFormat(165),
                         PVRTC_RGBA_4BPP = MTLPixelFormat(166), PVRTC_RGBA_4BPP_sRGB = MTLPixelFormat(167);

enum class Values : uint8_t { Float, Unsigned, Signed };

struct Info {
    VkFormat format;                                   // VK_FORMAT_UNDEFINED: this GPU has no form of it
    uint8_t blockBytes, blockWidth, blockHeight;
    Values values;
    VkImageAspectFlags aspects;
};
const Info &info(MTLPixelFormat);
// Eight samples of an attachment at most have 512 bits, as tu_formats.cc says.
inline bool takesSamples(const Info &format, NSUInteger samples) { return samples < 8 || format.blockBytes <= 8; }
// 16 bits of more than two components, which this GPU's compute functions do not write, as tu_formats.cc says.
inline bool isPacked(const Info &format) { return format.format >= VK_FORMAT_R4G4B4A4_UNORM_PACK16 && format.format <= VK_FORMAT_A1R5G5B5_UNORM_PACK16; }
// PVRTC1 has no hardware decoder on Adreno 830; the driver holds decoded RGBA8 texels instead.
inline bool isPVRTC(MTLPixelFormat metal) { return metal >= PVRTC_RGB_2BPP && metal <= PVRTC_RGBA_4BPP_sRGB; }
inline bool pvrtcHasAlpha(MTLPixelFormat metal) { return metal >= PVRTC_RGBA_2BPP && metal <= PVRTC_RGBA_4BPP_sRGB; }
MTLPixelFormat twin(MTLPixelFormat);                   // the same texels with the other transfer function, linear or sRGB; or itself

// How a surface holds a format whose texels are codes, see shader::TextureCodes, or none for one that holds colours.
enum class Codes : uint8_t { YCbCr, Components, Extended, ExtendedWords };
struct Coded {
    VkFormat format;                                   // of the first plane
    uint8_t texelBytes;
    MTLPixelFormat second;                             // of the second plane, invalid when there is none
    uint8_t secondX, secondY;                          // texels of the first plane per texel of the second
    Codes codes;
    uint8_t bits;
    bool srgb;                                         // the codes are of colours encoded with sRGB's curve
};
const Coded *coded(MTLPixelFormat);

enum class YCbCrMatrix : uint8_t { BT601, BT709, BT2020, Codes };
shader::TextureCodes decoding(const Coded &, YCbCrMatrix, bool fullRange);     // the last two are for video
// A texel of an extended range in one plane, and the colour that an image holds for it.
void decode(const Coded &, const char *codes, __fp16 (&color)[4]);
void encode(const Coded &, const __fp16 (&color)[4], char *codes);

VkFormatFeatureFlags2 features(VkPhysicalDevice, VkFormat);

// What the texels of an image of FORMAT can also be seen as: the colours of as many bytes. None for blocks, depth and stencil.
std::vector<VkFormat> views(VkFormat);

VkFormat vertex(MTLVertexFormat, bool toFloat);        // VK_FORMAT_UNDEFINED: this GPU cannot fetch it for such an attribute

}  // namespace format
