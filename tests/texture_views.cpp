// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "../driver/TextureViews.h"
#include <cassert>
#include <vector>

int main() {
    constexpr int D32 = 126, RGBA8 = 37, RGBA8_SRGB = 43, R32U = 98, RG32U = 101, R64U = 110;

    // Depth/stencil with PixelFormatView (default Unknown usage): format::views() returns empty -> must stay non-mutable for UBWC.
    {
        std::vector<int> views;
        assert(!texture_views::resolve(D32, true, views, D32, true, R64U, false));
        assert(views == std::vector<int>{D32});
    }

    // Color texture with PixelFormatView and non-empty format::views() list stays mutable with all views preserved.
    {
        std::vector<int> views = {RGBA8, RGBA8_SRGB, R32U};
        assert(texture_views::resolve(RGBA8, true, views, RGBA8_SRGB, true, R64U, false));
        assert((views == std::vector<int>{RGBA8, RGBA8_SRGB, R32U}));
    }

    // Non-anyView color texture with sRGB twin becomes mutable with base + twin.
    {
        std::vector<int> views;
        assert(texture_views::resolve(RGBA8, false, views, RGBA8_SRGB, true, R64U, false));
        assert((views == std::vector<int>{RGBA8, RGBA8_SRGB}));
    }

    // Ten-bit texture suppresses twin view and stays non-mutable.
    {
        std::vector<int> views;
        assert(!texture_views::resolve(RGBA8, false, views, RGBA8_SRGB, false, R64U, false));
        assert(views == std::vector<int>{RGBA8});
    }

    // RG32Uint with ShaderAtomic appends R64_UINT and becomes mutable.
    {
        std::vector<int> views;
        assert(texture_views::resolve(RG32U, false, views, RG32U, true, R64U, true));
        assert((views == std::vector<int>{RG32U, R64U}));
    }
    return 0;
}
