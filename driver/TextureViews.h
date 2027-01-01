// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <vector>

namespace texture_views {

// Resolve compatible VkFormat views and whether the image needs VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT.
template <class Format>
inline bool resolve(Format base, bool anyView, std::vector<Format> &views, Format twin, bool allowTwin, Format atomicView,
                    bool hasAtomicView) {
    const bool expanded = anyView && !views.empty();
    if (!expanded) views.assign(1, base);
    if (!expanded && allowTwin && twin != base) views.push_back(twin);
    if (hasAtomicView) views.push_back(atomicView);
    return views.size() > 1;
}

}  // namespace texture_views
