// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <cstddef>
#include <cstdint>
#include <span>

enum class VisibilityResultCheck { Correct, WrongResult, WrittenGap };

// Each counting query covers one pixel, with an initial value of seven in every word.
inline VisibilityResultCheck checkVisibilityResults(std::span<const uint64_t> words, std::size_t stride, bool accumulate) {
    for (std::size_t i = 0; i < words.size(); ++i) {
        if (i % stride == 0) {
            if (words[i] != (accumulate ? 8u : 1u)) return VisibilityResultCheck::WrongResult;
        } else if (words[i] != 7) return VisibilityResultCheck::WrittenGap;
    }
    return VisibilityResultCheck::Correct;
}
