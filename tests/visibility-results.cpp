// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "../bench/VisibilityResults.h"
#include <array>
#include <cstdlib>

using Result = VisibilityResultCheck;

int main() {
    std::array<uint64_t, 4> contiguous = {1, 1, 1, 1};
    if (checkVisibilityResults(contiguous, 1, false) != Result::Correct) return EXIT_FAILURE;
    contiguous.back() = 7;
    if (checkVisibilityResults(contiguous, 1, false) != Result::WrongResult) return EXIT_FAILURE;
    std::array<uint64_t, 4> gapped = {1, 7, 1, 7};
    if (checkVisibilityResults(gapped, 2, false) != Result::Correct) return EXIT_FAILURE;
    gapped.back() = 1;
    if (checkVisibilityResults(gapped, 2, false) != Result::WrittenGap) return EXIT_FAILURE;
    std::array<uint64_t, 2> accumulated = {8, 8};
    if (checkVisibilityResults(accumulated, 1, true) != Result::Correct) return EXIT_FAILURE;
    accumulated.front() = 1;
    if (checkVisibilityResults(accumulated, 1, true) != Result::WrongResult) return EXIT_FAILURE;
}
