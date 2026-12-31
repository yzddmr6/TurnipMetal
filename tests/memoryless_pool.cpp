// SPDX-License-Identifier: BSD-2-Clause-Patent
// Host tests for MemorylessPool: backing preference, slack bounds, alignment, caps, and trim accounting.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../driver/MemorylessPool.h"

#define CHECK(condition) \
    do { \
        if (!(condition)) { \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
            std::exit(1); \
        } \
    } while (0)

using Clock = std::chrono::steady_clock;
using Pool = MemorylessPool<int, Clock>;

constexpr uint64_t KiB = 1024, MiB = 1024 * 1024;

static void testPreferenceAndFallback() {
    Pool pool;
    std::vector<int> evicted;
    const auto t0 = Clock::now();
    pool.give(1, 0x100000, MiB, false, t0, evicted);
    pool.give(2, 0x200000, MiB, true, t0, evicted);
    CHECK(evicted.empty() && pool.virtualCount() == 1 && pool.backedCount() == 1 && pool.backedBytes() == MiB);
    // Zero-size requests must miss even while the pool is populated.
    CHECK(!pool.take(0, 64, false).has_value() && pool.virtualCount() == 1 && pool.backedCount() == 1);

    // preferPages=false picks virtual first, then falls back to backed.
    CHECK(pool.take(MiB, 64, false) == 1);
    CHECK(pool.virtualCount() == 0 && pool.backedCount() == 1 && pool.backedBytes() == MiB);
    CHECK(pool.take(MiB, 64, false) == 2);
    CHECK(pool.empty() && pool.backedBytes() == 0);

    // preferPages=true picks backed first, then falls back to virtual.
    pool.give(3, 0x300000, MiB, false, t0, evicted);
    pool.give(4, 0x400000, MiB, true, t0, evicted);
    CHECK(pool.take(MiB, 64, true) == 4);
    CHECK(pool.backedCount() == 0 && pool.backedBytes() == 0 && pool.virtualCount() == 1);
    CHECK(pool.take(MiB, 64, true) == 3);
    CHECK(pool.empty());
}

static void testSlackAndBestFit() {
    Pool pool;
    std::vector<int> evicted;
    const auto t0 = Clock::now();
    // 2 MiB is > 1 MiB * 1.25, so the tightened rule must reject it.
    pool.give(10, 0x100000, 2 * MiB, false, t0, evicted);
    CHECK(!pool.take(MiB, 64, false).has_value());

    // 1 MiB + 256 KiB is exactly on the 25% slack ceiling; 1 MiB + 128 KiB is tighter and must win.
    pool.give(11, 0x200000, MiB + 256 * KiB, false, t0, evicted);
    pool.give(12, 0x300000, MiB + 128 * KiB, false, t0, evicted);
    CHECK(pool.take(MiB, 64, false) == 12);
    CHECK(pool.take(MiB, 64, false) == 11);
    CHECK(!pool.take(MiB, 64, false).has_value());

    // Small requests use the same 25% ceiling: 16 KiB accepts 20 KiB and rejects 24 KiB (old 2x accepted 32 KiB).
    pool.give(13, 0x400000, 24 * KiB, false, t0, evicted);
    CHECK(!pool.take(16 * KiB, 64, false).has_value());
    pool.give(14, 0x500000, 20 * KiB, false, t0, evicted);
    CHECK(pool.take(16 * KiB, 64, false) == 14);
}

static void testAlignment() {
    Pool pool;
    std::vector<int> evicted;
    const auto t0 = Clock::now();
    pool.give(20, 0x100040, MiB, false, t0, evicted);
    CHECK(!pool.take(MiB, 256, false).has_value());
    pool.give(21, 0x200100, MiB + 64 * KiB, false, t0, evicted);
    CHECK(pool.take(MiB, 256, false) == 21);
    CHECK(pool.take(MiB, 64, false) == 20);
    CHECK(pool.empty());
}

static void testCapsAndBudget() {
    Pool pool;
    std::vector<int> evicted;
    const auto t0 = Clock::now();

    // Oversized backed allocation bypasses a populated pool without disturbing existing entries.
    pool.give(29, 0x080000, MiB, true, t0, evicted);
    pool.give(30, 0x100000, Pool::backedBudget + 1, true, t0, evicted);
    CHECK(evicted.size() == 1 && evicted[0] == 30 && pool.backedCount() == 1 && pool.backedBytes() == MiB);
    evicted.clear();
    CHECK(pool.take(MiB, 64, true) == 29 && pool.backedCount() == 0 && pool.backedBytes() == 0);

    // Byte budget evicts FIFO (including multiple entries in one give) and keeps page-rounded backedBytes() exact.
    pool.give(31, 0x200000, 30 * MiB - 1, true, t0, evicted);
    pool.give(32, 0x300000, 30 * MiB, true, t0, evicted);
    CHECK(evicted.empty() && pool.backedBytes() == 60 * MiB);
    pool.give(33, 0x400000, 70 * MiB, true, t0, evicted);
    CHECK(evicted.size() == 2 && evicted[0] == 31 && evicted[1] == 32 && pool.backedCount() == 1 && pool.backedBytes() == 70 * MiB);
    evicted.clear();
    // Withdrawing a non-page-sized entry decrements backedBytes() by the rounded charge back to 70 MiB.
    pool.give(34, 0x500000, 2 * MiB - 100, true, t0, evicted);
    CHECK(pool.backedBytes() == 72 * MiB);
    CHECK(pool.take(2 * MiB - 100, 64, true) == 34 && pool.backedBytes() == 70 * MiB);

    // Count cap for backed pool is 8.
    Pool smallBacked;
    for (int i = 0; i < 10; ++i)
        smallBacked.give(100 + i, 0x100000 + uint64_t(i) * MiB, MiB, true, t0, evicted);
    CHECK(smallBacked.backedCount() == Pool::backedMaxCount && smallBacked.backedBytes() == Pool::backedMaxCount * MiB);
    CHECK(evicted.size() == 2 && evicted[0] == 100 && evicted[1] == 101);
    evicted.clear();

    // Virtual pool keeps up to 16 without charging backedBytes().
    for (int i = 0; i < 18; ++i)
        smallBacked.give(200 + i, 0x1000000 + uint64_t(i) * MiB, MiB, false, t0, evicted);
    CHECK(smallBacked.virtualCount() == Pool::virtualKept && smallBacked.backedBytes() == Pool::backedMaxCount * MiB);
    CHECK(evicted.size() == 2 && evicted[0] == 200 && evicted[1] == 201);
}

static void testTrim() {
    Pool pool;
    std::vector<int> evicted, expired;
    const auto t0 = Clock::now();
    const auto t1 = t0 + std::chrono::seconds(1);
    const auto t2 = t0 + std::chrono::seconds(2);

    pool.give(1, 0x100000, 2 * MiB - 100, true, t0, evicted);
    pool.give(2, 0x200000, 3 * MiB, false, t0, evicted);
    pool.give(3, 0x300000, 4 * MiB, true, t2, evicted);
    CHECK(evicted.empty() && pool.backedBytes() == 6 * MiB);

    CHECK(pool.trim(t1, expired));
    CHECK(expired.size() == 2 && expired[0] == 1 && expired[1] == 2);
    CHECK(pool.backedCount() == 1 && pool.virtualCount() == 0 && pool.backedBytes() == 4 * MiB);
    expired.clear();

    CHECK(!pool.trim(t2, expired));
    CHECK(expired.size() == 1 && expired[0] == 3 && pool.empty() && pool.backedBytes() == 0);
}

int main() {
    testPreferenceAndFallback();
    testSlackAndBestFit();
    testAlignment();
    testCapsAndBudget();
    testTrim();
    std::puts("memoryless pool: ok");
    return 0;
}
