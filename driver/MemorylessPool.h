// SPDX-License-Identifier: BSD-2-Clause-Patent
// Idle pools for Memoryless allocations, split by whether Mesa has backed the object with physical pages.
// Keeping unbacked virtual ranges apart from backed allocations lets the driver prefer the matching kind
// without letting unused physical pages pile up beyond backedBudget.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>
#include <vector>

template <typename Handle, typename Clock = std::chrono::steady_clock> class MemorylessPool {
public:
    static constexpr uint64_t pageBytes = 4096;                  // matches adreno::pageBytes
    static constexpr size_t virtualKept = 16;                    // unbacked virtual ranges hold no physical pages
    static constexpr size_t backedMaxCount = 8;
    // One 3392x2400 RGBA16F fullscreen attachment is 62.11 MiB (65.13 MB); 96 MiB holds one plus depth/tile spill.
    static constexpr uint64_t backedBudget = 96ull << 20;

    static constexpr uint64_t charge(uint64_t bytes) {
        return bytes > UINT64_MAX - (pageBytes - 1) ? bytes : (bytes + pageBytes - 1) & ~(pageBytes - 1);
    }

    std::optional<Handle> take(uint64_t bytes, uint64_t align, bool preferPages) {
        if (!bytes) return std::nullopt;
        auto takeFrom = [&](std::vector<Entry> &pool, uint64_t *total) -> std::optional<Handle> {
            const uint64_t slack = bytes / 4;
            auto best = pool.end();
            for (auto it = pool.begin(); it != pool.end(); ++it) {
                if (it->bytes >= bytes && it->bytes - bytes <= slack && (!align || it->address % align == 0) &&
                    (best == pool.end() || it->bytes < best->bytes))
                    best = it;
            }
            if (best == pool.end()) return std::nullopt;
            Handle handle = best->handle;
            if (total) *total -= charge(best->bytes);
            pool.erase(best);
            return handle;
        };
        if (preferPages) {
            if (auto found = takeFrom(_backed, &_backedBytes)) return found;
            return takeFrom(_virtual, nullptr);
        }
        if (auto found = takeFrom(_virtual, nullptr)) return found;
        return takeFrom(_backed, &_backedBytes);
    }

    void give(Handle handle, uint64_t address, uint64_t bytes, bool backed, typename Clock::time_point now, std::vector<Handle> &evicted) {
        if (backed) {
            const uint64_t cost = charge(bytes);
            if (cost > backedBudget) {
                evicted.push_back(handle);
                return;
            }
            _backed.push_back({handle, address, bytes, now});
            _backedBytes += cost;
            while (_backed.size() > backedMaxCount || _backedBytes > backedBudget) {
                const Entry &oldest = _backed.front();
                _backedBytes -= charge(oldest.bytes);
                evicted.push_back(oldest.handle);
                _backed.erase(_backed.begin());
            }
            return;
        }
        _virtual.push_back({handle, address, bytes, now});
        while (_virtual.size() > virtualKept) {
            evicted.push_back(_virtual.front().handle);
            _virtual.erase(_virtual.begin());
        }
    }

    // Moves entries with since <= latest into expired; returns true while either pool still holds entries.
    bool trim(typename Clock::time_point latest, std::vector<Handle> &expired) {
        auto sweep = [&](std::vector<Entry> &pool, uint64_t *total) {
            const auto kept = std::ranges::find_if(pool, [latest](const Entry &one) { return one.since > latest; });
            for (auto it = pool.begin(); it != kept; ++it) {
                if (total) *total -= charge(it->bytes);
                expired.push_back(it->handle);
            }
            pool.erase(pool.begin(), kept);
        };
        sweep(_backed, &_backedBytes);
        sweep(_virtual, nullptr);
        return !empty();
    }

    bool empty() const { return _backed.empty() && _virtual.empty(); }
    uint64_t backedBytes() const { return _backedBytes; }
    size_t backedCount() const { return _backed.size(); }
    size_t virtualCount() const { return _virtual.size(); }

private:
    struct Entry {
        Handle handle;
        uint64_t address;
        uint64_t bytes;
        typename Clock::time_point since;
    };
    std::vector<Entry> _virtual;
    std::vector<Entry> _backed;
    uint64_t _backedBytes = 0;
};
