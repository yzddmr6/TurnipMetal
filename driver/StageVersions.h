// SPDX-License-Identifier: BSD-2-Clause-Patent
// Monotonic version counters for one stage's bound arguments, split by what changes: the written record, the set of referenced memories or
// copied textures, coded textures that choose a pipeline variant, and individual buffer slots for vertex buffer binding. Multiple encoders
// may observe one Metal 4 argument table, so readers never clear state on the table; each keeps its own BoundVersions.
#pragma once
#include <bit>
#include <cstdint>

// Converts a pipeline's Vulkan vertex-buffer binding mask into the mask of Metal buffer slots it reads from.
inline uint32_t vertexBufferSourceMask(uint32_t used, bool shifted, const uint8_t (&sources)[32]) {
    if (!shifted) return used;
    uint32_t mask = 0;
    for (uint32_t remaining = used; remaining; remaining &= remaining - 1) {
        const uint8_t source = sources[std::countr_zero(remaining)];
        if (source < 31) mask |= uint32_t(1) << source;
    }
    return mask;
}

struct StageVersions {
    static constexpr unsigned maxBuffers = 31;

    uint64_t record = 1;
    uint64_t memory = 1;
    uint64_t coded = 1;
    uint64_t anyBuffer = 1;
    uint64_t buffer[maxBuffers];

    constexpr StageVersions() : buffer{} {
        for (uint64_t &v : buffer) v = 1;
    }

    void touchBuffer(unsigned index, bool memoryChanged) {
        record++;
        anyBuffer++;
        if (index < maxBuffers) buffer[index]++;
        if (memoryChanged) memory++;
    }
    void touchTexture(bool memoryChanged, bool codedChanged) {
        record++;
        if (memoryChanged) memory++;
        if (codedChanged) coded++;
    }
    void touchSampler() { record++; }
};

class BoundVersions {
public:
    bool recordChanged(const StageVersions &stage) const { return _record != stage.record; }
    void recordWritten(const StageVersions &stage) { _record = stage.record; }
    void rewriteRecord() { _record = 0; }

    bool memoryChanged(const StageVersions &stage) const { return _memory != stage.memory; }
    void memorySynced(const StageVersions &stage) { _memory = stage.memory; }

    bool codedChanged(const StageVersions &stage) const { return _coded != stage.coded; }
    void codedSynced(const StageVersions &stage) { _coded = stage.coded; }

    bool buffersChanged(const StageVersions &stage, uint32_t sourceMask) const {
        if (!sourceMask) return false;
        if (sourceMask == _boundBufferMask && _boundAnyBuffer == stage.anyBuffer) return false;
        for (uint32_t mask = sourceMask; mask; mask &= mask - 1) {
            const unsigned i = std::countr_zero(mask);
            if (i < StageVersions::maxBuffers && _buffer[i] != stage.buffer[i]) return true;
        }
        return false;
    }
    void buffersBound(const StageVersions &stage, uint32_t sourceMask) {
        for (uint32_t mask = sourceMask; mask; mask &= mask - 1) {
            const unsigned i = std::countr_zero(mask);
            if (i < StageVersions::maxBuffers) _buffer[i] = stage.buffer[i];
        }
        _boundBufferMask = sourceMask;
        _boundAnyBuffer = stage.anyBuffer;
    }

    void reset() { *this = BoundVersions{}; }

private:
    uint64_t _record = 0;
    uint64_t _memory = 0;
    uint64_t _coded = 0;
    uint64_t _boundAnyBuffer = 0;
    uint32_t _boundBufferMask = 0;
    uint64_t _buffer[StageVersions::maxBuffers] = {};
};

// Tracks cached compute pipeline selection and concurrent-scope hazard registration across dispatches.
struct DispatchCache {
    uint32_t threads[3] = {};
    uint32_t orderedScope = 0;
    uint64_t orderedIndirect = 0;
    bool hasFitting = false;

    bool threadgroupMatches(const uint32_t (&asked)[3]) const {
        return hasFitting && threads[0] == asked[0] && threads[1] == asked[1] && threads[2] == asked[2];
    }
    void setFitting(const uint32_t (&asked)[3]) {
        threads[0] = asked[0];
        threads[1] = asked[1];
        threads[2] = asked[2];
        hasFitting = true;
    }
    void invalidateFitting() { hasFitting = false; }
    bool needsMemoryOrder(bool serial, bool pipelineChanged, bool memoryChanged, uint32_t currentScope) const {
        return serial || pipelineChanged || memoryChanged || orderedScope != currentScope;
    }
    bool needsIndirectOrder(bool serial, uint64_t indirectVersion, uint32_t currentScope) const {
        return serial || orderedIndirect != indirectVersion || orderedScope != currentScope;
    }
    void markOrdered(uint32_t currentScope, uint64_t indirectVersion) {
        orderedScope = currentScope;
        orderedIndirect = indirectVersion;
    }
    void resetOrder() { orderedScope = 0; }
};
