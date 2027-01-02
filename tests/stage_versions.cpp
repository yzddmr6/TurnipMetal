// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "../driver/StageVersions.h"

#include <cstdio>

namespace {

int failures = 0;

void expect(bool condition, const char *what, int line) {
    if (condition) return;
    std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
    failures++;
}

#define CHECK(cond) expect((cond), #cond, __LINE__)

void testInitialStateAndReset() {
    StageVersions stage;
    BoundVersions bound;
    CHECK(bound.recordChanged(stage));
    CHECK(bound.memoryChanged(stage));
    CHECK(bound.codedChanged(stage));
    CHECK(bound.buffersChanged(stage, 0x1u));
    CHECK(!bound.buffersChanged(stage, 0u));

    bound.recordWritten(stage);
    bound.memorySynced(stage);
    bound.codedSynced(stage);
    bound.buffersBound(stage, 0x5u);
    CHECK(!bound.recordChanged(stage));
    CHECK(!bound.memoryChanged(stage));
    CHECK(!bound.codedChanged(stage));
    CHECK(!bound.buffersChanged(stage, 0x5u));
    // A slot outside the last bound mask is still unsynced until bound.
    CHECK(bound.buffersChanged(stage, 0x7u));

    bound.reset();
    CHECK(bound.recordChanged(stage));
    CHECK(bound.memoryChanged(stage));
    CHECK(bound.codedChanged(stage));
    CHECK(bound.buffersChanged(stage, 0x5u));
}

void testOffsetAndSamplerSkipMemoryCodedAndVertexBind() {
    StageVersions stage;
    BoundVersions bound;
    const uint32_t vbMask = 1u << 0;                   // vertex buffer at slot 0, uniform buffer at slot 1
    bound.recordWritten(stage);
    bound.memorySynced(stage);
    bound.codedSynced(stage);
    bound.buffersBound(stage, vbMask);

    // Uniform buffer offset or setBytes update at slot 1 (same memory): only record changes, not memory, coded, or vertex buffer 0.
    stage.touchBuffer(1, false);
    CHECK(bound.recordChanged(stage));
    CHECK(!bound.memoryChanged(stage));
    CHECK(!bound.codedChanged(stage));
    CHECK(!bound.buffersChanged(stage, vbMask));
    CHECK(bound.buffersChanged(stage, 1u << 1));
    bound.recordWritten(stage);
    CHECK(!bound.recordChanged(stage));

    // Sampler update: only record changes.
    stage.touchSampler();
    CHECK(bound.recordChanged(stage));
    CHECK(!bound.memoryChanged(stage));
    CHECK(!bound.codedChanged(stage));
    CHECK(!bound.buffersChanged(stage, vbMask));
    bound.recordWritten(stage);

    // Vertex buffer offset update at slot 0: record and vbMask change, memory and coded do not.
    stage.touchBuffer(0, false);
    CHECK(bound.recordChanged(stage));
    CHECK(!bound.memoryChanged(stage));
    CHECK(!bound.codedChanged(stage));
    CHECK(bound.buffersChanged(stage, vbMask));
    bound.buffersBound(stage, vbMask);
    CHECK(!bound.buffersChanged(stage, vbMask));

    // Buffer swap with a new AdrenoMemory at slot 2: memory changes, vbMask does not.
    stage.touchBuffer(2, true);
    CHECK(bound.recordChanged(stage));
    CHECK(bound.memoryChanged(stage));
    CHECK(!bound.codedChanged(stage));
    CHECK(!bound.buffersChanged(stage, vbMask));
    bound.memorySynced(stage);
    CHECK(!bound.memoryChanged(stage));
}

void testTextureCodedVsUncoded() {
    StageVersions stage;
    BoundVersions bound;
    bound.recordWritten(stage);
    bound.memorySynced(stage);
    bound.codedSynced(stage);

    // Swapping between two regular (uncoded) textures invalidates record and memory, not coded pipeline lookup.
    stage.touchTexture(true, false);
    CHECK(bound.recordChanged(stage));
    CHECK(bound.memoryChanged(stage));
    CHECK(!bound.codedChanged(stage));
    bound.recordWritten(stage);
    bound.memorySynced(stage);

    // Binding a coded texture flips codedChanged.
    stage.touchTexture(true, true);
    CHECK(bound.recordChanged(stage));
    CHECK(bound.memoryChanged(stage));
    CHECK(bound.codedChanged(stage));
    // recordWritten must not silently clear codedChanged.
    bound.recordWritten(stage);
    CHECK(bound.codedChanged(stage));
    bound.codedSynced(stage);
    CHECK(!bound.codedChanged(stage));
}

void testRewriteRecordOnly() {
    StageVersions stage;
    BoundVersions bound;
    bound.recordWritten(stage);
    bound.memorySynced(stage);
    bound.codedSynced(stage);
    bound.buffersBound(stage, 1u << 0);

    // Tessellation or threadgroup updates only require rewriting the argument record.
    bound.rewriteRecord();
    CHECK(bound.recordChanged(stage));
    CHECK(!bound.memoryChanged(stage));
    CHECK(!bound.codedChanged(stage));
    CHECK(!bound.buffersChanged(stage, 1u << 0));
}

void testSharedMetal4TableMultipleEncoders() {
    StageVersions shared;
    BoundVersions encoderA, encoderB;

    encoderA.recordWritten(shared);
    encoderA.memorySynced(shared);
    encoderA.codedSynced(shared);
    encoderA.buffersBound(shared, 0x3u);

    // Encoder A syncing must never clear pending updates for Encoder B.
    CHECK(encoderB.recordChanged(shared));
    CHECK(encoderB.memoryChanged(shared));
    CHECK(encoderB.codedChanged(shared));
    CHECK(encoderB.buffersChanged(shared, 0x3u));

    encoderB.recordWritten(shared);
    encoderB.memorySynced(shared);
    encoderB.codedSynced(shared);
    encoderB.buffersBound(shared, 0x3u);

    shared.touchBuffer(1, false);
    CHECK(encoderA.recordChanged(shared));
    CHECK(encoderB.recordChanged(shared));
    CHECK(encoderA.buffersChanged(shared, 0x3u));
    CHECK(encoderB.buffersChanged(shared, 0x3u));
    CHECK(!encoderA.memoryChanged(shared));
    CHECK(!encoderB.memoryChanged(shared));
}

void testShiftedVertexBufferSourceMask() {
    uint8_t sources[32] = {};
    // Non-shifted pipelines use Metal buffer index == Vulkan binding index.
    CHECK(vertexBufferSourceMask(0b1011u, false, sources) == 0b1011u);

    // Shifted pipelines map each used Vulkan binding to its Metal source slot.
    sources[0] = 4;
    sources[2] = 0;
    sources[5] = 4;                                    // duplicate source slot
    CHECK(vertexBufferSourceMask((1u << 0) | (1u << 2) | (1u << 5), true, sources) == ((1u << 4) | (1u << 0)));

    StageVersions stage;
    BoundVersions bound;
    const uint32_t mask = vertexBufferSourceMask((1u << 0) | (1u << 2), true, sources);
    bound.buffersBound(stage, mask);
    stage.touchBuffer(1, false);                       // unused by shifted bindings
    CHECK(!bound.buffersChanged(stage, mask));
    stage.touchBuffer(4, false);                       // used via sources[0]
    CHECK(bound.buffersChanged(stage, mask));
}

}  // namespace

void testDispatchCacheAndConcurrentOrder() {
    DispatchCache cache;
    const uint32_t tg1[3] = {8, 8, 1};
    const uint32_t tg2[3] = {16, 8, 1};

    CHECK(!cache.threadgroupMatches(tg1));
    cache.setFitting(tg1);
    CHECK(cache.threadgroupMatches(tg1));
    CHECK(!cache.threadgroupMatches(tg2));
    cache.invalidateFitting();
    CHECK(!cache.threadgroupMatches(tg1));

    // Unordered initial scope always needs memory and indirect registration.
    CHECK(cache.needsMemoryOrder(false, false, false, 1));
    CHECK(cache.needsIndirectOrder(false, 1, 1));

    // Same concurrent scope with unchanged pipeline, memories, and indirect set skips both scans.
    cache.markOrdered(1, 1);
    CHECK(!cache.needsMemoryOrder(false, false, false, 1));
    CHECK(!cache.needsIndirectOrder(false, 1, 1));

    // Serial encoders always re-register because each dispatch opens a new hazard scope.
    CHECK(cache.needsMemoryOrder(true, false, false, 1));
    CHECK(cache.needsIndirectOrder(true, 1, 1));

    // Pipeline or memory changes force memory scan; indirect version bump forces indirect scan.
    CHECK(cache.needsMemoryOrder(false, true, false, 1));
    CHECK(cache.needsMemoryOrder(false, false, true, 1));
    CHECK(!cache.needsIndirectOrder(false, 1, 1));
    CHECK(cache.needsIndirectOrder(false, 2, 1));

    // Scope advance (barrier, wait, or copy refresh) forces both scans again.
    CHECK(cache.needsMemoryOrder(false, false, false, 2));
    CHECK(cache.needsIndirectOrder(false, 1, 2));
    cache.markOrdered(2, 2);
    CHECK(!cache.needsMemoryOrder(false, false, false, 2));
    CHECK(!cache.needsIndirectOrder(false, 2, 2));

    // Resetting after indirect command execution forces re-registration on next dispatch.
    cache.resetOrder();
    CHECK(cache.needsMemoryOrder(false, false, false, 2));
    CHECK(cache.needsIndirectOrder(false, 2, 2));
}

int main() {
    testInitialStateAndReset();
    testOffsetAndSamplerSkipMemoryCodedAndVertexBind();
    testTextureCodedVsUncoded();
    testRewriteRecordOnly();
    testSharedMetal4TableMultipleEncoders();
    testShiftedVertexBufferSourceMask();
    testDispatchCacheAndConcurrentOrder();
    if (failures) return 1;
    std::puts("stage-versions: ok");
    return 0;
}
