// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "Barriers.h"

namespace {

struct Synchronization {
    VkPipelineStageFlags2 stages;
    VkAccessFlags2 reads, writes;
};
constexpr VkAccessFlags2 shaderReads = VK_ACCESS_2_SHADER_READ_BIT, shaderWrites = VK_ACCESS_2_SHADER_WRITE_BIT;
constexpr Synchronization synchronization[UnitCount] = {
    {VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT, 0},
    {VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT | VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT,
     shaderReads | VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT, shaderWrites},
    {VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, shaderReads, shaderWrites},
    {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT,
     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT},
    {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, shaderReads, shaderWrites},
    {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT},
    {VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT, VK_ACCESS_2_HOST_WRITE_BIT},
};

}  // namespace

Units unitsOf(MTLRenderStages stages) {
    return (stages & MTLRenderStageVertex ? bit(UnitVertex) : 0) |
           (stages & (MTLRenderStageFragment | MTLRenderStageTile) ? bit(UnitFragment) : 0) |
           (stages & (stagesOfMeshes | MTLRenderStageTile) ? bit(UnitCompute) : 0);
}

Units everyUnitOf(MTLStages stages) {
    constexpr MTLStages computes = MTLStageObject | MTLStageMesh | MTLStageDispatch | MTLStageAccelerationStructure;
    if (stages & ~(MTLStageVertex | MTLStageFragment | MTLStageBlit | computes)) return everyUnit;
    return Units((stages & MTLStageVertex ? bit(UnitCommand) | bit(UnitVertex) : 0) |
                 (stages & MTLStageFragment ? bit(UnitFragment) | bit(UnitAttachment) : 0) |
                 (stages & computes ? bit(UnitCommand) | bit(UnitCompute) : 0) |
                 (stages & MTLStageBlit ? bit(UnitTransfer) | bit(UnitCompute) : 0));     // which some textures are copied by
}

void record(VkCommandBuffer commands, const Barrier &barrier, VkDependencyFlags flags) {
    VkMemoryBarrier2 barriers[UnitCount];
    Units targets[UnitCount];
    uint32_t count = 0;
    for (int from = 0; from < UnitCount; from++) {
        const Units to = barrier.waits[from];
        if (!to) continue;
        uint32_t at = 0;
        while (at < count && targets[at] != to) at++;
        if (at == count) {
            targets[count] = to;
            VkMemoryBarrier2 &one = barriers[count++] = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            forEachBit(to, [&](unsigned unit) {
                one.dstStageMask |= synchronization[unit].stages;
                one.dstAccessMask |= synchronization[unit].reads | synchronization[unit].writes;
            });
        }
        barriers[at].srcStageMask |= synchronization[from].stages;
        barriers[at].srcAccessMask |= synchronization[from].writes;
    }
    if (!count) return;
    const VkDependencyInfo info = {
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .dependencyFlags = flags,
        .memoryBarrierCount = count,
        .pMemoryBarriers = barriers,
    };
    vkCmdPipelineBarrier2(commands, &info);
}
