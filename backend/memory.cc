// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <algorithm>
#include "device.h"
#include "util/u_math.h"

namespace adreno {

// The kernel hands out 16 KiB pages, so a request of two or more wastes little by having its own.
constexpr VkDeviceSize kernelPage = 16 << 10, blockBytes = 256 << 10, largestShared = 32 << 10;
// A picture as large as the panel, 3392x2400 of 32 bits, takes 31.2 MiB. A process keeps two of those.
constexpr VkDeviceSize largestKept = 32 << 20, mostKept = 2 * largestKept;
constexpr VkDeviceSize cacheLine = 64;                 // of the GPU: neighbours in a block must not share one

static VkMemoryPropertyFlags properties(Storage storage) {
    constexpr VkMemoryPropertyFlags device = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    constexpr VkMemoryPropertyFlags shared = device | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    switch (storage) {
    case Storage::Private: return device;
    case Storage::Shared: return shared;
    case Storage::Cached: return shared | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    case Storage::Memoryless: return device | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT;
    case Storage::Sparse: break;
    }
    UNREACHABLE("a storage");
}

tu_device_memory *Kept::take(std::deque<Piece>::iterator piece) {
    tu_device_memory *memory = piece->memory;
    bytes -= memory->size;
    pieces.erase(piece);
    return memory;
}

// The best fit of what is kept, zeroed. More than an eighth too much is no fit.
static tu_device_memory *takeKept(Device *d, VkDeviceSize bytes, uint32_t type) {
    Kept &kept = state(d).kept;
    tu_device_memory *memory;
    {
        std::lock_guard lock(kept.mutex);
        if (kept.pieces.empty())
            return nullptr;
        const Jobs::Unfinished unfinished(state(d).jobs);
        auto best = kept.pieces.end();
        for (auto one = kept.pieces.begin(); one != kept.pieces.end(); ++one) {
            const VkDeviceSize has = one->memory->size;
            if (one->memory->vk.memory_type_index == type && has >= bytes && has <= bytes + bytes / 8 &&
                (best == kept.pieces.end() || has < best->memory->size) && !unfinished.newest(one->users))
                best = one;
        }
        if (best == kept.pieces.end())
            return nullptr;
        memory = kept.take(best);
    }
    memset(memory->bo->map, 0, memory->size);
    return memory;
}

static bool allocateWhole(Device *d, VkDeviceSize bytes, Storage storage, Allocation *out) {
    bytes = align64(bytes, kernelPage);
    // The CPU zeroes what is used again, so it gets to see private memory too.
    const bool keeps = storage != Storage::Memoryless && bytes <= largestKept;
    const auto &types = state(d).tu->physical_device->memory;
    const auto wanted = properties(keeps && storage == Storage::Private ? Storage::Shared : storage);
    const uint32_t type = std::find(types.types, types.types + types.type_count, wanted) - types.types;
    if (type == types.type_count)
        return false;
    tu_device_memory *memory = keeps ? takeKept(d, bytes, type) : nullptr;
    if (!memory) {
        const VkMemoryAllocateInfo info = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = bytes, .memoryTypeIndex = type};
        VkDeviceMemory handle;
        VkResult result = vkAllocateMemory(d->handle, &info, nullptr, &handle);
        if (result != VK_SUCCESS) {
            // The kernel may have the memory once nothing is kept.
            trim(d, {});
            result = vkAllocateMemory(d->handle, &info, nullptr, &handle);
        }
        if (result != VK_SUCCESS)
            return false;
        memory = tu_device_memory_from_handle(handle);
    }
    *out = {.memory = tu_device_memory_to_handle(memory), .bytes = memory->size, .address = memory->iova,
            .contents = memory->bo && storage != Storage::Private ? memory->bo->map : nullptr, .since = state(d).jobs.newest()};
    return true;
}

static void reuse(Device *d, Pool &pool) {
    pool.freed.collect(state(d).jobs, [&](const Pool::Range &range) {
        util_vma_heap_free(&range.block->ranges, range.address, range.bytes);
        if (range.block->ranges.free_size == blockBytes && pool.blocks.size() > 1) {
            std::erase(pool.blocks, range.block);
            util_vma_heap_finish(&range.block->ranges);
            free(d, range.block->whole);
            delete range.block;
        }
    });
}

static bool allocateRange(Device *d, VkDeviceSize bytes, VkDeviceSize alignment, Storage storage, Allocation *out) {
    Pool &pool = storage == Storage::Cached ? state(d).cached : state(d).writeCombined;
    std::unique_lock lock(pool.mutex);
    reuse(d, pool);

    const VkDeviceSize taken = align64(bytes, cacheLine);
    uint64_t address = 0;
    Block *block = nullptr;
    for (size_t i = 0; i < pool.blocks.size() && !address; i++) {
        block = pool.blocks[i];
        address = util_vma_heap_alloc(&block->ranges, taken, std::max(alignment, cacheLine));
    }
    if (!address) {
        Allocation whole;
        if (!allocateWhole(d, blockBytes, storage == Storage::Cached ? storage : Storage::Shared, &whole))
            return false;
        block = new Block{.whole = whole, .cached = storage == Storage::Cached};
        util_vma_heap_init(&block->ranges, whole.address, blockBytes);
        pool.blocks.push_back(block);
        address = util_vma_heap_alloc(&block->ranges, taken, std::max(alignment, cacheLine));
    }
    lock.unlock();

    const VkDeviceSize offset = address - block->whole.address;
    char *contents = static_cast<char *>(block->whole.contents) + offset;
    memset(contents, 0, taken);
    *out = {.memory = block->whole.memory, .offset = offset, .bytes = bytes, .address = address,
            .contents = storage == Storage::Private ? nullptr : contents, .block = block, .since = state(d).jobs.newest()};
    return true;
}

static kern_return_t create(Device *d, const GpuBoCreate &request, void *contents, Allocation *out) {
    tu_device *tu = state(d).tu;
    struct tu_bo *bo;
    kern_return_t failed = tu_darwin_create(tu, request, &bo);
    if (failed == kIOReturnNoMemory || failed == kIOReturnNoResources) {
        trim(d, {});
        failed = tu_darwin_create(tu, request, &bo);
    }
    if (failed)
        return failed;
    const VkMemoryAllocateInfo info = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = bo->size};
    auto *memory = static_cast<tu_device_memory *>(vk_device_memory_create(&tu->vk, &info, nullptr, sizeof(tu_device_memory)));
    if (!memory) {
        tu_bo_finish(tu, bo);
        return kIOReturnNoMemory;
    }
    memory->bo = bo;
    memory->iova = bo->iova;
    memory->size = bo->size;
    memory->refcnt = 1;
    vk_memory_budget_add(tu->physical_device->memory_budget, 0, bo->size);    // vkFreeMemory takes it off
    *out = {.memory = tu_device_memory_to_handle(memory), .bytes = bo->size, .address = bo->iova, .contents = contents};
    return KERN_SUCCESS;
}

kern_return_t importSurface(Device *d, uint32_t surfaceID, Allocation *out) {
    return create(d, {.object = surfaceID, .source = GpuBoSurface}, nullptr, out);
}

kern_return_t importPages(Device *d, void *pages, VkDeviceSize bytes, Allocation *out) {
    return create(d, {.object = reinterpret_cast<uintptr_t>(pages), .bytes = bytes, .source = GpuBoPages}, pages, out);
}

bool allocate(Device *d, VkDeviceSize bytes, VkDeviceSize alignment, Storage storage, Allocation *out) {
    if (storage == Storage::Sparse)
        return create(d, {.bytes = bytes, .source = GpuBoNew, .flags = GpuBoSparse}, nullptr, out) == KERN_SUCCESS;
    if (bytes > largestShared || storage == Storage::Memoryless)
        return allocateWhole(d, bytes, storage, out);
    return allocateRange(d, bytes, alignment, storage, out);
}

static void free(Device *d, const std::vector<tu_device_memory *> &memory) {
    for (tu_device_memory *one : memory)
        vkFreeMemory(d->handle, tu_device_memory_to_handle(one), nullptr);
}

void free(Device *d, const Allocation &allocation) {
    if (!allocation.block) {
        vkFreeMemory(d->handle, allocation.memory, nullptr);
        return;
    }
    Pool &pool = allocation.block->cached ? state(d).cached : state(d).writeCombined;
    std::lock_guard lock(pool.mutex);
    pool.freed.add({allocation.since, state(d).jobs.newest()}, {allocation.block, allocation.address, align64(allocation.bytes, cacheLine)});
}

bool keep(Device *d, const Allocation &allocation) {
    if (allocation.block || allocation.bytes > largestKept) {
        free(d, allocation);
        return false;
    }
    Kept &kept = state(d).kept;
    std::vector<tu_device_memory *> excess;            // freed without the lock
    {
        std::lock_guard lock(kept.mutex);
        kept.pieces.push_back({tu_device_memory_from_handle(allocation.memory), {allocation.since, state(d).jobs.newest()},
                               std::chrono::steady_clock::now()});
        kept.bytes += allocation.bytes;
        while (kept.bytes > mostKept)
            excess.push_back(kept.take(kept.pieces.begin()));
    }
    free(d, excess);
    return true;
}

bool trim(Device *d, std::chrono::nanoseconds age) {
    Kept &kept = state(d).kept;
    std::vector<tu_device_memory *> old;
    bool more;
    {
        std::lock_guard lock(kept.mutex);
        const auto latest = std::chrono::steady_clock::now() - age;
        while (!kept.pieces.empty() && kept.pieces.front().since <= latest)
            old.push_back(kept.take(kept.pieces.begin()));
        more = !kept.pieces.empty();
    }
    free(d, old);
    return more;
}

bool givePages(Device *d, const Allocation &allocation) {
    return tu_allocate_lazy_memory(state(d).tu, tu_device_memory_from_handle(allocation.memory)) == VK_SUCCESS;
}

LazyState lazyState(const Allocation &allocation) {
    if (allocation.block)
        return LazyState::Backed;
    if (!allocation.memory)
        return LazyState::Unbacked;
    tu_device_memory *memory = tu_device_memory_from_handle(allocation.memory);
    if (!memory->lazy)
        return memory->bo ? LazyState::Backed : LazyState::Unbacked;
    mtx_lock(&memory->lazy_mutex);
    const LazyState result = memory->bo ? LazyState::Backed
                                        : memory->lazy_initialized ? LazyState::Failed : LazyState::Unbacked;
    mtx_unlock(&memory->lazy_mutex);
    return result;
}

Purgeable setPurgeable(Device *, const Allocation &allocation, Purgeable wanted) {
    static_assert(int(Purgeable::Keep) == GpuBoKeep && int(Purgeable::Volatile) == GpuBoVolatile && int(Purgeable::Empty) == GpuBoEmpty);
    if (allocation.block)
        return Purgeable::Keep;
    const tu_device_memory *memory = tu_device_memory_from_handle(allocation.memory);
    const tu_bo *bo = memory->lazy ? memory->lazy_vma.kgsl.virtual_bo : memory->bo;
    GpuBoState state = {.handle = tu_darwin_handle(bo), .state = uint32_t(wanted)};
    return kernel::call(GpuMethodBoState, state, &state) == KERN_SUCCESS ? Purgeable(state.state) : Purgeable::Empty;
}

}  // namespace adreno
