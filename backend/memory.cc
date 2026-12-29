// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include "device.h"
#include "util/u_math.h"

namespace adreno {

// The kernel hands out 16 KiB pages, so a request of two or more wastes little by having its own.
constexpr VkDeviceSize blockBytes = 256 << 10, largestShared = 32 << 10;
constexpr VkDeviceSize cacheLine = 64;                 // of the GPU: neighbours in a block must not share one
constexpr VkDeviceSize smallestWhole = 64 << 10, largestWhole = 32 << 20;

static uint32_t memoryType(Device *d, VkMemoryPropertyFlags wanted) {
    const auto &types = state(d).tu->physical_device->memory;
    const auto found = std::find(types.types, types.types + types.type_count, wanted);
    return uint32_t(found - types.types);
}

static bool allocateWhole(Device *d, VkDeviceSize bytes, VkMemoryPropertyFlags wanted, Allocation *out) {
    const auto &types = state(d).tu->physical_device->memory;
    const uint32_t type = memoryType(d, wanted);
    if (type == types.type_count)
        return false;
    const VkMemoryAllocateInfo info = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = bytes, .memoryTypeIndex = type};
    VkDeviceMemory handle;
    if (vkAllocateMemory(d->handle, &info, nullptr, &handle) != VK_SUCCESS)
        return false;
    const tu_device_memory *memory = tu_device_memory_from_handle(handle);
    *out = {.memory = handle, .bytes = bytes, .address = memory->iova,
            .contents = memory->bo ? memory->bo->map : nullptr, .block = nullptr, .whole = nullptr};
    return true;
}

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

static void reuse(Device *d, Pool &pool) {
    while (!pool.freed.empty() && state(d).jobs.done(pool.freed.front().job)) {
        const Pool::Range range = pool.freed.front();
        pool.freed.pop_front();
        util_vma_heap_free(&range.block->ranges, range.address, range.bytes);
        if (range.block->ranges.free_size == blockBytes && pool.blocks.size() > 1) {
            std::erase(pool.blocks, range.block);
            util_vma_heap_finish(&range.block->ranges);
            free(d, range.block->whole);
            delete range.block;
        }
    }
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
        if (!allocateWhole(d, blockBytes, properties(storage == Storage::Cached ? storage : Storage::Shared), &whole))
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
            .contents = storage == Storage::Private ? nullptr : contents, .block = block, .whole = nullptr};
    return true;
}

static void destroyWhole(Device *d, WholeBlock *block) {
    vkFreeMemory(d->handle, block->whole.memory, nullptr);
    delete block;
}

// Called with the cache locked. Completion and insertion are ordered, so only the oldest idle entry needs checking.
static void trimLocked(Device *d, WholeCache &cache, std::chrono::steady_clock::time_point now) {
    while (!cache.pending.empty() && state(d).jobs.done(cache.pending.front().job)) {
        WholeBlock *block = cache.pending.front().block;
        cache.pending.pop_front();
        cache.pendingBytes -= block->whole.bytes;
        block->idleSince = now;
        cache.idleBytes += block->whole.bytes;
        cache.idleBlocks.push_back(block);
    }
    while (!cache.idleBlocks.empty()) {
        WholeBlock *block = cache.idleBlocks.front();
        if (cache.idleBytes <= WholeCache::budget && now - block->idleSince < WholeCache::idle)
            break;
        cache.idleBlocks.pop_front();
        cache.idleBytes -= block->whole.bytes;
        destroyWhole(d, block);
    }
}

static bool allocateCachedWhole(Device *d, VkDeviceSize bytes, Storage storage, Allocation *out) {
    WholeCache &cache = state(d).wholeCache;
    const VkDeviceSize capacity = std::bit_ceil(std::max(bytes, smallestWhole));
    const uint32_t type = memoryType(d, properties(storage));
    WholeBlock *block = nullptr;
    {
        std::lock_guard lock(cache.mutex);
        trimLocked(d, cache, std::chrono::steady_clock::now());
        const auto match = std::find_if(cache.idleBlocks.begin(), cache.idleBlocks.end(), [&](const WholeBlock *one) {
            return one->storage == storage && one->memoryTypeIndex == type && one->whole.bytes == capacity;
        });
        if (match != cache.idleBlocks.end()) {
            block = *match;
            cache.idleBlocks.erase(match);
            cache.idleBytes -= capacity;
        }
    }
    if (!block) {
        Allocation whole;
        if (!allocateWhole(d, capacity, properties(storage), &whole))
            return false;
        block = new WholeBlock{.whole = whole, .storage = storage, .memoryTypeIndex = type};
    } else if (storage != Storage::Private) {
        memset(block->whole.contents, 0, bytes);
    }
    *out = block->whole;
    out->bytes = bytes;
    out->whole = block;
    return true;
}

static kern_return_t create(Device *d, const GpuBoCreate &request, void *contents, Allocation *out) {
    tu_device *tu = state(d).tu;
    struct tu_bo *bo;
    if (kern_return_t failed = tu_darwin_create(tu, request, &bo))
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
    *out = {.memory = tu_device_memory_to_handle(memory), .bytes = bo->size, .address = bo->iova,
            .contents = contents, .block = nullptr, .whole = nullptr};
    return KERN_SUCCESS;
}

kern_return_t importSurface(Device *d, uint32_t surfaceID, Allocation *out) {
    return create(d, {.object = surfaceID, .source = GpuBoSurface}, nullptr, out);
}

kern_return_t importPages(Device *d, void *pages, VkDeviceSize bytes, Allocation *out) {
    return create(d, {.object = reinterpret_cast<uintptr_t>(pages), .bytes = bytes, .source = GpuBoPages}, pages, out);
}

bool allocate(Device *d, VkDeviceSize bytes, VkDeviceSize alignment, Storage storage, Allocation *out, bool cacheable) {
    if (storage == Storage::Sparse)
        return create(d, {.bytes = bytes, .source = GpuBoNew, .flags = GpuBoSparse}, nullptr, out) == KERN_SUCCESS;
    if (cacheable && storage != Storage::Memoryless && bytes <= largestShared)
        return allocateRange(d, bytes, alignment, storage, out);
    if (cacheable && storage != Storage::Memoryless && bytes <= largestWhole &&
        std::has_single_bit(alignment) && alignment <= smallestWhole)
        return allocateCachedWhole(d, bytes, storage, out);
    return allocateWhole(d, bytes, properties(storage), out);
}

void free(Device *d, const Allocation &allocation) {
    if (allocation.whole) {
        if (allocation.whole->purgeable)
            return destroyWhole(d, allocation.whole);
        WholeCache &cache = state(d).wholeCache;
        std::lock_guard lock(cache.mutex);
        const VkDeviceSize capacity = allocation.whole->whole.bytes;
        trimLocked(d, cache, std::chrono::steady_clock::now());
        while (!cache.idleBlocks.empty() && cache.pendingBytes + cache.idleBytes + capacity > WholeCache::budget) {
            WholeBlock *oldest = cache.idleBlocks.front();
            cache.idleBlocks.pop_front();
            cache.idleBytes -= oldest->whole.bytes;
            destroyWhole(d, oldest);
        }
        if (cache.pendingBytes + capacity > WholeCache::budget) {
            destroyWhole(d, allocation.whole);
            return;
        }
        cache.pending.push_back({state(d).jobs.newest(), allocation.whole});
        cache.pendingBytes += capacity;
        trimLocked(d, cache, std::chrono::steady_clock::now());
        return;
    }
    if (!allocation.block) {
        vkFreeMemory(d->handle, allocation.memory, nullptr);
        return;
    }
    Pool &pool = allocation.block->cached ? state(d).cached : state(d).writeCombined;
    std::lock_guard lock(pool.mutex);
    pool.freed.push_back({state(d).jobs.newest(), allocation.block, allocation.address, align64(allocation.bytes, cacheLine)});
}

bool givePages(Device *d, const Allocation &allocation) {
    return tu_allocate_lazy_memory(state(d).tu, tu_device_memory_from_handle(allocation.memory)) == VK_SUCCESS;
}

void trim(Device *d, std::chrono::steady_clock::time_point now) {
    WholeCache &cache = state(d).wholeCache;
    std::lock_guard lock(cache.mutex);
    trimLocked(d, cache, now);
}

void drain(Device *d) {
    WholeCache &cache = state(d).wholeCache;
    std::lock_guard lock(cache.mutex);
    trimLocked(d, cache, std::chrono::steady_clock::now());
    for (WholeBlock *block : cache.idleBlocks)
        destroyWhole(d, block);
    cache.idleBlocks.clear();
    cache.idleBytes = 0;
}

Purgeable setPurgeable(Device *, const Allocation &allocation, Purgeable wanted) {
    static_assert(int(Purgeable::Keep) == GpuBoKeep && int(Purgeable::Volatile) == GpuBoVolatile && int(Purgeable::Empty) == GpuBoEmpty);
    if (allocation.block)
        return Purgeable::Keep;
    if (allocation.whole && wanted != Purgeable::Keep)
        allocation.whole->purgeable = true;
    const tu_device_memory *memory = tu_device_memory_from_handle(allocation.memory);
    const tu_bo *bo = memory->lazy ? memory->lazy_vma.kgsl.virtual_bo : memory->bo;
    GpuBoState state = {.handle = tu_darwin_handle(bo), .state = uint32_t(wanted)};
    return kernel::call(GpuMethodBoState, state, &state) == KERN_SUCCESS ? Purgeable(state.state) : Purgeable::Empty;
}

}  // namespace adreno
