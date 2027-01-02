// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <algorithm>
#include <bit>
#include <cmath>
#include "device.h"
#include "util/hash_table.h"

namespace adreno {

// What an unbound texture is read and written through is a descriptor of zeroes, so these are never given to anyone.
constexpr uint32_t emptySlots = 1 + maxLevels, firstCapacity = 1024;

size_t SamplerHash::operator()(const shader::SamplerState &state) const {
    static_assert(std::is_trivially_copyable_v<shader::SamplerState> && sizeof(shader::SamplerState) == 24, "hashed as bytes");
    return _mesa_hash_data(&state, sizeof(state));
}

uint64_t heapAddress(Device *d) { return state(d).heap.address.load(std::memory_order_acquire); }

static void *descriptor(Heap &heap, uint32_t slot) {
    return static_cast<char *>(heap.memory.contents) + size_t(slot) * shader::heapSlotBytes;
}

static bool grow(Device *d, uint32_t needed) {
    Heap &heap = state(d).heap;
    const uint32_t capacity = std::max(std::bit_ceil(needed), firstCapacity);
    Allocation bigger;
    if (!allocate(d, VkDeviceSize(capacity) * shader::heapSlotBytes, shader::heapSlotBytes, cachedOrShared(d), &bigger))
        return false;
    const Allocation old = heap.memory;
    if (heap.capacity)
        memcpy(bigger.contents, old.contents, size_t(heap.touched) * shader::heapSlotBytes);
    heap.memory = bigger;
    heap.capacity = capacity;
    {
        // A job names the heap it was bound to until submit moves it to the present one, so the old one goes between two submissions.
        std::lock_guard lock(state(d).submitting);
        heap.address.store(bigger.address, std::memory_order_release);
    }
    if (old.memory)
        free(d, old);
    return true;
}

bool makeHeap(Device *d) {
    state(d).heap.touched = emptySlots;
    return grow(d, emptySlots);
}

static void reuse(Device *d) {
    Heap &heap = state(d).heap;
    heap.freed.collect(state(d).jobs, [&](uint32_t slot) {
        if (const uint8_t count = heap.counts[slot]) heap.free[count].push_back(slot);
        else heap.freePools.emplace(heap.pools[slot], slot);
    });
}

static uint32_t touch(Device *d, uint32_t count) {
    Heap &heap = state(d).heap;
    if (heap.touched + count > heap.capacity && !grow(d, heap.touched + count))
        return 0;
    const uint32_t slot = heap.touched;
    heap.touched += count;
    heap.counts.resize(heap.touched);
    heap.since.resize(heap.touched);
    return slot;
}

// COUNT slots in a row. They stay together, for the next one who wants as many.
static uint32_t reserve(Device *d, uint32_t count) {
    Heap &heap = state(d).heap;
    reuse(d);
    uint32_t slot;
    if (std::vector<uint32_t> &free = heap.free[count]; !free.empty()) {
        slot = free.back();
        free.pop_back();
    } else {
        slot = touch(d, count);
        if (!slot) return 0;
        heap.counts[slot] = uint8_t(count);
    }
    heap.since[slot] = state(d).jobs.newest();
    return slot;
}

uint32_t reserveTexture(Device *d, uint32_t levels) {
    std::lock_guard lock(state(d).heap.mutex);
    return reserve(d, 1 + levels);
}

uint32_t reservePool(Device *d, uint32_t count) {
    Heap &heap = state(d).heap;
    std::lock_guard lock(heap.mutex);
    reuse(d);
    const uint32_t slots = count * emptySlots;
    uint32_t slot;
    if (auto fits = heap.freePools.lower_bound(slots); fits != heap.freePools.end() && fits->first / 2 <= slots) {
        slot = fits->second;
        heap.freePools.erase(fits);
        memset(descriptor(heap, slot), 0, size_t(slots) * shader::heapSlotBytes);
    } else {
        slot = touch(d, slots);                        // which nobody wrote
        if (!slot) return 0;
        heap.pools[slot] = slots;
    }
    heap.since[slot] = state(d).jobs.newest();
    return slot;
}

static VkFilter filter(uint8_t filter) { return filter == shader::filterCubic ? VK_FILTER_CUBIC_EXT : VkFilter(filter); }

static bool writeSampler(Device *d, const shader::SamplerState &s, void *to) {
    const VkSamplerReductionModeCreateInfo reduction = {.sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO,
                                                        .reductionMode = VkSamplerReductionMode(s.reduction)};
    const VkSamplerCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .pNext = &reduction,
        .magFilter = filter(s.magFilter),
        .minFilter = filter(s.minFilter),
        .mipmapMode = VkSamplerMipmapMode(s.mipmapMode),
        .addressModeU = VkSamplerAddressMode(s.addressU),
        .addressModeV = VkSamplerAddressMode(s.addressV),
        .addressModeW = VkSamplerAddressMode(s.addressW),
        .mipLodBias = s.lodBias,
        .anisotropyEnable = s.maxAnisotropy > 1,
        .maxAnisotropy = float(s.maxAnisotropy),
        .compareEnable = s.compareOp != VK_COMPARE_OP_NEVER,
        .compareOp = VkCompareOp(s.compareOp),
        // Vulkan's own recipe for one level: a level of detail above zero still has to choose minFilter.
        .minLod = s.mipmapped ? s.lodMin : 0,
        .maxLod = s.mipmapped ? s.lodMax : 0.25f,
        .borderColor = VkBorderColor(s.borderColor),
        .unnormalizedCoordinates = s.unnormalized,
    };
    VkSampler sampler;
    if (vkCreateSampler(d->handle, &info, nullptr, &sampler) != VK_SUCCESS)
        return false;
    const VkDescriptorGetInfoEXT get = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT, .type = VK_DESCRIPTOR_TYPE_SAMPLER,
                                        .data = {.pSampler = &sampler}};
    vkGetDescriptorEXT(d->handle, &get, shader::heapSlotBytes, to);
    vkDestroySampler(d->handle, sampler, nullptr);
    return true;
}

static shader::SamplerState canonicalSampler(shader::SamplerState state) {
    const auto clean = [](float value) { return std::isnan(value) || value == 0 ? 0.0f : value; };
    state.lodMin = clean(state.lodMin);
    state.lodMax = clean(state.lodMax);
    state.lodBias = clean(state.lodBias);
    return state;
}

uint32_t reserveSampler(Device *d, const shader::SamplerState &given) {
    const shader::SamplerState wanted = canonicalSampler(given);
    Heap &heap = state(d).heap;
    std::lock_guard lock(heap.mutex);
    if (auto found = heap.samplers.find(wanted); found != heap.samplers.end()) {
        found->second.uses++;
        return found->second.slot;
    }
    const uint32_t slot = reserve(d, 1);
    if (!slot)
        return 0;
    if (!writeSampler(d, wanted, descriptor(heap, slot))) {
        heap.free[1].push_back(slot);
        return 0;
    }
    heap.samplers[wanted] = {.slot = slot, .uses = 1};
    heap.samplerAt[slot] = wanted;
    return slot;
}

void releaseSlot(Device *d, uint32_t slot) {
    Heap &heap = state(d).heap;
    std::lock_guard lock(heap.mutex);
    if (auto sampler = heap.samplerAt.find(slot); sampler != heap.samplerAt.end()) {
        auto shared = heap.samplers.find(sampler->second);
        if (--shared->second.uses)
            return;
        heap.samplers.erase(shared);
        heap.samplerAt.erase(sampler);
    }
    heap.freed.add({heap.since[slot], state(d).jobs.newest()}, slot);
}

static void write(Device *d, uint32_t slot, VkDescriptorType type, const VkDescriptorDataEXT &data) {
    const VkDescriptorGetInfoEXT get = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT, .type = type, .data = data};
    vkGetDescriptorEXT(d->handle, &get, shader::heapSlotBytes, descriptor(state(d).heap, slot));
}

void writeTexture(Device *d, uint32_t slot, VkImageView sampled, std::span<const VkImageView> writable) {
    Heap &heap = state(d).heap;
    const VkDescriptorImageInfo read = {.imageView = sampled};
    std::lock_guard lock(heap.mutex);
    write(d, slot, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, {.pSampledImage = &read});
    for (uint32_t level = 0; level < writable.size(); level++) {
        const VkDescriptorImageInfo written = {.imageView = writable[level]};
        write(d, shader::writableSlot(slot, level), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, {.pStorageImage = &written});
    }
    const uint32_t first = shader::writableSlot(slot, uint32_t(writable.size())), end = slot + heap.counts[slot];
    memset(descriptor(heap, first), 0, size_t(end - first) * shader::heapSlotBytes);
}

void copyTexture(Device *d, TextureSlots from, TextureSlots to, uint32_t writableLevels) {
    if (from.first == to.first && from.apart == to.apart) return;
    Heap &heap = state(d).heap;
    std::lock_guard lock(heap.mutex);
    memmove(descriptor(heap, to.first), descriptor(heap, from.first), shader::heapSlotBytes);
    for (uint32_t level = 0; level < writableLevels; level++)
        memmove(descriptor(heap, shader::writableSlot(to.first, level, to.apart)),
                descriptor(heap, shader::writableSlot(from.first, level, from.apart)), shader::heapSlotBytes);
}

void writeTexelBuffer(Device *d, uint32_t slot, uint64_t address, VkDeviceSize bytes, VkFormat format) {
    const VkDescriptorAddressInfoEXT texels = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, .address = address, .range = bytes,
                                               .format = format};
    std::lock_guard lock(state(d).heap.mutex);
    write(d, slot, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, {.pUniformTexelBuffer = &texels});
    write(d, shader::writableSlot(slot), VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, {.pStorageTexelBuffer = &texels});
}

}  // namespace adreno
