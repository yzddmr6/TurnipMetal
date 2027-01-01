// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "Upkeep.h"

#include <algorithm>
#include <os/lock.h>

namespace {

constexpr size_t blockBytes = 65536;                   // an argument record is under 1 KiB and setBytes: takes at most 4 KiB
constexpr size_t blocksKept = 64;

os_unfair_lock poolLock = OS_UNFAIR_LOCK_INIT;
std::vector<ArgumentBlock> &pool() {
    static auto *blocks = new std::vector<ArgumentBlock>;
    return *blocks;
}

ArgumentBlock makeBlock(adreno::Device *gpu, size_t bytes) {
    ArgumentBlock block = {};
    if (!adreno::allocate(gpu, bytes, 4096, adreno::Storage::Shared, &block.memory))
        block.memory = {.bytes = bytes, .contents = operator new(bytes)};
    return block;
}

void freeBlock(adreno::Device *gpu, const ArgumentBlock &block) {
    if (block.isOfGpu()) adreno::free(gpu, block.memory);
    else operator delete(block.memory.contents);
}

ArgumentBlock takeGlobal(adreno::Device *gpu, size_t bytes) {
    ArgumentBlock block = {};
    os_unfair_lock_lock(&poolLock);
    const bool pooled = bytes <= blockBytes && !pool().empty();
    if (pooled) {
        block = pool().back();
        pool().pop_back();
    }
    os_unfair_lock_unlock(&poolLock);
    return pooled ? block : makeBlock(gpu, std::max(bytes, blockBytes));
}

void giveGlobal(adreno::Device *gpu, const ArgumentBlock &block) {
    os_unfair_lock_lock(&poolLock);
    const bool keep = block.isOfGpu() && block.memory.bytes <= blockBytes && pool().size() < blocksKept;
    if (keep) pool().push_back(block);
    os_unfair_lock_unlock(&poolLock);
    if (!keep) freeBlock(gpu, block);
}

}  // namespace

ArgumentBlock BlockPool::take(adreno::Device *gpu, size_t bytes) {
    os_unfair_lock_lock(&_lock);
    for (auto it = _idle.end(); it != _idle.begin();) {
        --it;
        if (it->memory.bytes >= bytes) {
            const ArgumentBlock block = *it;
            _idle.erase(it);
            os_unfair_lock_unlock(&_lock);
            return block;
        }
    }
    os_unfair_lock_unlock(&_lock);
    const ArgumentBlock block = takeGlobal(gpu, bytes);
    if (block.isOfGpu()) {
        os_unfair_lock_lock(&_lock);
        _bytes += block.memory.bytes;
        os_unfair_lock_unlock(&_lock);
    }
    return block;
}

void BlockPool::give(adreno::Device *gpu, ArgumentBlock block) {
    os_unfair_lock_lock(&_lock);
    if (!_closed) {
        _idle.push_back(block);
        os_unfair_lock_unlock(&_lock);
        return;
    }
    _bytes -= block.memory.bytes;
    os_unfair_lock_unlock(&_lock);
    giveGlobal(gpu, block);
}

void BlockPool::close(adreno::Device *gpu) {
    std::vector<ArgumentBlock> idle;
    os_unfair_lock_lock(&_lock);
    _closed = true;
    idle.swap(_idle);
    for (const ArgumentBlock &block : idle) _bytes -= block.memory.bytes;
    os_unfair_lock_unlock(&_lock);
    for (const ArgumentBlock &block : idle) giveGlobal(gpu, block);
}

void BlockPool::transfer(int64_t delta) {
    os_unfair_lock_lock(&_lock);
    _bytes = uint64_t(int64_t(_bytes) + delta);
    os_unfair_lock_unlock(&_lock);
}

uint64_t BlockPool::allocatedBytes() const {
    os_unfair_lock_lock(&_lock);
    const uint64_t bytes = _bytes;
    os_unfair_lock_unlock(&_lock);
    return bytes;
}

void Upkeep::begin(AdrenoDevice *device, std::shared_ptr<BlockPool> pool) {
    _device = device;
    _pool = std::move(pool);
}

uint64_t Upkeep::nextSerial() {
    static std::atomic<uint64_t> serial;
    return ++serial;
}

Slice Upkeep::allocate(size_t bytes, size_t alignment) {
    size_t at = (_used + alignment - 1) & ~(alignment - 1);
    if (_blocks.empty() || at + bytes > _blocks.back().memory.bytes) {
        _blocks.push_back(_pool ? _pool->take(_device->_gpu, bytes) : takeGlobal(_device->_gpu, bytes));
        at = 0;
    }
    _used = at + bytes;
    const ArgumentBlock &block = _blocks.back();
    return {static_cast<char *>(block.memory.contents) + at, block.memory.address + at};
}

Slice Upkeep::copy(const void *bytes, size_t length) {
    Slice slice = allocate(length);
    memcpy(slice.contents, bytes, length);
    return slice;
}

bool Upkeep::lacksMemory() const { return !std::ranges::all_of(_blocks, &ArgumentBlock::isOfGpu); }

void Upkeep::absorb(Upkeep &&other) {
    std::ranges::move(other._objects, std::back_inserter(_objects));
    if (_pool != other._pool) {
        uint64_t gpuBytes = 0;
        for (const ArgumentBlock &block : other._blocks)
            if (block.isOfGpu()) gpuBytes += block.memory.bytes;
        if (gpuBytes) {
            if (other._pool) other._pool->transfer(-int64_t(gpuBytes));
            if (_pool) _pool->transfer(int64_t(gpuBytes));
        }
    }
    // The last block stays the one in use.
    _blocks.insert(_blocks.begin(), other._blocks.begin(), other._blocks.end());
    if (_blocks.size() == other._blocks.size()) _used = other._used;
    std::ranges::copy(other._commands, std::back_inserter(_commands));
    std::ranges::copy(other._queries, std::back_inserter(_queries));
    other._objects.clear();
    other._blocks.clear();
    other._commands.clear();
    other._queries.clear();
}

void Upkeep::release() {
    if (!_device) return;
    adreno::Device *gpu = _device->_gpu;
    for (VkCommandBuffer commands : _commands) adreno::recycle(gpu, commands);
    for (VkQueryPool queries : _queries) vkDestroyQueryPool(gpu->handle, queries, nullptr);
    if (_pool) {
        for (const ArgumentBlock &block : _blocks) {
            if (block.isOfGpu()) _pool->give(gpu, block);
            else freeBlock(gpu, block);
        }
    } else {
        for (const ArgumentBlock &block : _blocks) giveGlobal(gpu, block);
    }
    _objects.clear();
    _blocks.clear();
    _commands.clear();
    _queries.clear();
    _used = 0;
}
