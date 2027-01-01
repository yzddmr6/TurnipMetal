// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "Memory.h"

#include <memory>
#include <os/lock.h>
#include <span>
#include <vector>

NS_ASSUME_NONNULL_BEGIN

// Memory for what a client passes by value and for the argument records, in blocks that go from one command buffer to the next.
struct ArgumentBlock {
    adreno::Allocation memory;
    bool isOfGpu() const { return memory.memory; }
};

// The blocks kept by one MTL4CommandAllocator, reused across its command buffers and returned to the global pool once it is gone.
class BlockPool {
public:
    BlockPool() = default;
    ~BlockPool() = default;
    BlockPool(const BlockPool &) = delete;

    ArgumentBlock take(adreno::Device *gpu, size_t bytes);
    void give(adreno::Device *gpu, ArgumentBlock block);
    void close(adreno::Device *gpu);
    void transfer(int64_t delta);
    uint64_t allocatedBytes() const;

private:
    mutable os_unfair_lock _lock = OS_UNFAIR_LOCK_INIT;
    std::vector<ArgumentBlock> _idle;
    uint64_t _bytes = 0;                               // of GPU blocks currently in use or idle here
    bool _closed = false;
};

struct Slice {
    void *contents;                                    // write combined: written in order, never read
    uint64_t address;
};

// What encoded work needs for as long as the GPU may run it.
class Upkeep {
public:
    Upkeep() : _serial(nextSerial()) {}
    ~Upkeep() { release(); }
    Upkeep(const Upkeep &) = delete;
    void begin(AdrenoDevice *device, std::shared_ptr<BlockPool> pool = {});   // before anything else
    const std::shared_ptr<BlockPool> &pool() const { return _pool; }

    void retain(AdrenoResource *_Nullable resource) { if (resource) retain(resource, resource->_retainer); }
    void retain(id object, std::atomic<uint64_t> &retainer) {
        if (retainer.load(std::memory_order_relaxed) == _serial) return;
        retainer.store(_serial, std::memory_order_relaxed);
        _objects.push_back(object);
    }
    void retain(id object) { _objects.push_back(object); }
    void retain(VkCommandBuffer commands) { _commands.push_back(commands); }
    void retain(VkQueryPool queries) { _queries.push_back(queries); }

    // Without GPU memory this is the process's own: a draw has no way to say so, and the command buffer fails when it closes.
    Slice allocate(size_t bytes, size_t alignment = 16);
    Slice copy(const void *bytes, size_t length);
    bool lacksMemory() const;

    void absorb(Upkeep &&other);                       // from another thread, which is done with it
    void release();

private:
    static uint64_t nextSerial();

    AdrenoDevice *__unsafe_unretained _Nullable _device = nil;
    std::shared_ptr<BlockPool> _pool;
    uint64_t _serial;
    std::vector<id> _objects;
    std::vector<ArgumentBlock> _blocks;
    size_t _used = 0;                                  // of the last block
    std::vector<VkCommandBuffer> _commands;
    std::vector<VkQueryPool> _queries;
};

NS_ASSUME_NONNULL_END
