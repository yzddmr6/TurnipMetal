// SPDX-License-Identifier: BSD-2-Clause-Patent
// The backend's parts and how they hang together. Locks are taken in the order they appear here.
#pragma once
#include <algorithm>
#include <atomic>
#include <deque>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "adreno.h"
#include "tu_buffer.h"
#include "tu_device.h"
#include "tu_knl_darwin.h"
#include "util/vma.h"

namespace adreno {

struct Queue : tu_darwin_queue {
    struct Job { uint64_t value, number; };
    std::deque<Job> jobs;                              // of those in Jobs, its own
    bool closed = false;
};

// The jobs that may use something: those after SINCE, the newest when it was made, up to LAST, the newest when it was let go of. Older ones
// cannot, however long they wait for an event.
struct Users { uint64_t since, last; };

// The jobs the GPU has not finished, by number, from 1 on in the order of submission. The kernel keeps whole allocations until the jobs that
// may use them are done; this tells when a part of one, a range of a shared block or a slot of the heap, can be used again.
class Jobs {
public:
    uint64_t newest() const { return added.load(std::memory_order_acquire); }
    void add(Queue *, uint64_t value);

    Queue *open(tu_device *);
    void close(Queue *);                               // for good once its last job is done

    // Which of them are unfinished now. Jobs is locked for as long as this exists.
    class Unfinished {
    public:
        explicit Unfinished(Jobs &jobs) : lock(jobs.mutex), jobs(jobs) { jobs.prune(); }
        uint64_t newest(const Users &) const;          // of them that is unfinished, or zero
        uint64_t finished() const { return jobs.finished; }              // how many jobs are done
    private:
        std::lock_guard<std::mutex> lock;
        Jobs &jobs;
    };

private:
    void prune();
    static void drop(Queue *);

    std::mutex mutex;                                  // also guards Turnip's list of queues
    std::vector<Queue *> busy;                         // those with unfinished jobs
    uint64_t finished = 0;
    std::atomic<uint64_t> added = 0;
};

// What was let go of, each under the newest of its users that is not known to be done: only what waited for a job that is done now has to be
// looked at, and nothing at all while no other job is.
template <class T> class Freed {
public:
    void add(const Users &users, const T &what) {
        if (users.last == users.since) return unused.push_back(what);
        const auto [group, isNew] = waiting.try_emplace(users.last);
        if (isNew) looked = never;
        group->second.push_back({users.since, what});
    }
    // Calls reuse(what) for everything whose users are done.
    template <class F> void collect(Jobs &jobs, F reuse) {
        if (!waiting.empty()) look(jobs);
        for (const T &what : unused) reuse(what);
        unused.clear();
    }

private:
    void look(Jobs &jobs) {
        const Jobs::Unfinished unfinished(jobs);
        if (looked == unfinished.finished()) return;
        looked = unfinished.finished();
        for (auto group = waiting.end(); group != waiting.begin();) {
            const uint64_t job = (--group)->first;
            if (unfinished.newest({job - 1, job})) continue;
            const auto items = std::move(group->second);
            group = waiting.erase(group);
            for (const auto &[since, what] : items)
                if (const uint64_t older = unfinished.newest({since, job})) waiting[older].push_back({since, what});
                else unused.push_back(what);
        }
    }

    static constexpr uint64_t never = UINT64_MAX;
    std::vector<T> unused;                             // whose users are done
    std::map<uint64_t, std::vector<std::pair<uint64_t, T>>> waiting;       // by that job, with what users.since was
    uint64_t looked = never;                           // how many jobs were done when all of them were looked at
};

// Memory cut into ranges, for requests too small to have their own.
struct Block {
    Allocation whole;
    bool cached;
    util_vma_heap ranges;                              // of GPU addresses
};

struct Pool {
    std::mutex mutex;
    std::vector<Block *> blocks;
    struct Range { Block *block; uint64_t address, bytes; };
    Freed<Range> freed;
};

// Memory of its own that keep was given, in that order. The GPU may still use it.
struct Kept {
    std::mutex mutex;
    struct Piece { tu_device_memory *memory; Users users; std::chrono::steady_clock::time_point since; };
    std::deque<Piece> pieces;
    VkDeviceSize bytes = 0;
    tu_device_memory *take(std::deque<Piece>::iterator);
};

struct SamplerHash { size_t operator()(const shader::SamplerState &) const; };

struct Heap {
    std::mutex mutex;
    Allocation memory{};
    std::atomic<uint64_t> address = 0;                 // changes only while State::submitting is held
    uint32_t capacity = 0, touched = 0;                // slots
    std::vector<uint32_t> free[2 + maxLevels];         // by how many slots there are in a row
    std::vector<uint8_t> counts;                       // which is kept at the first of them: zero for a pool
    std::vector<uint64_t> since;                       // there too: the newest job when they were reserved
    std::unordered_map<uint32_t, uint32_t> pools;      // how many slots that has
    std::multimap<uint32_t, uint32_t> freePools;       // how many, and the first
    Freed<uint32_t> freed;                             // slots
    struct Sampler { uint32_t slot, uses; };
    std::unordered_map<shader::SamplerState, Sampler, SamplerHash> samplers;
    std::unordered_map<uint32_t, shader::SamplerState> samplerAt;
};

struct State : Device {
    tu_device *tu;

    Heap heap;
    Pool writeCombined, cached;
    Kept kept;
    std::mutex commandsMutex;
    VkCommandPool commands;
    std::mutex submitting;
    Jobs jobs;
    std::mutex stepsMutex;                             // for the builders too
    VkPipeline steps[size_t(Step::Count)] = {};        // made when they are first used
    ShaderCode *fullscreenVertex = nullptr;            // for fragment-based tile pipelines
};

// A buffer that lies wherever it is wanted, for as long as a call takes.
struct BufferAt : tu_buffer {
    BufferAt() : tu_buffer{} { vk.base.type = VK_OBJECT_TYPE_BUFFER; }
    BufferAt(uint64_t address, uint64_t bytes) : BufferAt() {
        vk.device_address = address;
        vk.size = bytes;
    }
    operator VkBuffer() { return tu_buffer_to_handle(this); }
};

inline State &state(Device *device) { return *static_cast<State *>(device); }

VkPipeline makeBuiltin(Device *, std::span<const uint8_t> code);        // of a shader that builtin_shaders.cc compiled
bool makeHeap(Device *);
uint64_t heapAddress(Device *);

}  // namespace adreno
