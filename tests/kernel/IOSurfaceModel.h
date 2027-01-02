/* SPDX-License-Identifier: MIT */
/* IOSurface.kext as the driver meets it, after the functions of the 27.3 kernel collection it is named for. Its lock is one mutex for each
 * surface, and a thread that takes one it has is a panic there and a failure here. */
#ifndef IOSURFACE_MODEL_H
#define IOSURFACE_MODEL_H
#include "GpuHost.h"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <list>
#include <mutex>
#include <thread>

class IOSurface;
using DeviceCacheControl=void (*)(void *,class IOSurfaceDeviceCache *,unsigned,unsigned long long,unsigned long long);

class SurfaceLock {
    std::mutex mutex_;
    std::atomic<std::thread::id> owner_{};
public:
    void lock()
    {
        if(owner_==std::this_thread::get_id()) {
            std::puts("panic: a surface's lock is unexpectedly owned by the thread that takes it");
            std::_Exit(1);
        }
        mutex_.lock();owner_=std::this_thread::get_id();
    }
    void unlock() {owner_=std::thread::id();mutex_.unlock();}
};

class IOSurfaceDeviceCache final:public OSObject {
    std::atomic<int> references_=1;
    DeviceCacheControl control_=nullptr;
public:
    IOSurface *const surface;
    void *const accelerator;
    const unsigned buffer,plane;
    IOSurfaceDeviceCache(IOSurface *s,void *a,unsigned b,unsigned p):surface(s),accelerator(a),buffer(b),plane(p) {}
    void setControlFunc(void *,DeviceCacheControl f) {control_=f;}
    void retain() override {++references_;}
    void release() override;
    void call(unsigned operation,unsigned long long argument=0) {if(control_)control_(accelerator,this,operation,argument,0);}
};

class IOSurface final:public OSObject {
    std::atomic<unsigned> moving_=0;                   /* the current cache is being waited for, without the lock */
    using Caches=std::list<IOSurfaceDeviceCache *>;
    Caches retained() {for(auto *c:caches)c->retain();return caches;}
    void settled() {while(moving_) {lock.unlock();std::this_thread::yield();lock.lock();}}
    /* With the lock held, as on return. */
    void synchronize_device_caches(bool writes)
    {
        settled();
        if(IOSurfaceDeviceCache *cache=current) {
            cache->retain();current=nullptr;++moving_;
            lock.unlock();
            cache->call(0);cache->call(2,!writes);cache->call(3);
            lock.lock();
            --moving_;
        } else if(writes) {
            const Caches all=retained();
            lock.unlock();
            for(auto *c:all) {c->call(2);c->call(3);}
            lock.lock();
        }
    }
public:
    enum Purge {NonVolatile,Volatile,Empty,KeepCurrent};   /* IOSurfacePurgeabilityState */
    SurfaceLock lock;
    IOMemoryDescriptor *memory;
    uint64_t offset,bytes;
    std::set<void *> visible;                          /* the tasks that may look it up */
    std::atomic<int> references=0;                     /* beyond its maker's */
    IOSurfaceDeviceCache *current=nullptr;             /* not retained */
    bool memory_valid=true;                            /* and not only what the current cache's device has */
    Caches caches;
    IOSurface(IOMemoryDescriptor *m,uint64_t o,uint64_t b,std::set<void *> v):memory(m),offset(o),bytes(b),visible(std::move(v)) {}
    void retain() override {++references;}
    void release() override {--references;}

    IOSurfaceDeviceCache *findDeviceCache(void *accelerator,unsigned buffer,unsigned plane)
    {
        lock.lock();
        IOSurfaceDeviceCache *found=nullptr;
        for(auto *c:caches)if(c->accelerator==accelerator && c->plane==plane)found=c;
        if(found)found->retain();
        else {retain();caches.push_front(found=new IOSurfaceDeviceCache(this,accelerator,buffer,plane));}
        lock.unlock();
        return found;
    }
    void lockSurface(bool writes) {lock.lock();synchronize_device_caches(writes);lock.unlock();}
    Purge setPurgeable(Purge state)
    {
        static constexpr IOOptionBits memory_state[]={kIOMemoryPurgeableNonVolatile,kIOMemoryPurgeableVolatile,kIOMemoryPurgeableEmpty,
            kIOMemoryPurgeableKeepCurrent};
        lock.lock();
        IOOptionBits old=0;
        memory->setPurgeable(memory_state[state==Volatile && current && !memory_valid?Empty:state],&old);
        const bool lost=old==kIOMemoryPurgeableEmpty;
        if(!lost || (state!=NonVolatile && state!=KeepCurrent)) {
            const Caches all=retained();
            lock.unlock();
            for(auto *c:all) {c->call(7,memory_state[state]);c->call(3);}
            lock.lock();
        } else if(IOSurfaceDeviceCache *cache=current;caches.empty()) {
            if(cache) {cache->retain();cache->release();}
        } else {
            if(cache)cache->retain();
            const Caches all=retained();
            lock.unlock();
            if(cache) {cache->call(state==KeepCurrent?8:6);cache->call(3);}
            for(auto *c:all) {c->call(state==KeepCurrent?8:6);c->call(3);}
            lock.lock();
            if(state==NonVolatile)for(auto *c:caches)c->call(5);
        }
        lock.unlock();
        return old==kIOMemoryPurgeableNonVolatile?NonVolatile:old==kIOMemoryPurgeableVolatile?Volatile:Empty;
    }
};
inline void IOSurfaceDeviceCache::release()
{
    IOSurface *const s=surface;
    s->retain();
    s->lock.lock();
    if(!--references_) {
        call(4);
        s->caches.remove(this);
        if(s->current==this)s->current=nullptr;
        s->release();
        delete this;
    }
    s->lock.unlock();
    s->release();
}

/* What GpuSurfaceCache.cpp links with. */
class IOSurfaceSharedEvent;
class IOSurfaceSharedEventListener;
using EventSignaled=void (*)(OSObject *,IOSurfaceSharedEvent *,unsigned long long,unsigned long long);

class IOSurfaceSharedEventListener final:public OSObject {
    struct Delivery {
        IOSurfaceSharedEvent *event;
        uint64_t value,options;
        OSObject *target;
        EventSignaled callback;
    };
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Delivery> queue_;
    unsigned in_flight_=0;
    bool stop_=false;
    std::thread worker_;
    std::atomic<int> references_{1};
public:
    bool fail_notify=false;
    IOSurfaceSharedEventListener():worker_([this] {run();}) {}
    ~IOSurfaceSharedEventListener() {shutdown();}
    void retain() override {++references_;}
    void release() override
    {
        if(references_.fetch_sub(1)<=0) {
            std::puts("panic: IOSurfaceSharedEventListener over-released");
            std::_Exit(1);
        }
    }
    void enqueue(IOSurfaceSharedEvent *event,uint64_t value,uint64_t options,OSObject *target,EventSignaled callback)
    {
        retain();
        {
            std::lock_guard<std::mutex> g(mutex_);
            queue_.push_back({event,value,options,target,callback});
        }
        cv_.notify_all();                              /* drain() sleeps on it, too */
    }
    void drain()
    {
        std::unique_lock<std::mutex> g(mutex_);
        cv_.wait(g,[this] {return queue_.empty() && !in_flight_;});
    }
    void shutdown()
    {
        {
            std::lock_guard<std::mutex> g(mutex_);
            if(stop_)return;
            stop_=true;
        }
        cv_.notify_all();
        if(worker_.joinable())worker_.join();
    }
    static IOSurfaceSharedEventListener &singleton()
    {
        static IOSurfaceSharedEventListener instance;
        return instance;
    }
    static bool inCallback() {return in_callback_;}
private:
    inline static thread_local bool in_callback_=false;
    void run();
};

class IOSurfaceSharedEvent final:public OSObject {
    struct Pending {
        IOSurfaceSharedEventListener *listener;
        uint64_t value,options;
        OSObject *target;
        EventSignaled callback;
    };
    std::mutex mutex_;
    uint64_t value_=0;
    std::vector<Pending> pending_;
public:
    std::set<void *> visible;                          /* tasks holding a send right to this event */
    std::atomic<int> references{1};                    /* 1 = the test's own in ports() */
    std::atomic<unsigned> notify_calls{0};
    explicit IOSurfaceSharedEvent(std::set<void *> v,uint64_t initial=0):value_(initial),visible(std::move(v)) {}
    void retain() override {++references;}
    void release() override
    {
        if(references.fetch_sub(1)<=0) {
            std::puts("panic: IOSurfaceSharedEvent over-released");
            std::_Exit(1);
        }
    }
    uint64_t completedValue()
    {
        std::lock_guard<std::mutex> g(mutex_);
        return value_;
    }
    void signal(uint64_t value)
    {
        std::vector<Pending> ready;
        uint64_t current;
        {
            std::lock_guard<std::mutex> g(mutex_);
            if(value>value_)value_=value;
            current=value_;
            for(auto it=pending_.begin();it!=pending_.end();) {
                if(it->value<=current) {ready.push_back(*it);it=pending_.erase(it);}
                else ++it;
            }
        }
        for(const Pending &p:ready)p.listener->enqueue(this,current,p.options,p.target,p.callback);
    }
    IOReturn addNotify(IOSurfaceSharedEventListener *listener,uint64_t value,uint64_t options,OSObject *target,EventSignaled callback)
    {
        ++notify_calls;
        if(listener->fail_notify)return kIOReturnNoMemory;
        retain();
        target->retain();
        bool immediate=false;
        uint64_t current=0;
        {
            std::lock_guard<std::mutex> g(mutex_);
            if(value_>=value) {immediate=true;current=value_;}
            else pending_.push_back({listener,value,options,target,callback});
        }
        if(immediate)listener->enqueue(this,current,options,target,callback);
        return kIOReturnSuccess;
    }
    void discardPending()
    {
        std::vector<Pending> dropped;
        {
            std::lock_guard<std::mutex> g(mutex_);
            dropped.swap(pending_);
        }
        for(const Pending &p:dropped) {p.target->release();release();}
    }
    size_t pendingCount()
    {
        std::lock_guard<std::mutex> g(mutex_);
        return pending_.size();
    }
    static std::map<uint32_t,std::unique_ptr<IOSurfaceSharedEvent>> &ports()
    {
        static std::map<uint32_t,std::unique_ptr<IOSurfaceSharedEvent>> all;
        return all;
    }
};

inline void IOSurfaceSharedEventListener::run()
{
    std::unique_lock<std::mutex> g(mutex_);
    for(;;) {
        cv_.wait(g,[this] {return stop_ || !queue_.empty();});
        if(stop_ && queue_.empty())return;
        Delivery d=queue_.front();
        queue_.pop_front();
        ++in_flight_;
        g.unlock();
        in_callback_=true;
        d.callback(d.target,d.event,d.value,d.options);
        in_callback_=false;
        d.target->release();
        d.event->release();
        release();
        g.lock();
        --in_flight_;
        if(queue_.empty() && !in_flight_)cv_.notify_all();
    }
}

IOSurfaceDeviceCache *cacheOf(OSObject *,void *,unsigned,unsigned) __asm("__ZN9IOSurface25deviceCacheForAcceleratorEPvjj");
void cacheSetControl(IOSurfaceDeviceCache *,void *,DeviceCacheControl) __asm("__ZN20IOSurfaceDeviceCache14setControlFuncEPvPFvS0_PS_jyyE");
int cacheSetCurrent(IOSurfaceDeviceCache *) __asm("__ZN20IOSurfaceDeviceCache10setCurrentEv");
void cacheMemoryValid(IOSurfaceDeviceCache *,bool) __asm("__ZN20IOSurfaceDeviceCache20processorDataUpdatedEb");
IOSurfaceSharedEvent *eventNamed(task_t,uint32_t) __asm("__ZN20IOSurfaceSharedEvent14retainFromTaskEP4taskj");
unsigned long long eventValue(const IOSurfaceSharedEvent *) __asm("__ZNK20IOSurfaceSharedEvent17getCompletedValueEv");
void eventSignal(IOSurfaceSharedEvent *,unsigned long long) __asm("__ZN20IOSurfaceSharedEvent15signalCompletedEy");
IOSurfaceSharedEventListener *eventListener(thread_call_priority_t) __asm("__ZN28IOSurfaceSharedEventListener8listenerE22thread_call_priority_t");
IOReturn eventNotify(IOSurfaceSharedEvent *,IOSurfaceSharedEventListener *,unsigned long long,unsigned long long,OSObject *,EventSignaled)
    __asm("__ZN20IOSurfaceSharedEvent14notifyListenerEP28IOSurfaceSharedEventListeneryyP8OSObjectPFvS3_PS_yyE");
IOSurfaceDeviceCache *cacheOf(OSObject *s,void *accelerator,unsigned buffer,unsigned plane)
{
    return static_cast<IOSurface *>(s)->findDeviceCache(accelerator,buffer,plane);
}
void cacheSetControl(IOSurfaceDeviceCache *cache,void *context,DeviceCacheControl f) {cache->setControlFunc(context,f);}
int cacheSetCurrent(IOSurfaceDeviceCache *cache)
{
    IOSurface &s=*cache->surface;
    s.lock.lock();s.current=cache;s.memory_valid=false;s.lock.unlock();
    return 0;
}
void cacheMemoryValid(IOSurfaceDeviceCache *cache,bool)
{
    IOSurface &s=*cache->surface;
    s.lock.lock();s.memory_valid=true;s.lock.unlock();
}
IOSurfaceSharedEvent *eventNamed(task_t task,uint32_t port)
{
    const auto found=IOSurfaceSharedEvent::ports().find(port);
    if(found==IOSurfaceSharedEvent::ports().end() || !found->second->visible.count(task))return nullptr;
    found->second->retain();
    return found->second.get();
}
unsigned long long eventValue(const IOSurfaceSharedEvent *event)
{
    return const_cast<IOSurfaceSharedEvent *>(event)->completedValue();
}
void eventSignal(IOSurfaceSharedEvent *event,unsigned long long value) {event->signal(value);}
IOSurfaceSharedEventListener *eventListener(thread_call_priority_t)
{
    return &IOSurfaceSharedEventListener::singleton();
}
IOReturn eventNotify(IOSurfaceSharedEvent *event,IOSurfaceSharedEventListener *listener,unsigned long long value,
    unsigned long long options,OSObject *target,EventSignaled callback)
{
    return event->addNotify(listener,value,options,target,callback);
}
#endif
