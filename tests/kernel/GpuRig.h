/* SPDX-License-Identifier: MIT */
/* The device under test on a modelled machine, whose GPU runs one submission per step(), so a test decides when it gets how far. */
#ifndef GPU_RIG_H
#define GPU_RIG_H
#include "GpuMachine.h"
#include "GpuSurfaceCache.h"
#include "IOSurfaceModel.h"
#include <functional>

bool GpuCpuPagesFit() {return true;}
IOReturn GpuCacheMaintain(void *,size_t,GpuCacheOperation) {return kIOReturnSuccess;}
IOReturn GpuCacheSetWriteCombined(const GpuSpan *,size_t,bool) {return kIOReturnSuccess;}

class Rig : public Machine {
    static Rig *self(void *context) {return static_cast<Rig *>(context);}
    static IOReturn acquire(void *c)
    {
        if(IOSurfaceSharedEventListener::inCallback()) {
            std::puts("panic: power.acquire called on IOSurfaceSharedEventListener");
            std::_Exit(1);
        }
        Rig *r=self(c);
        if(r->down)return kIOReturnNotResponding;
        r->asleep=false;++r->holders;
        if(r->on_acquire) {auto hook=std::move(r->on_acquire);r->on_acquire=nullptr;hook();}
        return kIOReturnSuccess;
    }
    static void releasePower(void *c) {--self(c)->holders;}
    static bool look(void *task,uint32_t id,void **surface,IOMemoryDescriptor **memory,uint64_t *offset,uint64_t *bytes)
    {
        const auto found=surfaces().find(id);
        if(found==surfaces().end() || !found->second->visible.count(task))return false;
        IOSurface &s=*found->second;
        s.retain();
        *surface=static_cast<OSObject *>(&s);*memory=s.memory;*offset=s.offset;*bytes=s.bytes;
        return true;
    }
    /* Whoever locks the surface the moment it is marked must wait for the write it is marked for. */
    inline static void (*mark_)(void *watch);
    static void written(void *watch)
    {
        if(IOSurfaceSharedEventListener::inCallback()) {
            std::puts("panic: surface_written called on IOSurfaceSharedEventListener");
            std::_Exit(1);
        }
        mark_(watch);
        GpuRun run{};
        CHECK(current()->device.waitSurface(watch,GpuNow(),&run)==kIOReturnTimeout);
    }
    struct HostAccelerator final:OSObject {
        std::atomic<int> refs{1};
        void retain() override {++refs;}
        void release() override
        {
            if(refs.fetch_sub(1)<=0) {
                std::puts("panic: accelerator over-released");
                std::_Exit(1);
            }
        }
    };
    inline static void *(*event_look_)(void *,uint32_t);
    inline static void (*event_sig_)(void *,uint64_t);
    inline static IOReturn (*event_not_)(void *,uint64_t);
    inline static void (*event_rel_)(void *);
    static void checkUnlocked()
    {
        if(current()->device.holdsCoreLock()) {
            std::puts("panic: IOSurfaceSharedEvent called with a core lock held");
            std::_Exit(1);
        }
        if(IOSurfaceSharedEventListener::inCallback()) {
            std::puts("panic: IOSurfaceSharedEvent called on IOSurfaceSharedEventListener");
            std::_Exit(1);
        }
    }
    static void *eventLook(void *task,uint32_t port) {checkUnlocked();return event_look_(task,port);}
    static void eventSig(void *e,uint64_t v) {checkUnlocked();event_sig_(e,v);}
    static IOReturn eventNot(void *e,uint64_t v) {checkUnlocked();return event_not_(e,v);}
    static void eventRel(void *e) {checkUnlocked();event_rel_(e);}
    static IOMemoryMap *map(IOMemoryDescriptor *memory,void *,bool,uint64_t *address)
    {
        *address=reinterpret_cast<uint64_t>(memory->pages->bytes);
        return new IOMemoryMap(memory);
    }
public:
    HostAccelerator accelerator;
    bool down=false,polled=false;
    int ring_failures=0,pages_done=0;
    unsigned placed=0;                                 /* times the governor heard of work */
    std::function<void()> on_acquire;
    std::vector<std::string> lines;
    static std::map<uint32_t,std::unique_ptr<IOSurface>> &surfaces() {static std::map<uint32_t,std::unique_ptr<IOSurface>> all;return all;}
    static Rig *&current() {static Rig *rig;return rig;}

    explicit Rig(uint64_t budget=UINT64_C(1)<<30,uint64_t reserve=0)
    {
        current()=this;
        surfaces().clear();
        IOSurfaceSharedEvent::ports().clear();
        IOSurfaceSharedEventListener::singleton().fail_notify=false;
        restart();
        GpuDeviceConfig config{};
        config.rings=&rings;config.space=&space;config.output_bits=36;config.render_reserve=reserve;
        config.info.budget_bytes=budget;config.info.max_bo_bytes=GpuMemoryMaxBytes;config.info.chip_id=0x44050001;
        config.power={this,acquire,releasePower,[](void *c) {return !self(c)->asleep;},[](void *c) {++self(c)->placed;},
            [](void *c) {return self(c)->polled;},[](void *c) {++self(c)->ring_failures;},
            [](const char *line) {current()->lines.push_back(line);}};
        config.services={look,nullptr,nullptr,nullptr,map,[](IOMemoryMap *m) {delete m;},
            [](void *page) {std::free(page);++current()->pages_done;},nullptr,nullptr,nullptr,nullptr,nullptr};
        CHECK(GpuSurfaceCachesStart(&device,&accelerator,&config.services));
        mark_=config.services.surface_written;config.services.surface_written=written;
        event_look_=config.services.event;config.services.event=eventLook;
        event_sig_=config.services.event_signal;config.services.event_signal=eventSig;
        event_not_=config.services.event_notify;config.services.event_notify=eventNot;
        event_rel_=config.services.event_done;config.services.event_done=eventRel;
        CHECK(!device.start(config));
    }

    ~Rig()
    {
        rings.stop();
        for(;;) {
            IOSurfaceSharedEventListener::singleton().drain();
            if(!HostRunCalls(true))break;
        }
        IOSurfaceSharedEventListener::singleton().drain();
        for(auto &[port,e]:IOSurfaceSharedEvent::ports()) {
            e->discardPending();
            CHECK(e->references==1);
        }
        IOSurfaceSharedEvent::ports().clear();
        CHECK(accelerator.refs==1);
    }

    /* The fence interrupt, its thread and the calls it kicks. */
    void interrupt() {device.completed();device.retired();settle();}
    void settle()
    {
        for(;;) {
            IOSurfaceSharedEventListener::singleton().drain();
            if(!HostRunCalls(false))break;
        }
        IOSurfaceSharedEventListener::singleton().drain();
    }
    void run() {for(settle();step();)interrupt();}
    void ticks(unsigned n) {while(n--) {device.tick();settle();}}
    /* The system is short of memory until every surface that no job names has given its pages back. */
    void squeeze() {HostMemoryShort(true);ticks(3);HostMemoryShort(false);}
    /* Until the rings are empty, whatever the jobs take, or so many ns went by. */
    void work(uint64_t ns=UINT64_C(20000000000))
    {
        for(const uint64_t end=GpuNow()+ns;onRing() && GpuNow()<end;)if(step())interrupt();else settle();
    }
    uint32_t recover(bool blame)
    {
        uint32_t replayed=0;
        device.halt(true);
        wipe();
        device.rewind(blame,&replayed);
        restart();
        device.halt(false);
        device.retired();
        settle();
        return replayed;
    }
    using Machine::onRing;
    uint32_t onRing() {uint32_t all=0;for(unsigned ring=0;ring<GpuRings::Count;++ring)all+=onRing(ring);return all;}

    /* ---- the system */

    static IOSurface *surface(uint32_t id,uint64_t bytes,std::set<void *> visible,uint64_t offset=0)
    {
        auto pages=std::make_shared<Pages>((offset+bytes+Page-1)/Page*Page);
        auto &made=surfaces()[id];
        made=std::make_unique<IOSurface>(new IOMemoryDescriptor(std::move(pages),kIODirectionInOut),offset,bytes,std::move(visible));
        return made.get();
    }
    static IOSurfaceSharedEvent *sharedEvent(uint32_t port,std::set<void *> visible,uint64_t initial=0)
    {
        auto &made=IOSurfaceSharedEvent::ports()[port];
        made=std::make_unique<IOSurfaceSharedEvent>(std::move(visible),initial);
        return made.get();
    }
};

/* A program: its task, its connection and the calls it makes. */
struct Client {
    Rig &rig;
    Task task;
    GpuPage *page;
    GpuConnection *c;
    explicit Client(Rig &r,const char *name="test",bool render_server=false,int pid=100):rig(r)
    {
        page=static_cast<GpuPage *>(std::aligned_alloc(GpuPageBytes,GpuPageBytes));
        std::memset(static_cast<void *>(page),0,GpuPageBytes);
        c=rig.device.open(page,page,pid,name,render_server);
    }
    ~Client() {quit();}
    /* The program exits. */
    void quit()
    {
        if(!c)return;
        rig.device.close(c);
        rig.device.forget(c);
        c=nullptr;
        rig.settle();
    }
    IOReturn create(GpuBoCreated *out,GpuBoCreate request) {return rig.device.createBo(c,&task,request,out);}
    GpuBoCreated bo(uint64_t bytes=Page,uint32_t flags=GpuBoCached)
    {
        GpuBoCreated out{};
        CHECK(!create(&out,{0,bytes,GpuBoNew,flags}));
        return out;
    }
    GpuBoCreated import(uint32_t id)
    {
        GpuBoCreated out{};
        CHECK(!create(&out,{id,0,GpuBoSurface,0}));
        return out;
    }
    /* An IB whose first dword is tag. */
    GpuIb ib(uint32_t tag)
    {
        const GpuBoCreated b=bo();
        *reinterpret_cast<uint32_t *>(b.cpu)=tag;
        return {b.iova,16,tag&Rig::Continued?0:uint32_t(GpuIbBegins)};
    }
    GpuQueueCreated queue() {GpuQueueCreated q{};CHECK(!rig.device.createQueue(c,&q));return q;}
    GpuEventCreated event(uint64_t initial=0)
    {
        GpuEventCreated e{};
        CHECK(!rig.device.createEvent(c,&task,0,initial,&e));
        return e;
    }
    IOReturn createEvent(uint32_t port,uint64_t initial,GpuEventCreated *out)
    {
        return rig.device.createEvent(c,&task,port,initial,out);
    }
    GpuEventCreated importEvent(uint32_t port)
    {
        GpuEventCreated e{};
        CHECK(!createEvent(port,0,&e));
        return e;
    }
    struct Job {
        std::vector<GpuIb> ibs;
        std::vector<GpuSurfaceUse> surfaces={};
        std::vector<GpuPoint> waits={},signals={};
    };
    IOReturn submit(uint64_t queue,const Job &job,uint64_t *value)
    {
        const GpuSubmit head={queue,uint16_t(job.ibs.size()),uint16_t(job.surfaces.size()),uint16_t(job.waits.size()),uint16_t(job.signals.size())};
        std::vector<uint8_t> bytes(sizeof head);
        std::memcpy(bytes.data(),&head,sizeof head);
        const auto add=[&](const auto &array) {
            const auto *from=reinterpret_cast<const uint8_t *>(array.data());
            bytes.insert(bytes.end(),from,from+array.size()*sizeof array[0]);
        };
        add(job.ibs);add(job.surfaces);add(job.waits);add(job.signals);
        return rig.device.submit(c,bytes.data(),bytes.size(),value);
    }
    uint64_t submit(uint64_t queue,const Job &job) {uint64_t value=0;CHECK(!submit(queue,job,&value));return value;}
    struct Binding {
        uint64_t sparse,memory;                        /* handles */
        std::vector<GpuBindRange> ranges;
        std::vector<GpuPoint> waits={},signals={};
    };
    IOReturn bind(uint64_t queue,const Binding &b,uint64_t *value)
    {
        const GpuBind head={queue,b.sparse,b.memory,uint16_t(b.waits.size()),uint16_t(b.signals.size()),uint16_t(b.ranges.size()),0};
        std::vector<uint8_t> bytes(sizeof head);
        std::memcpy(bytes.data(),&head,sizeof head);
        const auto add=[&](const auto &array) {
            const auto *from=reinterpret_cast<const uint8_t *>(array.data());
            bytes.insert(bytes.end(),from,from+array.size()*sizeof array[0]);
        };
        add(b.waits);add(b.signals);add(b.ranges);
        return rig.device.bind(c,bytes.data(),bytes.size(),value);
    }
    uint64_t bind(uint64_t queue,const Binding &b) {uint64_t value=0;CHECK(!bind(queue,b,&value));return value;}
    IOReturn wait(std::vector<GpuPoint> points,uint64_t deadline,uint32_t flags=0)
    {
        const GpuWait head={deadline,uint32_t(points.size()),flags};
        std::vector<uint8_t> bytes(sizeof head+points.size()*sizeof(GpuPoint));
        std::memcpy(bytes.data(),&head,sizeof head);
        if(!points.empty())std::memcpy(bytes.data()+sizeof head,points.data(),points.size()*sizeof(GpuPoint));
        return rig.device.wait(c,bytes.data(),bytes.size());
    }
    uint64_t slot(uint32_t n) const {return page->slots[n];}
};
#endif
