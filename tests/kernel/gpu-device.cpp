/* SPDX-License-Identifier: MIT */
/* What a program may rely on (gpu_abi.h), against a modelled GPU: the one in the GpuMachine.h of the include path. */
#include "GpuRig.h"
#include <atomic>
#include <chrono>
#include <list>
#include <thread>

using Tags=std::vector<uint32_t>;
static uint64_t now() {return GpuNow();}

static void memory()
{
    Rig rig(UINT64_C(64)<<20);
    Client a(rig);
    const GpuBoCreated cached=a.bo(5000),combined=a.bo(Page,0),hidden=a.bo(Page,GpuBoNoCpu|GpuBoGpuReadOnly);
    CHECK(cached.bytes==2*Page && cached.cpu && combined.cpu && !hidden.cpu);
    /* The GPU sees what the CPU wrote, over every page. */
    auto *bytes=reinterpret_cast<uint8_t *>(cached.cpu);
    CHECK(!bytes[0] && !bytes[2*Page-1]);
    bytes[Page+7]=0x5a;
    const uint8_t *seen=rig.cpu(cached.iova+Page+7,true);
    CHECK(seen && *seen==0x5a);
    CHECK(rig.reach(hidden.iova) && !rig.cpu(cached.iova+2*Page));
    Rig::current()=&rig;
    CHECK(!a.wait({{a.event(3).handle,3}},0));
    /* Read only holds for the GPU. */
    Client b(rig,"other");
    GpuBoCreated fresh=b.bo(Page,GpuBoGpuReadOnly);
    CHECK(!rig.cpu(fresh.iova,true) && rig.cpu(fresh.iova));
    /* No object crosses a 4 GiB line, and different programs' objects never overlap. */
    std::vector<GpuBoCreated> all;
    for(int i=0;i<40;++i) {
        GpuBoCreated large{};
        CHECK(!(i&1?a:b).create(&large,{0,UINT64_C(300)<<20,GpuBoNew,GpuBoUnbacked|GpuBoNoCpu}));
        CHECK(large.iova%0x10000==0 && (large.iova>>32)==((large.iova+large.bytes-1)>>32) && !rig.reach(large.iova));
        for(const auto &o:all)CHECK(large.iova>=o.iova+o.bytes || o.iova>=large.iova+large.bytes);
        all.push_back(large);
    }
}

static void closing()
{
    Rig rig;
    Client a(rig);
    const auto q=a.queue();
    const GpuBoCreated b=a.bo(4*Page);
    const uint64_t physical=rig.reach(b.iova);
    const size_t resident=ram.resident();
    a.submit(q.handle,{{a.ib(1)}});
    CHECK(!rig.device.closeHandle(a.c,b.handle));
    rig.settle();
    CHECK(rig.reach(b.iova)==physical);                /* the job may be using it */
    CHECK(rig.device.closeHandle(a.c,b.handle)==kIOReturnBadArgument);
    rig.run();
    CHECK(!rig.reach(b.iova) && !ram.at(physical) && ram.resident()<resident);
    /* A program that dies in the middle of a job: the same, for everything it had. */
    Client dying(rig,"dying");
    const GpuBoCreated last=dying.bo();
    const uint64_t held=rig.reach(last.iova);
    dying.submit(dying.queue().handle,{{dying.ib(2)}});
    const int pages=rig.pages_done;
    dying.quit();
    CHECK(rig.reach(last.iova)==held && rig.pages_done==pages);
    rig.run();
    CHECK(!rig.reach(last.iova) && !ram.at(held) && rig.pages_done==pages+1 && rig.faults.empty());
}

static void imports()
{
    Rig rig;
    Client a(rig);
    std::strcpy(reinterpret_cast<char *>(a.task.place(0x100000,2*Page)),"first");
    GpuBoCreated b{};
    CHECK(!a.create(&b,{0x100000,2*Page,GpuBoPages,0}));
    CHECK(!b.cpu && !std::strcmp(reinterpret_cast<const char *>(rig.cpu(b.iova)),"first"));
    /* The program maps something else there: the object keeps the pages it was made of. */
    std::strcpy(reinterpret_cast<char *>(a.task.place(0x100000,2*Page)),"second");
    CHECK(!std::strcmp(reinterpret_cast<const char *>(rig.cpu(b.iova)),"first"));
    /* Memory the program may only read is imported for reading. */
    a.task.place(0x200000,Page);
    a.task.at[0x200000]->read_only=true;
    CHECK(!a.create(&b,{0x200000,Page,GpuBoPages,0}) && rig.reach(b.iova));
    Client fresh(rig);
    fresh.task.at[0x300000]=a.task.at[0x200000];
    CHECK(!fresh.create(&b,{0x300000,Page,GpuBoPages,0}) && !rig.reach(b.iova,true));
}

static void budget()
{
    Rig rig(UINT64_C(4)<<20,UINT64_C(1)<<20);
    Client app(rig),server(rig,"server",true);
    GpuInfo info;
    rig.device.info(app.c,&info);
    CHECK(info.budget_bytes==UINT64_C(2)<<20);         /* and can have more while others have less */
    rig.device.info(server.c,&info);
    CHECK(info.budget_bytes==UINT64_C(4)<<20);
    server.bo(UINT64_C(1)<<19);                        /* out of its reserve */
    const GpuBoCreated b=app.bo(UINT64_C(3)<<20);
    GpuBoCreated more{};
    CHECK(app.create(&more,{0,Page,GpuBoNew,0})==kIOReturnNoResources && !more.handle);
    CHECK(!server.create(&more,{0,Page,GpuBoNew,0}));  /* the rest is the render server's */
    CHECK(!app.create(&more,{0,UINT64_C(16)<<20,GpuBoNew,GpuBoUnbacked}));   /* an address costs nothing */
    CHECK(!rig.device.closeHandle(app.c,b.handle));    /* not swept yet: the next one finds it */
    CHECK(!app.create(&more,{0,UINT64_C(2)<<20,GpuBoNew,0}));
}

/* Closing a purgeable buffer later must not hold up one closed after the first job. */
static void idleOrder()
{
    Rig rig;
    Client a(rig);
    const auto q=a.queue();
    const auto later=a.bo(),earlier=a.bo(),last=a.bo();
    uint32_t before;
    a.submit(q.handle,{{}});
    CHECK(!rig.device.setBoState(a.c,{later.handle,GpuBoVolatile,0},&before));
    CHECK(!rig.device.setBoState(a.c,{last.handle,GpuBoVolatile,0},&before));
    CHECK(!rig.device.closeHandle(a.c,earlier.handle));
    a.submit(q.handle,{{}});
    CHECK(!rig.device.setBoState(a.c,{last.handle,GpuBoVolatile,0},&before));
    CHECK(!rig.device.closeHandle(a.c,later.handle));
    rig.settle();
    CHECK(rig.reach(earlier.iova) && rig.reach(later.iova) && rig.reach(last.iova));
    CHECK(rig.step());
    rig.interrupt();
    CHECK(!rig.reach(earlier.iova) && rig.reach(later.iova) && rig.reach(last.iova) && rig.device.wiredBytes()==2*Page);
    /* Closing the connection moves the new head after its predecessor was freed. */
    a.submit(q.handle,{{}});
    a.quit();
    CHECK(rig.step());
    rig.interrupt();
    CHECK(!rig.reach(later.iova) && rig.reach(last.iova) && rig.device.wiredBytes()==Page);
    rig.run();
    CHECK(!rig.device.wiredBytes() && rig.pages_done==1);
}

static void purgeable()
{
    Rig rig;
    Client a(rig);
    const auto q=a.queue();
    const GpuBoCreated b=a.bo();
    *reinterpret_cast<uint32_t *>(b.cpu)=7;
    const uint64_t physical=rig.reach(b.iova);
    const auto state=[&](uint64_t handle,uint32_t to) {uint32_t before=99;CHECK(!rig.device.setBoState(a.c,{handle,to,0},&before));rig.settle();return before;};
    a.submit(q.handle,{{a.ib(1)}});
    CHECK(state(b.handle,GpuBoEmpty)==GpuBoKeep && rig.reach(b.iova)==physical);   /* a job is running */
    rig.run();
    CHECK(!rig.reach(b.iova) && !ram.at(physical));
    CHECK(state(b.handle,GpuBoKeep)==GpuBoEmpty && rig.cpu(b.iova) && !*rig.cpu(b.iova));
    *reinterpret_cast<uint32_t *>(b.cpu)=8;
    CHECK(state(b.handle,GpuBoVolatile)==GpuBoKeep && !rig.reach(b.iova));
    CHECK(state(b.handle,GpuBoKeep)==GpuBoVolatile && *rig.cpu(b.iova)==8);
    /* Memoryless: an address, until something needs it. */
    const GpuBoCreated later=a.bo(Page,GpuBoUnbacked|GpuBoNoCpu);
    CHECK(!rig.reach(later.iova) && state(later.handle,GpuBoKeep)==GpuBoEmpty && rig.reach(later.iova));
    uint32_t before;
    const GpuBoCreated pages=(a.task.place(0x100000,Page),[&] {GpuBoCreated p{};CHECK(!a.create(&p,{0x100000,Page,GpuBoPages,0}));return p;}());
    CHECK(rig.device.setBoState(a.c,{pages.handle,GpuBoEmpty,0},&before)==kIOReturnBadArgument);
}

/* A queue may wait for an event for ever. What was made after its jobs were submitted goes once the jobs since then are done, whatever order
 * they end in; what they might use stays. */
static void youngerThanAWait()
{
    Rig rig;
    Client a(rig);
    const auto stuck=a.queue(),q=a.queue(),third=a.queue();
    const auto never=a.event(),late=a.event();
    const auto older=a.bo();
    a.submit(stuck.handle,{{a.ib(1)},{},{{never.handle,1}}});
    const auto unused=a.bo(),used=a.bo(),purged=a.bo();
    a.submit(third.handle,{{a.ib(2)},{},{{late.handle,1}}});
    a.submit(q.handle,{{a.ib(3)}});
    const uint64_t held=rig.device.wiredBytes();
    uint32_t before;
    for(const auto &b:{older,used})CHECK(!rig.device.closeHandle(a.c,b.handle));
    CHECK(!rig.device.setBoState(a.c,{purged.handle,GpuBoEmpty,0},&before));
    const auto young=a.bo();
    CHECK(!rig.device.closeHandle(a.c,young.handle));
    rig.settle();
    CHECK(!rig.reach(young.iova) && rig.device.wiredBytes()==held);   /* no job since */
    rig.run();
    CHECK(rig.ran==Tags{3} && rig.reach(used.iova) && rig.reach(purged.iova));   /* the newer job is done, the one before it is not */
    CHECK(!rig.device.signal(a.c,{late.handle,1}));
    rig.run();
    CHECK((rig.ran==Tags{3,2}) && !rig.reach(used.iova) && !rig.reach(purged.iova) && rig.reach(older.iova) && rig.device.wiredBytes()==held-2*Page);
    CHECK(!rig.device.closeHandle(a.c,unused.handle));
    rig.settle();
    CHECK(!rig.reach(unused.iova) && rig.reach(older.iova));
    CHECK(!rig.device.signal(a.c,{never.handle,1}));
    rig.run();
    CHECK(rig.ran.back()==1 && !rig.reach(older.iova));
}

/* A program wants its pages back while the sweeper takes them away: they are paid for again. */
static void purgeRace()
{
    Rig rig;
    Client a(rig);
    const GpuBoCreated b=a.bo(4*Page);
    Pages &pages=*Pages::newest;
    const uint64_t held=rig.device.wiredBytes();
    uint32_t before=0,after=0;
    std::thread program;
    pages.unwired=[&] {
        program=std::thread([&] {CHECK(!rig.device.setBoState(a.c,{b.handle,GpuBoKeep,0},&after));});
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    };
    CHECK(!rig.device.setBoState(a.c,{b.handle,GpuBoVolatile,0},&before));
    rig.settle();
    program.join();
    rig.settle();
    CHECK(rig.reach(b.iova) && rig.device.wiredBytes()==held);
    CHECK(!rig.device.closeHandle(a.c,b.handle));
    rig.settle();
    CHECK(!rig.device.wiredBytes());
}

/* A program lets go of a buffer whose pages are being taken away: at every moment at which the device's lock is free. */
static void closedInTheSweep()
{
    bool all=false;
    for(unsigned moment=1;!all;++moment) {
        Rig rig;
        Client a(rig);
        const GpuBoCreated b=a.bo();
        const void *lock=nullptr;
        HostUnlocked=[&](const void *mutex) {lock=mutex;};
        CHECK(rig.device.closeHandle(a.c,0));          /* takes no other */
        unsigned left=moment;
        HostUnlocked=[&](const void *mutex) {if(mutex==lock && left && !--left)CHECK(!rig.device.closeHandle(a.c,b.handle));};
        uint32_t before;
        CHECK(!rig.device.setBoState(a.c,{b.handle,GpuBoVolatile,0},&before));
        rig.settle();
        HostUnlocked=nullptr;
        all=left;                                      /* the sweep was over before */
        CHECK(!rig.device.wiredBytes() && rig.device.closeHandle(a.c,b.handle)==(all?kIOReturnSuccess:kIOReturnBadArgument));
    }
}

static void surfaces()
{
    Rig rig;
    Client a(rig,"a"),b(rig,"b"),stranger(rig,"stranger");
    IOSurface *s=Rig::surface(7,3*Page,{&a.task,&b.task},Page+0x100);
    const auto &pages=*s->memory->pages;
    const GpuBoCreated in_a=a.import(7),in_b=b.import(7);
    GpuBoCreated refused{};
    CHECK(stranger.create(&refused,{7,0,GpuBoSurface,0})==kIOReturnNotFound);
    CHECK(in_a.iova==in_b.iova && in_a.iova%Page==0x100 && in_a.bytes==3*Page && s->references==2);   /* the driver's and its cache's */
    const auto q=a.queue();
    a.submit(q.handle,{{a.ib(1)},{{in_a.handle,GpuSurfaceWrite,0}}});
    rig.settle();
    CHECK(pages.wired==1 && ram.at(rig.reach(in_a.iova,true))==pages.bytes+Page+0x100);
    CHECK(!rig.reach(in_a.iova+4*Page));
    rig.squeeze();
    CHECK(pages.wired==1);
    rig.run();
    rig.squeeze();
    CHECK(!pages.wired && !rig.reach(in_a.iova) && rig.device.wiredBytes()==Page);
    b.submit(b.queue().handle,{{b.ib(2)},{{in_b.handle,GpuSurfaceRead,0}}});
    rig.settle();
    CHECK(pages.wired==1 && rig.reach(in_b.iova));
    /* The owner empties it while the GPU holds it: the pages go once it lets go. */
    IOOptionBits before;
    s->memory->setPurgeable(kIOMemoryPurgeableEmpty,&before);
    rig.run();
    CHECK(pages.physical[1]);
    rig.squeeze();
    CHECK(!pages.physical[1]);
    CHECK(!rig.device.closeHandle(a.c,in_a.handle));
    rig.settle();
    CHECK(s->references==2);
    b.quit();
    CHECK(s->references==0);
}

/* No program waits while a surface's pages come and go: its jobs do. */
static void surfacePages()
{
    Rig rig;
    Client a(rig,"a"),b(rig,"b");
    Pages &pages=*Rig::surface(7,3*Page,{&a.task})->memory->pages;
    pages.contiguous=true;
    const GpuBoCreated s=a.import(7);
    const auto q=a.queue(),theirs=b.queue();
    const std::vector<GpuSurfaceUse> uses={{s.handle,GpuSurfaceWrite,0}};
    a.submit(q.handle,{{a.ib(1)},uses});
    CHECK(!pages.wired && !rig.onRing());
    b.submit(theirs.handle,{{b.ib(2)}});
    CHECK(rig.onRing()==1);
    rig.run();
    CHECK((rig.ran==Tags{2,1}));
    for(uint64_t at=0;at<3*Page;at+=Page)CHECK(ram.at(rig.reach(s.iova+at))==pages.bytes+at);
    CHECK(!rig.reach(s.iova+3*Page));
    /* A job that comes while the sweeper gives the pages back gets them again. */
    pages.unwired=[&] {a.submit(q.handle,{{a.ib(3)},uses});CHECK(!rig.onRing());};
    rig.squeeze();
    CHECK(!pages.unwired && pages.wired==1 && rig.onRing()==1);
    rig.run();
    CHECK((rig.ran==Tags{2,1,3}) && !a.slot(q.fault_slot));
    rig.squeeze();
    CHECK(!pages.wired);
    /* Pages that cannot be had fail the jobs that need them and nothing else. */
    Pages &others=*Rig::surface(8,Page,{&a.task})->memory->pages;
    const auto other=a.import(8);
    rig.settle();
    rig.squeeze();
    pages.refused=true;
    a.submit(q.handle,{{a.ib(4)},{uses[0],{other.handle,GpuSurfaceRead,0}}});
    CHECK(!pages.wired && !others.wired);
    a.submit(q.handle,{{a.ib(5)}});
    rig.run();
    CHECK((rig.ran==Tags{2,1,3,5}) && a.slot(q.fault_slot)==3 && a.slot(q.value_slot)==4 && rig.lines.size()==1);
    pages.refused=false;
    a.submit(q.handle,{{a.ib(6)},uses});
    rig.run();
    CHECK(rig.ran.back()==6 && a.slot(q.fault_slot)==3);
    /* The program goes before they came. */
    rig.squeeze();
    a.submit(q.handle,{{a.ib(7)},uses});
    a.quit();
    rig.run();
    CHECK(rig.ran.back()==6 && !pages.wired && !Rig::surfaces()[7]->references);
}

/* A submission waits for one table that another thread fills or clears, not for all of a large surface. */
static void besideALargeSurface()
{
    constexpr uint64_t Bytes=UINT64_C(200)<<20;
    Rig rig;
    Client a(rig,"a"),b(rig,"b");
    Rig::surface(1,Bytes,{&a.task});
    const auto s=a.import(1);
    const auto q=a.queue(),theirs=b.queue();
    const GpuIb ib=b.ib(1);
    const auto use=[&] {a.submit(q.handle,{{},{{s.handle,GpuSurfaceRead,0}}});};
    use();
    rig.run();
    const uint64_t *const first=rig.leaf(s.iova),*const last=rig.leaf(s.iova+Bytes-Page);
    const auto valid=[](const uint64_t *leaf) {return __atomic_load_n(leaf,__ATOMIC_ACQUIRE)!=0;};
    /* The other program submits once the first page has changed: whether the last one had not when that was done. */
    const auto beside=[&](auto change) {
        const bool before=valid(first);
        bool during=false;
        std::thread program([&] {
            while(valid(first)==before)std::this_thread::yield();
            b.submit(theirs.handle,{{ib}});
            during=valid(last)==before;
        });
        change();
        program.join();
        rig.run();
        return during;
    };
    bool unmapped=false,mapped=false;
    for(int i=0;i<20 && !(unmapped && mapped);++i) {   /* a busy host may keep the other thread from running in time */
        unmapped|=beside([&] {rig.squeeze();});
        mapped|=beside([&] {use();rig.settle();});
    }
    CHECK(unmapped && mapped);
}

/* To wire a large surface again takes milliseconds: one that no job names keeps its pages until the memory is needed. */
static void idleSurfaces()
{
    constexpr uint64_t Large=UINT64_C(1)<<20;
    Rig rig(4*Large+16*Page);
    Client a(rig,"a");
    IOSurface *surfaces[3];
    const Pages *pages[3];
    GpuBoCreated bo[3];
    for(unsigned i=0;i<3;++i) {
        surfaces[i]=Rig::surface(i+1,Large,{&a.task});
        pages[i]=surfaces[i]->memory->pages.get();
        bo[i]=a.import(i+1);
    }
    const auto q=a.queue();
    const GpuIb ib=a.ib(1);
    const auto use=[&](std::initializer_list<unsigned> which) {
        for(unsigned i:which) {a.submit(q.handle,{{ib},{{bo[i].handle,GpuSurfaceWrite,0}}});rig.run();}
    };
    const auto wired=[&](std::initializer_list<unsigned> which) {
        unsigned want=0,has=0;
        for(unsigned i:which)want|=1u<<i;
        for(unsigned i=0;i<3;++i)has|=unsigned(pages[i]->wired)<<i;
        return has==want && rig.device.wiredBytes()==which.size()*Large+Page;
    };
    use({1,2,0});
    rig.ticks(100);
    CHECK(wired({0,1,2}));
    /* What was used last stays longest, and what was used since the last tick stays. */
    surfaces[1]->memory->pages->unwired=[] {HostMemoryShort(false);};
    HostMemoryShort(true);
    rig.settle();
    rig.ticks(1);
    CHECK(wired({0,2}));
    HostMemoryShort(true);
    for(int i=0;i<4;++i) {use({0});rig.ticks(1);}
    CHECK(wired({0}));
    HostMemoryShort(false);
    /* Memory for something else: no more goes than it takes, and nothing for what cannot be had. */
    use({2,1,0});
    GpuBoCreated more{},large{};
    CHECK(!a.create(&more,{0,2*Large,GpuBoNew,0}));
    CHECK(pages[0]->wired && pages[1]->wired && !pages[2]->wired);
    CHECK(a.create(&large,{0,5*Large,GpuBoNew,0})==kIOReturnNoResources && pages[0]->wired && pages[1]->wired);
    use({2});
    CHECK(pages[0]->wired && !pages[1]->wired && pages[2]->wired && !a.slot(q.fault_slot));
    CHECK(!rig.device.closeHandle(a.c,more.handle));
    rig.settle();
    /* Its owner can do without what is in it, and then not. */
    use({1});
    surfaces[1]->setPurgeable(IOSurface::Volatile);
    surfaces[2]->setPurgeable(IOSurface::Empty);
    surfaces[2]->setPurgeable(IOSurface::KeepCurrent);
    surfaces[2]->setPurgeable(IOSurface::NonVolatile);
    surfaces[0]->setPurgeable(IOSurface::Volatile);
    surfaces[0]->setPurgeable(IOSurface::NonVolatile);
    rig.ticks(3);
    CHECK(wired({0,2}));
    for(const auto &b:bo)CHECK(!rig.device.closeHandle(a.c,b.handle));
    rig.settle();
    CHECK(wired({}));
}

/* The render server's surfaces get their pages before those that programs asked for earlier. */
static void renderServerFirst()
{
    Rig rig;
    Client app(rig,"app"),server(rig,"server",true);
    const Pages *pages[4];
    for(unsigned i=0;i<4;++i)pages[i]=Rig::surface(i+1,Page,{&app.task,&server.task})->memory->pages.get();
    Pages::wirings.clear();
    for(uint32_t id:{1u,2u,3u})app.import(id);
    server.import(4);
    server.import(3);                                  /* the app's, on the screen */
    rig.settle();
    CHECK((Pages::wirings==std::vector<const Pages *>{pages[3],pages[2],pages[0],pages[1]}));
}

static void order()
{
    Rig rig;
    Client a(rig,"a"),b(rig,"b");
    const auto q=a.queue(),other=a.queue(),theirs=b.queue();
    const auto gate=a.event(),done=a.event();
    /* A wait for a value nobody promised yet holds its queue and nobody else's. */
    CHECK(a.submit(q.handle,{{a.ib(1)},{},{{gate.handle,5}},{{done.handle,3}}})==1);
    CHECK(a.submit(q.handle,{{a.ib(2),a.ib(3)}})==2);
    a.submit(other.handle,{{a.ib(10)},{},{{done.handle,3}}});
    b.submit(theirs.handle,{{b.ib(20)}});
    rig.run();
    CHECK(rig.ran==Tags{20} && !a.slot(q.value_slot) && b.slot(theirs.value_slot)==1);
    CHECK(!rig.device.signal(a.c,{gate.handle,4}));
    rig.run();
    CHECK(rig.ran.size()==1);
    CHECK(!rig.device.signal(a.c,{gate.handle,6}));
    /* What waits for work already on the ring follows it there, one job of all that do. */
    CHECK(rig.onRing()==2);
    rig.run();
    CHECK((rig.ran.size()==5 && rig.ran[1]==1));
    CHECK(std::find(rig.ran.begin(),rig.ran.end(),10u)>std::find(rig.ran.begin(),rig.ran.end(),1u));
    CHECK(std::find(rig.ran.begin(),rig.ran.end(),3u)==std::find(rig.ran.begin(),rig.ran.end(),2u)+1);
    CHECK(a.slot(q.value_slot)==2 && a.slot(done.value_slot)==3 && a.slot(gate.value_slot)==6 && !a.slot(q.fault_slot));
    /* A job without commands is a point in the queue. */
    CHECK(a.submit(q.handle,{{},{},{{theirs.value_slot?gate.handle:gate.handle,6}},{{done.handle,9}}})==3);
    rig.run();
    CHECK(a.slot(q.value_slot)==3 && a.slot(done.value_slot)==9);
    /* An event never goes back. */
    CHECK(!rig.device.signal(a.c,{done.handle,2}) && a.slot(done.value_slot)==9);
}

static void surfaceOrder()
{
    Rig rig;
    Client app(rig,"app"),server(rig,"server"),camera(rig,"camera");
    Rig::surface(1,Page,{&app.task,&server.task,&camera.task});
    Rig::surface(2,Page,{&app.task,&server.task});
    const auto app1=app.import(1),server1=server.import(1),camera1=camera.import(1),app2=app.import(2),server2=server.import(2);
    const auto aq=app.queue(),other=app.queue(),sq=server.queue(),cq=camera.queue();
    const auto gate=app.event();
    /* Two jobs of one queue go on the ring, no more: the writer has its place in the line and waits there. */
    for(uint32_t i=0;i<2;++i)app.submit(aq.handle,{{app.ib(10+i)}});
    app.submit(aq.handle,{{app.ib(1)},{{app1.handle,GpuSurfaceWrite,0}},{},{{gate.handle,1}}});
    /* The reader was submitted after the writer, by another program: it runs after it, however long that takes. */
    server.submit(sq.handle,{{server.ib(2)},{{server1.handle,GpuSurfaceRead,0},{server2.handle,GpuSurfaceWrite,0}}});
    camera.submit(cq.handle,{{camera.ib(3)}});
    rig.settle();
    CHECK(rig.onRing()==3);
    /* The display waits for its surface's writes and nobody else's. */
    GpuRun run{};
    CHECK(rig.device.waitSurface(Rig::surfaces()[2].get(),now()+1000000,&run)==kIOReturnTimeout);
    CHECK(HostLastExact());
    int unknown = 0;
    CHECK(!rig.device.waitSurface(&unknown,now(),&run) && !run.done);
    while(rig.onRing())if(!rig.step())rig.rings.look();   /* the writer comes once its ring has room, the reader after it */
    const uint64_t before=now();
    rig.interrupt();
    CHECK(rig.onRing()==1 && !app.slot(gate.value_slot));
    CHECK(rig.step());
    rig.interrupt();
    const uint64_t between=now();
    rig.run();
    CHECK((rig.ran==Tags{10,11,3,1,2}));
    CHECK(!rig.device.waitSurface(Rig::surfaces()[2].get(),now(),&run));
    CHECK(run.since>=before && run.since<=between && run.done>=between && run.done<=now());
    GpuRun first=run;
    CHECK(!rig.device.waitSurface(Rig::surfaces()[1].get(),now(),&run) && run.seq==first.seq);
    /* Readers do not hold a later writer up, nor each other. */
    server.submit(sq.handle,{{server.ib(4)},{{server1.handle,GpuSurfaceRead,0}},{{server.event().handle,1}}});
    camera.submit(cq.handle,{{camera.ib(5)},{{camera1.handle,GpuSurfaceRead,0}}});
    app.submit(other.handle,{{app.ib(6)},{{app2.handle,GpuSurfaceRead,0},{app1.handle,GpuSurfaceWrite,0}}});
    rig.run();
    CHECK((rig.ran==Tags{10,11,3,1,2,5,6}));
}

/* A job that waits for what nobody promised holds nobody up, whatever it writes. */
static void promises()
{
    Rig rig;
    const auto settled=[&](uint32_t id,uint64_t deadline=0) {
        GpuRun run{};
        return rig.device.waitSurface(Rig::surfaces()[id].get(),deadline?deadline:now(),&run)==kIOReturnSuccess;
    };
    Client app(rig,"app"),server(rig,"server",true);
    Rig::surface(1,Page,{&app.task,&server.task});
    Rig::surface(2,Page,{&app.task,&server.task});
    const auto app1=app.import(1),app2=app.import(2),server1=server.import(1);
    const auto q=app.queue(),other=app.queue(),sq=server.queue();
    IOSurfaceSharedEvent *next_se=Rig::sharedEvent(1,{&app.task,&server.task});
    const auto gate=app.event(),next=app.importEvent(1);
    const std::vector<GpuSurfaceUse> writes={{app1.handle,GpuSurfaceWrite,0}};
    app.submit(q.handle,{{app.ib(1)},writes,{{gate.handle,1}}});
    server.submit(sq.handle,{{server.ib(2)},{{server1.handle,GpuSurfaceRead,0}}});
    CHECK(settled(1));
    rig.run();
    CHECK(rig.ran==Tags{2});
    /* Whoever writes the surface and signals comes first: the event says so. */
    app.submit(other.handle,{{app.ib(3)},writes,{},{{gate.handle,1}}});
    CHECK(!settled(1,now()+1000000));
    rig.run();
    CHECK((rig.ran==Tags{2,3,1}) && settled(1));
    /* Nor does what comes behind such a job: in its queue, or by an event of its own. */
    app.submit(q.handle,{{app.ib(4)},writes,{{gate.handle,2}},{{next.handle,1}}});
    app.submit(q.handle,{{app.ib(5)},{{app2.handle,GpuSurfaceWrite,0}}});
    app.submit(other.handle,{{app.ib(6)},writes,{{next.handle,1}}});
    server.submit(sq.handle,{{server.ib(7)},{{server1.handle,GpuSurfaceRead,0}}});
    CHECK(settled(1) && settled(2));
    rig.run();
    CHECK((rig.ran==Tags{2,3,1,7}));
    /* One signal lets them all go, and from then on their writes count. */
    CHECK(!rig.device.signal(app.c,{gate.handle,2}));
    CHECK(!settled(1) && !settled(2));
    server.submit(sq.handle,{{server.ib(8)},{{server1.handle,GpuSurfaceRead,0}}});
    rig.run();
    CHECK((rig.ran==Tags{2,3,1,7,4,6,8,5}));
    /* A program dies with such jobs, and another one waits for their events. */
    const auto theirs=server.importEvent(1);
    app.submit(q.handle,{{app.ib(9)},writes,{{gate.handle,3}},{{next.handle,2}}});
    app.submit(q.handle,{{app.ib(10)},writes,{{gate.handle,4}},{{next.handle,3}}});
    server.submit(sq.handle,{{server.ib(11)},{},{{theirs.handle,3}}});
    app.quit();
    rig.run();
    CHECK(rig.ran.size()==9 && rig.ran.back()==11 && server.slot(theirs.value_slot)==3 && next_se->completedValue()==3);
}

static void zeros()
{
    Rig rig;
    GpuMemory page,two;
    GpuRange range;
    const uint64_t bytes=UINT64_C(1)<<20;
    CHECK(!page.allocate(Page,36,true) && !two.allocate(2*Page,36,true));
    CHECK(!rig.space.reserveAt(&range,0,bytes) && rig.space.fill(&range,two,{ArmSmmu4KRead,false})==kIOReturnBadArgument);
    CHECK(!rig.space.fill(&range,page,{ArmSmmu4KRead,false}));
    for(uint64_t iova=0;iova<bytes;iova+=Page)CHECK(!rig.reach(iova,true) && rig.reach(iova+8)==page.spans()[0].physical+8);
    CHECK(!rig.reach(bytes) && rig.space.fill(&range,page,{ArmSmmu4KRead,false})==kIOReturnBadArgument);
    rig.space.release(&range);
    CHECK(!rig.reach(0) && !rig.space.dead());
}

/* The CPU locks a surface, on a thread of its own. */
class CpuLock {
    std::atomic<bool> held_=false;
    std::thread thread_;
public:
    CpuLock(IOSurface *s,bool writes):thread_([this,s,writes] {s->lockSurface(writes);held_=true;}) {}
    ~CpuLock() {thread_.join();}
    bool waits() const {std::this_thread::sleep_for(std::chrono::milliseconds(20));return !held_;}
};
static void cpuLocks()
{
    Rig rig;
    Client app(rig,"app"),reader(rig,"reader");
    IOSurface *s=Rig::surface(1,Page,{&app.task,&reader.task});
    const auto written=app.import(1),read=reader.import(1);
    const auto aq=app.queue(),rq=reader.queue();
    s->lockSurface(true);
    reader.submit(rq.handle,{{reader.ib(1)},{{read.handle,GpuSurfaceRead,0}}});
    s->lockSurface(false);                             /* nobody writes it */
    rig.run();
    for(uint32_t tag=2;tag<4;++tag) {
        app.submit(aq.handle,{{app.ib(tag)},{{written.handle,GpuSurfaceWrite,0}}});
        CpuLock cpu(s,tag==3);
        CHECK(cpu.waits());
        rig.run();
    }
    CHECK((rig.ran==Tags{1,2,3}));
    s->lockSurface(true);
}

/* A program empties a surface that the GPU wrote and asks for it again: CoreVideo's pools do. */
static void surfacePurge()
{
    Rig rig;
    Client a(rig);
    IOSurface *s=Rig::surface(1,3*Page,{&a.task});
    const auto image=a.import(1),again=a.import(1);
    const auto q=a.queue();
    const std::vector<GpuSurfaceUse> writes={{image.handle,GpuSurfaceWrite,0}};
    for(const bool wired:{true,false})for(const auto ask:{IOSurface::KeepCurrent,IOSurface::NonVolatile}) {
        a.submit(q.handle,{{a.ib(1)},writes});
        rig.run();
        if(!wired)rig.squeeze();
        CHECK(s->setPurgeable(IOSurface::Volatile)==IOSurface::NonVolatile && s->setPurgeable(IOSurface::KeepCurrent)==IOSurface::Volatile);
        s->setPurgeable(IOSurface::Empty);
        CHECK(s->setPurgeable(ask)==IOSurface::Empty);
        s->setPurgeable(IOSurface::NonVolatile);
        CHECK(s->setPurgeable(IOSurface::KeepCurrent)==IOSurface::NonVolatile);
    }
    a.submit(q.handle,{{a.ib(2)},writes});
    {
        CpuLock cpu(s,false);
        CHECK(cpu.waits());
        rig.run();
    }
    CHECK(rig.ran.back()==2 && !rig.device.closeHandle(a.c,again.handle));
    a.quit();
    CHECK(!s->references && s->caches.empty() && !s->current);
}

/* A program does not wait for the work another has on the GPU, nor for all it still has in the line. */
static void fairness()
{
    Rig rig;
    Client heavy(rig,"heavy"),light(rig,"light");
    const auto hq=heavy.queue(),lq=light.queue();
    rig.lasts[100]=60000000;
    for(uint32_t i=0;i<10;++i)heavy.submit(hq.handle,{{heavy.ib(i?100+i:100)}});
    CHECK(rig.onRing()==2 && !rig.step());
    light.submit(lq.handle,{{light.ib(1)}});
    rig.work();
    CHECK(rig.ran.size()==11 && rig.ran[0]==1 && rig.ran[1]==100);

    /* More programs than rings, and each always has more: all of them get one, for nobody keeps his. */
    std::list<Client> clients;
    rig.ran.clear();
    for(uint32_t i=0;i<40;++i)rig.lasts[200+i]=1000000;
    for(uint32_t i=0;i<5;++i) {
        Client &c=clients.emplace_back(rig);
        const auto queue=c.queue();
        for(uint32_t n=0;n<8;++n)c.submit(queue.handle,{{c.ib(200+8*i+n)}});
    }
    rig.work();
    for(uint32_t i=0;i<5;++i)CHECK(std::find(rig.ran.begin(),rig.ran.end(),200+8*i)-rig.ran.begin()<32);   /* all of the others' */
    CHECK(rig.ran.size()==40);

    /* A program's queues take turns on its ring, and none of its jobs interrupts another. */
    const auto other=heavy.queue();
    rig.lasts[300]=30000000;
    rig.ran.clear();
    for(uint32_t i=0;i<8;++i)heavy.submit(hq.handle,{{heavy.ib(300+i)}});
    CHECK(!rig.step());
    heavy.submit(other.handle,{{heavy.ib(400)}});
    CHECK(rig.onRing()==2);
    rig.work();
    CHECK(rig.ran.size()==9 && rig.ran[0]==300 && rig.ran[2]==400);
}

/* The desktop's jobs go in the middle of everybody's, and never behind one. */
static void desktop()
{
    Rig rig;
    Client server(rig,"server",true);
    const auto sq=server.queue();
    std::list<Client> clients;
    for(uint32_t i=0;i<4;++i) {
        Client &c=clients.emplace_back(rig);
        rig.lasts[100+i]=3000000;
        c.submit(c.queue().handle,{{c.ib(100+i)}});
    }
    CHECK(rig.onRing()==3 && !rig.step());
    server.submit(sq.handle,{{server.ib(1)}});
    server.submit(sq.handle,{{server.ib(2)}});
    CHECK(rig.onRing(GpuRings::Desktop)==2 && rig.step() && rig.step() && (rig.ran==Tags{1,2}));
    rig.interrupt();
    rig.work();
    for(uint32_t i=0;i<4;++i)CHECK(std::count(rig.ran.begin(),rig.ran.end(),100+i)==1);
}

/* What the desktop waits for stays where it can be interrupted, and has the GPU before work that has had more of it. */
static void awaited()
{
    Rig rig;
    Client heavy(rig,"heavy"),app(rig,"app"),server(rig,"server",true);
    Rig::surface(1,Page,{&app.task,&server.task});
    const auto written=app.import(1),read=server.import(1);
    const auto hq=heavy.queue(),q=app.queue(),other=app.queue(),sq=server.queue(),sq2=server.queue();
    const auto e=app.event();
    rig.settle();
    rig.lasts[100]=40000000;
    heavy.submit(hq.handle,{{heavy.ib(100)}});
    CHECK(!rig.step());
    app.submit(other.handle,{{app.ib(10)}});
    app.submit(other.handle,{{app.ib(11)},{},{},{{e.handle,1}}});
    app.submit(q.handle,{{app.ib(12)},{},{{e.handle,1}}});
    app.submit(q.handle,{{app.ib(13)},{{written.handle,GpuSurfaceWrite,0}}});
    server.submit(sq.handle,{{server.ib(2)},{{read.handle,GpuSurfaceRead,0}}});
    CHECK(!rig.onRing(GpuRings::Desktop));
    server.submit(sq2.handle,{{server.ib(3)}});
    rig.work();
    CHECK((rig.ran==Tags{3,10,11,12,13,2,100}));
}

/* The desktop's job goes in the middle of another's, unless it needs what that one makes. */
static void across()
{
    Rig rig;
    Client app(rig,"app"),server(rig,"server",true);
    Rig::surface(1,Page,{&app.task,&server.task});
    const auto written=app.import(1),read=server.import(1);
    const auto q=app.queue(),sq=server.queue(),other=server.queue();
    rig.settle();
    rig.pause_at=10;
    app.submit(q.handle,{{app.ib(10)},{{written.handle,GpuSurfaceWrite,0}}});
    rig.run();
    server.submit(sq.handle,{{server.ib(1)},{{read.handle,GpuSurfaceRead,0}}});
    app.submit(q.handle,{{app.ib(11)},{{written.handle,GpuSurfaceWrite,0}}});
    server.submit(sq.handle,{{server.ib(2)},{{read.handle,GpuSurfaceRead,0}}});
    CHECK(!rig.onRing(GpuRings::Desktop));
    server.submit(other.handle,{{server.ib(3)}});
    CHECK(rig.onRing(GpuRings::Desktop)==1 && rig.step());
    CHECK(rig.ran==Tags{3});
    rig.interrupt();
    CHECK(rig.step() && !rig.onRing(GpuRings::Desktop));
    rig.interrupt();
    CHECK(rig.onRing(GpuRings::Desktop)==1 && rig.onRing()==2);
    rig.run();
    CHECK((rig.ran==Tags{3,10,1,11,2}));

    /* A job of several command buffers can be left in each of them. */
    enum : uint32_t {More=Rig::Continued|20};
    rig.ran.clear();
    rig.pause_at=20;
    app.submit(q.handle,{{app.ib(20),app.ib(More),app.ib(21),app.ib(22)}});
    rig.run();
    server.submit(other.handle,{{server.ib(4)}});
    rig.pause_at=21;
    while(rig.step())rig.interrupt();
    server.submit(other.handle,{{server.ib(5)}});
    rig.run();
    CHECK((rig.ran==Tags{4,20,More,5,21,22}));
}

/* The governor hears of a job when the GPU gets it, whoever let it go. */
static void governor()
{
    Rig rig;
    Client a(rig);
    const auto q=a.queue();
    const auto e=a.event();
    a.submit(q.handle,{{a.ib(1)},{},{{e.handle,1}}});
    CHECK(!rig.placed);
    CHECK(!rig.device.signal(a.c,{e.handle,1}));
    CHECK(rig.placed==1);
    rig.run();
    CHECK(rig.placed==1);
}

static void limits()
{
    Rig rig(UINT64_C(4)<<20,UINT64_C(1)<<20);
    Client app(rig,"app"),server(rig,"server",true);
    /* Addresses run short: the render server still gets some. */
    std::vector<GpuRange> taken(113);
    for(GpuRange &range:taken)CHECK(!rig.space.reserve(&range,GpuMemoryMaxBytes));
    Rig::surface(9,Page,{&app.task,&server.task});
    GpuBoCreated b{};
    CHECK(app.create(&b,{0,Page,GpuBoNew,GpuBoUnbacked})==kIOReturnNoResources);
    CHECK(app.create(&b,{9,0,GpuBoSurface,0})==kIOReturnNoResources);
    CHECK(!server.create(&b,{0,Page,GpuBoNew,GpuBoUnbacked}) && !server.create(&b,{9,0,GpuBoSurface,0}));
    for(GpuRange &range:taken)rig.space.release(&range);
    CHECK(!app.create(&b,{0,Page,GpuBoNew,GpuBoUnbacked}));
    rig.settle();
    rig.squeeze();
    CHECK(!rig.device.wiredBytes());
    /* Surfaces count like buffers: what goes over the app's part fails its job, and the server's part stays the server's. */
    Client wide(rig,"wide");
    const uint64_t large=UINT64_C(2)<<20;
    const Pages &first=*Rig::surface(1,large,{&wide.task})->memory->pages,&second=*Rig::surface(2,large,{&wide.task})->memory->pages;
    const Pages &shown=*Rig::surface(3,UINT64_C(1)<<20,{&server.task})->memory->pages;
    const auto one=wide.import(1),two=wide.import(2);
    const auto q=wide.queue();
    rig.settle();
    CHECK(!first.wired && second.wired==1);            /* no job names the first */
    wide.submit(q.handle,{{wide.ib(1)},{{one.handle,GpuSurfaceRead,0}}});
    rig.run();
    wide.submit(q.handle,{{wide.ib(2)},{{one.handle,GpuSurfaceRead,0},{two.handle,GpuSurfaceRead,0}}});
    rig.run();
    CHECK(rig.ran==Tags{1} && wide.slot(q.fault_slot)==2 && wide.slot(q.value_slot)==2);
    const auto mine=server.import(3);
    const auto sq=server.queue();
    server.submit(sq.handle,{{server.ib(3)},{{mine.handle,GpuSurfaceRead,0}}});
    rig.run();
    CHECK((rig.ran==Tags{1,3}) && shown.wired==1);
    rig.squeeze();
    CHECK(rig.device.wiredBytes()==3*Page);
    /* Jobs that wait for ever: a program gets no more than so many. */
    const auto never=wide.event();
    uint64_t value;
    size_t jobs=0;
    while(jobs<100000 && !wide.submit(q.handle,{{},{},{{never.handle,1}}},&value))++jobs;
    CHECK(jobs>=1024 && jobs<100000);
    CHECK(server.submit(sq.handle,{{server.ib(4)}}));
    rig.run();
    CHECK(rig.ran.back()==4);
}

static void waiting()
{
    Rig rig;
    Client a(rig);
    const auto q=a.queue();
    const auto e=a.event(1);
    a.submit(q.handle,{{a.ib(1)}});
    CHECK(a.wait({{q.handle,1}},now())==kIOReturnTimeout);
    CHECK(!a.wait({{q.handle,1},{e.handle,1}},now(),GpuWaitAny));
    CHECK(a.wait({{q.handle,1},{e.handle,1}},now()+2000000)==kIOReturnTimeout);
    CHECK(!HostLastExact());
    IOReturn status=kIOReturnBusy;
    std::thread waiter([&] {status=a.wait({{q.handle,1},{e.handle,2}},UINT64_MAX);});
    while(!rig.device.lost() && !a.c->slots.waiting)std::this_thread::yield();
    rig.run();
    CHECK(!rig.device.signal(a.c,{e.handle,2}));
    waiter.join();
    CHECK(!status);
    /* An interrupt that got lost costs a second at most, whoever waits. */
    a.submit(q.handle,{{a.ib(9)}});
    CHECK(rig.step() && a.slot(q.value_slot)==1);
    rig.device.tick();
    rig.settle();
    CHECK(a.slot(q.value_slot)==2);
    /* Without the interrupt a wait looks for itself. */
    rig.polled=true;
    a.submit(q.handle,{{a.ib(2)}});
    CHECK(rig.step() && !a.wait({{q.handle,3}},now()+UINT64_C(5000000000)));
    /* The connection closes under a wait. */
    std::thread stuck([&] {status=a.wait({{e.handle,100}},UINT64_MAX);});
    while(!a.c->slots.waiting)std::this_thread::yield();
    rig.device.close(a.c);
    stuck.join();
    CHECK(status==kIOReturnAborted);
}

/* The second submission sees the first job's fence only after checking its wait. */
static void polledFence()
{
    Rig rig;
    Client a(rig),b(rig);
    Rig::surface(1,Page,{&a.task,&b.task});
    const auto in_a=a.import(1),in_b=b.import(1);
    rig.settle();
    const auto aq=a.queue(),bq=b.queue();
    a.submit(aq.handle,{{a.ib(1)},{{in_a.handle,GpuSurfaceWrite,0}}});
    CHECK(rig.step() && !a.slot(aq.value_slot));
    b.submit(bq.handle,{{b.ib(2)},{{in_b.handle,GpuSurfaceRead,0}}});
    CHECK(a.slot(aq.value_slot)==1 && !rig.onRing());
    rig.device.tick();
    rig.run();
    CHECK((rig.ran==Tags{1,2}) && b.slot(bq.value_slot)==1);
    /* And others hear of a shared event that such a job signals. */
    IOSurfaceSharedEvent *se=Rig::sharedEvent(1,{&a.task,&b.task});
    const auto mine=a.importEvent(1);
    a.submit(aq.handle,{{a.ib(3)},{},{},{{mine.handle,1}}});
    CHECK(rig.step() && !a.slot(mine.value_slot) && !se->completedValue());
    b.submit(bq.handle,{{b.ib(4)}});
    CHECK(a.slot(mine.value_slot)==1);
    rig.settle();
    CHECK(se->completedValue()==1);
    rig.run();
    CHECK((rig.ran==Tags{1,2,3,4}));
}

static void sharedEvents()
{
    Rig rig;
    Client a(rig,"a"),b(rig,"b"),c(rig,"c");
    IOSurfaceSharedEvent *se=Rig::sharedEvent(10,{&a.task,&b.task},4);
    GpuEventCreated bad{};
    CHECK(a.createEvent(10,1,&bad)==kIOReturnBadArgument);
    CHECK(a.createEvent(99,0,&bad)==kIOReturnBadArgument);
    CHECK(c.createEvent(10,0,&bad)==kIOReturnBadArgument);
    const auto mine=a.importEvent(10);
    const auto theirs=b.importEvent(10);
    CHECK(a.slot(mine.value_slot)==4 && b.slot(theirs.value_slot)==4 && se->references==2);
    const auto q=b.queue();
    b.submit(q.handle,{{b.ib(1)},{},{{theirs.handle,5}}});
    CHECK(!rig.step());
    CHECK(!rig.device.signal(a.c,{mine.handle,5}));
    CHECK(se->completedValue()==5);
    rig.run();
    CHECK(rig.ran==Tags{1} && b.slot(theirs.value_slot)==5);
    /* A program may open it as often as it likes; each handle ends for itself. */
    std::vector<GpuEventCreated> many;
    for(int i=0;i<5000;++i)many.push_back(b.importEvent(10));
    CHECK(se->references==2);                          /* all handles share one GpuTimeline */
    for(const auto &e:many) {CHECK(b.slot(e.value_slot)==5);CHECK(!rig.device.closeHandle(b.c,e.handle));}
    CHECK(b.slot(theirs.value_slot)==5 && b.wait({{q.handle,1},{theirs.handle,5}},now())==kIOReturnBadArgument);   /* IOSurface does that */
    a.quit();                                          /* the event lives on in b */
    CHECK(se->references==2);
    /* The job is done at the interrupt; its thread tells IOSurface. */
    b.submit(q.handle,{{b.ib(2)},{},{},{{theirs.handle,6}}});
    CHECK(rig.step());
    rig.device.completed();
    CHECK(b.slot(q.value_slot)==2 && b.slot(theirs.value_slot)==6 && se->completedValue()==5);
    rig.device.retired();
    CHECK(se->completedValue()==6);
    /* Once another process signalled, whoever looks next sees it, and IOSurface's thread has nothing left to do. */
    b.submit(q.handle,{{b.ib(3)},{},{{theirs.handle,8}}});
    CHECK(!rig.step());
    se->signal(8);
    b.submit(b.queue().handle,{{b.ib(4)},{},{{theirs.handle,8}}});
    rig.run();
    CHECK(rig.ran.size()==4 && b.slot(theirs.value_slot)==8);
    /* With its last handle goes the reference. */
    CHECK(!rig.device.closeHandle(b.c,theirs.handle));
    CHECK(se->references==1);
}

static void sharedEventWaits()
{
    Rig rig;
    Client a(rig,"a");
    const auto q1=a.queue(),q2=a.queue();
    IOSurfaceSharedEvent *se=Rig::sharedEvent(1,{&a.task}),*other=Rig::sharedEvent(2,{&a.task});
    const auto e=a.importEvent(1),o=a.importEvent(2);
    /* IOSurface tells of the lowest value, and then of the next. */
    a.submit(q1.handle,{{a.ib(10)},{},{{e.handle,10}}});
    a.submit(q2.handle,{{a.ib(5)},{},{{e.handle,5}}});
    CHECK(!rig.step());
    se->signal(5);
    rig.run();
    CHECK(rig.ran==Tags{5} && a.slot(e.value_slot)==5);
    se->signal(10);
    rig.run();
    CHECK((rig.ran==Tags{5,10}) && a.slot(e.value_slot)==10);
    /* It is asked once for both of these, and again when the first has come. */
    const unsigned before=se->notify_calls;
    a.submit(q1.handle,{{a.ib(15)},{},{{e.handle,15}}});
    a.submit(q2.handle,{{a.ib(20)},{},{{e.handle,20}}});
    CHECK(se->notify_calls==before+1);
    se->signal(15);
    rig.run();
    CHECK((rig.ran==Tags{5,10,15}) && se->notify_calls==before+2);
    se->signal(20);
    rig.run();
    CHECK((rig.ran==Tags{5,10,15,20}));
    /* A job of this connection brings it past a value IOSurface was asked for, so the jobs behind that need to be told of theirs. */
    a.submit(q1.handle,{{a.ib(21)},{},{{e.handle,22}}});
    a.submit(q1.handle,{{a.ib(22)},{},{{e.handle,30}}});
    a.submit(q2.handle,{{a.ib(23)},{},{},{{e.handle,25}}});
    rig.run();
    CHECK(rig.ran.size()==6 && rig.ran.back()==21 && se->completedValue()==25);
    se->signal(30);
    rig.run();
    CHECK(rig.ran.back()==22);
    /* One after the other. */
    a.submit(q1.handle,{{a.ib(30)},{},{{e.handle,35},{o.handle,3}}});
    se->signal(35);
    rig.run();
    CHECK(rig.ran.back()==22 && other->pendingCount()==1);
    other->signal(3);
    rig.run();
    CHECK(rig.ran.back()==30);
    /* What was signalled already holds nobody, and the caller does not wait for the GPU to wake. */
    other->signal(4);
    rig.asleep=true;
    a.submit(q1.handle,{{a.ib(31)},{},{{o.handle,4}}});
    CHECK(rig.asleep && !rig.onRing() && !other->pendingCount());
    rig.run();
    CHECK(!rig.asleep && rig.ran.back()==31);
    /* One call can leave any number of events to ask for. */
    const auto gate=a.event();
    std::vector<IOSurfaceSharedEvent *> many;
    for(uint32_t i=0;i<100;++i) {
        many.push_back(Rig::sharedEvent(100+i,{&a.task}));
        a.submit(a.queue().handle,{{a.ib(100+i)},{},{{gate.handle,1},{a.importEvent(100+i).handle,1}}});
    }
    CHECK(!many[99]->pendingCount() && !rig.device.signal(a.c,{gate.handle,1}));
    CHECK(!rig.step());
    for(IOSurfaceSharedEvent *one:many) {CHECK(one->pendingCount()==1);one->signal(1);}
    const size_t ran=rig.ran.size();
    rig.run();
    CHECK(rig.ran.size()==ran+100);
}

/* IOSurface has no memory to tell with: the job fails at once and still signals, rather than wait for good. */
static void sharedEventRefused()
{
    Rig rig;
    Client a(rig,"a");
    const auto q=a.queue();
    Rig::sharedEvent(1,{&a.task});
    const auto e=a.importEvent(1),done=a.event();
    IOSurfaceSharedEventListener::singleton().fail_notify=true;
    a.submit(q.handle,{{a.ib(1)},{},{{e.handle,2}},{{done.handle,1}}});
    a.submit(q.handle,{{a.ib(2)}});
    rig.run();
    CHECK(rig.ran==Tags{2} && a.slot(q.fault_slot)==1 && a.slot(q.value_slot)==2 && a.slot(done.value_slot)==1 && !a.slot(e.value_slot));
    IOSurfaceSharedEventListener::singleton().fail_notify=false;
    a.submit(q.handle,{{a.ib(3)},{},{{e.handle,2}}});
    CHECK(!rig.step());
    CHECK(!rig.device.signal(a.c,{e.handle,2}));
    rig.run();
    CHECK(rig.ran.back()==3);
}

/* Every thread of a race: programs that submit, IOSurface's, and other processes that signal. Nobody is forgotten. */
static void sharedEventRace()
{
    Rig rig;
    Client a(rig,"a"),b(rig,"b");
    enum : uint64_t {Rounds=300};
    IOSurfaceSharedEvent *se=Rig::sharedEvent(1,{&a.task,&b.task});
    const auto in_a=a.importEvent(1),in_b=b.importEvent(1);
    const auto aq=a.queue(),bq=b.queue();
    const GpuIb ia=a.ib(1),ib=b.ib(2);
    std::thread waits([&] {for(uint64_t i=1;i<=Rounds;++i)a.submit(aq.handle,{{ia},{},{{in_a.handle,3*i}}});});
    std::thread signals([&] {for(uint64_t i=1;i<=Rounds;++i)b.submit(bq.handle,{{ib},{},{{in_b.handle,3*i-2}},{{in_b.handle,3*i-1}}});});
    const auto end=std::chrono::steady_clock::now()+std::chrono::seconds(60);
    const auto late=[&] {return std::chrono::steady_clock::now()>end;};
    std::thread outside([&] {
        for(uint64_t i=1;i<=Rounds;++i) {
            se->signal(3*i-2);
            while(se->completedValue()<3*i-1 && !late())std::this_thread::yield();
            se->signal(3*i);
        }
    });
    while((a.slot(aq.value_slot)<Rounds || b.slot(bq.value_slot)<Rounds) && !late()) {
        if(rig.step())rig.interrupt();else rig.settle();
    }
    waits.join();signals.join();outside.join();
    CHECK(rig.ran.size()==2*Rounds);
}

static void sharedEventAbandoned()
{
    Rig rig;
    IOSurfaceSharedEvent *se=Rig::sharedEvent(77,{});
    {
        Client a(rig,"a");
        se->visible.insert(&a.task);
        const auto e=a.importEvent(77);
        const auto q=a.queue();
        a.submit(q.handle,{{a.ib(1)},{},{{e.handle,100}}});
        CHECK(se->pendingCount()==1 && se->references==3);   /* the test's, the timeline's and IOSurface's own */
        a.quit();
        rig.run();
    }
    /* The timeline is gone, and what IOSurface still has to tell of finds nobody. */
    CHECK(se->references==2 && rig.accelerator.refs==2);
    se->signal(100);
    rig.settle();
    CHECK(se->references==1 && rig.accelerator.refs==1);
    Client b(rig,"b");
    se->visible.insert(&b.task);
    const auto e2=b.importEvent(77);
    CHECK(b.slot(e2.value_slot)==100);
}

static void dying()
{
    Rig rig;
    Client a(rig,"a"),b(rig,"b");
    Rig::surface(1,Page,{&a.task,&b.task});
    IOSurfaceSharedEvent *se=Rig::sharedEvent(2,{&a.task,&b.task});
    const auto in_a=a.import(1),in_b=b.import(1);
    const auto never=a.event(),shared=a.importEvent(2);
    const auto theirs=b.importEvent(2);
    const auto q=a.queue();
    a.submit(q.handle,{{a.ib(1)}});
    a.submit(q.handle,{{a.ib(2)},{{in_a.handle,GpuSurfaceWrite,0}},{{never.handle,1}},{{shared.handle,8}}});
    b.submit(b.queue().handle,{{b.ib(3)},{{in_b.handle,GpuSurfaceRead,0}}});
    /* a goes, and with it whoever would have signalled: nobody is left waiting for it. */
    a.quit();
    rig.run();
    CHECK((rig.ran==Tags{1,3}) && b.slot(theirs.value_slot)==8 && se->completedValue()==8 && rig.faults.empty());
}

/* A writer hangs. Its reader is on the same connection, but in a different queue. */
static void recoveryOfQueues()
{
    Rig rig;
    Client a(rig);
    Rig::surface(1,Page,{&a.task});
    const auto image=a.import(1);
    const auto writer=a.queue(),reader=a.queue();
    const auto gate=a.event(),done=a.event();
    a.submit(writer.handle,{{a.ib(1)},{{image.handle,GpuSurfaceWrite,0}}});
    a.submit(reader.handle,{{a.ib(2)},{{image.handle,GpuSurfaceRead,0}}});
    a.submit(reader.handle,{{a.ib(3)}});
    a.submit(reader.handle,{{a.ib(4)}});
    /* Both queues wait on the same gate. Only the writer's tail should skip the wait and signal. */
    a.submit(writer.handle,{{a.ib(5)},{},{{gate.handle,1}},{{done.handle,1}}});
    a.submit(reader.handle,{{a.ib(6)},{},{{gate.handle,1}}});
    rig.hang_at=1;
    rig.run();
    CHECK(rig.ran.empty() && rig.onRing()==2);
    CHECK(rig.recover(true)==1);
    rig.run();
    CHECK((rig.ran==Tags{2,3,4}));
    CHECK(a.slot(writer.fault_slot)==2 && a.slot(writer.value_slot)==2 && a.slot(done.value_slot)==1);
    CHECK(!a.slot(reader.fault_slot) && a.slot(reader.value_slot)==3);
    CHECK(!rig.device.signal(a.c,{gate.handle,1}));
    rig.run();
    CHECK((rig.ran==Tags{2,3,4,6}) && a.slot(reader.value_slot)==4 && !a.slot(reader.fault_slot));
}

/* The reader sees only the skipped writer. The earlier write must still precede the read. */
static void skippedWriter()
{
    Rig rig;
    Client a(rig);
    Rig::surface(1,Page,{&a.task});
    const auto s=a.import(1);
    const auto bad=a.queue(),writer=a.queue(),reader=a.queue();
    a.submit(bad.handle,{{a.ib(1)}});
    a.submit(writer.handle,{{a.ib(2)}});
    a.submit(writer.handle,{{a.ib(3)}});
    a.submit(writer.handle,{{a.ib(4)},{{s.handle,GpuSurfaceWrite,0}}});
    a.submit(bad.handle,{{a.ib(5)},{{s.handle,GpuSurfaceWrite,0}}});
    a.submit(reader.handle,{{a.ib(6)},{{s.handle,GpuSurfaceRead,0}}});
    rig.hang_at=1;
    rig.run();
    CHECK(rig.onRing()==2);
    CHECK(rig.recover(true)==1);
    rig.run();
    CHECK((rig.ran==Tags{2,3,4,6}));
    CHECK(a.slot(bad.fault_slot)==2 && !a.slot(writer.fault_slot) && !a.slot(reader.fault_slot));
}

static void recoveryLimits()
{
    /* Changing queues cannot dodge the connection's limit. The render server remains exempt. */
    for(bool server:{false,true}) {
        Rig rig;
        Client a(rig,"client",server);
        rig.hang_at=1;
        const auto other=a.queue();
        for(unsigned i=0;i<GpuConnection::MaxHangs;++i) {
            a.submit(a.queue().handle,{{a.ib(1)}});
            a.submit(other.handle,{{a.ib(2)}});
            rig.run();
            CHECK(rig.onRing()==2);
            const bool revoked=!server && i+1==GpuConnection::MaxHangs;
            CHECK(rig.recover(true)==(revoked?0u:1u));
            rig.run();
            CHECK(a.slot(other.value_slot)==i+1 && a.slot(other.fault_slot)==(revoked?i+1:0));
            CHECK(rig.ran.size()==(revoked?i:i+1));
        }
        uint64_t value=0;
        CHECK(a.submit(other.handle,{{a.ib(3)}},&value)==(server?kIOReturnSuccess:kIOReturnNotPermitted));
        rig.run();
    }

    /* A close cannot reach the jobs still on the ring. A rewind brings them back after the close. */
    Rig rig;
    Client a(rig);
    a.submit(a.queue().handle,{{a.ib(1)}});
    a.submit(a.queue().handle,{{a.ib(2)}});
    rig.hang_at=1;
    rig.run();
    CHECK(rig.onRing()==2);
    a.quit();
    CHECK(!rig.recover(true));
    rig.run();
    CHECK(rig.ran.empty() && rig.pages_done==1);
}

static void recovery()
{
    Rig rig;
    Client bad(rig,"bad"),good(rig,"good");
    Rig::surface(1,Page,{&bad.task,&good.task});
    const auto in_bad=bad.import(1),in_good=good.import(1);
    const auto bq=bad.queue(),gq=good.queue();
    IOSurfaceSharedEvent *flag_se=Rig::sharedEvent(3,{&bad.task});
    const auto flag=bad.importEvent(3);
    good.submit(gq.handle,{{good.ib(1)}});
    bad.submit(bq.handle,{{bad.ib(2)},{{in_bad.handle,GpuSurfaceWrite,0}},{},{{flag.handle,1}}});
    good.submit(gq.handle,{{good.ib(3)},{{in_good.handle,GpuSurfaceRead,0}}});
    bad.submit(bq.handle,{{bad.ib(4)}});
    const auto bad_other=bad.queue();
    bad.submit(bad_other.handle,{{bad.ib(4)},{},{{bad.event().handle,1}},{{flag.handle,2}}});
    good.submit(gq.handle,{{good.ib(5)}});
    rig.hang_at=2;
    rig.run();
    CHECK(rig.ran==Tags{1} && rig.onRing()>1);
    rig.recover(true);
    /* The guilty job says so before it counts as done, and signals. */
    CHECK(bad.slot(bq.fault_slot)==1 && bad.slot(bq.value_slot)==1 && bad.slot(flag.value_slot)==1 && flag_se->completedValue()==1);
    rig.run();
    /* The rest of its queue goes the same way. The other queue still waits. */
    CHECK((rig.ran==Tags{1,3,5}));
    CHECK(good.slot(gq.value_slot)==3 && !good.slot(gq.fault_slot) && bad.slot(bq.value_slot)==2 && bad.slot(bq.fault_slot)==2);
    CHECK(!bad.slot(bad_other.value_slot) && !bad.slot(bad_other.fault_slot) && bad.slot(flag.value_slot)==1);
    CHECK(rig.lines.size()==1 && rig.lines[0].find("bad[100]")!=std::string::npos);
    /* It may go on, unless it does it again and again. */
    bad.submit(bq.handle,{{bad.ib(6)}});
    rig.run();
    CHECK(rig.ran.back()==6);
    uint64_t refused=0;
    for(int i=0;i<2;++i) {
        bad.submit(bq.handle,{{bad.ib(2)}});
        rig.run();
        rig.recover(true);
        rig.run();
    }
    /* Revocation releases even the other queue's held job, and bars every queue. */
    CHECK(bad.slot(bad_other.value_slot)==1 && bad.slot(bad_other.fault_slot)==1 && bad.slot(flag.value_slot)==2 && flag_se->completedValue()==2);
    CHECK(bad.submit(bq.handle,{{bad.ib(7)}},&refused)==kIOReturnNotPermitted);
    CHECK(bad.submit(bad_other.handle,{{bad.ib(7)}},&refused)==kIOReturnNotPermitted);
    good.submit(gq.handle,{{}});
    rig.run();

    /* The driver's own failure costs nobody a job, unless the GPU stands in the same one again. */
    good.submit(gq.handle,{{good.ib(6)}});
    rig.hang_at=6;
    rig.run();
    rig.recover(false);
    CHECK(good.slot(gq.value_slot)==4);
    rig.run();
    rig.recover(false);
    CHECK(good.slot(gq.value_slot)==5 && good.slot(gq.fault_slot)==5);

    /* The GPU is gone: every wait ends, nothing is taken any more. */
    IOReturn status=kIOReturnBusy;
    const uint64_t last=good.submit(gq.handle,{{good.ib(7)}});
    std::thread waiter([&] {status=good.wait({{gq.handle,last}},UINT64_MAX);});
    while(!good.c->slots.waiting)std::this_thread::yield();
    rig.device.halt(true);
    rig.device.lose();
    waiter.join();
    uint64_t value;
    CHECK(status==kIOReturnAborted && good.page->lost && good.submit(gq.handle,{{}},&value)==kIOReturnNotResponding);
}

/* The GPU stops with work on both rings. The job it stood in pays for it, not the desktop's, which could not interrupt that. */
static void recoveryOfBoth()
{
    enum : unsigned {High=GpuRings::Desktop,Low=1};
    Rig rig;
    Client bad(rig,"bad"),good(rig,"good"),server(rig,"server",true);
    const auto bq=bad.queue(),gq=good.queue(),sq=server.queue();
    bad.submit(bq.handle,{{bad.ib(10)}});
    good.submit(gq.handle,{{good.ib(20)}});
    rig.hang_at=10;
    rig.run();
    server.submit(sq.handle,{{server.ib(1)}});
    CHECK(!rig.step() && rig.onRing(High)==1 && rig.rings.current()==Low);
    rig.recover(true);
    CHECK(rig.rings.current()==High && bad.slot(bq.fault_slot)==1);
    rig.run();
    CHECK((rig.ran==Tags{1,20}) && !server.slot(sq.fault_slot) && !good.slot(gq.fault_slot));
}

/* A job may take as long as it likes, for it makes room when it is asked to. With nobody else at work a tick asks. */
static void endless()
{
    Rig rig;
    Client a(rig,"a"),b(rig,"b"),server(rig,"server",true);
    const auto aq=a.queue(),bq=b.queue(),sq=server.queue();
    rig.lasts[1]=20000000;
    a.submit(aq.handle,{{a.ib(1)}});
    CHECK(!rig.step());
    rig.ticks(1);
    CHECK(rig.onRing()==1);
    rig.ticks(1);
    CHECK(rig.onRing(GpuRings::Desktop)==1);
    rig.work();
    CHECK(rig.ran==Tags{1} && !rig.ring_failures);
    rig.ticks(3);
    CHECK(!rig.onRing());

    rig.hang_at=2;
    a.submit(aq.handle,{{a.ib(2)}});
    rig.run();
    rig.ticks(2);
    CHECK(!rig.step());
    rig.recover(true);
    CHECK(a.slot(aq.fault_slot)==2 && !rig.onRing());

    /* The desktop's own is asked, too. */
    rig.hang_at=3;
    server.submit(sq.handle,{{server.ib(3)}});
    rig.run();
    rig.ticks(2);
    CHECK(!rig.step());
    rig.recover(true);
    CHECK(server.slot(sq.fault_slot)==1);

    /* Nobody waits for the job of a program that is gone, and nothing but a recovery ends it. That comes when no other program's job is
     * half done, for it would run that again from its beginning. */
    rig.hang_at=0;
    rig.lasts[4]=UINT64_MAX;
    rig.lasts[5]=60000000;
    rig.ran.clear();
    b.submit(bq.handle,{{b.ib(4)}});
    a.submit(aq.handle,{{a.ib(5)}});
    rig.work(20000000);
    CHECK(rig.onRing()==2);
    b.quit();
    rig.ticks(3);
    CHECK(!rig.ring_failures && rig.onRing()==2);
    rig.work(400000000);
    CHECK(rig.ran==Tags{5} && rig.onRing()==1);
    rig.ticks(2);
    CHECK(rig.ring_failures==1);
    a.submit(aq.handle,{{a.ib(6)}});
    CHECK(rig.onRing()==1);
    rig.recover(false);
    rig.run();
    CHECK((rig.ran==Tags{5,6}) && a.slot(aq.fault_slot)==2 && !rig.onRing());
}

/* The GPU is lost while the kernel waits for a write that is no longer its surface's newest. */
static void lostWriters()
{
    Rig rig;
    Client a(rig,"a"),b(rig,"b");
    Rig::surface(1,Page,{&a.task,&b.task});
    const auto in_a=a.import(1),in_b=b.import(1);
    a.submit(a.queue().handle,{{a.ib(1)},{{in_a.handle,GpuSurfaceWrite,0}}});
    std::atomic<IOReturn> status=kIOReturnBusy;
    uint32_t &waiting=a.c->first->queue->waiting;
    std::thread cpu([&] {GpuRun run{};status=rig.device.waitSurface(Rig::surfaces()[1].get(),UINT64_MAX,&run);});
    while(!HostWaiting(&waiting))std::this_thread::yield();
    CHECK(!HostLastExact());
    b.submit(b.queue().handle,{{b.ib(2)},{{in_b.handle,GpuSurfaceWrite,0}}});
    uint32_t replayed=0;
    rig.device.halt(true);
    rig.device.rewind(false,&replayed);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));   /* nothing runs: it no longer looks for itself */
    rig.device.lose();
    for(int i=0;i<100 && status==kIOReturnBusy;++i)std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(status==kIOReturnAborted);
    GpuWakeup(&waiting);
    cpu.join();
}

/* No GPU any more, and nobody's wait for an event depends on it: neither on the jobs on the rings nor on those that wait themselves. */
static void lostEvents()
{
    Rig rig;
    Client a(rig,"a"),b(rig,"b");
    IOSurfaceSharedEvent *const both=Rig::sharedEvent(1,{&a.task}),*const idle=Rig::sharedEvent(2,{&a.task},4),
        *const go=Rig::sharedEvent(3,{&a.task}),*const answer=Rig::sharedEvent(4,{&a.task,&b.task});
    const auto in_both=a.importEvent(1),in_go=a.importEvent(3),in_answer=a.importEvent(4),in_b=b.importEvent(4);
    a.importEvent(2);
    const auto q=a.queue();
    a.submit(q.handle,{{a.ib(1)},{},{},{{in_both.handle,1}}});
    a.submit(q.handle,{{a.ib(2)},{},{},{{in_both.handle,7}}});
    a.submit(a.queue().handle,{{a.ib(3)},{},{{in_go.handle,1}},{{in_answer.handle,3}}});
    Rig::surface(1,Page,{&b.task});
    const auto in_s=b.import(1);
    rig.squeeze();                                     /* takes the surface's pages back */
    b.submit(b.queue().handle,{{b.ib(4)},{{in_s.handle,GpuSurfaceWrite,0}},{{in_b.handle,3}}});
    rig.settle();
    const uint64_t wired=rig.device.wiredBytes();
    rig.device.halt(true);
    rig.device.lose();
    CHECK(!both->completedValue() && !answer->completedValue());   /* not with what the caller holds */
    rig.settle();
    CHECK(both->completedValue()==7 && answer->completedValue()==3 && idle->completedValue()==4 && !go->completedValue());
    GpuRun run{};
    CHECK(rig.device.wiredBytes()==wired);
    CHECK(!rig.device.waitSurface(Rig::surfaces()[1].get(),UINT64_MAX,&run));
    go->signal(1);
    rig.restart();                                     /* or the jobs would keep the events beyond the test */
    rig.device.halt(false);
    rig.device.retired();
    rig.run();
}
/* It does not start again after a recovery took the jobs back: the blamed one is done, and nobody was told. */
static void lostAfterRewind()
{
    Rig rig;
    Client bad(rig,"bad"),good(rig,"good");
    IOSurfaceSharedEvent *const of_bad=Rig::sharedEvent(1,{&bad.task}),*const of_good=Rig::sharedEvent(2,{&good.task}),
        *const of_surface=Rig::sharedEvent(3,{});
    Rig::surface(1,Page,{&good.task});
    bad.submit(bad.queue().handle,{{bad.ib(1)},{},{},{{bad.importEvent(1).handle,5}}});
    good.submit(good.queue().handle,{{good.ib(2)},{{good.import(1).handle,GpuSurfaceWrite,0}},{},{{good.importEvent(2).handle,6}}});
    rig.hang_at=1;
    rig.run();
    /* IOSurface's own request to signal once the surface is written; its thread may end before. */
    struct {uint64_t operation=0,value=9;IOSurfaceSharedEvent *event;IOReturn result=kIOReturnSuccess;} request{.event=of_surface};
    const auto ask=[&] {Rig::surfaces()[1]->current->call(9,reinterpret_cast<uintptr_t>(&request));return request.result;};
    HostAbort(std::this_thread::get_id());
    CHECK(ask()==kIOReturnTimeout && !of_surface->completedValue());
    uint32_t replayed=0;
    rig.device.halt(true);
    rig.wipe();
    CHECK(rig.device.rewind(true,&replayed)==1 && replayed==1);
    rig.device.lose();
    rig.settle();
    CHECK(of_bad->completedValue()==5 && of_good->completedValue()==6);
    CHECK(ask()==kIOReturnAborted && of_surface->completedValue()==9);
    rig.hang_at=0;
    rig.restart();
    rig.device.halt(false);
    rig.device.retired();
    rig.run();
}

/* What was unmapped while the GPU slept is not reached after it woke. */
static void asleep()
{
    Rig rig;
    Client a(rig);
    const auto q=a.queue();
    const GpuBoCreated b=a.bo();
    const uint64_t physical=rig.reach(b.iova);
    rig.asleep=true;
    CHECK(!rig.device.closeHandle(a.c,b.handle));
    rig.settle();
    a.submit(q.handle,{{a.ib(1)}});
    CHECK(rig.asleep && !rig.onRing());                /* the caller does not wait for the GPU to wake */
    rig.settle();
    CHECK(!rig.asleep && rig.reach(b.iova)!=physical && !rig.space.dead());
    rig.run();
    CHECK(rig.ran==Tags{1} && !rig.holders);
    /* While the GPU cannot be had, jobs wait for it. */
    rig.down=true;
    a.submit(q.handle,{{a.ib(2)}});
    CHECK(!rig.step());
    rig.down=false;
    rig.interrupt();
    rig.run();
    CHECK((rig.ran==Tags{1,2}));
    /* It slept, and begins with empty rings. */
    rig.restart();
    a.submit(q.handle,{{a.ib(3)}});
    rig.run();
    CHECK((rig.ran==Tags{1,2,3}));
}

/* A recovery begins while the job that hung still runs: what it reaches stays until the GPU stopped, and no longer. */
static void recovering()
{
    Rig rig;
    Client a(rig),b(rig,"b");
    const GpuBoCreated bo=a.bo();
    const uint64_t physical=rig.reach(bo.iova);
    bool stopped=false;
    rig.recovering=[&] {stopped=ram.at(physical) && rig.reach(bo.iova)==physical;};
    CHECK(!rig.device.closeHandle(a.c,bo.handle));
    rig.settle();
    CHECK(stopped && !ram.at(physical) && !rig.reach(bo.iova));
    b.submit(b.queue().handle,{{b.ib(1)}});
    CHECK(rig.reach(bo.iova)!=physical);
    rig.run();
    CHECK(rig.ran==Tags{1});
}

static void refusals()
{
    Rig rig;
    const size_t ranges=rig.space.rangeCount();
    Client a(rig),b(rig);
    Rig::surface(1,Page,{&a.task});
    const auto q=a.queue();
    const auto e=a.event();
    const auto s=a.import(1);
    const GpuIb ib=a.ib(1),theirs=b.ib(2);
    const GpuBoCreated bo=a.bo(Page);
    uint64_t value=0;
    const auto refused=[&](uint64_t queue,const Client::Job &job) {return a.submit(queue,job,&value)==kIOReturnBadArgument;};
    CHECK(refused(e.handle,{{ib}}) && refused(q.handle+1,{{ib}}) && refused(0,{{ib}}));
    CHECK(refused(q.handle,{{{ib.iova,0,0}}}) && refused(q.handle,{{{ib.iova+2,1,0}}}) && refused(q.handle,{{{ib.iova,16,2}}}));
    CHECK(refused(q.handle,{{{ib.iova,Page/4+1,0}}}) && refused(q.handle,{{{ib.iova+(UINT64_C(1)<<33),1,0}}}));
    CHECK(refused(q.handle,{{theirs}}));               /* another program's commands */
    CHECK(refused(q.handle,{{},{{s.handle,0,0}}}) && refused(q.handle,{{},{{s.handle,4,0}}}) && refused(q.handle,{{},{{bo.handle,1,0}}}));
    CHECK(refused(q.handle,{{},{},{{bo.handle,1}}}) && refused(q.handle,{{},{},{},{{q.handle,1}}}));
    CHECK(rig.device.submit(a.c,"short",5,&value)==kIOReturnBadArgument);
    const GpuSubmit lies={q.handle,1,0,0,0};
    CHECK(rig.device.submit(a.c,&lies,sizeof lies,&value)==kIOReturnBadArgument);
    CHECK(a.submit(q.handle,{{ib}})==1);               /* none of them took a place in the queue */

    GpuBoCreated out{};
    const auto invalid=[&](GpuBoCreate request) {return a.create(&out,request)==kIOReturnBadArgument && !out.handle && !out.iova;};
    CHECK(invalid({0,0,GpuBoNew,0}) && invalid({1,Page,GpuBoNew,0}) && invalid({0,Page,GpuBoNew,32}) && invalid({0,Page,3,0}));
    CHECK(invalid({0,GpuMemoryMaxBytes+1,GpuBoNew,GpuBoUnbacked}) && invalid({1,Page,GpuBoSurface,0}) && invalid({1,0,GpuBoSurface,GpuBoGpuReadOnly}));
    CHECK(invalid({0x100001,Page,GpuBoPages,0}) && invalid({0x100000,100,GpuBoPages,0}) && invalid({0x100000,Page,GpuBoPages,GpuBoCached}));
    CHECK(a.create(&out,{0x900000,Page,GpuBoPages,0}) && !out.handle);
    uint32_t before;
    CHECK(rig.device.setBoState(a.c,{bo.handle,3,0},&before)==kIOReturnBadArgument);
    CHECK(rig.device.setBoState(a.c,{s.handle,GpuBoKeep,0},&before)==kIOReturnBadArgument);
    CHECK(rig.device.signal(a.c,{q.handle,5})==kIOReturnBadArgument && rig.device.signal(b.c,{e.handle+(UINT64_C(7)<<32),5})==kIOReturnBadArgument);
    CHECK(a.wait({},0)==kIOReturnBadArgument && a.wait({{bo.handle,1}},0)==kIOReturnBadArgument && a.wait({{e.handle,0}},0,2)==kIOReturnBadArgument);
    rig.run();
    CHECK(rig.ran==Tags{1} && rig.faults.empty() && rig.space.rangeCount()==ranges+4);
}

static void clocks()
{
    Rig rig;
    rig.device.setClock(19200,5000000);                /* a millisecond of the counter */
    Client a(rig);
    CHECK(a.page->clock_zero==4000000);
    rig.device.setClock(38400,5000000);                /* the counter was seeded again */
    Client b(rig);
    CHECK(a.page->clock_zero==3000000 && b.page->clock_zero==3000000);

    /* The two run at different rates: a job a minute later is as well placed as one right away. */
    rig.cp_ahead=UINT64_C(192000000);
    const uint64_t at=now();
    rig.device.setClock(rig.counter(at),at);
    for(const uint64_t later:{UINT64_C(0),UINT64_C(60000000000)}) {
        const int64_t off=int64_t(a.page->clock_zero+GpuTicksToNs(rig.counter(at+later))-at-later);
        CHECK(off<1000000 && off>-1000000);
    }
}

int main()
{
    std::setvbuf(stdout,nullptr,_IONBF,0);
    memory();closing();imports();budget();idleOrder();youngerThanAWait();purgeable();purgeRace();closedInTheSweep();surfaces();surfacePages();
    besideALargeSurface();idleSurfaces();renderServerFirst();
    order();surfaceOrder();promises();governor();limits();fairness();desktop();awaited();across();zeros();cpuLocks();surfacePurge();
    waiting();polledFence();sharedEvents();sharedEventWaits();sharedEventRefused();sharedEventRace();sharedEventAbandoned();dying();
    recoveryOfQueues();skippedWriter();recoveryLimits();recovery();recoveryOfBoth();endless();lostWriters();lostEvents();lostAfterRewind();asleep();recovering();refusals();clocks();
    HostShutdown();
    if(!failures)std::puts("gpu device: ok");
    return failures!=0;
}
