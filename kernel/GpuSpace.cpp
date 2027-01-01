/* SPDX-License-Identifier: MIT */
#include "GpuSpace.h"
#include <IOKit/IOLib.h>
#include <string.h>

/* Keep page-table lookup metadata in the shareable data heap, as GpuMemory.cpp does: the private heap can run out. */
#ifndef GPU_HOST_TEST
#define NEW_TABLE_DATA(type,count) IONewDataShareable(type,count)
#define DELETE_TABLE_DATA(p,type,count) IODeleteDataShareable(p,type,count)
#else
#define NEW_TABLE_DATA(type,count) IONewData(type,count)
#define DELETE_TABLE_DATA(p,type,count) IODeleteData(p,type,count)
#endif

namespace {
enum : uint64_t {PoolAlign=0x10000,Line=UINT64_C(1)<<32};
constexpr uint64_t alignUp(uint64_t v,uint64_t a) {return (v+a-1)&~(a-1);}
/* From iova to end, or to where the next table of the last level begins: it has 512 entries. A large surface has a hundred such pieces, and
 * lock_, which every submission takes, is let go of after each. */
constexpr uint64_t pieceOf(uint64_t iova,uint64_t end) {const uint64_t next=alignUp(iova+1,512*GpuPageSize);return (next<end?next:end)-iova;}

struct RunCursor {const GpuSpan *span;uint64_t from=0;};   /* the object's part at from, which is in the span or a later one */
int nextRun(void *cookie,uint64_t offset,uint64_t *physical,uint64_t *bytes)
{
    auto *c=static_cast<RunCursor *>(cookie);
    offset+=c->from;
    while(c->span->offset+c->span->bytes<=offset)++c->span;
    const uint64_t into=offset-c->span->offset;
    *physical=c->span->physical+into;*bytes=c->span->bytes-into;
    return 0;
}
RunCursor runsAt(const GpuMemory &memory,uint64_t from)
{
    const GpuSpan *spans=memory.spans();
    size_t low=0,high=memory.spanCount();
    while(high-low>1) {
        const size_t mid=low+(high-low)/2;
        (spans[mid].offset<=from?low:high)=mid;
    }
    return {spans+low,from};
}
constexpr ArmSmmu4KPagedAttrs attrsOf(GpuAccess access)
{
    return {access.permissions,access.cached?1u:0u,access.cached?3u:2u};   /* inner or outer shareable */
}
int samePage(void *physical,uint64_t,uint64_t *run,uint64_t *bytes) {*run=*static_cast<uint64_t *>(physical);*bytes=GpuPageSize;return 0;}
struct RunsFrom {const ArmSmmu4KPagedRuns &runs;uint64_t from;};
int laterRun(void *cookie,uint64_t offset,uint64_t *physical,uint64_t *bytes)
{
    const auto *r=static_cast<const RunsFrom *>(cookie);
    return r->runs.run(r->runs.cookie,r->from+offset,physical,bytes);
}
}

/* ---- table pages */

volatile uint64_t *GpuSpace::tableCpu(void *cookie,uint64_t physical)
{
    if(physical%GpuPageSize)return nullptr;
    const auto *s=static_cast<const GpuSpace *>(cookie);
    for(uint32_t id=s->buckets_[tableBucket(physical)];id!=NoPage;) {
        const Chunk &c=s->chunks_[id>>16];
        const TablePage &p=c.pages[id&0xffffu];
        if(p.physical==physical)return reinterpret_cast<volatile uint64_t *>(c.cpu+p.offset);
        id=p.next;
    }
    return nullptr;
}
int GpuSpace::tableAllocate(void *cookie,uint64_t *physical,volatile uint64_t **cpu)
{
    auto *s=static_cast<GpuSpace *>(cookie);
    if(!s->free_pages_)return 1;
    *physical=s->free_head_;*cpu=tableCpu(cookie,s->free_head_);
    s->free_head_=(*cpu)[0];
    __atomic_store_n(&s->free_pages_,s->free_pages_-1,__ATOMIC_RELAXED);
    return 0;
}
void GpuSpace::tableRelease(void *cookie,uint64_t physical,volatile uint64_t *cpu)
{
    auto *s=static_cast<GpuSpace *>(cookie);
    if(!cpu)cpu=tableCpu(cookie,physical);
    cpu[0]=s->free_head_;
    s->free_head_=physical;
    __atomic_store_n(&s->free_pages_,s->free_pages_+1,__ATOMIC_RELAXED);
}
/* The walker snoops the CPU's caches (the SMMU is dma-coherent; the bring-up's V4 checks it): order is all a table write needs. */
int GpuSpace::tablePublish(void *,volatile uint64_t *,size_t)
{
#ifdef __aarch64__
    __asm__ volatile("dsb ishst" ::: "memory");
#else
    __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
    return 0;
}
IOReturn GpuSpace::addChunk(size_t bytes)
{
    if(chunk_count_==MaxChunks)return kIOReturnNoResources;
    const size_t chunk_idx=chunk_count_;
    Chunk &c=chunks_[chunk_idx];                       /* only growers get here, under grow_ */
    const IOReturn status=c.memory.allocate(bytes,config_.output_bits,false);
    if(status)return status;
    const size_t page_count=bytes/GpuPageSize;
    TablePage *const pages=NEW_TABLE_DATA(TablePage,page_count);
    if(!pages) {c.memory.release();return kIOReturnNoMemory;}
    unsigned char *const cpu=static_cast<unsigned char *>(c.memory.mapping());
    const GpuSpan *raw=c.memory.spans();
    uint64_t local_head=0;
    volatile uint64_t *local_tail=nullptr;
    size_t p=0;
    for(size_t i=0;i<c.memory.spanCount();++i) {
        for(size_t off=0;off<raw[i].bytes;off+=GpuPageSize) {
            const uint64_t phys=raw[i].physical+off;
            pages[p++]={phys,uint32_t(raw[i].offset+off),NoPage};
            auto *const page=reinterpret_cast<volatile uint64_t *>(cpu+raw[i].offset+off);
            *page=local_head;
            if(!local_tail)local_tail=page;
            local_head=phys;
        }
    }
    c.cpu=cpu;c.pages=pages;
    GpuHeld held(lock_);
    for(size_t i=0;i<page_count;++i) {
        uint32_t &head=buckets_[tableBucket(pages[i].physical)];
        pages[i].next=head;
        head=(uint32_t(chunk_idx)<<16)|uint32_t(i);
    }
    *local_tail=free_head_;
    free_head_=local_head;
    __atomic_store_n(&free_pages_,free_pages_+page_count,__ATOMIC_RELAXED);
    ++chunk_count_;
    return kIOReturnSuccess;
}
/* Outside lock_, which every submission takes. Non-contiguous chunks avoid multi-megabyte contiguous requests. */
IOReturn GpuSpace::grow(size_t pages)
{
    GpuHeld held(grow_);
    while(__atomic_load_n(&free_pages_,__ATOMIC_RELAXED)<pages) {
        IOReturn status=kIOReturnNoMemory;
        const size_t start=chunk_count_?size_t(256)<<10:size_t(128)<<10;
        for(size_t bytes=start;status && bytes>=size_t(64)<<10;bytes/=2) {
            status=addChunk(bytes);
            if(status==kIOReturnNoResources)break;
        }
        if(status)return status;
    }
    return kIOReturnSuccess;
}

/* ---- bring-up */

IOReturn GpuSpace::prepare(const GpuSpaceConfig &config,uint64_t *root)
{
    if(chunks_)return kIOReturnBusy;
    if(!lock_.init() || !grow_.init() || !(chunks_=new Chunk[MaxChunks]{}))return kIOReturnNoMemory;
    if(!(buckets_=NEW_TABLE_DATA(uint32_t,TableBuckets))) {delete[] chunks_;chunks_=nullptr;return kIOReturnNoMemory;}
    for(size_t i=0;i<TableBuckets;++i)buckets_[i]=NoPage;
    config_=config;hint_=config.pool_start;
    IOReturn status=grow(1);
    if(status) {
        DELETE_TABLE_DATA(buckets_,uint32_t,TableBuckets);buckets_=nullptr;
        delete[] chunks_;chunks_=nullptr;
        return status;
    }
    const ArmSmmu4KPagedConfig kit={config.input_bits,config.output_bits,0,config.bytes};
    const ArmSmmu4KPagedPages pages={this,tableAllocate,tableRelease,tableCpu,tablePublish,nullptr};
    if(ArmSmmu4KPagedInit(&space_,&kit,&pages))return kIOReturnBadArgument;
    *root=space_.root_physical;
    return kIOReturnSuccess;
}
IOReturn GpuSpace::attach(const GpuWalker &walker)
{
    if(!space_.prepared || attached_ || walker.root!=space_.root_physical)return kIOReturnBadArgument;
    walker_=walker;attached_=true;
    return kIOReturnSuccess;
}

/* ---- addresses */

/* The first range that ends past iova. */
size_t GpuSpace::after(uint64_t iova) const
{
    size_t low=0,high=count_;
    while(low<high) {
        const size_t mid=low+(high-low)/2;
        if(ranges_[mid]->iova+ranges_[mid]->bytes<=iova)low=mid+1;else high=mid;
    }
    return low;
}
IOReturn GpuSpace::insert(GpuRange *range,size_t at)
{
    if(count_==capacity_) {
        const size_t capacity=capacity_?2*capacity_:1024;
        GpuRange **wider=IONew(GpuRange *,capacity);
        if(!wider)return kIOReturnNoMemory;
        if(count_)memcpy(wider,ranges_,count_*sizeof *ranges_);
        if(ranges_)IODelete(ranges_,GpuRange *,capacity_);
        ranges_=wider;capacity_=capacity;
    }
    memmove(ranges_+at+1,ranges_+at,(count_-at)*sizeof *ranges_);
    ranges_[at]=range;++count_;
    return kIOReturnSuccess;
}
IOReturn GpuSpace::reserve(GpuRange *range,uint64_t bytes,uint64_t kept)
{
    if(range->bytes || !bytes || bytes%GpuPageSize || bytes>GpuMemoryMaxBytes)return kIOReturnBadArgument;
    GpuHeld held(lock_);
    if(taken_+bytes+kept>config_.pool_end-config_.pool_start)return kIOReturnNoResources;
    uint64_t iova=hint_;
    size_t at=after(iova);
    for(;;) {
        if((iova^(iova+bytes-1))>=Line) {iova=alignUp(iova+1,Line);at=after(iova);}
        if(iova>=config_.pool_end || bytes>config_.pool_end-iova)return kIOReturnNoResources;
        if(at==count_ || ranges_[at]->iova>=iova+bytes)break;
        const uint64_t end=alignUp(ranges_[at]->iova+ranges_[at]->bytes,PoolAlign);
        if(end>iova)iova=end;
        ++at;
    }
    const IOReturn status=insert(range,at);
    if(status)return status;
    range->iova=iova;range->bytes=bytes;taken_+=bytes;
    if(iova==hint_)hint_=alignUp(iova+bytes,PoolAlign);
    return kIOReturnSuccess;
}
IOReturn GpuSpace::reserveAt(GpuRange *range,uint64_t iova,uint64_t bytes)
{
    if(range->bytes || !bytes || (iova|bytes)%GpuPageSize || bytes>config_.bytes || iova>config_.bytes-bytes)
        return kIOReturnBadArgument;
    GpuHeld held(lock_);
    const size_t at=after(iova);
    if(at<count_ && ranges_[at]->iova<iova+bytes)return kIOReturnBusy;
    const IOReturn status=insert(range,at);
    if(!status) {range->iova=iova;range->bytes=bytes;taken_+=bytes;}
    return status;
}
void GpuSpace::release(GpuRange *range)
{
    if(!range->bytes)return;
    unmap(range);
    GpuHeld held(lock_);
    const size_t at=after(range->iova);
    memmove(ranges_+at,ranges_+at+1,(count_-at-1)*sizeof *ranges_);
    --count_;taken_-=range->bytes;
    if(range->iova>=config_.pool_start && range->iova<hint_)hint_=range->iova&~(PoolAlign-1);
    *range=GpuRange{};
}

/* ---- the tables */

/* The tables or the TLB are in an unknown state: the streams fault from now on, so no page is reached any more. */
void GpuSpace::fail()
{
    dead_=true;
    walker_.fault(walker_.context);
}
IOReturn GpuSpace::map(GpuRange *range,const GpuMemory &memory,GpuAccess access)
{
    if(!memory.wired() || memory.bytes()!=range->bytes)return kIOReturnBadArgument;
    if(memory.readOnly())access.permissions&=~unsigned(ArmSmmu4KWrite);
    RunCursor cursor={memory.spans()};
    return mapRuns(range,{&cursor,nextRun},access);
}
IOReturn GpuSpace::fill(GpuRange *range,const GpuMemory &page,GpuAccess access)
{
    if(!page.wired() || page.bytes()!=GpuPageSize)return kIOReturnBadArgument;
    uint64_t physical=page.spans()[0].physical;
    return mapRuns(range,{&physical,samePage},access);
}
/* done: how much got its pages, before a failure too. */
IOReturn GpuSpace::put(uint64_t iova,uint64_t bytes,const ArmSmmu4KPagedRuns &runs,const ArmSmmu4KPagedAttrs &attrs,uint64_t *done)
{
    for(*done=0;*done<bytes;) {
        const uint64_t at=iova+*done,piece=pieceOf(at,iova+bytes);
        RunsFrom from={runs,*done};
        const ArmSmmu4KPagedRuns rest={&from,laterRun};
        size_t need;
        {
            GpuHeld held(lock_);
            if(!attached_ || dead_)return kIOReturnNotReady;
            need=free_pages_;
            ArmSmmu4KPagedPlan plan;
            const ArmSmmu4KStatus status=ArmSmmu4KPagedMapFromPool(&space_,&need,at,piece,&rest,&attrs,&plan);
            if(!status) {*done+=piece;continue;}
            if(status!=ArmSmmu4KCapacity) {fail();return kIOReturnIOError;}
            if(need<=free_pages_)return kIOReturnNoMemory;
        }
        const IOReturn status=grow(need);              /* the refused try read no run */
        if(status)return status;
    }
    return kIOReturnSuccess;
}
IOReturn GpuSpace::mapRuns(GpuRange *range,const ArmSmmu4KPagedRuns &runs,GpuAccess access)
{
    if(!range->bytes || range->mapped)return kIOReturnBadArgument;
    range->attrs=attrsOf(access);
    uint64_t done;
    const IOReturn status=put(range->iova,range->bytes,runs,range->attrs,&done);
    if(status) {
        const GpuBindRange some={0,0,uint32_t(done/GpuPageSize)};
        if(done)cut(range,&some,1);
        return status;
    }
    GpuHeld held(lock_);
    range->mapped=true;
    return kIOReturnSuccess;
}
/* The page that every hollow range has comes with the first of them. */
IOReturn GpuSpace::hollow(GpuRange *range)
{
    {
        GpuHeld held(grow_);
        if(!attached_)return kIOReturnNotReady;
        if(!nothing_.wired()) {
            IOReturn status=nothing_.allocate(GpuPageSize,config_.output_bits,true);
            if(status)return status;
            status=walker_.discard?walker_.discard(walker_.context,nothing_.spans()[0].physical):kIOReturnUnsupported;
            if(status && status!=kIOReturnUnsupported) {nothing_.release();return status;}
            /* Without the SMMU's help the writes are lost to a fault each. */
            nothing_access_={ArmSmmu4KRead|(status?0u:unsigned(ArmSmmu4KWrite)),true};
        }
    }
    const IOReturn status=fill(range,nothing_,nothing_access_);
    range->hollow=!status;
    return status;
}
IOReturn GpuSpace::rebind(GpuRange *range,const GpuBindRange *pieces,unsigned count,const GpuMemory *memory,GpuAccess access)
{
    if(!range->hollow || (memory && !memory->wired()))return kIOReturnBadArgument;
    const ArmSmmu4KPagedAttrs attrs=attrsOf(memory?access:nothing_access_);
    uint64_t nothing=nothing_.spans()[0].physical;
    cut(range,pieces,count);                           /* which leaves the tables */
    for(unsigned i=0;i<count;++i) {
        RunCursor cursor=memory?runsAt(*memory,pieces[i].memory_page*uint64_t(GpuPageSize)):RunCursor{};
        const ArmSmmu4KPagedRuns runs=memory?ArmSmmu4KPagedRuns{&cursor,nextRun}:ArmSmmu4KPagedRuns{&nothing,samePage};
        uint64_t done;
        const IOReturn status=put(range->iova+pieces[i].page*uint64_t(GpuPageSize),pieces[i].pages*uint64_t(GpuPageSize),runs,attrs,&done);
        if(status)return status;
    }
    return kIOReturnSuccess;
}
/* Under lock_. False: left to settle(). */
bool GpuSpace::flush(uint64_t iova,uint64_t bytes)
{
    const IOReturn status=walker_.flush(walker_.context,iova,bytes);
    if(status==kIOReturnNotReady) {stale_=true;return false;}
    if(status)fail();
    return true;
}
void GpuSpace::unmap(GpuRange *range)
{
    if(!range->mapped)return;
    {
        GpuHeld held(lock_);
        range->mapped=false;
    }
    const GpuBindRange all={0,0,uint32_t(range->bytes/GpuPageSize)};
    cut(range,&all,1);
    range->hollow=false;
}
/* The pieces have no page, and the TLB knows none for them, when this returns. */
void GpuSpace::cut(const GpuRange *range,const GpuBindRange *pieces,unsigned count)
{
    for(unsigned i=0;i<count;++i) {
        uint64_t iova=range->iova+pieces[i].page*uint64_t(GpuPageSize);
        for(const uint64_t end=iova+pieces[i].pages*uint64_t(GpuPageSize);iova<end;) {
            const uint64_t piece=pieceOf(iova,end);
            GpuHeld held(lock_);
            if(dead_)return;
            ArmSmmu4KPagedPlan plan;
            if(ArmSmmu4KPagedUnmap(&space_,iova,piece,range->hollow?nullptr:&range->attrs,nullptr,0,&plan)) {fail();return;}
            iova+=piece;
        }
    }
    /* After the last of them: what the GPU walked to meanwhile goes, too. */
    const GpuBindRange &first=pieces[0],&last=pieces[count-1];
    const uint64_t iova=range->iova+first.page*uint64_t(GpuPageSize),bytes=(uint64_t(last.page)+last.pages-first.page)*GpuPageSize;
    bool flushed;
    do {
        GpuHeld held(lock_);
        flushed=dead_ || flush(iova,bytes);
    } while(!flushed && !walker_.still(walker_.context));
}
void GpuSpace::settle()
{
    GpuHeld held(lock_);
    if(!stale_ || dead_)return;
    stale_=false;
    if(walker_.settle(walker_.context))fail();
}

bool GpuSpace::readable(uint32_t owner,uint64_t iova,uint64_t bytes)
{
    GpuHeld held(lock_);
    const size_t at=after(iova);
    if(at==count_)return false;
    const GpuRange &r=*ranges_[at];
    return r.mapped && r.owner==owner && iova>=r.iova && bytes<=r.bytes && iova-r.iova<=r.bytes-bytes;
}
uint32_t GpuSpace::ownerAt(uint64_t iova)
{
    GpuHeld held(lock_);
    const size_t at=after(iova);
    return at<count_ && ranges_[at]->iova<=iova?ranges_[at]->owner:0;
}
