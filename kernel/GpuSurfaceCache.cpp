/* SPDX-License-Identifier: MIT */
#include "GpuSurfaceCache.h"
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <libkern/c++/OSObject.h>
#ifndef GPU_HOST_TEST
#include <sys/kernel_types.h>
#endif

/* IOSurface.kext's exported members, called with the object first. A surface's current device cache is the one whose device wrote it last.
 * A CPU lock of the surface makes it nobody's and calls the cache's control function (IOSurface::synchronize_device_caches). */
class IOSurfaceDeviceCache;
class IOSurfaceSharedEvent;
class IOSurfaceSharedEventListener;
using DeviceCacheControl=void (*)(void *accelerator,IOSurfaceDeviceCache *,unsigned operation,unsigned long long,unsigned long long);
/* As the name of IOSurfaceSharedEvent::notifyListener below has it: PFvS3_PS_yyE. */
using EventNotify=void (*)(OSObject *target,IOSurfaceSharedEvent *,unsigned long long value,unsigned long long options);
#ifndef GPU_HOST_TEST
static_assert(__builtin_ptrauth_type_discriminator(DeviceCacheControl)==0xf8d7,"IOSurfaceDeviceCache::wait authenticates the pointer with it");
static_assert(__builtin_ptrauth_type_discriminator(EventNotify)==0xe90c,"IOSurfaceSharedEvent's listener authenticates the pointer with it");
#endif
/* wait(), accelRelease(), unpurge(), setPurgeable() with the memory's new state, signalEventOperation(): called without the surface's lock,
 * which the last release of a cache takes. free() and purge(), 4 and 5, come with it held. */
enum : unsigned {CacheWait=2,CacheRelease=3,CacheUnpurge=6,CacheSetPurgeable=7,CacheSignal=9};
struct CacheSignalRequest {uint64_t operation,value;IOSurfaceSharedEvent *event;IOReturn result;};
/* Retained, and in the surface's list of caches: IOSurface::setPurgeable takes for granted that the current one is, and releases one that is not
 * under the lock its release takes. withSurfaceBufferOnAccelerator() makes a cache without listing it. */
IOSurfaceDeviceCache *cacheOf(OSObject *surface,void *accelerator,unsigned buffer,unsigned plane) __asm("__ZN9IOSurface25deviceCacheForAcceleratorEPvjj");
void cacheSetControl(IOSurfaceDeviceCache *,void *context,DeviceCacheControl) __asm("__ZN20IOSurfaceDeviceCache14setControlFuncEPvPFvS0_PS_jyyE");
int cacheSetCurrent(IOSurfaceDeviceCache *) __asm("__ZN20IOSurfaceDeviceCache10setCurrentEv");
void cacheMemoryValid(IOSurfaceDeviceCache *,bool flush) __asm("__ZN20IOSurfaceDeviceCache20processorDataUpdatedEb");
IOSurfaceSharedEvent *ioSharedEventRetainFromTask(task_t,uint32_t port) __asm("__ZN20IOSurfaceSharedEvent14retainFromTaskEP4taskj");
unsigned long long ioSharedEventValue(const IOSurfaceSharedEvent *) __asm("__ZNK20IOSurfaceSharedEvent17getCompletedValueEv");
void eventSignal(IOSurfaceSharedEvent *,unsigned long long value) __asm("__ZN20IOSurfaceSharedEvent15signalCompletedEy");
IOSurfaceSharedEventListener *ioSharedEventListener(thread_call_priority_t) __asm("__ZN28IOSurfaceSharedEventListener8listenerE22thread_call_priority_t");
IOReturn ioSharedEventNotify(IOSurfaceSharedEvent *,IOSurfaceSharedEventListener *,unsigned long long value,unsigned long long options,
    OSObject *target,EventNotify) __asm("__ZN20IOSurfaceSharedEvent14notifyListenerEP28IOSurfaceSharedEventListeneryyP8OSObjectPFvS3_PS_yyE");

namespace {
GpuDevice *gDevice;
OSObject *gAccelerator;
IOSurfaceSharedEventListener *gEventListener;

void control(void *,IOSurfaceDeviceCache *cache,unsigned operation,unsigned long long argument,unsigned long long)
{
    GpuRun run{};
    if(operation==CacheWait)gDevice->waitSurface(cache,UINT64_MAX,&run);
    else if(operation==CacheRelease)reinterpret_cast<OSObject *>(cache)->release();
    else if(operation==CacheUnpurge || (operation==CacheSetPurgeable && argument!=kIOMemoryPurgeableKeepCurrent))
        gDevice->surfacePurgeable(cache,operation==CacheSetPurgeable && argument!=kIOMemoryPurgeableNonVolatile);
    else if(operation==CacheSignal) {
        auto *signal=reinterpret_cast<CacheSignalRequest *>(argument);
        signal->result=gDevice->waitSurface(cache,UINT64_MAX,&run);
        if(!signal->result)eventSignal(signal->event,signal->value);
    }
}
void *watch(void *surface)
{
    IOSurfaceDeviceCache *cache=cacheOf(static_cast<OSObject *>(surface),gAccelerator,1,0);   /* buffer 0 is the CPU's */
    if(cache)cacheSetControl(cache,gDevice,control);
    return cache;
}
void written(void *watch)
{
    auto *cache=static_cast<IOSurfaceDeviceCache *>(watch);
    cacheSetCurrent(cache);
    cacheMemoryValid(cache,false);                     /* the GPU writes the surface's own pages: purging them loses the picture */
}
void done(void *surface,void *watch)
{
    if(watch)static_cast<OSObject *>(watch)->release();
    static_cast<OSObject *>(surface)->release();
}
void eventSignaled(OSObject *,IOSurfaceSharedEvent *event,unsigned long long value,unsigned long long)
{
    gDevice->eventSignaled(event,value);
}
void *eventLookUp(void *task,uint32_t port,uint64_t *value)
{
    IOSurfaceSharedEvent *event=ioSharedEventRetainFromTask(static_cast<task_t>(task),port);
    if(!event)return nullptr;
    *value=ioSharedEventValue(event);
    return event;
}
uint64_t eventValue(const void *event) {return ioSharedEventValue(static_cast<const IOSurfaceSharedEvent *>(event));}
void eventSignalService(void *event,uint64_t value) {eventSignal(static_cast<IOSurfaceSharedEvent *>(event),value);}
IOReturn eventNotify(void *event,uint64_t value)
{
    return ioSharedEventNotify(static_cast<IOSurfaceSharedEvent *>(event),gEventListener,value,0,gAccelerator,eventSignaled);
}
void eventDone(void *event) {static_cast<OSObject *>(event)->release();}
}

bool GpuSurfaceCachesStart(GpuDevice *device,OSObject *accelerator,GpuServices *services)
{
    if(!gEventListener && !(gEventListener=ioSharedEventListener(THREAD_CALL_PRIORITY_KERNEL_HIGH)))return false;
    gDevice=device;gAccelerator=accelerator;
    services->surface_watch=watch;services->surface_written=written;services->surface_done=done;
    services->event=eventLookUp;services->event_value=eventValue;services->event_signal=eventSignalService;
    services->event_notify=eventNotify;services->event_done=eventDone;
    return true;
}
