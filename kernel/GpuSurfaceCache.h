/* SPDX-License-Identifier: MIT */
#ifndef GPU_SURFACE_CACHE_H
#define GPU_SURFACE_CACHE_H
#include "GpuDevice.h"
class OSObject;

/* The CPU's lock of an IOSurface waits for the GPU's writes, and shared events bridge IOSurfaceSharedEvent to GpuTimeline.
 * Fills services' surface_watch/written/done and event/event_value/event_signal/event_notify/event_done.
 * accelerator: the IOService (OSObject) the caches and event notifications are for. */
bool GpuSurfaceCachesStart(GpuDevice *,OSObject *accelerator,GpuServices *services);
#endif
