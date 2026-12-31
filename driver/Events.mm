// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "Events.h"

@implementation AdrenoEvent {
    AdrenoDevice *__unsafe_unretained _device;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device {
    if (!(self = [super init])) return nil;
    _device = device;
    return (_event = adreno::openEvent(device->_gpu, self.eventPort)) ? self : nil;
}
- (instancetype)initWithDevice:(AdrenoDevice *)device handle:(MTLSharedEventHandle *)handle {
    if (!(self = [super initWithSharedEventHandle:handle])) return nil;
    _device = device;
    return (_event = adreno::openEvent(device->_gpu, self.eventPort)) ? self : nil;
}
- (instancetype)initWithDevice:(AdrenoDevice *)device port:(mach_port_t)port {
    if (!(self = [super initWithMachPort:port])) return nil;
    _device = device;
    return (_event = adreno::openEvent(device->_gpu, self.eventPort)) ? self : nil;
}

- (void)dealloc {
    if (_event) adreno::freeEvent(_device->_gpu, _event);
}

- (id<MTLDevice>)device { return _device; }
// The base class's reaches the GPU through the kernel's listener, on another thread. This call makes the waiting jobs ready itself.
- (void)setSignaledValue:(uint64_t)value { adreno::signal(_device->_gpu, _event, value); }
- (BOOL)supportsRollback { return NO; }                 // the kernel's timelines only go up
- (BOOL)enableBarrier { return NO; }
- (void)setEnableBarrier:(BOOL)enable {}

@end

@implementation AdrenoFence {
    AdrenoDevice *__unsafe_unretained _device;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device {
    if ((self = [super init])) _device = device;
    return self;
}
- (id<MTLDevice>)device { return _device; }

@end
