// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "Barriers.h"

NS_ASSUME_NONNULL_BEGIN

@interface AdrenoEvent : _MTLSharedEvent {
@public
    adreno::Event *_event;
}
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device;
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device handle:(nullable MTLSharedEventHandle *)handle;
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device port:(mach_port_t)port;
@end

// Orders the encoders of one queue. Work of an earlier command buffer is done with its memory before the next begins, so a fence only
// says something within a command buffer, which keeps what updated it there.
@interface AdrenoFence : _MTLFence
- (instancetype)initWithDevice:(AdrenoDevice *)device;
@end

NS_ASSUME_NONNULL_END
