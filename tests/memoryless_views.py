#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Exercise the staged texture and resolve decisions with host allocation and descriptor stubs."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

def section(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


def decisions(src):
    texture = (src/'driver/Texture.mm').read_text()
    render = (src/'driver/RenderPass.mm').read_text()
    cpu = (src/'driver/Texture+Bytes.mm').read_text()
    transfers = (src/'driver/Transfers.mm').read_text()
    usage = section(texture, '- (VkImageUsageFlags)imageUsage {', '\n}')
    find = section(texture, '- (bool)findMemory {', '\n}')
    describe = section(texture, '- (bool)describe {', '\n}')
    shader = section(texture, '- (bool)describeShaderViews {', '\n}')
    resolve = section(render, 'void RenderPass::resolvePicked(', '    Hazards &hazards')
    assert 'if (!samples.depthTexture) return recording.failWithoutMemoryFor' in resolve
    assert 'if (!samples.stencilTexture) return recording.failWithoutMemoryFor' in resolve
    assert '[one.texture findMemory]' in render and 'attachmentViewOfLevel:attachment.level' in render
    assert '_parent = parent;' in texture and '_image = parent->_image;' in texture
    guard = section(cpu, '          toTexture:(bool)toTexture {', '    format::Info info').split('{', 1)[1]
    yield 'bool CPU() {' + guard.split('return logRefusal')[0] + 'return false;\n    return true;\n}'
    plain = section(transfers, 'bool isPlain(AdrenoTexture *texture) {', '\n}')
    yield 'bool blit() ' + plain.split('texture) ', 1)[1].replace('texture->_image', 'true').replace(
        'texture.storageMode', 'storageMode').replace('texture->_format == format::info(texture->_shape.pixelFormat).format', 'true') + '\n}'
    yield 'unsigned imageUsage() ' + usage.split('imageUsage ', 1)[1] + '\n}'
    private = section(find, '[AdrenoMemory allocate:', ']') + ']'
    assert 'options:MTLResourceStorageModePrivate tracked:true' in private
    yield 'bool findMemory() ' + find.split('findMemory ', 1)[1].replace(
        '[_parent findMemory]', '_parent->findMemory()').replace(private, 'allocate(&backing)').replace(
        '[_device takeMemoryless:_imageSize]', 'allocate(&lazy)').replace('[self bindAtOffset:0]', 'bind()') + '\n}'
    yield 'bool describe() {\n' + describe[describe.index('    if (self.storageMode'):].replace(
        '[self describeShaderViews]', 'describeShaderViews()') + '\n}'
    yield 'bool describeShaderViews() ' + shader.split('describeShaderViews ', 1)[1].split('    VkImageSubresourceRange')[0]
    yield section(shader, '    _shadersWrite = ', '    if (_shadersWrite)')
    yield '    ++requests; if (!slotAvailable) return false; _slot = 7; return true;\n}'
    yield 'uint32_t samplesOf(Texture *samples) {\n' + section(resolve, '        if (!samples ||', '    };').replace(
        'samples.storageMode', 'samples->storageMode').replace('[samples describeShaderViews]',
        'samples->describeShaderViews()').replace('recording.upkeep.retain(samples);', 'samples->retained = true;') + '}'


HARNESS = r'''
#include <cassert>
#include <cstdint>
#include <initializer_list>
using VkImageUsageFlags = unsigned;
using MTLTextureUsage = unsigned;
enum { VK_IMAGE_USAGE_TRANSFER_SRC_BIT=1, VK_IMAGE_USAGE_TRANSFER_DST_BIT=2, VK_IMAGE_USAGE_SAMPLED_BIT=4,
       VK_IMAGE_USAGE_STORAGE_BIT=8, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT=16, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT=32,
       VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT=64, VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT=128 };
enum { color=1, VK_IMAGE_ASPECT_DEPTH_BIT=2, VK_IMAGE_ASPECT_STENCIL_BIT=4, MTLStorageModeMemoryless=3,
       MTLTextureUsageRenderTarget=4, MTLTextureUsagePixelFormatView=16, writtenByShaders=2, VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT=1,
       VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT=2 };
struct AdrenoMemory {} empty, lazy, backing, heap;
struct Device { AdrenoMemory *noMemory = &empty; } _device;
void os_unfair_lock_lock(bool *lock) { assert(!*lock); *lock = true; }
void os_unfair_lock_unlock(bool *lock) { assert(*lock); *lock = false; }
struct Texture {
    unsigned _aspects, storageMode=MTLStorageModeMemoryless, _features=3, _slot=0, requests=0, allocations=0;
    struct { unsigned samples=1, usage=MTLTextureUsageRenderTarget | MTLTextureUsagePixelFormatView; } _shape;
    bool _codedRows=false, _shadersWrite=false, _lock=false, slotAvailable=true, retained=false, available=true, binds=true;
    AdrenoMemory *_memory=&empty;
    Texture *_parent=nullptr;
    Texture(unsigned aspect, unsigned samples) : _aspects(aspect) { _shape.samples=samples; }
    Texture view() { Texture v(_aspects,_shape.samples); v._shape=_shape; v._memory=_memory; v._parent=this; v.storageMode=storageMode; return v; }
    AdrenoMemory *allocate(AdrenoMemory *kind) { ++allocations; return available ? kind : nullptr; }
    bool bind() { return binds && describe(); }
    // STAGED
};
int main() {
    for (unsigned aspect : {1u, 2u, 4u, 6u}) for (unsigned count : {1u, 4u}) for (bool inHeap : {false, true}) {
        Texture root(aspect, count);
        if (inHeap) root._memory=&heap;
        bool resolve = aspect != color && count > 1;
        const unsigned flags = root.imageUsage();
        assert(bool(flags & VK_IMAGE_USAGE_SAMPLED_BIT) == resolve);
        assert(bool(flags & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) == !resolve);
        assert(flags & (aspect == color ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT));
        assert(!(flags & (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)));
        auto v=root.view(), child=v.view();
        assert(v.describe() && child.describe() && !v.requests && !child.requests);
        if (!inHeap) assert(!child.describeShaderViews() && !child.requests);
        assert(child.findMemory() && v.findMemory() && !root._lock);
        assert(root.allocations == !inHeap && root._memory == (inHeap ? &heap : resolve ? &backing : &lazy));
        assert(root._memory == v._memory && v._memory == child._memory && !root.requests);
        assert(!root.CPU() && !root.blit() && !child.CPU() && !child.blit());
        auto after=child.view();
        assert(after.describe() && !after.requests && !after._slot);
        auto samples=child.view();
        samples._shape.usage |= writtenByShaders; // usageOf expands an unspecified usage to include writes.
        assert(samples.describe() && bool(child.samplesOf(&samples)) == resolve);
        assert(samples.requests == resolve && samples.retained == resolve && !samples._shadersWrite);
        samples=child.view(); samples.slotAvailable=false;
        assert(!child.samplesOf(&samples) && !samples.retained && !child.samplesOf(nullptr));
    }
    for (unsigned aspect : {1u, 2u}) {
        Texture root(aspect, 4);
        auto view=root.view();
        root.available=false;
        assert(!view.findMemory() && !root._lock && root._memory == &empty);
        root.available=true; root.binds=false;
        assert(!view.findMemory() && !root._lock && root._memory == &empty);
        root.binds=true;
        assert(view.findMemory() && root.allocations == 3 && !root._lock && view._memory == root._memory);
    }
    Texture ordinary(color, 1);
    ordinary.storageMode=0; ordinary._memory=&backing; ordinary._shape.usage |= writtenByShaders;
    auto view=ordinary.view();
    assert(view.CPU() && view.blit());
    assert(view.describe() && view._slot && view._shadersWrite && view.requests == 1);
    assert(ordinary.samplesOf(&view) == view._slot && view.requests == 1);
}
'''


if __name__ == '__main__':
    code = '\n'.join(decisions(Path(sys.argv[1]))).replace('self.storageMode', 'storageMode').replace('self.imageUsage', 'imageUsage()')
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/'memoryless'
        subprocess.run([os.getenv('CXX', 'c++'), '-std=c++20', '-Wall', '-Werror', '-x', 'c++', '-', '-o', exe],
                       input=HARNESS.replace('// STAGED', code), text=True, check=True)
        subprocess.run([exe], check=True)
    print('Memoryless attachments, nested views, heap placement, resolve slots and allocation retries passed')
