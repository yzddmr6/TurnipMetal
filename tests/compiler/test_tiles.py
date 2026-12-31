# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Tile functions, and their imageblocks."""
import struct
import unittest

import air
import lab
from test_stages import RGBA32F, SIZE, Target, draw, fragment

RGBA8, RGBA8UI, R16UI, RGBA16SI, RGBA32UI, RGBA32SI, WIDE, HIGH, TILE = 37, 41, 74, 96, 107, 108, 64, 48, 16
PACKED = (2, 4, 6, 8)                                  # R4G4B4A4, R5G6B5, R5G5B5A1, A1R5G5B5
IMAGEBLOCK = ('%"struct.metal::_imageblock_base" %block', '!"air.imageblock", !"implicit"')
AT = ('<2 x i16> %at', '!"air.thread_position_in_threadgroup"')
DECLARATIONS = '''%"struct.metal::_imageblock_base" = type { ptr addrspace(4) }
declare <4 x float> @air.load.implicit_imageblock.v4f32(i32, <2 x i16>, i32, i16)
declare <4 x i32> @air.load.implicit_imageblock.v4i32(i32, <2 x i16>, i32, i16)
declare void @air.store.implicit_imageblock.v4f32(<4 x float>, i32, <2 x i16>, i32, i16)
declare void @air.store.implicit_imageblock.v4i32(<4 x i32>, i32, <2 x i16>, i32, i16)
declare void @air.store.implicit_imageblock.mask.v4f32(<4 x float>, i32, <2 x i16>, i16)
declare void @air.store.implicit_imageblock.mask.v4f16(<4 x half>, i32, <2 x i16>, i16)
declare i16 @air.get_imageblock_num_colors(<2 x i16>)
declare i16 @air.get_imageblock_samples()
declare i16 @air.get_color_coverage_mask(<2 x i16>, i16)
declare i16 @air.get_imageblock_width()
declare i16 @air.get_imageblock_height()
declare void @air.wg.barrier(i32, i32)
'''


# A triangle over the target for each instance, in the layer of its number.
LAYERED = '''define <{ <4 x float>, i32 }> @layered(i32 %id, i32 %layer) {
%one = icmp eq i32 %id, 1
%two = icmp eq i32 %id, 2
%x = select i1 %one, float 3.0, float -1.0
%y = select i1 %two, float 3.0, float -1.0
%p0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %x, i32 0
%p = insertelement <4 x float> %p0, float %y, i32 1
%r0 = insertvalue <{ <4 x float>, i32 }> undef, <4 x float> %p, 0
%r = insertvalue <{ <4 x float>, i32 }> %r0, i32 %layer, 1
ret <{ <4 x float>, i32 }> %r
}
!air.vertex = !{!0}
!0 = !{ptr @layered, !{!{!"air.position"}, !{!"air.render_target_array_index"}}, !{!{i32 0, !"air.vertex_id"}, !{i32 1, !"air.instance_id"}}}
'''


def function(body, inputs):
    """inputs: (parameter, metadata)."""
    metadata = ', '.join(f'!{{i32 {n}, {m}}}' for n, (_, m) in enumerate(inputs))
    return f'{DECLARATIONS}\ndefine void @tile({", ".join(p for p, _ in inputs)}) {{\n{body}\nret void\n}}\n!air.kernel = !{{!0}}\n!0 = !{{ptr @tile, !{{}}, !{{{metadata}}}}}\n'


class Tiles(unittest.TestCase):
    def attachment(self, index, fmt, texels, layers=1):
        heap = lab.Heap()
        heap.next = 100 + 2 * index
        slot = heap.texture(1 if layers == 1 else 5, fmt, len(texels) // (WIDE * HIGH), WIDE, HIGH, layers=layers)
        for layer in range(layers): lab.upload(slot, texels, layer=layer)
        lab.gpu().gpu_attach(index, slot)
        return slot

    def run_tiles(self, source, buffers=None, parts=(((0, 0), (4, 3)),), threads=(TILE, TILE), layers=1, **key):
        """PARTS: the first tile and the count of those that the GPU renders at a time."""
        nir, header = lab.compile(air.assemble(source), lab.COMPUTE, samples=1, **key)
        for first, count in parts:
            tiles = lab.Buffer(struct.pack('<10I', *count, layers, 0, *first, TILE, TILE, WIDE // TILE, HIGH // TILE))
            lab.dispatch(nir, header, lab.record(header, lab.Heap(), buffers, tiles=(tiles.address, *threads)), (*count, layers), (*threads, 1))
        return header

    def test_a_tile_reads_and_writes_its_attachments(self):
        """Each thread trades its pixel with the one across the tile, some tiles at a time and through a barrier."""
        value = [(x, y, 7 * x + y, 1) for y in range(HIGH) for x in range(WIDE)]
        first, second = self.attachment(0, RGBA32F, air.pack('<4 x float>', value)), self.attachment(2, RGBA32UI, bytes(16 * WIDE * HIGH))
        header = self.run_tiles(function(f'''%other = sub <2 x i16> <i16 {TILE - 1}, i16 {TILE - 1}>, %at
%c = call <4 x float> @air.load.implicit_imageblock.v4f32(i32 0, <2 x i16> %other, i32 0, i16 0)
call void @air.wg.barrier(i32 8, i32 1)
call void @air.store.implicit_imageblock.v4f32(<4 x float> %c, i32 0, <2 x i16> %at, i32 0, i16 0)
call void @air.wg.barrier(i32 8, i32 1)
%d = call <4 x float> @air.load.implicit_imageblock.v4f32(i32 0, <2 x i16> %at, i32 0, i16 0)
%i = fptoui <4 x float> %d to <4 x i32>
call void @air.store.implicit_imageblock.v4i32(<4 x i32> %i, i32 2, <2 x i16> %at, i32 0, i16 0)''', [IMAGEBLOCK, AT]),
                                parts=(((0, 0), (3, 2)), ((3, 0), (1, 2)), ((0, 2), (3, 1)), ((3, 2), (1, 1))))
        self.assertEqual((1, 5), (header.readsAttachments & ~4, header.writesAttachments))
        want = [value[(y // TILE * TILE + TILE - 1 - y % TILE) * WIDE + x // TILE * TILE + TILE - 1 - x % TILE] for y in range(HIGH) for x in range(WIDE)]
        self.assertEqual(want, air.unpack('<4 x float>', lab.download(first, 16 * WIDE * HIGH)))
        self.assertEqual(want, air.unpack('<4 x i32>', lab.download(second, 16 * WIDE * HIGH)))

    def test_each_layer_has_its_tiles(self):
        """They are behind each other in the dispatch, of which the function hears nothing but the number of its layer."""
        target = self.attachment(1, RGBA32UI, air.pack('<4 x i32>', [(x, y, 7, 7) for y in range(HIGH) for x in range(WIDE)]), layers=3)
        self.run_tiles(function('''%c = call <4 x i32> @air.load.implicit_imageblock.v4i32(i32 1, <2 x i16> %at, i32 0, i16 0)
%z0 = extractelement <3 x i32> %group, i32 2
%z1 = extractelement <3 x i32> %groups, i32 2
%z2 = extractelement <3 x i32> %place, i32 2
%z3 = shl i32 %z0, 8
%z4 = shl i32 %z2, 16
%z5 = or i32 %z1, %z3
%z = or i32 %z5, %z4
%d = insertelement <4 x i32> %c, i32 %layer, i32 2
%e = insertelement <4 x i32> %d, i32 %z, i32 3
call void @air.store.implicit_imageblock.v4i32(<4 x i32> %e, i32 1, <2 x i16> %at, i32 0, i16 0)''', [
            IMAGEBLOCK, AT, ('i32 %layer', '!"air.render_target_array_index"'), ('<3 x i32> %group', '!"air.threadgroup_position_in_grid"'),
            ('<3 x i32> %groups', '!"air.threadgroups_per_grid"'), ('<3 x i32> %place', '!"air.thread_position_in_grid"')]),
                       parts=(((0, 0), (3, 3)), ((3, 0), (1, 3))), layers=3)
        for layer in range(3):
            self.assertEqual([(x, y, layer, 1) for y in range(HIGH) for x in range(WIDE)], air.unpack('<4 x i32>', lab.download(target, 16 * WIDE * HIGH, layer=layer)))

    def test_a_mask_without_the_sample_writes_nothing(self):
        target = self.attachment(1, RGBA8, bytes(4 * WIDE * HIGH))
        self.run_tiles(function('''%x = extractelement <2 x i16> %at, i32 0
call void @air.store.implicit_imageblock.mask.v4f32(<4 x float> <float 1.0, float 1.0, float 1.0, float 1.0>, i32 1, <2 x i16> %at, i16 %x)''', [IMAGEBLOCK, AT]))
        self.assertEqual(b''.join(bytes(4) if x % 2 == 0 else b'\xff' * 4 for x in range(WIDE)) * HIGH, lab.download(target, 4 * WIDE * HIGH))

    def test_colours_go_through_the_curve_of_srgb(self):
        """What the hardware leaves to the function: the attachment looks as if it held plain numbers. Alpha is one."""
        texels = bytes((3 * n + c) % 256 for n in range(WIDE * HIGH) for c in range(4))
        target, linear = self.attachment(0, RGBA8, texels), self.attachment(1, RGBA32F, bytes(16 * WIDE * HIGH))
        self.run_tiles(function('''%c = call <4 x float> @air.load.implicit_imageblock.v4f32(i32 0, <2 x i16> %at, i32 0, i16 0)
call void @air.store.implicit_imageblock.v4f32(<4 x float> %c, i32 0, <2 x i16> %at, i32 0, i16 0)
call void @air.store.implicit_imageblock.v4f32(<4 x float> %c, i32 1, <2 x i16> %at, i32 0, i16 0)''', [IMAGEBLOCK, AT]), color_codes=2)
        self.assertEqual(texels, lab.download(target, 4 * WIDE * HIGH))
        for got, codes in zip(air.unpack('<4 x float>', lab.download(linear, 16 * WIDE * HIGH)), struct.iter_unpack('4B', texels)):
            for c, code in enumerate(codes):
                x = code / 255
                self.assertAlmostEqual(x if c == 3 else x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4, got[c], places=5)

    def test_integers_keep_their_sign(self):
        """AIR has none for them: the pipeline knows the attachments."""
        values = [(-1, -32768, 32767, 5)] * (WIDE * HIGH)
        first, second = self.attachment(0, RGBA16SI, air.pack('<4 x i16>', values)), self.attachment(1, RGBA32SI, bytes(16 * WIDE * HIGH))
        self.run_tiles(function('''%c = call <4 x i32> @air.load.implicit_imageblock.v4i32(i32 0, <2 x i16> %at, i32 0, i16 0)
call void @air.store.implicit_imageblock.v4i32(<4 x i32> %c, i32 0, <2 x i16> %at, i32 0, i16 0)
call void @air.store.implicit_imageblock.v4i32(<4 x i32> %c, i32 1, <2 x i16> %at, i32 0, i16 0)''', [IMAGEBLOCK, AT]), color_codes=1 | 1 << 3)
        self.assertEqual(values, air.unpack('<4 x i16>', lab.download(first, 8 * WIDE * HIGH)))
        self.assertEqual(values, air.unpack('<4 x i32>', lab.download(second, 16 * WIDE * HIGH)))

    def test_the_grid_is_the_pass(self):
        """With fewer threads than pixels, and tiles that the GPU numbers from zero."""
        names = {'threadgroup_position_in_grid': '<3 x i32>', 'threadgroups_per_grid': '<3 x i32>', 'threads_per_grid': '<3 x i32>', 'threads_per_threadgroup': '<3 x i32>',
                 'thread_index_in_threadgroup': 'i32', 'thread_index_in_quadgroup': 'i32', 'quadgroup_index_in_threadgroup': 'i32', 'quadgroups_per_threadgroup': 'i32',
                 'render_target_array_index': 'i32'}
        body = '''%px = extractelement <3 x i32> %place, i32 0
%py = extractelement <3 x i32> %place, i32 1
%row = mul i32 %py, 64
%n = add i32 %row, %px
%w = call i16 @air.get_imageblock_width()
%h = call i16 @air.get_imageblock_height()
%o0 = getelementptr <4 x i32>, ptr addrspace(1) %b0, i32 %n
%wide = zext i16 %w to i32
%high = zext i16 %h to i32
%s0 = insertelement <4 x i32> undef, i32 %wide, i32 0
%s1 = insertelement <4 x i32> %s0, i32 %high, i32 1
%s2 = shufflevector <4 x i32> %s1, <4 x i32> zeroinitializer, <4 x i32> <i32 0, i32 1, i32 4, i32 4>
store <4 x i32> %s2, ptr addrspace(1) %o0
''' + ''.join(f'%o{n + 1} = getelementptr {t}, ptr addrspace(1) %b{n + 1}, i32 %n\nstore {t} %v{n}, ptr addrspace(1) %o{n + 1}\n' for n, t in enumerate(names.values()))
        inputs = [IMAGEBLOCK, ('<3 x i32> %place', '!"air.thread_position_in_grid"')]
        inputs += [(f'ptr addrspace(1) %b{n}', f'!"air.buffer", !"air.location_index", i32 {n}, i32 1, !"air.read_write"') for n in range(len(names) + 1)]
        inputs += [(f'{t} %v{n}', f'!"air.{name}"') for n, (name, t) in enumerate(names.items())]
        out = [lab.Buffer(bytes(16 * 64 * 24)) for _ in range(len(names) + 1)]
        self.run_tiles(function(body, inputs), {n: o.address for n, o in enumerate(out)}, parts=(((1, 0), (3, 3)), ((0, 0), (1, 3))), threads=(8, 4))
        size, *got = [air.unpack(t, o.bytes()) for t, o in zip(['<4 x i32>', *names.values()], out)]
        for y in range(12):
            for x in range(32):
                n = 64 * y + x
                self.assertEqual(((TILE, TILE, 0, 0), (x // 8, y // 4, 0), (4, 3, 1), (32, 12, 1), (8, 4, 1)), (size[n], *(g[n] for g in got[:4])), (x, y))
                self.assertEqual((8, 0), (got[7][n], got[8][n]))
                self.assertEqual((got[4][n] // 4, got[4][n] % 4, y % 2 * 2 + x % 2), (got[6][n], got[4][n] % 4, got[4][n] % 4))
                self.assertEqual(got[4][n] // 4, got[4][64 * (y // 2 * 2) + x // 2 * 2] // 4)
        self.assertEqual(list(range(32)), sorted(got[4][64 * y + x] for y in range(4) for x in range(8)))

    def test_what_is_not_there_is_named(self):
        body = 'call void @air.store.implicit_imageblock.v4f32(<4 x float> zeroinitializer, i32 0, <2 x i16> %at, i32 0, i16 0)'
        source = air.assemble(function(body, [IMAGEBLOCK, AT]))
        with self.assertRaisesRegex(lab.Refused, 'tile function'):
            lab.compile(source, lab.COMPUTE, samples=0)


class Drawn(unittest.TestCase):
    """What the GPU's compute functions cannot write themselves, which a draw behind the tile function puts in its place."""
    PLACE = '''%px = extractelement <4 x float> %position, i32 0
%py = extractelement <4 x float> %position, i32 1
%x = fptoui float %px to i32
%y = fptoui float %py to i32
'''
    INPUTS = [('<4 x float> %position', '!"air.position"'), ('i32 %sample', '!"air.sample_id"'), ('i32 %layer', '!"air.render_target_array_index"')]

    def fill(self, targets):
        """With (x, y, sample + 8 * layer, 8 * the attachment)."""
        returned = '<{ ' + ', '.join(['<4 x float>'] * len(targets)) + ' }>'
        body = self.PLACE + '''%fx = uitofp i32 %x to float
%fy = uitofp i32 %y to float
%l = shl i32 %layer, 3
%z = or i32 %l, %sample
%fz = uitofp i32 %z to float
%a = insertelement <4 x float> undef, float %fx, i32 0
%b = insertelement <4 x float> %a, float %fy, i32 1
%c = insertelement <4 x float> %b, float %fz, i32 2
''' + ''.join(f'''%d{n} = insertelement <4 x float> %c, float {8 * n}.0, i32 3
%r{n + 1} = insertvalue {returned} {f'%r{n}' if n else 'undef'}, <4 x float> %d{n}, {n}
''' for n in range(len(targets))) + f'ret {returned} %r{len(targets)}'
        draw(LAYERED, fragment(body, self.INPUTS, tuple(f'!{{!"air.render_target", i32 {n}, i32 0}}' for n in range(len(targets))), returned), targets, instances=targets[0].layers)

    def colours(self, target):
        """Of each sample, pixel and layer, the first fastest."""
        count = target.samples * SIZE * SIZE * target.layers
        out = lab.Buffer(bytes(16 * count))
        draw(LAYERED, fragment(self.PLACE + f'''%r = mul i32 %layer, {SIZE}
%s = add i32 %r, %y
%t = mul i32 %s, {SIZE}
%u = add i32 %t, %x
%v = mul i32 %u, {target.samples}
%n = add i32 %v, %sample
%o = getelementptr <4 x float>, ptr addrspace(1) %out, i32 %n
store <4 x float> %color, ptr addrspace(1) %o
ret <4 x float> %color''', self.INPUTS + [('<4 x float> %color', '!"air.render_target", i32 0'), ('ptr addrspace(1) %out', '!"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write"')]),
             [target], instances=target.layers, buffers={0: out.address})
        return air.unpack('<4 x float>', out.bytes())

    def run_tiles(self, body, targets, **key):
        samples, layers, side = targets[0].samples, targets[0].layers, 8
        drawn = [t.form if samples > 1 or t.form in PACKED else 0 for t in targets]
        nir, header = lab.compile(air.assemble(function(body, [IMAGEBLOCK, AT])), lab.COMPUTE, samples=samples, drawn_formats=drawn, **key)
        self.assertEqual(3, len(list(lab.shaders(nir))))
        pixels = SIZE * SIZE * layers
        written, colours = lab.Buffer(bytes(4 * pixels)), lab.Buffer(bytes(header.colorBytes * pixels))
        for index, target in enumerate(targets): lab.gpu().gpu_attach(index, target.slot)
        tiles = lab.Buffer(struct.pack('<12I4Q', SIZE // side, SIZE // side, layers, 0, 0, 0, side, side, SIZE // side, SIZE // side, 0, 0, 0, 0, written.address, colours.address))
        arguments = lab.record(header, lab.Heap(), tiles=(tiles.address, side, side))
        lab.dispatch(nir, header, arguments, (SIZE // side, SIZE // side, layers), (side, side, 1))
        self.assertEqual(written.bytes() != bytes(4 * pixels), True)
        _, vertex, shade = lab.shaders(nir)
        d = lab.Draw(vertices=3, instances=layers, topology=3, width=SIZE, height=SIZE, layers=layers, samples=samples, depth=-1)
        for i in range(8): d.colours[i] = targets[i].slot if i < len(targets) else -1
        d.constants[0] = arguments[0].address
        lab.gpu().gpu_draw(vertex, len(vertex), shade, len(shade), d)
        self.assertEqual(bytes(4 * pixels), written.bytes())
        return header

    def test_samples(self):
        """The first attachment gets the sum of its samples in two of them, and the second one of those where x is odd: through a barrier, as
        its own function finds it. The third keeps what it has."""
        heap = lab.Heap()
        targets = [Target(heap, layers=2, samples=4) for _ in range(3)]
        self.fill(targets)
        load = 'call <4 x float> @air.load.implicit_imageblock.v4f32'
        header = self.run_tiles('''%colors = call i16 @air.get_imageblock_num_colors(<2 x i16> %at)
%samples = call i16 @air.get_imageblock_samples()
%all = add i16 %colors, %samples
''' + ''.join(f'''%c{n} = {load}(i32 0, <2 x i16> %at, i32 {n % 2}, i16 {n})
%s{n + 1} = fadd <4 x float> {f'%s{n}' if n else 'zeroinitializer'}, %c{n}
''' for n in range(4)) + f'''%m = call i16 @air.get_color_coverage_mask(<2 x i16> %at, i16 1)
%mask = or i16 %m, %all
%n = uitofp i16 %all to float
%sum = insertelement <4 x float> %s4, float %n, i32 3
call void @air.store.implicit_imageblock.mask.v4f32(<4 x float> %sum, i32 0, <2 x i16> %at, i16 %mask)
call void @air.wg.barrier(i32 8, i32 1)
%x = extractelement <2 x i16> %at, i32 0
%odd = trunc i16 %x to i1
br i1 %odd, label %more, label %done
more:
%back = {load}(i32 0, <2 x i16> %at, i32 0, i16 3)
call void @air.store.implicit_imageblock.v4f32(<4 x float> %back, i32 1, <2 x i16> %at, i32 0, i16 2)
br label %done
done:''', targets)
        self.assertEqual((1, 3, 3, 4 * 2 * 16), (header.readsAttachments, header.writesAttachments, header.drawsAttachments, header.colorBytes))
        got = [self.colours(target) for target in targets]
        for n, places in enumerate(zip(*got)):
            sample, x, y, layer = n % 4, n // 4 % SIZE, n // 4 // SIZE % SIZE, n // 4 // SIZE // SIZE
            before, total = (x, y, sample + 8 * layer), (4 * x, 4 * y, 6 + 32 * layer, 8)
            self.assertEqual((total if sample in (1, 3) else (*before, 0), total if sample == 2 and x % 2 else (*before, 8), (*before, 16)), places)

    def test_packed_formats(self):
        """Beside a colour that the function writes itself."""
        for form, depths in ((4, (31, 63, 31, 0)), (6, (31, 31, 31, 1)), (2, (15,) * 4), (8, (31, 31, 31, 1))):
            with self.subTest(form):
                heap = lab.Heap()
                targets = [Target(heap, form=(form, 2)), Target(heap)]
                shade = fragment(self.PLACE + '''%fx = uitofp i32 %x to float
%a = fdiv float %fx, 15.0
%fy = uitofp i32 %y to float
%b = fdiv float %fy, 15.0
%c = insertelement <4 x float> <float 0.0, float 0.0, float 1.0, float 1.0>, float %a, i32 0
%r = insertelement <4 x float> %c, float %b, i32 1
ret <4 x float> %r''', self.INPUTS)
                draw(LAYERED, shade, targets[:1])
                before = self.colours(targets[0])
                header = self.run_tiles('''%c = call <4 x float> @air.load.implicit_imageblock.v4f32(i32 0, <2 x i16> %at, i32 0, i16 0)
call void @air.store.implicit_imageblock.v4f32(<4 x float> %c, i32 1, <2 x i16> %at, i32 0, i16 0)
%d = shufflevector <4 x float> %c, <4 x float> undef, <4 x i32> <i32 1, i32 2, i32 0, i32 3>
%h = fptrunc <4 x float> %d to <4 x half>
%y = extractelement <2 x i16> %at, i32 1
call void @air.store.implicit_imageblock.mask.v4f16(<4 x half> %h, i32 0, <2 x i16> %at, i16 %y)''', targets)
                self.assertEqual((3, 1, 4), (header.writesAttachments, header.drawsAttachments, header.colorBytes))
                self.assertEqual(before, self.colours(targets[1]))
                for n, (was, now) in enumerate(zip(before, self.colours(targets[0]))):
                    want = (was[1], was[2], was[0], was[3]) if n // SIZE % 2 else was
                    for one, other, depth in zip(want, now, depths): self.assertAlmostEqual(one, other, delta=0.51 / depth if depth else 0)

    def test_a_function_reads_back_what_the_attachment_holds(self):
        """Of a colour beyond the format's range and precision, which another attachment takes. The hardware goes through the curve of sRGB behind
        the shader, so there the first attachment, which has none here, holds the plain number."""
        xr = lambda code: (code - 384) / 510
        for form, samples, code, back, held in ((37, 4, 0, (1, 0, 80 / 255, 64 / 255), None), (64, 4, 0, (1, 0, 320 / 1023, 1 / 3), None),
                                                (37, 4, 2, (1, 0, ((152 / 255 + 0.055) / 1.055) ** 2.4, 64 / 255), (1, 0, 80 / 255, 64 / 255)),
                                                (58, 4, 3, (xr(1023), xr(0), xr(543), 1), (1, 0, 543 / 1023, 1 / 3)),
                                                (4, 1, 0, (1, 0, 10 / 31, 1), None), (6, 1, 0, (1, 0, 10 / 31, 0), None),
                                                (2, 1, 0, (1, 0, 5 / 15, 4 / 15), None), (8, 1, 0, (1, 0, 10 / 31, 0), None)):
            with self.subTest(form=form, code=code):
                heap = lab.Heap()
                targets = [Target(heap, samples=samples, form=(form, 2 if samples == 1 else 4)), Target(heap, samples=samples)]
                self.run_tiles(f'''call void @air.store.implicit_imageblock.mask.v4f32(<4 x float> <float 2.0, float -1.0, float 0.3125, float 0.25>, i32 0, <2 x i16> %at, i16 -1)
call void @air.wg.barrier(i32 8, i32 1)
%c = call <4 x float> @air.load.implicit_imageblock.v4f32(i32 0, <2 x i16> %at, i32 0, i16 {samples - 1})
call void @air.store.implicit_imageblock.mask.v4f32(<4 x float> %c, i32 1, <2 x i16> %at, i16 -1)''', targets, color_codes=code)
                for target, want in zip(targets, (held or back, back)):
                    for colour in set(self.colours(target)):
                        for got, one in zip(colour, want): self.assertAlmostEqual(one, got, places=5)

    def test_every_count_of_samples_and_every_attachment(self):
        """More samples than the software driver has."""
        body = ''.join(f'call void @air.store.implicit_imageblock.v4i32(<4 x i32> <i32 1, i32 2, i32 3, i32 4>, i32 {n}, <2 x i16> %at, i32 0, i16 1)\n' for n in range(8))
        for samples in (2, 8):
            header = lab.compile(air.assemble(function(body, [IMAGEBLOCK, AT])), lab.COMPUTE, samples=samples, color_codes=0o1111,
                                 drawn_formats=[RGBA16SI, RGBA32SI] * 2 + [RGBA32UI, RGBA8UI, RGBA32UI, R16UI])[1]
            self.assertEqual((255, samples * (8 + 16 + 8 + 16 + 16 + 4 + 16 + 4)), (header.drawsAttachments, header.colorBytes))
            self.assertTrue(all(header.codeBytes))


class Explicit(unittest.TestCase):
    """The imageblock of a compute function, whose layout the function gives."""
    DECLARATIONS = '''%"struct.metal::_imageblock_base" = type { ptr addrspace(4) }
%P = type { <4 x half>, float, i32 }
declare ptr addrspace(4) @air.imageblock_data(<2 x i16>, i32, i16)
declare i16 @air.get_imageblock_width()
declare i16 @air.get_imageblock_height()
declare void @air.wg.barrier(i32, i32)
declare void @air.write_imageblock_slice_to_texture_2d.i16.v4f16(ptr addrspace(1), ptr addrspace(4), i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i1, i32)
declare void @air.write_imageblock_slice_to_texture_2d.f32(ptr addrspace(1), ptr addrspace(4), i1, <2 x i16>, <2 x i16>, <2 x i32>, i32, i1, i32)
declare void @air.write_imageblock_slice_to_texture_2d_array.i16.i32(ptr addrspace(1), ptr addrspace(4), i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i16, i1, i32)
'''
    INPUTS = ['!"air.imageblock", !"explicit", !"air.imageblock_data_size", i32 16',
              *(f'!"air.texture", !"air.location_index", i32 {n}, i32 1, !"air.write"' for n in range(3)),
              '!"air.buffer", !"air.location_index", i32 0, i32 1, !"air.buffer_size", i32 4, !"air.read_write"',
              '!"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 3',
              '!"air.thread_position_in_threadgroup"', '!"air.threadgroup_position_in_grid"', '!"air.thread_index_in_threadgroup"']

    def source(self):
        """Threads of 8x4 fill an imageblock of 16x8, four pixels each; after the barrier one of them writes the slices."""
        fill = '''%x = extractelement <2 x i16> %at, i32 0
%y = extractelement <2 x i16> %at, i32 1
store i32 77, ptr addrspace(3) %apart
'''
        for n in range(4):
            fill += f'''%x{n} = add i16 %x, {8 * (n % 2)}
%y{n} = add i16 %y, {4 * (n // 2)}
%a{n} = insertelement <2 x i16> undef, i16 %x{n}, i32 0
%b{n} = insertelement <2 x i16> %a{n}, i16 %y{n}, i32 1
%p{n} = call ptr addrspace(4) @air.imageblock_data(<2 x i16> %b{n}, i32 0, i16 0)
%fx{n} = uitofp i16 %x{n} to half
%fy{n} = uitofp i16 %y{n} to half
%c{n} = insertelement <4 x half> <half 0.0, half 0.0, half 2.0, half 3.0>, half %fx{n}, i32 0
%d{n} = insertelement <4 x half> %c{n}, half %fy{n}, i32 1
store <4 x half> %d{n}, ptr addrspace(4) %p{n}
%q{n} = getelementptr %P, ptr addrspace(4) %p{n}, i32 0, i32 1
%ww{n} = zext i16 %y{n} to i32
%wm{n} = mul i32 %ww{n}, 100
%wx{n} = zext i16 %x{n} to i32
%w{n} = add i32 %wm{n}, %wx{n}
%f{n} = uitofp i32 %w{n} to float
store float %f{n}, ptr addrspace(4) %q{n}
%r{n} = getelementptr %P, ptr addrspace(4) %p{n}, i32 0, i32 2
store i32 %w{n}, ptr addrspace(4) %r{n}
'''
        body = fill + '''call void @air.wg.barrier(i32 10, i32 1)
%one = icmp eq i32 %thread, 5
br i1 %one, label %write, label %done
write:
%width = call i16 @air.get_imageblock_width()
%height = call i16 @air.get_imageblock_height()
%gx = extractelement <2 x i16> %group, i32 0
%tx = mul i16 %gx, %width
%corner = insertelement <2 x i16> zeroinitializer, i16 %tx, i32 0
%wide = zext <2 x i16> %corner to <2 x i32>
%first = call ptr addrspace(4) @air.imageblock_data(<2 x i16> zeroinitializer, i32 0, i16 0)
%second = getelementptr %P, ptr addrspace(4) %first, i32 0, i32 1
%third = getelementptr %P, ptr addrspace(4) %first, i32 0, i32 2
call void @air.write_imageblock_slice_to_texture_2d.i16.v4f16(ptr addrspace(1) %t0, ptr addrspace(4) %first, i1 false, <2 x i16> zeroinitializer, <2 x i16> undef, <2 x i16> %corner, i16 0, i1 false, i32 2)
call void @air.write_imageblock_slice_to_texture_2d.f32(ptr addrspace(1) %t1, ptr addrspace(4) %second, i1 true, <2 x i16> zeroinitializer, <2 x i16> <i16 5, i16 3>, <2 x i32> %wide, i32 0, i1 false, i32 2)
call void @air.write_imageblock_slice_to_texture_2d_array.i16.i32(ptr addrspace(1) %t2, ptr addrspace(4) %third, i1 false, <2 x i16> zeroinitializer, <2 x i16> undef, <2 x i16> %corner, i16 1, i16 0, i1 false, i32 2)
%kept = load i32, ptr addrspace(3) %apart
%h = zext i16 %height to i32
%sum = add i32 %kept, %h
store i32 %sum, ptr addrspace(1) %out
br label %done
done:'''
        parameters = ['%"struct.metal::_imageblock_base" %block', *(f'ptr addrspace(1) %t{n}' for n in range(3)), 'ptr addrspace(1) %out', 'ptr addrspace(3) %apart',
                      '<2 x i16> %at', '<2 x i16> %group', 'i32 %thread']
        metadata = ', '.join(f'!{{i32 {n}, {m}}}' for n, m in enumerate(self.INPUTS))
        return air.assemble(f'{self.DECLARATIONS}\ndefine void @k({", ".join(parameters)}) {{\n{body}\nret void\n}}\n!air.kernel = !{{!0}}\n!0 = !{{ptr @k, !{{}}, !{{{metadata}}}}}\n')

    def test_threads_fill_it_and_one_writes_its_slices(self):
        nir, header = lab.compile(self.source(), lab.COMPUTE)
        self.assertEqual((16, 1 << 31 | 1), (header.imageblockBytes, header.arguments.threadgroupBuffers))
        heap, out = lab.Heap(), lab.Buffer(bytes(4))
        slots = [heap.texture(1, RGBA32F, 16, 32, 8), heap.texture(1, 100, 4, 32, 8), heap.texture(5, 98, 4, 32, 8, layers=2)]
        for slot, texel in zip(slots, (16, 4, 4)): lab.upload(slot, bytes(32 * 8 * texel))
        arguments = lab.record(header, heap, {0: out.address}, dict(enumerate(slots)), threadgroup={0: 4}, imageblock=(16, 8))
        self.assertEqual(16 + 16 * 8 * 16, arguments[1])
        lab.dispatch(nir, header, arguments, (2, 1, 1), (8, 4, 1))
        place = [(x % 16, y) for y in range(8) for x in range(32)]
        self.assertEqual([(x, y, 2, 3) for x, y in place], air.unpack('<4 x float>', lab.download(slots[0], 32 * 8 * 16)))
        self.assertEqual([100 * y + x if x < 5 and y < 3 else 0 for x, y in place], air.unpack('float', lab.download(slots[1], 32 * 8 * 4)))
        self.assertEqual([100 * y + x for x, y in place], air.unpack('i32', lab.download(slots[2], 32 * 8 * 4, layer=1)))
        self.assertEqual(77 + 8, air.unpack('i32', out.bytes())[0])
        with self.assertRaisesRegex(lab.Refused, 'dispatches of indirect command buffers'):
            lab.compile(self.source(), lab.COMPUTE, takes_commands=True)


class Shared(unittest.TestCase):
    """What the fragment and the tile functions of a pass keep in its tiles: a layout of { float depth; half2 normal; int count; }, and
    threadgroup memory. The pass has tiles of 8 by 8 pixels, and more bytes for each pixel and tile than the functions need."""
    ALL = '!{i32 0, i32 4, i32 0, !"float", !"user(depth)", !"air.raster_order_group", i32 0, i32 4, i32 4, i32 0, !"half2", !"user(normal)", i32 8, i32 4, i32 0, !"int", !"user(count)"}'
    PART = '!{i32 0, i32 4, i32 0, !"int", !"user(count)", i32 4, i32 4, i32 0, !"float", !"user(depth)"}'
    PIXEL = f'!"air.imageblock_data", !"air.imageblock_data_size", i32 8, !"air.struct_type_info", {PART}, !"air.imageblock_master", {ALL}, !"air.arg_type_align_size", i32 4, !"air.arg_name", !"pixel"'
    POSITION = ('<4 x float> %position', '!"air.position"')
    WRITES = fragment('''%x0 = extractelement <4 x float> %position, i32 0
%y0 = extractelement <4 x float> %position, i32 1
%x = fptosi float %x0 to i32
%y = fptosi float %y0 to i32
%row = mul i32 %y, 100
%count = add i32 %row, %x
%depth = fadd float %x0, %y0
%p0 = insertvalue { i32, float } undef, i32 %count, 0
%p1 = insertvalue { i32, float } %p0, float %depth, 1
%r0 = insertvalue <{ <4 x float>, { i32, float } }> undef, <4 x float> zeroinitializer, 0
%r = insertvalue <{ <4 x float>, { i32, float } }> %r0, { i32, float } %p1, 1
ret <{ <4 x float>, { i32, float } }> %r''', [POSITION], ('!{!"air.render_target", i32 0, i32 0}', f'!{{{PIXEL}}}'), '<{ <4 x float>, { i32, float } }>')
    READS = fragment('''%count = extractvalue { i32, float } %pixel, 0
%depth = extractvalue { i32, float } %pixel, 1
%sum = load i32, ptr addrspace(3) %sums
%c = sitofp i32 %count to float
%s = sitofp i32 %sum to float
%r0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %c, i32 0
%r1 = insertelement <4 x float> %r0, float %depth, i32 1
%r = insertelement <4 x float> %r1, float %s, i32 2
ret <4 x float> %r''', [('{ i32, float } %pixel', PIXEL), ('ptr addrspace(3) %sums', '!"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 3')])
    TILE = '''%"struct.metal::_imageblock_base" = type { ptr addrspace(4) }
%P = type { float, <2 x half>, i32 }
@own = internal addrspace(3) global [64 x i32] undef
declare ptr addrspace(4) @air.imageblock_data(<2 x i16>, i32, i16)
declare void @air.wg.barrier(i32, i32)
declare i32 @air.atomic.local.add.s.i32(ptr addrspace(3), i32, i32, i32, i1)
define void @tile(%"struct.metal::_imageblock_base" %block, <2 x i16> %at, ptr addrspace(3) %sums, i32 %thread) {
%pixel = call ptr addrspace(4) @air.imageblock_data(<2 x i16> %at, i32 0, i16 0)
%place = getelementptr %P, ptr addrspace(4) %pixel, i32 0, i32 2
%count = load i32, ptr addrspace(4) %place
%mine = getelementptr [64 x i32], ptr addrspace(3) @own, i32 0, i32 %thread
store i32 %count, ptr addrspace(3) %mine
%before = call i32 @air.atomic.local.add.s.i32(ptr addrspace(3) %sums, i32 %count, i32 0, i32 1, i1 true)
call void @air.wg.barrier(i32 10, i32 1)
%other = sub i32 63, %thread
%theirs = getelementptr [64 x i32], ptr addrspace(3) @own, i32 0, i32 %other
%value = load i32, ptr addrspace(3) %theirs
%more = add i32 %value, 5
store i32 %more, ptr addrspace(4) %place
ret void
}
!air.kernel = !{!0}
!0 = !{ptr @tile, !{}, !{!{i32 0, !"air.imageblock", !"explicit", !"air.imageblock_data_size", i32 12}, !{i32 1, !"air.thread_position_in_threadgroup"},
  !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 3}, !{i32 3, !"air.thread_index_in_threadgroup"}}}
'''

    def test_all_find_the_same(self):
        """In each layer its own."""
        self.find_the_same(None)

    def test_the_draws_of_commands_find_it_too(self):
        self.find_the_same(bytes(32))

    def find_the_same(self, pushed):
        layers = 2
        pixels, sums = lab.Buffer(bytes(16 * SIZE * SIZE * layers)), lab.Buffer(bytes(32 * 4 * layers))
        tiles = lab.Buffer(struct.pack('<12I2Q', 2, 2, layers, 0, 0, 0, 8, 8, 2, 2, 16, 32, pixels.address, sums.address))
        target = Target(lab.Heap(), layers=layers)
        draw(LAYERED, self.WRITES, [target], instances=layers, tiles=(tiles.address, 0, 0), pushed=pushed)
        self.assertEqual([(x + y + 1.0, 100 * y + x) for y in range(SIZE) for x in range(SIZE)] * layers, [(p[0], p[3]) for p in struct.iter_unpack('<f2ei4x', pixels.bytes())])
        nir, header = lab.compile(air.assemble(self.TILE), lab.COMPUTE, samples=1)
        self.assertEqual((12, 256), (header.imageblockBytes, header.threadgroupBytes))
        lab.dispatch(nir, header, lab.record(header, lab.Heap(), threadgroup={2: 16}, tiles=(tiles.address, 8, 8)), (2, 2, layers), (8, 8, 1))
        draw(LAYERED, self.READS, [target], instances=layers, tiles=(tiles.address, 0, 0), threadgroup={2: 16}, pushed=pushed)
        total = lambda x, y: sum(100 * (y // 8 * 8 + j) + x // 8 * 8 + i for j in range(8) for i in range(8))
        for layer in range(layers):
            # Quads of threads are numbered one after the other, so the last pixel of the tile is across from the first.
            self.assertEqual([(100 * (y // 8 * 8 + 7 - y % 8) + x // 8 * 8 + 7 - x % 8 + 5, x + y + 1, total(x, y), 1) for y in range(SIZE) for x in range(SIZE)],
                             target.pixels(layer))

    def test_each_sample_has_a_part_of_the_pixel(self):
        """All that the triangle covers write theirs, of which the tile function changes the third."""
        pixels, sums = lab.Buffer(bytes(16 * 4 * SIZE * SIZE)), lab.Buffer(bytes(32 * 4))
        tiles = lab.Buffer(struct.pack('<12I2Q', 2, 2, 1, 0, 0, 0, 8, 8, 2, 2, 16 * 4, 32, pixels.address, sums.address))
        draw(LAYERED, self.WRITES, [Target(lab.Heap(), samples=4)], tiles=(tiles.address, 0, 0))
        nir, header = lab.compile(air.assemble(self.TILE.replace('(<2 x i16> %at, i32 0, i16 0)', '(<2 x i16> %at, i32 0, i16 2)')), lab.COMPUTE, samples=4)
        self.assertEqual(12, header.imageblockBytes)
        lab.dispatch(nir, header, lab.record(header, lab.Heap(), threadgroup={2: 16}, tiles=(tiles.address, 8, 8)), (2, 2, 1), (8, 8, 1))
        across = lambda n: n // 8 * 8 + 7 - n % 8
        self.assertEqual([(x + y + 1.0, 100 * across(y) + across(x) + 5 if sample == 2 else 100 * y + x) for y in range(SIZE) for x in range(SIZE) for sample in range(4)],
                         [(p[0], p[3]) for p in struct.iter_unpack('<f2ei4x', pixels.bytes())])

    def test_a_fragment_function_that_returns_a_pixel(self):
        header = lab.compile(air.assemble(self.WRITES), lab.FRAGMENT)[1]
        self.assertEqual((12, 0, True, True, 1), (header.imageblockBytes, header.imageblockAlias, header.ordered, header.testsFirst, header.arguments.readsTiles))
        with self.assertRaisesRegex(lab.Refused, 'its depth'):
            lab.compile(air.assemble(self.WRITES.replace('!"air.render_target", i32 0, i32 0', '!"air.depth", !"air.any"')
                                     .replace('<4 x float> zeroinitializer', 'float 0.0').replace('<{ <4 x float>', '<{ float')), lab.FRAGMENT)

    def test_aliased_imageblock_passes_data_and_keeps_unaliased_attachments(self):
        """Both full aliasing (alias_implicit_imageblock) and partial aliasing (alias_implicit_imageblock_render_target)."""
        # Full alias: fragment writes explicit imageblock -> tile modifies it -> fragment reads it and writes color(0).
        alias_all = '!"air.alias_implicit_imageblock", '
        write_all = fragment('''%x0 = extractelement <4 x float> %position, i32 0
%y0 = extractelement <4 x float> %position, i32 1
%x = fptosi float %x0 to i32
%y = fptosi float %y0 to i32
%row = mul i32 %y, 100
%count = add i32 %row, %x
%depth = fadd float %x0, %y0
%p0 = insertvalue { i32, float } undef, i32 %count, 0
%p = insertvalue { i32, float } %p0, float %depth, 1
%r = insertvalue <{ { i32, float } }> undef, { i32, float } %p, 0
ret <{ { i32, float } }> %r''', [self.POSITION], (f'!{{{self.PIXEL.replace("!" + chr(34) + "air.imageblock_master" + chr(34), alias_all + "!" + chr(34) + "air.imageblock_master" + chr(34))}}}',), '<{ { i32, float } }>')
        tile_all = self.TILE.replace('!"air.imageblock_data_size", i32 12', '!"air.imageblock_data_size", i32 12, !"air.alias_implicit_imageblock"')
        read_all = self.READS.replace('!"air.imageblock_master"', '!"air.alias_implicit_imageblock", !"air.imageblock_master"')
        self.assertEqual((12, 1), (lambda h: (h.imageblockBytes, h.imageblockAlias))(lab.compile(air.assemble(write_all), lab.FRAGMENT)[1]))
        self.assertEqual((12, 1), (lambda h: (h.imageblockBytes, h.imageblockAlias))(lab.compile(air.assemble(read_all), lab.FRAGMENT)[1]))
        pixels, sums = lab.Buffer(bytes(16 * SIZE * SIZE)), lab.Buffer(bytes(32 * 4))
        tiles = lab.Buffer(struct.pack('<12I2Q', 2, 2, 1, 0, 0, 0, 8, 8, 2, 2, 16, 32, pixels.address, sums.address))
        target = Target(lab.Heap())
        draw(LAYERED, write_all, [target], tiles=(tiles.address, 0, 0))
        nir, header = lab.compile(air.assemble(tile_all), lab.COMPUTE, samples=1)
        self.assertEqual((12, 1), (header.imageblockBytes, header.imageblockAlias))
        lab.dispatch(nir, header, lab.record(header, lab.Heap(), threadgroup={2: 16}, tiles=(tiles.address, 8, 8)), (2, 2, 1), (8, 8, 1))
        draw(LAYERED, read_all, [target], tiles=(tiles.address, 0, 0), threadgroup={2: 16})
        total = lambda x, y: sum(100 * (y // 8 * 8 + j) + x // 8 * 8 + i for j in range(8) for i in range(8))
        self.assertEqual([(100 * (y // 8 * 8 + 7 - y % 8) + x // 8 * 8 + 7 - x % 8 + 5, x + y + 1, total(x, y), 1) for y in range(SIZE) for x in range(SIZE)],
                         target.pixels(0))

        # Partial alias from color(1): color(0) stays intact alongside explicit imageblock through fragment -> tile -> fragment.
        alias_c1 = '!"air.alias_implicit_imageblock_render_target", i32 1, '
        write_c1 = fragment('''%x0 = extractelement <4 x float> %position, i32 0
%y0 = extractelement <4 x float> %position, i32 1
%x = fptosi float %x0 to i32
%y = fptosi float %y0 to i32
%row = mul i32 %y, 100
%count = add i32 %row, %x
%c0 = insertelement <4 x float> <float 0.0, float 0.0, float 7.0, float 1.0>, float %x0, i32 0
%c = insertelement <4 x float> %c0, float %y0, i32 1
%p0 = insertvalue { i32, float } undef, i32 %count, 0
%p = insertvalue { i32, float } %p0, float %x0, 1
%r0 = insertvalue <{ <4 x float>, { i32, float } }> undef, <4 x float> %c, 0
%r = insertvalue <{ <4 x float>, { i32, float } }> %r0, { i32, float } %p, 1
ret <{ <4 x float>, { i32, float } }> %r''', [self.POSITION], ('!{!"air.render_target", i32 0, i32 0}', f'!{{{self.PIXEL.replace("!" + chr(34) + "air.imageblock_master" + chr(34), alias_c1 + "!" + chr(34) + "air.imageblock_master" + chr(34))}}}'), '<{ <4 x float>, { i32, float } }>')
        tile_c1 = '''%"struct.metal::_imageblock_base" = type { ptr addrspace(4) }
%P = type { float, <2 x half>, i32 }
declare <4 x float> @air.load.implicit_imageblock.v4f32(i32, <2 x i16>, i32, i16)
declare void @air.store.implicit_imageblock.v4f32(<4 x float>, i32, <2 x i16>, i32, i16)
declare ptr addrspace(4) @air.imageblock_data(<2 x i16>, i32, i16)
define void @tile(%"struct.metal::_imageblock_base" %imp, %"struct.metal::_imageblock_base" %exp, <2 x i16> %at) {
%c = call <4 x float> @air.load.implicit_imageblock.v4f32(i32 0, <2 x i16> %at, i32 0, i16 0)
%pixel = call ptr addrspace(4) @air.imageblock_data(<2 x i16> %at, i32 0, i16 0)
%place = getelementptr %P, ptr addrspace(4) %pixel, i32 0, i32 2
%count = load i32, ptr addrspace(4) %place
%fc = sitofp i32 %count to float
%z = extractelement <4 x float> %c, i32 2
%nz = fadd float %z, %fc
%out = insertelement <4 x float> %c, float %nz, i32 2
call void @air.store.implicit_imageblock.v4f32(<4 x float> %out, i32 0, <2 x i16> %at, i32 0, i16 0)
%next = add i32 %count, 3
store i32 %next, ptr addrspace(4) %place
ret void
}
!air.kernel = !{!0}
!0 = !{ptr @tile, !{}, !{!{i32 0, !"air.imageblock", !"implicit"},
  !{i32 1, !"air.imageblock", !"explicit", !"air.imageblock_data_size", i32 12, !"air.alias_implicit_imageblock_render_target", i32 1},
  !{i32 2, !"air.thread_position_in_threadgroup"}}}
'''
        read_c1 = fragment('''%count = extractvalue { i32, float } %pixel, 0
%fc = sitofp i32 %count to float
%r = insertelement <4 x float> %c0, float %fc, i32 3
ret <4 x float> %r''', [('<4 x float> %c0', '!"air.render_target", i32 0'),
                         ('{ i32, float } %pixel', self.PIXEL.replace('!"air.imageblock_master"', alias_c1 + '!"air.imageblock_master"'))])
        self.assertEqual(2, lab.compile(air.assemble(write_c1), lab.FRAGMENT)[1].imageblockAlias)
        self.assertEqual(2, lab.compile(air.assemble(read_c1), lab.FRAGMENT)[1].imageblockAlias)
        # Boundary attachment indices 0 and 7.
        for index in (0, 7):
            h = lab.compile(air.assemble(write_c1.replace('i32 1, !"air.imageblock_master"', f'i32 {index}, !"air.imageblock_master"')), lab.FRAGMENT)[1]
            self.assertEqual(index + 1, h.imageblockAlias)
        heap = lab.Heap()
        pixels_c1 = lab.Buffer(bytes(16 * SIZE * SIZE))
        tiles_c1 = lab.Buffer(struct.pack('<12I2Q', 2, 2, 1, 0, 0, 0, 8, 8, 2, 2, 16, 0, pixels_c1.address, 0))
        c0 = Target(heap)
        lab.gpu().gpu_attach(0, c0.slot)
        draw(LAYERED, write_c1, [c0], tiles=(tiles_c1.address, 0, 0))
        nir, header = lab.compile(air.assemble(tile_c1), lab.COMPUTE, samples=1)
        self.assertEqual((12, 2, 1, 1), (header.imageblockBytes, header.imageblockAlias, header.readsAttachments, header.writesAttachments))
        lab.dispatch(nir, header, lab.record(header, heap, tiles=(tiles_c1.address, 8, 8)), (2, 2, 1), (8, 8, 1))
        draw(LAYERED, read_c1, [c0], tiles=(tiles_c1.address, 0, 0))
        self.assertEqual([(x + 0.5, y + 0.5, 7 + 100 * y + x, 100 * y + x + 3) for y in range(SIZE) for x in range(SIZE)], c0.pixels(0))

    def test_aliased_imageblock_refusals(self):
        """Out-of-range indices, non-pass compute kernels, input/output alias mismatches, and overlapping implicit tile accesses."""
        for bad in ('!"air.alias_implicit_imageblock_render_target", i32 8',
                    '!"air.alias_implicit_imageblock_render_target", i32 -1',
                    '!"air.alias_implicit_imageblock_render_target"'):
            with self.subTest(fragment_out=bad), self.assertRaisesRegex(lab.Refused, 'outside Metal'):
                lab.compile(air.assemble(self.WRITES.replace('!"air.imageblock_master"', f'{bad}, !"air.imageblock_master"')), lab.FRAGMENT)
            with self.subTest(fragment_in=bad), self.assertRaisesRegex(lab.Refused, 'outside Metal'):
                lab.compile(air.assemble(self.READS.replace('!"air.imageblock_master"', f'{bad}, !"air.imageblock_master"')), lab.FRAGMENT)
            with self.subTest(tile=bad), self.assertRaisesRegex(lab.Refused, 'outside Metal'):
                lab.compile(air.assemble(self.TILE.replace('!"air.imageblock_data_size", i32 12', f'!"air.imageblock_data_size", i32 12, {bad}')), lab.COMPUTE, samples=1)
        # Ordinary compute dispatch (samples=0) cannot alias colour attachments.
        for attr in ('!"air.alias_implicit_imageblock"', '!"air.alias_implicit_imageblock_render_target", i32 0'):
            with self.subTest(compute=attr), self.assertRaisesRegex(lab.Refused, 'render pass'):
                lab.compile(air.assemble(self.TILE.replace('!"air.imageblock_data_size", i32 12', f'!"air.imageblock_data_size", i32 12, {attr}')), lab.COMPUTE, samples=0)
        # Fragment input and output aliasing different colour attachments.
        for in_attr, out_attr in (('', '!"air.alias_implicit_imageblock", '),
                                  ('!"air.alias_implicit_imageblock", ', '!"air.alias_implicit_imageblock_render_target", i32 1, ')):
            mismatch = fragment('''%r = insertvalue <{ { i32, float } }> undef, { i32, float } %pixel, 0
ret <{ { i32, float } }> %r''',
                                [('{ i32, float } %pixel', self.PIXEL.replace('!"air.imageblock_master"', f'{in_attr}!"air.imageblock_master"'))],
                                (f'!{{{self.PIXEL.replace("!" + chr(34) + "air.imageblock_master" + chr(34), out_attr + "!" + chr(34) + "air.imageblock_master" + chr(34))}}}',),
                                '<{ { i32, float } }>')
            with self.subTest(mismatch=(in_attr, out_attr)), self.assertRaisesRegex(lab.Refused, 'different colour attachments'):
                lab.compile(air.assemble(mismatch), lab.FRAGMENT)
        # Tile kernel accessing an implicit colour attachment that the explicit imageblock aliases.
        overlap_tile = '''%"struct.metal::_imageblock_base" = type { ptr addrspace(4) }
declare <4 x float> @air.load.implicit_imageblock.v4f32(i32, <2 x i16>, i32, i16)
define void @tile(%"struct.metal::_imageblock_base" %imp, %"struct.metal::_imageblock_base" %exp, <2 x i16> %at) {
%c = call <4 x float> @air.load.implicit_imageblock.v4f32(i32 ATTACHMENT, <2 x i16> %at, i32 0, i16 0)
ret void
}
!air.kernel = !{!0}
!0 = !{ptr @tile, !{}, !{!{i32 0, !"air.imageblock", !"implicit"},
  !{i32 1, !"air.imageblock", !"explicit", !"air.imageblock_data_size", i32 12, ALIAS},
  !{i32 2, !"air.thread_position_in_threadgroup"}}}
'''
        for alias, attachment in (('!"air.alias_implicit_imageblock"', 0), ('!"air.alias_implicit_imageblock_render_target", i32 1', 1)):
            with self.subTest(overlap=(alias, attachment)), self.assertRaisesRegex(lab.Refused, 'explicit imageblock aliases'):
                lab.compile(air.assemble(overlap_tile.replace('ALIAS', alias).replace('ATTACHMENT', str(attachment))), lab.COMPUTE, samples=1)
        # Alias metadata on an implicit imageblock argument is refused.
        bad_implicit = overlap_tile.replace('!"air.imageblock", !"implicit"', '!"air.imageblock", !"implicit", !"air.alias_implicit_imageblock"').replace(', ALIAS', '').replace('ATTACHMENT', '0')
        with self.assertRaisesRegex(lab.Refused, 'cannot alias'):
            lab.compile(air.assemble(bad_implicit), lab.COMPUTE, samples=1)


if __name__ == '__main__':
    unittest.main()
