# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Memory reached by other types than its own: what clears, moves and pointers make of it."""
import itertools
from pathlib import Path
import re
import struct
import time
import unittest

import air
import lab

DECLARATIONS = ''.join(f'declare void @llvm.memset.p{n}.i64(ptr addrspace({n}), i8, i64, i1)\n' for n in (0, 1, 3)) + ''.join(
    f'declare void @llvm.{name}.p{to}.p{of}.i64(ptr addrspace({to}), ptr addrspace({of}), i64, i1)\n' for name in ('memcpy', 'memmove') for to, of in ((0, 0), (1, 1)))
MEMSET, MOVE = 'call void @llvm.memset.p{0}.i64(ptr addrspace({0}) align {1} {2}, i8 {3}, i64 {4}, i1 false)\n', 'call void @llvm.{0}.p{1}.p{1}.i64(ptr addrspace({1}) align {2} {3}, ptr addrspace({1}) align {2} {4}, i64 {5}, i1 false)\n'


def compile(body, declarations=''):
    return lab.compile(air.assemble(f'''{DECLARATIONS}{declarations}
define void @test(ptr addrspace(1) %b) {{
{body}ret void
}}
!air.kernel = !{{!0}}
!0 = !{{ptr @test, !{{}}, !{{!{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write"}}}}}}
'''), lab.COMPUTE)


def run(body, words, declarations='', at=0):
    """What one thread makes of a buffer that holds these words, with %b the word it is bound at."""
    nir, header = compile(body, declarations)
    memory = lab.Buffer(struct.pack(f'<{len(words)}i', *words))
    lab.dispatch(nir, header, lab.record(header, lab.Heap(), {0: memory.address + 4 * at}), (1, 1, 1), (1, 1, 1))
    return list(struct.unpack(f'<{len(words)}i', memory.bytes()))


def private(whole, body, words):
    """The same of a private variable %x of that type, as large as the buffer."""
    each = ''.join(f'%o{n} = getelementptr i32, ptr addrspace(1) %b, i64 {n}\n%q{n} = getelementptr i32, ptr %x, i64 {n}\n' for n in range(words))
    fill = ''.join(f'%v{n} = load i32, ptr addrspace(1) %o{n}\nstore i32 %v{n}, ptr %q{n}\n' for n in range(words))
    return f'%x = alloca {whole}, align 16\n{each}{fill}{body}' + ''.join(f'%w{n} = load i32, ptr %q{n}\nstore i32 %w{n}, ptr addrspace(1) %o{n}\n' for n in range(words))


def peak():
    """The most memory this process had at once, in bytes."""
    return 1024 * int(re.search(r'VmHWM:\s*(\d+)', Path('/proc/self/status').read_text())[1])


class Serialization(unittest.TestCase):
    def test_small_shaders_do_not_copy_the_whole_buffer(self):
        """The lab has 64 MiB for NIR. These shaders only fill a few KiB of it."""
        for name, emit in (('kernel', lambda: compile('store i32 1, ptr addrspace(1) %b\n')[0]), ('mesh', lambda: lab.mesh_step(True))):
            with self.subTest(name=name):
                Path('/proc/self/clear_refs').write_text('5')
                before = peak()
                nir = emit()
                self.assertLess(peak() - before, 32 << 20)
                self.assertEqual(len(nir), 8 + struct.unpack_from('<Q', nir)[0])


class Clears(unittest.TestCase):
    def test_from_inside_a_variable(self):
        words = list(range(1, 17))
        for whole, start, size, first in (
                ('[16 x i32]', 'getelementptr [16 x i32], ptr %x, i64 0, i64 1', 60, 1), ('[16 x i32]', 'getelementptr i8, ptr %x, i64 8', 20, 2),
                ('[16 x i32]', 'getelementptr i32, ptr %q6, i64 -2', 12, 4), ('[16 x i32]', 'getelementptr [16 x i32], ptr %x, i32 0, i32 %v2', 8, 3),
                ('{ <4 x i32>, <4 x i32>, [2 x <4 x i32>] }', 'getelementptr { <4 x i32>, <4 x i32>, [2 x <4 x i32>] }, ptr %x, i32 0, i32 1', 32, 4),
                ('[4 x <4 x float>]', 'getelementptr [4 x <4 x float>], ptr %x, i32 0, i32 1, i32 2', 24, 6)):
            with self.subTest(f'{start}, {size} bytes'):
                got = run(private(whole, f'%p = {start}\n' + MEMSET.format(0, 4, '%p', 0, size), 16), words)
                self.assertEqual([0 if first <= n < first + size // 4 else w for n, w in enumerate(words)], got)

    def test_of_much_memory(self):
        """A loop: the back end's time grows with the square of the instructions."""
        self.assertLess(len(compile(MEMSET.format(1, 4, '%b', 0, 1 << 15))[0]), 1 << 14)
        words = list(range(1, 301))
        for size in (256, 1000, 1028):
            for byte in (0, 0x5a):
                with self.subTest(f'{size} bytes of {byte}'):
                    want = [0x01010101 * byte] * (size // 4) + words[size // 4:]
                    self.assertEqual(want, run(MEMSET.format(1, 4, '%b', byte, size), words))
                    self.assertEqual(want, run(private('[300 x i32]', MEMSET.format(0, 4, '%x', byte, size), 300), words))

    def test_of_as_much_as_a_buffer_says(self):
        words = [0x11111111 * n for n in range(1, 8)]
        clear = '%n = load i32, ptr addrspace(1) %b\n%size = zext i32 %n to i64\n%byte = trunc i32 %n to i8\n'
        for size in (0, 1, 7, 24):
            with self.subTest(size):
                want = struct.pack('<i', size) + bytes([size]) * size + struct.pack('<7i', *words)[4 + size:]
                for body in (clear + '%at = getelementptr i32, ptr addrspace(1) %b, i64 1\n' + MEMSET.format(1, 4, '%at', '%byte', '%size'),
                             private('[7 x i32]', clear + '%at = getelementptr i32, ptr %x, i64 1\n' + MEMSET.format(0, 4, '%at', '%byte', '%size'), 7)):
                    self.assertEqual(want, struct.pack('<7i', *run(body, [size, *words[1:]])))

    def test_of_padding_byte_by_byte_cost_nothing(self):
        """How Metal's front end writes the initializer of a structure with padding: a loop with a pointer for its counter."""
        loop = '''%begin = getelementptr { i32, [12 x i8], <4 x i32> }, ptr %x, i32 0, i32 1, i32 0
%end = getelementptr i8, ptr %begin, i64 12
br label %each
each:
%at = phi ptr [ %begin, %0 ], [ %next, %each ]
store i8 0, ptr %at
%next = getelementptr i8, ptr %at, i64 1
%done = icmp eq ptr %next, %end
br i1 %done, label %after, label %each
after:
'''
        body = '''%x = alloca {{ i32, [12 x i8], <4 x i32> }}, align 16
{}%o = getelementptr i32, ptr addrspace(1) %b, i64 4
%v = load <4 x i32>, ptr addrspace(1) %o
%p = getelementptr {{ i32, [12 x i8], <4 x i32> }}, ptr %x, i32 0, i32 2
store <4 x i32> %v, ptr %p
%i = load i32, ptr addrspace(1) %b
store i32 %i, ptr %x
%m = load i32, ptr %x
%w = load <4 x i32>, ptr %p
%n = insertelement <4 x i32> %w, i32 %m, i32 0
store <4 x i32> %n, ptr addrspace(1) %b
'''
        self.assertEqual(*(list(compile(body.format(clear))[1].codeBytes) for clear in ('', loop)))
        self.assertEqual([1, 6, 7, 8, 5, 6, 7, 8], run(body.format(loop), list(range(1, 9))))


class Branches(unittest.TestCase):
    def array(self, elements, body):
        """A private array that holds 3 n + 1 at n. A load at %w after the branches keeps it in memory."""
        fill = ''.join(f'%q{n} = getelementptr i32, ptr %x, i64 {n}\nstore i32 {3 * n + 1}, ptr %q{n}\n' for n in range(elements))
        return f'''%x = alloca [{elements} x i32], align 16
%w = load i32, ptr addrspace(1) %b
{fill}{body}%at = getelementptr i32, ptr %x, i32 %w
%v = load i32, ptr %at
store i32 %v, ptr addrspace(1) %b
'''

    def shader(self, elements, branches):
        writes = ''.join(f'''%o{n} = getelementptr i32, ptr addrspace(1) %b, i64 {n + 1}
%c{n} = icmp ugt i32 %w, {n}
br i1 %c{n}, label %write{n}, label %after{n}
write{n}:
store i32 {n}, ptr addrspace(1) %o{n}
br label %after{n}
after{n}:
''' for n in range(branches))
        return self.array(elements, writes)

    def test_write_a_buffer(self):
        for taken in (0, 5, 20):
            with self.subTest(taken=taken):
                self.assertEqual([3 * taken + 1, *range(taken), *[-1] * (20 - taken)], run(self.shader(40, 20), [taken] + [-1] * 20))

    def test_do_not_each_keep_a_copy_of_what_is_known(self):
        """Mesa's nir_opt_copy_prop_vars did, 168 bytes for each element. Few branches: its checks of the registers take 24 KB for each block."""
        elements, branches = 3000, 800
        body = self.shader(elements, branches)
        Path('/proc/self/clear_refs').write_text('5')          # the peak starts over
        before = peak()
        compile(body)
        self.assertLess(peak() - before, elements * branches * 168 // 2)

    def test_nested_fences_leave_private_arrays_alone(self):
        """A device fence in each branch used to keep 168 bytes per private element per level alive at once."""
        elements, depth = 2048, 512
        enter = ''.join(f'''%c{n} = icmp ugt i32 %w, {n}
br i1 %c{n}, label %in{n}, label %after{n}
in{n}:
call void @air.atomic.fence(i32 1, i32 4, i32 2)
''' for n in range(depth))
        leave = ''.join(f'br label %after{n}\nafter{n}:\n' for n in reversed(range(depth)))
        body = self.array(elements, enter + leave)
        Path('/proc/self/clear_refs').write_text('5')
        before = peak()
        compile(body, 'declare void @air.atomic.fence(i32, i32, i32)')
        self.assertLess(peak() - before, elements * depth * 168 // 2)


class Moves(unittest.TestCase):
    def test_onto_themselves(self):
        for count in (9, 300):
            words = list(range(1, count + 1))
            for to, of in ((1, 0), (0, 1), (5, 0), (0, 5)):
                size = 4 * (count - max(to, of))
                want = list(words)
                want[to:to + size // 4] = words[of:of + size // 4]
                pointers = f'%to = getelementptr i32, ptr addrspace(%) %, i64 {to}\n%of = getelementptr i32, ptr addrspace(%) %, i64 {of}\n'
                with self.subTest(f'{size} bytes from {of} to {to}'):
                    move = pointers.replace('addrspace(%) %', 'addrspace(1) %b') + MOVE.format('memmove', 1, 4, '%to', '%of', size)
                    self.assertEqual(want, run(move, words))
                    if count < 100:
                        move = pointers.replace('addrspace(%) %', '%x') + MOVE.format('memmove', 0, 4, '%to', '%of', size)
                        self.assertEqual(want, run(private(f'[{count} x i32]', move, count), words))

    def test_of_much_memory(self):
        source = '%of = getelementptr i32, ptr addrspace(1) %b, i64 300\n' + MOVE.format('memcpy', 1, 4, '%b', '%of', '{}')
        self.assertLess(len(compile(source.format(1 << 15))[0]), 1 << 14)
        words = list(range(600))
        self.assertEqual(words[300:557] + words[257:], run(source.format(4 * 257), words))

    def test_as_much_as_the_program_says(self):
        """The buffer's first word is the size in bytes, which need not end with a word."""
        size = '%w = load i32, ptr addrspace(1) %b\n%size = zext i32 %w to i64\n'
        for name, to, of in (('memcpy', 4, 40), ('memmove', 4, 5), ('memmove', 5, 4)):
            pointers = f'%to = getelementptr i8, ptr addrspace(1) %b, i64 {to}\n%of = getelementptr i8, ptr addrspace(1) %b, i64 {of}\n'
            for count in (0, 1, 7, 32):
                with self.subTest(f'{name} of {count} bytes from {of} to {to}'):
                    held = struct.pack('<i', count) + bytes(range(4, 80))
                    want = bytearray(held)
                    want[to:to + count] = held[of:of + count]
                    words = run(size + pointers + MOVE.format(name, 1, 1, '%to', '%of', '%size'), list(struct.unpack('<20i', held)))
                    self.assertEqual(bytes(want), struct.pack('<20i', *words))

    def test_a_slice_of_a_resource_array(self):
        extra = [('ptr %arr', '!"air.buffer", !"air.location_index", i32 2, i32 3, !"air.read"')]
        decls = """declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memcpy.p1.p0.i64(ptr addrspace(1), ptr, i64, i1)"""
        for kind, count_expr in (('memcpy', 'i64 16'), ('memmove', 'i64 16'), ('memcpy', 'i64 %len')):
            with self.subTest((kind, count_expr)):
                body = f"""%copy = alloca [2 x ptr addrspace(1)]
%slice = getelementptr ptr addrspace(1), ptr %arr, i64 1
%len = zext i32 %x0 to i64
call void @llvm.{kind}.p0.p0.i64(ptr align 8 %copy, ptr align 8 %slice, {count_expr}, i1 false)
%e0 = getelementptr [2 x ptr addrspace(1)], ptr %copy, i64 0, i64 0
%e1 = getelementptr [2 x ptr addrspace(1)], ptr %copy, i64 0, i64 1
%src0 = load ptr addrspace(1), ptr %e0
%src1 = load ptr addrspace(1), ptr %e1
%v0 = load i32, ptr addrspace(1) %src0
%v1 = load i32, ptr addrspace(1) %src1
%r0 = add i32 %v0, %v1"""
                nir, header = lab.compile(air.assemble(air.kernel(body, ['i32'], ['i32'], decls, extra=extra)), lab.COMPUTE)
                sz = lab.Buffer(air.pack('i32', [16]))
                out = lab.Buffer(bytes(4))
                srcs = [lab.Buffer(air.pack('i32', [v])) for v in (10, 200, 3000)]
                buffers = {0: sz.address, 1: out.address, 2: srcs[0].address, 3: srcs[1].address, 4: srcs[2].address}
                lab.dispatch(nir, header, lab.record(header, lab.Heap(), buffers), (1, 1, 1), (1, 1, 1))
                self.assertEqual([3200], air.unpack('i32', out.bytes()))

        dev_body = """%slice = getelementptr ptr addrspace(1), ptr %arr, i64 1
call void @llvm.memcpy.p1.p0.i64(ptr addrspace(1) %p0, ptr align 8 %slice, i64 16, i1 false)
%r0 = load i64, ptr addrspace(1) %p0"""
        nir, header = lab.compile(air.assemble(air.kernel(dev_body, ['i64'], ['i64'], decls, extra=extra)), lab.COMPUTE)
        dst, out = lab.Buffer(bytes(16)), lab.Buffer(bytes(8))
        srcs = [lab.Buffer(air.pack('i32', [v])) for v in (1, 2, 3)]
        buffers = {0: dst.address, 1: out.address, 2: srcs[0].address, 3: srcs[1].address, 4: srcs[2].address}
        lab.dispatch(nir, header, lab.record(header, lab.Heap(), buffers), (1, 1, 1), (1, 1, 1))
        self.assertEqual([srcs[1].address, srcs[2].address], list(struct.unpack('<2Q', dst.bytes())))

        bad = """%copy = alloca i32
call void @llvm.memcpy.p0.p0.i64(ptr align 4 %copy, ptr align 8 %arr, i64 4, i1 false)
%r0 = load i32, ptr %copy"""
        with self.assertRaisesRegex(lab.Refused, 'partial copy'):
            lab.compile(air.assemble(air.kernel(bad, [], ['i32'], decls, extra=extra)), lab.COMPUTE)


class Accesses(unittest.TestCase):
    """The loads and stores that Apple's own libraries ask of the GPU."""

    def test_elements_that_are_left_out(self):
        """llvm.agx3.load.with.emask and store.with.emask: a thread for every mask, of which the empty one has no memory."""
        for element, lanes in (('i8', 4), ('i16', 4), ('i32', 4), ('i32', 1)):
            with self.subTest(element=element, lanes=lanes):
                vector, name, full = f'<{lanes} x {element}>', f'emask.global.v{lanes}{element}', (1 << lanes) - 1
                text = air.kernel(f'''%mask = trunc i32 %i to i16
%none = icmp eq i32 %i, 0
%from = select i1 %none, ptr addrspace(1) null, ptr addrspace(1) %p0
%to = select i1 %none, ptr addrspace(1) null, ptr addrspace(1) %p1
%x = call {vector} @llvm.agx3.load.with.{name}(ptr addrspace(1) %from, i16 %mask, i16 {full}, i16 {air.stride(element)})
call void @llvm.agx3.store.with.{name}(ptr addrspace(1) %to, {vector} %x0, i16 %mask, i16 {full}, i16 {air.stride(element)})
store {vector} %x, ptr addrspace(1) %p2''', [vector] * 3, [], f'''declare {vector} @llvm.agx3.load.with.{name}(ptr addrspace(1), i16, i16, i16)
declare void @llvm.agx3.store.with.{name}(ptr addrspace(1), {vector}, i16, i16, i16)
''')
                given = list(range(1, (full + 1) * lanes + 1))
                nir, header = lab.compile(air.assemble(text), lab.COMPUTE)
                source, kept, read = (lab.Buffer(air.pack(element, x)) for x in (given, [77] * len(given), [77] * len(given)))
                lab.dispatch(nir, header, lab.record(header, lab.Heap(), {0: source.address, 1: kept.address, 2: read.address}), (1, 1, 1), (full + 1, 1, 1))
                there = [mask >> n & 1 for mask in range(full + 1) for n in range(lanes)]
                self.assertEqual([x * t for x, t in zip(given, there)], air.unpack(element, read.bytes()))
                self.assertEqual([x if t else 77 for x, t in zip(given, there)], air.unpack(element, kept.bytes()))


    def test_a_hint_to_the_caches(self):
        name = '@llvm.agx2.device.load.cachectl.v4i16'
        body = f'''%at = getelementptr i16, ptr addrspace(1) %b, i64 3
%x = call <4 x i16> {name}(ptr addrspace(1) %at, i16 19, i1 false)
store <4 x i16> %x, ptr addrspace(1) %b, align 2
'''
        self.assertEqual([4 | 5 << 16, 6 | 7 << 16, 5 | 6 << 16, 7 | 8 << 16], run(body, [n | n + 1 << 16 for n in (1, 3, 5, 7)], f'declare <4 x i16> {name}(ptr addrspace(1), i16, i1)\n'))


class Pointers(unittest.TestCase):
    def test_past_the_end_of_a_vector(self):
        """OpenGL's shaders name every float of a uniform block as an element of the vector that the block begins with."""
        body = '''%i = load i32, ptr addrspace(1) %b
%n = zext i32 %i to i64
%p = getelementptr <4 x i32>, ptr addrspace(1) %b, i64 0, i64 9
%q = getelementptr <4 x i32>, ptr addrspace(1) %b, i64 0, i64 %n
%r = getelementptr <4 x i32>, ptr addrspace(1) %b, i64 0, i64 2
%v = load i32, ptr addrspace(1) %p
%w = load i32, ptr addrspace(1) %q
%x = load i32, ptr addrspace(1) %r
%s = getelementptr <4 x i32>, ptr addrspace(1) %b, i64 1, i64 1
%t = getelementptr <4 x i32>, ptr addrspace(1) %b, i64 1, i64 6
store i32 %v, ptr addrspace(1) %b
store i32 %w, ptr addrspace(1) %s
store i32 %x, ptr addrspace(1) %t
'''
        self.assertEqual([109, 101, 102, 103, 104, 111, 106, 107, 108, 109, 102, 111], run(body, [11, *range(101, 112)]))

    def test_that_start_before_the_buffer(self):
        """A window over padded data begins ahead of them; only what lies inside is read."""
        body = '''%i = load i32, ptr addrspace(1) %b
%d = sext i32 %i to i64
%before = getelementptr i32, ptr addrspace(1) %b, i64 %d
%near = getelementptr i32, ptr addrspace(1) %before, i64 4
%v = load i32, ptr addrspace(1) %near
br label %loop
loop:
%n = phi i32 [ 0, %0 ], [ %m, %next ]
%p = phi ptr addrspace(1) [ %before, %0 ], [ %q, %next ]
%sum = phi i32 [ %v, %0 ], [ %total, %next ]
%inside = icmp sgt i32 %n, 2
br i1 %inside, label %read, label %next
read:
%x = load i32, ptr addrspace(1) %p
br label %next
next:
%w = phi i32 [ 0, %loop ], [ %x, %read ]
%total = add i32 %sum, %w
%q = getelementptr i32, ptr addrspace(1) %p, i64 1
%m = add i32 %n, 1
%more = icmp slt i32 %m, 6
br i1 %more, label %loop, label %done
done:
%o = getelementptr i32, ptr addrspace(1) %b, i64 5
store i32 %total, ptr addrspace(1) %o
'''
        self.assertEqual([-2, 10, 200, 3000, 0, 3410], run(body, [-2, 10, 200, 3000, 0, 0]))

    def test_back_from_where_the_buffer_is_bound(self):
        body = '''%i = load i32, ptr addrspace(1) %b
%d = sext i32 %i to i64
%p = getelementptr i32, ptr addrspace(1) %b, i64 %d
%v = load i32, ptr addrspace(1) %p
%q = getelementptr i32, ptr addrspace(1) %b, i64 -1
store i32 %v, ptr addrspace(1) %q
'''
        self.assertEqual([40, 50, 40, -3], run(body, [40, 50, 60, -3], at=3))

    def test_back_by_a_signed_four_bit_index(self):
        body = '''%i = load i32, ptr addrspace(1) %b
%n = trunc i32 %i to i4
%d = sext i4 %n to i64
%p = getelementptr i32, ptr addrspace(1) %b, i64 %d
%v = load i32, ptr addrspace(1) %p
store i32 %v, ptr addrspace(1) %b
'''
        self.assertEqual(40, run(body, [40, 15] + [0] * 14 + [99], at=1)[1])

    def test_back_by_a_signed_one_bit_index(self):
        body = '''%i = load i32, ptr addrspace(1) %b
%flag = icmp ne i32 %i, 0
%d = sext i1 %flag to i64
%p = getelementptr i32, ptr addrspace(1) %b, i64 %d
%v = load i32, ptr addrspace(1) %p
store i32 %v, ptr addrspace(1) %b
'''
        self.assertEqual(40, run(body, [40, 1, 99], at=1)[1])

    def test_back_by_records_of_three_words(self):
        body = '''%i = load i32, ptr addrspace(1) %b
%d = sext i32 %i to i64
%p = getelementptr %three, ptr addrspace(1) %b, i64 %d, i32 1
%v = load i32, ptr addrspace(1) %p
store i32 %v, ptr addrspace(1) %b
'''
        self.assertEqual([11, 12, 13, 14, 15, 16, 12], run(body, [11, 12, 13, 14, 15, 16, -2], '%three = type { i32, i32, i32 }\n', at=6))

    def test_to_a_constant_table_or_to_a_buffer(self):
        """%p leads to a table for the first three threads and to a buffer for the others, and each reads another word there."""
        declarations = '''@table = internal addrspace(2) constant [3 x i32] [i32 5, i32 6, i32 7]
@tables = internal addrspace(2) constant [2 x ptr addrspace(2)] [ptr addrspace(2) @table, ptr addrspace(2) null]
declare void @llvm.memcpy.p0.p2.i64(ptr, ptr addrspace(2), i64, i1)
define internal { ptr addrspace(2), i32 } @choose(i1 %one, ptr addrspace(2) %a) {
br i1 %one, label %fixed, label %bound
fixed:
ret { ptr addrspace(2), i32 } { ptr addrspace(2) @table, i32 0 }
bound:
%x = insertvalue { ptr addrspace(2), i32 } undef, ptr addrspace(2) %a, 0
%y = insertvalue { ptr addrspace(2), i32 } %x, i32 0, 1
ret { ptr addrspace(2), i32 } %y
}
'''
        start = '''%x = alloca [2 x ptr addrspace(2)]
%which = udiv i32 %i, 3
%n = urem i32 %i, 3
%fixed = icmp eq i32 %which, 0
%xi = getelementptr [2 x ptr addrspace(2)], ptr %x, i32 0, i32 %which
'''
        read = '''%e = getelementptr i32, ptr addrspace(2) %p, i32 %n
%r0 = load i32, ptr addrspace(2) %e'''
        walk = '''%turn = add i32 %n, 1
br label %each
each:
%p = phi ptr addrspace(2) [ @table, %0 ], [ %next, %each ]
%sum = phi i32 [ 0, %0 ], [ %r0, %each ]
%k = phi i32 [ 0, %0 ], [ %after, %each ]
%v = load i32, ptr addrspace(2) %p
%r0 = add i32 %sum, %v
%after = add i32 %k, 1
%turns = icmp eq i32 %after, %turn
%step = getelementptr i32, ptr addrspace(2) %p, i64 1
%next = select i1 %turns, ptr addrspace(2) %c, ptr addrspace(2) %step
%end = icmp eq i32 %after, 4
br i1 %end, label %done, label %each
done:'''
        each = [5, 6, 7, 21, 22, 23]
        for name, body, want in (
                ('selected', '%p = select i1 %fixed, ptr addrspace(2) @table, ptr addrspace(2) %c\n' + read, each),
                ('returned', '''%s = call { ptr addrspace(2), i32 } @choose(i1 %fixed, ptr addrspace(2) %c)
%p = extractvalue { ptr addrspace(2), i32 } %s, 0
''' + read, each),
                ('kept in memory', '''store ptr addrspace(2) @table, ptr %x
%x1 = getelementptr [2 x ptr addrspace(2)], ptr %x, i32 0, i32 1
store ptr addrspace(2) %c, ptr %x1
%p = load ptr addrspace(2), ptr %xi
''' + read, each),
                ('from the copy of a table', '''call void @llvm.memcpy.p0.p2.i64(ptr align 8 %x, ptr addrspace(2) align 8 @tables, i64 16, i1 false)
%q = load ptr addrspace(2), ptr %xi
%none = icmp eq ptr addrspace(2) %q, null
%p = select i1 %none, ptr addrspace(2) %c, ptr addrspace(2) %q
''' + read, each),
                ('one after the other', walk, [sum(each[:n + 1] + each[3:6 - n]) for n in (0, 1, 2)] * 2)):
            with self.subTest(name):
                text = air.kernel(start + body, [], ['i32'], declarations, extra=[('ptr addrspace(2) %c', '!"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read"')])
                nir, header = lab.compile(air.assemble(text), lab.COMPUTE)
                buffer, results = lab.Buffer(air.pack('i32', [21, 22, 23])), lab.Buffer(bytes(24))
                lab.dispatch(nir, header, lab.record(header, lab.Heap(), {0: results.address, 1: buffer.address}), (1, 1, 1), (6, 1, 1))
                self.assertEqual(want, air.unpack('i32', results.bytes()))

    def test_generic_address_space(self):
        """Generic pointers (addrspace(8)) across private, static/dynamic threadgroup, device, and null: loads, stores, GEP,
        downcasts, memory storage, memcpy/memset, atomics, comparisons, and air.is_*_pointer predicates."""
        declarations = '''@tg = internal addrspace(3) global [4 x i32] undef, align 4
declare i1 @air.is_device_pointer(ptr addrspace(8))
declare i1 @air.is_threadgroup_pointer(ptr addrspace(8))
declare i1 @air.is_thread_pointer(ptr addrspace(8))
declare void @air.wg.barrier(i32, i32)
declare void @llvm.memcpy.p8.p8.i64(ptr addrspace(8), ptr addrspace(8), i64, i1)
declare void @llvm.memset.p8.i64(ptr addrspace(8), i8, i64, i1)

define internal i32 @classify(ptr addrspace(8) %p) noinline {
%d = call i1 @air.is_device_pointer(ptr addrspace(8) %p)
%g = call i1 @air.is_threadgroup_pointer(ptr addrspace(8) %p)
%t = call i1 @air.is_thread_pointer(ptr addrspace(8) %p)
%di = zext i1 %d to i32
%gi = zext i1 %g to i32
%ti = zext i1 %t to i32
%gs = shl i32 %gi, 1
%ds = shl i32 %di, 2
%a = or i32 %ti, %gs
%b = or i32 %a, %ds
ret i32 %b
}

define internal i32 @mutate_and_read(ptr addrspace(8) %p, i32 %delta) noinline {
%p1 = getelementptr i32, ptr addrspace(8) %p, i64 1
%old = load i32, ptr addrspace(8) %p1
%new = add i32 %old, %delta
store i32 %new, ptr addrspace(8) %p1
%back = getelementptr i32, ptr addrspace(8) %p1, i64 -1
%v0 = load i32, ptr addrspace(8) %back
%sum = add i32 %v0, %new
ret i32 %sum
}

define internal i32 @downcast_read(ptr addrspace(8) %p) noinline {
%is_t = call i1 @air.is_thread_pointer(ptr addrspace(8) %p)
br i1 %is_t, label %t, label %not_t
t:
%tp = addrspacecast ptr addrspace(8) %p to ptr
%tv = load i32, ptr %tp
ret i32 %tv
not_t:
%is_g = call i1 @air.is_threadgroup_pointer(ptr addrspace(8) %p)
br i1 %is_g, label %g, label %not_g
g:
%gp = addrspacecast ptr addrspace(8) %p to ptr addrspace(3)
%gv = load i32, ptr addrspace(3) %gp
ret i32 %gv
not_g:
%is_d = call i1 @air.is_device_pointer(ptr addrspace(8) %p)
br i1 %is_d, label %d, label %none
d:
%dp = addrspacecast ptr addrspace(8) %p to ptr addrspace(1)
%dv = load i32, ptr addrspace(1) %dp
ret i32 %dv
none:
ret i32 -1
}
'''
        body = '''%local = alloca [2 x i32], align 4
%l0 = getelementptr [2 x i32], ptr %local, i64 0, i64 0
%l1 = getelementptr [2 x i32], ptr %local, i64 0, i64 1
store i32 10, ptr %l0
store i32 20, ptr %l1
%is0 = icmp eq i32 %i, 0
br i1 %is0, label %init, label %sync
init:
store i32 100, ptr addrspace(3) getelementptr inbounds ([4 x i32], ptr addrspace(3) @tg, i64 0, i64 0)
store i32 200, ptr addrspace(3) getelementptr inbounds ([4 x i32], ptr addrspace(3) @tg, i64 0, i64 1)
store i32 0, ptr addrspace(3) getelementptr inbounds ([4 x i32], ptr addrspace(3) @tg, i64 0, i64 2)
store i32 0, ptr addrspace(3) getelementptr inbounds ([4 x i32], ptr addrspace(3) @tg, i64 0, i64 3)
store i32 1000, ptr addrspace(3) %dyn_tg
%dt1 = getelementptr i32, ptr addrspace(3) %dyn_tg, i64 1
store i32 2000, ptr addrspace(3) %dt1
br label %sync
sync:
call void @air.wg.barrier(i32 2, i32 1)

; Build generic pointers from all 4 sources (including ConstantExpr addrspacecast of @tg) + null.
%gp_priv = addrspacecast ptr %local to ptr addrspace(8)
%gp_dyn = addrspacecast ptr addrspace(3) %dyn_tg to ptr addrspace(8)
%gp_dev = addrspacecast ptr addrspace(1) %dev to ptr addrspace(8)
%slots = alloca [5 x ptr addrspace(8)], align 8
%s0 = getelementptr [5 x ptr addrspace(8)], ptr %slots, i64 0, i64 0
%s1 = getelementptr [5 x ptr addrspace(8)], ptr %slots, i64 0, i64 1
%s2 = getelementptr [5 x ptr addrspace(8)], ptr %slots, i64 0, i64 2
%s3 = getelementptr [5 x ptr addrspace(8)], ptr %slots, i64 0, i64 3
%s4 = getelementptr [5 x ptr addrspace(8)], ptr %slots, i64 0, i64 4
store ptr addrspace(8) %gp_priv, ptr %s0
store ptr addrspace(8) addrspacecast (ptr addrspace(3) getelementptr inbounds ([4 x i32], ptr addrspace(3) @tg, i64 0, i64 0) to ptr addrspace(8)), ptr %s1
store ptr addrspace(8) %gp_dyn, ptr %s2
store ptr addrspace(8) %gp_dev, ptr %s3
store ptr addrspace(8) null, ptr %s4
%si = getelementptr [5 x ptr addrspace(8)], ptr %slots, i64 0, i32 %i
%p = load ptr addrspace(8), ptr %si

; Also verify threadgroup offset 0 != null and post-GEP classify.
%tg_nz = icmp ne ptr addrspace(8) addrspacecast (ptr addrspace(3) @tg to ptr addrspace(8)), null
%c_p = call i32 @classify(ptr addrspace(8) %p)
%p_gep = getelementptr i32, ptr addrspace(8) %p, i64 1
%c_gep = call i32 @classify(ptr addrspace(8) %p_gep)
%is_null = icmp eq ptr addrspace(8) %p, null
%c_ok = select i1 %is_null, i32 %c_p, i32 %c_gep
%nz_bit = select i1 %tg_nz, i32 8, i32 0
%r0 = or i32 %c_ok, %nz_bit

; Load/store + negative GEP + downcast through generic pointer.
br i1 %is_null, label %skip_rw, label %do_rw
do_rw:
%sum = call i32 @mutate_and_read(ptr addrspace(8) %p, i32 5)
%dc = call i32 @downcast_read(ptr addrspace(8) %p)
br label %after_rw
skip_rw:
%dc_null = call i32 @downcast_read(ptr addrspace(8) %p)
br label %after_rw
after_rw:
%r1 = phi i32 [ %sum, %do_rw ], [ -1, %skip_rw ]
%r2 = phi i32 [ %dc, %do_rw ], [ %dc_null, %skip_rw ]

; Generic atomic add on threadgroup (even threads) vs device (odd threads) + generic memcpy/memset.
%odd = trunc i32 %i to i1
%dev_atom = getelementptr i32, ptr addrspace(1) %dev, i64 2
%ga_dev = addrspacecast ptr addrspace(1) %dev_atom to ptr addrspace(8)
%ga = select i1 %odd, ptr addrspace(8) %ga_dev, ptr addrspace(8) addrspacecast (ptr addrspace(3) getelementptr inbounds ([4 x i32], ptr addrspace(3) @tg, i64 0, i64 2) to ptr addrspace(8))
%old_a = atomicrmw add ptr addrspace(8) %ga, i32 1 monotonic
call void @air.wg.barrier(i32 2, i32 1)
%copy_dst = alloca [2 x i32], align 4
%cd = addrspacecast ptr %copy_dst to ptr addrspace(8)
call void @llvm.memset.p8.i64(ptr addrspace(8) align 4 %cd, i8 0, i64 8, i1 false)
br i1 %is_null, label %after_cp, label %do_cp
do_cp:
call void @llvm.memcpy.p8.p8.i64(ptr addrspace(8) align 4 %cd, ptr addrspace(8) align 4 %p, i64 8, i1 false)
br label %after_cp
after_cp:
%c1p = getelementptr [2 x i32], ptr %copy_dst, i64 0, i64 1
%c1 = load i32, ptr %c1p
%tg_cnt = load i32, ptr addrspace(3) getelementptr inbounds ([4 x i32], ptr addrspace(3) @tg, i64 0, i64 2)
%dev_cnt = load i32, ptr addrspace(1) %dev_atom
%cnt = add i32 %tg_cnt, %dev_cnt
%r3 = add i32 %c1, %cnt'''
        source = air.kernel(body, [], ['i32'] * 4, declarations, extra=[
            ('ptr addrspace(1) %dev', '!"air.buffer", !"air.location_index", i32 4, i32 1, !"air.read_write"'),
            ('ptr addrspace(3) %dyn_tg', '!"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write"'),
        ])
        nir, header = lab.compile(air.assemble(source), lab.COMPUTE)
        dev = lab.Buffer(air.pack('i32', [30, 40, 0]))
        out = [lab.Buffer(bytes(20)) for _ in range(4)]
        buffers = {0: out[0].address, 1: out[1].address, 2: out[2].address, 3: out[3].address, 4: dev.address}
        lab.dispatch(nir, header, lab.record(header, lab.Heap(), buffers, threadgroup={0: 16}), (1, 1, 1), (5, 1, 1))
        self.assertEqual([1 | 8, 2 | 8, 2 | 8, 4 | 8, 0 | 8], air.unpack('i32', out[0].bytes()))
        self.assertEqual([35, 305, 3005, 75, -1], air.unpack('i32', out[1].bytes()))
        self.assertEqual([10, 100, 1000, 30, -1], air.unpack('i32', out[2].bytes()))
        # c1 = [25, 205, 2005, 45, 0], cnt = 3 (tg) + 2 (dev) = 5
        self.assertEqual([30, 210, 2010, 50, 5], air.unpack('i32', out[3].bytes()))
        self.assertEqual([30, 45, 2], air.unpack('i32', dev.bytes()))

    def test_generic_aliasing_split_words_and_memmove(self):
        """Writing through a merged generic pointer must be visible to direct reads of local/threadgroup variables, survive two-word round-trips, and handle overlapping memmove."""
        declarations = '''@tg = internal addrspace(3) global i32 undef, align 4
declare void @air.wg.barrier(i32, i32)
declare void @llvm.memmove.p8.p0.i64(ptr addrspace(8), ptr, i64, i1)
define internal void @bump(ptr addrspace(8) %p) noinline {
%v = load i32, ptr addrspace(8) %p
%n = add i32 %v, 4
store i32 %n, ptr addrspace(8) %p
ret void
}
'''
        body = '''%local = alloca i32, align 4
store i32 1, ptr %local
%is0 = icmp eq i32 %i, 0
br i1 %is0, label %init, label %sync
init:
store i32 10, ptr addrspace(3) @tg
br label %sync
sync:
call void @air.wg.barrier(i32 2, i32 1)
%g_loc = addrspacecast ptr %local to ptr addrspace(8)
%g_dev = addrspacecast ptr addrspace(1) %dev to ptr addrspace(8)
%p = select i1 %is0, ptr addrspace(8) %g_loc, ptr addrspace(8) %g_dev
call void @bump(ptr addrspace(8) %p)
; Direct read of %local by its own name after generic write (must be 5 for tid 0, 1 for tid 1).
%r0 = load i32, ptr %local

; Generic write to static @tg followed by direct read of @tg.
%p_tg = select i1 %is0, ptr addrspace(8) addrspacecast (ptr addrspace(3) @tg to ptr addrspace(8)), ptr addrspace(8) %g_dev
call void @bump(ptr addrspace(8) %p_tg)
call void @air.wg.barrier(i32 2, i32 1)
%r1 = load i32, ptr addrspace(3) @tg

; Split generic pointer into two i32 words in device memory, reload, and dereference via inttoptr.
%bits = ptrtoint ptr addrspace(8) %g_loc to i64
%lo = trunc i64 %bits to i32
%hi64 = lshr i64 %bits, 32
%hi = trunc i64 %hi64 to i32
%w0 = getelementptr i32, ptr addrspace(1) %words, i64 0
%w1 = getelementptr i32, ptr addrspace(1) %words, i64 1
br i1 %is0, label %save, label %after_save
save:
store i32 %lo, ptr addrspace(1) %w0
store i32 %hi, ptr addrspace(1) %w1
%rlo = load i32, ptr addrspace(1) %w0
%rhi = load i32, ptr addrspace(1) %w1
%rlo64 = zext i32 %rlo to i64
%rhi64 = zext i32 %rhi to i64
%rhi_sh = shl i64 %rhi64, 32
%rebuilt = or i64 %rlo64, %rhi_sh
%rp = inttoptr i64 %rebuilt to ptr addrspace(8)
%rval = load i32, ptr addrspace(8) %rp
br label %after_save
after_save:
%r2 = phi i32 [ %rval, %save ], [ 0, %sync ]

; Overlapping memmove from concrete private pointer into a merged generic pointer in the same array.
%arr = alloca [4 x i32], align 4
%a0 = getelementptr [4 x i32], ptr %arr, i64 0, i64 0
%a1 = getelementptr [4 x i32], ptr %arr, i64 0, i64 1
%a2 = getelementptr [4 x i32], ptr %arr, i64 0, i64 2
%a3 = getelementptr [4 x i32], ptr %arr, i64 0, i64 3
store i32 11, ptr %a0
store i32 22, ptr %a1
store i32 33, ptr %a2
store i32 44, ptr %a3
%ga1 = addrspacecast ptr %a1 to ptr addrspace(8)
%dst = select i1 %is0, ptr addrspace(8) %ga1, ptr addrspace(8) %g_dev
call void @llvm.memmove.p8.p0.i64(ptr addrspace(8) align 4 %dst, ptr align 4 %a0, i64 12, i1 false)
%m1 = load i32, ptr %a1
%m2 = load i32, ptr %a2
%m3 = load i32, ptr %a3
%s1 = add i32 %m1, %m2
%r3 = add i32 %s1, %m3'''
        source = air.kernel(body, [], ['i32'] * 4, declarations, extra=[
            ('ptr addrspace(1) %dev', '!"air.buffer", !"air.location_index", i32 4, i32 1, !"air.read_write"'),
            ('ptr addrspace(1) %words', '!"air.buffer", !"air.location_index", i32 5, i32 1, !"air.read_write"'),
        ])
        nir, header = lab.compile(air.assemble(source), lab.COMPUTE)
        dev = lab.Buffer(air.pack('i32', [100, 200, 300, 400]))
        words = lab.Buffer(bytes(16))
        out = [lab.Buffer(bytes(8)) for _ in range(4)]
        buffers = {0: out[0].address, 1: out[1].address, 2: out[2].address, 3: out[3].address, 4: dev.address, 5: words.address}
        lab.dispatch(nir, header, lab.record(header, lab.Heap(), buffers), (1, 1, 1), (2, 1, 1))
        self.assertEqual([5, 1], air.unpack('i32', out[0].bytes()))
        self.assertEqual([14, 14], air.unpack('i32', out[1].bytes()))
        self.assertEqual([5, 0], air.unpack('i32', out[2].bytes()))
        # tid 0 shifted [11, 22, 33] up by 1 into a1..a3 -> 11 + 22 + 33 = 66; tid 1 untouched -> 22 + 33 + 44 = 99
        self.assertEqual([66, 99], air.unpack('i32', out[3].bytes()))

    def test_to_variable_arguments(self):
        """They lie in memory as in a structure. @sum adds the 32-bit words at offsets that depend on how many there are."""
        declarations = """declare void @llvm.va_start.p0(ptr)
declare void @llvm.va_end.p0(ptr)
define internal i32 @sum(i32 %count, ...) {
%list = alloca ptr
call void @llvm.va_start.p0(ptr %list)
%first = load ptr, ptr %list
%none = icmp eq i32 %count, 0
br i1 %none, label %done, label %each
each:
%p = phi ptr [ %first, %0 ], [ %next, %each ]
%n = phi i32 [ 0, %0 ], [ %m, %each ]
%s = phi i32 [ 0, %0 ], [ %t, %each ]
%w = load i32, ptr %p
%next = getelementptr i8, ptr %p, i64 8
%a = mul i32 %s, 10
%t = add i32 %a, %w
%m = add i32 %n, 1
%end = icmp eq i32 %m, %count
br i1 %end, label %done, label %each
done:
%r = phi i32 [ 9, %0 ], [ %t, %each ]
call void @llvm.va_end.p0(ptr %list)
ret i32 %r
}
"""
        body = """%i = load i32, ptr addrspace(1) %b
%wide = sext i32 %i to i64
%v0 = insertelement <2 x i32> undef, i32 %i, i32 0
%v = insertelement <2 x i32> %v0, i32 8, i32 1
%x = call i32 (i32, ...) @sum(i32 4, i32 3, i64 %wide, i32 5, <2 x i32> %v)
%y = call i32 (i32, ...) @sum(i32 0)
%z = add i32 %x, %y
store i32 %z, ptr addrspace(1) %b
"""
        self.assertEqual([3454 + 9], run(body, [4], declarations))

    def test_to_what_only_a_condition_makes_readable(self):
        """A reference promises its memory where the function is called, and not in front of the condition, where the GPU reads constants."""
        compile("""%i = load i32, ptr addrspace(1) %b
%some = icmp eq i32 %i, 7
br i1 %some, label %call, label %done
call:
%v = call <4 x i32> @gain(ptr addrspace(2) null)
store <4 x i32> %v, ptr addrspace(1) %b
br label %done
done:
""", """define internal <4 x i32> @gain(ptr addrspace(2) align 16 dereferenceable(1024) %options) {
%at = getelementptr <4 x i32>, ptr addrspace(2) %options, i64 32
%v = load <4 x i32>, ptr addrspace(2) %at, align 16
ret <4 x i32> %v
}
""")

    def test_in_a_constant_table(self):
        """Shapes that name their points, one of which names the next: reached with an index that only the GPU knows."""
        tables = '''%shape = type { i32, ptr addrspace(2), ptr addrspace(2) }
@line = internal addrspace(2) constant [2 x i32] [i32 5, i32 6]
@square = internal addrspace(2) constant [4 x i32] [i32 11, i32 12, i32 13, i32 14]
@shapes = internal addrspace(2) constant [3 x %shape] [
%shape { i32 2, ptr addrspace(2) @line, ptr addrspace(2) getelementptr ([3 x %shape], ptr addrspace(2) @shapes, i64 0, i64 1) },
%shape { i32 3, ptr addrspace(2) getelementptr ([4 x i32], ptr addrspace(2) @square, i64 0, i64 1), ptr addrspace(2) null }, %shape zeroinitializer]
'''
        source = '''%i = load i32, ptr addrspace(1) %b
%o = getelementptr i32, ptr addrspace(1) %b, i64 1
%n = load i32, ptr addrspace(1) %o
%s = getelementptr [3 x %shape], ptr addrspace(2) @shapes, i32 0, i32 %i
%nextAt = getelementptr %shape, ptr addrspace(2) %s, i32 0, i32 2
%next = load ptr addrspace(2), ptr addrspace(2) %nextAt
%last = icmp eq ptr addrspace(2) %next, null
%t = select i1 %last, ptr addrspace(2) %s, ptr addrspace(2) %next
%whole = load %shape, ptr addrspace(2) %t
%points = extractvalue %shape %whole, 1
%none = icmp eq ptr addrspace(2) %points, null
br i1 %none, label %store, label %read
read:
%p = getelementptr i32, ptr addrspace(2) %points, i32 %n
%v = load i32, ptr addrspace(2) %p
br label %store
store:
%r = phi i32 [ 0, %0 ], [ %v, %read ]
store i32 %r, ptr addrspace(1) %b
'''
        for i, n, want in ((0, 0, 12), (0, 2, 14), (1, 1, 13), (2, 0, 0)):
            self.assertEqual([want, n], run(source, [i, n], tables))
        first = '''%s = getelementptr [3 x %shape], ptr addrspace(2) @shapes, i32 0, i32 0, i32 1
%points = load ptr addrspace(2), ptr addrspace(2) %s
%p = getelementptr i32, ptr addrspace(2) %points, i32 1
%v = load i32, ptr addrspace(2) %p
store i32 %v, ptr addrspace(1) %b
'''
        self.assertEqual([6], run(first, [0], tables))
        with self.assertRaisesRegex(lab.Refused, 'address of callee'):
            compile('''%f = load ptr, ptr addrspace(2) @functions
store i32 1, ptr addrspace(1) %b
''', 'declare void @callee()\n@functions = internal addrspace(2) constant [1 x ptr] [ptr @callee]\n')

    def test_to_a_constant_table_is_not_null(self):
        source = '''%i = load i32, ptr addrspace(1) %b
%first = icmp eq i32 %i, 0
%p = select i1 %first, ptr addrspace(2) @table, ptr addrspace(2) null
%none = icmp eq ptr addrspace(2) %p, null
%r = select i1 %none, i32 2, i32 1
store i32 %r, ptr addrspace(1) %b
'''
        self.assertEqual([[1], [2]], [run(source, [i], '@table = internal addrspace(2) constant [2 x i32] [i32 5, i32 6]\n') for i in (0, 1)])

    def test_of_a_variable_is_not_null(self):
        source = '''%x = alloca i32
store i32 1, ptr %x
call void @seven(ptr %x)
%v = load i32, ptr %x
store i32 %v, ptr addrspace(1) %b
'''
        self.assertEqual([7], run(source, [0], '''define internal void @seven(ptr %p) noinline {
%none = icmp eq ptr %p, null
br i1 %none, label %end, label %write
write:
store i32 7, ptr %p
br label %end
end:
ret void
}
'''))

    def test_to_floats_written_as_integers(self):
        body = '''%x = alloca [4 x float]
br label %fill
fill:
%i = phi i32 [0, %0], [%n, %fill]
%from = getelementptr i32, ptr addrspace(1) %b, i32 %i
%v = load i32, ptr addrspace(1) %from
%to = getelementptr [4 x float], ptr %x, i32 0, i32 %i
store i32 %v, ptr %to
%n = add i32 %i, 1
%more = icmp ult i32 %n, 4
br i1 %more, label %fill, label %sum, !llvm.loop !90
sum:
%last = getelementptr [4 x float], ptr %x, i32 0, i32 3
%f = load float, ptr %last
%twice = fadd float %f, %f
store float %twice, ptr addrspace(1) %b
'''
        self.assertEqual([0x41000000, 0, 0, 0x40800000], run(body, [0, 0, 0, 0x40800000], '!90 = distinct !{!90, !{!"llvm.loop.unroll.full"}}\n'))

    def test_by_lanes_counted_through_an_array_of_vectors(self):
        body = '''%x = alloca [2 x <2 x float>]
%first = load <2 x float>, ptr addrspace(1) %b
store <2 x float> %first, ptr %x
%rest = getelementptr <2 x float>, ptr addrspace(1) %b, i32 1
%second = load <2 x float>, ptr addrspace(1) %rest
%upper = getelementptr [2 x <2 x float>], ptr %x, i32 0, i32 1
store <2 x float> %second, ptr %upper
br label %each
each:
%i = phi i32 [0, %0], [%n, %each]
%lane = getelementptr [2 x <2 x float>], ptr %x, i32 0, i32 0, i32 %i
%v = load float, ptr %lane
%more = fadd float %v, 1.0
store float %more, ptr %lane
%n = add i32 %i, 1
%again = icmp ult i32 %n, 4
br i1 %again, label %each, label %done
done:
%low = load <2 x float>, ptr %x
%high = load <2 x float>, ptr %upper
%last = getelementptr [2 x <2 x float>], ptr %x, i32 0, i32 0, i32 3
%l = load float, ptr %last
%sum = insertelement <2 x float> %high, float %l, i32 0
store <2 x float> %low, ptr addrspace(1) %b
store <2 x float> %sum, ptr addrspace(1) %rest
'''
        floats = lambda *x: list(struct.unpack(f'<{len(x)}I', struct.pack(f'<{len(x)}f', *x)))
        self.assertEqual(floats(2, 3, 5, 5), run(body, floats(1, 2, 3, 4)))

    def test_into_variables_make_the_same_code_every_time(self):
        source = '%i = load i32, ptr addrspace(1) %b\n' + ''.join(f'''%x{n} = alloca [{n + 2} x i32]
%p{n} = getelementptr i8, ptr %x{n}, i32 %i
store i32 {n}, ptr %p{n}
%v{n} = load i32, ptr %x{n}
%o{n} = getelementptr i32, ptr addrspace(1) %b, i32 {n}
store i32 %v{n}, ptr addrspace(1) %o{n}
''' for n in range(8))
        self.assertEqual(1, len({compile(source)[0] for _ in range(8)}))


class Addresses(unittest.TestCase):
    def shader(self, loops, values, sums, shift, out_of_loops=True):
        """Loops one after the other, of %w turns: each hands every value to the one before it, and the last gets four times the first. They
        start with %a, which is a multiple of four when shift is 2. Then sums of the first value, or of %a, that are made multiples of four,
        with a multiplication after each."""
        text, before, held = f'%w = load i32, ptr addrspace(1) %b\n%a = shl i32 %w, {shift}\nbr label %loop0\n', '%0', ['%a'] * values
        for l in range(loops):
            now = [f'%x{l}.{k}' for k in range(values)]
            text += f'loop{l}:\n%n{l} = phi i32 [ 0, {before} ], [ %m{l}, %turn{l} ]\n'
            text += ''.join(f'{x} = phi i32 [ {was}, {before} ], [ {then}, %turn{l} ]\n' for x, was, then in zip(now, held, [*now[1:], f'%y{l}']))
            text += f'''%c{l} = icmp ult i32 %n{l}, %w
br i1 %c{l}, label %turn{l}, label %loop{l + 1}
turn{l}:
%m{l} = add i32 %n{l}, 1
%y{l} = shl i32 {now[0]}, 2
br label %loop{l}
'''
            before, held = f'%loop{l}', now
        text, last = text + f'loop{loops}:\n', held[0]
        for n in range(sums):
            text += f'''%p{n} = add i32 {held[0] if out_of_loops else '%a'}, {4 * n + 3}
%q{n} = and i32 %p{n}, -4
%r{n} = mul i32 {last}, 4
%s{n} = xor i32 %r{n}, %q{n}
'''
            last = f'%s{n}'
        return text + f'store i32 {last}, ptr addrspace(1) %b\n'

    def test_out_of_loops(self):
        """The sums need no mask when the first value is a multiple of four, and need it otherwise."""
        for turns, shift in itertools.product((0, 1, 7), (0, 2)):
            with self.subTest(turns=turns, shift=shift):
                x = [turns << shift] * 5
                for _ in range(3 * turns):
                    x = [*x[1:], x[0] << 2]
                want = x[0]
                for n in range(6):
                    want = 4 * want ^ (x[0] + 4 * n + 3 & -4)
                self.assertEqual([want], run(self.shader(3, 5, 6, shift), [turns]))

    def test_out_of_loops_compile_as_fast_as_others(self):
        """Mesa's nir_opt_algebraic went through all the loops again for each sum, as each replacement made it forget them."""
        took = []
        for out_of_loops in (False, True):
            # Zero in the end: with nothing left for the back end, its time does not hide the difference.
            body = self.shader(60, 60, 1000, 2, out_of_loops).replace('store i32 %s999', '%zero = and i32 %s999, 0\nstore i32 %zero')
            start = time.process_time()
            compile(body)
            took.append(time.process_time() - start)
        self.assertLess(took[1], 2 * took[0])


class ThreadLocals(unittest.TestCase):
    def test_belong_to_one_thread_of_one_dispatch(self):
        """Every thread finds the initializer, and later, in another function, what it wrote itself."""
        nir, header = lab.compile(air.assemble('''@own = internal thread_local global [2 x i32] [i32 7, i32 9], align 4
declare void @air.wg.barrier(i32, i32) convergent
define internal i32 @last() noinline {
%p = getelementptr [2 x i32], ptr @own, i32 0, i32 1
%v = load i32, ptr %p
ret i32 %v
}
define void @test(ptr addrspace(1) %b, i32 %i) {
%n = shl i32 %i, 1
%first = getelementptr i32, ptr addrspace(1) %b, i32 %n
%second = getelementptr i32, ptr addrspace(1) %first, i32 1
%was = call i32 @last()
store i32 %was, ptr addrspace(1) %first
%own = getelementptr [2 x i32], ptr @own, i32 0, i32 1
store i32 %i, ptr %own
call void @air.wg.barrier(i32 1, i32 1)
%is = call i32 @last()
store i32 %is, ptr addrspace(1) %second
ret void
}
!air.kernel = !{!0}
!0 = !{ptr @test, !{}, !1}
!1 = !{!{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write"}, !{i32 1, !"air.thread_position_in_grid"}}
'''), lab.COMPUTE)
        for _ in range(2):
            memory = lab.Buffer(bytes(8 * 64))
            lab.dispatch(nir, header, lab.record(header, lab.Heap(), {0: memory.address}), (2, 1, 1), (32, 1, 1))
            self.assertEqual([(9, i) for i in range(64)], list(struct.iter_unpack('<2i', memory.bytes())))


class Unrolling(unittest.TestCase):
    """Constant-count loops over private variables whose bodies exceed LLVM's default threshold."""

    def heavy_body(self, seed, steps=140, tag='h'):
        """Loop-variant live arithmetic exceeding LLVM's default O2 unroll threshold (150)."""
        lines, acc = [], seed
        for n in range(steps):
            lines.append(f'%{tag}{n} = xor i32 {acc}, {(n + 1) * 0x9e3779b1 & 0x7fffffff}\n%{tag}g{n} = mul i32 %{tag}{n}, 3\n')
            acc = f'%{tag}g{n}'
        return ''.join(lines), acc

    def nested_pair_shader(self, loop_md='', extra_in_loop='', extra_before='', extra_after=''):
        """An alloca i64 indexed as [2 x float] by an inner 2-turn loop inside a runtime loop (how Apple's front end lowers float sum[2] = {0})."""
        work, acc = self.heavy_body('%seed')
        md = ', !llvm.loop !90' if loop_md else ''
        return f'''%x = alloca i64, align 8
store i64 0, ptr %x, align 8
%in = load i32, ptr addrspace(1) %b
%o1 = getelementptr i32, ptr addrspace(1) %b, i64 1
%nb = load i32, ptr addrspace(1) %o1
{extra_before}br label %outer
outer:
%ib = phi i32 [ 0, %0 ], [ %ibn, %outer_end ]
br label %loop
loop:
%row = phi i64 [ 0, %outer ], [ %next, %loop ]
%rp = getelementptr i32, ptr addrspace(1) %b, i64 %row
%rv = load i32, ptr addrspace(1) %rp
%seed = xor i32 %rv, %ib
{work}%f = sitofp i32 {acc} to float
%add = uitofp i64 %row to float
%val = fadd float %f, %add
%slot = getelementptr inbounds [2 x float], ptr %x, i64 0, i64 %row
%old = load float, ptr %slot, align 4
%sum = fadd float %old, %val
store float %sum, ptr %slot, align 4
{extra_in_loop}%next = add nuw nsw i64 %row, 1
%more = icmp ult i64 %next, 2
br i1 %more, label %loop, label %outer_end{md}
outer_end:
%ibn = add nsw i32 %ib, 1
%omore = icmp slt i32 %ibn, %nb
br i1 %omore, label %outer, label %done
done:
%p1 = getelementptr inbounds [2 x float], ptr %x, i64 0, i64 1
%r0 = load float, ptr %x, align 4
%r1 = load float, ptr %p1, align 4
%i0 = bitcast float %r0 to i32
%i1 = bitcast float %r1 to i32
{extra_after}store i32 %i0, ptr addrspace(1) %b
store i32 %i1, ptr addrspace(1) %o1
''', loop_md

    def test_unannotated_loop_over_private_array_unrolls(self):
        plain, _ = self.nested_pair_shader()
        disabled, md_dis = self.nested_pair_shader('!90 = distinct !{!90, !{!"llvm.loop.unroll.disable"}}\n')
        forced, md = self.nested_pair_shader('!90 = distinct !{!90, !{!"llvm.loop.unroll.full"}}\n')
        self.assertNotEqual(list(compile(plain)[1].codeBytes), list(compile(disabled, md_dis)[1].codeBytes))
        self.assertEqual(list(compile(plain)[1].codeBytes), list(compile(forced, md)[1].codeBytes))

    def test_unrolls_private_loop_alongside_runtime_indexed_array(self):
        """Unrolling duplicates a runtime-indexed alloca GEP inside the loop, yet still eliminates one private alloca."""
        setup = '''%tbl = alloca [4 x i32], align 16
%t0 = getelementptr [4 x i32], ptr %tbl, i64 0, i64 0
%t1 = getelementptr [4 x i32], ptr %tbl, i64 0, i64 1
%t2 = getelementptr [4 x i32], ptr %tbl, i64 0, i64 2
%t3 = getelementptr [4 x i32], ptr %tbl, i64 0, i64 3
store i32 10, ptr %t0
store i32 20, ptr %t1
store i32 30, ptr %t2
store i32 40, ptr %t3
%idx = and i32 %in, 3
'''
        in_loop = '''%tp = getelementptr [4 x i32], ptr %tbl, i32 0, i32 %idx
%tv = load i32, ptr %tp
%tf = sitofp i32 %tv to float
%s2 = fadd float %sum, %tf
store float %s2, ptr %slot, align 4
'''
        plain, _ = self.nested_pair_shader('', in_loop, setup)
        disabled, md_dis = self.nested_pair_shader('!90 = distinct !{!90, !{!"llvm.loop.unroll.disable"}}\n', in_loop, setup)
        forced, md = self.nested_pair_shader('!90 = distinct !{!90, !{!"llvm.loop.unroll.full"}}\n', in_loop, setup)
        self.assertNotEqual(list(compile(plain)[1].codeBytes), list(compile(disabled, md_dis)[1].codeBytes))
        self.assertEqual(list(compile(plain)[1].codeBytes), list(compile(forced, md)[1].codeBytes))

    def test_runtime_loop_does_not_block_private_loop_unroll(self):
        """An ordinary runtime i32 loop indexing an alloca must not blow the instruction budget for a constant-count loop."""
        setup = '''%tbl = alloca [4 x i32], align 16
br label %rt
rt:
%k = phi i32 [ 0, %0 ], [ %kn, %rt ]
%km = and i32 %k, 3
%tp = getelementptr [4 x i32], ptr %tbl, i32 0, i32 %km
store i32 %k, ptr %tp
%kn = add nsw i32 %k, 1
%rmore = icmp slt i32 %kn, %nb
br i1 %rmore, label %rt, label %after_rt
after_rt:
'''
        after = '''%tl = getelementptr [4 x i32], ptr %tbl, i32 0, i32 0
%tv = load i32, ptr %tl
%i0b = add i32 %i0, %tv
'''
        plain, _ = self.nested_pair_shader('', '', setup, after)
        disabled, md_dis = self.nested_pair_shader('!90 = distinct !{!90, !{!"llvm.loop.unroll.disable"}}\n', '', setup, after)
        forced, md = self.nested_pair_shader('!90 = distinct !{!90, !{!"llvm.loop.unroll.full"}}\n', '', setup, after)
        # Replace outer phi predecessor %0 with %after_rt in the generated IR.
        plain = plain.replace('%ib = phi i32 [ 0, %0 ]', '%ib = phi i32 [ 0, %after_rt ]').replace('store i32 %i0,', 'store i32 %i0b,')
        disabled = disabled.replace('%ib = phi i32 [ 0, %0 ]', '%ib = phi i32 [ 0, %after_rt ]').replace('store i32 %i0,', 'store i32 %i0b,')
        forced = forced.replace('%ib = phi i32 [ 0, %0 ]', '%ib = phi i32 [ 0, %after_rt ]').replace('store i32 %i0,', 'store i32 %i0b,')
        self.assertNotEqual(list(compile(plain)[1].codeBytes), list(compile(disabled, md_dis)[1].codeBytes))
        self.assertEqual(list(compile(plain)[1].codeBytes), list(compile(forced, md)[1].codeBytes))

    def test_respects_unroll_disable_and_count_pragmas(self):
        """Explicit unroll.disable and partial unroll.count metadata are not overwritten by llvm.loop.unroll.full."""
        work, acc = self.heavy_body('%seed')

        def quad_shader(md=''):
            lmd = ', !llvm.loop !90' if md else ''
            return f'''%x = alloca [2 x i64], align 16
store [2 x i64] zeroinitializer, ptr %x, align 16
%in = load i32, ptr addrspace(1) %b
%o1 = getelementptr i32, ptr addrspace(1) %b, i64 1
%nb = load i32, ptr addrspace(1) %o1
br label %outer
outer:
%ib = phi i32 [ 0, %0 ], [ %ibn, %outer_end ]
br label %loop
loop:
%row = phi i64 [ 0, %outer ], [ %next, %loop ]
%rp = getelementptr i32, ptr addrspace(1) %b, i64 %row
%rv = load i32, ptr addrspace(1) %rp
%seed = xor i32 %rv, %ib
{work}%f = sitofp i32 {acc} to float
%slot = getelementptr inbounds [4 x float], ptr %x, i64 0, i64 %row
%old = load float, ptr %slot, align 4
%sum = fadd float %old, %f
store float %sum, ptr %slot, align 4
%next = add nuw nsw i64 %row, 1
%more = icmp ult i64 %next, 4
br i1 %more, label %loop, label %outer_end{lmd}
outer_end:
%ibn = add nsw i32 %ib, 1
%omore = icmp slt i32 %ibn, %nb
br i1 %omore, label %outer, label %done
done:
%p1 = getelementptr inbounds [4 x float], ptr %x, i64 0, i64 1
%p2 = getelementptr inbounds [4 x float], ptr %x, i64 0, i64 2
%p3 = getelementptr inbounds [4 x float], ptr %x, i64 0, i64 3
%r0 = load float, ptr %x, align 4
%r1 = load float, ptr %p1, align 4
%r2 = load float, ptr %p2, align 4
%r3 = load float, ptr %p3, align 4
%s01 = fadd float %r0, %r1
%s23 = fadd float %r2, %r3
%sall = fadd float %s01, %s23
%i0 = bitcast float %sall to i32
store i32 %i0, ptr addrspace(1) %b
''', md

        plain, _ = quad_shader()
        disabled, md_dis = quad_shader('!90 = distinct !{!90, !{!"llvm.loop.unroll.disable"}}\n')
        counted, md_cnt = quad_shader('!90 = distinct !{!90, !{!"llvm.loop.unroll.count", i32 2}}\n')
        forced, md_full = quad_shader('!90 = distinct !{!90, !{!"llvm.loop.unroll.full"}}\n')
        self.assertEqual(list(compile(plain)[1].codeBytes), list(compile(forced, md_full)[1].codeBytes))
        self.assertNotEqual(list(compile(plain)[1].codeBytes), list(compile(disabled, md_dis)[1].codeBytes))
        # Partial unroll_count(2) on a 4-trip loop must not be upgraded to full unroll.
        self.assertNotEqual(list(compile(counted, md_cnt)[1].codeBytes), list(compile(forced, md_full)[1].codeBytes))

    def test_respects_instruction_budget_and_keeps_smaller_candidate(self):
        """An oversized candidate (> kMostInstructions) is skipped without blocking a small constant-count loop."""
        big_work, big_acc = self.heavy_body('%bseed', steps=140, tag='bh')
        small_work, small_acc = self.heavy_body('%sseed', steps=140, tag='sh')

        def budget_shader(small_md='', big_md=''):
            s_md = ', !llvm.loop !90' if small_md else ''
            b_md = ', !llvm.loop !91' if big_md else ''
            decls = small_md + big_md
            return f'''%big = alloca [32 x i64], align 16
%small = alloca i64, align 8
call void @llvm.memset.p0.i64(ptr align 16 %big, i8 0, i64 256, i1 false)
store i64 0, ptr %small, align 8
%in = load i32, ptr addrspace(1) %b
%o1 = getelementptr i32, ptr addrspace(1) %b, i64 1
%nb = load i32, ptr addrspace(1) %o1
br label %outer
outer:
%ib = phi i32 [ 0, %0 ], [ %ibn, %outer_end ]
br label %bigloop
bigloop:
%j = phi i64 [ 0, %outer ], [ %jn, %bigloop ]
%j32 = trunc i64 %j to i32
%bseed = xor i32 %in, %j32
{big_work}%bf = sitofp i32 {big_acc} to float
%bslot = getelementptr inbounds [64 x float], ptr %big, i64 0, i64 %j
%bold = load float, ptr %bslot, align 4
%bsum = fadd float %bold, %bf
store float %bsum, ptr %bslot, align 4
%jn = add nuw nsw i64 %j, 1
%bmore = icmp ult i64 %jn, 64
br i1 %bmore, label %bigloop, label %smallloop{b_md}
smallloop:
%row = phi i64 [ 0, %bigloop ], [ %next, %smallloop ]
%rp = getelementptr i32, ptr addrspace(1) %b, i64 %row
%rv = load i32, ptr addrspace(1) %rp
%sseed = xor i32 %rv, %ib
{small_work}%sf = sitofp i32 {small_acc} to float
%sslot = getelementptr inbounds [2 x float], ptr %small, i64 0, i64 %row
%sold = load float, ptr %sslot, align 4
%ssum = fadd float %sold, %sf
store float %ssum, ptr %sslot, align 4
%next = add nuw nsw i64 %row, 1
%smore = icmp ult i64 %next, 2
br i1 %smore, label %smallloop, label %outer_end{s_md}
outer_end:
%ibn = add nsw i32 %ib, 1
%omore = icmp slt i32 %ibn, %nb
br i1 %omore, label %outer, label %done
done:
%sp1 = getelementptr inbounds [2 x float], ptr %small, i64 0, i64 1
%bp63 = getelementptr inbounds [64 x float], ptr %big, i64 0, i64 63
%r0 = load float, ptr %small, align 4
%r1 = load float, ptr %sp1, align 4
%b0 = load float, ptr %big, align 4
%b63 = load float, ptr %bp63, align 4
%s01 = fadd float %r0, %r1
%b063 = fadd float %b0, %b63
%tot = fadd float %s01, %b063
%i0 = bitcast float %tot to i32
store i32 %i0, ptr addrspace(1) %b
''', decls

        plain, d_plain = budget_shader()
        both_disabled, d_both = budget_shader('!90 = distinct !{!90, !{!"llvm.loop.unroll.disable"}}\n',
                                              '!91 = distinct !{!91, !{!"llvm.loop.unroll.disable"}}\n')
        big_disabled, d_big = budget_shader('', '!91 = distinct !{!91, !{!"llvm.loop.unroll.disable"}}\n')
        # Small 2-trip loop unrolls, oversized 64-trip loop (> 8192 IR instructions) does not.
        self.assertNotEqual(list(compile(plain, d_plain)[1].codeBytes), list(compile(both_disabled, d_both)[1].codeBytes))
        self.assertEqual(list(compile(plain, d_plain)[1].codeBytes), list(compile(big_disabled, d_big)[1].codeBytes))

    def test_leaves_room_for_marked_loops(self):
        """The marked loop takes 6400 of the 8192 instructions, wherever it stands. The other would take 2000."""
        marked, last = self.heavy_body('%mword', steps=50, tag='m')
        other, sum_ = self.heavy_body('%oword', steps=500, tag='o')

        def shader(first, second, options):
            loops = {'m': (64, marked, last, '!90'), 'o': (2, other, sum_, '!91')}
            text, before = '''%mx = alloca [32 x i64]
%ox = alloca i64
call void @llvm.memset.p0.i64(ptr %mx, i8 0, i64 256, i1 false)
call void @llvm.memset.p0.i64(ptr %ox, i8 0, i64 8, i1 false)
%word = load i32, ptr addrspace(1) %b
br label %turn
turn:
%t = phi i32 [ 0, %0 ], [ %tnext, %end ]
br label %''' + first + '\n', '%turn'
            for name, after in ((first, second), (second, 'end')):
                turns, work, value, option = loops[name]
                text += f'''{name}:
%{name}i = phi i32 [ 0, {before} ], [ %{name}next, %{name} ]
%{name}word = add i32 %t, %{name}i
{work}%{name}slot = getelementptr [{turns} x i32], ptr %{name}x, i32 0, i32 %{name}i
%{name}old = load i32, ptr %{name}slot
%{name}sum = add i32 %{name}old, {value}
store i32 %{name}sum, ptr %{name}slot
%{name}next = add nuw nsw i32 %{name}i, 1
%{name}more = icmp ult i32 %{name}next, {turns}
br i1 %{name}more, label %{name}, label %{after}{f', !llvm.loop {option}' if option in options else ''}
'''
                before = f'%{name}'
            return text + '''end:
%tnext = add i32 %t, 1
%tmore = icmp ult i32 %tnext, %word
br i1 %tmore, label %turn, label %done
done:
%mlast = getelementptr [64 x i32], ptr %mx, i32 0, i32 63
%olast = getelementptr [2 x i32], ptr %ox, i32 0, i32 1
%mv = load i32, ptr %mlast
%ov = load i32, ptr %olast
%all = add i32 %mv, %ov
store i32 %all, ptr addrspace(1) %b
''', options

        full = '!90 = distinct !{!90, !{!"llvm.loop.unroll.full"}}\n'
        for order in ('mo', 'om'):
            with self.subTest(order=order):
                sizes = [compile(*shader(*order, full + option))[1].codeBytes[0] for option in ('', '!91 = distinct !{!91, !{!"llvm.loop.unroll.disable"}}\n')]
                self.assertEqual(*sizes)

    def test_skipped_retry_does_not_mutate_takes_commands_module(self):
        """When retry unrolls a forced loop without eliminating any indexed alloca, codeBytes[1] must still match the unmutated module."""
        work, acc = self.heavy_body('%sseed', steps=140, tag='ch')

        def make_ir(small_md=''):
            lmd = ', !llvm.loop !90' if small_md else ''
            return air.assemble(f'''{DECLARATIONS}{small_md}
define void @test(ptr addrspace(1) %b) {{
%tbl = alloca [4 x i32], align 16
call void @llvm.memset.p0.i64(ptr align 16 %tbl, i8 0, i64 16, i1 false)
%in = load i32, ptr addrspace(1) %b
%o1 = getelementptr i32, ptr addrspace(1) %b, i64 1
%nb = load i32, ptr addrspace(1) %o1
%idx = and i32 %in, 3
%tp = getelementptr [4 x i32], ptr %tbl, i32 0, i32 %idx
store i32 %in, ptr %tp
br label %outer
outer:
%ib = phi i32 [ 0, %0 ], [ %ibn, %outer_end ]
%oacc = phi i32 [ %in, %0 ], [ %anext, %outer_end ]
br label %small
small:
%i = phi i32 [ 0, %outer ], [ %inext, %small ]
%acc = phi i32 [ %oacc, %outer ], [ %anext, %small ]
%sseed = xor i32 %acc, %i
{work}%anext = xor i32 {acc}, %ib
%inext = add nuw nsw i32 %i, 1
%more = icmp ult i32 %inext, 2
br i1 %more, label %small, label %outer_end{lmd}
outer_end:
%ibn = add nsw i32 %ib, 1
%omore = icmp slt i32 %ibn, %nb
br i1 %omore, label %outer, label %done
done:
%tv = load i32, ptr %tp
%res = add i32 %anext, %tv
store i32 %res, ptr addrspace(1) %b
ret void
}}
!air.kernel = !{{!0}}
!0 = !{{ptr @test, !{{}}, !{{!{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write"}}}}}}
''')

        _, full_hdr = lab.compile(make_ir('!90 = distinct !{!90, !{!"llvm.loop.unroll.full"}}\n'), lab.COMPUTE, takes_commands=True)
        _, dis_hdr = lab.compile(make_ir('!90 = distinct !{!90, !{!"llvm.loop.unroll.disable"}}\n'), lab.COMPUTE, takes_commands=True)
        self.assertEqual(full_hdr.codeBytes[0], dis_hdr.codeBytes[0])
        self.assertEqual(full_hdr.codeBytes[1], dis_hdr.codeBytes[1])

    def test_what_is_refused_unrolled_compiles_as_it_is(self):
        """The three bytes written at once become an integer of 24 bits when the variable goes, which the compiler has no conversion to."""
        work, acc = self.heavy_body('%seed')
        body = f'''%x = alloca i64, align 8
store i64 0, ptr %x
%three = load <3 x i8>, ptr addrspace(1) %b
%o1 = getelementptr i32, ptr addrspace(1) %b, i64 1
%turns = load i32, ptr addrspace(1) %o1
br label %outer
outer:
%turn = phi i32 [ 0, %0 ], [ %after, %end ]
br label %loop
loop:
%row = phi i64 [ 0, %outer ], [ %next, %loop ]
%rp = getelementptr i32, ptr addrspace(1) %b, i64 %row
%word = load i32, ptr addrspace(1) %rp
%seed = xor i32 %word, %turn
{work}%byte = trunc i32 {acc} to i8
%at = add i64 %row, 3
%slot = getelementptr i8, ptr %x, i64 %at
%old = load i8, ptr %slot
%sum = add i8 %old, %byte
store i8 %sum, ptr %slot
%next = add nuw nsw i64 %row, 1
%more = icmp ult i64 %next, 2
br i1 %more, label %loop, label %end, !llvm.loop !90
end:
%after = add i32 %turn, 1
%again = icmp slt i32 %after, %turns
br i1 %again, label %outer, label %done
done:
store <3 x i8> %three, ptr %x
%all = load i64, ptr %x
store i64 %all, ptr addrspace(1) %b
'''
        disabled, forced = (run(body, [0x11223344, 7], f'!90 = distinct !{{!90, !{{!"llvm.loop.unroll.{option}"}}}}\n') for option in ('disable', 'full'))
        self.assertEqual(disabled, forced)


if __name__ == '__main__':
    unittest.main()
