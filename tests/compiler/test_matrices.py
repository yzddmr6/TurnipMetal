# SPDX-License-Identifier: BSD-2-Clause-Patent
"""The matrices that a simdgroup of 32 threads holds together, against plain ones worked out here."""
import itertools
import random
import struct
import unittest

import air
import lab

LETTERS = {'float': 'f32', 'half': 'f16', 'bfloat': 'bf16'}
SMALL = '<2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer'         # eight elements in a row, from the first
# What MLX's and MPS's kernels take a thread's row and first column to be.
PLACE = '''%half = lshr i32 %lane, 1
%low = and i32 %half, 3
%fourth = lshr i32 %lane, 2
%high = and i32 %fourth, 4
%row = or i32 %low, %high
%eighth = and i32 %half, 4
%double = shl i32 %lane, 1
%beside = and i32 %double, 2
%column = or i32 %eighth, %beside
'''


def pack(t, values):
    if t == 'bfloat':
        return b''.join(struct.pack('<f', x)[2:] for x in values)
    return air.pack(t, values)


def unpack(t, data):
    if t == 'bfloat':
        return [struct.unpack('<f', bytes(2) + data[i:i + 2])[0] for i in range(0, len(data), 2)]
    return air.unpack(t, data)


def load(t, space=1):
    return f'@air.simdgroup_matrix_8x8_load.v64{LETTERS[t]}.p{space}{LETTERS[t]}'


def store(t):
    return f'@air.simdgroup_matrix_8x8_store.v64{LETTERS[t]}.p1{LETTERS[t]}'


def product(*types):
    return '@air.simdgroup_matrix_8x8_multiply_accumulate.' + '.'.join('v64' + LETTERS[t] for t in types)


def declare(*types):
    three = '<2 x i64>, <2 x i64>, <2 x i64>'
    return ''.join(f'declare <64 x {t}> {load(t)}(ptr addrspace(1), {three})\ndeclare void {store(t)}(<64 x {t}>, ptr addrspace(1), {three})\n' for t in types)


def declare_product(result, a, b, c):
    return f'declare <64 x {result}> {product(result, a, b, c)}(<64 x {a}>, <64 x {b}>, <64 x {c}>)\n'


def whole(seed, count=64):
    """Numbers so small that a sum of eight products is exact in every type."""
    return random.Random(seed).choices([float(n) for n in range(-4, 5)], k=count)


def sums(a, b, c, size=8):
    return [c[size * i + j] + sum(a[size * i + k] * b[size * k + j] for k in range(size)) for i in range(size) for j in range(size)]


def places(size, lane):
    """Which elements a lane holds, as Apple's kernels fill them: of 4x4 there is a matrix for every eight lanes, of 16x16 a lane has two rows."""
    row, pair = lane >> 1 & 3 | lane >> 2 & 4, lane & 1 | lane >> 2 & 2
    if size == 4:
        return [lane // 8 * 16 + (row & 3) * 4 + (pair & 1) * 2 + n for n in range(2)]
    width = size // 4
    return [(row + below) * size + pair * width + n for below in range(0, size, 8) for n in range(width)]


class Tiles(unittest.TestCase):
    def test_a_simdgroup_copies_a_tile_together(self):
        """Seven by five elements out of four by six, from an offset: those that the source lacks are zero, or the nearest."""
        given = list(range(1, 61))
        copy = '@air.simdgroup_async_copy_2d.p3i8.p1i8'
        for clamped, (left, top) in itertools.product((0, 1), ((0, 0), (2, 3), (-2, -1))):
            with self.subTest(clamped=clamped, left=left, top=top):
                text = air.kernel(f'''%event = alloca ptr
%at = getelementptr i32, ptr addrspace(1) %b0, i64 60
%narrow = load <2 x i32>, ptr addrspace(1) %at
%offset = sext <2 x i32> %narrow to <2 x i64>
%e = call ptr {copy}(i64 4, i64 4, ptr addrspace(3) @tile, i64 8, i64 1, <2 x i64> <i64 7, i64 5>, ptr addrspace(1) %b0, i64 9, i64 1, <2 x i64> <i64 4, i64 6>, <2 x i64> %offset, i32 {clamped})
store ptr %e, ptr %event
call void @air.wait_simdgroup_events(i32 1, ptr %event)
%m0 = getelementptr i32, ptr addrspace(3) @tile, i32 %lane
%m1 = getelementptr i32, ptr addrspace(3) %m0, i32 32
%v0 = load i32, ptr addrspace(3) %m0
%v1 = load i32, ptr addrspace(3) %m1
%o0 = getelementptr i32, ptr addrspace(1) %b1, i32 %lane
%o1 = getelementptr i32, ptr addrspace(1) %o0, i32 32
store i32 %v0, ptr addrspace(1) %o0
store i32 %v1, ptr addrspace(1) %o1''', ['i32', 'i32'], [], f'''@tile = internal addrspace(3) global [64 x i32] undef, align 4
declare ptr {copy}(i64, i64, ptr addrspace(3), i64, i64, <2 x i64>, ptr addrspace(1), i64, i64, <2 x i64>, <2 x i64>, i32)
declare void @air.wait_simdgroup_events(i32, ptr)
''', extra=[('i32 %lane', '!"air.thread_index_in_simdgroup"')])
                nir, header = lab.compile(air.assemble(text), lab.COMPUTE)
                self.assertEqual(32, header.threadExecutionWidth)
                source, out = lab.Buffer(struct.pack('<62i', *given, left, top)), lab.Buffer(bytes(256))
                lab.dispatch(nir, header, lab.record(header, lab.Heap(), {0: source.address, 1: out.address}), (1, 1, 1), (32, 1, 1), simdgroup=32)
                got = struct.unpack('<64i', out.bytes())
                there = lambda x, y: given[9 * max(0, min(y, 5)) + max(0, min(x, 3))] if clamped or (0 <= x < 4 and 0 <= y < 6) else 0
                self.assertEqual([[there(x + left, y + top) for x in range(7)] for y in range(5)],
                                 [list(got[8 * y:8 * y + 7]) for y in range(5)])


class Matrices(unittest.TestCase):
    def compile(self, body, buffers, declarations):
        types = [t for t, _ in buffers]
        lanes = [{'bfloat': 'i16'}.get(t, t) for t in types]
        text = air.kernel(body, lanes, [], declarations, extra=[('i32 %lane', '!"air.thread_index_in_simdgroup"')])
        nir, header = lab.compile(air.assemble(text), lab.COMPUTE)
        self.assertEqual(32, header.threadExecutionWidth)
        return types, nir, header

    def execute(self, body, buffers, declarations, threads=32):
        """body over (type, values), in one threadgroup. Returns what the buffers hold then."""
        types, nir, header = self.compile(body, buffers, declarations)
        memory = [lab.Buffer(pack(t, values)) for t, values in buffers]
        lab.dispatch(nir, header, lab.record(header, lab.Heap(), {n: m.address for n, m in enumerate(memory)}), (1, 1, 1), (threads, 1, 1), simdgroup=32)
        return [unpack(t, m.bytes()) for t, m in zip(types, memory)]

    def test_load_and_store(self):
        """A row of memory has 20 elements, and the matrix starts at column 3 of row 2, transposed or not."""
        given, elements = [float(n) for n in range(300)], range(64)
        for t in LETTERS:
            for transposed in (False, True):
                far = [(n // 8 + 2) * 20 + n % 8 + 3 for n in elements]
                if transposed:
                    far = [far[n % 8 * 8 + n // 8] for n in elements]
                new = ('<2 x i64> <i64 8, i64 20>, <2 x i64> <i64 20, i64 1>, <2 x i64> <i64 2, i64 3>' if transposed else
                       '<2 x i64> <i64 20, i64 8>, <2 x i64> <i64 1, i64 20>, <2 x i64> <i64 3, i64 2>')
                old = f'i64 20, <2 x i64> <i64 3, i64 2>, i1 {int(transposed)}'
                for version, operands, types in ((2.8, new, '<2 x i64>, <2 x i64>, <2 x i64>'), (2.7, old, 'i64, <2 x i64>, i1')):
                    with self.subTest(t, transposed=transposed, air=version):
                        near = SMALL if version == 2.8 else 'i64 8, <2 x i64> zeroinitializer, i1 false'
                        _, loaded, stored = self.execute(f'''%m = call <64 x {t}> {load(t)}(ptr addrspace(1) %b0, {operands})
call void {store(t)}(<64 x {t}> %m, ptr addrspace(1) %b1, {near})
%n = call <64 x {t}> {load(t)}(ptr addrspace(1) %b0, {near})
call void {store(t)}(<64 x {t}> %n, ptr addrspace(1) %b2, {operands})''', [(t, [x % 251 for x in given]), (t, [0.0] * 64), (t, [-1.0] * 300)],
                                                         f'declare <64 x {t}> {load(t)}(ptr addrspace(1), {types})\ndeclare void {store(t)}(<64 x {t}>, ptr addrspace(1), {types})')
                        self.assertEqual([far[n] % 251 for n in elements], loaded)
                        self.assertEqual([float(far.index(n)) if n in far else -1.0 for n in range(300)], stored)

    def test_threadgroup_memory(self):
        a = whole(1)
        _, got = self.execute(f'''%second = add i32 %lane, 32
%y = getelementptr float, ptr addrspace(1) %b0, i32 %second
%other = load float, ptr addrspace(1) %y
%to = getelementptr [64 x float], ptr addrspace(3) @shared, i32 0, i32 %lane
%and = getelementptr [64 x float], ptr addrspace(3) @shared, i32 0, i32 %second
store float %x0, ptr addrspace(3) %to
store float %other, ptr addrspace(3) %and
call void @air.wg.barrier(i32 2, i32 1)
%m = call <64 x float> {load("float", 3)}(ptr addrspace(3) @shared, {SMALL})
call void {store("float")}(<64 x float> %m, ptr addrspace(1) %b1, {SMALL})''', [('float', a), ('float', [0.0] * 64)], declare('float') +
                              f'@shared = internal addrspace(3) global [64 x float] undef\ndeclare void @air.wg.barrier(i32, i32)\n'
                              f'declare <64 x float> {load("float", 3)}(ptr addrspace(3), <2 x i64>, <2 x i64>, <2 x i64>)')
        self.assertEqual(a, got)

    def test_filled_and_diagonal(self):
        for t in LETTERS:
            with self.subTest(t):
                value = '0xR4040' if t == 'bfloat' else '3.0'
                filled, diagonal = self.execute(''.join(f'%m{n} = call <64 x {t}> @air.simdgroup_matrix_8x8_{f}.v64{LETTERS[t]}.{LETTERS[t]}({t} {value})\n'
                                                        f'call void {store(t)}(<64 x {t}> %m{n}, ptr addrspace(1) %b{n}, {SMALL})\n' for n, f in enumerate(('init_filled', 'init_diag'))),
                                                [(t, [0.0] * 64)] * 2, declare(t) +
                                                ''.join(f'declare <64 x {t}> @air.simdgroup_matrix_8x8_{f}.v64{LETTERS[t]}.{LETTERS[t]}({t})\n' for f in ('init_filled', 'init_diag')))
                self.assertEqual([3.0] * 64, filled)
                self.assertEqual([3.0 * (n % 9 == 0) for n in range(64)], diagonal)

    def test_multiply_accumulate(self):
        a, b, c = whole(1), whole(2), whole(3)
        F, H, B = LETTERS
        for types in ((F, F, F, F), (H, H, H, H), (F, B, B, F), (F, F, H, F), (H, F, H, F), (B, B, B, B)):
            with self.subTest(types):
                body = ''.join(f'%m{n} = call <64 x {t}> {load(t)}(ptr addrspace(1) %b{n}, {SMALL})\n' for n, t in enumerate(types[1:]))
                body += (f'%m = call fast <64 x {types[0]}> {product(*types)}({", ".join(f"<64 x {t}> %m{n}" for n, t in enumerate(types[1:]))})\n'
                         f'call void {store(types[0])}(<64 x {types[0]}> %m, ptr addrspace(1) %b3, {SMALL})')
                *_, got = self.execute(body, [*zip(types[1:], (a, b, c)), (types[0], [0.0] * 64)], declare(*set(types)) + declare_product(*types))
                self.assertEqual(sums(a, b, c), got)

    @staticmethod
    def widened(t, n, name):
        """Matrix %NAME in single precision of buffer N's elements of type T, which the thread reads and widens by itself, as MLX's kernels do."""
        return f'''%at{n} = getelementptr {t}, ptr addrspace(1) %b{n}, i32 %own
%v{n} = load <2 x {t}>, ptr addrspace(1) %at{n}, align 2
%f{n} = {f'fpext <2 x {t}> %v{n} to <2 x float>' if t != 'float' else f'fadd <2 x float> %v{n}, zeroinitializer'}
%{name} = shufflevector <2 x float> %f{n}, <2 x float> poison, <64 x i32> <i32 0, i32 1{", i32 poison" * 62}>
'''
    OWN = PLACE + '''%eight = shl i32 %row, 3
%own = add i32 %eight, %column
'''

    def test_factors_that_the_function_widened(self):
        a, b, c = whole(1), whole(2), whole(3)
        a[5], b[7], b[40] = -0.0, 2.0 ** -14, 1.5                          # below, the last bits of each type have to come through
        for left, right in (('half', 'half'), ('bfloat', 'bfloat'), ('half', 'float'), ('float', 'bfloat')):
            with self.subTest(left=left, right=right):
                body = self.OWN + self.widened(left, 0, 'm0') + self.widened(right, 1, 'm1') + f'''%m2 = call <64 x float> {load('float')}(ptr addrspace(1) %b2, {SMALL})
%m = call fast <64 x float> {product(*['float'] * 4)}(<64 x float> %m0, <64 x float> %m1, <64 x float> %m2)
call void {store('float')}(<64 x float> %m, ptr addrspace(1) %b3, {SMALL})'''
                *_, got = self.execute(body, [(left, a), (right, b), ('float', c), ('float', [0.0] * 64)], declare('float') + declare_product(*['float'] * 4))
                self.assertEqual(sums(a, b, c), got)

    def test_words_between_quads(self):
        """One product in single precision takes two of the left row and six of the right columns. Of 16 bits two fit into a word, also when the
        function or the product widens them."""
        F, H, B = LETTERS
        a = [0.0] * 64
        for words, types in ((8, (F, F, F, F)), (4, (H, H, H, H)), (4, (B, B, B, B)), (4, (F, B, H, F)), (7, (F, H, F, F))):
            body = ''.join(f'%m{n} = call <64 x {t}> {load(t)}(ptr addrspace(1) %b{n}, {SMALL})\n' for n, t in enumerate(types[1:]))
            body += (f'%m = call fast <64 x {types[0]}> {product(*types)}({", ".join(f"<64 x {t}> %m{n}" for n, t in enumerate(types[1:]))})\n'
                     f'call void {store(types[0])}(<64 x {types[0]}> %m, ptr addrspace(1) %b3, {SMALL})')
            with self.subTest(types):
                _, nir, _ = self.compile(body, [*((t, a) for t in types[1:]), (types[0], a)], declare(*set(types)) + declare_product(*types))
                self.assertEqual(words, lab.words_between_quads(nir))
        for t in (H, B):
            body = self.OWN + self.widened(t, 0, 'm0') + self.widened(t, 1, 'm1') + f'''%m = call fast <64 x float> {product(F, F, F, F)}(<64 x float> %m0, <64 x float> %m1, <64 x float> %m0)
call void {store(F)}(<64 x float> %m, ptr addrspace(1) %b2, {SMALL})'''
            with self.subTest(widened=t):
                _, nir, _ = self.compile(body, [(t, a), (t, a), (F, a)], declare(F) + declare_product(F, F, F, F))
                self.assertEqual(4, lab.words_between_quads(nir))

    def test_simdgroups_apart(self):
        """Of 80 threads, the first simdgroup takes another branch than the others, and half of the last is missing: what that one works out is
        anybody's guess, but it writes only its own elements."""
        a, b, c = whole(1, 192), whole(2, 192), whole(3, 192)
        for t in LETTERS:
            with self.subTest(t):
                own = SMALL.replace('zeroinitializer', '%from')
                body = f'''%group = lshr i32 %i, 5
%down = shl i32 %group, 3
%start = zext i32 %down to i64
%from = insertelement <2 x i64> zeroinitializer, i64 %start, i32 1
{"".join(f"%m{n} = call <64 x {t}> {load(t)}(ptr addrspace(1) %b{n}, {own}){chr(10)}" for n in range(3))}%leads = icmp eq i32 %group, 0
br i1 %leads, label %one, label %other
one:
%ab = call fast <64 x {t}> {product(*[t] * 4)}(<64 x {t}> %m0, <64 x {t}> %m1, <64 x {t}> %m2)
br label %after
other:
%ba = call fast <64 x {t}> {product(*[t] * 4)}(<64 x {t}> %m1, <64 x {t}> %m0, <64 x {t}> %m2)
br label %after
after:
%m = phi <64 x {t}> [ %ab, %one ], [ %ba, %other ]
call void {store(t)}(<64 x {t}> %m, ptr addrspace(1) %b3, {own})'''
                *_, got = self.execute(body, [(t, a), (t, b), (t, c), (t, [-99.0] * 256)], declare(t) + declare_product(*[t] * 4), threads=80)
                self.assertEqual(sums(a[:64], b[:64], c[:64]), got[:64])
                self.assertEqual(sums(b[64:128], a[64:128], c[64:128]), got[64:128])
                present = {n for lane in range(16) for n in places(8, lane)}
                self.assertEqual([-99.0] * 96, [x for n, x in enumerate(got[128:]) if n not in present])

    def test_sum_in_a_loop(self):
        """As a kernel multiplies larger matrices: the sum goes around in a phi, and the threads fill the lanes by themselves."""
        turns, a, b = 5, whole(1, 320), whole(2, 320)
        reads = ''.join(f'''%at{n} = getelementptr float, ptr addrspace(1) %b{n}, i32 {start}
%v{n} = load <2 x float>, ptr addrspace(1) %at{n}, align 4
%w{n} = shufflevector <2 x float> %v{n}, <2 x float> poison, <64 x i32> <i32 0, i32 1{", i32 poison" * 62}>
''' for n, start in enumerate(('%inA', '%inB')))
        *_, got = self.execute(f'''{PLACE}%rowA = mul i32 %row, 40
%startA = add i32 %rowA, %column
%rowB = shl i32 %row, 3
%startB = add i32 %rowB, %column
%length = load i32, ptr addrspace(1) %b2
br label %loop
loop:
%turn = phi i32 [ 0, %0 ], [ %next, %loop ]
%sum = phi <64 x float> [ zeroinitializer, %0 ], [ %more, %loop ]
%step = shl i32 %turn, 3
%inA = add i32 %startA, %step
%down = shl i32 %turn, 6
%inB = add i32 %startB, %down
{reads}%more = call fast <64 x float> {product(*['float'] * 4)}(<64 x float> %w0, <64 x float> %w1, <64 x float> %sum)
%next = add i32 %turn, 1
%again = icmp slt i32 %next, %length
br i1 %again, label %loop, label %after
after:
call void {store("float")}(<64 x float> %more, ptr addrspace(1) %b3, {SMALL})''', [('float', a), ('float', b), ('i32', [turns] * 32), ('float', [0.0] * 64)],
                               declare('float') + declare_product(*['float'] * 4))
        self.assertEqual([sum(a[40 * i + k] * b[8 * k + j] for k in range(40)) for i in range(8) for j in range(8)], got)

    def test_bits_of_the_two_local_elements(self):
        values = [-0.0, float('inf'), -1.5, 0.0] + [n / 4 for n in range(-30, 30)]
        for t in LETTERS:
            integer = 'i32' if t == 'float' else 'i16'
            with self.subTest(t=t):
                _, got, first = self.execute(f'''%m = call <64 x {t}> {load(t)}(ptr addrspace(1) %b0, {SMALL})
%bits = bitcast <64 x {t}> %m to <64 x {integer}>
%first = extractelement <64 x {integer}> %bits, i32 0
store {integer} %first, ptr addrspace(1) %p2
%base = shl i32 %lane, 1
br label %loop
loop:
%index = phi i32 [ 0, %0 ], [ 1, %loop ]
%element = extractelement <64 x {integer}> %bits, i32 %index
%at = add i32 %base, %index
%out = getelementptr {integer}, ptr addrspace(1) %b1, i32 %at
store {integer} %element, ptr addrspace(1) %out
%again = icmp eq i32 %index, 0
br i1 %again, label %loop, label %done
done:''', [(t, values), (integer, [0] * 64), (integer, [0] * 32)], declare(t))
                bits = unpack(integer, pack(t, values))
                expected = [bits[k] for lane in range(32) for k in places(8, lane)]
                self.assertEqual(expected, got)
                self.assertEqual(expected[::2], first)

    def test_matrix_bits_do_not_make_wide_integer_vectors(self):
        matrix = f'%m = call <64 x float> {load("float")}(ptr addrspace(1) %b0, {SMALL})\n'
        read = '%bits = bitcast <64 x float> %m to <64 x i32>\n%first = extractelement <64 x i32> %bits, i32 0\n'
        for use in ('%x = extractelement <64 x i32> %bits, i32 2',
                    '%x = extractelement <64 x i32> %bits, i32 %x0',
                    'store <64 x i32> %bits, ptr addrspace(1) %b0',
                    '%x = add <64 x i32> %bits, %bits',
                    '%x = bitcast <64 x float> %m to <32 x i64>',
                    '%x = load <64 x i32>, ptr addrspace(1) %b0'):
            with self.subTest(use=use), self.assertRaisesRegex(lab.Refused, 'is not supported'):
                lab.compile(air.assemble(air.kernel(matrix + read + use, ['i32'], [], declare('float'))), lab.COMPUTE)

    def test_private_memory(self):
        """Matrices in an array, one lane through a pointer, and lanes that nobody holds."""
        a = whole(1)
        *_, got = self.execute(f'''%array = alloca [3 x {{ <64 x float> }}]
%whole = getelementptr [3 x {{ <64 x float> }}], ptr %array, i32 0, i32 %x1, i32 0
%m = call <64 x float> {load("float")}(ptr addrspace(1) %b0, {SMALL})
store <64 x float> %m, ptr %whole
%second = getelementptr <64 x float>, ptr %whole, i32 0, i32 %x1
%value = load float, ptr %second
%new = fadd float %value, 1.0
store float %new, ptr %second
%changed = load <64 x float>, ptr %whole
%twice = fadd <64 x float> %changed, %changed
%beyond = insertelement <64 x float> %twice, float 100.0, i64 2
call void {store("float")}(<64 x float> %beyond, ptr addrspace(1) %b2, {SMALL})''', [('float', a), ('i32', [1] * 32), ('float', [0.0] * 64)], declare('float'))
        self.assertEqual([2 * (x + n % 2) for n, x in enumerate(a)], got)

    def test_element_coordinates(self):
        """Column and row of what a thread holds, where MLX and MPS have it."""
        name = '@air.simdgroup_matrix_8x8_get_'
        coordinates, own = self.execute(PLACE + f'''%n = call i16 {name}num_elements_per_thread()
%wide = zext i16 %n to i32
%first = call <2 x i16> {name}element_coordinates(i16 0)
%second = call <2 x i16> {name}element_coordinates(i16 1)
''' + ''.join(f'''%c{n} = extractelement <2 x i16> %{which}, i32 {k}
%v{n} = zext i16 %c{n} to i32
''' for n, (which, k) in enumerate((('first', 0), ('first', 1), ('second', 0), ('second', 1)))) + '''%r0 = insertelement <4 x i32> undef, i32 %v0, i32 0
%r1 = insertelement <4 x i32> %r0, i32 %v1, i32 1
%r2 = insertelement <4 x i32> %r1, i32 %v2, i32 2
%r3 = insertelement <4 x i32> %r2, i32 %v3, i32 3
store <4 x i32> %r3, ptr addrspace(1) %p0
%o0 = insertelement <4 x i32> undef, i32 %column, i32 0
%o1 = insertelement <4 x i32> %o0, i32 %row, i32 1
%next = add i32 %column, 1
%o2 = insertelement <4 x i32> %o1, i32 %next, i32 2
%o3 = insertelement <4 x i32> %o2, i32 %row, i32 3
store <4 x i32> %o3, ptr addrspace(1) %p1''', [('<4 x i32>', [(0,) * 4] * 32)] * 2, f'declare i16 {name}num_elements_per_thread()\ndeclare <2 x i16> {name}element_coordinates(i16)')
        self.assertEqual(own, coordinates)
        self.assertEqual(64, len({x[k:k + 2] for x in own for k in (0, 2)}))

    def multiply(self, size, types, matrices, call, declaration):
        """CALL makes %r of the lane's elements %x0, %x1 and %x2 of the matrices. TYPES: theirs and the result's."""
        width = len(places(size, 0))
        buffers = [(f'<{width} x {t}>', [tuple(m[p] for p in places(size, lane)) for lane in range(32)]) for t, m in zip(types, matrices)]
        *_, got = self.execute(f'{call}\nstore <{width} x {types[3]}> %r, ptr addrspace(1) %p3', [*buffers, (f'<{width} x {types[3]}>', [(0,) * width] * 32)], declaration)
        elements = {p: x for lane, row in enumerate(got) for p, x in zip(places(size, lane), row)}
        return [elements[p] for p in range(32 * width)]

    def test_products_of_pairs(self):
        """llvm.agx2.f32matmad8x8 and 4x4, as in MPSNeuralNetwork's convolutions."""
        a, b, c = whole(1), whole(2), whole(3)
        for size in (8, 4):
            with self.subTest(size=size):
                name, step = f'@llvm.agx2.f32matmad{size}x{size}.v2f32', size * size
                got = self.multiply(size, ['float'] * 4, (a, b, c), f'%r = call fast <2 x float> {name}(<2 x float> %x0, <2 x float> %x1, <2 x float> %x2)',
                                    f'declare <2 x float> {name}(<2 x float>, <2 x float>, <2 x float>)')
                self.assertEqual([x for n in range(0, 64, step) for x in sums(a[n:n + step], b[n:n + step], c[n:n + step], size)], got)

    def test_products_of_16_halves(self):
        a, b, c = (whole(n, 256) for n in range(3))
        name = '@llvm.agx3.fgemm16x16x16.v8f16.v8f16'
        types, declaration = ['half', 'half', 'float', 'float'], f'declare <8 x float> {name}(<8 x half>, i32, <8 x half>, i32, <8 x float>)'
        call = f'%r = call fast <8 x float> {name}(<8 x half> %x0, i32 0, <8 x half> %x1, i32 {{}}, <8 x float> %x2)'
        self.assertEqual(sums(a, b, c, 16), self.multiply(16, types, (a, b, c), call.format(0), declaration))
        with self.assertRaisesRegex(lab.Refused, 'transposed'):
            self.multiply(16, types, (a, b, c), call.format(1), declaration)

    def test_products_of_16_bytes(self):
        """Either factor is signed or not, and the sums wrap around."""
        bits, (*c,) = random.Random(5).choices(range(256), k=512), random.Random(6).choices(range(-2**31, 2**31), k=256)
        name = '@llvm.agx3.igemm.v8i32.i64.i64.v8i32'
        for signed in ((1, 1), (0, 1), (0, 0)):
            with self.subTest(signed=signed):
                a, b = ([x - 256 * (one and x > 127) for x in half] for one, half in zip(signed, (bits[:256], bits[256:])))
                got = self.multiply(16, ['i8', 'i8', 'i32', 'i32'], (a, b, c), f'''%left = bitcast <8 x i8> %x0 to i64
%right = bitcast <8 x i8> %x1 to i64
%r = call <8 x i32> {name}(i8 16, i8 16, i8 16, i16 9, i64 %left, i16 {11 + 64 * signed[0]}, i64 %right, i16 {11 + 64 * signed[1]}, <8 x i32> %x2, i16 9)''',
                                    f'declare <8 x i32> {name}(i8, i8, i8, i16, i64, i16, i64, i16, <8 x i32>, i16)')
                self.assertEqual([(x + 2**31) % 2**32 - 2**31 for x in sums(a, b, c, 16)], got)

    def test_larger_matrices(self):
        name = '@air.simdgroup_matrix_16x16x16_multiply_accumulate.f.f.v8f32.v8f32.v8f32.v8f32'
        with self.assertRaisesRegex(lab.Refused, 'simdgroup_matrix_16x16x16_multiply_accumulate.* is not supported'):
            self.execute(f'%m = call <8 x float> {name}(<8 x float> %x0, i1 false, <8 x float> %x0, i1 false, <8 x float> %x0)', [('<8 x float>', [(0.0,) * 8] * 32)],
                         f'declare <8 x float> {name}(<8 x float>, i1, <8 x float>, i1, <8 x float>)')


if __name__ == '__main__':
    unittest.main()
