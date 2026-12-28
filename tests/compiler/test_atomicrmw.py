# SPDX-License-Identifier: BSD-2-Clause-Patent
"""LLVM atomicrmw lowering, refusal boundaries, and execution through Turnip."""
import struct
import unittest

import air
import lab


class AtomicRMW(unittest.TestCase):
    def run_kernel(self, operation, initial, value, threads=64, ordering='monotonic', volatile=False):
        qualifier = ' volatile' if volatile else ''
        body = f'''%p = getelementptr i32, ptr addrspace(1) %b0, i32 0
%old = atomicrmw{qualifier} {operation} ptr addrspace(1) %p, i32 {value} {ordering}, align 4
%r0 = add i32 %old, 0'''
        bitcode = air.assemble(air.kernel(body, ['i32'], ['i32']))
        nir, header = lab.compile(bitcode, lab.COMPUTE)
        barrier_scope = 6 if ordering != 'monotonic' else 0
        lab.inspect_atomic(nir, 32, volatile=volatile, barrier_scope=barrier_scope)
        expected_barriers = {
            'monotonic': (),
            'acquire': (1,),
            'release': (2,),
            'acq_rel': (1, 2),
            'seq_cst': (1, 2),
        }[ordering]
        for semantics in expected_barriers:
            lab.inspect_atomic(nir, 32, volatile=volatile, barrier_scope=barrier_scope,
                               barrier_semantics=semantics)
        source = lab.Buffer(struct.pack('<I', initial))
        returned = lab.Buffer(bytes(threads * 4))
        lab.dispatch(nir, header, lab.record(header, lab.Heap(), {0: source.address, 1: returned.address}), (1, 1, 1), (threads, 1, 1))
        return struct.unpack('<I', source.bytes())[0], struct.unpack(f'<{threads}I', returned.bytes())

    def test_device_integer_operations(self):
        cases = (
            ('xchg', 0, 7, {0, 7}),
            ('add', 0, 1, set(range(64))),
            ('sub', 64, 1, set(range(1, 65))),
            ('and', 0xffffffff, 0x0f0f0f0f, {0xffffffff, 0x0f0f0f0f}),
            ('or', 0, 0x0f0f0f0f, {0, 0x0f0f0f0f}),
            ('xor', 0, 0x0f0f0f0f, {0, 0x0f0f0f0f}),
            ('min', 0x7fffffff, 7, {0x7fffffff, 7}),
            ('max', 0, 7, {0, 7}),
            ('umin', 0xffffffff, 7, {0xffffffff, 7}),
            ('umax', 0, 0xffffffff, {0, 0xffffffff}),
        )
        for operation, initial, value, old_values in cases:
            with self.subTest(operation):
                final, returned = self.run_kernel(operation, initial, value)
                if operation == 'add':
                    self.assertEqual(64, final)
                elif operation == 'sub':
                    self.assertEqual(0, final)
                elif operation == 'xchg':
                    self.assertEqual(value, final)
                elif operation in ('min', 'umin'):
                    self.assertEqual(value, final)
                elif operation in ('max', 'umax'):
                    self.assertEqual(value, final)
                else:
                    self.assertEqual({'and': initial & value, 'or': value, 'xor': 0}[operation], final)
                self.assertEqual(64, len(returned))
                self.assertEqual(old_values, set(returned))

    def test_volatile_and_orderings_emit_nir_barriers(self):
        for ordering in ('monotonic', 'acquire', 'release', 'acq_rel', 'seq_cst'):
            with self.subTest(ordering):
                self.assertEqual(64, self.run_kernel('add', 0, 1, ordering=ordering, volatile=True)[0])

    def test_acquire_release_cross_address_litmus(self):
        source = '''define void @test(ptr addrspace(1) %state, ptr addrspace(1) %out, i32 %thread) {
%writer = icmp eq i32 %thread, 0
br i1 %writer, label %publish, label %observe
publish:
%data = getelementptr i32, ptr addrspace(1) %state, i32 0
store i32 42, ptr addrspace(1) %data
%flag = getelementptr i32, ptr addrspace(1) %state, i32 1
%old = atomicrmw xchg ptr addrspace(1) %flag, i32 1 release, align 4
br label %write_result
write_result:
%writer_place = getelementptr i32, ptr addrspace(1) %out, i32 %thread
store i32 42, ptr addrspace(1) %writer_place
ret void
observe:
%flag_read = getelementptr i32, ptr addrspace(1) %state, i32 1
br label %retry
retry:
%seen = atomicrmw add ptr addrspace(1) %flag_read, i32 0 acquire, align 4
%ready = icmp ne i32 %seen, 0
br i1 %ready, label %read_data, label %retry
read_data:
%data_read = getelementptr i32, ptr addrspace(1) %state, i32 0
%value = load i32, ptr addrspace(1) %data_read
%place = getelementptr i32, ptr addrspace(1) %out, i32 %thread
store i32 %value, ptr addrspace(1) %place
ret void
}
!air.kernel = !{!0}
!0 = !{ptr @test, !{}, !{!{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write"}, !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write"}, !{i32 2, !"air.thread_index_in_threadgroup"}}}
'''
        nir, header = lab.compile(air.assemble(source), lab.COMPUTE, threads=(64, 1, 1))
        lab.inspect_atomic(nir, 32, barrier_scope=6, barrier_semantics=1)
        lab.inspect_atomic(nir, 32, barrier_scope=6, barrier_semantics=2)
        state = lab.Buffer(struct.pack('<2I', 0, 0))
        output = lab.Buffer(bytes(64 * 4))
        lab.dispatch(nir, header, lab.record(header, lab.Heap(), {0: state.address, 1: output.address}), (1, 1, 1), (64, 1, 1))
        self.assertEqual((42, 1), struct.unpack('<2I', state.bytes()))
        self.assertEqual((42,) * 64, struct.unpack('<64I', output.bytes()))

    def test_threadgroup_integer_atomic(self):
        source = '''@shared = internal addrspace(3) global i32 0, align 4
define void @test(ptr addrspace(1) %out, i32 %thread) {
%first = icmp eq i32 %thread, 0
br i1 %first, label %init, label %wait
init:
store i32 0, ptr addrspace(3) @shared
br label %wait
wait:
call void @air.wg.barrier(i32 3, i32 1)
%old = atomicrmw add ptr addrspace(3) @shared, i32 1 monotonic, align 4
call void @air.wg.barrier(i32 3, i32 1)
%sum = load i32, ptr addrspace(3) @shared
%place = getelementptr i32, ptr addrspace(1) %out, i32 %thread
store i32 %sum, ptr addrspace(1) %place
ret void
}
declare void @air.wg.barrier(i32, i32)
!air.kernel = !{!0}
!0 = !{ptr @test, !{}, !{!{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write"}, !{i32 1, !"air.thread_index_in_threadgroup"}}}
'''
        nir, header = lab.compile(air.assemble(source), lab.COMPUTE, threads=(64, 1, 1))
        lab.inspect_atomic(nir, 32, shared=True)
        output = lab.Buffer(bytes(64 * 4))
        lab.dispatch(nir, header, lab.record(header, lab.Heap(), {0: output.address}, threadgroup={}), (1, 1, 1), (64, 1, 1))
        self.assertEqual(64, struct.unpack('<I', output.bytes()[:4])[0])

    def test_tile_threadgroup_atomic_uses_global_scope(self):
        source = '''@shared = internal addrspace(3) global i32 0, align 4
define void @test(ptr addrspace(1) %out) {
%old = atomicrmw add ptr addrspace(3) @shared, i32 1 monotonic, align 4
store i32 %old, ptr addrspace(1) %out
ret void
}
!air.kernel = !{!0}
!0 = !{ptr @test, !{}, !{!{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write"}}}
'''
        nir, _ = lab.compile(air.assemble(source), lab.COMPUTE, samples=1)
        lab.inspect_atomic(nir, 32)

    def test_device_i64_atomic(self):
        body = '''%old = atomicrmw add ptr addrspace(1) %b0, i64 1 monotonic, align 8
%r0 = add i64 %old, 0'''
        nir, header = lab.compile(air.assemble(air.kernel(body, ['i64'], ['i64'])), lab.COMPUTE)
        lab.inspect_atomic(nir, 64)
        source, output = lab.Buffer(struct.pack('<Q', 0)), lab.Buffer(bytes(64 * 8))
        lab.dispatch(nir, header, lab.record(header, lab.Heap(), {0: source.address, 1: output.address}), (1, 1, 1), (64, 1, 1))
        self.assertEqual(64, struct.unpack('<Q', source.bytes())[0])
        returned = struct.unpack('<64Q', output.bytes())
        self.assertEqual(set(range(64)), set(returned))

    def test_float_cas_operations(self):
        for operation, value in (('fadd', 1.0), ('fsub', 1.0), ('fmin', 1.0), ('fmax', 1.0)):
            with self.subTest(operation):
                body = f'''%old = atomicrmw {operation} ptr addrspace(1) %b0, float {value} monotonic, align 4
%r0 = fadd float %old, 0.0'''
                bitcode = air.assemble(air.kernel(body, ['float'], ['float']))
                nir, header = lab.compile(bitcode, lab.COMPUTE)
                source = lab.Buffer(struct.pack('<f', 0.0))
                output = lab.Buffer(bytes(64 * 4))
                lab.dispatch(nir, header, lab.record(header, lab.Heap(), {0: source.address, 1: output.address}), (1, 1, 1), (64, 1, 1))
                result = struct.unpack('<f', source.bytes())[0]
                self.assertEqual({'fadd': 64.0, 'fsub': -64.0, 'fmin': 0.0, 'fmax': 1.0}[operation], result)
                returned = struct.unpack('<64f', output.bytes())
                expected = {'fadd': {float(i) for i in range(64)}, 'fsub': {-float(i) for i in range(64)},
                            'fmin': {0.0}, 'fmax': {0.0, 1.0}}[operation]
                self.assertEqual(expected, set(returned))

    def test_float_minmax_signed_zero(self):
        for operation, value, expected in (('fmin', -0.0, 0x80000000), ('fmax', -0.0, 0)):
            with self.subTest(operation):
                body = f'''%old = atomicrmw {operation} ptr addrspace(1) %b0, float -0.0 monotonic, align 4
%r0 = bitcast float %old to i32'''
                bitcode = air.assemble(air.kernel(body, ['float'], ['i32']))
                nir, header = lab.compile(bitcode, lab.COMPUTE)
                source = lab.Buffer(struct.pack('<I', 0))
                output = lab.Buffer(bytes(4))
                lab.dispatch(nir, header, lab.record(header, lab.Heap(), {0: source.address, 1: output.address}), (1, 1, 1), (1, 1, 1))
                self.assertEqual(expected, struct.unpack('<I', source.bytes())[0])

    def test_float_minmax_nan_uses_numeric_operand(self):
        for operation in ('fmin', 'fmax'):
            with self.subTest(operation):
                body = f'''%nan = fdiv float 0.0, 0.0
%old = atomicrmw {operation} ptr addrspace(1) %b0, float %nan monotonic, align 4
%r0 = fadd float %old, 0.0'''
                bitcode = air.assemble(air.kernel(body, ['float'], ['float']))
                nir, header = lab.compile(bitcode, lab.COMPUTE)
                source = lab.Buffer(struct.pack('<f', 1.0))
                output = lab.Buffer(bytes(4))
                lab.dispatch(nir, header, lab.record(header, lab.Heap(), {0: source.address, 1: output.address}), (1, 1, 1), (1, 1, 1))
                self.assertEqual(1.0, struct.unpack('<f', source.bytes())[0])

    def test_pointer_gep_and_bitcast(self):
        bitcode = air.assemble(air.kernel('''%raw = getelementptr i8, ptr addrspace(1) %b0, i64 4
%p = bitcast ptr addrspace(1) %raw to ptr addrspace(1)
%old = atomicrmw add ptr addrspace(1) %p, i32 1 monotonic, align 4
%r0 = add i32 %old, 0''', ['i32'], ['i32']))
        nir, header = lab.compile(bitcode, lab.COMPUTE)
        source = lab.Buffer(struct.pack('<2I', 99, 0))
        returned = lab.Buffer(bytes(64 * 4))
        lab.dispatch(nir, header, lab.record(header, lab.Heap(), {0: source.address, 1: returned.address}), (1, 1, 1), (64, 1, 1))
        self.assertEqual((99, 64), struct.unpack('<2I', source.bytes()))

    def test_refusals(self):
        def refused(body, pointer='ptr addrspace(1)'):
            module = air.HEADER + 'define void @test(' + pointer + ' %p) {\n' + body + '\nret void\n}\n'
            module += '!air.kernel = !{!0}\n!0 = !{ptr @test, !{}, !{!{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write"}}}\n'
            bitcode = air.assemble(module)
            with self.assertRaises(lab.Refused):
                lab.compile(bitcode, lab.COMPUTE)
        for operation in ('nand', 'uinc_wrap', 'udec_wrap'):
            refused(f'%old = atomicrmw {operation} ptr addrspace(1) %p, i32 1 monotonic')
        refused('%old = atomicrmw add ptr addrspace(0) %p, i32 1 monotonic', 'ptr')
        refused('%old = atomicrmw add ptr addrspace(2) %p, i32 1 monotonic', 'ptr addrspace(2)')
        refused('%old = atomicrmw add ptr addrspace(3) %p, i64 1 monotonic', 'ptr addrspace(3)')
        refused('%old = atomicrmw fadd ptr addrspace(1) %p, half 1.0 monotonic')
        refused('%old = atomicrmw fadd ptr addrspace(1) %p, double 1.0 monotonic')
        refused('%old = atomicrmw add ptr addrspace(1) %p, i32 1 syncscope("singlethread") monotonic')
        refused('%old = atomicrmw add ptr addrspace(1) %p, i32 1 syncscope("workgroup") monotonic')
        refused('%old = atomicrmw min ptr addrspace(1) %p, i64 1 monotonic', 'ptr addrspace(1)')
        with self.assertRaises(lab.Refused):
            lab.compile(air.assemble(air.kernel('''%old = cmpxchg ptr addrspace(1) %b0, i32 0, i32 1 monotonic monotonic
ret void''', [], [], extra=[('ptr addrspace(1) %b0', '!"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write"')])), lab.COMPUTE)


if __name__ == '__main__':
    unittest.main()
