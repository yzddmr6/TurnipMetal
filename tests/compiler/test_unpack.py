# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Paired 32-to-2x16 subreg unpack elimination and half-range preference in ir3."""
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

import air
import lab


def compute(body, buffers, declarations=''):
    """A compute shader with %t (thread_position_in_grid) and %b0..%bN (device buffers)."""
    params = ', '.join([*(f'ptr addrspace(1) %b{n}' for n in range(buffers)), 'i32 %t'])
    meta = ', '.join([
        *(f'!{{i32 {n}, !"air.buffer", !"air.location_index", i32 {n}, i32 1, !"air.read_write", !"air.address_space", i32 1}}' for n in range(buffers)),
        f'!{{i32 {buffers}, !"air.thread_position_in_grid"}}',
    ])
    return f'''{declarations}
define void @k({params}) {{
entry:
{body}
ret void
}}
!air.kernel = !{{!0}}
!0 = !{{ptr @k, !{{}}, !{{{meta}}}}}
'''


def disasm(source, debug='cs'):
    """The emitted Adreno disassembly of the last compute variant in SOURCE."""
    out = subprocess.run(
        [sys.executable, '-c', 'import air, lab, sys; lab.compile(air.assemble(sys.stdin.read()), lab.COMPUTE)'],
        input=source,
        text=True,
        env={**os.environ, 'IR3_SHADER_DEBUG': debug},
        cwd=Path(__file__).parent,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    ).stdout
    parts = out.split('Native code')
    return parts[-1] if len(parts) > 1 else out


class Unpack2x16(unittest.TestCase):
    def test_killed_bitcast_and_explicit_unpack_are_noops_and_vectorize(self):
        """A killed 32-bit GPR unpacked to half2 emits no cov.u32u16 or shr.b hr and lets fmad vectorize."""
        for name, unpack_ir in [
            ('bitcast', '%h = bitcast i32 %x to <2 x half>\n%lo = extractelement <2 x half> %h, i32 0\n%hi = extractelement <2 x half> %h, i32 1'),
            ('explicit', '%s = lshr i32 %x, 16\n%hi_i = trunc i32 %s to i16\n%lo_i = trunc i32 %x to i16\n%lo = bitcast i16 %lo_i to half\n%hi = bitcast i16 %hi_i to half'),
        ]:
            with self.subTest(form=name):
                src = compute(f'''%pi = getelementptr i32, ptr addrspace(1) %b0, i32 %t
%x = load i32, ptr addrspace(1) %pi, align 4
%pa = getelementptr <2 x half>, ptr addrspace(1) %b1, i32 %t
%a = load <2 x half>, ptr addrspace(1) %pa, align 4
%a0 = extractelement <2 x half> %a, i32 0
%a1 = extractelement <2 x half> %a, i32 1
{unpack_ir}
%m0 = fmul fast half %lo, %a0
%m1 = fmul fast half %hi, %a1
%r0 = fadd fast half %m0, %a0
%r1 = fadd fast half %m1, %a1
%v0 = insertelement <2 x half> undef, half %r0, i32 0
%v1 = insertelement <2 x half> %v0, half %r1, i32 1
%po = getelementptr <2 x half>, ptr addrspace(1) %b2, i32 %t
store <2 x half> %v1, ptr addrspace(1) %po, align 4''', 3)
                asm = disasm(src)
                self.assertNotIn('unpack_2x16', asm)
                self.assertEqual(0, len(re.findall(r'\bcov\.u32u16\b', asm)), asm)
                self.assertEqual(0, len(re.findall(r'\bshr\.b\s+hr', asm)), asm)
                self.assertRegex(asm, r'\(rpt1\)mad\.f16\b')

    def test_killed_unpack_vectorizes_f16_to_f32_conversion(self):
        """Unpacking half2 and widening to float2 emits (rpt1)cov.f16f32 without cov.u32u16 or shr.b."""
        src = compute('''%pi = getelementptr i32, ptr addrspace(1) %b0, i32 %t
%x = load i32, ptr addrspace(1) %pi, align 4
%h = bitcast i32 %x to <2 x half>
%lo = extractelement <2 x half> %h, i32 0
%hi = extractelement <2 x half> %h, i32 1
%f0 = fpext half %lo to float
%f1 = fpext half %hi to float
%v0 = insertelement <2 x float> undef, float %f0, i32 0
%v1 = insertelement <2 x float> %v0, float %f1, i32 1
%po = getelementptr <2 x float>, ptr addrspace(1) %b1, i32 %t
store <2 x float> %v1, ptr addrspace(1) %po, align 8''', 2)
        asm = disasm(src)
        self.assertNotIn('unpack_2x16', asm)
        self.assertEqual(0, len(re.findall(r'\bcov\.u32u16\b', asm)), asm)
        self.assertEqual(0, len(re.findall(r'\bshr\.b\s+hr', asm)), asm)
        self.assertRegex(asm, r'\(rpt1\)cov\.f16f32\b')

    def test_non_killed_unpack_falls_back_cleanly(self):
        """When the packed 32-bit value stays live past the unpack, fallback lowers without clobbering it."""
        src = compute('''%pi = getelementptr i32, ptr addrspace(1) %b0, i32 %t
%x = load i32, ptr addrspace(1) %pi, align 4
%h = bitcast i32 %x to <2 x half>
%lo = extractelement <2 x half> %h, i32 0
%hi = extractelement <2 x half> %h, i32 1
%s = fadd fast half %lo, %hi
%sf = fpext half %s to float
%si = bitcast float %sf to i32
%x2 = add i32 %x, %si
%pu = getelementptr i32, ptr addrspace(1) %b1, i32 %t
store i32 %x2, ptr addrspace(1) %pu, align 4''', 2)
        asm = disasm(src)
        self.assertNotIn('unpack_2x16', asm)
        self.assertGreaterEqual(len(re.findall(r'\bcov\.u32u16\b', asm)), 1, asm)
        self.assertGreaterEqual(len(re.findall(r'\bshr\.b\s+hr', asm)), 1, asm)

    def test_swizzled_vector_source_and_single_half_unpack(self):
        """Swizzled <4 x i32> unpacks eliminate both halves; single-half unpacks stay scalar."""
        src_swiz = compute('''%pi = getelementptr <4 x i32>, ptr addrspace(1) %b0, i32 %t
%v = load <4 x i32>, ptr addrspace(1) %pi, align 16
%y = extractelement <4 x i32> %v, i32 1
%h = bitcast i32 %y to <2 x half>
%lo = extractelement <2 x half> %h, i32 0
%hi = extractelement <2 x half> %h, i32 1
%f0 = fpext half %lo to float
%f1 = fpext half %hi to float
%r0 = insertelement <2 x float> undef, float %f0, i32 0
%r1 = insertelement <2 x float> %r0, float %f1, i32 1
%po = getelementptr <2 x float>, ptr addrspace(1) %b1, i32 %t
store <2 x float> %r1, ptr addrspace(1) %po, align 8''', 2)
        asm = disasm(src_swiz)
        self.assertNotIn('unpack_2x16', asm)
        self.assertEqual(0, len(re.findall(r'\bcov\.u32u16\b', asm)), asm)
        self.assertEqual(0, len(re.findall(r'\bshr\.b\s+hr', asm)), asm)

        src_single = compute('''%pi = getelementptr i32, ptr addrspace(1) %b0, i32 %t
%x = load i32, ptr addrspace(1) %pi, align 4
%s = lshr i32 %x, 16
%hi_i = trunc i32 %s to i16
%hi = bitcast i16 %hi_i to half
%f = fpext half %hi to float
%po = getelementptr float, ptr addrspace(1) %b1, i32 %t
store float %f, ptr addrspace(1) %po, align 4''', 2)
        asm_single = disasm(src_single)
        self.assertNotIn('unpack_2x16', asm_single)
        self.assertEqual(0, len(re.findall(r'\bshr\.b\s+hr', asm_single)), asm_single)

    def test_uniform_unpack_and_shared_spilling(self):
        """Uniform 32-to-2x16 unpack validates cleanly both normally and when ir3_shared_ra spills."""
        lines = [
            '%u = load i32, ptr addrspace(1) %b0, align 4',
            '%h = bitcast i32 %u to <2 x half>',
            '%lo = extractelement <2 x half> %h, i32 0',
            '%hi = extractelement <2 x half> %h, i32 1',
        ]
        # Force many live uniform values across the unpack so ir3_shared_ra spills under pressure.
        for i in range(1, 20):
            lines.append(f'%p{i} = getelementptr i32, ptr addrspace(1) %b0, i32 {i}')
            lines.append(f'%u{i} = load i32, ptr addrspace(1) %p{i}, align 4')
        acc = '%u1'
        for i in range(2, 20):
            lines.append(f'%a{i} = xor i32 {acc}, %u{i}')
            acc = f'%a{i}'
        lines += [
            '%sum = fadd fast half %lo, %hi',
            '%f = fpext half %sum to float',
            '%fi = bitcast float %f to i32',
            f'%out = xor i32 %fi, {acc}',
            '%po = getelementptr i32, ptr addrspace(1) %b1, i32 %t',
            'store i32 %out, ptr addrspace(1) %po, align 4',
        ]
        src = compute('\n'.join(lines), 2)
        for dbg in ('cs', 'cs,spillall'):
            with self.subTest(debug=dbg):
                asm = disasm(src, debug=dbg)
                self.assertNotIn('unpack_2x16', asm)
                if dbg == 'cs':
                    self.assertEqual(0, len(re.findall(r'\bcov\.u32u16\b', asm)), asm)
                    self.assertEqual(0, len(re.findall(r'\bshr\.b\s+hr', asm)), asm)

        # Non-killed uniform unpack: source stays live past the unpack and lowers via lower_unpack_2x16().
        src_nk = compute('''%u = load i32, ptr addrspace(1) %b0, align 4
%h = bitcast i32 %u to <2 x half>
%lo = extractelement <2 x half> %h, i32 0
%hi = extractelement <2 x half> %h, i32 1
%s = fadd fast half %lo, %hi
%f = fpext half %s to float
%fi = bitcast float %f to i32
%out = add i32 %u, %fi
%po = getelementptr i32, ptr addrspace(1) %b1, i32 %t
store i32 %out, ptr addrspace(1) %po, align 4''', 2)
        for dbg in ('cs', 'cs,spillall'):
            with self.subTest(non_killed_uniform=dbg):
                asm_nk = disasm(src_nk, debug=dbg)
                self.assertNotIn('unpack_2x16', asm_nk)

    def test_high_register_pressure_keeps_unpack_sources_in_half_range(self):
        """With >24 full registers live, killed unpack sources still prefer r0..r23 so unpack stays free."""
        # Keep 21 <4 x i32> values (84 full regs, plus addresses/temps > 24 vec4) live across 8 packed unpacks.
        lines = []
        for i in range(21):
            lines.append(f'%kidx{i} = add i32 %t, {i * 37}')
            lines.append(f'%kgep{i} = getelementptr <4 x i32>, ptr addrspace(1) %b0, i32 %kidx{i}')
            lines.append(f'%kv{i} = load <4 x i32>, ptr addrspace(1) %kgep{i}, align 16')
        for j in range(8):
            lines.append(f'%uidx{j} = add i32 %t, {1000 + j}')
            lines.append(f'%up{j} = getelementptr i32, ptr addrspace(1) %b1, i32 %uidx{j}')
            lines.append(f'%ux{j} = load i32, ptr addrspace(1) %up{j}, align 4')
            lines.append(f'%uh{j} = bitcast i32 %ux{j} to <2 x half>')
            lines.append(f'%ulo{j} = extractelement <2 x half> %uh{j}, i32 0')
            lines.append(f'%uhi{j} = extractelement <2 x half> %uh{j}, i32 1')
            lines.append(f'%uf0_{j} = fpext half %ulo{j} to float')
            lines.append(f'%uf1_{j} = fpext half %uhi{j} to float')
            lines.append(f'%us{j} = fadd fast float %uf0_{j}, %uf1_{j}')
        facc = '%us0'
        for j in range(1, 8):
            lines.append(f'%fa{j} = fadd fast float {facc}, %us{j}')
            facc = f'%fa{j}'
        lines.append(f'%fb = bitcast float {facc} to i32')
        lines.append('%fb0 = insertelement <4 x i32> undef, i32 %fb, i32 0')
        lines.append('%fb1 = insertelement <4 x i32> %fb0, i32 %fb, i32 1')
        lines.append('%fb2 = insertelement <4 x i32> %fb1, i32 %fb, i32 2')
        lines.append('%fbv = insertelement <4 x i32> %fb2, i32 %fb, i32 3')
        for i in range(21):
            lines.append(f'%ks{i} = mul <4 x i32> %kv{i}, %fbv')
            lines.append(f'%kp{i} = getelementptr <4 x i32>, ptr addrspace(1) %b2, i32 %kidx{i}')
            lines.append(f'store <4 x i32> %ks{i}, ptr addrspace(1) %kp{i}, align 16')
        src = compute('\n'.join(lines), 3)
        asm = disasm(src)
        self.assertNotIn('unpack_2x16', asm)
        m = re.search(r'(\d+) full,', asm)
        self.assertIsNotNone(m, asm)
        self.assertGreater(int(m[1]), 24)
        self.assertEqual(0, len(re.findall(r'\bcov\.u32u16\b', asm)), asm)
        self.assertEqual(0, len(re.findall(r'\bshr\.b\s+hr', asm)), asm)


if __name__ == '__main__':
    unittest.main()
