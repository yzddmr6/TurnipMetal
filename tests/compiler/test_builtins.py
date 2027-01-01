# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Every family of AIR's arithmetic, conversion and simdgroup functions, run and compared with values worked out here."""
import itertools
import math
import random
import struct
import time
import unittest

import air
import lab

inf, nan = math.inf, math.nan
F, H, B, I = 'float', 'half', 'bfloat', 'i32'
GENERAL = [0.0, -0.0, 0.1, -0.1, 0.5, 1.0, -1.0, 1.5, 2.5, -2.5, 3.75, -7.25, 100.0, 1e-4, 1000.5]
UNIT = [0.0, -0.0, 0.1, -0.1, 0.25, -0.3, 0.5, -0.5, 0.75, -0.99, 1.0, -1.0, 1e-3]
POSITIVE = [1e-4, 0.1, 0.5, 1.0, 1.5, 2.0, 10.0, 100.0, 1000.0]
SMALL = [0.0, 0.01, -0.01, 0.1, -0.2, 0.3, 0.5, -0.7, 1.0, -1.5, 2.0, 4.0, -4.0]
WHOLE = [0, 1, -1, 2, 7, -8, 255, 256, -32768, 65535, 0x12345678, -0x80000000, 0x7fffffff]


def signed(x, bits):
    x &= (1 << bits) - 1
    return x - (1 << bits) if x >> (bits - 1) else x


def unsigned(x, bits=32):
    return x & ((1 << bits) - 1)


def c_round(x):
    return math.copysign(math.floor(abs(x) + 0.5), x)


def rint(x):
    return math.copysign(float(round(x)), x)


def fract(x):
    return min(x - math.floor(x), float.fromhex('0x1.fffffep-1'))


def clamp(x, low, high):
    return min(max(x, low), high)


def pairs(xs, ys):
    return [(x, y) for x in xs for y in ys]


def bits(x, at, n):
    return x >> at & ((1 << n) - 1)


def single(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


# x * y + z at the ends of the signed and the unsigned range, one behind them, and brought back by z: (type, its bits, rows)
SATURATING = [(f'i{n}', n, [(0, 0, 0), (-1, 0, -1), (-1, 1, 0), (-1, 1, 1), (-1, 2, 0), (1 << n // 2, 1 << n // 2, 0), (low, -1, 0), (low, -1, -1), (low, 1, 0), (low, 1, -1),
                            (high, 2, -high), (high, 2, 1 - high), (low, 2, high), (low, 2, low), (-12345, 17, -99), (-12345, -17, 99), (high // 5, 7, 13)])
              for n, low, high in ((n, -1 << n - 1, (1 << n - 1) - 1) for n in (32, 64))]


# name: ([types of the operands], type of the result, operands, expected value, relative tolerance)
UNARY = {
    'fabs': (GENERAL, abs, 0), 'floor': (GENERAL, math.floor, 0), 'ceil': (GENERAL, math.ceil, 0), 'trunc': (GENERAL, math.trunc, 0),
    'rint': (GENERAL, rint, 0), 'round': (GENERAL + [0.49999997], c_round, 0), 'fract': (GENERAL + [-1e-9], fract, 1e-5),
    'sign': (GENERAL, lambda x: (x > 0) - (x < 0), 0), 'saturate': (GENERAL + [nan], lambda x: 0 if x != x else clamp(x, 0, 1), 0),
    'sqrt': (POSITIVE + [0.0], math.sqrt, 1e-6), 'rsqrt': (POSITIVE, lambda x: 1 / math.sqrt(x), 1e-6),
    'exp': (SMALL, math.exp, 1e-5), 'exp2': (SMALL, lambda x: 2 ** x, 1e-5), 'exp10': (SMALL, lambda x: 10 ** x, 2e-5),
    'log': (POSITIVE, math.log, 1e-5), 'log2': (POSITIVE, math.log2, 1e-5), 'log10': (POSITIVE, math.log10, 1e-5),
    'sin': (GENERAL, math.sin, 1e-4), 'cos': (GENERAL, math.cos, 1e-4), 'tan': (SMALL, math.tan, 1e-4),
    'sinpi': (SMALL + [2.5, 1e6 + 0.5], lambda x: math.sin(math.pi * math.fmod(x, 2)), 1e-5), 'cospi': (SMALL, lambda x: math.cos(math.pi * x), 1e-5),
    'tanpi': ([0.0, 0.1, -0.2, 0.25, 0.4, 1.2], lambda x: math.tan(math.pi * x), 1e-5),
    'asin': (UNIT, math.asin, 1e-5), 'acos': (UNIT, math.acos, 1e-5), 'atan': (GENERAL, math.atan, 1e-6),
    'sinh': (SMALL, math.sinh, 1e-5), 'cosh': (SMALL, math.cosh, 1e-5), 'tanh': (SMALL + [20.0, -90.0, 1e-3], math.tanh, 1e-5),
    'asinh': (SMALL + [100.0, 1e-3], math.asinh, 1e-5), 'acosh': ([1.0, 1.5, 2.0, 10.0, 100.0], math.acosh, 1e-5),
    'atanh': ([0.0, 0.01, 0.1, -0.2, 0.3, 0.5, -0.9, 0.99], math.atanh, 1e-5),
    'cbrt': (GENERAL, lambda x: math.copysign(abs(x) ** (1 / 3), x), 1e-5), 'log1p': (SMALL + [1e-6, -0.75, 100.0], lambda x: math.log1p(x) if x > -1 else nan, 1e-5),
    'expm1': (SMALL + [1e-6, 7.22265625, 20.0, -20.0], math.expm1, 1e-5), 'logb': ([0.0, 0.3, 1.0, -7.5, 1024.0], lambda x: math.frexp(x)[1] - 1.0 if x else -inf, 0),
    'asinpi': (UNIT, lambda x: math.asin(x) / math.pi, 1e-5), 'acospi': (UNIT, lambda x: math.acos(x) / math.pi, 1e-5), 'atanpi': (GENERAL, lambda x: math.atan(x) / math.pi, 1e-6),
}
CASES = {f'{prefix}{name}.f32': ([F], F, [(x,) for x in xs], f, tolerance) for name, (xs, f, tolerance) in UNARY.items() for prefix in ('', 'fast_')}
CASES |= {f'{name}.f16': ([H], H, [(x,) for x in xs if abs(x) < 9 and (x == 0 or abs(x) > 1e-2) and x == x], f, 4e-3)
          for name, (xs, f, _) in UNARY.items() if name not in ('exp10', 'round', 'fract', 'tan', 'tanpi')}
CASES |= {f'{name}.bf16': ([B], B, [(x,) for x in xs], f, 2**-7) for name, (xs, f, _) in UNARY.items() if name not in ('sinpi', 'tan')}
CASES |= {
    'atan2.f32': ([F, F], F, pairs([0.0, 1.0, -1.0, 0.3, -5.0], [1.0, -1.0, 0.5, -4.0, 0.0]), math.atan2, 1e-6),
    'atan2pi.f32': ([F, F], F, pairs([0.0, 1.0, -5.0], [1.0, -1.0, 0.0]), lambda y, x: math.atan2(y, x) / math.pi, 1e-6),
    'hypot.f32': ([F, F], F, pairs([0.0, 3.0, -1e30], [0.0, -4.0, 1e30]), math.hypot, 1e-6), 'mad.f32': ([F, F, F], F, [(2.0, 3.0, 4.0)], lambda x, y, z: x * y + z, 0),
    'pown.f32': ([F, I], F, pairs([0.5, 2.0, -3.0], [-2, 0, 3]), math.pow, 1e-5),
    'rootn.f32': ([F, I], F, [(8.0, 3), (-8.0, 3), (4.0, -2), (-4.0, 2)], lambda x, n: math.copysign(abs(x) ** (1 / n), x) if x > 0 or n % 2 else nan, 1e-5),
    'remainder.f32': ([F, F], F, pairs([5.5, -5.5, 7.0], [2.0, -3.0]) + [(3.5, 0.2), (-3.5, 0.2), (3.5, -0.2), (1.75, 0.7),
                                                                       (1.5, 1.0), (2.5, 1.0), (1.0, 1.5)], math.remainder, 0),
    'mul24.s.i32': ([I, I], I, [(-300, 7), (4000, 2000)], lambda x, y: x * y, 0), 'mad24.u.i32': ([I, I, I], I, [(300, 7, 5), (4000, 2000, -1)], lambda x, y, z: x * y + z, 0),
    'any_msb.v3i32': (['<3 x i32>'], I, [((0, 1, -1),), ((0, 1, 2),)], lambda x: int(min(x) < 0), 0), 'all_msb.v3i32': (['<3 x i32>'], I, [((-1, 1, -1),), ((-1, -2, -3),)], lambda x: int(max(x) < 0), 0),
    'pow.f32': ([F, F], F, pairs([0.5, 1.0, 2.0, 10.0], [-2.0, 0.0, 0.5, 3.0]) + [(-2.0, 3.0), (-2.0, 2.0), (-2.0, 0.0), (0.0, 2.0)], math.pow, 1e-5),
    'fast_powr.f32': ([F, F], F, pairs([0.5, 1.0, 2.0, 10.0], [-2.0, 0.5, 3.0]), math.pow, 1e-5),
    'fmod.f32': ([F, F], F, pairs([5.5, -5.5, 0.25, 7.0], [2.0, -2.0, 0.75, 3.0]), math.fmod, 1e-5),
    'fmin.f32': ([F, F], F, pairs([1.0, -2.0, nan], [0.5, 3.0]), lambda x, y: y if x != x else min(x, y), 0),
    'fmax.f32': ([F, F], F, pairs([1.0, -2.0, nan], [0.5, 3.0]), lambda x, y: y if x != x else max(x, y), 0),
    'fdim.f32': ([F, F], F, pairs([1.0, -2.0], [0.5, 3.0]), lambda x, y: max(x - y, 0), 0),
    'fmin3.f32': ([F, F, F], F, [(3, 1, 2), (1, 2, 3), (2, 3, 1)], min, 0), 'fmax3.f32': ([F, F, F], F, [(3, 1, 2), (1, 2, 3), (2, 3, 1)], max, 0),
    'fmedian3.f32': ([F, F, F], F, [(3, 1, 2), (1, 2, 3), (2, 3, 1), (1, 1, 5)], lambda *x: sorted(x)[1], 0),
    'clamp.f32': ([F, F, F], F, [(x, -1.0, 2.0) for x in GENERAL], clamp, 0),
    'fma.bf16': ([B, B, B], B, [(1.0, 1.0, 3.0), (-2.0, 3.0, 7.0), (1e30, 1e-30, 1.0)], lambda x, y, z: x * y + z, 2**-7),
    'fmin.bf16': ([B, B], B, pairs([1.0, -2.0, 1e38, nan], [0.5, 1e37]), lambda x, y: y if x != x else min(x, y), 0),
    'fmax.bf16': ([B, B], B, pairs([1.0, -2.0, 1e38, nan], [0.5, 1e37]), lambda x, y: y if x != x else max(x, y), 0),
    'clamp.bf16': ([B, B, B], B, [(x, -1.0, 2.0) for x in GENERAL + [1e38]], clamp, 0), 'ldexp.bf16': ([B, I], B, pairs([1.0, -0.75, 3.0], [0, 1, -3, 100]), math.ldexp, 0),
    'dot.v3bf16': (['<3 x bfloat>'] * 2, B, [((1, 2, 3), (4, -5, 6))], lambda x, y: sum(a * b for a, b in zip(x, y)), 0),
    'fmod.bf16': ([B, B], B, pairs([5.5, -5.5, 1e38, 7.0], [2.0, -2.0, 0.75, 3.0]), math.fmod, 0), 'fmod.v2bf16': (['<2 x bfloat>'] * 2, '<2 x bfloat>', [((5.5, 1e30), (2.0, 3.0))], lambda x, y: tuple(map(math.fmod, x, y)), 0),
    'mix.f32': ([F, F, F], F, [(1.0, 5.0, a) for a in (0.0, 0.25, 0.5, 1.0, 2.0)], lambda x, y, a: x + (y - x) * a, 1e-6),
    'fma.f32': ([F, F, F], F, [(1 + 2 ** -12, 1 - 2 ** -12, -1.0), (2.0, 3.0, 4.0)], lambda x, y, z: x * y + z, 0),
    'ldexp.f32': ([F, I], F, pairs([1.0, -0.75, 3.0], [0, 1, -3, 10]), math.ldexp, 0),
    'abs.s.i32': ([I], I, [(x,) for x in WHOLE], lambda x: signed(abs(x), 32), 0),
    'abs_diff.u.i32': ([I, I], I, [(1, 5), (5, 1), (-1, 1)], lambda x, y: signed(abs(unsigned(x) - unsigned(y)), 32), 0),
    'abs_diff.s.i32': ([I, I], I, [(1, 5), (5, 1), (-1, 1)], lambda x, y: abs(x - y), 0),
    'min.s.i32': ([I, I], I, pairs(WHOLE, [3, -3]), min, 0), 'max.s.i32': ([I, I], I, pairs(WHOLE, [3, -3]), max, 0),
    'min.u.i32': ([I, I], I, pairs(WHOLE, [3, -3]), lambda x, y: signed(min(unsigned(x), unsigned(y)), 32), 0),
    'max.u.i32': ([I, I], I, pairs(WHOLE, [3, -3]), lambda x, y: signed(max(unsigned(x), unsigned(y)), 32), 0),
    'min3.s.i32': ([I, I, I], I, [(3, -1, 2), (1, 2, 3)], min, 0), 'max3.u.i32': ([I, I, I], I, [(3, -1, 2), (1, 2, 3)], lambda *x: signed(max(map(unsigned, x)), 32), 0),
    'median3.s.i32': ([I, I, I], I, [(3, -1, 2), (1, 2, 3), (2, 3, 1)], lambda *x: sorted(x)[1], 0),
    'clamp.s.i32': ([I, I, I], I, [(x, -10, 300) for x in WHOLE], clamp, 0),
    'clamp.u.i32': ([I, I, I], I, [(x, 10, 300) for x in WHOLE], lambda x, a, b: clamp(unsigned(x), a, b), 0),
    'add_sat.s.i32': ([I, I], I, pairs(WHOLE, [1, -1]), lambda x, y: clamp(x + y, -2 ** 31, 2 ** 31 - 1), 0),
    'add_sat.u.i32': ([I, I], I, pairs(WHOLE, [1, -1]), lambda x, y: signed(min(unsigned(x) + unsigned(y), 2 ** 32 - 1), 32), 0),
    'sub_sat.s.i32': ([I, I], I, pairs(WHOLE, [1, -1]), lambda x, y: clamp(x - y, -2 ** 31, 2 ** 31 - 1), 0),
    'sub_sat.u.i32': ([I, I], I, pairs(WHOLE, [1, -1]), lambda x, y: signed(max(unsigned(x) - unsigned(y), 0), 32), 0),
    'hadd.s.i32': ([I, I], I, pairs(WHOLE, [1, -1]), lambda x, y: (x + y) >> 1, 0),
    'hadd.u.i32': ([I, I], I, pairs(WHOLE, [1, -1]), lambda x, y: signed((unsigned(x) + unsigned(y)) >> 1, 32), 0),
    'rhadd.u.i16': (['i16', 'i16'], 'i16', [(1, 2), (-1, 3), (7, 7)], lambda x, y: signed((unsigned(x, 16) + unsigned(y, 16) + 1) >> 1, 16), 0),
    'mul_hi.s.i32': ([I, I], I, pairs(WHOLE, [3, -0x40000000]), lambda x, y: (x * y) >> 32, 0),
    'mul_hi.u.i32': ([I, I], I, pairs(WHOLE, [3, -0x40000000]), lambda x, y: signed((unsigned(x) * unsigned(y)) >> 32, 32), 0),
    'mad_hi.s.i32': ([I, I, I], I, [(x, 0x40000000, 5) for x in WHOLE], lambda x, y, z: signed(((x * y) >> 32) + z, 32), 0),
    **{f'mad_sat.s.{i}': ([i] * 3, i, rows, lambda x, y, z, n=n: clamp(x * y + z, -2 ** (n - 1), 2 ** (n - 1) - 1), 0) for i, n, rows in SATURATING},
    **{f'mad_sat.u.{i}': ([i] * 3, i, rows, lambda x, y, z, n=n: signed(min(unsigned(x, n) * unsigned(y, n) + unsigned(z, n), 2 ** n - 1), n), 0) for i, n, rows in SATURATING},
    'rotate.i32': ([I, I], I, pairs([0x12345678, 1], [0, 1, 4, 31, 32, 33]), lambda x, n: signed(unsigned(x) << n % 32 | unsigned(x) >> (32 - n % 32), 32), 0),
    'popcount.i32': ([I], I, [(x,) for x in WHOLE], lambda x: bin(unsigned(x)).count('1'), 0),
    'popcount.i64': (['i64'], 'i64', [(0,), (-1,), (0x123456789abcdef,)], lambda x: bin(unsigned(x, 64)).count('1'), 0),
    'reverse_bits.i32': ([I], I, [(x,) for x in WHOLE], lambda x: signed(int(f'{unsigned(x):032b}'[::-1], 2), 32), 0),
    'reverse_bits.i16': (['i16'], 'i16', [(1,), (0x1234,), (-2,)], lambda x: signed(int(f'{unsigned(x, 16):016b}'[::-1], 2), 16), 0),
    'extract_bits.u.i32': ([I, I, I], I, [(x, o, n) for x in (0x12345678, -1) for o, n in ((0, 0), (0, 32), (4, 8), (31, 1), (16, 16))], lambda x, o, n: signed(bits(unsigned(x), o, n), 32), 0),
    'extract_bits.s.i32': ([I, I, I], I, [(x, o, n) for x in (0x12345678, -1, 0x00f0) for o, n in ((0, 0), (0, 32), (4, 4), (4, 8), (31, 1))], lambda x, o, n: signed(bits(unsigned(x), o, n), n) if n else 0, 0),
    'insert_bits.u.i32': ([I, I, I, I], I, [(-1, 0x5a, o, n) for o, n in ((0, 0), (0, 32), (4, 8), (24, 8))],
                          lambda x, y, o, n: signed(unsigned(x) & ~(((1 << n) - 1) << o) | (y & ((1 << n) - 1)) << o, 32), 0),
    'llvm.bswap.i32': ([I], I, [(x,) for x in WHOLE], lambda x: signed(int.from_bytes(unsigned(x).to_bytes(4, 'little'), 'big'), 32), 0),
    'llvm.fshl.i32': ([I, I, I], I, [(0x12345678, -2, n) for n in (0, 1, 8, 31)], lambda x, y, n: signed((unsigned(x) << 32 | unsigned(y)) << n >> 32, 32), 0),
    'llvm.fshr.i32': ([I, I, I], I, [(0x12345678, -2, n) for n in (0, 1, 8, 31, 32)], lambda x, y, n: signed((unsigned(x) << 32 | unsigned(y)) >> n % 32, 32), 0),
    'llvm.usub.sat.i32': ([I, I], I, [(1, 5), (5, 1), (-1, 1)], lambda x, y: signed(max(unsigned(x) - unsigned(y), 0), 32), 0),
}
ZERO_IS_DEFINED = {f'{name}.{t}': ([t], t, [(x,) for x in (0, 1, 2, 255, 0x1000, -1, -2 ** (n - 1))], f, 0) for t, n in (('i16', 16), ('i32', 32), ('i64', 64)) for name, f in (
    ('clz', lambda x, n=n: n - unsigned(x, n).bit_length()), ('ctz', lambda x, n=n: n if not x else (unsigned(x, n) & -unsigned(x, n)).bit_length() - 1))}


def saturated(x, low, high):
    return 0 if x != x else clamp(math.trunc(clamp(x, -1e30, 1e30)), low, high)


EXTREMES = [0.0, 1.9, -1.9, 127.6, -128.9, 300.0, -300.0, 40000.0, -40000.0, 70000.0, 3e9, -3e9, 6e9, nan, inf, -inf]
for kind, low, high in (('s', lambda n: -2 ** (n - 1), lambda n: 2 ** (n - 1) - 1), ('u', lambda n: 0, lambda n: 2 ** n - 1)):
    for n in (8, 16, 32):
        CASES[f'convert.{kind}.i{n}.f.f32'] = ([F], f'i{n}', [(x,) for x in EXTREMES], lambda x, n=n, a=low(n), b=high(n): signed(saturated(x, a, b), n), 0)
CASES |= {
    'convert.f.f32.s.i32': ([I], F, [(x,) for x in WHOLE], single, 0), 'convert.f.f32.u.i32': ([I], F, [(x,) for x in WHOLE], lambda x: single(unsigned(x)), 0),
    'convert.f.f32.s.i8': (['i8'], F, [(-128,), (5,)], float, 0), 'convert.f.f16.u.i16': (['i16'], H, [(3,), (1000,), (-1,)], lambda x: float(unsigned(x, 16)) if x > 0 else inf, 0),
    'convert.s.i32.s.i16': (['i16'], I, [(-5,), (7,)], int, 0), 'convert.u.i32.u.i16': (['i16'], I, [(-5,), (7,)], lambda x: unsigned(x, 16), 0),
    'convert.f.f16.f.f32': ([F], H, [(0.1,), (65504.0,), (1e9,), (-2.5,)], lambda x: inf if x > 65520 else struct.unpack('<e', struct.pack('<e', x))[0], 0),
}


def unorm(x, n):
    return round(clamp(x, 0, 1) * ((1 << n) - 1))


def snorm(x, n):
    return round(clamp(x, -1, 1) * ((1 << (n - 1)) - 1)) & ((1 << n) - 1)


def joined(values, sizes):
    word, at = 0, 0
    for v, n in zip(values, sizes):
        word |= v << at
        at += n
    return word


def srgb(x):
    return 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055


def linear(x):
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


V4, V3, V2 = '<4 x float>', '<3 x float>', '<2 x float>'
COLOURS = [(0.0, 0.25, 0.5, 1.0), (-0.5, 2.0, 0.1, 0.95), (0.002, 0.71, 0.31, 0.41)]
WORDS = [0, -1, 0x12345678, -0x7f7f7f80]
CASES |= {
    'pack.unorm4x8.v4f32': ([V4], I, [(c,) for c in COLOURS], lambda c: signed(joined([unorm(x, 8) for x in c], [8] * 4), 32), 0),
    'pack.snorm4x8.v4f32': ([V4], I, [(c,) for c in COLOURS], lambda c: signed(joined([snorm(x, 8) for x in c], [8] * 4), 32), 0),
    'pack.unorm2x16.v2f32': ([V2], I, [(c[:2],) for c in COLOURS], lambda c: signed(joined([unorm(x, 16) for x in c], [16] * 2), 32), 0),
    'pack.unorm.rgb10a2.v4f32': ([V4], I, [(c,) for c in COLOURS], lambda c: signed(joined([unorm(x, n) for x, n in zip(c, (10, 10, 10, 2))], (10, 10, 10, 2)), 32), 0),
    'pack.unorm.rgb565.v3f32': ([V3], 'i16', [(c[:3],) for c in COLOURS], lambda c: signed(unorm(c[0], 5) | unorm(c[1], 6) << 5 | unorm(c[2], 5) << 11, 16), 0),
    'pack.unorm4x8.srgb.v4f32': ([V4], I, [(c,) for c in COLOURS], lambda c: signed(joined([unorm(srgb(clamp(x, 0, 1)), 8) for x in c[:3]] + [unorm(c[3], 8)], [8] * 4), 32), 0),
    'unpack.unorm4x8.v4f32': ([I], V4, [(w,) for w in WORDS], lambda w: tuple(bits(unsigned(w), 8 * n, 8) / 255 for n in range(4)), 1e-6),
    'unpack.snorm4x8.v4f32': ([I], V4, [(w,) for w in WORDS], lambda w: tuple(max(signed(w >> 8 * n, 8) / 127, -1) for n in range(4)), 1e-6),
    'unpack.unorm2x16.v2f32': ([I], V2, [(w,) for w in WORDS], lambda w: tuple(bits(unsigned(w), 16 * n, 16) / 65535 for n in range(2)), 1e-6),
    'unpack.snorm2x16.v2f32': ([I], V2, [(w,) for w in WORDS], lambda w: tuple(max(signed(w >> 16 * n, 16) / 32767, -1) for n in range(2)), 1e-6),
    'unpack.unorm.rgb10a2.v4f32': ([I], V4, [(w,) for w in WORDS], lambda w: (*(bits(unsigned(w), 10 * n, 10) / 1023 for n in range(3)), (unsigned(w) >> 30) / 3), 1e-6),
    'unpack.unorm4x8.srgb.v4f32': ([I], V4, [(w,) for w in WORDS], lambda w: (*(linear(bits(unsigned(w), 8 * n, 8) / 255) for n in range(3)), (unsigned(w) >> 24) / 255), 1e-4),
    'unpack.unorm.rg11b10f.v3f32': ([I], V3, [(0x3c0 | 0x380 << 11 | 0x1c0 << 22,)], lambda w: (1.0, 0.5, 0.5), 0),
    'unpack.unorm.rgb9e5.v3f32': ([I], V3, [(0x100 | 0x80 << 9 | 0x1ff << 18 | 16 << 27,)], lambda w: (1.0, 0.5, 511 / 256), 0),
    'dot.v3f32': ([V3, V3], F, [((1, 2, 3), (4, -5, 6))], lambda x, y: sum(a * b for a, b in zip(x, y)), 0),
}


def spread(low, high):
    """Numbers of all sizes between these, and of both signs."""
    return [single(random.choice((-1, 1)) * math.exp(random.uniform(math.log(low), math.log(high)))) for _ in range(2000)]


def between(low, high):
    return [single(random.uniform(low, high)) for _ in range(2000)]


random = random.Random(1)
ANGLES = between(-4, 4) + spread(1e-10, 1e5) + spread(1e5, 3e38) + [0.0, single(math.pi), single(math.pi / 2), 16367173 * 2.0 ** 72, 13176795.0]
# expression or function: (operands, expected value, how many units of the last place it may be off)
PRECISE = {
    'fdiv': (list(zip(spread(1e-15, 1e15), spread(1e-15, 1e15))) + [(float(x * y), float(y)) for x in range(1, 60) for y in range(1, 60)], lambda x, y: x / y, 0.501),
    'sqrt': ([(abs(x),) for x in spread(1e-15, 1e15)] + [(float(x * x),) for x in range(1000)], math.sqrt, 0.501),
    'fmod': (list(zip(spread(0.1, 1e3), spread(0.01, 1e3))) + [(5.5, -5.5), (-1.0, 3.0)], math.fmod, 0),
    'sin': ([(x,) for x in ANGLES], math.sin, 2.5), 'cos': ([(x,) for x in ANGLES], math.cos, 2.5), 'tan': ([(x,) for x in ANGLES], math.tan, 6),
    'exp': ([(x,) for x in between(-87, 88)], math.exp, 4), 'exp10': ([(x,) for x in between(-37, 38)], lambda x: 10 ** x, 4),
    'asin': ([(x,) for x in between(-1, 1)], math.asin, 4), 'asinh': ([(x,) for x in between(-3, 3) + spread(1e-8, 1e30)], math.asinh, 4),
    'acosh': ([(abs(x),) for x in between(1, 3) + spread(1.0000002, 1e30)], math.acosh, 4),
    'sinh': ([(x,) for x in between(-10, 10)], math.sinh, 4), 'cosh': ([(x,) for x in between(-10, 10)], math.cosh, 4),
    'pow': ([(abs(x), y) for x, y in zip(spread(0.01, 100), between(-19, 19))] + [(1 + x / 1000, 2000.0) for x in range(1, 40)] + [(3.0, 2.0), (-2.0, 3.0), (1.0, 7.0)], math.pow, 16),
    'tanh': ([(x,) for x in between(-10, 10) + [0.25150254368782043, -0.528419554233551, single(math.atanh(0.5))]], math.tanh, 5),
}


class Builtins(unittest.TestCase):
    def evaluate(self, body, inputs, outputs, columns, declarations='', threads=1, extra=(), simdgroup=4):
        bitcode = air.assemble(air.kernel(body, inputs, outputs, declarations, extra=extra))
        nir, header = lab.compile(bitcode, lab.COMPUTE)
        count = len(columns[0])
        buffers = [lab.Buffer(air.pack(t, c)) for t, c in zip(inputs, columns)] + [lab.Buffer(bytes(air.stride(t) * count)) for t in outputs]
        self.assertEqual(count % threads, 0)
        lab.dispatch(nir, header, lab.record(header, lab.Heap(), {n: b.address for n, b in enumerate(buffers)}), (count // threads, 1, 1), (threads, 1, 1), simdgroup)
        return [air.unpack(t, b.bytes()) for t, b in zip(outputs, buffers[len(inputs):])]

    def assertClose(self, got, want, tolerance, name):
        for g, w in zip(got, want) if isinstance(want, tuple) else [(got, want)]:
            w = single(w) if isinstance(w, float) else w
            if w != w:
                self.assertNotEqual(g, g, name)
            elif g != w:
                self.assertLessEqual(abs(g - w), tolerance * max(abs(w), 1e-2), f'{name}: got {g}, want {w}')

    def check(self, table, operand='', flags=''):
        for name, (inputs, result, rows, expected, tolerance) in table.items():
            with self.subTest(name):
                function = name if name.startswith('llvm.') else 'air.' + name
                arguments = ', '.join(f'{t} %x{n}' for n, t in enumerate(inputs)) + operand
                got, = self.evaluate(f'%r0 = call {flags} {result} @{function}({arguments})', inputs, [result], list(zip(*rows)),
                                     f'declare {result} @{function}({", ".join(inputs)}{operand and ", i1"})')
                for row, g in zip(zip(*(air.unpack(t, air.pack(t, column)) for t, column in zip(inputs, zip(*rows)))), got):
                    self.assertClose(g, expected(*row), tolerance, f'{name}{row}')

    def test_bfloat_arithmetic(self):
        # Both signs of five, with two as the right operand.
        for op, want in [('fadd', [0x40e0, 0xc040]), ('fsub', [0x4040, 0xc0e0]), ('fmul', [0x4120, 0xc120]),
                         ('fdiv', [0x4020, 0xc020]), ('fdiv arcp', [0x4020, 0xc020]), ('frem', [0x3f80, 0xbf80])]:
            with self.subTest(op=op):
                got, = self.evaluate(f'''%a = bitcast i16 %x0 to bfloat
%b = bitcast i16 %x1 to bfloat
%v = {op} bfloat %a, %b
%r0 = bitcast bfloat %v to i16''', ['i16', 'i16'], ['i16'], [[0x40a0, 0xc0a0], [0x4000, 0x4000]])
                self.assertEqual([v & 0xffff for v in got], want)

    def test_bfloat_exact_multiples(self):
        # The quotient of equal operands can round just below one with a reciprocal multiply.
        values = list(range(0x3f80, 0x4000))
        got, = self.evaluate('''%a = bitcast i16 %x0 to bfloat
%b = bitcast i16 %x1 to bfloat
%v = frem bfloat %a, %b
%r0 = bitcast bfloat %v to i16''', ['i16', 'i16'], ['i16'], [values + [0xc080, 0x7f40], values + [0x4000, 0x7ec0]])
        self.assertEqual([v & 0xffff for v in got], [0] * len(values) + [0x8000, 0])

    def test_bfloat_remainders(self):
        # Largest exponent difference, subnormal divisor, signed zero, infinities and invalid operands.
        words, floats = '<2 x i16>', '<2 x bfloat>'
        got, = self.evaluate(f'''%a = bitcast {words} %x0 to {floats}
%b = bitcast {words} %x1 to {floats}
%v = frem {floats} %a, %b
%r0 = bitcast {floats} %v to {words}''', [words, words], [words],
            [[(0x7f00, 5), (0x8000, 0x4040), (0x7f80, 0x7fc0), (0, 0x3f80)],
             [(3, 2), (0x4000, 0x7f80), (0x4000, 2), (0, 0x7fc1)]])
        self.assertEqual(got[:2], [(1, 1), (-32768, 0x4040)])
        for row in got[2:]:
            for word in row:
                self.assertGreater(word & 0x7fff, 0x7f80)

    def test_bfloat_vector(self):
        # 0x7e00 is finite in bfloat and NaN in half. The two halfway sums round in opposite directions.
        sums, greater, unordered = self.evaluate('''%a = bitcast <2 x i16> %x0 to <2 x bfloat>
%b = bitcast <2 x i16> %x1 to <2 x bfloat>
%v = fadd <2 x bfloat> %a, %b
%r0 = bitcast <2 x bfloat> %v to <2 x i16>
%r1 = fcmp ogt <2 x bfloat> %a, %b
%r2 = fcmp uno <2 x bfloat> %a, %b''', ['<2 x i16>'] * 2, ['<2 x i16>', '<2 x i1>', '<2 x i1>'],
            [[(0x7e00, 0x7fc0), (0x3f80, 0x3f81)], [(0x3f80, 0x3f80), (0x3b80, 0x3b80)]])
        self.assertEqual(greater[0], (1, 0))
        self.assertEqual(unordered[0], (0, 1))
        self.assertEqual(sums[1], (0x3f80, 0x3f82))

    def test_bfloat_integers(self):
        signed_, unsigned_, back, positive = self.evaluate('''%r0 = sitofp i32 %x0 to bfloat
%r1 = uitofp i32 %x0 to bfloat
%r2 = fptosi bfloat %r0 to i32
%r3 = fptoui bfloat %r1 to i32''', [I], [B, B, I, I], [[5, -5, 1 << 20, 100]])
        self.assertEqual((signed_, back), ([5.0, -5.0, 2.0**20, 100.0], [5, -5, 1 << 20, 100]))
        self.assertEqual((unsigned_, positive), ([5.0, 2.0**32, 2.0**20, 100.0], [5, -1, 1 << 20, 100]))

    def test_bfloat_negation(self):
        # The bits of the constant, which is finite, are those of a half that is not a number.
        got, = self.evaluate('%c = fneg bfloat 0xR7E01\n%d = bitcast bfloat %c to i16\n%r0 = add i16 %d, %x0', ['i16'], ['i16'], [[0]])
        self.assertEqual(got, [0xfe01 - 0x10000])

    def test_arithmetic(self):
        self.check(CASES)

    def test_bfloat_multiply_add(self):
        # The bits of 1 * 1 + 3, two halfway sums rounding in opposite directions, and -2 * 3 + 7.
        rows = [(0x3f80, 0x3f80, 0x4040, 0x4080), (0x3f80, 0x3f80, 0x3b80, 0x3f80),
                (0x3f81, 0x3f80, 0x3b80, 0x3f82), (0xc000, 0x4040, 0x40e0, 0x3f80)]
        for bits, t, suffix in [('i16', 'bfloat', 'bf16'), ('<2 x i16>', '<2 x bfloat>', 'v2bf16')]:
            with self.subTest(t):
                body = '\n'.join(f'%a{n} = bitcast {bits} %x{n} to {t}' for n in range(3))
                body += f'\n%v = call {t} @llvm.fmuladd.{suffix}({t} %a0, {t} %a1, {t} %a2)\n%r0 = bitcast {t} %v to {bits}'
                columns = [list(c) if bits == 'i16' else [c[:2], c[2:]] for c in zip(*rows)]
                got, = self.evaluate(body, [bits] * 3, [bits], columns[:3], f'declare {t} @llvm.fmuladd.{suffix}({t}, {t}, {t})')
                self.assertEqual(got, columns[3])

    def test_as_exact_as_metal_promises(self):
        for name, (rows, expected, limit) in PRECISE.items():
            with self.subTest(name):
                columns = [list(c) for c in zip(*rows)]
                operands, types = ', '.join(f'{F} %x{n}' for n in range(len(columns))), [F] * len(columns)
                body = '%r0 = fdiv float %x0, %x1' if name == 'fdiv' else f'%r0 = call float @air.{name}.f32({operands})'
                got, = self.evaluate(body, types, [F], columns, f'declare float @air.{name}.f32({", ".join(types)})')
                worst = max((abs(g - expected(*row)) / 2.0 ** (max(math.frexp(expected(*row))[1], -125) - 24), row, g) for row, g in zip(zip(*(air.unpack(F, air.pack(F, c)) for c in columns)), got))
                self.assertLessEqual(worst[0], limit, worst)

    def test_fmod_across_exponents(self):
        large, tiny = float.fromhex('0x1.fffffep127'), 2.0 ** -149
        rows = [(2**28, 3), (-2**28, 3), (-2**28, -2), (large, 2**-126), (large, 11 * tiny), (5 * tiny, 2 * tiny), (-tiny, 1), (-1, inf)]
        invalid = [(1, 0), (inf, 3), (nan, 1), (1, nan), (inf, inf), (inf, nan)]
        self.assertBits('fmod.f32', [F, F], F, rows + invalid, [math.fmod(x, y) for x, y in rows] + [nan] * len(invalid), 32)
        # Gaps of 1, 7, 8 and 253 bits. The shorter reductions must stop changing while the last lane continues.
        row = ((-9, 2**9, 2**10, large), (7, 7, 7, 11 * tiny))
        self.check({'fmod.v4f32': ([V4, V4], V4, [row], lambda x, y: tuple(map(math.fmod, x, y)), 0)})

    def test_fmod_near_multiples(self):
        """A quotient that is one too small leaves more than a float holds."""
        rows = []
        while len(rows) < 1 << 14:
            y = single(random.uniform(1, 2) * 2.0 ** random.randrange(-60, 60))
            x = single(random.randrange(1, 1 << random.randrange(1, 25)) * y) * (1 + random.randrange(-1, 2) * 2.0 ** -23)
            rows.append((single(x), y))
        got, = self.evaluate('%r0 = call float @air.fmod.f32(float %x0, float %x1)', [F, F], [F], [list(c) for c in zip(*rows)],
                             'declare float @air.fmod.f32(float, float)', threads=64)
        self.assertEqual([], [(x, y, g) for (x, y), g in zip(rows, got) if g != math.fmod(x, y)])

    def test_large_half_turns(self):
        large = float.fromhex('0x1.fffffep127')
        rows = [(2**24 - 1,), (2**24,), (2**127,), (-2**127,), (large,), (-large,), (inf,), (-inf,), (nan,)]
        self.assertBits('sinpi.f32', [F], F, rows, [-0.0, 0.0, 0.0, -0.0, 0.0, -0.0, nan, nan, nan], 32)
        self.assertBits('cospi.f32', [F], F, rows, [-1.0, 1.0, 1.0, 1.0, 1.0, 1.0, nan, nan, nan], 32)
        mixed = [((0.5, inf, nan, 1.0),)]
        self.check({'sinpi.v4f32': ([V4], V4, mixed, lambda x: (1.0, nan, nan, -0.0), 0),
                    'cospi.v4f32': ([V4], V4, mixed, lambda x: (-0.0, nan, nan, -1.0), 0)})

    def test_half_fmod(self):
        # 2050 - 3 * 683 loses one in half. The last quotient exceeds the precision of single.
        columns = [[2050, -2050, -6, 65504, 65504], [3, -3, 2, 0.5, 1029 * 2**-23]]
        expected = [math.fmod(x, y) for x, y in zip(*columns)]
        for expression in ['call half @air.fmod.f16(half %x0, half %x1)', 'frem half %x0, %x1']:
            with self.subTest(expression=expression):
                got, = self.evaluate('%r0 = ' + expression, [H, H], [H], columns, 'declare half @air.fmod.f16(half, half)')
                self.assertEqual(air.pack(H, got), air.pack(H, expected))

    def test_half_fmod_vector(self):
        v = '<2 x half>'
        body = f'%r0 = call {v} @air.fmod.v2f16({v} %x0, {v} %x1)'
        got, = self.evaluate(body, [v, v], [v], [[(1, 10)], [(0.1, 0.3)]], f'declare {v} @air.fmod.v2f16({v}, {v})')
        self.assertEqual(got, [(2**-12, 0.098388671875)])

    def test_division_across_exponents(self):
        """By numbers so large that the hardware takes their reciprocal for zero, and so small that a product loses its last places."""
        small, large = 2.0 ** -126, float.fromhex('0x1.fffffep127')
        rows = [(1e38, 2e38), (3e38, -3e38), (2, 2.0 ** 127), (-5, large), (3e38, 1.5), (large, 1), (large, 3), (1, 2.0 ** 126),
                (small, small), (3 * small, 5 * small), (small, 1), (1, small), (1e-15, 7e-37), (-1, 3e-37),
                (5, 3 * 2.0 ** 103), (-5, 3 * 2.0 ** 126), (large, large), (large, inf), (-large, inf), (2.0 ** 92, -inf)]
        rows = [(single(x), single(y)) for x, y in rows]
        got, = self.evaluate('%r0 = fdiv float %x0, %x1', [F, F], [F], list(zip(*rows)))
        for (x, y), g in zip(rows, got):
            with self.subTest(x=x, y=y):
                self.assertEqual(air.pack(F, [g]), air.pack(F, [single(x / y)]))

    def test_division_mixed_lanes(self):
        large = 2.0 ** 127
        x = [(large, -0.0, 1.0, -large), (inf, -1.0, 3.0, nan)]
        y = [(-large, large, -0.0, 0.25), (inf, inf, 2.0, 1.0)]
        got, = self.evaluate('%r0 = fdiv <4 x float> %x0, %x1', [V4, V4], [V4], [x, y])
        self.assertEqual(air.pack(V4, got[:1]), air.pack(V4, [(-1.0, -0.0, -inf, -inf)]))
        self.assertEqual(air.pack(F, got[1][1:3]), air.pack(F, [-0.0, 1.5]))
        self.assertTrue(math.isnan(got[1][0]) and math.isnan(got[1][3]))

    def test_powers_of_whole_numbers_are_whole(self):
        rows = [(float(x), float(y)) for y in range(1, 4) for x in range(1, 101)]
        got, = self.evaluate('%r0 = call float @air.pow.f32(float %x0, float %x1)', [F, F], [F], [list(c) for c in zip(*rows)], 'declare float @air.pow.f32(float, float)')
        self.assertEqual(got, [x ** y for x, y in rows])

    def assertBits(self, name, inputs, output, rows, expected, width):
        args = ', '.join(f'{t} %x{i}' for i, t in enumerate(inputs))
        decls = f'declare {output} @air.{name}({", ".join(inputs)})'
        got, = self.evaluate(f'%r0 = call {output} @air.{name}({args})', inputs, [output], [list(c) for c in zip(*rows)], decls)
        fmt_f, fmt_u = ('<f', '<I') if width == 32 else ('<e', '<H')
        for row, actual, want in zip(rows, got, expected):
            if math.isnan(want):
                self.assertTrue(math.isnan(actual), f'{name}{row}: want NaN, got {actual}')
            else:
                got_bits = struct.unpack(fmt_u, struct.pack(fmt_f, actual))[0]
                want_bits = struct.unpack(fmt_u, struct.pack(fmt_f, want))[0]
                self.assertEqual(got_bits, want_bits, f'{name}{row}: got {actual!r} ({got_bits:#x}), want {want!r} ({want_bits:#x})')

    def test_tanh_limits(self):
        for t, width in [(F, 32), (H, 16)]:
            with self.subTest(t):
                self.assertBits(f'tanh.f{width}', [t], t, [(nan,), (-inf,), (-0.0,), (0.0,), (inf,)], [nan, -1.0, -0.0, 0.0, 1.0], width)

    def test_tanh_of_half(self):
        inputs = [i / 2048 for i in range(-2048, 2048)]
        got, = self.evaluate('%r0 = call half @air.tanh.f16(half %x0)', [H], [H], [inputs], 'declare half @air.tanh.f16(half)', threads=64)
        for x, y in zip(inputs, got):
            want = math.tanh(x)
            self.assertLessEqual(abs(y - want), 2.0 ** (max(math.frexp(want)[1], -13) - 11), x)

    def test_round_signed_zero(self):
        rows = [(-0.5,), (-0.25,), (-0.0,), (0.0,), (0.25,), (0.5,)]
        for name, kind, width in (('round.f32', F, 32), ('round.f16', H, 16)):
            with self.subTest(name):
                self.assertBits(name, [kind], kind, rows, [-1.0, -0.0, -0.0, 0.0, 0.0, 1.0], width)

    def test_remainder_bits(self):
        tiny, large = 2.0 ** -149, float.fromhex('0x1.fffffep127')
        rows = [(0.0, -2.0), (-0.0, 2.0), (-4.0, 2.0), (-3.5, inf), (tiny, large), (3 * tiny, 2 * tiny),
                (large, 11 * tiny), (large, 2.0 ** 127), (2.0 ** 100, 3.0)]
        invalid = [(1.0, 0.0), (0.0, -0.0), (inf, 1.0), (-inf, inf), (nan, 1.0), (1.0, nan)]
        self.assertBits('remainder.f32', [F, F], F, rows + invalid, [math.remainder(x, y) for x, y in rows] + [nan] * len(invalid), 32)

    def test_remainder_mixed_lanes(self):
        x, y = (3.5, 1.5, -4.0, 2.0 ** 100), (single(0.2), 1.0, 2.0, 3.0)
        got, = self.evaluate('%r0 = call <4 x float> @air.remainder.v4f32(<4 x float> %x0, <4 x float> %x1)', [V4, V4], [V4], [[x], [y]],
                             'declare <4 x float> @air.remainder.v4f32(<4 x float>, <4 x float>)')
        self.assertEqual(air.pack(V4, got), air.pack(V4, [tuple(map(math.remainder, x, y))]))

    def test_power_signed_zero_bits(self):
        """Odd powers and odd roots of -0.0 preserve the sign bit without breaking even/fractional cases."""
        pow_rows = [
            (-0.0, 3.0), (-0.0, -3.0), (0.0, 3.0), (0.0, -3.0),
            (-0.0, 2.0), (-0.0, -2.0), (-0.0, 0.5), (-0.0, -0.5),
            (-0.0, 0.0), (-0.0, -0.0), (-2.0, 0.5), (-2.0, 0.0),
            (-1.0, 3.0), (-1.0, 2.0),
        ]
        pow_want = [
            -0.0, -inf, 0.0, inf,
            0.0, inf, 0.0, inf,
            1.0, 1.0, nan, 1.0,
            -1.0, 1.0,
        ]
        with self.subTest('pow.f32'):
            self.assertBits('pow.f32', [F, F], F,
                            pow_rows + [(-2.0, 3.0), (-2.0, 2.0), (-0.0, nan), (nan, 3.0), (nan, 0.0)],
                            pow_want + [-8.0, 4.0, nan, nan, 1.0], 32)
        for name, kind, width in (('fast_pow.f32', F, 32), ('pow.f16', H, 16)):
            with self.subTest(name):
                self.assertBits(name, [kind, kind], kind, pow_rows, pow_want, width)

        pown_rows = [(-0.0, 3), (-0.0, -3), (0.0, 3), (0.0, -3), (-0.0, 2), (-0.0, -2), (-0.0, 0), (-1.0, 3), (-1.0, 2)]
        pown_want = [-0.0, -inf, 0.0, inf, 0.0, inf, 1.0, -1.0, 1.0]
        for name, kind, width, big_odd in (('pown.f32', F, 32, 16777217), ('pown.f16', H, 16, 2049)):
            with self.subTest(name):
                self.assertBits(name, [kind, I], kind, pown_rows + [(-1.0, big_odd)], pown_want + [-1.0], width)

        rootn_rows = [(-0.0, 3), (-0.0, -3), (0.0, 3), (0.0, -3), (-0.0, 2), (-0.0, -2), (-4.0, 2), (0.0, 0), (1.0, 0), (-1.0, 0)]
        rootn_want = [-0.0, -inf, 0.0, inf, 0.0, inf, nan, nan, nan, nan]
        for name, kind, width in (('rootn.f32', F, 32), ('rootn.f16', H, 16)):
            with self.subTest(name):
                self.assertBits(name, [kind, I], kind, rootn_rows, rootn_want, width)

    def test_of_infinity(self):
        for name, pairs in {'sin': {inf: nan}, 'cos': {-inf: nan}, 'exp': {inf: inf, -inf: 0.0, nan: nan, 100.0: inf, -200.0: 0.0}, 'exp10': {39.0: inf, inf: inf}, 'sinpi': {inf: nan, 3.0: 0.0}, 'sqrt': {inf: inf, -1.0: nan, 0.0: 0.0}}.items():
            got, = self.evaluate(f'%r0 = call float @air.{name}.f32(float %x0)', [F], [F], [list(pairs)], f'declare float @air.{name}.f32(float)')
            for g, w in zip(got, pairs.values()):
                self.assertClose(g, w, 0, name)
        rows = {(0.0, 0.5): 0.0, (0.0, -1.0): inf, (inf, 0.5): inf, (inf, -0.5): 0.0, (2.0, inf): inf, (0.5, inf): 0.0, (1.0, inf): 1.0, (nan, 0.0): 1.0, (2.0, 1000.0): inf, (2.0, -1000.0): 0.0, (2.0, nan): nan, (10.0, 1e30): inf, (-2.0, 0.5): nan}
        got, = self.evaluate('%r0 = call float @air.pow.f32(float %x0, float %x1)', [F, F], [F], [list(c) for c in zip(*rows)], 'declare float @air.pow.f32(float, float)')
        for g, (row, w) in zip(got, rows.items()):
            self.assertClose(g, w, 0, f'pow{row}')
        rows = {(1.0, 0.0): inf, (-1.0, 0.0): -inf, (0.0, 0.0): nan, (1.0, inf): 0.0, (inf, 2.0): inf, (3e38, 2.0): single(1.5e38), (1e-37, 1e-37): 1.0}
        got, = self.evaluate('%r0 = fdiv float %x0, %x1', [F, F], [F], [list(c) for c in zip(*rows)])
        for g, (row, w) in zip(got, rows.items()):
            self.assertClose(g, w, 1e-6, f'{row}')

    def test_products_that_are_zero_beside_zero(self):
        """The compiler makes one operation of two such choices and their product."""
        body = '''%a = fcmp oeq float %x0, 0.0
%b = fcmp oeq float %x1, 0.0
%c = select i1 %b, float 0.0, float %x0
%d = select i1 %a, float 0.0, float %x1
%r0 = fmul nsz float %c, %d'''
        got, = self.evaluate(body, [F, F], [F], [[inf, 0.0, nan, -0.0, inf, 3.0], [0.0, -inf, 0.0, nan, 2.0, -2.0]])
        self.assertEqual([0.0, 0.0, 0.0, 0.0, inf, -6.0], got)

    def test_coordinate_limits(self):
        """A precise function has them in a module of fast math too. Halves have the fast functions only, which leave infinities out."""
        angles = {'atan': math.atan, 'atanpi': lambda y: math.atan(y) / math.pi, 'atan2': math.atan2, 'atan2pi': lambda y, x: math.atan2(y, x) / math.pi}
        functions, values = angles | {'hypot': math.hypot}, [0.0, -0.0, 1.0, -1.0, nan]
        for t, suffix, flags, functions, values in ((F, 'f32', '', functions, values + [inf, -inf]), (F, 'f32', 'fast', angles, values + [inf, -inf]), (H, 'f16', '', functions, values)):
            for name, reference in functions.items():
                unary = name in ('atan', 'atanpi')
                rows = [(v,) for v in values if abs(v) != 1] if unary else [(y, x) for y, x in pairs(values, values) if abs(y) != 1 or abs(x) != 1]
                args = f'{t} %x0' if unary else f'{t} %x0, {t} %x1'
                inputs = [t] * len(rows[0])
                got, = self.evaluate(f'%r0 = call {flags} {t} @air.{name}.{suffix}({args})', inputs, [t], list(zip(*rows)),
                                     f'declare {t} @air.{name}.{suffix}({", ".join(inputs)})')
                for row, g in zip(rows, got):
                    with self.subTest(name, t=t, flags=flags, row=row):
                        want = reference(*row)
                        if math.isnan(want):
                            self.assertTrue(math.isnan(g))
                        else:
                            self.assertEqual(air.pack(t, [g]), air.pack(t, [want]))

    def test_coordinate_scales(self):
        large = (float.fromhex('0x1.ffed84p127'), float.fromhex('0x1.13171cp122'))
        floats = [(1e38, 2e38), (-2e38, 1e38), large, (2.0 ** -126, 2.0 ** -126), (2.0 ** -63, 2.0 ** -64)]
        for name, t, suffix, rows, reference, limit in (('atan2', F, 'f32', floats, math.atan2, 6), ('hypot', F, 'f32', floats, math.hypot, 4),
                                                        ('hypot', H, 'f16', [(32768, 30208), (64640, 10600)], math.hypot, 1)):
            columns = [air.unpack(t, air.pack(t, c)) for c in zip(*rows)]
            got, = self.evaluate(f'%r0 = call {t} @air.{name}.{suffix}({t} %x0, {t} %x1)', [t, t], [t], columns, f'declare {t} @air.{name}.{suffix}({t}, {t})')
            for row, g in zip(zip(*columns), got):
                with self.subTest(name, t=t, row=row):
                    want = reference(*row)
                    self.assertLessEqual(abs(g - want), limit * 2.0 ** (math.frexp(want)[1] - (24 if t == F else 11)))

    def test_coordinate_lanes(self):
        t = '<4 x float>'
        row = ((inf, -0.0, 1e38, 1.0), (-inf, -0.0, 2e38, nan))
        self.check({'atan2pi.v4f32': ([t, t], t, [row], lambda y, x: tuple(math.atan2(a, b) / math.pi for a, b in zip(y, x)), 1e-6)})

    def test_fast_math_chooses_the_number_beside_nan(self):
        self.check({name: CASES[name] for name in ('fmin.f32', 'fmax.f32', 'saturate.f32')}, flags='fast')

    def test_nextafter(self):
        for t, width, precision, least, largest in [(F, 32, 24, 2**-149, (2 - 2**-23) * 2**127),
                                                    (H, 16, 11, 2**-24, 65504)]:
            up, down = 1 + 2**(1 - precision), 1 - 2**-precision
            with self.subTest(t):
                self.assertBits(f'nextafter.f{width}', [t, t], t,
                                [(0.0, -0.0), (-0.0, 0.0), (0.0, -1), (-0.0, 1), (1, 1), (1, 0), (-1, -2),
                                 (largest, inf), (-inf, 0), (inf, inf), (nan, 1), (1, nan)],
                                [-0.0, 0.0, -least, least, 1, down, -up, inf, -largest, inf, nan, nan], width)
            with self.subTest(t, lanes=4):
                v, op = f'<4 x {t}>', f'air.nextafter.v4f{width}'
                cols = [[(1, -1, 0.0, -0.0)], [(2, 0, -0.0, 0.0)]]
                got, = self.evaluate(f'%r0 = call {v} @{op}({v} %x0, {v} %x1)', [v, v], [v], cols, f'declare {v} @{op}({v}, {v})')
                self.assertEqual(air.pack(v, got), air.pack(v, [(up, -down, -0.0, 0.0)]))

    def test_counts_of_zero(self):
        self.check(ZERO_IS_DEFINED, ', i1 false')

    def test_reflected_argument_cannot_recurse_again(self):
        # The second invocation still runs all effects before the comparison.
        functions = """define internal float @reflect(float %x, ptr %p) {
%a = load i32, ptr %p
%b = add i32 %a, 1
store i32 %b, ptr %p
%neg = fcmp olt float %x, 0.0
br i1 %neg, label %again, label %done
again:
%y = fneg float %x
%z = call float @reflect(float %y, ptr %p)
%answer = fneg float %z
ret float %answer
done:
%v = fadd float %x, 1.0
ret float %v }"""
        body = """%p = alloca i32
store i32 0, ptr %p
%r0 = call float @reflect(float %x0, ptr %p)
%r1 = load i32, ptr %p"""
        values, counts = self.evaluate(body, [F], [F, I], [[-2, -0.0, 0.0, 3, nan]], functions)
        self.assertEqual(counts, [2, 1, 1, 1, 1])
        self.assertEqual(values[:4], [-3, 1, 1, 4])
        self.assertTrue(math.isnan(values[4]))

    GUARDED = """declare float @air.fabs.f32(float)
define internal float @left(float %x) {
%y = call float @air.fabs.f32(float %x)
%c = fcmp olt float %y, 7.5
br i1 %c, label %go, label %stop
go:
%v = call float @right(float %y)
ret float %v
stop: ret float 9.0 }
define internal float @right(float %x) {
%c = fcmp ult float %x, 7.5
br i1 %c, label %stop, label %go
go:
%v = call float @left(float %x)
ret float %v
stop: ret float 3.0 }"""

    def test_calls_under_disjoint_comparisons(self):
        body = '%r0 = call float @left(float %x0)\n%r1 = call float @right(float %x0)'
        left, right = self.evaluate(body, [F], [F, F], [[-8, 0, 7, 7.5, 9, nan]], self.GUARDED)
        self.assertEqual(left, [9, 3, 3, 9, 9, 9])
        self.assertEqual(right, [3, 3, 3, 9, 9, 3])

    def test_unproved_cycles_are_still_refused(self):
        for what, functions in {
            'equality': self.GUARDED.replace('fcmp olt', 'fcmp ole'),
            'unordered': self.GUARDED.replace('fcmp olt', 'fcmp ult').replace('fcmp ult float %x', 'fcmp olt float %x'),
            'different bound': self.GUARDED.replace('%x, 7.5', '%x, 5.0'),
            'different value': self.GUARDED.replace('@right(float %y)', '@right(float %x)'),
            'zero after flushing': self.GUARDED.replace('7.5', '0.0'),
            'subnormal bound': self.GUARDED.replace('7.5', '0x36A0000000000000'),
            'same destination': self.GUARDED.replace('%go, label %stop', '%go, label %go'),
            'second caller': self.GUARDED.replace('stop: ret float 9.0', 'stop: br label %go'),
            'nonduplicable helper': self.GUARDED.replace('@right(float %x) {', '@right(float %x) noduplicate {'),
            'nonduplicable call': self.GUARDED.replace('%c = fcmp ult', '%a = call float @air.fabs.f32(float %x) noduplicate\n%c = fcmp ult'),
            'another recursive call': self.GUARDED.replace('stop: ret float 3.0', 'stop: %w = call float @right(float %x)\nret float %w'),
        }.items():
            with self.subTest(what), self.assertRaisesRegex(lab.Refused, 'calls itself'):
                lab.compile(air.assemble(air.kernel('%r0 = call float @left(float %x0)', [F], [F], functions)), lab.COMPUTE)

    def test_unknown_function(self):
        with self.assertRaisesRegex(lab.Refused, r'air\.no_such_function\.f32'):
            self.evaluate('%r0 = call float @air.no_such_function.f32(float %x0)', [F], [F], [[1.0]], 'declare float @air.no_such_function.f32(float)')

    def test_integers_of_other_widths(self):
        values = [0, 1, 2, 3, 6, 29, -1, 0x12345678]
        got = self.evaluate("""%two = trunc i32 %x0 to i2
%five = trunc i32 %x0 to i5
%other = xor i5 %five, -1
%high = lshr i5 %other, 2
%r1 = zext i5 %high to i32
br label %start
start:
switch i2 %two, label %after [ i2 1, label %one
i2 -2, label %minus ]
one:
br label %after
minus:
br label %after
after:
%small = phi i2 [ -1, %start ], [ 0, %one ], [ 1, %minus ]
%r0 = zext i2 %small to i32""", ['i32'], ['i32', 'i32'], [values])
        self.assertEqual([[{1: 0, 2: 1}.get(v & 3, 3) for v in values], [(~v & 31) >> 2 for v in values]], got)
        with self.assertRaisesRegex(lab.Refused, 'The instruction bitcast .* widths'):
            self.evaluate('%a = trunc i32 %x0 to i24\n%b = bitcast i24 %a to <3 x i8>\n%c = extractelement <3 x i8> %b, i32 0\n%r0 = zext i8 %c to i32', ['i32'], ['i32'], [[1]])

    def test_arithmetic_of_other_widths(self):
        pairs = [(a, b) for a in (0, 1, 7, 100, 0x7fffff, 0x800000, 0xfffffe, 0x123456) for b in (1, 3, 8, 17, 0x7ffffe, 0x800001, 0xffffff)]
        signed = lambda v: v - (v >> 23 << 24)
        quotient = lambda a, b: abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)
        cases = {'add': lambda a, b: a + b, 'sub': lambda a, b: a - b, 'mul': lambda a, b: a * b, 'udiv': lambda a, b: a // b, 'urem': lambda a, b: a % b,
                 'sdiv': lambda a, b: quotient(signed(a), signed(b)), 'srem': lambda a, b: signed(a) - quotient(signed(a), signed(b)) * signed(b),
                 'shl': lambda a, b: a << b % 24, 'ashr': lambda a, b: signed(a) >> b % 24}
        for name, result in cases.items():
            with self.subTest(name):
                amount = '%n = urem i24 %q, 24' if name in ('shl', 'ashr') else '%n = or i24 %q, 0'
                got = self.evaluate(f'%p = trunc i32 %x0 to i24\n%q = trunc i32 %x1 to i24\n{amount}\n%v = {name} i24 %p, %n\n%r0 = zext i24 %v to i32\n%r1 = sext i24 %v to i32\n%less = icmp slt i24 %v, %q\n%r2 = zext i1 %less to i32',
                                    ['i32', 'i32'], ['i32'] * 3, list(zip(*pairs)))
                want = [result(a, b) & 0xffffff for a, b in pairs]
                self.assertEqual([want, [signed(w) for w in want], [int(signed(w) < signed(b)) for w, (_, b) in zip(want, pairs)]], got)

    def test_types_without_a_register(self):
        """Those that LLVM's own passes make of others: vectors are held in larger ones, wider integers are refused."""
        numbers = [[3, -7, 0x7654321], [2, 5, -6], [1, 1000000, 9]]
        for whole, given in (('<3 x i64>', '<6 x i32>'), ('<3 x i32>', '<12 x i8>'), ('<4 x i32>', 'i128')):
            element = whole[5:-1]
            body = '\n'.join(f'%n{n} = sext i32 %x{n} to i64\n%c{n} = trunc i64 %n{n} to {element}' if element == 'i32' else f'%c{n} = sext i32 %x{n} to i64' for n in range(3)) + f"""
%w0 = insertelement {whole} undef, {element} %c0, i32 0
%w1 = insertelement {whole} %w0, {element} %c1, i32 1
%w2 = insertelement {whole} %w1, {element} %c2, i32 2
%g = bitcast {whole} %w2 to {given}
%f = freeze {given} %g
%d = bitcast {given} %f to {whole}
""" + '\n'.join(f'%e{n} = extractelement {whole} %d, i32 {n}\n%h{n} = lshr {element} %e{n}, {8 * n}\n' + (f'%r{n} = trunc i64 %h{n} to i32' if element == 'i64' else f'%r{n} = add i32 %h{n}, 0') for n in range(3))
            with self.subTest(given):
                if given == 'i128':
                    with self.assertRaisesRegex(lab.Refused, f'The type {given} is not supported'):
                        self.evaluate(body, ['i32'] * 3, ['i32'] * 3, numbers)
                    continue
                want = [[(v & (1 << int(element[1:])) - 1) >> 8 * n & 0xffffffff for v in row] for n, row in enumerate(numbers)]
                self.assertEqual(want, [[v & 0xffffffff for v in row] for row in self.evaluate(body, ['i32'] * 3, ['i32'] * 3, numbers)])

    def test_vectors_of_ten(self):
        """Multiplies the lanes in turn, takes %x1 of them, and shuffles them with others."""
        got = self.evaluate("""br label %each
each:
%v = phi <10 x i32> [ <i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10>, %0 ], [ %w, %each ]
%k = phi i32 [ 0, %0 ], [ %next, %each ]
%old = extractelement <10 x i32> %v, i32 %k
%new = mul i32 %old, %x0
%w = insertelement <10 x i32> %v, i32 %new, i32 %k
%next = add i32 %k, 1
%end = icmp eq i32 %next, 10
br i1 %end, label %done, label %each
done:
%r0 = extractelement <10 x i32> %w, i32 %x1
%large = add <10 x i32> %w, splat (i32 100)
%some = shufflevector <10 x i32> %w, <10 x i32> %large, <10 x i32> <i32 9, i32 0, i32 10, i32 19, i32 1, i32 2, i32 3, i32 4, i32 15, i32 5>
%r1 = extractelement <10 x i32> %some, i32 %x1
%r2 = extractelement <10 x i32> %some, i32 3""", ['i32', 'i32'], ['i32'] * 3, [[2] * 10, list(range(10))])
        self.assertEqual([[2 * n for n in range(1, 11)], [20, 2, 102, 120, 4, 6, 8, 10, 112, 12], [120] * 10], got)
        with self.assertRaisesRegex(lab.Refused, 'A vector of 10 lanes in memory'):
            self.evaluate('%w = load <10 x i32>, ptr addrspace(1) %p0\n%r0 = extractelement <10 x i32> %w, i32 7', ['i32'], ['i32'], [[1]])

    def test_one_bit_comparisons_and_bitcasts(self):
        pairs = [(a, b) for a in (0, 1) for b in (0, 1)]
        predicates = [
            ('eq', lambda a, b: a == b), ('ne', lambda a, b: a != b),
            ('ult', lambda a, b: a < b), ('ule', lambda a, b: a <= b),
            ('ugt', lambda a, b: a > b), ('uge', lambda a, b: a >= b),
            ('slt', lambda a, b: -a < -b), ('sle', lambda a, b: -a <= -b),
            ('sgt', lambda a, b: -a > -b), ('sge', lambda a, b: -a >= -b),
        ]
        lines = ['%a = trunc i32 %x0 to i1', '%b = trunc i32 %x1 to i1',
                 '%va0 = insertelement <4 x i1> zeroinitializer, i1 %a, i32 1',
                 '%vb0 = insertelement <4 x i1> zeroinitializer, i1 %b, i32 1',
                 '%va = insertelement <4 x i1> %va0, i1 %b, i32 3',
                 '%vb = insertelement <4 x i1> %vb0, i1 %a, i32 3']
        for n, (pred, _) in enumerate(predicates):
            lines.append(f'%s{n} = icmp {pred} i1 %a, %b')
            lines.append(f'%v{n} = icmp {pred} <4 x i1> %va, %vb')
            lines.append(f'%v{n}a = extractelement <4 x i1> %v{n}, i32 1')
            lines.append(f'%v{n}b = extractelement <4 x i1> %v{n}, i32 3')
            lines.append(f'%z{n}0 = zext i1 %s{n} to i32')
            lines.append(f'%z{n}1 = zext i1 %v{n}a to i32')
            lines.append(f'%z{n}2 = zext i1 %v{n}b to i32')
            lines.append(f'%m{n} = shl i32 %z{n}1, 1')
            lines.append(f'%h{n} = shl i32 %z{n}2, 2')
            lines.append(f'%t{n} = or i32 %z{n}0, %m{n}')
            lines.append(f'%r{n} = or i32 %t{n}, %h{n}')
        got = self.evaluate('\n'.join(lines), ['i32', 'i32'], ['i32'] * len(predicates), list(zip(*pairs)))
        for n, (pred, fn) in enumerate(predicates):
            with self.subTest(pred):
                want = [int(fn(a, b)) | (int(fn(a, b)) << 1) | (int(fn(b, a)) << 2) for a, b in pairs]
                self.assertEqual(want, got[n])

        bits = [0, 1, 0x5a, 0xa5, 0xff, 0x1234, 0x8001, 0xffff]
        cast_body = """%b8 = trunc i32 %x0 to i8
%v8 = bitcast i8 %b8 to <8 x i1>
%v8f = xor <8 x i1> %v8, <i1 true, i1 false, i1 true, i1 false, i1 false, i1 false, i1 false, i1 true>
%o8 = bitcast <8 x i1> %v8f to i8
%r0 = zext i8 %o8 to i32
%b16 = trunc i32 %x0 to i16
%v16 = bitcast i16 %b16 to <16 x i1>
%o16 = bitcast <16 x i1> %v16 to i16
%r1 = zext i16 %o16 to i32
%pair2 = bitcast <16 x i1> %v16 to <2 x i8>
%v16b = bitcast <2 x i8> %pair2 to <16 x i1>
%o16b = bitcast <16 x i1> %v16b to i16
%r2 = zext i16 %o16b to i32"""
        self.assertEqual([[(v & 0xff) ^ 0x85 for v in bits], [v & 0xffff for v in bits], [v & 0xffff for v in bits]],
                         self.evaluate(cast_body, ['i32'], ['i32'] * 3, [bits]))

    def test_resource_pointers_through_phi_and_comparison(self):
        body = """%local = alloca [2 x ptr addrspace(1)]
%l0 = getelementptr [2 x ptr addrspace(1)], ptr %local, i64 0, i64 0
%l1 = getelementptr [2 x ptr addrspace(1)], ptr %local, i64 0, i64 1
store ptr addrspace(1) %u, ptr %l0
store ptr addrspace(1) %v, ptr %l1
%lp = addrspacecast ptr %local to ptr addrspace(8)
%tp = addrspacecast ptr %arr to ptr addrspace(8)
%use_local = icmp eq i32 %x0, 0
br i1 %use_local, label %from_local, label %from_table
from_local:
br label %join
from_table:
br label %join
join:
%picked = phi ptr addrspace(8) [ %lp, %from_local ], [ %tp, %from_table ]
%elem = getelementptr ptr addrspace(1), ptr addrspace(8) %picked, i64 1
%buf = load ptr addrspace(1), ptr addrspace(8) %elem
%r0 = load i32, ptr addrspace(1) %buf
%eq_local = icmp eq ptr addrspace(8) %picked, %lp
%eq_table = icmp eq ptr addrspace(8) %picked, %tp
%not_null = icmp ne ptr addrspace(8) %tp, null
%a = zext i1 %eq_local to i32
%b = zext i1 %eq_table to i32
%c = zext i1 %not_null to i32
%ab = shl i32 %b, 1
%ac = shl i32 %c, 2
%t0 = or i32 %a, %ab
%r1 = or i32 %t0, %ac"""
        extra = [
            ('ptr addrspace(1) %u', '!"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read"'),
            ('ptr addrspace(1) %v', '!"air.buffer", !"air.location_index", i32 4, i32 1, !"air.read"'),
            ('ptr %arr', '!"air.buffer", !"air.location_index", i32 5, i32 2, !"air.read"'),
        ]
        source = air.kernel(body, ['i32'], ['i32', 'i32'], extra=extra)
        nir, header = lab.compile(air.assemble(source), lab.COMPUTE)
        sel = lab.Buffer(air.pack('i32', [0, 1]))
        out0, out1 = lab.Buffer(bytes(8)), lab.Buffer(bytes(8))
        b3, b4, b5, b6 = (lab.Buffer(air.pack('i32', [v])) for v in (11, 22, 33, 44))
        buffers = {0: sel.address, 1: out0.address, 2: out1.address, 3: b3.address, 4: b4.address, 5: b5.address, 6: b6.address}
        lab.dispatch(nir, header, lab.record(header, lab.Heap(), buffers), (2, 1, 1), (1, 1, 1))
        self.assertEqual([22, 44], air.unpack('i32', out0.bytes()))
        self.assertEqual([5, 6], air.unpack('i32', out1.bytes()))

    def test_two_results(self):
        sine, cosine = self.evaluate('%c = alloca float\n%r0 = call float @air.sincos.f32(float %x0, ptr %c)\n%r1 = load float, ptr %c', [F], [F, F], [GENERAL],
                                     'declare float @air.sincos.f32(float, ptr)')
        for x, s, c in zip(GENERAL, sine, cosine):
            self.assertClose(s, math.sin(x), 1e-4, x)
            self.assertClose(c, math.cos(x), 1e-4, x)

    def test_two_results_of_bfloat(self):
        sine, cosine, whole, part, exponent, significand = self.evaluate('''%c = alloca bfloat
%e = alloca i32
%r0 = call bfloat @air.sincos.bf16(bfloat %x0, ptr %c)
%r1 = load bfloat, ptr %c
%r3 = call bfloat @air.fract.bf16(bfloat %x0, ptr %c)
%r2 = load bfloat, ptr %c
%r5 = call bfloat @air.frexp.bf16(bfloat %x0, ptr %e)
%r4 = load i32, ptr %e''', [B], [B, B, B, B, I, B], [[2.5, -0.25, -1e-9]], '''declare bfloat @air.sincos.bf16(bfloat, ptr)
declare bfloat @air.fract.bf16(bfloat, ptr)
declare bfloat @air.frexp.bf16(bfloat, ptr)''')
        for x, *got in zip([2.5, -0.25], sine, cosine):
            self.assertClose(tuple(got), (math.sin(x), math.cos(x)), 2**-7, x)
        self.assertEqual((whole, part), ([2.0, -1.0, -1.0], [0.5, 0.75, 1 - 2**-8]))
        self.assertEqual((exponent[:2], significand[:2]), ([2, -1], [0.625, -0.5]))

    def test_whole_part_beside_the_fraction(self):
        part, whole = self.evaluate('%c = alloca float\n%r0 = call float @air.fract.f32(float %x0, ptr %c)\n%r1 = load float, ptr %c', [F], [F, F], [[2.75, -2.75]],
                                    'declare float @air.fract.f32(float, ptr)')
        self.assertEqual([[0.75, 0.25], [2.0, -3.0]], [part, whole])

    def test_coordinates_of_a_rate_map(self):
        """AdrenoRateMap squeezes nothing, so the functions look at nothing of it."""
        body = '\n'.join(f'%r{n} = call <2 x float> @air.map_{way}_coordinates.v2f32.p2i8.i32(<2 x float> %x0, ptr addrspace(2) null, i32 0)'
                         for n, way in enumerate(('screen_to_physical', 'physical_to_screen')))
        places = [(0.0, 0.0), (17.25, 3.5)]
        got = self.evaluate(body, ['<2 x float>'], ['<2 x float>'] * 2, [places],
                            '\n'.join(f'declare <2 x float> @air.map_{way}_coordinates.v2f32.p2i8.i32(<2 x float>, ptr addrspace(2), i32)'
                                      for way in ('screen_to_physical', 'physical_to_screen')))
        self.assertEqual([places, places], [[tuple(p) for p in column] for column in got])

    def test_barrier_of_opencl(self):
        """Its flags, order and scope may be variables, and a fence swaps the two flags."""
        got, = self.evaluate("""call void @air.wg.barrier(i32 %x0, i32 1)
%two = trunc i32 %x0 to i2
%swapped = call i2 @llvm.bitreverse.i2(i2 %two)
%r0 = zext i2 %swapped to i32
call void @air.atomic.fence(i32 %r0, i32 4, i32 1)
call void @air.wg.barrier(i32 %x0, i32 %x0)
call void @air.atomic.fence(i32 %r0, i32 %x0, i32 %x0)""", [I], [I], [[1, 2, 3, 4]],
                             'declare void @air.wg.barrier(i32, i32)\ndeclare i2 @llvm.bitreverse.i2(i2)\ndeclare void @air.atomic.fence(i32, i32, i32)')
        self.assertEqual([2, 1, 3, 0], got)

    def test_barrier_scopes(self):
        """A barrier wider than a threadgroup also empties the cache of the thread's core, which is one more instruction. OpenCL's may have a
        variable for a scope, and is as wide as they get then."""
        def size(function, operands, scope):
            barrier = f'call void @air.{function}({"i32 1, " * operands}i32 {scope})\n'
            body = ''.join(f'store volatile i32 {n}, ptr addrspace(1) %p1\n{barrier}' for n in range(64)) + '%r0 = add i32 %x0, 0'
            return lab.compile(air.assemble(air.kernel(body, [I], [I], f'declare void @air.{function}({"i32, " * operands}i32)')), lab.COMPUTE)[1].codeBytes[0]
        for function, operands in (('wg.barrier', 1), ('wg.barrier', 2), ('simdgroup.barrier', 1), ('simdgroup.barrier', 2), ('atomic.fence', 2)):
            with self.subTest(function, operands=operands):
                self.assertGreater(min(size(function, operands, scope) for scope in (2, 3, 5)), max(size(function, operands, scope) for scope in (0, 1, 4)))
                self.assertEqual(size(function, operands, 2), size(function, operands, '%x0'))
        for operands, scope in itertools.product((1, 2), (1, 2, '%x0')):
            with self.subTest('A simdgroup does not wait for the others', operands=operands, scope=scope):
                self.assertLess(size('simdgroup.barrier', operands, scope), size('wg.barrier', operands, scope))

    def test_inline_assembly(self):
        """Chromium has an empty statement in each of its loops."""
        loop = """br label %start
start:
br label %loop
loop:
%turn = phi i32 [ 0, %start ], [ %next, %loop ]
call void asm sideeffect "TEXT", ""()
%next = add i32 %turn, 1
%more = icmp slt i32 %next, %x0
br i1 %more, label %loop, label %after
after:
%r0 = add i32 %next, 0"""
        got, = self.evaluate(loop.replace('TEXT', ''), [I], [I], [[1, 2, 5]])
        self.assertEqual([1, 2, 5], got)
        with self.assertRaisesRegex(lab.Refused, 'Inline assembly'):
            self.evaluate(loop.replace('TEXT', 'nop'), [I], [I], [[1]])

    def test_loops_that_hand_values_round_compile_as_fast_as_others(self):
        """Mesa's nir_unsigned_upper_bound went through all loops before a value again, for each value of each loop. The sum is multiplied by what
        only that bound shows to be zero: with nothing left for the back end, its time does not hide the difference."""
        took = []
        for handed_round in (False, True):
            text, before, held, total = 'br label %start\nstart:\nbr label %loop0\n', '%start', ['%x0'] * 800, '%x0'
            for l in range(20):
                now = [f'%v{l}.{k}' for k in range(len(held))]
                then = [*now[1:], f'%w{l}.0'] if handed_round else [f'%w{l}.{k}' for k in range(len(now))]
                text += f'loop{l}:\n%n{l} = phi i32 [ 0, {before} ], [ %m{l}, %turn{l} ]\n%s{l} = phi i32 [ {total}, {before} ], [ %t{l}.{len(now) - 1}, %turn{l} ]\n'
                text += ''.join(f'{v} = phi i32 [ {was}, {before} ], [ {next}, %turn{l} ]\n' for v, was, next in zip(now, held, then))
                text += f'%c{l} = icmp ult i32 %n{l}, %x0\nbr i1 %c{l}, label %turn{l}, label %loop{l + 1}\nturn{l}:\n%m{l} = add i32 %n{l}, 1\n'
                text += ''.join(f'%t{l}.{k} = xor i32 {f"%t{l}.{k - 1}" if k else f"%s{l}"}, {v}\n' for k, v in enumerate(now))
                text += ''.join(f'%w{l}.{k} = add i32 {v}, 16\n' for k, v in enumerate(now) if f'%w{l}.{k}' in then) + f'br label %loop{l}\n'
                before, held, total = f'%loop{l}', now, f'%s{l}'
            text += f'loop20:\n%low = and i32 %x0, 4095\n%never = icmp ugt i32 %low, 5000\n%zero = zext i1 %never to i32\n%r0 = mul i32 {total}, %zero'
            bitcode = air.assemble(air.kernel(text, [I], [I]))
            start = time.process_time()
            lab.compile(bitcode, lab.COMPUTE)
            took.append(time.process_time() - start)
        self.assertLess(took[1], 2 * took[0])

    def test_atomics_of_64_bits(self):
        bitcode = air.assemble("""define void @test(ptr addrspace(1) %most, i32 %i) {
%turned = mul i32 %i, 37
%high = and i32 %turned, 63
%pair0 = insertelement <2 x i32> undef, i32 %i, i32 0
%pair = insertelement <2 x i32> %pair0, i32 %high, i32 1
%whole = bitcast <2 x i32> %pair to i64
%least = getelementptr i64, ptr addrspace(1) %most, i64 1
call void @air.atomic.global.max.u.i64(ptr addrspace(1) %most, i64 %whole, i32 0, i32 2, i1 true)
call void @air.atomic.global.min.u.i64(ptr addrspace(1) %least, i64 %whole, i32 0, i32 2, i1 true)
ret void
}
declare void @air.atomic.global.max.u.i64(ptr addrspace(1), i64, i32, i32, i1)
declare void @air.atomic.global.min.u.i64(ptr addrspace(1), i64, i32, i32, i1)
!air.kernel = !{!0}
!0 = !{ptr @test, !{}, !{!1, !2}}
!1 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write"}
!2 = !{i32 1, !"air.thread_position_in_grid"}
""")
        nir, header = lab.compile(bitcode, lab.COMPUTE)
        memory = lab.Buffer(struct.pack('<2Q', 0, 2**64 - 1))
        lab.dispatch(nir, header, lab.record(header, lab.Heap(), {0: memory.address}), (1, 1, 1), (64, 1, 1))
        brought = [(n * 37 % 64 << 32) | n for n in range(64)]
        self.assertEqual((max(brought), min(brought)), struct.unpack('<2Q', memory.bytes()))

    def test_any_and_all(self):
        rows = [(0, 0, 0), (1, 0, 1), (1, 1, 1)]
        any_, all_ = self.evaluate('%b = icmp ne <3 x i32> %x0, zeroinitializer\n%r0 = call i1 @air.any.v3i1(<3 x i1> %b)\n%r1 = call i1 @air.all.v3i1(<3 x i1> %b)', ['<3 x i32>'],
                                   ['i1', 'i1'], [rows], 'declare i1 @air.any.v3i1(<3 x i1>)\ndeclare i1 @air.all.v3i1(<3 x i1>)')
        self.assertEqual(any_, [0, 1, 1])
        self.assertEqual(all_, [0, 0, 1])

    def test_a_shuffle_from_a_constant_lane_is_a_broadcast(self):
        """Not only by its result: the GPU goes through the lanes one after the other for a shuffle."""
        for t in ('i32', 'half', '<4 x float>'):
            kind = {'i32': 's.i32', 'half': 'f16', '<4 x float>': 'v4f32'}[t]
            shuffle, broadcast = (lab.compile(air.assemble(air.kernel(f'%r0 = call {t} @air.{name}.{kind}({t} %x0, i16 2)', [t], [t], f'declare {t} @air.{name}.{kind}({t}, i16)')), lab.COMPUTE)[0]
                                  for name in ('simd_shuffle', 'simd_broadcast'))
            with self.subTest(t):
                self.assertEqual(broadcast, shuffle)

    def test_simdgroup(self):
        """Against the lanes the driver reports, whatever their number."""
        count = 64
        values = [(7 * n) % 23 - 5 for n in range(count)]
        calls = {
            'simd_sum.s.i32': ('i32', '', lambda v, lane: sum(v)), 'simd_product.s.i32': ('i32', '', lambda v, lane: signed(math.prod(v), 32)),
            'simd_min.s.i32': ('i32', '', lambda v, lane: min(v)), 'simd_max.s.i32': ('i32', '', lambda v, lane: max(v)),
            'simd_prefix_exclusive_sum.s.i32': ('i32', '', lambda v, lane: sum(v[:lane])), 'simd_prefix_inclusive_sum.s.i32': ('i32', '', lambda v, lane: sum(v[:lane + 1])),
            'simd_broadcast.s.i32': ('i32', ', i16 2', lambda v, lane: v[2]), 'simd_broadcast_first.s.i32': ('i32', '', lambda v, lane: v[0]),
            'simd_shuffle.s.i32': ('i32', ', i16 2', lambda v, lane: v[2]),
            'simd_shuffle_xor.s.i32': ('i32', ', i16 1', lambda v, lane: v[lane ^ 1]), 'simd_shuffle_rotate_down.s.i32': ('i32', ', i16 3', lambda v, lane: v[(lane + 3) % len(v)]),
            'simd_shuffle_rotate_up.s.i32': ('i32', ', i16 3', lambda v, lane: v[(lane - 3) % len(v)]),
            'simd_shuffle_down.s.i32': ('i32', ', i16 1', lambda v, lane: v[min(lane + 1, len(v) - 1)]),
            'simd_shuffle_up.s.i32': ('i32', ', i16 1', lambda v, lane: v[max(lane - 1, 0)]),
            'quad_sum.s.i32': ('i32', '', lambda v, lane: sum(v[lane & ~3:(lane & ~3) + 4])), 'quad_broadcast.s.i32': ('i32', ', i16 3', lambda v, lane: v[lane | 3]),
            'quad_shuffle.s.i32': ('i32', ', i16 1', lambda v, lane: v[lane & ~3 | 1]), 'quad_shuffle_xor.s.i32': ('i32', ', i16 2', lambda v, lane: v[lane ^ 2]),
            'simd_sum.bf16': (B, '', lambda v, lane: sum(v)), 'simd_max.bf16': (B, '', lambda v, lane: max(v)), 'simd_prefix_inclusive_sum.bf16': (B, '', lambda v, lane: sum(v[:lane + 1])),
            'simd_shuffle_xor.bf16': (B, ', i16 1', lambda v, lane: v[lane ^ 1]), 'quad_max.bf16': (B, '', lambda v, lane: max(v[lane & ~3:(lane & ~3) + 4])),
            'quad_shuffle_rotate_down.s.i32': ('i32', ', i16 1', lambda v, lane: v[lane & ~3 | (lane + 1) & 3]),
        }
        body = '%a = trunc i32 %lane to i16\n%b = add i16 %a, 0\n%r0 = add i32 %lane, 0\n%y0 = sitofp i32 %x0 to bfloat\n'
        declarations, outputs = '', [I]
        for n, (name, (t, operand, _)) in enumerate(calls.items(), 1):
            body += f'%r{n} = call {t} @air.{name}({t} %{"y" if t == B else "x"}0{operand})\n'
            declarations += f'declare {t} @air.{name}({t}{", i16" if operand else ""})\n'
            outputs.append(t)
        # Past the end of its segment of lanes, a shuffle takes the fill value.
        fills = {'simd_shuffle_and_fill_down.s.i32': (4, lambda v, lane: v[lane + 1] if lane % 4 < 3 else v[lane - 3] + 100),
                 'simd_shuffle_and_fill_up.s.i32': (4, lambda v, lane: v[lane - 1] if lane % 4 else v[lane + 3] + 100),
                 'quad_shuffle_and_fill_down.s.i32': (4, lambda v, lane: v[lane + 1] if lane % 4 < 3 else v[lane - 3] + 100),
                 'quad_shuffle_and_fill_up.s.i32': (2, lambda v, lane: v[lane - 1] if lane % 2 else v[lane + 1] + 100)}
        body += '%fill = add i32 %x0, 100\n'
        for n, (name, (segment, _)) in enumerate(fills.items(), len(outputs)):
            body += f'%r{n} = call i32 @air.{name}(i32 %x0, i32 %fill, i16 1, i16 {segment})\n'
            declarations += f'declare i32 @air.{name}(i32, i32, i16, i16)\n'
            outputs.append(I)
        results = self.evaluate(body, [I], outputs, [values], declarations, threads=count, extra=[('i32 %lane', '!"air.thread_index_in_simdgroup"')])
        lanes = results[0]
        size = max(lanes) + 1
        self.assertGreaterEqual(size, 4)
        for (name, expected), got in zip([(k, v[2]) for k, v in calls.items()] + [(k, v[1]) for k, v in fills.items()], results[1:]):
            with self.subTest(name):
                for i, lane in enumerate(lanes):
                    group = values[i - lane:i - lane + size]
                    want = expected(group, lane)
                    if want is not None:
                        self.assertEqual(got[i], want, f'{name} in lane {lane}')

    def test_scans_of_a_quad(self):
        ints, floats = [(7 * n) % 23 - 5 for n in range(64)], [(5 * n) % 7 / 2 + 0.5 for n in range(64)]
        body, outputs, wanted, declarations = '', [], [], ''
        for exclusive in (True, False):
            for name, whole in (('sum', sum), ('product', math.prod)):
                for t, operand, values, suffix in ((I, '%x0', ints, 's.i32'), (F, '%x1', floats, 'f32')):
                    function = f'air.quad_prefix_{"exclusive" if exclusive else "inclusive"}_{name}.{suffix}'
                    body += f'%r{len(outputs)} = call {t} @{function}({t} {operand})\n'
                    declarations += f'declare {t} @{function}({t})\n'
                    outputs.append(t)
                    wanted.append([whole(values[n & ~3:n + (not exclusive)]) for n in range(64)])
        # Where two threads of the four go, the scan is of those two.
        body += f"""%two = icmp ne i32 %x2, 0
br i1 %two, label %some, label %after
some:
%part = call i32 @air.quad_prefix_inclusive_sum.s.i32(i32 %x0)
br label %after
after:
%r{len(outputs)} = phi i32 [ 0, %0 ], [ %part, %some ]"""
        outputs.append(I)
        goes = [n % 4 in (1, 2) for n in range(64)]
        wanted.append([sum(v for v, g in zip(ints[n & ~3:n + 1], goes[n & ~3:]) if g) if goes[n] else 0 for n in range(64)])
        self.assertEqual(wanted, self.evaluate(body, [I, F, I], outputs, [ints, floats, goes], declarations, threads=64))

    def test_votes(self):
        """Of masks that a program made itself, whose bits above the group's threads say nothing."""
        body = """%mask = zext i32 %x0 to i64
%quad = trunc i32 %x0 to i16
%all = call i1 @air.simd_vote_all.i64(i64 %mask)
%any = call i1 @air.simd_vote_any.i64(i64 %mask)
%qall = call i1 @air.quad_vote_all.i16(i16 %quad)
%qany = call i1 @air.quad_vote_any.i16(i16 %quad)
%r0 = zext i1 %all to i32
%r1 = zext i1 %any to i32
%r2 = zext i1 %qall to i32
%r3 = zext i1 %qany to i32
%r4 = add i32 %lanes, 0"""
        values = [0, 1, 15, 14, 0xff, 0xf0, -1, -16]
        *votes, size = self.evaluate(body, [I], [I] * 5, [values], ''.join(f'declare i1 @air.{kind}_vote_{name}.{t}({t})\n' for kind, t in (('simd', 'i64'), ('quad', 'i16')) for name in ('all', 'any')),
                                     extra=[('i32 %lanes', '!"air.threads_per_simdgroup"')])
        group = 2**size[0] - 1
        self.assertEqual([[v & group == group for v in values], [v & group != 0 for v in values], [v & 15 == 15 for v in values], [v & 15 != 0 for v in values]], votes)

    def test_ballots(self):
        body = '''%b = icmp sgt i32 %x0, 0
%m = call i64 @air.simd_ballot.i64(i1 %b)
%r0 = trunc i64 %m to i32
%any = call i1 @air.simd_any(i1 %b)
%all = call i1 @air.simd_all(i1 %b)
%qany = call i1 @air.quad_any(i1 %b)
%qall = call i1 @air.quad_all(i1 %b)
%first = call i1 @air.simd_is_first()
%r1 = zext i1 %any to i32
%r2 = zext i1 %all to i32
%r3 = zext i1 %qany to i32
%r4 = zext i1 %qall to i32
%r5 = zext i1 %first to i32
%r6 = add i32 %lane, 0'''
        declarations = 'declare i64 @air.simd_ballot.i64(i1)\ndeclare i1 @air.simd_is_first()\n' + ''.join(f'declare i1 @air.{n}(i1)\n' for n in ('simd_any', 'simd_all', 'quad_any', 'quad_all'))
        values = [1, 0, 1, 1, 1, 1, 1, 1] * 8
        mask, any_, all_, quad_any, quad_all, first, lanes = self.evaluate(body, [I], [I] * 7, [values], declarations, threads=64, extra=[('i32 %lane', '!"air.thread_index_in_simdgroup"')])
        size = max(lanes) + 1
        for i, lane in enumerate(lanes):
            group, quad = values[i - lane:i - lane + size], values[i & ~3:(i & ~3) + 4]
            self.assertEqual(unsigned(mask[i]), joined(group, [1] * size) & 0xffffffff)
            self.assertEqual((any_[i], all_[i], quad_any[i], quad_all[i], first[i]), (any(group), all(group), any(quad), all(quad), lane == 0))

    def test_quads_of_a_wide_wave(self):
        """A function that asks nothing of simdgroups runs in waves of 64 or 128 threads, each with sixteen quads or more."""
        body = '''%b = icmp sgt i32 %x0, 0
%any = call i1 @air.quad_any(i1 %b)
%all = call i1 @air.quad_all(i1 %b)
%r0 = zext i1 %any to i32
%r1 = zext i1 %all to i32
%set = call i16 @air.quad_ballot.i16(i1 %b)
%r2 = zext i16 %set to i32
%running = call i16 @air.quad_active_threads_mask()
%r3 = zext i16 %running to i32
%first = call i1 @air.quad_is_first()
%r4 = zext i1 %first to i32
%r5 = call i32 @air.quad_broadcast_first.s.i32(i32 %x0)'''
        declarations = '''declare i1 @air.quad_any(i1)
declare i1 @air.quad_all(i1)
declare i16 @air.quad_ballot.i16(i1)
declare i16 @air.quad_active_threads_mask()
declare i1 @air.quad_is_first()
declare i32 @air.quad_broadcast_first.s.i32(i32)'''
        values = [n + 1 if (n >> 2) >> (n & 3) & 1 else 0 for n in range(128)]              # every set of a quad's threads twice in 128
        any_, all_, ballot, running, first, broadcast = self.evaluate(body, [I], [I] * 6, [values], declarations, threads=128, simdgroup=128)
        sets = [n >> 2 & 15 for n in range(128)]
        self.assertEqual(([s != 0 for s in sets], [s == 15 for s in sets], sets), (any_, all_, ballot))
        self.assertEqual(([15] * 128, [n % 4 == 0 for n in range(128)], [values[n & ~3] for n in range(128)]), (running, first, broadcast))


    @staticmethod
    def ulp_error(got, want):
        return 0.0 if got == want else abs(got - want) / 2.0 ** (max(math.frexp(want)[1], -125) - 24)

    def test_constant_small_integer_powers(self):
        """Constant small integer exponents (2..16) match IEEE signs, NaNs, and negative-base powr parity with fallback."""
        xs = [-0.0, 0.0, -2.5, 2.5, 1.0, -1.0, 0.5, inf, -inf, nan]
        body = '''%r0 = call float @air.pow.f32(float %x0, float 2.0)
%r1 = call float @air.pow.f32(float %x0, float 3.0)
%r2 = call float @air.pow.f32(float %x0, float 8.0)
%r3 = call float @air.pow.f32(float %x0, float 15.0)
%r4 = call float @air.fast_pow.f32(float %x0, float 8.0)
%r5 = call float @air.powr.f32(float %x0, float 3.0)
%r6 = call float @air.fast_powr.f32(float %x0, float 3.0)
%r7 = call float @air.powr.f32(float %x0, float 17.0)
%r8 = call float @air.fast_powr.f32(float %x0, float 17.0)
%r9 = call float @air.powr.f32(float %x0, float 2.5)
%r10 = call float @air.fast_powr.f32(float %x0, float 2.5)'''
        decl = '''declare float @air.pow.f32(float, float)
declare float @air.fast_pow.f32(float, float)
declare float @air.powr.f32(float, float)
declare float @air.fast_powr.f32(float, float)'''
        got = self.evaluate(body, [F], [F] * 11, [xs], decl)
        def bits(v): return air.pack(F, [single(v)])
        for i, x in enumerate(xs):
            for idx, n in ((0, 2), (1, 3), (2, 8), (3, 15), (4, 8)):
                if math.isnan(x):
                    self.assertTrue(math.isnan(got[idx][i]))
                elif x == 0.0:
                    want = math.copysign(0.0, x) if (n & 1) else 0.0
                    self.assertEqual(bits(got[idx][i]), bits(want))
                elif math.isinf(x):
                    want = math.copysign(inf, x) if (n & 1) else inf
                    self.assertEqual(bits(got[idx][i]), bits(want))
                else:
                    want = single(x ** n)
                    self.assertLessEqual(self.ulp_error(got[idx][i], want), 8)
            for idx, exp_val, max_ulp in ((5, 3.0, 4), (6, 3.0, 4), (7, 17.0, 16), (8, 17.0, 64), (9, 2.5, 16), (10, 2.5, 64)):
                if math.isnan(x) or (x < 0.0):
                    self.assertTrue(math.isnan(got[idx][i]), f'idx={idx} x={x} got={got[idx][i]}')
                elif x == 0.0:
                    self.assertEqual(bits(got[idx][i]), bits(0.0))
                elif math.isinf(x):
                    self.assertEqual(bits(got[idx][i]), bits(inf))
                else:
                    self.assertLessEqual(self.ulp_error(got[idx][i], single(x ** exp_val)), max_ulp)

    def test_precise_wave_fast_slow_boundary(self):
        """Precise sin/cos fast Cody-Waite (<4096), Payne-Hanek (>=4096/Inf/NaN), and vector mixed lanes."""
        xs = [0.0, -0.0, 1.25, -3.5, 4095.5, 4096.0, 4096.5, -4095.5, -4096.5, inf, -inf, nan]
        body = '''%r0 = call float @air.sin.f32(float %x0)
%r1 = call float @air.cos.f32(float %x0)'''
        decl = 'declare float @air.sin.f32(float)\ndeclare float @air.cos.f32(float)\n'
        sins, coss = self.evaluate(body, [F], [F, F], [xs], decl)
        for x, s, c in zip(xs, sins, coss):
            if math.isnan(x) or math.isinf(x):
                self.assertTrue(math.isnan(s) and math.isnan(c))
            else:
                self.assertLessEqual(self.ulp_error(s, single(math.sin(x))), 2.5)
                self.assertLessEqual(self.ulp_error(c, single(math.cos(x))), 2.5)
        mixed = [(1.0, 4095.5, 4096.5, nan), (-1.25, 0.0, 1e6, inf)]
        vbody = '''%r0 = call <4 x float> @air.sin.v4f32(<4 x float> %x0)
%r1 = call <4 x float> @air.cos.v4f32(<4 x float> %x0)'''
        vdecl = 'declare <4 x float> @air.sin.v4f32(<4 x float>)\ndeclare <4 x float> @air.cos.v4f32(<4 x float>)\n'
        vsins, vcoss = self.evaluate(vbody, [V4], [V4, V4], [mixed], vdecl)
        for row, sr, cr in zip(mixed, vsins, vcoss):
            for x, s, c in zip(row, sr, cr):
                if math.isnan(x) or math.isinf(x):
                    self.assertTrue(math.isnan(s) and math.isnan(c))
                else:
                    self.assertLessEqual(self.ulp_error(s, single(math.sin(x))), 2.5)
                    self.assertLessEqual(self.ulp_error(c, single(math.cos(x))), 2.5)

if __name__ == '__main__':
    unittest.main()
