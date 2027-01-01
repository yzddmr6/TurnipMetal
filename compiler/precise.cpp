// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "precise.h"
#include "translator.h"

#include <cmath>
#include <initializer_list>
#include <iterator>

namespace compiler::precise {
namespace {

nir_def *polynomial(nir_builder *b, nir_def *x, std::initializer_list<double> highToLow) {
    nir_def *sum = nullptr;
    for (double k : highToLow) sum = sum ? nir_fadd_imm(b, nir_fmul(b, sum, x), k) : nir_imm_float(b, k);
    return sum;
}

nir_def *exponentAndMantissa(nir_builder *b, nir_def *x) { return nir_iand_imm(b, x, 0x7fffffff); }
nir_def *signOf(nir_builder *b, nir_def *x) { return nir_iand_imm(b, x, 0x80000000); }

// Whether |x| is in [2^LOWEST, 2^END). A product from 2^-76 on, of factors from 2^-102, does not lose the last places of its parts.
nir_def *within(nir_builder *b, nir_def *x, int lowest, int end) {
    return nir_ult_imm(b, nir_iadd_imm(b, exponentAndMantissa(b, x), -((lowest + 127ll) << 23)), uint32_t(end - lowest) << 23);
}

// A product, and what its rounding left out: T. J. Dekker, A floating-point technique for extending the available precision, 1971.
struct Pair {
    nir_def *high, *low;
};
Pair product(nir_builder *b, nir_def *x, nir_def *y) {
    nir_def *p = nir_fmul(b, x, y), *x1 = nir_iand_imm(b, x, 0xfffff000), *x2 = nir_fsub(b, x, x1), *y1 = nir_iand_imm(b, y, 0xfffff000), *y2 = nir_fsub(b, y, y1);
    nir_def *rest = nir_fadd(b, nir_fsub(b, nir_fmul(b, x1, y1), p), nir_fmul(b, x1, y2));
    return {p, nir_fadd(b, nir_fadd(b, rest, nir_fmul(b, x2, y1)), nir_fmul(b, x2, y2))};
}
nir_def *less(nir_builder *b, nir_def *x, Pair p) { return nir_fsub(b, nir_fsub(b, x, p.high), p.low); }

// Exact for quotients below 2^20. The greater quotient makes up for a reciprocal that is a few units too small: what is then taken off once too
// often comes back, while what one too few would leave can have more bits than a float.
nir_def *smallRemainder(nir_builder *b, nir_def *x, nir_def *y) {
    nir_def *n = exponentAndMantissa(b, x), *d = exponentAndMantissa(b, y);
    nir_def *rest = less(b, n, product(b, nir_ftrunc(b, nir_fmul_imm(b, nir_fdiv(b, n, d), 1 + 0x1p-21)), d));
    rest = nir_bcsel(b, nir_flt_imm(b, rest, 0), nir_fadd(b, rest, d), rest);
    return nir_ior(b, nir_bcsel(b, nir_flt(b, n, d), n, rest), signOf(b, x));
}

// A finite magnitude is an integer below 2^24 times 2^(exponent - 149), also a subnormal one.
struct Scaled {
    nir_def *integer, *exponent;
};
Scaled scaled(nir_builder *b, nir_def *magnitude) {
    nir_def *exponent = nir_iadd_imm(b, nir_umax_imm(b, nir_ushr_imm(b, magnitude, 23), 1), -1);
    return {nir_isub(b, magnitude, nir_ishl_imm(b, exponent, 23)), exponent};
}
nir_def *assembled(nir_builder *b, Scaled s) {
    nir_def *result = nir_fmul(b, nir_fmul_imm(b, nir_u2f32(b, s.integer), 0x1p-23), nir_ishl_imm(b, nir_iadd_imm(b, s.exponent, 1), 23));
    // The hardware may flush a subnormal product to zero.
    return nir_bcsel(b, nir_ult_imm(b, result, 1 << 23), nir_ishl(b, s.integer, nir_umin_imm(b, s.exponent, 23)), result);
}

// N 2^SHIFT modulo M. N is below 2^24, and M below 2^25 where there is a shift, which leaves room for seven more bits at a time.
nir_def *reduced(Translator &t, nir_def *n, nir_def *shift, nir_def *m) {
    nir_builder *b = &t.b;
    auto *type = glsl_vector_type(GLSL_TYPE_UINT, n->num_components);
    auto *rest = nir_local_variable_create(b->impl, type, "residue"), *left = nir_local_variable_create(b->impl, type, "shift");
    const unsigned mask = nir_component_mask(n->num_components);
    nir_store_var(b, rest, n, mask);
    nir_store_var(b, left, shift, mask);
    t.repeatWhile([&] { return nir_bany(b, nir_ugt_imm(b, nir_load_var(b, left), 7)); }, [&] {
        nir_def *more = nir_load_var(b, left), *step = nir_umin_imm(b, more, 7);
        nir_store_var(b, rest, nir_umod(b, nir_ishl(b, nir_load_var(b, rest), step), m), mask);
        nir_store_var(b, left, nir_isub(b, more, step), mask);
    });
    return nir_umod(b, nir_ishl(b, nir_load_var(b, rest), nir_load_var(b, left)), m);
}

nir_def *hasNoRemainder(nir_builder *b, nir_def *n, nir_def *d) {        // of magnitudes
    return nir_ior(b, nir_uge_imm(b, n, 0x7f800000), nir_ior(b, nir_ieq_imm(b, d, 0), nir_ugt_imm(b, d, 0x7f800000)));
}

// BASE to the x. The hardware's power of two is exact enough of less than one: WHOLE halvings of the result are taken off before, in two steps.
nir_def *power(nir_builder *b, nir_def *x, double base, double high) {
    const double perHalving = std::log(2.0) / std::log(base);
    nir_def *bounded = nir_fmin(b, nir_fmax(b, x, nir_imm_float(b, -160 * perHalving)), nir_imm_float(b, 130 * perHalving));
    nir_def *whole = nir_fround_even(b, nir_fmul_imm(b, bounded, 1 / perHalving));
    nir_def *rest = nir_fsub(b, nir_fsub(b, bounded, nir_fmul_imm(b, whole, high)), nir_fmul_imm(b, whole, perHalving - high));
    nir_def *result = nir_ldexp(b, nir_fexp2(b, nir_fmul_imm(b, rest, 1 / perHalving)), nir_f2i32(b, whole));
    return nir_bcsel(b, nir_fneu(b, x, x), x, result);
}

// Sine and cosine of QUADRANT quarter turns and r radians, at most an eighth of a turn. The polynomials are those of S. L. Moshier's Cephes.
Wave waveInQuadrant(nir_builder *b, nir_def *r, nir_def *quadrant) {
    nir_def *z = nir_fmul(b, r, r);
    nir_def *sine = nir_fadd(b, r, nir_fmul(b, nir_fmul(b, r, z), polynomial(b, z, {-1.9515295891e-4, 8.3321608736e-3, -1.6666654611e-1})));
    nir_def *rest = nir_fmul(b, nir_fmul(b, z, z), polynomial(b, z, {2.443315711809948e-5, -1.388731625493765e-3, 4.166664568298827e-2}));
    nir_def *cosine = nir_fadd(b, nir_fsub_imm(b, 1, nir_fmul_imm(b, z, 0.5)), rest), *odd = nir_i2b(b, nir_iand_imm(b, quadrant, 1));
    nir_def *sineSign = nir_ishl_imm(b, nir_iand_imm(b, quadrant, 2), 30), *cosineSign = nir_ishl_imm(b, nir_iand_imm(b, nir_iadd_imm(b, quadrant, 1), 2), 30);
    return {nir_ixor(b, nir_bcsel(b, odd, cosine, sine), sineSign), nir_ixor(b, nir_bcsel(b, odd, sine, cosine), cosineSign)};
}

}  // namespace

nir_def *quotientScale(nir_builder *b, nir_def *greater) { return nir_bcsel(b, nir_fge_imm(b, greater, 0x1p100), nir_imm_float(b, 0x1p-28), nir_imm_float(b, 1)); }

nir_def *divide(nir_builder *b, nir_def *x, nir_def *y) {
    Exact exact(b);
    if (x->bit_size == 16) return nir_f2f16_rtne(b, nir_fdiv(b, nir_f2f32(b, x), nir_f2f32(b, y)));
    // Both are scaled where the reciprocal would be zero, or product() would overflow or lose parts: 2^52 brings the least number above 2^-76.
    nir_def *n = nir_fabs(b, x), *d = nir_fabs(b, y);
    nir_def *scale = nir_bcsel(b, nir_flt_imm(b, nir_fmin(b, n, d), 0x1p-76), nir_imm_float(b, 0x1p52), quotientScale(b, nir_fmax(b, n, d)));
    // A quotient below 2^-76 is corrected at 2^64 times its size: product() needs a factor from 2^-102 on, and what it leaves out is less still.
    // The divisor is made less for that, as a dividend made greater may overflow.
    nir_def *size = nir_bcsel(b, nir_flt(b, n, nir_fmul_imm(b, d, 0x1p-76)), nir_imm_float(b, 0x1p-64), nir_imm_float(b, 1));
    x = nir_fmul(b, x, scale);
    y = nir_fmul(b, y, nir_fmul(b, scale, size));
    nir_def *inverse = nir_frcp(b, y), *q = nir_fmul(b, x, inverse);
    nir_def *closer = nir_fadd(b, q, nir_fmul(b, less(b, x, product(b, q, y)), inverse));
    return nir_fmul(b, nir_bcsel(b, within(b, q, -102, 128), closer, q), size);
}

nir_def *squareRoot(nir_builder *b, nir_def *x) {
    Exact exact(b);
    nir_def *root = nir_fsqrt(b, x), *closer = nir_fadd(b, root, nir_fmul(b, less(b, x, product(b, root, root)), nir_fmul_imm(b, nir_frcp(b, root), 0.5)));
    return nir_bcsel(b, nir_iand(b, within(b, x, -76, 100), nir_fgt_imm(b, x, 0)), closer, root);
}

nir_def *remainder(Translator &t, nir_def *x, nir_def *y) {
    nir_builder *b = &t.b;
    Exact exact(b);
    nir_def *a = exponentAndMantissa(b, x), *d = exponentAndMantissa(b, y);
    // smallRemainder() has a dividend that is less already, and else quotients below 2^20 of what product() is exact for.
    nir_def *easy = nir_flt(b, a, nir_fmul(b, d, nir_bcsel(b, within(b, a, -76, 126), nir_imm_float(b, 0x1p20), nir_imm_float(b, 1))));
    return t.choose(nir_inot(b, nir_ball(b, easy)), [&] {
        const Scaled n = scaled(b, a), m = scaled(b, d);
        nir_def *rest = reduced(t, n.integer, nir_imax_imm(b, nir_isub(b, n.exponent, m.exponent), 0), nir_umax_imm(b, m.integer, 1));
        nir_def *result = nir_bcsel(b, nir_ult(b, a, d), x, nir_ior(b, assembled(b, {rest, m.exponent}), signOf(b, x)));
        return nir_bcsel(b, hasNoRemainder(b, a, d), nir_imm_float(b, NAN), result);
    }, smallRemainder(b, x, y));
}

// Rounding x/y to float can turn a near tie into a tie. Reduce modulo twice the divisor to keep the quotient's parity.
nir_def *nearestRemainder(Translator &t, nir_def *x, nir_def *y) {
    nir_builder *b = &t.b;
    Exact exact(b);
    nir_def *a = exponentAndMantissa(b, x), *d = exponentAndMantissa(b, y);
    const Scaled n = scaled(b, a), divisor = scaled(b, d);
    // Beside a divisor two places up the dividend is below half of it already, and no more than that matters.
    nir_def *base = nir_umin(b, n.exponent, divisor.exponent);
    nir_def *m = nir_ishl(b, nir_umax_imm(b, divisor.integer, 1), nir_umin_imm(b, nir_isub(b, divisor.exponent, base), 2));
    nir_def *r = reduced(t, n.integer, nir_isub(b, n.exponent, base), nir_ishl_imm(b, m, 1));
    nir_def *odd = nir_uge(b, r, m);
    r = nir_bcsel(b, odd, nir_isub(b, r, m), r);
    nir_def *twice = nir_ishl_imm(b, r, 1);
    nir_def *up = nir_ior(b, nir_ult(b, m, twice), nir_iand(b, odd, nir_ieq(b, twice, m)));
    r = nir_bcsel(b, up, nir_isub(b, r, m), r);
    nir_def *result = nir_ior(b, assembled(b, {nir_iabs(b, r), base}), signOf(b, nir_ixor(b, x, r)));
    return nir_bcsel(b, hasNoRemainder(b, a, d), nir_imm_float(b, NAN), nir_bcsel(b, nir_ieq_imm(b, d, 0x7f800000), x, result));
}

nir_def *halfRemainder(nir_builder *b, nir_def *x, nir_def *y) {
    Exact exact(b);
    // Finite half magnitudes are below 2^16 and nonzero ones at least 2^-24. Reduce in two steps so each quotient is below 2^20.
    nir_def *d = nir_f2f32(b, y);
    nir_def *rest = smallRemainder(b, nir_f2f32(b, x), nir_fmul_imm(b, d, 0x1p20));
    return nir_f2f16_rtne(b, smallRemainder(b, rest, d));
}

// A bfloat significand is an eight-bit integer times a power of two. Even a float quotient can overflow before truncation.
nir_def *bfloatRemainder(nir_builder *b, nir_def *x, nir_def *y) {
    auto magnitude = [&](nir_def *v) { return nir_iand_imm(b, nir_u2u32(b, v), 0x7fff); };
    // Subtracting one less than the biased exponent leaves the implicit bit in place, including its absence in subnormals.
    auto exponent = [&](nir_def *v) { return nir_imax_imm(b, nir_iadd_imm(b, nir_ushr_imm(b, v, 7), -1), 0); };
    auto significand = [&](nir_def *v, nir_def *e) { return nir_isub(b, v, nir_ishl_imm(b, e, 7)); };
    nir_def *n = magnitude(x), *d = magnitude(y), *en = exponent(n), *ed = exponent(d);
    nir_def *divisor = nir_umax_imm(b, significand(d, ed), 1), *delta = nir_iand_imm(b, nir_isub(b, en, ed), 255);

    // For delta = 8h + l, reduce (2^h)^8 * 2^l modulo the divisor. A fourth power of an eight-bit residue fits in 32 bits.
    nir_def *power = nir_umod(b, nir_ishl(b, nir_imm_int(b, 1), nir_ushr_imm(b, delta, 3)), divisor);
    nir_def *square = nir_imul(b, power, power);
    nir_def *fourth = nir_umod(b, nir_imul(b, square, square), divisor);
    nir_def *scaled = nir_imul(b, nir_imul(b, fourth, fourth), significand(n, en));
    nir_def *rest = nir_umod(b, nir_ishl(b, scaled, nir_iand_imm(b, delta, 7)), divisor);

    // Normalize down to the least exponent. The leading bit adds one to the exponent unless the result is subnormal.
    nir_def *shift = nir_umin(b, ed, nir_isub_imm(b, 7, nir_ufind_msb(b, rest)));
    nir_def *bits = nir_iadd(b, nir_ishl_imm(b, nir_isub(b, ed, shift), 7), nir_ishl(b, rest, shift));
    bits = nir_bcsel(b, nir_ieq_imm(b, rest, 0), nir_imm_int(b, 0), bits);
    nir_def *result = nir_bcsel(b, nir_ult(b, n, d), x, nir_ior(b, nir_iand_imm(b, x, 0x8000), nir_u2u16(b, bits)));
    nir_def *invalid = nir_ior(b, nir_uge_imm(b, n, 0x7f80), nir_ior(b, nir_ieq_imm(b, d, 0), nir_uge_imm(b, d, 0x7f81)));
    return nir_bcsel(b, invalid, nir_imm_intN_t(b, 0x7fc0, 16), result);
}

nir_def *exponential(nir_builder *b, nir_def *x) {
    Exact exact(b);
    return power(b, x, M_E, 0x1.62ep-1);
}
nir_def *powerOfTen(nir_builder *b, nir_def *x) {
    Exact exact(b);
    return power(b, x, 10, 0x1.344p-2);
}

// Two to the y log2(x), with the logarithm and the product in twice the precision.
nir_def *powerOfMagnitude(nir_builder *b, nir_def *x, nir_def *y) {
    Exact exact(b);
    // x is m times a power of two, with m between the roots of a half and of two.
    x = exponentAndMantissa(b, x);
    nir_def *exponent = nir_ishr_imm(b, nir_iadd_imm(b, x, -0x3f3504f3), 23), *m = nir_isub(b, x, nir_ishl_imm(b, exponent, 23));
    // ln(m) = 2 (s + s^3 / 3 + s^5 / 5 + ...) of s = (m - 1) / (m + 1).
    nir_def *n = nir_fadd_imm(b, m, -1), *d = nir_fadd_imm(b, m, 1), *lost = nir_fsub(b, m, nir_fadd_imm(b, d, -1)), *inverse = nir_frcp(b, d);
    nir_def *s = nir_fmul(b, n, inverse), *correction = nir_fmul(b, nir_fsub(b, less(b, n, product(b, s, d)), nir_fmul(b, s, lost)), inverse);
    nir_def *z = nir_fmul(b, s, s), *tail = nir_fmul(b, nir_fmul(b, s, z), polynomial(b, z, {2.0 / 11, 2.0 / 9, 2.0 / 7, 2.0 / 5, 2.0 / 3}));
    constexpr double perLog = 2 * M_LOG2E;
    const Pair leading = product(b, s, nir_imm_float(b, perLog));
    nir_def *rest = nir_fadd(b, nir_fadd(b, leading.low, nir_fmul_imm(b, s, perLog - float(perLog))), nir_fadd(b, nir_fmul_imm(b, correction, perLog), nir_fmul_imm(b, tail, M_LOG2E)));
    nir_def *e = nir_i2f32(b, exponent), *log = nir_fadd(b, e, leading.high);
    rest = nir_fadd(b, nir_fsub(b, leading.high, nir_fsub(b, log, e)), rest);

    const Pair scaled = product(b, y, log);
    nir_def *bounded = nir_fmin(b, nir_fmax(b, scaled.high, nir_imm_float(b, -160)), nir_imm_float(b, 130)), *whole = nir_fround_even(b, bounded);
    nir_def *low = nir_bcsel(b, nir_feq(b, bounded, scaled.high), nir_fadd(b, scaled.low, nir_fmul(b, y, rest)), nir_imm_float(b, 0));
    // The hardware's power of two is not exact enough for whole numbers to have whole squares and cubes. This is 2^r - 1 over r.
    nir_def *r = nir_fadd(b, nir_fsub(b, bounded, whole), low);
    nir_def *slope = polynomial(b, r, {1.5195480e-5, 1.5467514e-4, 1.3333944e-3, 9.6180355e-3, 5.5504102e-2, 0.24022651, M_LN2});
    nir_def *result = nir_ldexp(b, nir_fadd_imm(b, nir_fmul(b, r, slope), 1), nir_f2i32(b, whole));
    nir_def *ordinary = nir_iand(b, nir_ult_imm(b, nir_iadd_imm(b, x, -(1 << 23)), 254u << 23), nir_flt_imm(b, nir_fabs(b, y), INFINITY));
    return nir_bcsel(b, nir_feq_imm(b, x, 1), nir_imm_float(b, 1), nir_bcsel(b, ordinary, result, nir_fpow(b, x, y)));
}

// Below 4096, |q| < 2^12 so 11/12/12-bit splits of pi/2 multiply exactly in float32 without FMA (at most 2.3 ULP over all floats below 4096).
// Larger magnitudes, infinities and NaNs fall back to M. H. Payne and R. N. Hanek, Radian reduction for trigonometric functions, 1983.
Wave wave(Translator &t, nir_def *radians) {
    nir_builder *b = &t.b;
    Exact exact(b);
    nir_def *x = nir_fabs(b, radians);
    nir_def *qf = nir_fround_even(b, nir_fmul_imm(b, x, 2.0 / M_PI));
    nir_def *rFast = nir_fsub(b, nir_fsub(b, nir_fsub(b, nir_fsub(b, x, nir_fmul_imm(b, qf, 0x1.920000p+0)),
                                                      nir_fmul_imm(b, qf, 0x1.fb4000p-12)),
                                          nir_fmul_imm(b, qf, 0x1.444000p-24)),
                              nir_fmul_imm(b, qf, 0x1.68c234p-39));
    nir_def *qFast = nir_f2i32(b, qf);

    const unsigned mask = nir_component_mask(radians->num_components);
    auto *rVar = nir_local_variable_create(b->impl, glsl_vector_type(GLSL_TYPE_FLOAT, radians->num_components), "wave_r");
    auto *qVar = nir_local_variable_create(b->impl, glsl_vector_type(GLSL_TYPE_INT, radians->num_components), "wave_q");
    nir_store_var(b, rVar, rFast, mask);
    nir_store_var(b, qVar, qFast, mask);

    nir_def *needSlow = nir_inot(b, nir_ball(b, nir_flt_imm(b, x, 4096.0)));
    t.when(needSlow, [&] {
        static constexpr uint32_t inverse[] = {0, 0x28be60db, 0x9391054a, 0x7f09d5f4, 0x7d4d3770, 0x36d8a566, 0x4f10e410};
        nir_def *mantissa = nir_ior_imm(b, nir_ishl_imm(b, x, 8), 0x80000000);
        nir_def *exponent = nir_iadd_imm(b, nir_ushr_imm(b, x, 23), -126), *from = nir_ushr_imm(b, exponent, 5), *shift = nir_iand_imm(b, exponent, 31);
        nir_def *words[3], *digits[4];
        for (unsigned i = 0; i < 4; ++i) {
            digits[i] = nir_imm_int(b, inverse[i]);
            for (unsigned k = 1; k + i < std::size(inverse); ++k) digits[i] = nir_bcsel(b, nir_ieq_imm(b, from, k), nir_imm_int(b, inverse[k + i]), digits[i]);
        }
        for (unsigned i = 0; i < 3; ++i) words[i] = nir_ior(b, nir_ishl(b, digits[i], shift), nir_ushr(b, nir_ushr_imm(b, digits[i + 1], 1), nir_isub_imm(b, 31, shift)));
        nir_def *turns = nir_iadd(b, nir_umul_2x32_64(b, mantissa, words[1]), nir_u2u64(b, nir_umul_high(b, mantissa, words[2])));
        nir_def *high = nir_iadd(b, nir_unpack_64_2x32_split_y(b, turns), nir_imul(b, mantissa, words[0])), *low = nir_unpack_64_2x32_split_x(b, turns);
        nir_def *quadrant = nir_ushr_imm(b, nir_iadd_imm(b, high, 1 << 29), 30);
        high = nir_isub(b, high, nir_ishl_imm(b, quadrant, 30));

        nir_def *negative = nir_ishr_imm(b, high, 31), *size = nir_fadd(b, nir_fmul_imm(b, nir_u2f32(b, nir_ixor(b, high, negative)), 0x1p32), nir_u2f32(b, nir_ixor(b, low, negative)));
        nir_def *r = nir_ixor(b, nir_fmul_imm(b, size, M_PI_2 * 0x1p-62), signOf(b, negative)), *small = nir_flt_imm(b, x, M_PI_4);
        r = nir_bcsel(b, small, x, nir_bcsel(b, nir_flt_imm(b, x, INFINITY), r, nir_imm_float(b, NAN)));
        nir_store_var(b, rVar, r, mask);
        nir_store_var(b, qVar, nir_bcsel(b, small, nir_imm_int(b, 0), quadrant), mask);
    });

    Wave result = waveInQuadrant(b, nir_load_var(b, rVar), nir_load_var(b, qVar));
    return {nir_ixor(b, result.sine, signOf(b, radians)), result.cosine};
}

Wave waveOfHalfTurns(nir_builder *b, nir_def *halfTurns) {
    Exact exact(b);
    // With 24 significant bits every finite magnitude from 2^24 on is an even integer.
    nir_def *x = nir_bcsel(b, within(b, halfTurns, 24, 128), nir_imm_float(b, 0), nir_fabs(b, halfTurns));
    nir_def *quarters = nir_fround_even(b, nir_fmul_imm(b, x, 2)), *r = nir_fmul_imm(b, nir_fsub(b, x, nir_fmul_imm(b, quarters, 0.5)), M_PI);
    nir_def *whole = nir_fmul_imm(b, nir_ffloor(b, nir_fmul_imm(b, quarters, 0.25)), 4);
    nir_def *quadrant = nir_bcsel(b, nir_fisfinite(b, x), nir_fsub(b, quarters, whole), nir_imm_float(b, 0));
    Wave result = waveInQuadrant(b, r, nir_f2i32(b, quadrant));
    return {nir_ixor(b, result.sine, signOf(b, halfTurns)), result.cosine};
}

}  // namespace compiler::precise
