/*
* MIT License
*
* Copyright (c) 2025 Open Media Transport Contributors
*
* Permission is hereby granted, free of charge, to any person obtaining a copy
* of this software and associated documentation files (the "Software"), to deal
* in the Software without restriction, including without limitation the rights
* to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
* copies of the Software, and to permit persons to whom the Software is
* furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in all
* copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
* AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
* SOFTWARE.
*
*/
#include "pch.h"
#include "vmxcodec_arm.h"
#include <cstring>
#if defined(ARM64)


#define Get2MagSignV(input) { \
	__m128i b = _mm_adds_epi16(input, input);  \
	__m128i c = _mm_srai_epi16(input, 15);  \
	input = _mm_xor_si128(b, c); \
}

#define Get2MagSignPlusOneV(input) { \
	__m128i b = _mm_adds_epi16(input, input);  \
	__m128i c = _mm_srai_epi16(input, 15);  \
	input = _mm_xor_si128(b, c); \
	input = _mm_add_epi16(input, _mm_set1_epi16(1)); \
}

//===========================
//IDCT Tables for 128bit SIMD
//===========================
alignas(16) const short one_corr_128[8] = { 1, 1, 1, 1, 1, 1, 1, 1 };
alignas(16) const short round_inv_row_128[8] = { IRND_INV_ROW, 0, IRND_INV_ROW, 0, IRND_INV_ROW, 0, IRND_INV_ROW, 0 };
alignas(16) const short round_inv_col_128[8] = { IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL };
alignas(16) const short round_inv_corr_128[8] = { IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR };

alignas(16) const short round_inv_row_128_10[8] = { IRND_INV_ROW10, 0, IRND_INV_ROW10, 0, IRND_INV_ROW10, 0, IRND_INV_ROW10, 0 };
alignas(16) const short round_inv_col_128_10[8] = { IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10 };
alignas(16) const short round_inv_corr_128_10[8] = { IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10 };

alignas(16) const short tg_1_16_128[8] = { 13036, 13036, 13036, 13036, 13036, 13036, 13036, 13036 }; // tg * (2<<16) + 0.5
alignas(16) const short tg_2_16_128[8] = { 27146, 27146, 27146, 27146, 27146, 27146, 27146, 27146 }; // tg * (2<<16) + 0.5
alignas(16) const short tg_3_16_128[8] = { -21746, -21746, -21746, -21746, -21746, -21746, -21746, -21746 }; // tg * (2<<16) + 0.5
alignas(16) const short cos_4_16_128[8] = { -19195, -19195, -19195, -19195, -19195, -19195, -19195, -19195 };// cos * (2<<16) + 0.5

alignas(16) const short tab_i_04_128[] = {
	16384, 21407, 16384, 8867,
	16384, -8867, 16384, -21407,
	16384, 8867, -16384, -21407,
	-16384, 21407, 16384, -8867,
	22725, 19266, 19266, -4520,
	12873, -22725, 4520, -12873,
	12873, 4520, -22725, -12873,
	4520, 19266, 19266, -22725 };

alignas(16) const short tab_i_17_128[] = {
	22725, 29692, 22725, 12299,
	22725, -12299, 22725, -29692,
	22725, 12299, -22725, -29692,
	-22725, 29692, 22725, -12299,
	31521, 26722, 26722, -6270,
	17855, -31521, 6270, -17855,
	17855, 6270, -31521, -17855,
	6270, 26722, 26722, -31521 };

alignas(16) const short tab_i_26_128[] = {
	21407, 27969, 21407, 11585,
	21407, -11585, 21407, -27969,
	21407, 11585, -21407, -27969,
	-21407, 27969, 21407, -11585,
	29692, 25172, 25172, -5906,
	16819, -29692, 5906, -16819,
	16819, 5906, -29692, -16819,
	5906, 25172, 25172, -29692 };

alignas(16) const short tab_i_35_128[] = {
	19266, 25172, 19266, 10426,
	19266, -10426, 19266, -25172,
	19266, 10426, -19266, -25172,
	-19266, 25172, 19266, -10426,
	26722, 22654, 22654, -5315,
	15137, -26722, 5315, -15137,
	15137, 5315, -26722, -15137,
	5315, 22654, 22654, -26722 };

//===========================
//Forward DCT8x8 + Quantize + ZigZag, native NEON
//===========================
//
// Bit-exact port of the SSE kernel in vmxcodec_x86.cpp (an AP-922 style
// integer DCT). Every step keeps the SSE arithmetic exactly:
//   _mm_adds/subs_epi16    -> vqaddq/vqsubq_s16 (same saturation)
//   _mm_slli_epi16         -> vshlq_n_s16 (both wrap)
//   _mm_mulhi_epi16(x, c)  -> vqdmulhq_n_s16(x, c / 2): every constant here is
//                             even, so (2*x*(c/2)) >> 16 == (x*c) >> 16, and the
//                             one saturating case (both operands -32768) cannot
//                             occur because |c / 2| <= 16384.
//   row pass (pmaddwd)     -> the same products summed with smull/smlal in 32
//                             bits, which wrap like _mm_add_epi32; the rows are
//                             transposed first so each lane holds one row and
//                             the row tables become per-lane coefficient vectors.
//   + round, >> 16, packs  -> vaddhn_s32: (a + round) >> 16 always fits in 16
//                             bits, so _mm_packs_epi32 never saturates here.
//   _mm_mulhi_epu16        -> umull/umull2 + uzp2
//   _mm_sign_epi16(b, x)   -> b * clamp(x, -1, 1), wrapping like psignw
//   zigzag shuffles        -> two table lookups per output row.
// tests/fdct_ref_test.cpp checks this against a scalar model of the SSE code.

// Row-pass constants, one lane per row (= vertical frequency). The SSE code
// multiplies with four AP-922 tables, used by the rows in the order
// 1,2,3,4,1,4,3,2. Every entry of those tables is one of these seven per-row
// constants or its negation, so each output is four products with fixed
// signs (smlal/smlsl). The products and the 32-bit wrap-around sum are the
// same as with _mm_madd_epi16, so the result is bit-exact.
//   out0 = n*s0 + n*s1 + n*s2 + n*s3      out4 = n*s0 - n*s1 - n*s2 + n*s3
//   out2 = A*s0 + B*s1 - B*s2 - A*s3      out6 = B*s0 - A*s1 + A*s2 - B*s3
//   out1 = c1*d0 + c3*d1 + c5*d2 + c7*d3  out3 = c3*d0 - c7*d1 - c1*d2 - c5*d3
//   out5 = c5*d0 - c1*d1 + c7*d2 + c3*d3  out7 = c7*d0 - c5*d1 + c3*d2 - c1*d3
// with s[i] = x[i] + x[7-i] and d[i] = x[i] - x[7-i] (saturating).
alignas(16) static const int16_t kFdctRowConst[7][8] = {
	{ 16384, 22725, 21407, 19266, 16384, 19266, 21407, 22725 }, // n
	{ 21407, 29692, 27969, 25172, 21407, 25172, 27969, 29692 }, // A
	{ 8867, 12299, 11585, 10426, 8867, 10426, 11585, 12299 }, // B
	{ 22725, 31521, 29692, 26722, 22725, 26722, 29692, 31521 }, // c1
	{ 19266, 26722, 25172, 22654, 19266, 22654, 25172, 26722 }, // c3
	{ 12873, 17855, 16819, 15137, 12873, 15137, 16819, 17855 }, // c5
	{ 4520, 6270, 5906, 5315, 4520, 5315, 5906, 6270 }, // c7
};

// Zigzag as byte indices into the 8 coefficient vectors of the transposed
// layout the row pass leaves (vector c holds column c, lane r holds row r):
// the first 8 entries index vectors 0-3 (bytes 0-63), the last 8 vectors 4-7;
// 255 selects nothing.
alignas(16) static const uint8_t kZigZag[16][16] = {
	// kZigZagLo
	{ 0, 1, 16, 17, 2, 3, 4, 5, 18, 19, 32, 33, 48, 49, 34, 35 },
	{ 20, 21, 6, 7, 8, 9, 22, 23, 36, 37, 50, 51, 255, 255, 255, 255 },
	{ 255, 255, 52, 53, 38, 39, 24, 25, 10, 11, 12, 13, 26, 27, 40, 41 },
	{ 54, 55, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255 },
	{ 56, 57, 42, 43, 28, 29, 14, 15, 30, 31, 44, 45, 58, 59, 255, 255 },
	{ 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 60, 61 },
	{ 46, 47, 62, 63, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255 },
	{ 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255 },
	// kZigZagHi
	{ 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255 },
	{ 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 1, 16, 17 },
	{ 2, 3, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255 },
	{ 255, 255, 4, 5, 18, 19, 32, 33, 48, 49, 34, 35, 20, 21, 6, 7 },
	{ 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 8, 9 },
	{ 22, 23, 36, 37, 50, 51, 52, 53, 38, 39, 24, 25, 10, 11, 255, 255 },
	{ 255, 255, 255, 255, 12, 13, 26, 27, 40, 41, 54, 55, 56, 57, 42, 43 },
	{ 28, 29, 14, 15, 30, 31, 44, 45, 58, 59, 60, 61, 46, 47, 62, 63 },
};

static inline int16x8_t VMX_MulHiU16(int16x8_t a, uint16x8_t b)
{
	uint16x8_t ua = vreinterpretq_u16_s16(a);
	uint32x4_t lo = vmull_u16(vget_low_u16(ua), vget_low_u16(b));
	uint32x4_t hi = vmull_high_u16(ua, b);
	return vreinterpretq_s16_u16(vuzp2q_u16(vreinterpretq_u16_u32(lo), vreinterpretq_u16_u32(hi)));
}

static inline void VMX_Transpose8x8(int16x8_t& r0, int16x8_t& r1, int16x8_t& r2, int16x8_t& r3,
	int16x8_t& r4, int16x8_t& r5, int16x8_t& r6, int16x8_t& r7)
{
	int16x8_t a0 = vtrn1q_s16(r0, r1), a1 = vtrn2q_s16(r0, r1);
	int16x8_t a2 = vtrn1q_s16(r2, r3), a3 = vtrn2q_s16(r2, r3);
	int16x8_t a4 = vtrn1q_s16(r4, r5), a5 = vtrn2q_s16(r4, r5);
	int16x8_t a6 = vtrn1q_s16(r6, r7), a7 = vtrn2q_s16(r6, r7);

	int32x4_t b0 = vtrn1q_s32(vreinterpretq_s32_s16(a0), vreinterpretq_s32_s16(a2));
	int32x4_t b2 = vtrn2q_s32(vreinterpretq_s32_s16(a0), vreinterpretq_s32_s16(a2));
	int32x4_t b1 = vtrn1q_s32(vreinterpretq_s32_s16(a1), vreinterpretq_s32_s16(a3));
	int32x4_t b3 = vtrn2q_s32(vreinterpretq_s32_s16(a1), vreinterpretq_s32_s16(a3));
	int32x4_t b4 = vtrn1q_s32(vreinterpretq_s32_s16(a4), vreinterpretq_s32_s16(a6));
	int32x4_t b6 = vtrn2q_s32(vreinterpretq_s32_s16(a4), vreinterpretq_s32_s16(a6));
	int32x4_t b5 = vtrn1q_s32(vreinterpretq_s32_s16(a5), vreinterpretq_s32_s16(a7));
	int32x4_t b7 = vtrn2q_s32(vreinterpretq_s32_s16(a5), vreinterpretq_s32_s16(a7));

	r0 = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(b0), vreinterpretq_s64_s32(b4)));
	r4 = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(b0), vreinterpretq_s64_s32(b4)));
	r1 = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(b1), vreinterpretq_s64_s32(b5)));
	r5 = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(b1), vreinterpretq_s64_s32(b5)));
	r2 = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(b2), vreinterpretq_s64_s32(b6)));
	r6 = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(b2), vreinterpretq_s64_s32(b6)));
	r3 = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(b3), vreinterpretq_s64_s32(b7)));
	r7 = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(b3), vreinterpretq_s64_s32(b7)));
}

// The quantizer matrix rearranged for the NEON kernel: the same three rows of
// 64 (correction, reciprocal, scale), each transposed so that vector c of a
// row holds column c of the 8x8 block, which is the layout the row pass
// produces. The encoder's scale entries are powers of two (createReciprocal
// builds them as 1 << n in 16 bits, which wraps to 0 for n >= 16), and
// mulhi(t, 1 << n) == t >> (16 - n) exactly, while mulhi(t, 0) == 0 == t >> 16.
// When every scale is such a value, the third row holds the shift count
// n - 16 (or -16 for 0) so the kernel can use one shift instead of a
// multiply-high.
struct VMX_FdctMatrixNeon
{
	alignas(16) uint16_t m[192];
	bool scaleIsShift;
};

static inline void VMX_PrepareFdctMatrixNeon(const unsigned short* matrix, VMX_FdctMatrixNeon& prep)
{
	bool shift = true;
	for (int r = 0; r < 8; r++)
	{
		for (int c = 0; c < 8; c++)
		{
			const int src = r * 8 + c;
			const int dst = c * 8 + r;
			prep.m[dst] = matrix[src];
			prep.m[dst + 64] = matrix[src + 64];
			const unsigned int scale = matrix[src + 128];
			if (scale & (scale - 1)) shift = false;
		}
	}
	for (int r = 0; r < 8; r++)
	{
		for (int c = 0; c < 8; c++)
		{
			const unsigned int scale = matrix[r * 8 + c + 128];
			uint16_t v = static_cast<uint16_t>(scale);
			if (shift)
			{
				int n = -16;
				if (scale)
				{
					n = 0;
					while ((1u << n) != scale) n++;
					n -= 16;
				}
				v = static_cast<uint16_t>(static_cast<int16_t>(n));
			}
			prep.m[c * 8 + r + 128] = v;
		}
	}
	prep.scaleIsShift = shift;
}

// Quantize one vector of 8 coefficients. matrix rows are 64 entries apart:
// correction, reciprocal, then scale (or the shift count that replaces it).
template <bool ScaleIsShift>
static inline int16x8_t VMX_FdctQuant(int16x8_t x, const uint16_t* matrix)
{
	int16x8_t b = vreinterpretq_s16_u16(vaddq_u16(vreinterpretq_u16_s16(vabsq_s16(x)), vld1q_u16(matrix)));
	b = VMX_MulHiU16(b, vld1q_u16(matrix + 64));
	if (ScaleIsShift) b = vreinterpretq_s16_u16(vshlq_u16(vreinterpretq_u16_s16(b), vld1q_s16((const int16_t*)matrix + 128)));
	else b = VMX_MulHiU16(b, vld1q_u16(matrix + 128));
	return vmulq_s16(b, vmaxq_s16(vminq_s16(x, vdupq_n_s16(1)), vdupq_n_s16(-1)));
}

// One horizontal output of the row pass for all 8 rows:
// (c0*v0 +/- c1*v1 +/- c2*v2 +/- c3*v3 + round) >> 16, with Neg1-3 picking
// the minus signs.
template <bool Neg1, bool Neg2, bool Neg3>
static inline int16x8_t VMX_FdctRowOut(int16x8_t v0, int16x8_t c0, int16x8_t v1, int16x8_t c1,
	int16x8_t v2, int16x8_t c2, int16x8_t v3, int16x8_t c3, int32x4_t round)
{
	int32x4_t lo = vmull_s16(vget_low_s16(v0), vget_low_s16(c0));
	int32x4_t hi = vmull_high_s16(v0, c0);
	if (Neg1) { lo = vmlsl_s16(lo, vget_low_s16(v1), vget_low_s16(c1)); hi = vmlsl_high_s16(hi, v1, c1); }
	else { lo = vmlal_s16(lo, vget_low_s16(v1), vget_low_s16(c1)); hi = vmlal_high_s16(hi, v1, c1); }
	if (Neg2) { lo = vmlsl_s16(lo, vget_low_s16(v2), vget_low_s16(c2)); hi = vmlsl_high_s16(hi, v2, c2); }
	else { lo = vmlal_s16(lo, vget_low_s16(v2), vget_low_s16(c2)); hi = vmlal_high_s16(hi, v2, c2); }
	if (Neg3) { lo = vmlsl_s16(lo, vget_low_s16(v3), vget_low_s16(c3)); hi = vmlsl_high_s16(hi, v3, c3); }
	else { lo = vmlal_s16(lo, vget_low_s16(v3), vget_low_s16(c3)); hi = vmlal_high_s16(hi, v3, c3); }
	return vaddhn_high_s32(vaddhn_s32(lo, round), hi, round);
}

template <int ShiftCol, int ShiftRow, int RoundRow, bool ScaleIsShift>
static inline __attribute__((always_inline)) void VMX_FDCT_8X8_QUANT_ZIG_NEON(int16x8_t x0, int16x8_t x1, int16x8_t x2, int16x8_t x3,
	int16x8_t x4, int16x8_t x5, int16x8_t x6, int16x8_t x7, const uint16_t* matrix, int16x8_t* out)
{
	static_assert(ShiftRow == 16, "vaddhn narrows by exactly 16 bits");

	// Column pass (vertical 1-D DCT, one column per lane).
	int16x8_t x0m7 = vqsubq_s16(x0, x7);
	int16x8_t x07 = vqaddq_s16(x7, x0);
	int16x8_t x2m5 = vqsubq_s16(x2, x5);
	int16x8_t x25 = vqaddq_s16(x5, x2);
	int16x8_t x3m4 = vqsubq_s16(x3, x4);
	int16x8_t x34 = vqaddq_s16(x4, x3);
	int16x8_t x1m6 = vqsubq_s16(x1, x6);
	int16x8_t x16 = vqaddq_s16(x6, x1);

	int16x8_t tm03 = vqsubq_s16(x07, x34);
	int16x8_t tm12 = vqsubq_s16(x16, x25);
	x34 = vqaddq_s16(x34, x34);
	x25 = vqaddq_s16(x25, x25);
	int16x8_t tp03 = vqaddq_s16(x34, tm03);
	int16x8_t tp12 = vqaddq_s16(x25, tm12);

	x2m5 = vshlq_n_s16(x2m5, ShiftCol + 1);
	x1m6 = vshlq_n_s16(x1m6, ShiftCol + 1);
	tp03 = vshlq_n_s16(tp03, ShiftCol);
	tp12 = vshlq_n_s16(tp12, ShiftCol);
	tm03 = vshlq_n_s16(tm03, ShiftCol);
	tm12 = vshlq_n_s16(tm12, ShiftCol);
	x3m4 = vshlq_n_s16(x3m4, ShiftCol);
	x0m7 = vshlq_n_s16(x0m7, ShiftCol);

	int16x8_t r4 = vqsubq_s16(tp03, tp12);
	int16x8_t diff = vqsubq_s16(x1m6, x2m5);
	tp12 = vqaddq_s16(tp12, tp12);
	x2m5 = vqaddq_s16(x2m5, x2m5);
	int16x8_t r0 = vqaddq_s16(tp12, r4);
	int16x8_t sum = vqaddq_s16(x2m5, diff);

	const int16x8_t one = vdupq_n_s16(1);
	const int16_t tan1h = (int16_t)FDCT_TAN1 / 2;
	const int16_t tan2h = (int16_t)FDCT_TAN2 / 2;
	const int16_t tan3h = (int16_t)FDCT_TAN3 / 2;
	const int16_t sqrt2h = (int16_t)FDCT_SQRT2 / 2;

	int16x8_t r6 = vqsubq_s16(vqdmulhq_n_s16(tm03, tan2h), tm12);
	int16x8_t r2 = vqaddq_s16(vqdmulhq_n_s16(tm12, tan2h), tm03);
	int16x8_t tp65 = vorrq_s16(vqdmulhq_n_s16(sum, sqrt2h), one);
	r2 = vorrq_s16(r2, one);
	r6 = vorrq_s16(r6, one);
	int16x8_t tm65 = vqdmulhq_n_s16(diff, sqrt2h);

	int16x8_t tm465 = vqsubq_s16(x3m4, tm65);
	int16x8_t tm765 = vqsubq_s16(x0m7, tp65);
	int16x8_t tp765 = vqaddq_s16(tp65, x0m7);
	int16x8_t tp465 = vqaddq_s16(tm65, x3m4);

	int16x8_t tmp3 = vqaddq_s16(vqdmulhq_n_s16(tm465, tan3h), tm465);
	int16x8_t tmp4 = vqdmulhq_n_s16(tp465, tan1h);
	int16x8_t tmp5 = vqaddq_s16(vqdmulhq_n_s16(tm765, tan3h), tm765);
	int16x8_t tmp6 = vqdmulhq_n_s16(tp765, tan1h);

	int16x8_t r1 = vqaddq_s16(tmp4, tp765);
	int16x8_t r3 = vqsubq_s16(tm765, tmp3);
	int16x8_t r5 = vqaddq_s16(tm465, tmp5);
	int16x8_t r7 = vqsubq_s16(tmp6, tp465);

	// Row pass. After the transpose, vector c holds column c of every row.
	VMX_Transpose8x8(r0, r1, r2, r3, r4, r5, r6, r7);
	int16x8_t s0 = vqaddq_s16(r0, r7), d0 = vqsubq_s16(r0, r7);
	int16x8_t s1 = vqaddq_s16(r1, r6), d1 = vqsubq_s16(r1, r6);
	int16x8_t s2 = vqaddq_s16(r2, r5), d2 = vqsubq_s16(r2, r5);
	int16x8_t s3 = vqaddq_s16(r3, r4), d3 = vqsubq_s16(r3, r4);

	const int32x4_t round = vdupq_n_s32(RoundRow);
	const int16x8_t n = vld1q_s16(kFdctRowConst[0]);
	const int16x8_t A = vld1q_s16(kFdctRowConst[1]);
	const int16x8_t B = vld1q_s16(kFdctRowConst[2]);
	const int16x8_t c1 = vld1q_s16(kFdctRowConst[3]);
	const int16x8_t c3 = vld1q_s16(kFdctRowConst[4]);
	const int16x8_t c5 = vld1q_s16(kFdctRowConst[5]);
	const int16x8_t c7 = vld1q_s16(kFdctRowConst[6]);
	int16x8_t y0 = VMX_FdctRowOut<false, false, false>(s0, n, s1, n, s2, n, s3, n, round);
	int16x8_t y4 = VMX_FdctRowOut<true, true, false>(s0, n, s1, n, s2, n, s3, n, round);
	int16x8_t y2 = VMX_FdctRowOut<false, true, true>(s0, A, s1, B, s2, B, s3, A, round);
	int16x8_t y6 = VMX_FdctRowOut<true, false, true>(s0, B, s1, A, s2, A, s3, B, round);
	int16x8_t y1 = VMX_FdctRowOut<false, false, false>(d0, c1, d1, c3, d2, c5, d3, c7, round);
	int16x8_t y3 = VMX_FdctRowOut<true, true, true>(d0, c3, d1, c7, d2, c1, d3, c5, round);
	int16x8_t y5 = VMX_FdctRowOut<true, false, false>(d0, c5, d1, c1, d2, c7, d3, c3, round);
	int16x8_t y7 = VMX_FdctRowOut<true, false, true>(d0, c7, d1, c5, d2, c3, d3, c1, round);

	// Vector c now holds column c of the 8 rows (lane r = row r). Quantize and
	// zigzag in this layout with the transposed matrix and zigzag tables, which
	// saves transposing back.
	// Quantize: sign(x) * mulhi(mulhi(|x| + corr, recip), scale).
	y0 = VMX_FdctQuant<ScaleIsShift>(y0, matrix + 0);
	y1 = VMX_FdctQuant<ScaleIsShift>(y1, matrix + 8);
	y2 = VMX_FdctQuant<ScaleIsShift>(y2, matrix + 16);
	y3 = VMX_FdctQuant<ScaleIsShift>(y3, matrix + 24);
	y4 = VMX_FdctQuant<ScaleIsShift>(y4, matrix + 32);
	y5 = VMX_FdctQuant<ScaleIsShift>(y5, matrix + 40);
	y6 = VMX_FdctQuant<ScaleIsShift>(y6, matrix + 48);
	y7 = VMX_FdctQuant<ScaleIsShift>(y7, matrix + 56);

	// Zigzag.
	int8x16x4_t lo = { { vreinterpretq_s8_s16(y0), vreinterpretq_s8_s16(y1), vreinterpretq_s8_s16(y2), vreinterpretq_s8_s16(y3) } };
	int8x16x4_t hi = { { vreinterpretq_s8_s16(y4), vreinterpretq_s8_s16(y5), vreinterpretq_s8_s16(y6), vreinterpretq_s8_s16(y7) } };
	out[0] = vreinterpretq_s16_s8(vqtbl4q_s8(lo, vld1q_u8(kZigZag[0])));
	for (int i = 1; i < 7; i++)
		out[i] = vreinterpretq_s16_s8(vqtbx4q_s8(vqtbl4q_s8(lo, vld1q_u8(kZigZag[i])), hi, vld1q_u8(kZigZag[i + 8])));
	out[7] = vreinterpretq_s16_s8(vqtbl4q_s8(hi, vld1q_u8(kZigZag[15])));
}

static inline void VMX_StoreFdctOut(const int16x8_t* o, __m128i* out0, __m128i* out1, __m128i* out2, __m128i* out3, __m128i* out4, __m128i* out5, __m128i* out6, __m128i* out7)
{
	*out0 = vreinterpretq_m128i_s16(o[0]);
	*out1 = vreinterpretq_m128i_s16(o[1]);
	*out2 = vreinterpretq_m128i_s16(o[2]);
	*out3 = vreinterpretq_m128i_s16(o[3]);
	*out4 = vreinterpretq_m128i_s16(o[4]);
	*out5 = vreinterpretq_m128i_s16(o[5]);
	*out6 = vreinterpretq_m128i_s16(o[6]);
	*out7 = vreinterpretq_m128i_s16(o[7]);
}

template <bool ScaleIsShift>
static inline __attribute__((always_inline)) void VMX_FdctQuantZig8(const BYTE* src, int stride, const uint16_t* matrix, short addVal, __m128i* out0, __m128i* out1, __m128i* out2, __m128i* out3, __m128i* out4, __m128i* out5, __m128i* out6, __m128i* out7)
{
	const int16x8_t vadd = vdupq_n_s16(addVal);
#define VMX_LOAD8(i) int16x8_t x##i = vqaddq_s16(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(src + (i) * stride))), vadd)
	VMX_LOAD8(0); VMX_LOAD8(1); VMX_LOAD8(2); VMX_LOAD8(3); VMX_LOAD8(4); VMX_LOAD8(5); VMX_LOAD8(6); VMX_LOAD8(7);
#undef VMX_LOAD8
	int16x8_t o[8];
	VMX_FDCT_8X8_QUANT_ZIG_NEON<SHIFT_FRW_COL, SHIFT_FRW_ROW, RND_FRW_ROW, ScaleIsShift>(x0, x1, x2, x3, x4, x5, x6, x7, matrix, o);
	VMX_StoreFdctOut(o, out0, out1, out2, out3, out4, out5, out6, out7);
}

template <bool ScaleIsShift>
static inline __attribute__((always_inline)) void VMX_FdctQuantZig16(const BYTE* src, int stride, const uint16_t* matrix, short addVal, __m128i* out0, __m128i* out1, __m128i* out2, __m128i* out3, __m128i* out4, __m128i* out5, __m128i* out6, __m128i* out7)
{
	const int16x8_t vadd = vdupq_n_s16(addVal);
	//Shift down by 6 bits, as actual DCT range is between -512 and +512
#define VMX_LOAD16(i) int16x8_t x##i = vqaddq_s16(vreinterpretq_s16_u16(vshrq_n_u16(vld1q_u16((const uint16_t*)(src + (i) * stride)), 6)), vadd)
	VMX_LOAD16(0); VMX_LOAD16(1); VMX_LOAD16(2); VMX_LOAD16(3); VMX_LOAD16(4); VMX_LOAD16(5); VMX_LOAD16(6); VMX_LOAD16(7);
#undef VMX_LOAD16
	int16x8_t o[8];
	VMX_FDCT_8X8_QUANT_ZIG_NEON<SHIFT_FRW_COL10, SHIFT_FRW_ROW10, RND_FRW_ROW10, ScaleIsShift>(x0, x1, x2, x3, x4, x5, x6, x7, matrix, o);
	VMX_StoreFdctOut(o, out0, out1, out2, out3, out4, out5, out6, out7);
}

// EncodeZerosSmall followed by EncodeValue(data, pos[0]) as one code: the zero-run code
// shifted up by the value code's length, ORed with the value code, written once. The two
// codes land in the same bits as when written one after the other, and the bit position
// takes one subtraction instead of two.
#define VMX_EncodeZerosSmallAndValue(data) { \
		zeroLut = GolombZeroCodeLut[nz]; \
		pos += nz; \
		const short v = pos[0]; \
		const uint32_t vlen = GolombLengthLut[v]; \
		data.BitsLeft -= (int)(zeroLut.length + vlen); \
		buffer_t t = v; \
		data.Temp |= ((zeroLut.value << vlen) | t) << (data.BitsLeft & 63); \
}

// Branchless EmitBits32 for the encode loops: always store the top 32 bits, and advance by 4
// only when they are complete. Whenever the branching version stores, this one writes the same
// 4 bytes at the same position; the extra stores write bytes that a later store or the final
// flush rewrites, and never reach past StreamPos + 4 (the branching version reaches + 8), so
// the bitstream and the buffer bounds are unchanged. The branch is taken every few
// coefficients in a data-dependent pattern, so removing it saves mispredictions.
#define VMX_EmitBits32NB(data) \
{ \
	uint32_t value = (uint32_t)VMX_BUFFERSWAP(data.Temp); /* first 4 bytes = top 32 bits */ \
	memcpy(data.StreamPos, &value, sizeof(value)); \
	int full = data.BitsLeft < 33; \
	data.Temp <<= (full << 5); \
	data.StreamPos += (full << 2); \
	data.BitsLeft += (full << 5); \
}

// Flat blocks (one sample value in all 64 positions) are common in graphics: backgrounds,
// solid boxes, and fully opaque or fully transparent alpha. Within one call to an encode
// loop the quantizer matrix and addVal are fixed, so the FDCT output of a flat block depends
// only on its sample value. The loops keep the output of the last flat block and reuse it
// when the next flat block has the same value, which gives the same coefficients the FDCT
// would. The test uses scalar loads, so it runs beside the FDCT's vector work.
// Returns the sample value of a flat 8-bit block, or -1.
static inline int VMX_FlatBlockKey8(const BYTE* src, int stride)
{
	uint64_t r0;
	memcpy(&r0, src, 8);
	const uint64_t pattern = (r0 & 0xFF) * 0x0101010101010101ULL;
	uint64_t acc = 0;
	for (int i = 1; i < 8; i++)
	{
		uint64_t r;
		memcpy(&r, src + i * stride, 8);
		acc |= r ^ pattern;
	}
	acc |= r0 ^ pattern;
	return acc ? -1 : (int)(r0 & 0xFF);
}

// Same for a 16-bit block (8 samples of 2 bytes per row).
static inline int VMX_FlatBlockKey16(const BYTE* src, int stride)
{
	uint64_t r0, r1;
	memcpy(&r0, src, 8);
	memcpy(&r1, src + 8, 8);
	const uint64_t pattern = (r0 & 0xFFFF) * 0x0001000100010001ULL;
	uint64_t acc = (r0 ^ pattern) | (r1 ^ pattern);
	for (int i = 1; i < 8; i++)
	{
		uint64_t a, b;
		memcpy(&a, src + i * stride, 8);
		memcpy(&b, src + i * stride + 8, 8);
		acc |= (a ^ pattern) | (b ^ pattern);
	}
	return acc ? -1 : (int)(r0 & 0xFFFF);
}

#define VMX_FDCT_FLAT_CACHED(fdct, keyFn) \
	{ \
		const int flatKey = keyFn(src, stride); \
		if (flatKey >= 0 && flatKey == cachedFlatKey) \
		{ \
			a0 = cachedFlat[0]; a1 = cachedFlat[1]; a2 = cachedFlat[2]; a3 = cachedFlat[3]; \
			a4 = cachedFlat[4]; a5 = cachedFlat[5]; a6 = cachedFlat[6]; a7 = cachedFlat[7]; \
		} \
		else \
		{ \
			fdct(src, stride, matrix, addVal, &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7); \
			if (flatKey >= 0) \
			{ \
				cachedFlatKey = flatKey; \
				cachedFlat[0] = a0; cachedFlat[1] = a1; cachedFlat[2] = a2; cachedFlat[3] = a3; \
				cachedFlat[4] = a4; cachedFlat[5] = a5; cachedFlat[6] = a6; cachedFlat[7] = a7; \
			} \
		} \
	}

// The encode loops' FDCT call for VMX_FDCT_FLAT_CACHED, with the matrix prepared once per slice.
#define VMX_FDCT_PREP8(src, stride, matrix, addVal, ...) \
	if (fdctMatrix.scaleIsShift) VMX_FdctQuantZig8<true>(src, stride, fdctMatrix.m, addVal, __VA_ARGS__); \
	else VMX_FdctQuantZig8<false>(src, stride, fdctMatrix.m, addVal, __VA_ARGS__)
#define VMX_FDCT_PREP16(src, stride, matrix, addVal, ...) \
	if (fdctMatrix.scaleIsShift) VMX_FdctQuantZig16<true>(src, stride, fdctMatrix.m, addVal, __VA_ARGS__); \
	else VMX_FdctQuantZig16<false>(src, stride, fdctMatrix.m, addVal, __VA_ARGS__)

// Bit i set where coefficient i of the 8x8 block is nonzero. Same result as the SSE
// packs + cmpeq + movemask sequence (a saturating pack keeps nonzero values nonzero),
// in about half the instructions: narrow the per-lane tests to bytes, weight each byte
// by its bit, and fold with three pairwise adds.
static inline uint64_t VMX_NonZeroMask64(__m128i a0, __m128i a1, __m128i a2, __m128i a3, __m128i a4, __m128i a5, __m128i a6, __m128i a7)
{
	static const uint8_t kBit[16] = { 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };
	const uint8x16_t w = vld1q_u8(kBit);
#define VMX_NZ16(x, y) vandq_u8(vcombine_u8(vmovn_u16(vtstq_s16(vreinterpretq_s16_m128i(x), vreinterpretq_s16_m128i(x))), \
	vmovn_u16(vtstq_s16(vreinterpretq_s16_m128i(y), vreinterpretq_s16_m128i(y)))), w)
	uint8x16_t n0 = VMX_NZ16(a0, a1);
	uint8x16_t n1 = VMX_NZ16(a2, a3);
	uint8x16_t n2 = VMX_NZ16(a4, a5);
	uint8x16_t n3 = VMX_NZ16(a6, a7);
#undef VMX_NZ16
	uint8x16_t s = vpaddq_u8(vpaddq_u8(n0, n1), vpaddq_u8(n2, n3));
	s = vpaddq_u8(s, s);
	return vgetq_lane_u64(vreinterpretq_u64_u8(s), 0);
}

//Forward DCT8x8 + Quantize + ZigZag. The encode loops prepare the matrix once
//per slice and call VMX_FdctQuantZig8 directly; this entry point prepares it
//per call.
void VMX_FDCT_8X8_QUANT_ZIG_128(const BYTE* src, int stride, unsigned short* matrix, short addVal, __m128i* out0, __m128i* out1, __m128i* out2, __m128i* out3, __m128i* out4, __m128i* out5, __m128i* out6, __m128i* out7) {
	VMX_FdctMatrixNeon prep;
	VMX_PrepareFdctMatrixNeon(matrix, prep);
	if (prep.scaleIsShift) VMX_FdctQuantZig8<true>(src, stride, prep.m, addVal, out0, out1, out2, out3, out4, out5, out6, out7);
	else VMX_FdctQuantZig8<false>(src, stride, prep.m, addVal, out0, out1, out2, out3, out4, out5, out6, out7);
}

//16-Bit Forward DCT8x8 + Quantize + ZigZag. Source is 16-bit unsigned values
void VMX_FDCT_8X8_QUANT_ZIG_128_16(const BYTE* src, int stride, unsigned short* matrix, short addVal, __m128i* out0, __m128i* out1, __m128i* out2, __m128i* out3, __m128i* out4, __m128i* out5, __m128i* out6, __m128i* out7) {
	VMX_FdctMatrixNeon prep;
	VMX_PrepareFdctMatrixNeon(matrix, prep);
	if (prep.scaleIsShift) VMX_FdctQuantZig16<true>(src, stride, prep.m, addVal, out0, out1, out2, out3, out4, out5, out6, out7);
	else VMX_FdctQuantZig16<false>(src, stride, prep.m, addVal, out0, out1, out2, out3, out4, out5, out6, out7);
}

void VMX_EncodePlaneInternal128(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	VMX_PLANE plane = *pPlane;

	//int width = plane.Size.width;
	int height = VMX_SLICE_HEIGHT;
	short dcPred = 0;
	short dc = 0;
	BYTE* src = plane.Data + s->Offset[plane.Index];
	int stride = plane.Stride;

	uint32_t numZeros = 0;
	uint64_t mIndex = 0;
	uint32_t input = 0;
	uint32_t bc = 0;

	VMX_SLICE_DATA dataDC = s->DC;
	VMX_SLICE_DATA dataAC = s->AC;
	short* TempBlock = s->TempBlock;


	int dcshift = instance->DCShift;
	int dcround = 0;
	if (dcshift) dcround = 1 << (dcshift - 1);
	int addVal = 0;
	if (plane.Index == 0 || plane.Index == 3) addVal = -128;

	VMX_FdctMatrixNeon fdctMatrix;
	VMX_PrepareFdctMatrixNeon(instance->EncodeMatrix, fdctMatrix);

	uint64_t nz;
	short* pos = TempBlock;
	short* end;

	GolombZeroCodeLookup zeroLut;
	int cachedFlatKey = -1;
	__m128i cachedFlat[8];

	for (int y = 0; y < height; y += 8)
	{
		for (int x = 0; x < stride; x += 8)
		{
			__m128i a0, a1, a2, a3, a4, a5, a6, a7;
			VMX_FDCT_FLAT_CACHED(VMX_FDCT_PREP8, VMX_FlatBlockKey8)
			src += 8;

			dc = _mm_extract_epi16(a0, 0);
			dc += dcround;
			dc >>= dcshift;

			//One bit per nonzero AC coefficient, in zigzag order (the DC bit is always clear).
			mIndex = VMX_NonZeroMask64(a0, a1, a2, a3, a4, a5, a6, a7) & ~1ULL;

			EncodeDC(dataDC, (dc - dcPred));
			VMX_EmitBits32NB(dataDC);
			dcPred = dc;

			if (mIndex == 0)
			{
				numZeros += 64;
				continue;
			}

			Get2MagSignPlusOneV(a0);
			_mm_store_si128((__m128i*) & TempBlock[0], a0);

			if ((mIndex & 0x00000000FFFFFF00)) {
				Get2MagSignPlusOneV(a1);
				Get2MagSignPlusOneV(a2);
				Get2MagSignPlusOneV(a3);
				_mm_store_si128((__m128i*) & TempBlock[8], a1);
				_mm_store_si128((__m128i*) & TempBlock[16], a2);
				_mm_store_si128((__m128i*) & TempBlock[24], a3);
			}
			if ((mIndex & 0xFFFFFFFF00000000)) {
				Get2MagSignPlusOneV(a4);
				Get2MagSignPlusOneV(a5);
				Get2MagSignPlusOneV(a6);
				Get2MagSignPlusOneV(a7);
				_mm_store_si128((__m128i*) & TempBlock[32], a4);
				_mm_store_si128((__m128i*) & TempBlock[40], a5);
				_mm_store_si128((__m128i*) & TempBlock[48], a6);
				_mm_store_si128((__m128i*) & TempBlock[56], a7);
			}

			pos = TempBlock;
			end = pos + 64;

			if (mIndex)
			{
				nz = _tzcnt_u64(mIndex);
				numZeros += nz;
				EncodeZeros(dataAC);
				VMX_EmitBits32NB(dataAC);
				EncodeValue(dataAC, pos[0]);
				pos++;
				mIndex >>= nz;
				mIndex >>= 1; //NB: Separate shifts necessary, as nz could be 63 and a shift of 64 won't work as any shift outside 0-63 is masked out by CPU.
				VMX_EmitBits32NB(dataAC);

				while (1)
				{
					if (mIndex)
					{
						nz = _tzcnt_u64(mIndex);
						VMX_EncodeZerosSmallAndValue(dataAC);
						pos++;
						mIndex >>= nz + 1;
						VMX_EmitBits32NB(dataAC);
					}
					else {
						numZeros = end - pos;
						break;
					}
				}
			}
			else {
				numZeros += end - pos;
			}

		}
		src += (7 * stride);
	}
	EncodeZeros(dataAC);
	VMX_EmitBits32NB(dataAC);
	FlushRemainingBits(dataAC);
	FlushRemainingBits(dataDC);
	s->DC = dataDC;
	s->AC = dataAC;
}

void VMX_EncodePlaneInternal128_16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	VMX_PLANE plane = *pPlane;

	//int width = plane.Size.width;
	int height = VMX_SLICE_HEIGHT;
	short dcPred = 0;
	short dc = 0;
	BYTE* src = plane.Data + s->Offset16[plane.Index];
	int stride = plane.Stride * 2;

	uint32_t numZeros = 0;
	uint64_t mIndex = 0;
	uint32_t input = 0;
	uint32_t bc = 0;

	VMX_SLICE_DATA dataDC = s->DC;
	VMX_SLICE_DATA dataAC = s->AC;
	short* TempBlock = s->TempBlock;


	int dcshift = instance->DCShift;
	int dcround = 0;
	if (dcshift) dcround = 1 << (dcshift - 1);
	int addVal = 0;
	if (plane.Index == 0 || plane.Index == 3) addVal = -512;

	VMX_FdctMatrixNeon fdctMatrix;
	VMX_PrepareFdctMatrixNeon(instance->EncodeMatrix, fdctMatrix);

	uint64_t nz;
	short* pos = TempBlock;
	short* end;

	GolombZeroCodeLookup zeroLut;
	int cachedFlatKey = -1;
	__m128i cachedFlat[8];

	for (int y = 0; y < height; y += 8)
	{
		for (int x = 0; x < stride; x += 16)
		{
			__m128i a0, a1, a2, a3, a4, a5, a6, a7;
			VMX_FDCT_FLAT_CACHED(VMX_FDCT_PREP16, VMX_FlatBlockKey16)
			src += 16;

			dc = _mm_extract_epi16(a0, 0);
			dc += dcround;
			dc >>= dcshift;

			//One bit per nonzero AC coefficient, in zigzag order (the DC bit is always clear).
			mIndex = VMX_NonZeroMask64(a0, a1, a2, a3, a4, a5, a6, a7) & ~1ULL;

			EncodeDC(dataDC, (dc - dcPred));
			VMX_EmitBits32NB(dataDC);
			dcPred = dc;

			if (mIndex == 0)
			{
				numZeros += 64;
				continue;
			}

			Get2MagSignPlusOneV(a0);
			_mm_store_si128((__m128i*) & TempBlock[0], a0);

			if ((mIndex & 0x00000000FFFFFF00)) {
				Get2MagSignPlusOneV(a1);
				Get2MagSignPlusOneV(a2);
				Get2MagSignPlusOneV(a3);
				_mm_store_si128((__m128i*) & TempBlock[8], a1);
				_mm_store_si128((__m128i*) & TempBlock[16], a2);
				_mm_store_si128((__m128i*) & TempBlock[24], a3);
			}
			if ((mIndex & 0xFFFFFFFF00000000)) {
				Get2MagSignPlusOneV(a4);
				Get2MagSignPlusOneV(a5);
				Get2MagSignPlusOneV(a6);
				Get2MagSignPlusOneV(a7);
				_mm_store_si128((__m128i*) & TempBlock[32], a4);
				_mm_store_si128((__m128i*) & TempBlock[40], a5);
				_mm_store_si128((__m128i*) & TempBlock[48], a6);
				_mm_store_si128((__m128i*) & TempBlock[56], a7);
			}

			pos = TempBlock;
			end = pos + 64;

			if (mIndex)
			{
				nz = _tzcnt_u64(mIndex);
				numZeros += nz;
				EncodeZeros(dataAC);
				VMX_EmitBits32NB(dataAC);
				EncodeValue(dataAC, pos[0]);
				pos++;
				mIndex >>= nz;
				mIndex >>= 1; //NB: Separate shifts necessary, as nz could be 63 and a shift of 64 won't work as any shift outside 0-63 is masked out by CPU.
				VMX_EmitBits32NB(dataAC);

				while (1)
				{
					if (mIndex)
					{
						nz = _tzcnt_u64(mIndex);
						VMX_EncodeZerosSmallAndValue(dataAC);
						pos++;
						mIndex >>= nz + 1;
						VMX_EmitBits32NB(dataAC);
					}
					else {
						numZeros = end - pos;
						break;
					}
				}
			}
			else {
				numZeros += end - pos;
			}

		}
		src += (7 * stride);
	}
	EncodeZeros(dataAC);
	VMX_EmitBits32NB(dataAC);
	FlushRemainingBits(dataAC);
	FlushRemainingBits(dataDC);
	s->DC = dataDC;
	s->AC = dataAC;
}

void VMX_DecodePlaneInternal128(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	buffer_t b = 0;
	buffer_t bc = 0;
	buffer_t val = 0;

	VMX_PLANE plane = *pPlane;

	int height = VMX_SLICE_HEIGHT;
	int shift = 0;
	if (plane.Index == 0 || plane.Index == 3)
	{
		shift = 128;
	}
	char* pDst = (char*)(plane.Data + s->Offset[plane.Index]);
	int stride = plane.Stride;
	int dcPred = 0;
	buffer_t termsToDecode = 0;

	int dcshift = instance->DCShift;

	VMX_SLICE_DATA dataDC = s->DC;
	VMX_SLICE_DATA dataAC = s->AC;
	short* TempBlock = s->TempBlock;
	short* TempBlock2 = s->TempBlock2;

	unsigned short* matrix = instance->DecodeMatrix;

	int validCount = 0;

	for (int y = 0; y < height; y += 8)
	{
		for (int x = 0; x < stride; x += 8)
		{
			memset(TempBlock2, 0, 128);
			//Decode 64 values		
			validCount = 0;
			if (termsToDecode < 64)
			{
				validCount = 1;
			}
			while (termsToDecode < 64)
			{
				GolombLookup l = GolombLookupLut[(dataAC.TempRead >> (dataAC.BitsLeft - 12)) & 0xFFF];
				if (l.length)
				{
					dataAC.BitsLeft -= l.length;
					TempBlock2[termsToDecode] = l.value;
					termsToDecode += l.zeros;
				}
				else {
					bc = 0;
					GETBITB(dataAC, b);
					if (b)
					{
						GETBITB(dataAC, b);
						if (b)
						{
							termsToDecode++;
						}
						else {
							GETZEROSB(dataAC, bc);
							bc += 2;
							GETBITSB(dataAC, bc, val);
							termsToDecode += val;
							bc = 0;
						}
					}
					else {
						GETZEROSB(dataAC, bc);
						bc += 2;
						GETBITSB(dataAC, bc, val);
						TempBlock2[termsToDecode] = GetIntFrom2MagSign((val - 1));
						termsToDecode++;
					}
				}

				RELOADBITS(dataAC);
			}
			termsToDecode -= 64;

			//Read DC
			GETBIT(dataDC, b);
			if (b)
			{
				GETBIT(dataDC, b);
			}
			else {
				GETZEROS(dataDC, bc);
				bc += 2;
				GETBITS(dataDC, bc, val);
				TempBlock2[0] = GetIntFrom2MagSign((val - 1));
				TempBlock2[0] = static_cast<short>(static_cast<int>(TempBlock2[0]) * (1 << dcshift));
			}

			TempBlock = TempBlock2;
			TempBlock[0] += dcPred;
			dcPred = TempBlock[0];

			if (validCount)
			{
				VMX_ZIG_INVQUANTIZE_IDCT_8X8_128(TempBlock, matrix, (BYTE*)pDst, stride, shift);
			}
			else {
				VMX_BROADCAST_DC_8X8_128(TempBlock[0], (BYTE*)pDst, stride, shift);
			}

			pDst += 8;
		}
		pDst += (7 * stride);

	}

	REWINDOVERREAD(dataAC);

	FLUSHREMAININGREADBITS(dataDC);
	FLUSHREMAININGREADBITS(dataAC);
	s->AC = dataAC;
	s->DC = dataDC;
}

void VMX_DecodePlaneInternal128_16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	buffer_t b = 0;
	buffer_t bc = 0;
	buffer_t val = 0;

	VMX_PLANE plane = *pPlane;

	int height = VMX_SLICE_HEIGHT;
	int shift = 0;
	if (plane.Index == 0 || plane.Index == 3)
	{
		shift = 512;
	}
	char* pDst = (char*)(plane.Data + s->Offset16[plane.Index]);
	int stride = plane.Stride * 2;
	int dcPred = 0;
	buffer_t termsToDecode = 0;

	int dcshift = instance->DCShift;

	VMX_SLICE_DATA dataDC = s->DC;
	VMX_SLICE_DATA dataAC = s->AC;
	short* TempBlock = s->TempBlock;
	short* TempBlock2 = s->TempBlock2;

	unsigned short* matrix = instance->DecodeMatrix;

	int validCount = 0;

	for (int y = 0; y < height; y += 8)
	{
		for (int x = 0; x < stride; x += 16)
		{
			memset(TempBlock2, 0, 128);
			//Decode 64 values		
			validCount = 0;
			if (termsToDecode < 64)
			{
				validCount = 1;
			}
			while (termsToDecode < 64)
			{
				GolombLookup l = GolombLookupLut[(dataAC.TempRead >> (dataAC.BitsLeft - 12)) & 0xFFF];
				if (l.length)
				{
					dataAC.BitsLeft -= l.length;
					TempBlock2[termsToDecode] = l.value;
					termsToDecode += l.zeros;
				}
				else {
					bc = 0;
					GETBITB(dataAC, b);
					if (b)
					{
						GETBITB(dataAC, b);
						if (b)
						{
							termsToDecode++;
						}
						else {
							GETZEROSB(dataAC, bc);
							bc += 2;
							GETBITSB(dataAC, bc, val);
							termsToDecode += val;
							bc = 0;
						}
					}
					else {
						GETZEROSB(dataAC, bc);
						bc += 2;
						GETBITSB(dataAC, bc, val);
						TempBlock2[termsToDecode] = GetIntFrom2MagSign((val - 1));
						termsToDecode++;
					}
				}

				RELOADBITS(dataAC);
			}
			termsToDecode -= 64;

			//Read DC
			GETBIT(dataDC, b);
			if (b)
			{
				GETBIT(dataDC, b);
			}
			else {
				GETZEROS(dataDC, bc);
				bc += 2;
				GETBITS(dataDC, bc, val);
				TempBlock2[0] = GetIntFrom2MagSign((val - 1));
				TempBlock2[0] = static_cast<short>(static_cast<int>(TempBlock2[0]) * (1 << dcshift));
			}

			TempBlock = TempBlock2;
			TempBlock[0] += dcPred;
			dcPred = TempBlock[0];

			validCount = 1;
			if (validCount)
			{
				VMX_ZIG_INVQUANTIZE_IDCT_8X8_128_16(TempBlock, matrix, (BYTE*)pDst, stride, shift);
			}
			else {
				VMX_BROADCAST_DC_8X8_128_16(TempBlock[0], (BYTE*)pDst, stride, shift);
			}

			pDst += 16;
		}
		pDst += (7 * stride);

	}

	REWINDOVERREAD(dataAC);

	FLUSHREMAININGREADBITS(dataDC);
	FLUSHREMAININGREADBITS(dataAC);
	s->AC = dataAC;
	s->DC = dataDC;
}

void VMX_DecodePlanePreviewInternal(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	buffer_t b = 0;
	buffer_t bc = 0;
	buffer_t val = 0;

	VMX_PLANE plane = *pPlane;

	int stride = plane.Stride;
	int width = plane.Stride >> 3; //We need to read the correct number of DC values per row, so we use stride here
	int height = VMX_SLICE_HEIGHT >> 3;
	int shift = 0;
	if (plane.Index == 0 || plane.Index == 3)
	{
		shift = 128;
	}

	char* pDst = (char*)(plane.Data + (s->Offset[plane.Index] >> 3));
	int dcPred = 0;
	int dcshift = instance->DCShift;

	VMX_SLICE_DATA dataDC = s->DC;

	for (int y = 0; y < height; y++)
	{
		char* dst = pDst;
		for (int x = 0; x < width; x++)
		{
			short dc = 0;
			//Read DC
			GETBIT(dataDC, b);
			if (b)
			{
				GETBIT(dataDC, b);
			}
			else {
				GETZEROS(dataDC, bc);
				bc += 2;
				GETBITS(dataDC, bc, val);
				dc = GetIntFrom2MagSign((val - 1));
				dc = static_cast<short>(static_cast<int>(dc) * (1 << dcshift));
			}

			dc += dcPred;
			dcPred = dc;

			dc += 4;
			dc >>= 3;
			dc += shift;

			dst[0] = dc;
			dst += 1;
		}
		pDst += stride;
	}
	FLUSHREMAININGREADBITS(dataDC);
	s->DC = dataDC;
}

void VMX_DecodePlaneInternal(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s);
void VMX_DecodePlanePairInternal(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* sA, VMX_SLICE_SET* sB)
{
	VMX_DecodePlaneInternal(instance, pPlane, sA);
	VMX_DecodePlaneInternal(instance, pPlane, sB);
}

void VMX_DecodePlaneInternal16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s);
void VMX_DecodePlanePairInternal16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* sA, VMX_SLICE_SET* sB)
{
	VMX_DecodePlaneInternal16(instance, pPlane, sA);
	VMX_DecodePlaneInternal16(instance, pPlane, sB);
}

void VMX_DecodePlaneInternal(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
#if defined(AVX2)
	if (instance->avx2)
	{
		VMX_DecodePlaneInternal256(instance, pPlane, s);
	}
	else
	{
		VMX_DecodePlaneInternal128(instance, pPlane, s);
	}
#else
	VMX_DecodePlaneInternal128(instance, pPlane, s);
#endif
}

void VMX_DecodePlaneInternal16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
#if defined(AVX2)
	if (instance->avx2)
	{
		VMX_DecodePlaneInternal256_16(instance, pPlane, s);
	}
	else
	{
		VMX_DecodePlaneInternal128_16(instance, pPlane, s);
	}
#else
	VMX_DecodePlaneInternal128_16(instance, pPlane, s);
#endif
}

void VMX_EncodePlaneInternal(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
#if defined(AVX2)
	if (instance->avx2)
	{
		VMX_EncodePlaneInternal256(instance, pPlane, s);
	}
	else
	{
		VMX_EncodePlaneInternal128(instance, pPlane, s);
	}
#else
	VMX_EncodePlaneInternal128(instance, pPlane, s);
#endif
}

int VMX_EncodeSliceFromUYVY(VMX_INSTANCE* instance, VMX_SLICE_SET* s, BYTE* src, int srcStride, VMX_SIZE size)
{
	(void)instance; (void)s; (void)src; (void)srcStride; (void)size;
	return 0;
}

int VMX_EncodeSliceFromYUY2(VMX_INSTANCE* instance, VMX_SLICE_SET* s, BYTE* src, int srcStride, VMX_SIZE size)
{
	(void)instance; (void)s; (void)src; (void)srcStride; (void)size;
	return 0;
}

void VMX_EncodePlaneInternal16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
#if defined(AVX2)
	if (instance->avx2)
	{
		VMX_EncodePlaneInternal256_16(instance, pPlane, s);
	}
	else
	{
		VMX_EncodePlaneInternal128_16(instance, pPlane, s);
	}
#else
	VMX_EncodePlaneInternal128_16(instance, pPlane, s);
#endif
}

//Deinterleaves 32 pixels (64 bytes) of YUY2 or UYVY into 32 Y, 16 U and 16 V bytes.
static inline void VMX_Deinterleave422Block(const __m128i shuffle, const BYTE* pSrc, BYTE* pY, BYTE* pU, BYTE* pV)
{
	__m128i uyvy1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(pSrc)), shuffle); //yyyyyyyy uuuuvvvv
	__m128i uyvy2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(pSrc + 16)), shuffle);
	__m128i uyvy3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(pSrc + 32)), shuffle);
	__m128i uyvy4 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(pSrc + 48)), shuffle);

	_mm_storeu_si128((__m128i*)pY, _mm_unpacklo_epi64(uyvy1, uyvy2));
	_mm_storeu_si128((__m128i*)(pY + 16), _mm_unpacklo_epi64(uyvy3, uyvy4));

	__m128i uv1 = _mm_unpackhi_epi32(uyvy1, uyvy2); //uuuuuuuuvvvvvvvv
	__m128i uv2 = _mm_unpackhi_epi32(uyvy3, uyvy4); //uuuuuuuuvvvvvvvv
	_mm_storeu_si128((__m128i*)pU, _mm_unpacklo_epi64(uv1, uv2));
	_mm_storeu_si128((__m128i*)pV, _mm_unpackhi_epi64(uv1, uv2));
}

// Same row-tail handling as the x86 128-bit path: the last partial 32-pixel block
// is deinterleaved from a zero-padded copy and written only up to each
// destination stride, so it never crosses into the next row (which another
// thread's slice may own).
static void VMX_Deinterleave422(bool isYUY2, const BYTE* src, int srcStride,
                                BYTE* ydst, int ystride, BYTE* udst, int ustride,
                                BYTE* vdst, int vstride, VMX_SIZE size)
{
	const int width = size.width;
	const int fullPixels = width & ~31;
	const __m128i shuffle = isYUY2
		? _mm_set_epi8(15, 11, 7, 3, 13, 9, 5, 1, 14, 12, 10, 8, 6, 4, 2, 0)
		: _mm_set_epi8(14, 10, 6, 2, 12, 8, 4, 0, 15, 13, 11, 9, 7, 5, 3, 1);

	for (int y = 0; y < size.height; y++)
	{
		const BYTE* rowSrc = src + static_cast<size_t>(y) * srcStride;
		BYTE* pY = ydst + static_cast<size_t>(y) * ystride;
		BYTE* pU = udst + static_cast<size_t>(y) * ustride;
		BYTE* pV = vdst + static_cast<size_t>(y) * vstride;

		for (int x = 0; x < fullPixels; x += 32)
			VMX_Deinterleave422Block(shuffle, rowSrc + x * 2, pY + x, pU + (x >> 1), pV + (x >> 1));

		const int rem = width - fullPixels;
		if (rem > 0)
		{
			alignas(16) BYTE tailIn[64] = {};
			alignas(16) BYTE tY[32] = {}, tU[16] = {}, tV[16] = {};
			std::memcpy(tailIn, rowSrc + fullPixels * 2, static_cast<size_t>(rem) * 2);
			VMX_Deinterleave422Block(shuffle, tailIn, tY, tU, tV);
			int yAvail = ystride - fullPixels;
			if (yAvail > 32) yAvail = 32;
			if (yAvail > 0) std::memcpy(pY + fullPixels, tY, static_cast<size_t>(yAvail));
			int uAvail = ustride - (fullPixels >> 1);
			if (uAvail > 16) uAvail = 16;
			if (uAvail > 0) std::memcpy(pU + (fullPixels >> 1), tU, static_cast<size_t>(uAvail));
			int vAvail = vstride - (fullPixels >> 1);
			if (vAvail > 16) vAvail = 16;
			if (vAvail > 0) std::memcpy(pV + (fullPixels >> 1), tV, static_cast<size_t>(vAvail));
		}
	}
}

void VMX_YUY2ToPlanar(BYTE* src, int srcStride, BYTE* ydst, int ystride, BYTE* udst, int ustride, BYTE* vdst, int vstride, VMX_SIZE size)
{
	VMX_Deinterleave422(true, src, srcStride, ydst, ystride, udst, ustride, vdst, vstride, size);
}


void VMX_AToPlanar(BYTE* src, int srcStride, BYTE* adst, int astride, VMX_SIZE size) {
	for (int y = 0; y < size.height; y++) {
		memcpy(adst, src, size.width);
		src += srcStride;
		adst += astride;
	}
}

void VMX_A16ToPlanar(BYTE* src, int srcStride, BYTE* adst, int astride, VMX_SIZE size) {
	for (int y = 0; y < size.height; y++) {
		memcpy(adst, src, size.width * 2);
		src += srcStride;
		adst += astride;
	}
}

void VMX_UYVYToPlanar(BYTE* src, int srcStride, BYTE* ydst, int ystride, BYTE* udst, int ustride, BYTE* vdst, int vstride, VMX_SIZE size)
{
	VMX_Deinterleave422(false, src, srcStride, ydst, ystride, udst, ustride, vdst, vstride, size);
}


void VMX_P216ToPlanar(BYTE* srcY, int srcStrideY, BYTE* srcUV, int srcStrideUV, BYTE* ydst, int ystride, BYTE* udst, int ustride, BYTE* vdst, int vstride, VMX_SIZE size)
{
	//Y Plane (ydst is null when the Y plane is encoded straight from srcY)
	if (ydst) for (int y = 0; y < size.height; y++) {
		memcpy(ydst, srcY, size.width * 2);
		srcY += srcStrideY;
		ydst += ystride;
	}

	//UV Plane
	BYTE* alignedSrc;
	int alignedStride;
	VMX_CreateAlignedStrideBuffer(srcUV, srcStrideUV, size, &alignedSrc, &alignedStride, 32, 2);
	VMX_CopyToAlignedStrideBuffer(alignedSrc, alignedStride, srcUV, srcStrideUV, size, 2);

	BYTE* pSrc = alignedSrc;
	BYTE* pU = udst;
	BYTE* pV = vdst;

	__m128i uShuffle = _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 13, 12, 9, 8, 5, 4, 1, 0);
	__m128i vShuffle = _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 15, 14, 11, 10, 7, 6, 3, 2);

	for (int y = 0; y < size.height; y++)
	{
		for (int x = 0; x < (size.width * 2); x += 32)
		{
			__m128i uv1 = _mm_loadu_si128((__m128i*) & pSrc[x]); //uuvvuuvvuuvvuuvv
			__m128i uv2 = _mm_loadu_si128((__m128i*) & pSrc[x + 16]);

			__m128i u1 = _mm_shuffle_epi8(uv1, uShuffle);
			__m128i u2 = _mm_slli_si128(_mm_shuffle_epi8(uv2, uShuffle), 8);

			__m128i v1 = _mm_shuffle_epi8(uv1, vShuffle);
			__m128i v2 = _mm_slli_si128(_mm_shuffle_epi8(uv2, vShuffle), 8);

			__m128i u = _mm_or_si128(u1, u2);
			__m128i v = _mm_or_si128(v1, v2);

			_mm_storeu_si128((__m128i*) & pU[0], u);
			_mm_storeu_si128((__m128i*) & pV[0], v);

			pU += 16;
			pV += 16;
		}
		udst += ustride;
		vdst += vstride;
		pSrc += alignedStride;
		pU = udst;
		pV = vdst;
	}
	VMX_FreeAlignedStrideBuffer(alignedSrc, alignedStride, srcUV);
}


void VMX_PlanarToA(BYTE* asrc, int astride, BYTE* dst, int dstStride, VMX_SIZE size) {
	for (int y = 0; y < size.height; y++) {
		memcpy(dst, asrc, size.width);
		dst += dstStride;
		asrc += astride;
	}
}

void VMX_PlanarToA16(BYTE* asrc, int astride, BYTE* dst, int dstStride, VMX_SIZE size) {
	for (int y = 0; y < size.height; y++) {
		memcpy(dst, asrc, size.width * 2);
		dst += dstStride;
		asrc += astride;
	}
}

void VMX_PlanarToUYVY(BYTE* ysrc, int ystride, BYTE* usrc, int ustride, BYTE* vsrc, int vstride, BYTE* dst, int dstStride, VMX_SIZE size)
{
	BYTE* alignedDst;
	int alignedStride;
	VMX_CreateAlignedStrideBuffer(dst, dstStride, size, &alignedDst, &alignedStride, 64, 2);

	BYTE* pDst = alignedDst;
	BYTE* pY = ysrc;
	BYTE* pU = usrc;
	BYTE* pV = vsrc;

	for (int y = 0; y < size.height; y++)
	{
		for (int x = 0; x < (size.width * 2); x += 64)
		{
			__m128i y1 = _mm_loadu_si128((__m128i*) & pY[0]);
			pY += 16;
			__m128i y2 = _mm_loadu_si128((__m128i*) & pY[0]);
			pY += 16;

			__m128i u1 = _mm_loadu_si128((__m128i*) & pU[0]);
			__m128i v1 = _mm_loadu_si128((__m128i*) & pV[0]);
			pU += 16;
			pV += 16;

			__m128i uv1 = _mm_unpacklo_epi8(u1, v1);
			__m128i uv2 = _mm_unpackhi_epi8(u1, v1);

			__m128i y3 = _mm_unpacklo_epi8(uv1, y1);
			__m128i y4 = _mm_unpackhi_epi8(uv1, y1);
			__m128i y5 = _mm_unpacklo_epi8(uv2, y2);
			__m128i y6 = _mm_unpackhi_epi8(uv2, y2);

			_mm_storeu_si128((__m128i*) & pDst[x], y3);
			_mm_storeu_si128((__m128i*) & pDst[x + 16], y4);
			_mm_storeu_si128((__m128i*) & pDst[x + 32], y5);
			_mm_storeu_si128((__m128i*) & pDst[x + 48], y6);
		}
		ysrc += ystride;
		usrc += ustride;
		vsrc += vstride;
		pY = ysrc;
		pU = usrc;
		pV = vsrc;
		pDst += alignedStride;
	}
	VMX_CopyFromAlignedStrideBufferAndFree(alignedDst, alignedStride, dst, dstStride, size, 2);
}


void VMX_PlanarToP216(BYTE* ysrc, int ystride, BYTE* usrc, int ustride, BYTE* vsrc, int vstride, BYTE* dstY, int dstStrideY, BYTE* dstUV, int dstStrideUV, VMX_SIZE size)
{
	//Y Plane (ysrc is null when the Y plane was decoded straight into dstY)
	if (ysrc) for (int y = 0; y < size.height; y++) {
		memcpy(dstY, ysrc, size.width * 2);
		ysrc += ystride;
		dstY += dstStrideY;
	}

	//UV Plane
	BYTE* alignedDst;
	int alignedStride;
	VMX_CreateAlignedStrideBuffer(dstUV, dstStrideUV, size, &alignedDst, &alignedStride, 32, 2);

	BYTE* pDst = alignedDst;
	BYTE* pU = usrc;
	BYTE* pV = vsrc;

	for (int y = 0; y < size.height; y++)
	{
		for (int x = 0; x < (size.width * 2); x += 32)
		{
			__m128i u = _mm_loadu_si128((__m128i*) & pU[0]);
			__m128i v = _mm_loadu_si128((__m128i*) & pV[0]);

			__m128i uv1 = _mm_unpacklo_epi16(u, v);
			__m128i uv2 = _mm_unpackhi_epi16(u, v);

			_mm_storeu_si128((__m128i*) & pDst[x], uv1);
			_mm_storeu_si128((__m128i*) & pDst[x + 16], uv2);
			pU += 16;
			pV += 16;
		}
		usrc += ustride;
		vsrc += vstride;
		pDst += alignedStride;
		pU = usrc;
		pV = vsrc;
	}
	VMX_CopyFromAlignedStrideBufferAndFree(alignedDst, alignedStride, dstUV, dstStrideUV, size, 2);
}

void VMX_NV12ToPlanar(BYTE* srcY, int srcStrideY, BYTE* srcUV, int srcStrideUV, BYTE* ydst, int ystride, BYTE* udst, int ustride, BYTE* vdst, int vstride, VMX_SIZE size)
{
	//Y Plane (ydst is null when the Y plane is encoded straight from srcY)
	if (ydst) for (int y = 0; y < size.height; y++) {
		memcpy(ydst, srcY, size.width);
		srcY += srcStrideY;
		ydst += ystride;
	}

	BYTE* alignedSrc;
	int alignedStride;
	VMX_SIZE uvSize = { size.width, size.height >> 1 };
	VMX_CreateAlignedStrideBuffer(srcUV, srcStrideUV, uvSize, &alignedSrc, &alignedStride, 16, 1);
	VMX_CopyToAlignedStrideBuffer(alignedSrc, alignedStride, srcUV, srcStrideUV, uvSize, 1);

	BYTE* pU = udst;
	BYTE* pV = vdst;

	BYTE* pSrc = alignedSrc;

	//UV Plane
	int height = uvSize.height;
	int width = uvSize.width;
	for (int y = 0; y < height; y++) {
		for (int x = 0; x < width; x += 16) {
			__m128i uv = _mm_loadu_si128((__m128i*) & pSrc[x]); //uvuvuvuvuvuvuvuv
			uv = _mm_shuffle_epi8(uv, _mm_set_epi8(15, 13, 11, 9, 7, 5, 3, 1, 14, 12, 10, 8, 6, 4, 2, 0)); //uuuuuuuuvvvvvvvv
			_mm_storel_epi64((__m128i*) & pU[0], uv);
			_mm_storel_epi64((__m128i*) & pU[ustride], uv);
			uv = _mm_srli_si128(uv, 8);
			_mm_storel_epi64((__m128i*) & pV[0], uv);
			_mm_storel_epi64((__m128i*) & pV[vstride], uv);
			pU += 8;
			pV += 8;
		}
		pSrc += alignedStride;
		udst += ustride;
		udst += ustride;
		vdst += vstride;
		vdst += vstride;
		pU = udst;
		pV = vdst;
	}

	VMX_FreeAlignedStrideBuffer(alignedSrc, alignedStride, srcUV);
}


void VMX_YV12ToPlanar(BYTE* srcY, int srcStrideY, BYTE* srcU, int srcStrideU, BYTE* srcV, int srcStrideV, BYTE* ydst, int ystride, BYTE* udst, int ustride, BYTE* vdst, int vstride, VMX_SIZE size)
{
	BYTE* pY = ydst;
	BYTE* pU = udst;
	BYTE* pV = vdst;

	//Y Plane (ydst is null when the Y plane is encoded straight from srcY)
	if (ydst) for (int y = 0; y < size.height; y++) {
		memcpy(pY, srcY, size.width);
		srcY += srcStrideY;
		pY += ystride;
	}

	int height = size.height >> 1;
	int width = size.width >> 1;

	//V Plane
	for (int y = 0; y < height; y++) {
		memcpy(pV, srcV, width);
		pV += vstride;
		memcpy(pV, srcV, width);
		pV += vstride;
		srcV += srcStrideV;
	}

	//U Plane
	for (int y = 0; y < height; y++) {
		memcpy(pU, srcU, width);
		pU += ustride;
		memcpy(pU, srcU, width);
		pU += ustride;
		srcU += srcStrideU;
	}
}

void VMX_PlanarToYUY2(BYTE* ysrc, int ystride, BYTE* usrc, int ustride, BYTE* vsrc, int vstride, BYTE* dst, int dstStride, VMX_SIZE size)
{
	BYTE* alignedDst;
	int alignedStride;
	VMX_CreateAlignedStrideBuffer(dst, dstStride, size, &alignedDst, &alignedStride, 64, 2);

	BYTE* pDst = alignedDst;
	BYTE* pY = ysrc;
	BYTE* pU = usrc;
	BYTE* pV = vsrc;

	for (int y = 0; y < size.height; y++)
	{
		for (int x = 0; x < (size.width * 2); x += 64)
		{
			__m128i y1 = _mm_loadu_si128((__m128i*) & pY[0]);
			pY += 16;
			__m128i y2 = _mm_loadu_si128((__m128i*) & pY[0]);
			pY += 16;

			__m128i u1 = _mm_loadu_si128((__m128i*) & pU[0]);
			__m128i v1 = _mm_loadu_si128((__m128i*) & pV[0]);
			pU += 16;
			pV += 16;

			__m128i uv1 = _mm_unpacklo_epi8(u1, v1);
			__m128i uv2 = _mm_unpackhi_epi8(u1, v1);

			__m128i y3 = _mm_unpacklo_epi8(y1, uv1);
			__m128i y4 = _mm_unpackhi_epi8(y1, uv1);
			__m128i y5 = _mm_unpacklo_epi8(y2, uv2);
			__m128i y6 = _mm_unpackhi_epi8(y2, uv2);

			_mm_storeu_si128((__m128i*) & pDst[x], y3);
			_mm_storeu_si128((__m128i*) & pDst[x + 16], y4);
			_mm_storeu_si128((__m128i*) & pDst[x + 32], y5);
			_mm_storeu_si128((__m128i*) & pDst[x + 48], y6);
		}
		ysrc += ystride;
		usrc += ustride;
		vsrc += vstride;
		pY = ysrc;
		pU = usrc;
		pV = vsrc;
		pDst += alignedStride;
	}
	VMX_CopyFromAlignedStrideBufferAndFree(alignedDst, alignedStride, dst, dstStride, size, 2);
}

inline void GetIntFrom2MagSignMinus1V_128(__m128i* input)
{
	__m128i one = _mm_set1_epi16(1);
	*input = _mm_sub_epi16(*input, one);
	__m128i mask = _mm_and_si128(*input, one);
	__m128i x = _mm_adds_epi16(*input, mask);
	__m128i a = _mm_srli_epi16(x, 1);
	__m128i b = _mm_mullo_epi16(x, mask);
	*input = _mm_subs_epi16(a, b);
}

//===========================
//Native NEON inverse DCT
//===========================
// Bit-exact port of the SSE2 AP-922 IDCT used on x86 (VMX_ZIG_INVQUANTIZE_IDCT_8X8_128 in
// vmxcodec_x86.cpp). Every step keeps the x86 arithmetic: 16-bit wrapping dequantize, 32-bit
// wrapping row sums, saturating 16-bit column pass, and mulhi via vqdmulh where the constant is
// even (exact, as the doubled product of an even constant can never saturate).

// Byte indices for the inverse zigzag. Rows 0..7 pick from src[0..31], rows 8..15 from src[32..63];
// 255 leaves the byte to the other half (vqtbl4 writes 0, vqtbx4 keeps it).
alignas(16) static const uint8_t kInvZigZag[16][16] = {
	{ 0, 1, 2, 3, 10, 11, 12, 13, 28, 29, 30, 31, 54, 55, 56, 57 },
	{ 4, 5, 8, 9, 14, 15, 26, 27, 32, 33, 52, 53, 58, 59, 255, 255 },
	{ 6, 7, 16, 17, 24, 25, 34, 35, 50, 51, 60, 61, 255, 255, 255, 255 },
	{ 18, 19, 22, 23, 36, 37, 48, 49, 62, 63, 255, 255, 255, 255, 255, 255 },
	{ 20, 21, 38, 39, 46, 47, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255 },
	{ 40, 41, 44, 45, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255 },
	{ 42, 43, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255 },
	{ 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255 },
	{ 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255 },
	{ 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 20, 21 },
	{ 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 18, 19, 22, 23 },
	{ 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 16, 17, 24, 25, 42, 43 },
	{ 255, 255, 255, 255, 255, 255, 0, 1, 14, 15, 26, 27, 40, 41, 44, 45 },
	{ 255, 255, 255, 255, 2, 3, 12, 13, 28, 29, 38, 39, 46, 47, 56, 57 },
	{ 255, 255, 4, 5, 10, 11, 30, 31, 36, 37, 48, 49, 54, 55, 58, 59 },
	{ 6, 7, 8, 9, 32, 33, 34, 35, 50, 51, 52, 53, 60, 61, 62, 63 },
};

// mulhi_epi16 for an odd constant: the high halves of the full 32-bit products.
static inline int16x8_t VMX_IdctMulHi(int16x8_t a, int16x8_t c)
{
	int32x4_t lo = vmull_s16(vget_low_s16(a), vget_low_s16(c));
	int32x4_t hi = vmull_high_s16(a, c);
	return vuzp2q_s16(vreinterpretq_s16_s32(lo), vreinterpretq_s16_s32(hi));
}

// One row of the row pass. The SSE code pairs (x0,x2), (x4,x6), (x1,x3), (x5,x7) with
// _mm_madd_epi16 against T[0..7], T[8..15], T[16..23], T[24..31]; vld2 splits each block of
// 8 constants into the multipliers of the first and second element of the pair.
template <int Shift>
static inline int16x8_t VMX_IdctRow(int16x8_t x, const short* T, int32x4_t rnd)
{
	int16x4x2_t t0 = vld2_s16(T);
	int16x4x2_t t8 = vld2_s16(T + 8);
	int16x4x2_t t16 = vld2_s16(T + 16);
	int16x4x2_t t24 = vld2_s16(T + 24);
	int32x4_t e = vmlal_laneq_s16(rnd, t0.val[0], x, 0);
	e = vmlal_laneq_s16(e, t0.val[1], x, 2);
	e = vmlal_laneq_s16(e, t8.val[0], x, 4);
	e = vmlal_laneq_s16(e, t8.val[1], x, 6);
	int32x4_t o = vmull_laneq_s16(t16.val[0], x, 1);
	o = vmlal_laneq_s16(o, t16.val[1], x, 3);
	o = vmlal_laneq_s16(o, t24.val[0], x, 5);
	o = vmlal_laneq_s16(o, t24.val[1], x, 7);
	int16x4_t lo = vqshrn_n_s32(vaddq_s32(e, o), Shift);
	int16x4_t hi = vrev64_s16(vqshrn_n_s32(vsubq_s32(e, o), Shift));
	return vcombine_s16(lo, hi);
}

// Inverse zigzag, dequantize, row pass and column pass. out[] holds the 8 output rows after the
// addVal offset, before the final clamp.
template <int DequantShift, int ShiftRow, int ShiftCol>
static inline void VMX_IDCT_8X8_NEON(const short* src, const unsigned short* matrix, short addVal,
	short rndRow, short rndCol, short rndCorr, int16x8_t* out)
{
	const int8_t* s8 = (const int8_t*)src;
	int8x16x4_t lo = { { vld1q_s8(s8), vld1q_s8(s8 + 16), vld1q_s8(s8 + 32), vld1q_s8(s8 + 48) } };
	int8x16x4_t hi = { { vld1q_s8(s8 + 64), vld1q_s8(s8 + 80), vld1q_s8(s8 + 96), vld1q_s8(s8 + 112) } };
	int16x8_t a[8];
	a[0] = vreinterpretq_s16_s8(vqtbl4q_s8(lo, vld1q_u8(kInvZigZag[0])));
	for (int r = 1; r < 7; r++)
		a[r] = vreinterpretq_s16_s8(vqtbx4q_s8(vqtbl4q_s8(lo, vld1q_u8(kInvZigZag[r])), hi, vld1q_u8(kInvZigZag[r + 8])));
	a[7] = vreinterpretq_s16_s8(vqtbl4q_s8(hi, vld1q_u8(kInvZigZag[15])));

	const int16_t* m = (const int16_t*)matrix;
	for (int r = 0; r < 8; r++)
		a[r] = vshrq_n_s16(vmulq_s16(a[r], vld1q_s16(m + 8 * r)), DequantShift);

	// Row pass. The rounding term sits in the low half of each 32-bit lane of round_inv_row.
	const int32x4_t rnd = vdupq_n_s32(rndRow);
	int16x8_t row0 = VMX_IdctRow<ShiftRow>(a[0], tab_i_04_128, rnd);
	int16x8_t row2 = VMX_IdctRow<ShiftRow>(a[2], tab_i_26_128, rnd);
	int16x8_t row4 = VMX_IdctRow<ShiftRow>(a[4], tab_i_04_128, rnd);
	int16x8_t row6 = VMX_IdctRow<ShiftRow>(a[6], tab_i_26_128, rnd);
	int16x8_t row3 = VMX_IdctRow<ShiftRow>(a[3], tab_i_35_128, rnd);
	int16x8_t row1 = VMX_IdctRow<ShiftRow>(a[1], tab_i_17_128, rnd);
	int16x8_t row5 = VMX_IdctRow<ShiftRow>(a[5], tab_i_35_128, rnd);
	int16x8_t row7 = VMX_IdctRow<ShiftRow>(a[7], tab_i_17_128, rnd);

	// Column pass, in the same order of operations as the SSE code.
	const int16x8_t one = vdupq_n_s16(1);
	const int16x8_t cos4 = vdupq_n_s16(-19195);
	int16x8_t t3r5 = vqaddq_s16(vqaddq_s16(vqdmulhq_n_s16(row5, -21746 / 2), row5), row3); // mh(r5)+r5+r3
	int16x8_t t3r3 = vqaddq_s16(vqdmulhq_n_s16(row3, -21746 / 2), row3);                    // mh(r3)+r3
	int16x8_t d53 = vqsubq_s16(row5, t3r3);
	int16x8_t t1r7 = vqaddq_s16(vqdmulhq_n_s16(row7, 13036 / 2), row1);                     // mh(r7)+r1
	int16x8_t t1r1 = vqsubq_s16(vqdmulhq_n_s16(row1, 13036 / 2), row7);                     // mh(r1)-r7
	int16x8_t t2r6 = vqaddq_s16(vqdmulhq_n_s16(row6, 27146 / 2), row2);                     // mh(r6)+r2
	int16x8_t t2r2 = vqsubq_s16(vqdmulhq_n_s16(row2, 27146 / 2), row6);                     // mh(r2)-r6

	int16x8_t temp7 = vqaddq_s16(vqaddq_s16(t3r5, t1r7), one);
	int16x8_t b4 = vqsubq_s16(t1r7, t3r5);
	int16x8_t b5 = vqaddq_s16(vqsubq_s16(t1r1, d53), one);
	int16x8_t temp3 = vqaddq_s16(t1r1, d53);
	int16x8_t s45 = vqaddq_s16(b4, b5);
	int16x8_t d45 = vqsubq_s16(b4, b5);
	int16x8_t c4 = vorrq_s16(vqaddq_s16(s45, VMX_IdctMulHi(cos4, s45)), one);
	int16x8_t c0 = vorrq_s16(vqaddq_s16(VMX_IdctMulHi(cos4, d45), d45), one);

	int16x8_t s04 = vqaddq_s16(row4, row0);
	int16x8_t d04 = vqsubq_s16(row0, row4);
	int16x8_t e5 = vqaddq_s16(vqaddq_s16(s04, t2r6), vdupq_n_s16(rndCol));
	int16x8_t e2 = vqaddq_s16(vqsubq_s16(s04, t2r6), vdupq_n_s16(rndCorr));
	int16x8_t e6 = vqaddq_s16(vqaddq_s16(d04, t2r2), vdupq_n_s16(rndCol));
	int16x8_t e1 = vqaddq_s16(vqsubq_s16(d04, t2r2), vdupq_n_s16(rndCorr));

	const int16x8_t vadd = vdupq_n_s16(addVal);
	out[0] = vqaddq_s16(vshrq_n_s16(vqaddq_s16(temp7, e5), ShiftCol), vadd);
	out[1] = vqaddq_s16(vshrq_n_s16(vqaddq_s16(e6, c4), ShiftCol), vadd);
	out[2] = vqaddq_s16(vshrq_n_s16(vqaddq_s16(e1, c0), ShiftCol), vadd);
	out[3] = vqaddq_s16(vshrq_n_s16(vqaddq_s16(temp3, e2), ShiftCol), vadd);
	out[4] = vqaddq_s16(vshrq_n_s16(vqsubq_s16(e2, temp3), ShiftCol), vadd);
	out[5] = vqaddq_s16(vshrq_n_s16(vqsubq_s16(e1, c0), ShiftCol), vadd);
	out[6] = vqaddq_s16(vshrq_n_s16(vqsubq_s16(e6, c4), ShiftCol), vadd);
	out[7] = vqaddq_s16(vshrq_n_s16(vqsubq_s16(e5, temp7), ShiftCol), vadd);
}

void VMX_ZIG_INVQUANTIZE_IDCT_8X8_128(short* src, unsigned short* matrix, BYTE* dst, int stride, short addVal) {
	int16x8_t o[8];
	VMX_IDCT_8X8_NEON<4, SHIFT_INV_ROW, SHIFT_INV_COL>(src, matrix, addVal, IRND_INV_ROW, IRND_INV_COL, IRND_INV_CORR, o);
	for (int r = 0; r < 8; r++)
		vst1_u8(dst + r * stride, vqmovun_s16(o[r]));
}

void VMX_ZIG_INVQUANTIZE_IDCT_8X8_128_16(short* src, unsigned short* matrix, BYTE* dst, int stride, short addVal) {
	int16x8_t o[8];
	VMX_IDCT_8X8_NEON<2, SHIFT_INV_ROW10, SHIFT_INV_COL10>(src, matrix, addVal, IRND_INV_ROW10, IRND_INV_COL10, IRND_INV_CORR10, o);
	const int16x8_t mmax = vdupq_n_s16(1023);
	const int16x8_t mmin = vdupq_n_s16(0);
	for (int r = 0; r < 8; r++)
		vst1q_s16((int16_t*)(dst + r * stride), vshlq_n_s16(vmaxq_s16(vminq_s16(o[r], mmax), mmin), 6));
}


void VMX_BROADCAST_DC_8X8_128(short src, BYTE* dst, int stride, short addVal)
{
	src += 4;
	src >>= 3;
	src += addVal;

	__m128i b = _mm_set1_epi16(src);
	__m128i a = _mm_packus_epi16(b, b);

	_mm_storel_epi64((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storel_epi64((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storel_epi64((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storel_epi64((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storel_epi64((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storel_epi64((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storel_epi64((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storel_epi64((__m128i*) & dst[0], a);
	dst += stride;
}

void VMX_BROADCAST_DC_8X8_128_16(short src, BYTE* dst, int stride, short addVal)
{
	src >>= 1;
	src += addVal;
	__m128i a = _mm_set1_epi16(src);

	__m128i mmax = _mm_set1_epi16(1023);
	__m128i mmin = _mm_setzero_si128();
	a = _mm_min_epi16(a, mmax);
	a = _mm_max_epi16(a, mmin);
	a = _mm_slli_epi16(a, 6);

	_mm_storeu_si128((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storeu_si128((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storeu_si128((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storeu_si128((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storeu_si128((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storeu_si128((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storeu_si128((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storeu_si128((__m128i*) & dst[0], a);
	dst += stride;
}

static inline __m128i VMX_ConvertRGBVecY(__m128i m1, __m128i m2, __m128i mulVec) {
	__m128i signBit = _mm_set1_epi8(-128);
	m1 = _mm_xor_si128(m1, signBit);
	m2 = _mm_xor_si128(m2, signBit);
	m1 = _mm_maddubs_epi16(mulVec, m1);
	m2 = _mm_maddubs_epi16(mulVec, m2);
	m1 = _mm_hadd_epi16(m1, m2);
	//32384 includes 8-bit rounding, the Y offset, and the 128*220 centering correction.
	m1 = _mm_add_epi16(m1, _mm_set1_epi16(32384));
	return _mm_srli_epi16(m1, 8);
}

static inline __m128i VMX_ConvertRGBVecUV(__m128i m1, __m128i m2, __m128i mulVec) {
	m1 = _mm_maddubs_epi16(m1, mulVec);
	m2 = _mm_maddubs_epi16(m2, mulVec);
	m1 = _mm_hadd_epi16(m1, m2);
	m1 = _mm_add_epi16(m1, _mm_set1_epi16(128));
	return _mm_srai_epi16(m1, 8);
}

// Native NEON BGRA -> planar 4:2:2 + A, bit-exact with VMX_ConvertBGRABlock in vmxcodec_x86.cpp.
// vld4 splits B, G, R and A. Each 16-bit step keeps the SSE semantics: _mm_mullo_epi16 wraps
// (vmulq), _mm_adds_epi16/_epu16 saturate (vqaddq), _mm_hadd_epi16 is vpaddq, and the Y green
// term is the 32-bit product saturated to 0..65535 as _mm_packus_epi32 does (vqmovun_s32).
static inline uint16x8_t VMX_ConvertY8(uint16x8_t r, uint16x8_t g, uint16x8_t b, uint16x8_t cR, int16x8_t cG, uint16x8_t cB)
{
	int16x8_t gs = vreinterpretq_s16_u16(g);
	uint16x8_t tg = vqmovun_high_s32(vqmovun_s32(vmull_s16(vget_low_s16(gs), vget_low_s16(cG))), vmull_high_s16(gs, cG));
	uint16x8_t y = vqaddq_u16(vmulq_u16(r, cR), tg);
	y = vqaddq_u16(y, vmulq_u16(b, cB));
	y = vqaddq_u16(y, vdupq_n_u16(128));
	y = vshrq_n_u16(y, 8);
	return vqaddq_u16(y, vdupq_n_u16(16));
}

static inline int16x8_t VMX_ConvertUV8(int16x8_t r, int16x8_t g, int16x8_t b, int16x8_t cR, int16x8_t cG, int16x8_t cB)
{
	int16x8_t c = vqaddq_s16(vmulq_s16(r, cR), vmulq_s16(g, cG));
	c = vqaddq_s16(c, vmulq_s16(b, cB));
	c = vqaddq_s16(c, vdupq_n_s16(128));
	c = vshrq_n_s16(c, 8);
	return vqaddq_s16(c, vdupq_n_s16(128));
}

// The table as vectors, built once per call: the converters write through BYTE pointers,
// which may alias the table, so passing ShortRGB values would reload it every block.
struct VMX_RgbToYuvConst
{
	uint16x8_t yR, yB;
	int16x8_t yG, uR, uG, uB, vR, vG, vB;
	explicit VMX_RgbToYuvConst(const ShortRGB* t)
		: yR(vdupq_n_u16(static_cast<uint16_t>(t[0].R))), yB(vdupq_n_u16(static_cast<uint16_t>(t[0].B))), yG(vdupq_n_s16(t[0].G)),
		  uR(vdupq_n_s16(t[1].R)), uG(vdupq_n_s16(t[1].G)), uB(vdupq_n_s16(t[1].B)),
		  vR(vdupq_n_s16(t[2].R)), vG(vdupq_n_s16(t[2].G)), vB(vdupq_n_s16(t[2].B)) {}
};

//Converts a line of 16 pixels into the planar outputs in the following layout: YYYYYYYYYYYYYYYY,UUUUUUUU,VVVVVVVV,AAAAAAAAAAAAAAAA
static inline void VMX_ConvertBGRABlock(const BYTE* mInput, BYTE* pY, BYTE* pU, BYTE* pV, BYTE* pA, const VMX_RgbToYuvConst& k)
{
	const uint8x16x4_t px = vld4q_u8(mInput);
	const uint16x8_t b1 = vmovl_u8(vget_low_u8(px.val[0])), b2 = vmovl_high_u8(px.val[0]);
	const uint16x8_t g1 = vmovl_u8(vget_low_u8(px.val[1])), g2 = vmovl_high_u8(px.val[1]);
	const uint16x8_t r1 = vmovl_u8(vget_low_u8(px.val[2])), r2 = vmovl_high_u8(px.val[2]);

	const uint16x8_t y1 = VMX_ConvertY8(r1, g1, b1, k.yR, k.yG, k.yB);
	const uint16x8_t y2 = VMX_ConvertY8(r2, g2, b2, k.yR, k.yG, k.yB);

	const int16x8_t sr1 = vreinterpretq_s16_u16(r1), sg1 = vreinterpretq_s16_u16(g1), sb1 = vreinterpretq_s16_u16(b1);
	const int16x8_t sr2 = vreinterpretq_s16_u16(r2), sg2 = vreinterpretq_s16_u16(g2), sb2 = vreinterpretq_s16_u16(b2);
	int16x8_t u = vpaddq_s16(VMX_ConvertUV8(sr1, sg1, sb1, k.uR, k.uG, k.uB), VMX_ConvertUV8(sr2, sg2, sb2, k.uR, k.uG, k.uB));
	int16x8_t v = vpaddq_s16(VMX_ConvertUV8(sr1, sg1, sb1, k.vR, k.vG, k.vB), VMX_ConvertUV8(sr2, sg2, sb2, k.vR, k.vG, k.vB));
	u = vshrq_n_s16(u, 1);
	v = vshrq_n_s16(v, 1);

	vst1q_u8(pY, vqmovun_high_s16(vqmovun_s16(vreinterpretq_s16_u16(y1)), vreinterpretq_s16_u16(y2)));
	vst1_u8(pU, vqmovun_s16(u));
	vst1_u8(pV, vqmovun_s16(v));
	vst1q_u8(pA, px.val[3]);
}

//Converts a line of 16 pixels into UYVY output
static inline int VMX_ConvertBGRXBlockUYVYConditional(__m128i* mInput, __m128i* mInputPrev, BYTE* pDst, const ByteBGRXVec cY, const ByteBGRXVec cU, const ByteBGRXVec cV)
{
	//Input = BGRA,BGRA,BGRA,BGRA x 4
	__m128i m1 = _mm_loadu_si128(mInput);
	mInput++;
	__m128i m2 = _mm_loadu_si128(mInput);
	mInput++;
	__m128i m3 = _mm_loadu_si128(mInput);
	mInput++;
	__m128i m4 = _mm_loadu_si128(mInput);

	__m128i m1p = _mm_loadu_si128(mInputPrev);
	mInputPrev++;
	__m128i m2p = _mm_loadu_si128(mInputPrev);
	mInputPrev++;
	__m128i m3p = _mm_loadu_si128(mInputPrev);
	mInputPrev++;
	__m128i m4p = _mm_loadu_si128(mInputPrev);

	__m128i cmp1 = _mm_xor_si128(m1, m1p);
	__m128i cmp2 = _mm_xor_si128(m2, m2p);
	__m128i cmp3 = _mm_xor_si128(m3, m3p);
	__m128i cmp4 = _mm_xor_si128(m4, m4p);
	cmp1 = _mm_or_si128(cmp1, cmp2);
	cmp2 = _mm_or_si128(cmp3, cmp4);
	cmp1 = _mm_or_si128(cmp1, cmp2);
	int c1 = _mm_testz_si128(cmp1, cmp1); //1 if equal
	if (c1) return 0;

	__m128i y1 = VMX_ConvertRGBVecY(m1, m2, *((__m128i*) & cY));
	__m128i u1 = VMX_ConvertRGBVecUV(m1, m2, *((__m128i*) & cU));
	__m128i v1 = VMX_ConvertRGBVecUV(m1, m2, *((__m128i*) & cV));

	__m128i y2 = VMX_ConvertRGBVecY(m3, m4, *((__m128i*) & cY));
	__m128i u2 = VMX_ConvertRGBVecUV(m3, m4, *((__m128i*) & cU));
	__m128i v2 = VMX_ConvertRGBVecUV(m3, m4, *((__m128i*) & cV));

	u1 = _mm_hadd_epi16(u1, u2);
	u1 = _mm_srai_epi16(u1, 1);
	u1 = _mm_add_epi16(u1, _mm_set1_epi16(128));

	v1 = _mm_hadd_epi16(v1, v2);
	v1 = _mm_srai_epi16(v1, 1);
	v1 = _mm_add_epi16(v1, _mm_set1_epi16(128));

	__m128i uv1 = _mm_unpacklo_epi16(u1, v1);
	__m128i uv2 = _mm_unpackhi_epi16(u1, v1);

	y1 = _mm_slli_si128(y1, 1);
	y2 = _mm_slli_si128(y2, 1);
	y1 = _mm_or_si128(y1, uv1);
	y2 = _mm_or_si128(y2, uv2);

	_mm_storeu_si128((__m128i*) & pDst[0], y1);
	_mm_storeu_si128((__m128i*) & pDst[16], y2);

	return 1;
}

//Converts a line of 16 pixels into UYVY output
static inline void VMX_ConvertBGRXBlockUYVY(__m128i* mInput, BYTE* pDst, const ByteBGRXVec cY, const ByteBGRXVec cU, const ByteBGRXVec cV)
{
	//Input = BGRA,BGRA,BGRA,BGRA x 4
	__m128i m1 = _mm_loadu_si128(mInput);
	mInput++;
	__m128i m2 = _mm_loadu_si128(mInput);
	mInput++;
	__m128i m3 = _mm_loadu_si128(mInput);
	mInput++;
	__m128i m4 = _mm_loadu_si128(mInput);

	__m128i y1 = VMX_ConvertRGBVecY(m1, m2, *((__m128i*) & cY));
	__m128i u1 = VMX_ConvertRGBVecUV(m1, m2, *((__m128i*) & cU));
	__m128i v1 = VMX_ConvertRGBVecUV(m1, m2, *((__m128i*) & cV));

	__m128i y2 = VMX_ConvertRGBVecY(m3, m4, *((__m128i*) & cY));
	__m128i u2 = VMX_ConvertRGBVecUV(m3, m4, *((__m128i*) & cU));
	__m128i v2 = VMX_ConvertRGBVecUV(m3, m4, *((__m128i*) & cV));

	u1 = _mm_hadd_epi16(u1, u2);
	u1 = _mm_srai_epi16(u1, 1);
	u1 = _mm_add_epi16(u1, _mm_set1_epi16(128));

	v1 = _mm_hadd_epi16(v1, v2);
	v1 = _mm_srai_epi16(v1, 1);
	v1 = _mm_add_epi16(v1, _mm_set1_epi16(128));

	__m128i uv1 = _mm_unpacklo_epi16(u1, v1);
	__m128i uv2 = _mm_unpackhi_epi16(u1, v1);

	y1 = _mm_slli_si128(y1, 1);
	y2 = _mm_slli_si128(y2, 1);
	y1 = _mm_or_si128(y1, uv1);
	y2 = _mm_or_si128(y2, uv2);

	_mm_storeu_si128((__m128i*) & pDst[0], y1);
	_mm_storeu_si128((__m128i*) & pDst[16], y2);
}
int VMX_BGRXToUYVYConditionalInternal(BYTE* pSrc, BYTE* pSrcPrev, int srcStride, BYTE* pDst, int iStride, VMX_SIZE sz, const ByteBGRXVec* colorTables)
{
	__m128i* mInput = (__m128i*)pSrc;
	__m128i* mInputPrev = (__m128i*)pSrcPrev;

	int width = sz.width;
	int height = sz.height;
	int changed = 0;

	__m128i srcScratch[4]{};
	__m128i prevScratch[4]{};
	BYTE dstScratch[32]{};
	int truncWidth = (width & ~15);
	int tailWidth = width - truncWidth;

	BYTE* pDstUYVY = pDst;
	for (int y = 0; y < height; y++)
	{
		for (int x = 0; x < truncWidth; x += 16)
		{
			changed += VMX_ConvertBGRXBlockUYVYConditional(mInput, mInputPrev, pDstUYVY, colorTables[0], colorTables[1], colorTables[2]);
			mInput += 4;
			mInputPrev += 4;
			pDstUYVY += 32;
		}
		if (tailWidth) {
			memcpy(srcScratch, mInput, tailWidth << 2);
			memcpy(prevScratch, mInputPrev, tailWidth << 2);
			int tailChanged = VMX_ConvertBGRXBlockUYVYConditional(srcScratch, prevScratch, dstScratch, colorTables[0], colorTables[1], colorTables[2]);
			if (tailChanged) {
				memcpy(pDstUYVY, dstScratch, tailWidth << 1);
				changed += tailChanged;
			}
		}
		pSrc += srcStride;
		pSrcPrev += srcStride;
		mInput = (__m128i*)pSrc;
		mInputPrev = (__m128i*)pSrcPrev;

		pDst += iStride;
		pDstUYVY = pDst;
	}
	if (changed) return 1;
	return 0;
}
void VMX_BGRXToUYVYInternal(BYTE* pSrc, int srcStride, BYTE* pDst, int iStride, VMX_SIZE sz, const ByteBGRXVec* colorTables)
{
	__m128i* mInput = (__m128i*)pSrc;
	int width = sz.width;
	int height = sz.height;

	__m128i srcScratch[4]{};
	BYTE dstScratch[32]{};
	int truncWidth = (width & ~15);
	int tailWidth = width - truncWidth;

	BYTE* pDstUYVY = pDst;
	for (int y = 0; y < height; y++)
	{
		for (int x = 0; x < truncWidth; x += 16)
		{
			VMX_ConvertBGRXBlockUYVY(mInput, pDstUYVY, colorTables[0], colorTables[1], colorTables[2]);
			mInput += 4;
			pDstUYVY += 32;
		}
		if (tailWidth) {
			memcpy(srcScratch, mInput, tailWidth << 2);
			VMX_ConvertBGRXBlockUYVY(srcScratch, dstScratch, colorTables[0], colorTables[1], colorTables[2]);
			memcpy(pDstUYVY, dstScratch, tailWidth << 1);
		}
		pSrc += srcStride;
		mInput = (__m128i*)pSrc;

		pDst += iStride;
		pDstUYVY = pDst;
	}
}

void VMX_BGRAToYUV4224(BYTE* pSrc, int srcStride, BYTE* pDstY, int iStrideY, BYTE* pDstU, int iStrideU, BYTE* pDstV, int iStrideV, BYTE* pDstA, int iStrideA, VMX_SIZE sz, const ShortRGB* colorTables)
{
	// Same row-tail handling as the x86 128-bit path: full 16-pixel blocks are
	// converted in place, and the last partial block is converted from a
	// zero-padded copy and written only up to each destination stride. Writing
	// a whole block there would cross into the next row, which belongs to a
	// slice that another thread may be converting at the same time.
	const int width = sz.width;
	const int height = sz.height;
	const int fullPixels = width & ~15;
	const int rem = width - fullPixels;
	const VMX_RgbToYuvConst k(colorTables);

	for (int y = 0; y < height; y++)
	{
		BYTE* s = pSrc + static_cast<size_t>(y) * srcStride;
		BYTE* pY = pDstY + static_cast<size_t>(y) * iStrideY;
		BYTE* pU = pDstU + static_cast<size_t>(y) * iStrideU;
		BYTE* pV = pDstV + static_cast<size_t>(y) * iStrideV;
		// BGRX encode passes pDstA == nullptr (no alpha plane). The block converter always
		// stores 16 alpha bytes, so send them to a scratch block instead.
		BYTE* pA = pDstA ? pDstA + static_cast<size_t>(y) * iStrideA : nullptr;
		alignas(16) BYTE dummyA[16] = {};

		for (int x = 0; x < fullPixels; x += 16)
			VMX_ConvertBGRABlock(s + x * 4, pY + x, pU + (x >> 1), pV + (x >> 1), pA ? pA + x : dummyA, k);

		if (rem > 0)
		{
			alignas(16) BYTE tailIn[64] = {};
			std::memcpy(tailIn, s + fullPixels * 4, static_cast<size_t>(rem) * 4);
			alignas(16) BYTE tY[16] = {}, tU[16] = {}, tV[16] = {}, tA[16] = {};
			VMX_ConvertBGRABlock(tailIn, tY, tU, tV, tA, k);
			int yAvail = iStrideY - fullPixels;
			if (yAvail > 16) yAvail = 16;
			if (yAvail > 0) std::memcpy(pY + fullPixels, tY, static_cast<size_t>(yAvail));
			int uAvail = iStrideU - (fullPixels >> 1);
			if (uAvail > 8) uAvail = 8;
			if (uAvail > 0) std::memcpy(pU + (fullPixels >> 1), tU, static_cast<size_t>(uAvail));
			int vAvail = iStrideV - (fullPixels >> 1);
			if (vAvail > 8) vAvail = 8;
			if (vAvail > 0) std::memcpy(pV + (fullPixels >> 1), tV, static_cast<size_t>(vAvail));
			if (pA) {
				int aAvail = iStrideA - fullPixels;
				if (aAvail > 16) aAvail = 16;
				if (aAvail > 0) std::memcpy(pA + fullPixels, tA, static_cast<size_t>(aAvail));
			}
		}
	}
}

// Native NEON planar 4:2:2 + A -> BGRA, bit-exact with VMX_ConvertYUV16ToBGRA_128 in vmxcodec_x86.cpp.
// _mm_mulhi_epi16 is vmull + vuzp2 (the colour constants can be odd, so vqdmulh would round
// differently). The chroma products are taken once for the 8 U/V samples and then duplicated,
// which equals duplicating first because every step is per lane. vqshrun = srai + packus.
static inline int16x8_t VMX_MulHiS16(int16x8_t a, int16x8_t c)
{
	const int32x4_t lo = vmull_s16(vget_low_s16(a), vget_low_s16(c));
	const int32x4_t hi = vmull_high_s16(a, c);
	return vuzp2q_s16(vreinterpretq_s16_s32(lo), vreinterpretq_s16_s32(hi));
}

struct VMX_YuvToRgbConst
{
	int16x8_t y, r, gu, gv, b;
	explicit VMX_YuvToRgbConst(const short* t)
		: y(vdupq_n_s16(t[0])), r(vdupq_n_s16(t[1])), gu(vdupq_n_s16(t[2])), gv(vdupq_n_s16(t[3])), b(vdupq_n_s16(t[4])) {}
};

static inline void VMX_ConvertYUV16ToBGRA_NEON(uint8x16_t yLine, uint8x8_t u8, uint8x8_t v8, uint8x16_t aLine, const VMX_YuvToRgbConst& k, BYTE* d)
{
	yLine = vqsubq_u8(yLine, vdupq_n_u8(16));
	const int16x8_t y0 = VMX_MulHiS16(vreinterpretq_s16_u16(vshll_n_u8(vget_low_u8(yLine), 6)), k.y);
	const int16x8_t y1 = VMX_MulHiS16(vreinterpretq_s16_u16(vshll_high_n_u8(yLine, 6)), k.y);

	const int16x8_t u = vreinterpretq_s16_u16(vsubl_u8(u8, vdup_n_u8(128)));
	const int16x8_t v = vreinterpretq_s16_u16(vsubl_u8(v8, vdup_n_u8(128)));
	const int16x8_t v6 = vshlq_n_s16(v, 6);
	const int16x8_t u6 = vshlq_n_s16(u, 6);
	const int16x8_t rc = VMX_MulHiS16(v6, k.r);
	const int16x8_t bc = VMX_MulHiS16(vshlq_n_s16(u, 7), k.b);
	const int16x8_t gu = VMX_MulHiS16(u6, k.gu);
	const int16x8_t gv = VMX_MulHiS16(v6, k.gv);

	const int16x8_t rnd = vdupq_n_s16(8);
	const int16x8_t r0 = vqaddq_s16(vqaddq_s16(vzip1q_s16(rc, rc), y0), rnd);
	const int16x8_t r1 = vqaddq_s16(vqaddq_s16(vzip2q_s16(rc, rc), y1), rnd);
	const int16x8_t b0 = vqaddq_s16(vqaddq_s16(vzip1q_s16(bc, bc), y0), rnd);
	const int16x8_t b1 = vqaddq_s16(vqaddq_s16(vzip2q_s16(bc, bc), y1), rnd);
	const int16x8_t g0 = vqaddq_s16(vqsubq_s16(vqsubq_s16(y0, vzip1q_s16(gu, gu)), vzip1q_s16(gv, gv)), rnd);
	const int16x8_t g1 = vqaddq_s16(vqsubq_s16(vqsubq_s16(y1, vzip2q_s16(gu, gu)), vzip2q_s16(gv, gv)), rnd);

	uint8x16x4_t out;
	out.val[0] = vqshrun_high_n_s16(vqshrun_n_s16(b0, 4), b1, 4);
	out.val[1] = vqshrun_high_n_s16(vqshrun_n_s16(g0, 4), g1, 4);
	out.val[2] = vqshrun_high_n_s16(vqshrun_n_s16(r0, 4), r1, 4);
	out.val[3] = aLine;
	vst4q_u8(d, out);
}

// Full 16-pixel blocks are converted in place; the last partial block goes through a
// zero-padded copy, as in VMX_YUV4224ToBGRA_128. pSrcA == nullptr means opaque (BGRX).
static void VMX_YUV4224ToBGRA_NEON(BYTE* pSrcY, int iStrideY, BYTE* pSrcU, int iStrideU, BYTE* pSrcV, int iStrideV, BYTE* pSrcA, int iStrideA, BYTE* pDst, int dstStride, VMX_SIZE sz, const short* colorTable)
{
	const int width = sz.width;
	const int height = sz.height;
	const int fullPixels = width & ~15;
	const int rem = width - fullPixels;
	const VMX_YuvToRgbConst k(colorTable);
	const uint8x16_t opaque = vdupq_n_u8(255);

	for (int y = 0; y < height; y++)
	{
		const BYTE* pY = pSrcY + static_cast<size_t>(y) * iStrideY;
		const BYTE* pU = pSrcU + static_cast<size_t>(y) * iStrideU;
		const BYTE* pV = pSrcV + static_cast<size_t>(y) * iStrideV;
		const BYTE* pA = pSrcA ? pSrcA + static_cast<size_t>(y) * iStrideA : nullptr;
		BYTE* d = pDst + static_cast<size_t>(y) * dstStride;

		for (int x = 0; x < fullPixels; x += 16)
		{
			VMX_ConvertYUV16ToBGRA_NEON(vld1q_u8(pY + x), vld1_u8(pU + (x >> 1)), vld1_u8(pV + (x >> 1)),
			                            pA ? vld1q_u8(pA + x) : opaque, k, d + x * 4);
		}

		if (rem > 0)
		{
			alignas(16) BYTE tY[16] = {}, tU[16] = {}, tV[16] = {}, tA[16] = {};
			alignas(16) BYTE tD[64] = {};
			std::memcpy(tY, pY + fullPixels, static_cast<size_t>(rem));
			std::memcpy(tU, pU + (fullPixels >> 1), static_cast<size_t>(rem >> 1));
			std::memcpy(tV, pV + (fullPixels >> 1), static_cast<size_t>(rem >> 1));
			if (pA) std::memcpy(tA, pA + fullPixels, static_cast<size_t>(rem));
			VMX_ConvertYUV16ToBGRA_NEON(vld1q_u8(tY), vld1_u8(tU), vld1_u8(tV), pA ? vld1q_u8(tA) : opaque, k, tD);
			std::memcpy(d + fullPixels * 4, tD, static_cast<size_t>(rem) * 4);
		}
	}
}

void VMX_YUV4224ToBGRA(BYTE* pSrcY, int iStrideY, BYTE* pSrcU, int iStrideU, BYTE* pSrcV, int iStrideV, BYTE* pSrcA, int iStrideA, BYTE* pDst, int dstStride, VMX_SIZE sz, const short* colorTable)
{
	VMX_YUV4224ToBGRA_NEON(pSrcY, iStrideY, pSrcU, iStrideU, pSrcV, iStrideV, pSrcA, iStrideA, pDst, dstStride, sz, colorTable);
}

void VMX_YUV4224ToBGRX(BYTE* pSrcY, int iStrideY, BYTE* pSrcU, int iStrideU, BYTE* pSrcV, int iStrideV, BYTE* pDst, int dstStride, VMX_SIZE sz, const short* colorTable)
{
	VMX_YUV4224ToBGRA_NEON(pSrcY, iStrideY, pSrcU, iStrideU, pSrcV, iStrideV, nullptr, 0, pDst, dstStride, sz, colorTable);
}

float VMX_CalculatePSNR_128(BYTE* pImage1, BYTE* pImage2, int stride, int bytesPerPixel, VMX_SIZE sz)
{
	if (!pImage1) return 0;
	if (!pImage2) return 0;
	if (!bytesPerPixel) return 0;
	if (stride < sz.width * bytesPerPixel) return 0;

	BYTE* p1 = pImage1;
	BYTE* p2 = pImage2;

	int64_t sums = 0;
	int pixels = sz.width * sz.height * bytesPerPixel;
	int block = 16 / bytesPerPixel;

	for (int y = 0; y < sz.height; y++) {
		for (int x = 0; x < sz.width; x += block) {

			__m128i a = _mm_loadu_si128((__m128i*)p1);
			__m128i b = _mm_loadu_si128((__m128i*)p2);

			__m128i a1 = _mm_cvtepu8_epi32(a);
			__m128i b1 = _mm_cvtepu8_epi32(b);
			a = _mm_srli_si128(a, 4);
			b = _mm_srli_si128(b, 4);
			__m128i a2 = _mm_cvtepu8_epi32(a);
			__m128i b2 = _mm_cvtepu8_epi32(b);
			a = _mm_srli_si128(a, 4);
			b = _mm_srli_si128(b, 4);
			__m128i a3 = _mm_cvtepu8_epi32(a);
			__m128i b3 = _mm_cvtepu8_epi32(b);
			a = _mm_srli_si128(a, 4);
			b = _mm_srli_si128(b, 4);
			__m128i a4 = _mm_cvtepu8_epi32(a);
			__m128i b4 = _mm_cvtepu8_epi32(b);

			a1 = _mm_sub_epi32(a1, b1);
			a1 = _mm_mullo_epi32(a1, a1);

			a2 = _mm_sub_epi32(a2, b2);
			a2 = _mm_mullo_epi32(a2, a2);

			a3 = _mm_sub_epi32(a3, b3);
			a3 = _mm_mullo_epi32(a3, a3);

			a4 = _mm_sub_epi32(a4, b4);
			a4 = _mm_mullo_epi32(a4, a4);

			a1 = _mm_add_epi32(a1, a2);
			a1 = _mm_add_epi32(a1, a3);
			a1 = _mm_add_epi32(a1, a4);

			sums += _mm_extract_epi32(a1, 0);
			sums += _mm_extract_epi32(a1, 1);
			sums += _mm_extract_epi32(a1, 2);
			sums += _mm_extract_epi32(a1, 3);

			p1 += 16;
			p2 += 16;
		}
		pImage1 += stride;
		pImage2 += stride;
		p1 = pImage1;
		p2 = pImage2;
	}

	double mse = (double)sums / (double)pixels;
	double max = 224 * 224;
	double result = 10.0 * log10(max / mse);

	return (float)result;
}


#endif