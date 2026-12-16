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
#include "vmxcodec_x86.h"
#include "vmxcodec_avx2.h"
#include <fstream>

// Everything in this file runs only when the CPU reports both AVX2 and BMI2
// (see the checks that set instance->avx2), so let the compiler use the BMI2
// shift instructions (shlx/shrx/sarx). They take the count in any register and
// do not touch the flags, which shortens the bit writer and reader loops.
#if defined(__clang__)
#pragma clang attribute push (__attribute__((target("bmi2"))), apply_to = function)
#define VMX_AVX2_BMI2_PUSHED 1
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("bmi2")
#define VMX_AVX2_BMI2_PUSHED 1
#endif

#if defined(_MSC_VER)
#define VMX_ALWAYS_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define VMX_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define VMX_ALWAYS_INLINE inline
#endif

/// X86 Compilation Notes:
/// This file requires AVX2. 
/// To ensure broad compatibility it should be the only one compiled with the AVX2 flag, with all others with SSE4.2
#if defined(AVX2)

// Fill two horizontally adjacent DC-only 8x8 blocks (16x8 pixels) with one 16-byte store per row.
// Same arithmetic as VMX_BROADCAST_DC_8X8_128 (short wrap, then packus saturation), bit-exact.
static inline short VMX_DCValue8(short src, short addVal)
{
	src += 4;
	src >>= 3;
	src += addVal;
	return src;
}

static inline void VMX_BROADCAST_DC_PAIR_8X8(short srcA, short srcB, BYTE* dst, int stride, short addVal)
{
	__m128i a = _mm_set1_epi16(VMX_DCValue8(srcA, addVal));
	__m128i b = _mm_set1_epi16(VMX_DCValue8(srcB, addVal));
	__m128i r = _mm_packus_epi16(a, b);
	for (int i = 0; i < 8; i++) {
		_mm_storeu_si128((__m128i*)dst, r);
		dst += stride;
	}
}

static inline void VMX_BROADCAST_DC_8X8_INL(short src, BYTE* dst, int stride, short addVal)
{
	__m128i a = _mm_set1_epi16(VMX_DCValue8(src, addVal));
	a = _mm_packus_epi16(a, a);
	for (int i = 0; i < 8; i++) {
		_mm_storel_epi64((__m128i*)dst, a);
		dst += stride;
	}
}

static inline __m128i VMX_DCValue16(short src, short addVal)
{
	src >>= 1;
	src += addVal;
	__m128i a = _mm_set1_epi16(src);
	a = _mm_min_epi16(a, _mm_set1_epi16(1023));
	a = _mm_max_epi16(a, _mm_setzero_si128());
	return _mm_slli_epi16(a, 6);
}

// 16-bit output: two blocks of 8 samples are 32 bytes per row, one AVX store.
static inline void VMX_BROADCAST_DC_PAIR_8X8_16(short srcA, short srcB, BYTE* dst, int stride, short addVal)
{
	__m256i r = _mm256_set_m128i(VMX_DCValue16(srcB, addVal), VMX_DCValue16(srcA, addVal));
	for (int i = 0; i < 8; i++) {
		_mm256_storeu_si256((__m256i*)dst, r);
		dst += stride;
	}
}

#define GETBITSB_BMI(data, numBits, n) { \
			data.BitsLeft -= numBits; \
			n = _bextr_u64(data.TempRead,data.BitsLeft, numBits); \
	}

#define Get2MagSignV256(input) { \
	__m256i b = _mm256_adds_epi16(input, input);  \
	__m256i c = _mm256_srai_epi16(input, 15);  \
	input = _mm256_xor_si256(b, c); \
}

#define Get2MagSignPlusOneV256(input) { \
	__m256i b = _mm256_adds_epi16(input, input);  \
	__m256i c = _mm256_srai_epi16(input, 15);  \
	input = _mm256_xor_si256(b, c); \
	input = _mm256_add_epi16(input, _mm256_set1_epi16(1)); \
}

//===========================
//IDCT Tables for 256bit SIMD
//===========================
alignas(32) const short one_corr_256[16] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 };
alignas(32) const short round_inv_row_256[16] = { IRND_INV_ROW, 0, IRND_INV_ROW, 0, IRND_INV_ROW, 0, IRND_INV_ROW, 0, IRND_INV_ROW, 0, IRND_INV_ROW, 0, IRND_INV_ROW, 0, IRND_INV_ROW, 0 };
alignas(32) const short round_inv_col_256[16] = { IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL };
alignas(32) const short round_inv_corr_256[16] = { IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR };

alignas(32) const short round_inv_row_256_10[16] = { IRND_INV_ROW10, 0, IRND_INV_ROW10, 0, IRND_INV_ROW10, 0, IRND_INV_ROW10, 0, IRND_INV_ROW10, 0, IRND_INV_ROW10, 0, IRND_INV_ROW10, 0, IRND_INV_ROW10, 0 };
alignas(32) const short round_inv_col_256_10[16] = { IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10 };
alignas(32) const short round_inv_corr_256_10[16] = { IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10 };

alignas(32) const short tg_1_16_256[16] = { 13036, 13036, 13036, 13036, 13036, 13036, 13036, 13036, 13036, 13036, 13036, 13036, 13036, 13036, 13036, 13036 }; // tg * (2<<16) + 0.5
alignas(32) const short tg_2_16_256[16] = { 27146, 27146, 27146, 27146, 27146, 27146, 27146, 27146, 27146, 27146, 27146, 27146, 27146, 27146, 27146, 27146 }; // tg * (2<<16) + 0.5
alignas(32) const short tg_3_16_256[16] = { -21746, -21746, -21746, -21746, -21746, -21746, -21746, -21746, -21746, -21746, -21746, -21746, -21746, -21746, -21746, -21746 }; // tg * (2<<16) + 0.5
alignas(32) const short cos_4_16_256[16] = { -19195, -19195, -19195, -19195, -19195, -19195, -19195, -19195, -19195, -19195, -19195, -19195, -19195, -19195, -19195, -19195 };// cos * (2<<16) + 0.5

alignas(32) const short tab_i_04_256[] = {
	16384, 21407, 16384, 8867,
	16384, -8867, 16384, -21407,
	16384, 21407, 16384, 8867,
	16384, -8867, 16384, -21407, 

	16384, 8867, -16384, -21407, 
	-16384, 21407, 16384, -8867, 
	16384, 8867, -16384, -21407, 
	-16384, 21407, 16384, -8867, 

	22725, 19266, 19266, -4520, 
	12873, -22725, 4520, -12873, 
	22725, 19266, 19266, -4520, 
	12873, -22725, 4520, -12873, 

	12873, 4520, -22725, -12873, 
	4520, 19266, 19266, -22725, 
	12873, 4520, -22725, -12873, 
	4520, 19266, 19266, -22725 }; 

alignas(32) const short tab_i_17_256[] = {
	22725, 29692, 22725, 12299,
	22725, -12299, 22725, -29692,
	22725, 29692, 22725, 12299,
	22725, -12299, 22725, -29692,

	22725, 12299, -22725, -29692,
	-22725, 29692, 22725, -12299,
	22725, 12299, -22725, -29692,
	-22725, 29692, 22725, -12299,

	31521, 26722, 26722, -6270,
	17855, -31521, 6270, -17855,
	31521, 26722, 26722, -6270,
	17855, -31521, 6270, -17855,

	17855, 6270, -31521, -17855,
	6270, 26722, 26722, -31521,
	17855, 6270, -31521, -17855,
	6270, 26722, 26722, -31521 }; 

alignas(32) const short tab_i_26_256[] = {
	21407, 27969, 21407, 11585,
	21407, -11585, 21407, -27969, 
	21407, 27969, 21407, 11585,
	21407, -11585, 21407, -27969, 

	21407, 11585, -21407, -27969, 
	-21407, 27969, 21407, -11585, 
	21407, 11585, -21407, -27969, 
	-21407, 27969, 21407, -11585, 

	29692, 25172, 25172, -5906,	
	16819, -29692, 5906, -16819, 
	29692, 25172, 25172, -5906,	
	16819, -29692, 5906, -16819, 

		16819, 5906, -29692, -16819, 
	5906, 25172, 25172, -29692, 
	16819, 5906, -29692, -16819, 
	5906, 25172, 25172, -29692 }; 

alignas(32) const short tab_i_35_256[] = {
	19266, 25172, 19266, 10426,
	19266, -10426, 19266, -25172,
	19266, 25172, 19266, 10426,
	19266, -10426, 19266, -25172,

	19266, 10426, -19266, -25172,
	-19266, 25172, 19266, -10426,
	19266, 10426, -19266, -25172,
	-19266, 25172, 19266, -10426,

	26722, 22654, 22654, -5315,
	15137, -26722, 5315, -15137, 
	26722, 22654, 22654, -5315, 
	15137, -26722, 5315, -15137,

	15137, 5315, -26722, -15137,
	5315, 22654, 22654, -26722,
15137, 5315, -26722, -15137,
5315, 22654, 22654, -26722 }; 

//===========================
//FDCT Tables for 256bit SIMD
//===========================

alignas(32) const unsigned short ftab1_256[] = {
	16384, 16384, 22725, 19266, 56669, 44129, 42811, 52663,16384, 16384, 22725, 19266, 56669, 44129, 42811, 52663,
	16384, 16384, 12873, 4520, 21407, 8867, 19266, 61016,16384, 16384, 12873, 4520, 21407, 8867, 19266, 61016,
	16384, 49152, 12873, 42811, 21407, 56669, 19266, 42811,16384, 49152, 12873, 42811, 21407, 56669, 19266, 42811,
	49152, 16384, 4520, 19266, 8867, 44129, 4520, 52663,49152, 16384, 4520, 19266, 8867, 44129, 4520, 52663
};

alignas(32) const unsigned short ftab2_256[] = {
	22725, 22725, 31521, 26722, 53237, 35844, 34015, 47681,22725, 22725, 31521, 26722, 53237, 35844, 34015, 47681,
	22725, 22725, 17855, 6270, 29692, 12299, 26722, 59266,22725, 22725, 17855, 6270, 29692, 12299, 26722, 59266,
	22725, 42811, 17855, 34015, 29692, 53237, 26722, 34015,22725, 42811, 17855, 34015, 29692, 53237, 26722, 34015,
	42811, 22725, 6270, 26722, 12299, 35844, 6270, 47681,42811, 22725, 6270, 26722, 12299, 35844, 6270, 47681
};

alignas(32) const unsigned short ftab3_256[] = {
	21407, 21407, 29692, 25172, 53951, 37567, 35844, 48717,21407, 21407, 29692, 25172, 53951, 37567, 35844, 48717,
	21407, 21407, 16819, 5906, 27969, 11585, 25172, 59630,21407, 21407, 16819, 5906, 27969, 11585, 25172, 59630,
	21407, 44129, 16819, 35844, 27969, 53951, 25172, 35844,21407, 44129, 16819, 35844, 27969, 53951, 25172, 35844,
	44129, 21407, 5906, 25172, 11585, 37567, 5906, 48717,44129, 21407, 5906, 25172, 11585, 37567, 5906, 48717
};

alignas(32) const unsigned short ftab4_256[] = {
	19266, 19266, 26722, 22654, 55110, 40364, 38814, 50399,19266, 19266, 26722, 22654, 55110, 40364, 38814, 50399,
	19266, 19266, 15137, 5315, 25172, 10426, 22654, 60221,19266, 19266, 15137, 5315, 25172, 10426, 22654, 60221,
	19266, 46270, 15137, 38814, 25172, 55110, 22654, 38814,19266, 46270, 15137, 38814, 25172, 55110, 22654, 38814,
	46270, 19266, 5315, 22654, 10426, 40364, 5315, 50399,46270, 19266, 5315, 22654, 10426, 40364, 5315, 50399
};

inline void GetIntFrom2MagSignMinus1V_256(__m256i* input)
{
	__m256i one = _mm256_set1_epi16(1);
	*input = _mm256_sub_epi16(*input, one);
	__m256i mask = _mm256_and_si256(*input, one);
	__m256i x = _mm256_adds_epi16(*input, mask);
	__m256i a = _mm256_srli_epi16(x, 1);
	__m256i b = _mm256_mullo_epi16(x, mask);
	*input = _mm256_subs_epi16(a, b);
}

//Rest of the IDCT after the de-zigzag. Coefficient rows NR-7 are known to be zero,
//so the compiler drops their work. Zero coefficient rows give zero row outputs (the row
//rounding is below the shift), so every NR gives the same result.
template<int NR>
static inline __attribute__((always_inline)) void VMX_IDCT256_Tail(__m256i a0, __m256i a1, __m256i a2, __m256i a3, __m256i a4, __m256i a5, __m256i a6, __m256i a7, unsigned short* matrix, BYTE* dst, int stride, short addVal);

void VMX_ZIG_INVQUANTIZE_IDCT_8X8_256(short* srca, short* srcb, unsigned short* matrix, BYTE* dst, int stride, short addVal) {

	//load 8x8x16x2
	__m256i a0 = _mm256_loadu2_m128i((__m128i*) & srcb[0], (__m128i*) & srca[0]);
	__m256i a1 = _mm256_loadu2_m128i((__m128i*) & srcb[8], (__m128i*) & srca[8]);
	__m256i a2 = _mm256_loadu2_m128i((__m128i*) & srcb[16], (__m128i*) & srca[16]);
	__m256i a3 = _mm256_loadu2_m128i((__m128i*) & srcb[24], (__m128i*) & srca[24]);
	__m256i a4 = _mm256_loadu2_m128i((__m128i*) & srcb[32], (__m128i*) & srca[32]);
	__m256i a5 = _mm256_loadu2_m128i((__m128i*) & srcb[40], (__m128i*) & srca[40]);
	__m256i a6 = _mm256_loadu2_m128i((__m128i*) & srcb[48], (__m128i*) & srca[48]);
	__m256i a7 = _mm256_loadu2_m128i((__m128i*) & srcb[56], (__m128i*) & srca[56]);

	//Inverse Zig Zag ~47 instructions. Around 40% faster than a loop
	__m256i v0 = _mm256_shuffle_epi8(a0, _mm256_set_epi8(7, 6, 15, 14, 9, 8, 5, 4, 13, 12, 11, 10, 3, 2, 1, 0, 7, 6, 15, 14, 9, 8, 5, 4, 13, 12, 11, 10, 3, 2, 1, 0)); //0,1,5,6,2,4,7,3
	__m256i v1 = _mm256_shuffle_epi8(a1, _mm256_set_epi8(7, 6, 3, 2, 15, 14, 13, 12, 11, 10, 9, 8, 1, 0, 5, 4, 7, 6, 3, 2, 15, 14, 13, 12, 11, 10, 9, 8, 1, 0, 5, 4)); //10,8,12,13,14,15,9,11
	__m256i v3 = _mm256_shuffle_epi8(a3, _mm256_set_epi8(9, 8, 7, 6, 13, 12, 3, 2, 11, 10, 5, 4, 15, 14, 1, 0, 9, 8, 7, 6, 13, 12, 3, 2, 11, 10, 5, 4, 15, 14, 1, 0)); //24,31,26,29,25,30,27,28

	//a0 0, 1, 5, 6, 14, 15, 27, 28, 
	a0 = _mm256_blend_epi16(v0, v1, 0x30); //-,0,0,0,14,15,-,-
	a0 = _mm256_blend_epi16(a0, v3, 0xC0); //-,-,-,-,-,-,27,28

	__m256i v2 = _mm256_shuffle_epi8(a2, _mm256_set_epi8(5, 4, 13, 12, 9, 8, 1, 0, 3, 2, 15, 14, 7, 6, 11, 10, 5, 4, 13, 12, 9, 8, 1, 0, 3, 2, 15, 14, 7, 6, 11, 10)); //21,19,23,17,16,20,22,18
	__m256i v5 = _mm256_shuffle_epi8(a5, _mm256_set_epi8(7, 6, 3, 2, 11, 10, 13, 12, 15, 14, 5, 4, 9, 8, 1, 0, 7, 6, 3, 2, 11, 10, 13, 12, 15, 14, 5, 4, 9, 8, 1, 0)); //40,44,42,47,46,45,41,43

	//a2 3, 8, 12, 17, 25, 30, 41, 43,
	a2 = _mm256_srli_si256(v0, 14); //3
	a2 = _mm256_blend_epi16(a2, v3, 0x30); //25,30
	a2 = _mm256_blend_epi16(a2, v1, 0x6); //8,12
	a2 = _mm256_blend_epi16(a2, v2, 0x8); //-,-,-,17,-,-,-,-
	a2 = _mm256_blend_epi16(a2, v5, 0xC0); //-,-,-,-,-,-,41,43

	//v3 = _mm_shuffle_epi8(a3, _mm_set_epi8(-1, -1, 11, 10, 5, 4, 15, 14, 1, 0, -1, -1, -1, -1, -1, -1)); //-,-,-,24,31,26,29,-
	v3 = _mm256_slli_si256(v3, 6);
	__m256i v4 = _mm256_shuffle_epi8(a4, _mm256_set_epi8(13, 12, 3, 2, 5, 4, 15, 14, 1, 0, 11, 10, 9, 8, 7, 6, 13, 12, 3, 2, 5, 4, 15, 14, 1, 0, 11, 10, 9, 8, 7, 6)); //35,36,37,32,39,34,33,38

	//a1 2, 4, 7, 13, 16, 26, 29, 42,
	v0 = _mm256_srli_si256(v0, 8); //2,4,7,3,0,0,0,0
	a1 = _mm256_blend_epi16(v0, v1, 0x8); //13
	a1 = _mm256_blend_epi16(a1, v2, 0x10); //-,-,-,-,16,-,-,-
	a1 = _mm256_blend_epi16(a1, v3, 0x60); //-,-,-,-,-,26,29,-

	__m256i v6 = _mm256_shuffle_epi8(a6, _mm256_set_epi8(13, 12, 9, 8, -1, -1, 5, 4, 3, 2, 1, 0, -1, -1, -1, -1, 13, 12, 9, 8, -1, -1, 5, 4, 3, 2, 1, 0, -1, -1, -1, -1)); //-,-,48,49,50,-,52,54
	__m256i v7 = _mm256_shuffle_epi8(a7, _mm256_set_epi8(15, 14, 13, 12, 5, 4, 3, 2, 11, 10, 7, 6, 1, 0, 9, 8, 15, 14, 13, 12, 5, 4, 3, 2, 11, 10, 7, 6, 1, 0, 9, 8)); //60,56,59,61,57,58,62,63

	//a4 10, 19, 23, 32, 39, 45, 52, 54, 
	a4 = _mm256_blend_epi16(v1, v6, 0xC0); //10 + 52,54
	a4 = _mm256_blend_epi16(a4, v2, 0x6); //-,19,23,-,-,-,-,-
	a4 = _mm256_blend_epi16(a4, v4, 0x18); //32,39
	a4 = _mm256_blend_epi16(a4, v5, 0x20); //45

	__m256i x6 = _mm256_shuffle_epi8(a6, _mm256_set_epi8(11, 10, 15, 14, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 11, 10, 15, 14, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)); //-,-,-,-,-,51,55,53

	//a3 9, 11, 18, 24, 31, 40, 44, 53, 
	a3 = _mm256_srli_si256(v1, 12); //9,11,-,-,-,-,-,-
	a3 = _mm256_blend_epi16(a3, v3, 0x18); //-,-,-,24,31,-,-,-
	a3 = _mm256_blend_epi16(a3, x6, 0x80); //53

	//a7 35, 36, 48, 49, 57, 58, 62, 63 
	a7 = _mm256_blend_epi16(v7, v4, 0x3); //-,-,-,-,57,58,62,63 + //35,36
	a7 = _mm256_blend_epi16(a7, v6, 0xC); //48,49

	//a6 21, 34, 37, 47, 50, 56, 59, 61,
	a6 = _mm256_slli_si256(v7, 8); //-,-,-,-,56,59,61
	a6 = _mm256_blend_epi16(a6, v4, 0x4); //-,-,37,-,-,-,-,-
	a6 = _mm256_blend_epi16(a6, v6, 0x10); //50
	a6 = _mm256_blend_epi16(a6, v5, 0x8); //47
	a6 = _mm256_blend_epi16(a6, v2, 0x1); //21

	v4 = _mm256_srli_si256(v4, 8); //-,34,33,38,-,-,-,-

	//a5 20, 22, 33, 38, 46, 51, 55, 60,
	v2 = _mm256_srli_si256(v2, 10);
	a5 = _mm256_slli_si256(v7, 14); //-,-,-,-,-,-,60
	a5 = _mm256_blend_epi16(a5, v4, 0xC); //33,38
	a5 = _mm256_blend_epi16(a5, v2, 0x3); //20,22
	a5 = _mm256_blend_epi16(a5, v5, 0x10); //46
	a5 = _mm256_blend_epi16(a5, x6, 0x60); //51,55

	a6 = _mm256_blend_epi16(a6, v4, 0x2); //34
	a3 = _mm256_blend_epi16(a3, v2, 0x4); //18

	v5 = _mm256_slli_si256(v5, 10); //-,-,-,-,-,40,44,42
	a3 = _mm256_blend_epi16(a3, v5, 0x60); //40,44
	a1 = _mm256_blend_epi16(a1, v5, 0x80); //42


	__m256i o23 = _mm256_or_si256(a2, a3);
	__m256i o47 = _mm256_or_si256(_mm256_or_si256(a4, a5), _mm256_or_si256(a6, a7));
	if (_mm256_testz_si256(o47, o47)) {
		if (_mm256_testz_si256(o23, o23)) VMX_IDCT256_Tail<2>(a0, a1, a2, a3, a4, a5, a6, a7, matrix, dst, stride, addVal);
		else VMX_IDCT256_Tail<4>(a0, a1, a2, a3, a4, a5, a6, a7, matrix, dst, stride, addVal);
	} else VMX_IDCT256_Tail<8>(a0, a1, a2, a3, a4, a5, a6, a7, matrix, dst, stride, addVal);
}

template<int NR>
static inline __attribute__((always_inline)) void VMX_IDCT256_Tail(__m256i a0, __m256i a1, __m256i a2, __m256i a3, __m256i a4, __m256i a5, __m256i a6, __m256i a7, unsigned short* matrix, BYTE* dst, int stride, short addVal) {
	if (2 >= NR) { a2 = _mm256_setzero_si256(); a3 = _mm256_setzero_si256(); }
	if (4 >= NR) { a4 = _mm256_setzero_si256(); a5 = _mm256_setzero_si256(); a6 = _mm256_setzero_si256(); a7 = _mm256_setzero_si256(); }
	//load quant
	__m256i c0 = _mm256_load_si256((__m256i*) & matrix[0]);
	__m256i c1 = _mm256_load_si256((__m256i*) & matrix[16]);
	__m256i c2 = _mm256_load_si256((__m256i*) & matrix[32]);
	__m256i c3 = _mm256_load_si256((__m256i*) & matrix[48]);
	__m256i c4 = _mm256_load_si256((__m256i*) & matrix[64]);
	__m256i c5 = _mm256_load_si256((__m256i*) & matrix[80]);
	__m256i c6 = _mm256_load_si256((__m256i*) & matrix[96]);
	__m256i c7 = _mm256_load_si256((__m256i*) & matrix[112]);

	//multiply
	a0 = _mm256_mullo_epi16(a0, c0);
	a1 = _mm256_mullo_epi16(a1, c1);
	a2 = _mm256_mullo_epi16(a2, c2);
	a3 = _mm256_mullo_epi16(a3, c3);
	a4 = _mm256_mullo_epi16(a4, c4);
	a5 = _mm256_mullo_epi16(a5, c5);
	a6 = _mm256_mullo_epi16(a6, c6);
	a7 = _mm256_mullo_epi16(a7, c7);

	//shift
	a0 = _mm256_srai_epi16(a0, 4);
	a1 = _mm256_srai_epi16(a1, 4);
	a2 = _mm256_srai_epi16(a2, 4);
	a3 = _mm256_srai_epi16(a3, 4);
	a4 = _mm256_srai_epi16(a4, 4);
	a5 = _mm256_srai_epi16(a5, 4);
	a6 = _mm256_srai_epi16(a6, 4);
	a7 = _mm256_srai_epi16(a7, 4);

	// /////////////////////////////
	// //////////Row 1 And row 3
	// ////////////////////////////
	__m256i r_xmm0 = a0;
	__m256i r_xmm4 = a2;
	r_xmm0 = _mm256_shufflelo_epi16(r_xmm0, 0xd8);
	__m256i r_xmm1 = _mm256_shuffle_epi32(r_xmm0, 0);
	r_xmm1 = _mm256_madd_epi16(r_xmm1, *((__m256i*) & tab_i_04_256[0]));
	__m256i r_xmm3 = _mm256_shuffle_epi32(r_xmm0, 0x55);
	r_xmm0 = _mm256_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm256_madd_epi16(r_xmm3, *((__m256i*) & tab_i_04_256[32]));
	__m256i r_xmm2 = _mm256_shuffle_epi32(r_xmm0, 0xaa);
	r_xmm0 = _mm256_shuffle_epi32(r_xmm0, 0xff);
	r_xmm2 = _mm256_madd_epi16(r_xmm2, *((__m256i*) & tab_i_04_256[16]));
	r_xmm4 = _mm256_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm256_add_epi32(r_xmm1, *((__m256i*) round_inv_row_256));
	r_xmm4 = _mm256_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm256_madd_epi16(r_xmm0, *((__m256i*) & tab_i_04_256[48]));
	__m256i r_xmm5 = _mm256_shuffle_epi32(r_xmm4, 0);
	__m256i r_xmm6 = _mm256_shuffle_epi32(r_xmm4, 0xaa);
	r_xmm5 = _mm256_madd_epi16(r_xmm5, *((__m256i*) & tab_i_26_256[0]));
	r_xmm1 = _mm256_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	__m256i r_xmm7 = _mm256_shuffle_epi32(r_xmm4, 0x55);
	r_xmm6 = _mm256_madd_epi16(r_xmm6, *((__m256i*) & tab_i_26_256[16]));
	r_xmm0 = _mm256_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm256_shuffle_epi32(r_xmm4, 0xff);
	r_xmm2 = _mm256_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm256_madd_epi16(r_xmm7, *((__m256i*) & tab_i_26_256[32]));
	r_xmm0 = _mm256_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm256_srai_epi32(r_xmm2, SHIFT_INV_ROW);
	r_xmm5 = _mm256_add_epi32(r_xmm5, *((__m256i*) round_inv_row_256));
	r_xmm4 = _mm256_madd_epi16(r_xmm4, *((__m256i*) & tab_i_26_256[48]));
	r_xmm5 = _mm256_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm256_srai_epi32(r_xmm0, SHIFT_INV_ROW);
	r_xmm2 = _mm256_shuffle_epi32(r_xmm2, 0x1b);
	__m256i row0 = _mm256_packs_epi32(r_xmm0, r_xmm2);
	r_xmm4 = _mm256_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm256_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm256_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm256_srai_epi32(r_xmm6, SHIFT_INV_ROW);
	r_xmm4 = _mm256_srai_epi32(r_xmm4, SHIFT_INV_ROW);
	r_xmm6 = _mm256_shuffle_epi32(r_xmm6, 0x1b);
	__m256i row2 = _mm256_packs_epi32(r_xmm4, r_xmm6);
	if (2 >= NR) row2 = _mm256_setzero_si256();
	// /////////////////////////////
	// //////////Row 5 And row 7
	// ////////////////////////////
	r_xmm0 = a4;
	r_xmm4 = a6;
	r_xmm0 = _mm256_shufflelo_epi16(r_xmm0, 0xd8);
	r_xmm1 = _mm256_shuffle_epi32(r_xmm0, 0);
	r_xmm1 = _mm256_madd_epi16(r_xmm1, *((__m256i*) & tab_i_04_256[0]));
	r_xmm3 = _mm256_shuffle_epi32(r_xmm0, 0x55);
	r_xmm0 = _mm256_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm256_madd_epi16(r_xmm3, *((__m256i*) & tab_i_04_256[32]));
	r_xmm2 = _mm256_shuffle_epi32(r_xmm0, 0xaa);
	r_xmm0 = _mm256_shuffle_epi32(r_xmm0, 0xff);
	r_xmm2 = _mm256_madd_epi16(r_xmm2, *((__m256i*) & tab_i_04_256[16]));
	r_xmm4 = _mm256_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm256_add_epi32(r_xmm1, *((__m256i*) round_inv_row_256));
	r_xmm4 = _mm256_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm256_madd_epi16(r_xmm0, *((__m256i*) & tab_i_04_256[48]));
	r_xmm5 = _mm256_shuffle_epi32(r_xmm4, 0);
	r_xmm6 = _mm256_shuffle_epi32(r_xmm4, 0xaa);
	r_xmm5 = _mm256_madd_epi16(r_xmm5, *((__m256i*) & tab_i_26_256[0]));
	r_xmm1 = _mm256_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	r_xmm7 = _mm256_shuffle_epi32(r_xmm4, 0x55);
	r_xmm6 = _mm256_madd_epi16(r_xmm6, *((__m256i*) & tab_i_26_256[16]));
	r_xmm0 = _mm256_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm256_shuffle_epi32(r_xmm4, 0xff);
	r_xmm2 = _mm256_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm256_madd_epi16(r_xmm7, *((__m256i*) & tab_i_26_256[32]));
	r_xmm0 = _mm256_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm256_srai_epi32(r_xmm2, SHIFT_INV_ROW);
	r_xmm5 = _mm256_add_epi32(r_xmm5, *((__m256i*) round_inv_row_256));
	r_xmm4 = _mm256_madd_epi16(r_xmm4, *((__m256i*) & tab_i_26_256[48]));
	r_xmm5 = _mm256_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm256_srai_epi32(r_xmm0, SHIFT_INV_ROW);
	r_xmm2 = _mm256_shuffle_epi32(r_xmm2, 0x1b);
	__m256i row4 = _mm256_packs_epi32(r_xmm0, r_xmm2);
	if (4 >= NR) row4 = _mm256_setzero_si256();
	r_xmm4 = _mm256_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm256_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm256_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm256_srai_epi32(r_xmm6, SHIFT_INV_ROW);
	r_xmm4 = _mm256_srai_epi32(r_xmm4, SHIFT_INV_ROW);
	r_xmm6 = _mm256_shuffle_epi32(r_xmm6, 0x1b);
	__m256i row6 = _mm256_packs_epi32(r_xmm4, r_xmm6);
	if (6 >= NR) row6 = _mm256_setzero_si256();
	// /////////////////////////////
	// //////////Row 4 And row 2
	// ////////////////////////////
	r_xmm0 = a3;
	r_xmm4 = a1;
	r_xmm0 = _mm256_shufflelo_epi16(r_xmm0, 0xd8);
	r_xmm1 = _mm256_shuffle_epi32(r_xmm0, 0);
	r_xmm1 = _mm256_madd_epi16(r_xmm1, *((__m256i*) & tab_i_35_256[0]));
	r_xmm3 = _mm256_shuffle_epi32(r_xmm0, 0x55);
	r_xmm0 = _mm256_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm256_madd_epi16(r_xmm3, *((__m256i*) & tab_i_35_256[32]));
	r_xmm2 = _mm256_shuffle_epi32(r_xmm0, 0xaa);
	r_xmm0 = _mm256_shuffle_epi32(r_xmm0, 0xff);
	r_xmm2 = _mm256_madd_epi16(r_xmm2, *((__m256i*) & tab_i_35_256[16]));
	r_xmm4 = _mm256_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm256_add_epi32(r_xmm1, *((__m256i*) round_inv_row_256));
	r_xmm4 = _mm256_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm256_madd_epi16(r_xmm0, *((__m256i*) & tab_i_35_256[48]));
	r_xmm5 = _mm256_shuffle_epi32(r_xmm4, 0);
	r_xmm6 = _mm256_shuffle_epi32(r_xmm4, 0xaa);
	r_xmm5 = _mm256_madd_epi16(r_xmm5, *((__m256i*) & tab_i_17_256[0]));
	r_xmm1 = _mm256_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	r_xmm7 = _mm256_shuffle_epi32(r_xmm4, 0x55);
	r_xmm6 = _mm256_madd_epi16(r_xmm6, *((__m256i*) & tab_i_17_256[16]));
	r_xmm0 = _mm256_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm256_shuffle_epi32(r_xmm4, 0xff);
	r_xmm2 = _mm256_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm256_madd_epi16(r_xmm7, *((__m256i*) & tab_i_17_256[32]));
	r_xmm0 = _mm256_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm256_srai_epi32(r_xmm2, SHIFT_INV_ROW);
	r_xmm5 = _mm256_add_epi32(r_xmm5, *((__m256i*) round_inv_row_256));
	r_xmm4 = _mm256_madd_epi16(r_xmm4, *((__m256i*) & tab_i_17_256[48]));
	r_xmm5 = _mm256_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm256_srai_epi32(r_xmm0, SHIFT_INV_ROW);
	r_xmm2 = _mm256_shuffle_epi32(r_xmm2, 0x1b);
	__m256i row3 = _mm256_packs_epi32(r_xmm0, r_xmm2);
	if (3 >= NR) row3 = _mm256_setzero_si256();
	r_xmm4 = _mm256_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm256_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm256_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm256_srai_epi32(r_xmm6, SHIFT_INV_ROW);
	r_xmm4 = _mm256_srai_epi32(r_xmm4, SHIFT_INV_ROW);
	r_xmm6 = _mm256_shuffle_epi32(r_xmm6, 0x1b);
	__m256i row1 = _mm256_packs_epi32(r_xmm4, r_xmm6);
	if (1 >= NR) row1 = _mm256_setzero_si256();
	// /////////////////////////////
	// //////////Row 6 And row 8
	// ////////////////////////////
	r_xmm0 = a5;
	r_xmm4 = a7;
	r_xmm0 = _mm256_shufflelo_epi16(r_xmm0, 0xd8);
	r_xmm1 = _mm256_shuffle_epi32(r_xmm0, 0);
	r_xmm1 = _mm256_madd_epi16(r_xmm1, *((__m256i*) & tab_i_35_256[0]));
	r_xmm3 = _mm256_shuffle_epi32(r_xmm0, 0x55);
	r_xmm0 = _mm256_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm256_madd_epi16(r_xmm3, *((__m256i*) & tab_i_35_256[32]));
	r_xmm2 = _mm256_shuffle_epi32(r_xmm0, 0xaa);
	r_xmm0 = _mm256_shuffle_epi32(r_xmm0, 0xff);
	r_xmm2 = _mm256_madd_epi16(r_xmm2, *((__m256i*) & tab_i_35_256[16]));
	r_xmm4 = _mm256_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm256_add_epi32(r_xmm1, *((__m256i*) round_inv_row_256));
	r_xmm4 = _mm256_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm256_madd_epi16(r_xmm0, *((__m256i*) & tab_i_35_256[48]));
	r_xmm5 = _mm256_shuffle_epi32(r_xmm4, 0);
	r_xmm6 = _mm256_shuffle_epi32(r_xmm4, 0xaa);
	r_xmm5 = _mm256_madd_epi16(r_xmm5, *((__m256i*) & tab_i_17_256[0]));
	r_xmm1 = _mm256_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	r_xmm7 = _mm256_shuffle_epi32(r_xmm4, 0x55);
	r_xmm6 = _mm256_madd_epi16(r_xmm6, *((__m256i*) & tab_i_17_256[16]));
	r_xmm0 = _mm256_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm256_shuffle_epi32(r_xmm4, 0xff);
	r_xmm2 = _mm256_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm256_madd_epi16(r_xmm7, *((__m256i*) & tab_i_17_256[32]));
	r_xmm0 = _mm256_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm256_srai_epi32(r_xmm2, SHIFT_INV_ROW);
	r_xmm5 = _mm256_add_epi32(r_xmm5, *((__m256i*) round_inv_row_256));
	r_xmm4 = _mm256_madd_epi16(r_xmm4, *((__m256i*) & tab_i_17_256[48]));
	r_xmm5 = _mm256_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm256_srai_epi32(r_xmm0, SHIFT_INV_ROW);
	r_xmm2 = _mm256_shuffle_epi32(r_xmm2, 0x1b);
	__m256i row5 = _mm256_packs_epi32(r_xmm0, r_xmm2);
	if (5 >= NR) row5 = _mm256_setzero_si256();
	r_xmm4 = _mm256_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm256_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm256_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm256_srai_epi32(r_xmm6, SHIFT_INV_ROW);
	r_xmm4 = _mm256_srai_epi32(r_xmm4, SHIFT_INV_ROW);
	r_xmm6 = _mm256_shuffle_epi32(r_xmm6, 0x1b);
	__m256i row7 = _mm256_packs_epi32(r_xmm4, r_xmm6);
	if (7 >= NR) row7 = _mm256_setzero_si256();
	r_xmm1 = _mm256_loadu_si256((__m256i*) tg_3_16_256);
	r_xmm2 = row5;
	r_xmm3 = row3;
	r_xmm0 = _mm256_mulhi_epi16(row5, r_xmm1);
	r_xmm1 = _mm256_mulhi_epi16(r_xmm1, r_xmm3);
	r_xmm5 = _mm256_loadu_si256((__m256i*) tg_1_16_256);
	r_xmm6 = row7;
	r_xmm4 = _mm256_mulhi_epi16(row7, r_xmm5);
	r_xmm0 = _mm256_adds_epi16(r_xmm0, r_xmm2);
	r_xmm5 = _mm256_mulhi_epi16(r_xmm5, row1);
	r_xmm1 = _mm256_adds_epi16(r_xmm1, r_xmm3);
	r_xmm7 = row6;
	r_xmm0 = _mm256_adds_epi16(r_xmm0, r_xmm3);
	r_xmm3 = _mm256_loadu_si256((__m256i*) tg_2_16_256);
	r_xmm2 = _mm256_subs_epi16(r_xmm2, r_xmm1);
	r_xmm7 = _mm256_mulhi_epi16(r_xmm7, r_xmm3);
	r_xmm1 = r_xmm0;
	r_xmm3 = _mm256_mulhi_epi16(r_xmm3, row2);
	r_xmm5 = _mm256_subs_epi16(r_xmm5, r_xmm6);
	r_xmm4 = _mm256_adds_epi16(r_xmm4, row1);
	r_xmm0 = _mm256_adds_epi16(r_xmm0, r_xmm4);
	r_xmm0 = _mm256_adds_epi16(r_xmm0, *((__m256i*) one_corr_256));
	r_xmm4 = _mm256_subs_epi16(r_xmm4, r_xmm1);
	r_xmm6 = r_xmm5;
	r_xmm5 = _mm256_subs_epi16(r_xmm5, r_xmm2);
	r_xmm5 = _mm256_adds_epi16(r_xmm5, *((__m256i*) one_corr_256));
	r_xmm6 = _mm256_adds_epi16(r_xmm6, r_xmm2);
	__m256i temp7 = r_xmm0;
	r_xmm1 = r_xmm4;
	r_xmm0 = _mm256_load_si256((__m256i*) cos_4_16_256);
	r_xmm4 = _mm256_adds_epi16(r_xmm4, r_xmm5);
	r_xmm2 = _mm256_load_si256((__m256i*) cos_4_16_256);
	r_xmm2 = _mm256_mulhi_epi16(r_xmm2, r_xmm4);
	__m256i temp3 = r_xmm6;
	r_xmm1 = _mm256_subs_epi16(r_xmm1, r_xmm5);
	r_xmm7 = _mm256_adds_epi16(r_xmm7, row2);
	r_xmm3 = _mm256_subs_epi16(r_xmm3, row6);
	r_xmm6 = row0;
	r_xmm0 = _mm256_mulhi_epi16(r_xmm0, r_xmm1);
	r_xmm5 = row4;
	r_xmm5 = _mm256_adds_epi16(r_xmm5, r_xmm6);
	r_xmm6 = _mm256_subs_epi16(r_xmm6, row4);
	r_xmm4 = _mm256_adds_epi16(r_xmm4, r_xmm2);
	r_xmm4 = _mm256_or_si256(r_xmm4, *((__m256i*) one_corr_256));
	r_xmm0 = _mm256_adds_epi16(r_xmm0, r_xmm1);
	r_xmm0 = _mm256_or_si256(r_xmm0, *((__m256i*) one_corr_256));
	r_xmm2 = r_xmm5;
	r_xmm5 = _mm256_adds_epi16(r_xmm5, r_xmm7);
	r_xmm1 = r_xmm6;
	r_xmm5 = _mm256_adds_epi16(r_xmm5, *((__m256i*) round_inv_col_256));
	r_xmm2 = _mm256_subs_epi16(r_xmm2, r_xmm7);
	r_xmm7 = temp7;
	r_xmm6 = _mm256_adds_epi16(r_xmm6, r_xmm3);
	r_xmm6 = _mm256_adds_epi16(r_xmm6, *((__m256i*) round_inv_col_256));
	r_xmm7 = _mm256_adds_epi16(r_xmm7, r_xmm5);
	r_xmm7 = _mm256_srai_epi16(r_xmm7, SHIFT_INV_COL);
	r_xmm1 = _mm256_subs_epi16(r_xmm1, r_xmm3);
	r_xmm1 = _mm256_adds_epi16(r_xmm1, *((__m256i*) round_inv_corr_256));
	r_xmm3 = r_xmm6;
	r_xmm2 = _mm256_adds_epi16(r_xmm2, *((__m256i*) round_inv_corr_256));
	r_xmm6 = _mm256_adds_epi16(r_xmm6, r_xmm4);

	__m256i vadd = _mm256_set1_epi16(addVal);
	r_xmm7 = _mm256_adds_epi16(r_xmm7, vadd);

	r_xmm6 = _mm256_srai_epi16(r_xmm6, SHIFT_INV_COL);

	r_xmm6 = _mm256_adds_epi16(r_xmm6, vadd);
	r_xmm6 = _mm256_packus_epi16(r_xmm7, r_xmm6);

	r_xmm7 = r_xmm1;
	r_xmm1 = _mm256_adds_epi16(r_xmm1, r_xmm0);

	r_xmm1 = _mm256_srai_epi16(r_xmm1, SHIFT_INV_COL);

	BYTE itemp[32];
	_mm256_storeu_si256((__m256i*) (&itemp[0]), r_xmm6);
	memcpy(dst, &itemp[0], 8);
	memcpy(dst + 8, &itemp[16], 8);
	dst += stride;
	memcpy(dst, &itemp[8], 8);
	memcpy(dst + 8, &itemp[24], 8);
	dst += stride;

	r_xmm6 = temp3;
	r_xmm7 = _mm256_subs_epi16(r_xmm7, r_xmm0);
	r_xmm7 = _mm256_srai_epi16(r_xmm7, SHIFT_INV_COL);

	r_xmm1 = _mm256_adds_epi16(r_xmm1, vadd);

	r_xmm5 = _mm256_subs_epi16(r_xmm5, temp7);
	r_xmm5 = _mm256_srai_epi16(r_xmm5, SHIFT_INV_COL);

	r_xmm5 = _mm256_adds_epi16(r_xmm5, vadd);

	r_xmm3 = _mm256_subs_epi16(r_xmm3, r_xmm4);
	r_xmm6 = _mm256_adds_epi16(r_xmm6, r_xmm2);
	r_xmm2 = _mm256_subs_epi16(r_xmm2, temp3);
	r_xmm6 = _mm256_srai_epi16(r_xmm6, SHIFT_INV_COL);
	r_xmm2 = _mm256_srai_epi16(r_xmm2, SHIFT_INV_COL);

	r_xmm6 = _mm256_adds_epi16(r_xmm6, vadd);
	r_xmm6 = _mm256_packus_epi16(r_xmm1, r_xmm6);

	r_xmm3 = _mm256_srai_epi16(r_xmm3, SHIFT_INV_COL);

	r_xmm2 = _mm256_adds_epi16(r_xmm2, vadd);

	r_xmm7 = _mm256_adds_epi16(r_xmm7, vadd);

	r_xmm7 = _mm256_packus_epi16(r_xmm2, r_xmm7);

	_mm256_storeu_si256((__m256i*) (&itemp[0]), r_xmm6);
	memcpy(dst, &itemp[0], 8);
	memcpy(dst + 8, &itemp[16], 8);
	dst += stride;
	memcpy(dst, &itemp[8], 8);
	memcpy(dst + 8, &itemp[24], 8);
	dst += stride;

	_mm256_storeu_si256((__m256i*) (&itemp[0]), r_xmm7);
	memcpy(dst, &itemp[0], 8);
	memcpy(dst + 8, &itemp[16], 8);
	dst += stride;
	memcpy(dst, &itemp[8], 8);
	memcpy(dst + 8, &itemp[24], 8);
	dst += stride;

	r_xmm3 = _mm256_adds_epi16(r_xmm3, vadd);
	r_xmm3 = _mm256_packus_epi16(r_xmm3, r_xmm5);

	_mm256_storeu_si256((__m256i*) (&itemp[0]), r_xmm3);
	memcpy(dst, &itemp[0], 8);
	memcpy(dst + 8, &itemp[16], 8);
	dst += stride;
	memcpy(dst, &itemp[8], 8);
	memcpy(dst + 8, &itemp[24], 8);
	dst += stride;

}
#if defined(__GNUC__) || defined(__clang__)
//AVX-512 (F+BW) inverse DCT for four horizontally adjacent 8x8 blocks (two block pairs, 32x8 pixels), generated
//from the AVX2 two-block version by widening every 128-bit-lane operation to four lanes. Lane k holds block k, so
//each block goes through exactly the same arithmetic as in the AVX2 code and the output is bit-exact.
#define VMX_AVX512_FN __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq")))
#define VMX_B4(p) _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)(p)))
#define VMX_LOAD4ROWS(s, k) _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512( \
	_mm_loadu_si128((const __m128i*)&(s)[k])), _mm_loadu_si128((const __m128i*)&(s)[64 + (k)]), 1), \
	_mm_loadu_si128((const __m128i*)&(s)[128 + (k)]), 2), _mm_loadu_si128((const __m128i*)&(s)[192 + (k)]), 3)
//Lane k holds [block k row i (8 bytes), block k row i+1 (8 bytes)]; write row i and row i+1 of all four blocks.
#define VMX_STORE2ROWS_512(x) { \
	__m512i t_ = _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), (x)); \
	_mm256_storeu_si256((__m256i*)dst, _mm512_castsi512_si256(t_)); dst += stride; \
	_mm256_storeu_si256((__m256i*)dst, _mm512_extracti64x4_epi64(t_, 1)); dst += stride; }

template<int NR>
VMX_AVX512_FN static inline __attribute__((always_inline)) void VMX_IDCT512_Tail(__m512i a0, __m512i a1, __m512i a2, __m512i a3, __m512i a4, __m512i a5, __m512i a6, __m512i a7, unsigned short* matrix, BYTE* dst, int stride, short addVal) {
	if (2 >= NR) { a2 = _mm512_setzero_si512(); a3 = _mm512_setzero_si512(); }
	if (4 >= NR) { a4 = _mm512_setzero_si512(); a5 = _mm512_setzero_si512(); a6 = _mm512_setzero_si512(); a7 = _mm512_setzero_si512(); }
	//load quant
	__m512i c0 = VMX_B4(&matrix[0]);
	__m512i c1 = VMX_B4(&matrix[16]);
	__m512i c2 = VMX_B4(&matrix[32]);
	__m512i c3 = VMX_B4(&matrix[48]);
	__m512i c4 = VMX_B4(&matrix[64]);
	__m512i c5 = VMX_B4(&matrix[80]);
	__m512i c6 = VMX_B4(&matrix[96]);
	__m512i c7 = VMX_B4(&matrix[112]);

	//multiply
	a0 = _mm512_mullo_epi16(a0, c0);
	a1 = _mm512_mullo_epi16(a1, c1);
	a2 = _mm512_mullo_epi16(a2, c2);
	a3 = _mm512_mullo_epi16(a3, c3);
	a4 = _mm512_mullo_epi16(a4, c4);
	a5 = _mm512_mullo_epi16(a5, c5);
	a6 = _mm512_mullo_epi16(a6, c6);
	a7 = _mm512_mullo_epi16(a7, c7);

	//shift
	a0 = _mm512_srai_epi16(a0, 4);
	a1 = _mm512_srai_epi16(a1, 4);
	a2 = _mm512_srai_epi16(a2, 4);
	a3 = _mm512_srai_epi16(a3, 4);
	a4 = _mm512_srai_epi16(a4, 4);
	a5 = _mm512_srai_epi16(a5, 4);
	a6 = _mm512_srai_epi16(a6, 4);
	a7 = _mm512_srai_epi16(a7, 4);

	// /////////////////////////////
	// //////////Row 1 And row 3
	// ////////////////////////////
	__m512i r_xmm0 = a0;
	__m512i r_xmm4 = a2;
	r_xmm0 = _mm512_shufflelo_epi16(r_xmm0, 0xd8);
	__m512i r_xmm1 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0));
	r_xmm1 = _mm512_madd_epi16(r_xmm1, VMX_B4(&tab_i_04_256[0]));
	__m512i r_xmm3 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0x55));
	r_xmm0 = _mm512_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm512_madd_epi16(r_xmm3, VMX_B4(&tab_i_04_256[32]));
	__m512i r_xmm2 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0xaa));
	r_xmm0 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0xff));
	r_xmm2 = _mm512_madd_epi16(r_xmm2, VMX_B4(&tab_i_04_256[16]));
	r_xmm4 = _mm512_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm512_add_epi32(r_xmm1, VMX_B4(round_inv_row_256));
	r_xmm4 = _mm512_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm512_madd_epi16(r_xmm0, VMX_B4(&tab_i_04_256[48]));
	__m512i r_xmm5 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0));
	__m512i r_xmm6 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0xaa));
	r_xmm5 = _mm512_madd_epi16(r_xmm5, VMX_B4(&tab_i_26_256[0]));
	r_xmm1 = _mm512_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	__m512i r_xmm7 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0x55));
	r_xmm6 = _mm512_madd_epi16(r_xmm6, VMX_B4(&tab_i_26_256[16]));
	r_xmm0 = _mm512_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0xff));
	r_xmm2 = _mm512_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm512_madd_epi16(r_xmm7, VMX_B4(&tab_i_26_256[32]));
	r_xmm0 = _mm512_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm512_srai_epi32(r_xmm2, SHIFT_INV_ROW);
	r_xmm5 = _mm512_add_epi32(r_xmm5, VMX_B4(round_inv_row_256));
	r_xmm4 = _mm512_madd_epi16(r_xmm4, VMX_B4(&tab_i_26_256[48]));
	r_xmm5 = _mm512_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm512_srai_epi32(r_xmm0, SHIFT_INV_ROW);
	r_xmm2 = _mm512_shuffle_epi32(r_xmm2, (_MM_PERM_ENUM)(0x1b));
	__m512i row0 = _mm512_packs_epi32(r_xmm0, r_xmm2);
	r_xmm4 = _mm512_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm512_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm512_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm512_srai_epi32(r_xmm6, SHIFT_INV_ROW);
	r_xmm4 = _mm512_srai_epi32(r_xmm4, SHIFT_INV_ROW);
	r_xmm6 = _mm512_shuffle_epi32(r_xmm6, (_MM_PERM_ENUM)(0x1b));
	__m512i row2 = _mm512_packs_epi32(r_xmm4, r_xmm6);
	if (2 >= NR) row2 = _mm512_setzero_si512();
	// /////////////////////////////
	// //////////Row 5 And row 7
	// ////////////////////////////
	r_xmm0 = a4;
	r_xmm4 = a6;
	r_xmm0 = _mm512_shufflelo_epi16(r_xmm0, 0xd8);
	r_xmm1 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0));
	r_xmm1 = _mm512_madd_epi16(r_xmm1, VMX_B4(&tab_i_04_256[0]));
	r_xmm3 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0x55));
	r_xmm0 = _mm512_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm512_madd_epi16(r_xmm3, VMX_B4(&tab_i_04_256[32]));
	r_xmm2 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0xaa));
	r_xmm0 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0xff));
	r_xmm2 = _mm512_madd_epi16(r_xmm2, VMX_B4(&tab_i_04_256[16]));
	r_xmm4 = _mm512_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm512_add_epi32(r_xmm1, VMX_B4(round_inv_row_256));
	r_xmm4 = _mm512_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm512_madd_epi16(r_xmm0, VMX_B4(&tab_i_04_256[48]));
	r_xmm5 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0));
	r_xmm6 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0xaa));
	r_xmm5 = _mm512_madd_epi16(r_xmm5, VMX_B4(&tab_i_26_256[0]));
	r_xmm1 = _mm512_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	r_xmm7 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0x55));
	r_xmm6 = _mm512_madd_epi16(r_xmm6, VMX_B4(&tab_i_26_256[16]));
	r_xmm0 = _mm512_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0xff));
	r_xmm2 = _mm512_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm512_madd_epi16(r_xmm7, VMX_B4(&tab_i_26_256[32]));
	r_xmm0 = _mm512_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm512_srai_epi32(r_xmm2, SHIFT_INV_ROW);
	r_xmm5 = _mm512_add_epi32(r_xmm5, VMX_B4(round_inv_row_256));
	r_xmm4 = _mm512_madd_epi16(r_xmm4, VMX_B4(&tab_i_26_256[48]));
	r_xmm5 = _mm512_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm512_srai_epi32(r_xmm0, SHIFT_INV_ROW);
	r_xmm2 = _mm512_shuffle_epi32(r_xmm2, (_MM_PERM_ENUM)(0x1b));
	__m512i row4 = _mm512_packs_epi32(r_xmm0, r_xmm2);
	if (4 >= NR) row4 = _mm512_setzero_si512();
	r_xmm4 = _mm512_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm512_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm512_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm512_srai_epi32(r_xmm6, SHIFT_INV_ROW);
	r_xmm4 = _mm512_srai_epi32(r_xmm4, SHIFT_INV_ROW);
	r_xmm6 = _mm512_shuffle_epi32(r_xmm6, (_MM_PERM_ENUM)(0x1b));
	__m512i row6 = _mm512_packs_epi32(r_xmm4, r_xmm6);
	if (6 >= NR) row6 = _mm512_setzero_si512();
	// /////////////////////////////
	// //////////Row 4 And row 2
	// ////////////////////////////
	r_xmm0 = a3;
	r_xmm4 = a1;
	r_xmm0 = _mm512_shufflelo_epi16(r_xmm0, 0xd8);
	r_xmm1 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0));
	r_xmm1 = _mm512_madd_epi16(r_xmm1, VMX_B4(&tab_i_35_256[0]));
	r_xmm3 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0x55));
	r_xmm0 = _mm512_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm512_madd_epi16(r_xmm3, VMX_B4(&tab_i_35_256[32]));
	r_xmm2 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0xaa));
	r_xmm0 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0xff));
	r_xmm2 = _mm512_madd_epi16(r_xmm2, VMX_B4(&tab_i_35_256[16]));
	r_xmm4 = _mm512_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm512_add_epi32(r_xmm1, VMX_B4(round_inv_row_256));
	r_xmm4 = _mm512_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm512_madd_epi16(r_xmm0, VMX_B4(&tab_i_35_256[48]));
	r_xmm5 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0));
	r_xmm6 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0xaa));
	r_xmm5 = _mm512_madd_epi16(r_xmm5, VMX_B4(&tab_i_17_256[0]));
	r_xmm1 = _mm512_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	r_xmm7 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0x55));
	r_xmm6 = _mm512_madd_epi16(r_xmm6, VMX_B4(&tab_i_17_256[16]));
	r_xmm0 = _mm512_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0xff));
	r_xmm2 = _mm512_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm512_madd_epi16(r_xmm7, VMX_B4(&tab_i_17_256[32]));
	r_xmm0 = _mm512_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm512_srai_epi32(r_xmm2, SHIFT_INV_ROW);
	r_xmm5 = _mm512_add_epi32(r_xmm5, VMX_B4(round_inv_row_256));
	r_xmm4 = _mm512_madd_epi16(r_xmm4, VMX_B4(&tab_i_17_256[48]));
	r_xmm5 = _mm512_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm512_srai_epi32(r_xmm0, SHIFT_INV_ROW);
	r_xmm2 = _mm512_shuffle_epi32(r_xmm2, (_MM_PERM_ENUM)(0x1b));
	__m512i row3 = _mm512_packs_epi32(r_xmm0, r_xmm2);
	if (3 >= NR) row3 = _mm512_setzero_si512();
	r_xmm4 = _mm512_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm512_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm512_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm512_srai_epi32(r_xmm6, SHIFT_INV_ROW);
	r_xmm4 = _mm512_srai_epi32(r_xmm4, SHIFT_INV_ROW);
	r_xmm6 = _mm512_shuffle_epi32(r_xmm6, (_MM_PERM_ENUM)(0x1b));
	__m512i row1 = _mm512_packs_epi32(r_xmm4, r_xmm6);
	if (1 >= NR) row1 = _mm512_setzero_si512();
	// /////////////////////////////
	// //////////Row 6 And row 8
	// ////////////////////////////
	r_xmm0 = a5;
	r_xmm4 = a7;
	r_xmm0 = _mm512_shufflelo_epi16(r_xmm0, 0xd8);
	r_xmm1 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0));
	r_xmm1 = _mm512_madd_epi16(r_xmm1, VMX_B4(&tab_i_35_256[0]));
	r_xmm3 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0x55));
	r_xmm0 = _mm512_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm512_madd_epi16(r_xmm3, VMX_B4(&tab_i_35_256[32]));
	r_xmm2 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0xaa));
	r_xmm0 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0xff));
	r_xmm2 = _mm512_madd_epi16(r_xmm2, VMX_B4(&tab_i_35_256[16]));
	r_xmm4 = _mm512_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm512_add_epi32(r_xmm1, VMX_B4(round_inv_row_256));
	r_xmm4 = _mm512_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm512_madd_epi16(r_xmm0, VMX_B4(&tab_i_35_256[48]));
	r_xmm5 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0));
	r_xmm6 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0xaa));
	r_xmm5 = _mm512_madd_epi16(r_xmm5, VMX_B4(&tab_i_17_256[0]));
	r_xmm1 = _mm512_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	r_xmm7 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0x55));
	r_xmm6 = _mm512_madd_epi16(r_xmm6, VMX_B4(&tab_i_17_256[16]));
	r_xmm0 = _mm512_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0xff));
	r_xmm2 = _mm512_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm512_madd_epi16(r_xmm7, VMX_B4(&tab_i_17_256[32]));
	r_xmm0 = _mm512_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm512_srai_epi32(r_xmm2, SHIFT_INV_ROW);
	r_xmm5 = _mm512_add_epi32(r_xmm5, VMX_B4(round_inv_row_256));
	r_xmm4 = _mm512_madd_epi16(r_xmm4, VMX_B4(&tab_i_17_256[48]));
	r_xmm5 = _mm512_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm512_srai_epi32(r_xmm0, SHIFT_INV_ROW);
	r_xmm2 = _mm512_shuffle_epi32(r_xmm2, (_MM_PERM_ENUM)(0x1b));
	__m512i row5 = _mm512_packs_epi32(r_xmm0, r_xmm2);
	if (5 >= NR) row5 = _mm512_setzero_si512();
	r_xmm4 = _mm512_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm512_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm512_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm512_srai_epi32(r_xmm6, SHIFT_INV_ROW);
	r_xmm4 = _mm512_srai_epi32(r_xmm4, SHIFT_INV_ROW);
	r_xmm6 = _mm512_shuffle_epi32(r_xmm6, (_MM_PERM_ENUM)(0x1b));
	__m512i row7 = _mm512_packs_epi32(r_xmm4, r_xmm6);
	if (7 >= NR) row7 = _mm512_setzero_si512();
	r_xmm1 = VMX_B4(tg_3_16_256);
	r_xmm2 = row5;
	r_xmm3 = row3;
	r_xmm0 = _mm512_mulhi_epi16(row5, r_xmm1);
	r_xmm1 = _mm512_mulhi_epi16(r_xmm1, r_xmm3);
	r_xmm5 = VMX_B4(tg_1_16_256);
	r_xmm6 = row7;
	r_xmm4 = _mm512_mulhi_epi16(row7, r_xmm5);
	r_xmm0 = _mm512_adds_epi16(r_xmm0, r_xmm2);
	r_xmm5 = _mm512_mulhi_epi16(r_xmm5, row1);
	r_xmm1 = _mm512_adds_epi16(r_xmm1, r_xmm3);
	r_xmm7 = row6;
	r_xmm0 = _mm512_adds_epi16(r_xmm0, r_xmm3);
	r_xmm3 = VMX_B4(tg_2_16_256);
	r_xmm2 = _mm512_subs_epi16(r_xmm2, r_xmm1);
	r_xmm7 = _mm512_mulhi_epi16(r_xmm7, r_xmm3);
	r_xmm1 = r_xmm0;
	r_xmm3 = _mm512_mulhi_epi16(r_xmm3, row2);
	r_xmm5 = _mm512_subs_epi16(r_xmm5, r_xmm6);
	r_xmm4 = _mm512_adds_epi16(r_xmm4, row1);
	r_xmm0 = _mm512_adds_epi16(r_xmm0, r_xmm4);
	r_xmm0 = _mm512_adds_epi16(r_xmm0, VMX_B4(one_corr_256));
	r_xmm4 = _mm512_subs_epi16(r_xmm4, r_xmm1);
	r_xmm6 = r_xmm5;
	r_xmm5 = _mm512_subs_epi16(r_xmm5, r_xmm2);
	r_xmm5 = _mm512_adds_epi16(r_xmm5, VMX_B4(one_corr_256));
	r_xmm6 = _mm512_adds_epi16(r_xmm6, r_xmm2);
	__m512i temp7 = r_xmm0;
	r_xmm1 = r_xmm4;
	r_xmm0 = VMX_B4(cos_4_16_256);
	r_xmm4 = _mm512_adds_epi16(r_xmm4, r_xmm5);
	r_xmm2 = VMX_B4(cos_4_16_256);
	r_xmm2 = _mm512_mulhi_epi16(r_xmm2, r_xmm4);
	__m512i temp3 = r_xmm6;
	r_xmm1 = _mm512_subs_epi16(r_xmm1, r_xmm5);
	r_xmm7 = _mm512_adds_epi16(r_xmm7, row2);
	r_xmm3 = _mm512_subs_epi16(r_xmm3, row6);
	r_xmm6 = row0;
	r_xmm0 = _mm512_mulhi_epi16(r_xmm0, r_xmm1);
	r_xmm5 = row4;
	r_xmm5 = _mm512_adds_epi16(r_xmm5, r_xmm6);
	r_xmm6 = _mm512_subs_epi16(r_xmm6, row4);
	r_xmm4 = _mm512_adds_epi16(r_xmm4, r_xmm2);
	r_xmm4 = _mm512_or_si512(r_xmm4, VMX_B4(one_corr_256));
	r_xmm0 = _mm512_adds_epi16(r_xmm0, r_xmm1);
	r_xmm0 = _mm512_or_si512(r_xmm0, VMX_B4(one_corr_256));
	r_xmm2 = r_xmm5;
	r_xmm5 = _mm512_adds_epi16(r_xmm5, r_xmm7);
	r_xmm1 = r_xmm6;
	r_xmm5 = _mm512_adds_epi16(r_xmm5, VMX_B4(round_inv_col_256));
	r_xmm2 = _mm512_subs_epi16(r_xmm2, r_xmm7);
	r_xmm7 = temp7;
	r_xmm6 = _mm512_adds_epi16(r_xmm6, r_xmm3);
	r_xmm6 = _mm512_adds_epi16(r_xmm6, VMX_B4(round_inv_col_256));
	r_xmm7 = _mm512_adds_epi16(r_xmm7, r_xmm5);
	r_xmm7 = _mm512_srai_epi16(r_xmm7, SHIFT_INV_COL);
	r_xmm1 = _mm512_subs_epi16(r_xmm1, r_xmm3);
	r_xmm1 = _mm512_adds_epi16(r_xmm1, VMX_B4(round_inv_corr_256));
	r_xmm3 = r_xmm6;
	r_xmm2 = _mm512_adds_epi16(r_xmm2, VMX_B4(round_inv_corr_256));
	r_xmm6 = _mm512_adds_epi16(r_xmm6, r_xmm4);

	__m512i vadd = _mm512_set1_epi16(addVal);
	r_xmm7 = _mm512_adds_epi16(r_xmm7, vadd);

	r_xmm6 = _mm512_srai_epi16(r_xmm6, SHIFT_INV_COL);

	r_xmm6 = _mm512_adds_epi16(r_xmm6, vadd);
	r_xmm6 = _mm512_packus_epi16(r_xmm7, r_xmm6);

	r_xmm7 = r_xmm1;
	r_xmm1 = _mm512_adds_epi16(r_xmm1, r_xmm0);

	r_xmm1 = _mm512_srai_epi16(r_xmm1, SHIFT_INV_COL);

	VMX_STORE2ROWS_512(r_xmm6);

	r_xmm6 = temp3;
	r_xmm7 = _mm512_subs_epi16(r_xmm7, r_xmm0);
	r_xmm7 = _mm512_srai_epi16(r_xmm7, SHIFT_INV_COL);

	r_xmm1 = _mm512_adds_epi16(r_xmm1, vadd);

	r_xmm5 = _mm512_subs_epi16(r_xmm5, temp7);
	r_xmm5 = _mm512_srai_epi16(r_xmm5, SHIFT_INV_COL);

	r_xmm5 = _mm512_adds_epi16(r_xmm5, vadd);

	r_xmm3 = _mm512_subs_epi16(r_xmm3, r_xmm4);
	r_xmm6 = _mm512_adds_epi16(r_xmm6, r_xmm2);
	r_xmm2 = _mm512_subs_epi16(r_xmm2, temp3);
	r_xmm6 = _mm512_srai_epi16(r_xmm6, SHIFT_INV_COL);
	r_xmm2 = _mm512_srai_epi16(r_xmm2, SHIFT_INV_COL);

	r_xmm6 = _mm512_adds_epi16(r_xmm6, vadd);
	r_xmm6 = _mm512_packus_epi16(r_xmm1, r_xmm6);

	r_xmm3 = _mm512_srai_epi16(r_xmm3, SHIFT_INV_COL);

	r_xmm2 = _mm512_adds_epi16(r_xmm2, vadd);

	r_xmm7 = _mm512_adds_epi16(r_xmm7, vadd);

	r_xmm7 = _mm512_packus_epi16(r_xmm2, r_xmm7);

	VMX_STORE2ROWS_512(r_xmm6);

	VMX_STORE2ROWS_512(r_xmm7);

	r_xmm3 = _mm512_adds_epi16(r_xmm3, vadd);
	r_xmm3 = _mm512_packus_epi16(r_xmm3, r_xmm5);

	VMX_STORE2ROWS_512(r_xmm3);

}

VMX_AVX512_FN void VMX_ZIG_INVQUANTIZE_IDCT_8X8_512(short* src, unsigned short* matrix, BYTE* dst, int stride, short addVal) {

	//load 8x8x16x2
	__m512i a0 = VMX_LOAD4ROWS(src, 0);
	__m512i a1 = VMX_LOAD4ROWS(src, 8);
	__m512i a2 = VMX_LOAD4ROWS(src, 16);
	__m512i a3 = VMX_LOAD4ROWS(src, 24);
	__m512i a4 = VMX_LOAD4ROWS(src, 32);
	__m512i a5 = VMX_LOAD4ROWS(src, 40);
	__m512i a6 = VMX_LOAD4ROWS(src, 48);
	__m512i a7 = VMX_LOAD4ROWS(src, 56);

	//Inverse Zig Zag ~47 instructions. Around 40% faster than a loop
	__m512i v0 = _mm512_shuffle_epi8(a0, _mm512_broadcast_i32x4(_mm_set_epi8(7, 6, 15, 14, 9, 8, 5, 4, 13, 12, 11, 10, 3, 2, 1, 0))); //0,1,5,6,2,4,7,3
	__m512i v1 = _mm512_shuffle_epi8(a1, _mm512_broadcast_i32x4(_mm_set_epi8(7, 6, 3, 2, 15, 14, 13, 12, 11, 10, 9, 8, 1, 0, 5, 4))); //10,8,12,13,14,15,9,11
	__m512i v3 = _mm512_shuffle_epi8(a3, _mm512_broadcast_i32x4(_mm_set_epi8(9, 8, 7, 6, 13, 12, 3, 2, 11, 10, 5, 4, 15, 14, 1, 0))); //24,31,26,29,25,30,27,28

	//a0 0, 1, 5, 6, 14, 15, 27, 28, 
	a0 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x30)), v0, v1); //-,0,0,0,14,15,-,-
	a0 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0xC0)), a0, v3); //-,-,-,-,-,-,27,28

	__m512i v2 = _mm512_shuffle_epi8(a2, _mm512_broadcast_i32x4(_mm_set_epi8(5, 4, 13, 12, 9, 8, 1, 0, 3, 2, 15, 14, 7, 6, 11, 10))); //21,19,23,17,16,20,22,18
	__m512i v5 = _mm512_shuffle_epi8(a5, _mm512_broadcast_i32x4(_mm_set_epi8(7, 6, 3, 2, 11, 10, 13, 12, 15, 14, 5, 4, 9, 8, 1, 0))); //40,44,42,47,46,45,41,43

	//a2 3, 8, 12, 17, 25, 30, 41, 43,
	a2 = _mm512_bsrli_epi128(v0, 14); //3
	a2 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x30)), a2, v3); //25,30
	a2 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x6)), a2, v1); //8,12
	a2 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x8)), a2, v2); //-,-,-,17,-,-,-,-
	a2 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0xC0)), a2, v5); //-,-,-,-,-,-,41,43

	//v3 = _mm_shuffle_epi8(a3, _mm_set_epi8(-1, -1, 11, 10, 5, 4, 15, 14, 1, 0, -1, -1, -1, -1, -1, -1)); //-,-,-,24,31,26,29,-
	v3 = _mm512_bslli_epi128(v3, 6);
	__m512i v4 = _mm512_shuffle_epi8(a4, _mm512_broadcast_i32x4(_mm_set_epi8(13, 12, 3, 2, 5, 4, 15, 14, 1, 0, 11, 10, 9, 8, 7, 6))); //35,36,37,32,39,34,33,38

	//a1 2, 4, 7, 13, 16, 26, 29, 42,
	v0 = _mm512_bsrli_epi128(v0, 8); //2,4,7,3,0,0,0,0
	a1 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x8)), v0, v1); //13
	a1 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x10)), a1, v2); //-,-,-,-,16,-,-,-
	a1 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x60)), a1, v3); //-,-,-,-,-,26,29,-

	__m512i v6 = _mm512_shuffle_epi8(a6, _mm512_broadcast_i32x4(_mm_set_epi8(13, 12, 9, 8, -1, -1, 5, 4, 3, 2, 1, 0, -1, -1, -1, -1))); //-,-,48,49,50,-,52,54
	__m512i v7 = _mm512_shuffle_epi8(a7, _mm512_broadcast_i32x4(_mm_set_epi8(15, 14, 13, 12, 5, 4, 3, 2, 11, 10, 7, 6, 1, 0, 9, 8))); //60,56,59,61,57,58,62,63

	//a4 10, 19, 23, 32, 39, 45, 52, 54, 
	a4 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0xC0)), v1, v6); //10 + 52,54
	a4 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x6)), a4, v2); //-,19,23,-,-,-,-,-
	a4 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x18)), a4, v4); //32,39
	a4 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x20)), a4, v5); //45

	__m512i x6 = _mm512_shuffle_epi8(a6, _mm512_broadcast_i32x4(_mm_set_epi8(11, 10, 15, 14, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1))); //-,-,-,-,-,51,55,53

	//a3 9, 11, 18, 24, 31, 40, 44, 53, 
	a3 = _mm512_bsrli_epi128(v1, 12); //9,11,-,-,-,-,-,-
	a3 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x18)), a3, v3); //-,-,-,24,31,-,-,-
	a3 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x80)), a3, x6); //53

	//a7 35, 36, 48, 49, 57, 58, 62, 63 
	a7 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x3)), v7, v4); //-,-,-,-,57,58,62,63 + //35,36
	a7 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0xC)), a7, v6); //48,49

	//a6 21, 34, 37, 47, 50, 56, 59, 61,
	a6 = _mm512_bslli_epi128(v7, 8); //-,-,-,-,56,59,61
	a6 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x4)), a6, v4); //-,-,37,-,-,-,-,-
	a6 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x10)), a6, v6); //50
	a6 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x8)), a6, v5); //47
	a6 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x1)), a6, v2); //21

	v4 = _mm512_bsrli_epi128(v4, 8); //-,34,33,38,-,-,-,-

	//a5 20, 22, 33, 38, 46, 51, 55, 60,
	v2 = _mm512_bsrli_epi128(v2, 10);
	a5 = _mm512_bslli_epi128(v7, 14); //-,-,-,-,-,-,60
	a5 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0xC)), a5, v4); //33,38
	a5 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x3)), a5, v2); //20,22
	a5 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x10)), a5, v5); //46
	a5 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x60)), a5, x6); //51,55

	a6 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x2)), a6, v4); //34
	a3 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x4)), a3, v2); //18

	v5 = _mm512_bslli_epi128(v5, 10); //-,-,-,-,-,40,44,42
	a3 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x60)), a3, v5); //40,44
	a1 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x80)), a1, v5); //42


	__m512i o23 = _mm512_or_si512(a2, a3);
	__m512i o47 = _mm512_or_si512(_mm512_or_si512(a4, a5), _mm512_or_si512(a6, a7));
	if ((_mm512_test_epi64_mask(o47, o47) == 0)) {
		if ((_mm512_test_epi64_mask(o23, o23) == 0)) VMX_IDCT512_Tail<2>(a0, a1, a2, a3, a4, a5, a6, a7, matrix, dst, stride, addVal);
		else VMX_IDCT512_Tail<4>(a0, a1, a2, a3, a4, a5, a6, a7, matrix, dst, stride, addVal);
	} else VMX_IDCT512_Tail<8>(a0, a1, a2, a3, a4, a5, a6, a7, matrix, dst, stride, addVal);
}
#endif



//Rest of the IDCT after the de-zigzag. Coefficient rows NR-7 are known to be zero,
//so the compiler drops their work. Zero coefficient rows give zero row outputs (the row
//rounding is below the shift), so every NR gives the same result.
template<int NR>
static inline __attribute__((always_inline)) void VMX_IDCT256_16_Tail(__m256i a0, __m256i a1, __m256i a2, __m256i a3, __m256i a4, __m256i a5, __m256i a6, __m256i a7, unsigned short* matrix, BYTE* dst, int stride, short addVal);

void VMX_ZIG_INVQUANTIZE_IDCT_8X8_256_16(short* srca, short* srcb, unsigned short* matrix, BYTE* dst, int stride, short addVal) {

	//load 8x8x16x2
	__m256i a0 = _mm256_loadu2_m128i((__m128i*) & srcb[0], (__m128i*) & srca[0]);
	__m256i a1 = _mm256_loadu2_m128i((__m128i*) & srcb[8], (__m128i*) & srca[8]);
	__m256i a2 = _mm256_loadu2_m128i((__m128i*) & srcb[16], (__m128i*) & srca[16]);
	__m256i a3 = _mm256_loadu2_m128i((__m128i*) & srcb[24], (__m128i*) & srca[24]);
	__m256i a4 = _mm256_loadu2_m128i((__m128i*) & srcb[32], (__m128i*) & srca[32]);
	__m256i a5 = _mm256_loadu2_m128i((__m128i*) & srcb[40], (__m128i*) & srca[40]);
	__m256i a6 = _mm256_loadu2_m128i((__m128i*) & srcb[48], (__m128i*) & srca[48]);
	__m256i a7 = _mm256_loadu2_m128i((__m128i*) & srcb[56], (__m128i*) & srca[56]);

	//Inverse Zig Zag ~47 instructions. Around 40% faster than a loop
	__m256i v0 = _mm256_shuffle_epi8(a0, _mm256_set_epi8(7, 6, 15, 14, 9, 8, 5, 4, 13, 12, 11, 10, 3, 2, 1, 0, 7, 6, 15, 14, 9, 8, 5, 4, 13, 12, 11, 10, 3, 2, 1, 0)); //0,1,5,6,2,4,7,3
	__m256i v1 = _mm256_shuffle_epi8(a1, _mm256_set_epi8(7, 6, 3, 2, 15, 14, 13, 12, 11, 10, 9, 8, 1, 0, 5, 4, 7, 6, 3, 2, 15, 14, 13, 12, 11, 10, 9, 8, 1, 0, 5, 4)); //10,8,12,13,14,15,9,11
	__m256i v3 = _mm256_shuffle_epi8(a3, _mm256_set_epi8(9, 8, 7, 6, 13, 12, 3, 2, 11, 10, 5, 4, 15, 14, 1, 0, 9, 8, 7, 6, 13, 12, 3, 2, 11, 10, 5, 4, 15, 14, 1, 0)); //24,31,26,29,25,30,27,28

	//a0 0, 1, 5, 6, 14, 15, 27, 28, 
	a0 = _mm256_blend_epi16(v0, v1, 0x30); //-,0,0,0,14,15,-,-
	a0 = _mm256_blend_epi16(a0, v3, 0xC0); //-,-,-,-,-,-,27,28

	__m256i v2 = _mm256_shuffle_epi8(a2, _mm256_set_epi8(5, 4, 13, 12, 9, 8, 1, 0, 3, 2, 15, 14, 7, 6, 11, 10, 5, 4, 13, 12, 9, 8, 1, 0, 3, 2, 15, 14, 7, 6, 11, 10)); //21,19,23,17,16,20,22,18
	__m256i v5 = _mm256_shuffle_epi8(a5, _mm256_set_epi8(7, 6, 3, 2, 11, 10, 13, 12, 15, 14, 5, 4, 9, 8, 1, 0, 7, 6, 3, 2, 11, 10, 13, 12, 15, 14, 5, 4, 9, 8, 1, 0)); //40,44,42,47,46,45,41,43

	//a2 3, 8, 12, 17, 25, 30, 41, 43,
	a2 = _mm256_srli_si256(v0, 14); //3
	a2 = _mm256_blend_epi16(a2, v3, 0x30); //25,30
	a2 = _mm256_blend_epi16(a2, v1, 0x6); //8,12
	a2 = _mm256_blend_epi16(a2, v2, 0x8); //-,-,-,17,-,-,-,-
	a2 = _mm256_blend_epi16(a2, v5, 0xC0); //-,-,-,-,-,-,41,43

	//v3 = _mm_shuffle_epi8(a3, _mm_set_epi8(-1, -1, 11, 10, 5, 4, 15, 14, 1, 0, -1, -1, -1, -1, -1, -1)); //-,-,-,24,31,26,29,-
	v3 = _mm256_slli_si256(v3, 6);
	__m256i v4 = _mm256_shuffle_epi8(a4, _mm256_set_epi8(13, 12, 3, 2, 5, 4, 15, 14, 1, 0, 11, 10, 9, 8, 7, 6, 13, 12, 3, 2, 5, 4, 15, 14, 1, 0, 11, 10, 9, 8, 7, 6)); //35,36,37,32,39,34,33,38

	//a1 2, 4, 7, 13, 16, 26, 29, 42,
	v0 = _mm256_srli_si256(v0, 8); //2,4,7,3,0,0,0,0
	a1 = _mm256_blend_epi16(v0, v1, 0x8); //13
	a1 = _mm256_blend_epi16(a1, v2, 0x10); //-,-,-,-,16,-,-,-
	a1 = _mm256_blend_epi16(a1, v3, 0x60); //-,-,-,-,-,26,29,-

	__m256i v6 = _mm256_shuffle_epi8(a6, _mm256_set_epi8(13, 12, 9, 8, -1, -1, 5, 4, 3, 2, 1, 0, -1, -1, -1, -1, 13, 12, 9, 8, -1, -1, 5, 4, 3, 2, 1, 0, -1, -1, -1, -1)); //-,-,48,49,50,-,52,54
	__m256i v7 = _mm256_shuffle_epi8(a7, _mm256_set_epi8(15, 14, 13, 12, 5, 4, 3, 2, 11, 10, 7, 6, 1, 0, 9, 8, 15, 14, 13, 12, 5, 4, 3, 2, 11, 10, 7, 6, 1, 0, 9, 8)); //60,56,59,61,57,58,62,63

	//a4 10, 19, 23, 32, 39, 45, 52, 54, 
	a4 = _mm256_blend_epi16(v1, v6, 0xC0); //10 + 52,54
	a4 = _mm256_blend_epi16(a4, v2, 0x6); //-,19,23,-,-,-,-,-
	a4 = _mm256_blend_epi16(a4, v4, 0x18); //32,39
	a4 = _mm256_blend_epi16(a4, v5, 0x20); //45

	__m256i x6 = _mm256_shuffle_epi8(a6, _mm256_set_epi8(11, 10, 15, 14, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 11, 10, 15, 14, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)); //-,-,-,-,-,51,55,53

	//a3 9, 11, 18, 24, 31, 40, 44, 53, 
	a3 = _mm256_srli_si256(v1, 12); //9,11,-,-,-,-,-,-
	a3 = _mm256_blend_epi16(a3, v3, 0x18); //-,-,-,24,31,-,-,-
	a3 = _mm256_blend_epi16(a3, x6, 0x80); //53

	//a7 35, 36, 48, 49, 57, 58, 62, 63 
	a7 = _mm256_blend_epi16(v7, v4, 0x3); //-,-,-,-,57,58,62,63 + //35,36
	a7 = _mm256_blend_epi16(a7, v6, 0xC); //48,49

	//a6 21, 34, 37, 47, 50, 56, 59, 61,
	a6 = _mm256_slli_si256(v7, 8); //-,-,-,-,56,59,61
	a6 = _mm256_blend_epi16(a6, v4, 0x4); //-,-,37,-,-,-,-,-
	a6 = _mm256_blend_epi16(a6, v6, 0x10); //50
	a6 = _mm256_blend_epi16(a6, v5, 0x8); //47
	a6 = _mm256_blend_epi16(a6, v2, 0x1); //21

	v4 = _mm256_srli_si256(v4, 8); //-,34,33,38,-,-,-,-

	//a5 20, 22, 33, 38, 46, 51, 55, 60,
	v2 = _mm256_srli_si256(v2, 10);
	a5 = _mm256_slli_si256(v7, 14); //-,-,-,-,-,-,60
	a5 = _mm256_blend_epi16(a5, v4, 0xC); //33,38
	a5 = _mm256_blend_epi16(a5, v2, 0x3); //20,22
	a5 = _mm256_blend_epi16(a5, v5, 0x10); //46
	a5 = _mm256_blend_epi16(a5, x6, 0x60); //51,55

	a6 = _mm256_blend_epi16(a6, v4, 0x2); //34
	a3 = _mm256_blend_epi16(a3, v2, 0x4); //18

	v5 = _mm256_slli_si256(v5, 10); //-,-,-,-,-,40,44,42
	a3 = _mm256_blend_epi16(a3, v5, 0x60); //40,44
	a1 = _mm256_blend_epi16(a1, v5, 0x80); //42


	__m256i o23 = _mm256_or_si256(a2, a3);
	__m256i o47 = _mm256_or_si256(_mm256_or_si256(a4, a5), _mm256_or_si256(a6, a7));
	if (_mm256_testz_si256(o47, o47)) {
		if (_mm256_testz_si256(o23, o23)) VMX_IDCT256_16_Tail<2>(a0, a1, a2, a3, a4, a5, a6, a7, matrix, dst, stride, addVal);
		else VMX_IDCT256_16_Tail<4>(a0, a1, a2, a3, a4, a5, a6, a7, matrix, dst, stride, addVal);
	} else VMX_IDCT256_16_Tail<8>(a0, a1, a2, a3, a4, a5, a6, a7, matrix, dst, stride, addVal);
}

template<int NR>
static inline __attribute__((always_inline)) void VMX_IDCT256_16_Tail(__m256i a0, __m256i a1, __m256i a2, __m256i a3, __m256i a4, __m256i a5, __m256i a6, __m256i a7, unsigned short* matrix, BYTE* dst, int stride, short addVal) {
	if (2 >= NR) { a2 = _mm256_setzero_si256(); a3 = _mm256_setzero_si256(); }
	if (4 >= NR) { a4 = _mm256_setzero_si256(); a5 = _mm256_setzero_si256(); a6 = _mm256_setzero_si256(); a7 = _mm256_setzero_si256(); }
	//load quant
	__m256i c0 = _mm256_load_si256((__m256i*) & matrix[0]);
	__m256i c1 = _mm256_load_si256((__m256i*) & matrix[16]);
	__m256i c2 = _mm256_load_si256((__m256i*) & matrix[32]);
	__m256i c3 = _mm256_load_si256((__m256i*) & matrix[48]);
	__m256i c4 = _mm256_load_si256((__m256i*) & matrix[64]);
	__m256i c5 = _mm256_load_si256((__m256i*) & matrix[80]);
	__m256i c6 = _mm256_load_si256((__m256i*) & matrix[96]);
	__m256i c7 = _mm256_load_si256((__m256i*) & matrix[112]);

	//multiply
	a0 = _mm256_mullo_epi16(a0, c0);
	a1 = _mm256_mullo_epi16(a1, c1);
	a2 = _mm256_mullo_epi16(a2, c2);
	a3 = _mm256_mullo_epi16(a3, c3);
	a4 = _mm256_mullo_epi16(a4, c4);
	a5 = _mm256_mullo_epi16(a5, c5);
	a6 = _mm256_mullo_epi16(a6, c6);
	a7 = _mm256_mullo_epi16(a7, c7);

	//__m256i mmax = _mm256_set1_epi16(4095);
	//__m256i mmin = _mm256_set1_epi16(-4095);
	//a0 = _mm256_min_epi16(a0, mmax);
	//a0 = _mm256_max_epi16(a0, mmin);

	//a1 = _mm256_min_epi16(a1, mmax);
	//a1 = _mm256_max_epi16(a1, mmin);

	//a2 = _mm256_min_epi16(a2, mmax);
	//a2 = _mm256_max_epi16(a2, mmin);

	//a3 = _mm256_min_epi16(a3, mmax);
	//a3 = _mm256_max_epi16(a3, mmin);

	//a4 = _mm256_min_epi16(a4, mmax);
	//a4 = _mm256_max_epi16(a4, mmin);

	//a5 = _mm256_min_epi16(a5, mmax);
	//a5 = _mm256_max_epi16(a5, mmin);

	//a6 = _mm256_min_epi16(a6, mmax);
	//a6 = _mm256_max_epi16(a6, mmin);

	//a7 = _mm256_min_epi16(a7, mmax);
	//a7 = _mm256_max_epi16(a7, mmin);

	//shift
	a0 = _mm256_srai_epi16(a0, 2);
	a1 = _mm256_srai_epi16(a1, 2);
	a2 = _mm256_srai_epi16(a2, 2);
	a3 = _mm256_srai_epi16(a3, 2);
	a4 = _mm256_srai_epi16(a4, 2);
	a5 = _mm256_srai_epi16(a5, 2);
	a6 = _mm256_srai_epi16(a6, 2);
	a7 = _mm256_srai_epi16(a7, 2);


	// /////////////////////////////
	// //////////Row 1 And row 3
	// ////////////////////////////
	__m256i r_xmm0 = a0;
	__m256i r_xmm4 = a2;
	r_xmm0 = _mm256_shufflelo_epi16(r_xmm0, 0xd8);
	__m256i r_xmm1 = _mm256_shuffle_epi32(r_xmm0, 0);
	r_xmm1 = _mm256_madd_epi16(r_xmm1, *((__m256i*) & tab_i_04_256[0]));
	__m256i r_xmm3 = _mm256_shuffle_epi32(r_xmm0, 0x55);
	r_xmm0 = _mm256_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm256_madd_epi16(r_xmm3, *((__m256i*) & tab_i_04_256[32]));
	__m256i r_xmm2 = _mm256_shuffle_epi32(r_xmm0, 0xaa);
	r_xmm0 = _mm256_shuffle_epi32(r_xmm0, 0xff);
	r_xmm2 = _mm256_madd_epi16(r_xmm2, *((__m256i*) & tab_i_04_256[16]));
	r_xmm4 = _mm256_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm256_add_epi32(r_xmm1, *((__m256i*) round_inv_row_256_10));
	r_xmm4 = _mm256_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm256_madd_epi16(r_xmm0, *((__m256i*) & tab_i_04_256[48]));
	__m256i r_xmm5 = _mm256_shuffle_epi32(r_xmm4, 0);
	__m256i r_xmm6 = _mm256_shuffle_epi32(r_xmm4, 0xaa);
	r_xmm5 = _mm256_madd_epi16(r_xmm5, *((__m256i*) & tab_i_26_256[0]));
	r_xmm1 = _mm256_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	__m256i r_xmm7 = _mm256_shuffle_epi32(r_xmm4, 0x55);
	r_xmm6 = _mm256_madd_epi16(r_xmm6, *((__m256i*) & tab_i_26_256[16]));
	r_xmm0 = _mm256_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm256_shuffle_epi32(r_xmm4, 0xff);
	r_xmm2 = _mm256_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm256_madd_epi16(r_xmm7, *((__m256i*) & tab_i_26_256[32]));
	r_xmm0 = _mm256_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm256_srai_epi32(r_xmm2, SHIFT_INV_ROW10);
	r_xmm5 = _mm256_add_epi32(r_xmm5, *((__m256i*) round_inv_row_256_10));
	r_xmm4 = _mm256_madd_epi16(r_xmm4, *((__m256i*) & tab_i_26_256[48]));
	r_xmm5 = _mm256_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm256_srai_epi32(r_xmm0, SHIFT_INV_ROW10);
	r_xmm2 = _mm256_shuffle_epi32(r_xmm2, 0x1b);
	__m256i row0 = _mm256_packs_epi32(r_xmm0, r_xmm2);
	r_xmm4 = _mm256_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm256_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm256_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm256_srai_epi32(r_xmm6, SHIFT_INV_ROW10);
	r_xmm4 = _mm256_srai_epi32(r_xmm4, SHIFT_INV_ROW10);
	r_xmm6 = _mm256_shuffle_epi32(r_xmm6, 0x1b);
	__m256i row2 = _mm256_packs_epi32(r_xmm4, r_xmm6);
	if (2 >= NR) row2 = _mm256_setzero_si256();
	// /////////////////////////////
	// //////////Row 5 And row 7
	// ////////////////////////////
	r_xmm0 = a4;
	r_xmm4 = a6;
	r_xmm0 = _mm256_shufflelo_epi16(r_xmm0, 0xd8);
	r_xmm1 = _mm256_shuffle_epi32(r_xmm0, 0);
	r_xmm1 = _mm256_madd_epi16(r_xmm1, *((__m256i*) & tab_i_04_256[0]));
	r_xmm3 = _mm256_shuffle_epi32(r_xmm0, 0x55);
	r_xmm0 = _mm256_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm256_madd_epi16(r_xmm3, *((__m256i*) & tab_i_04_256[32]));
	r_xmm2 = _mm256_shuffle_epi32(r_xmm0, 0xaa);
	r_xmm0 = _mm256_shuffle_epi32(r_xmm0, 0xff);
	r_xmm2 = _mm256_madd_epi16(r_xmm2, *((__m256i*) & tab_i_04_256[16]));
	r_xmm4 = _mm256_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm256_add_epi32(r_xmm1, *((__m256i*) round_inv_row_256_10));
	r_xmm4 = _mm256_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm256_madd_epi16(r_xmm0, *((__m256i*) & tab_i_04_256[48]));
	r_xmm5 = _mm256_shuffle_epi32(r_xmm4, 0);
	r_xmm6 = _mm256_shuffle_epi32(r_xmm4, 0xaa);
	r_xmm5 = _mm256_madd_epi16(r_xmm5, *((__m256i*) & tab_i_26_256[0]));
	r_xmm1 = _mm256_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	r_xmm7 = _mm256_shuffle_epi32(r_xmm4, 0x55);
	r_xmm6 = _mm256_madd_epi16(r_xmm6, *((__m256i*) & tab_i_26_256[16]));
	r_xmm0 = _mm256_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm256_shuffle_epi32(r_xmm4, 0xff);
	r_xmm2 = _mm256_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm256_madd_epi16(r_xmm7, *((__m256i*) & tab_i_26_256[32]));
	r_xmm0 = _mm256_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm256_srai_epi32(r_xmm2, SHIFT_INV_ROW10);
	r_xmm5 = _mm256_add_epi32(r_xmm5, *((__m256i*) round_inv_row_256_10));
	r_xmm4 = _mm256_madd_epi16(r_xmm4, *((__m256i*) & tab_i_26_256[48]));
	r_xmm5 = _mm256_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm256_srai_epi32(r_xmm0, SHIFT_INV_ROW10);
	r_xmm2 = _mm256_shuffle_epi32(r_xmm2, 0x1b);
	__m256i row4 = _mm256_packs_epi32(r_xmm0, r_xmm2);
	if (4 >= NR) row4 = _mm256_setzero_si256();
	r_xmm4 = _mm256_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm256_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm256_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm256_srai_epi32(r_xmm6, SHIFT_INV_ROW10);
	r_xmm4 = _mm256_srai_epi32(r_xmm4, SHIFT_INV_ROW10);
	r_xmm6 = _mm256_shuffle_epi32(r_xmm6, 0x1b);
	__m256i row6 = _mm256_packs_epi32(r_xmm4, r_xmm6);
	if (6 >= NR) row6 = _mm256_setzero_si256();
	// /////////////////////////////
	// //////////Row 4 And row 2
	// ////////////////////////////
	r_xmm0 = a3;
	r_xmm4 = a1;
	r_xmm0 = _mm256_shufflelo_epi16(r_xmm0, 0xd8);
	r_xmm1 = _mm256_shuffle_epi32(r_xmm0, 0);
	r_xmm1 = _mm256_madd_epi16(r_xmm1, *((__m256i*) & tab_i_35_256[0]));
	r_xmm3 = _mm256_shuffle_epi32(r_xmm0, 0x55);
	r_xmm0 = _mm256_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm256_madd_epi16(r_xmm3, *((__m256i*) & tab_i_35_256[32]));
	r_xmm2 = _mm256_shuffle_epi32(r_xmm0, 0xaa);
	r_xmm0 = _mm256_shuffle_epi32(r_xmm0, 0xff);
	r_xmm2 = _mm256_madd_epi16(r_xmm2, *((__m256i*) & tab_i_35_256[16]));
	r_xmm4 = _mm256_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm256_add_epi32(r_xmm1, *((__m256i*) round_inv_row_256_10));
	r_xmm4 = _mm256_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm256_madd_epi16(r_xmm0, *((__m256i*) & tab_i_35_256[48]));
	r_xmm5 = _mm256_shuffle_epi32(r_xmm4, 0);
	r_xmm6 = _mm256_shuffle_epi32(r_xmm4, 0xaa);
	r_xmm5 = _mm256_madd_epi16(r_xmm5, *((__m256i*) & tab_i_17_256[0]));
	r_xmm1 = _mm256_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	r_xmm7 = _mm256_shuffle_epi32(r_xmm4, 0x55);
	r_xmm6 = _mm256_madd_epi16(r_xmm6, *((__m256i*) & tab_i_17_256[16]));
	r_xmm0 = _mm256_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm256_shuffle_epi32(r_xmm4, 0xff);
	r_xmm2 = _mm256_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm256_madd_epi16(r_xmm7, *((__m256i*) & tab_i_17_256[32]));
	r_xmm0 = _mm256_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm256_srai_epi32(r_xmm2, SHIFT_INV_ROW10);
	r_xmm5 = _mm256_add_epi32(r_xmm5, *((__m256i*) round_inv_row_256_10));
	r_xmm4 = _mm256_madd_epi16(r_xmm4, *((__m256i*) & tab_i_17_256[48]));
	r_xmm5 = _mm256_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm256_srai_epi32(r_xmm0, SHIFT_INV_ROW10);
	r_xmm2 = _mm256_shuffle_epi32(r_xmm2, 0x1b);
	__m256i row3 = _mm256_packs_epi32(r_xmm0, r_xmm2);
	if (3 >= NR) row3 = _mm256_setzero_si256();
	r_xmm4 = _mm256_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm256_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm256_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm256_srai_epi32(r_xmm6, SHIFT_INV_ROW10);
	r_xmm4 = _mm256_srai_epi32(r_xmm4, SHIFT_INV_ROW10);
	r_xmm6 = _mm256_shuffle_epi32(r_xmm6, 0x1b);
	__m256i row1 = _mm256_packs_epi32(r_xmm4, r_xmm6);
	if (1 >= NR) row1 = _mm256_setzero_si256();
	// /////////////////////////////
	// //////////Row 6 And row 8
	// ////////////////////////////
	r_xmm0 = a5;
	r_xmm4 = a7;
	r_xmm0 = _mm256_shufflelo_epi16(r_xmm0, 0xd8);
	r_xmm1 = _mm256_shuffle_epi32(r_xmm0, 0);
	r_xmm1 = _mm256_madd_epi16(r_xmm1, *((__m256i*) & tab_i_35_256[0]));
	r_xmm3 = _mm256_shuffle_epi32(r_xmm0, 0x55);
	r_xmm0 = _mm256_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm256_madd_epi16(r_xmm3, *((__m256i*) & tab_i_35_256[32]));
	r_xmm2 = _mm256_shuffle_epi32(r_xmm0, 0xaa);
	r_xmm0 = _mm256_shuffle_epi32(r_xmm0, 0xff);
	r_xmm2 = _mm256_madd_epi16(r_xmm2, *((__m256i*) & tab_i_35_256[16]));
	r_xmm4 = _mm256_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm256_add_epi32(r_xmm1, *((__m256i*) round_inv_row_256_10));
	r_xmm4 = _mm256_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm256_madd_epi16(r_xmm0, *((__m256i*) & tab_i_35_256[48]));
	r_xmm5 = _mm256_shuffle_epi32(r_xmm4, 0);
	r_xmm6 = _mm256_shuffle_epi32(r_xmm4, 0xaa);
	r_xmm5 = _mm256_madd_epi16(r_xmm5, *((__m256i*) & tab_i_17_256[0]));
	r_xmm1 = _mm256_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	r_xmm7 = _mm256_shuffle_epi32(r_xmm4, 0x55);
	r_xmm6 = _mm256_madd_epi16(r_xmm6, *((__m256i*) & tab_i_17_256[16]));
	r_xmm0 = _mm256_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm256_shuffle_epi32(r_xmm4, 0xff);
	r_xmm2 = _mm256_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm256_madd_epi16(r_xmm7, *((__m256i*) & tab_i_17_256[32]));
	r_xmm0 = _mm256_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm256_srai_epi32(r_xmm2, SHIFT_INV_ROW10);
	r_xmm5 = _mm256_add_epi32(r_xmm5, *((__m256i*) round_inv_row_256_10));
	r_xmm4 = _mm256_madd_epi16(r_xmm4, *((__m256i*) & tab_i_17_256[48]));
	r_xmm5 = _mm256_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm256_srai_epi32(r_xmm0, SHIFT_INV_ROW10);
	r_xmm2 = _mm256_shuffle_epi32(r_xmm2, 0x1b);
	__m256i row5 = _mm256_packs_epi32(r_xmm0, r_xmm2);
	if (5 >= NR) row5 = _mm256_setzero_si256();
	r_xmm4 = _mm256_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm256_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm256_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm256_srai_epi32(r_xmm6, SHIFT_INV_ROW10);
	r_xmm4 = _mm256_srai_epi32(r_xmm4, SHIFT_INV_ROW10);
	r_xmm6 = _mm256_shuffle_epi32(r_xmm6, 0x1b);
	__m256i row7 = _mm256_packs_epi32(r_xmm4, r_xmm6);
	if (7 >= NR) row7 = _mm256_setzero_si256();
	r_xmm1 = _mm256_loadu_si256((__m256i*) tg_3_16_256);
	r_xmm2 = row5;
	r_xmm3 = row3;
	r_xmm0 = _mm256_mulhi_epi16(row5, r_xmm1);
	r_xmm1 = _mm256_mulhi_epi16(r_xmm1, r_xmm3);
	r_xmm5 = _mm256_loadu_si256((__m256i*) tg_1_16_256);
	r_xmm6 = row7;
	r_xmm4 = _mm256_mulhi_epi16(row7, r_xmm5);
	r_xmm0 = _mm256_adds_epi16(r_xmm0, r_xmm2);
	r_xmm5 = _mm256_mulhi_epi16(r_xmm5, row1);
	r_xmm1 = _mm256_adds_epi16(r_xmm1, r_xmm3);
	r_xmm7 = row6;
	r_xmm0 = _mm256_adds_epi16(r_xmm0, r_xmm3);
	r_xmm3 = _mm256_loadu_si256((__m256i*) tg_2_16_256);
	r_xmm2 = _mm256_subs_epi16(r_xmm2, r_xmm1);
	r_xmm7 = _mm256_mulhi_epi16(r_xmm7, r_xmm3);
	r_xmm1 = r_xmm0;
	r_xmm3 = _mm256_mulhi_epi16(r_xmm3, row2);
	r_xmm5 = _mm256_subs_epi16(r_xmm5, r_xmm6);
	r_xmm4 = _mm256_adds_epi16(r_xmm4, row1);
	r_xmm0 = _mm256_adds_epi16(r_xmm0, r_xmm4);
	r_xmm0 = _mm256_adds_epi16(r_xmm0, *((__m256i*) one_corr_256));
	r_xmm4 = _mm256_subs_epi16(r_xmm4, r_xmm1);
	r_xmm6 = r_xmm5;
	r_xmm5 = _mm256_subs_epi16(r_xmm5, r_xmm2);
	r_xmm5 = _mm256_adds_epi16(r_xmm5, *((__m256i*) one_corr_256));
	r_xmm6 = _mm256_adds_epi16(r_xmm6, r_xmm2);
	__m256i temp7 = r_xmm0;
	r_xmm1 = r_xmm4;
	r_xmm0 = _mm256_load_si256((__m256i*) cos_4_16_256);
	r_xmm4 = _mm256_adds_epi16(r_xmm4, r_xmm5);
	r_xmm2 = _mm256_load_si256((__m256i*) cos_4_16_256);
	r_xmm2 = _mm256_mulhi_epi16(r_xmm2, r_xmm4);
	__m256i temp3 = r_xmm6;
	r_xmm1 = _mm256_subs_epi16(r_xmm1, r_xmm5);
	r_xmm7 = _mm256_adds_epi16(r_xmm7, row2);
	r_xmm3 = _mm256_subs_epi16(r_xmm3, row6);
	r_xmm6 = row0;
	r_xmm0 = _mm256_mulhi_epi16(r_xmm0, r_xmm1);
	r_xmm5 = row4;
	r_xmm5 = _mm256_adds_epi16(r_xmm5, r_xmm6);
	r_xmm6 = _mm256_subs_epi16(r_xmm6, row4);
	r_xmm4 = _mm256_adds_epi16(r_xmm4, r_xmm2);
	r_xmm4 = _mm256_or_si256(r_xmm4, *((__m256i*) one_corr_256));
	r_xmm0 = _mm256_adds_epi16(r_xmm0, r_xmm1);
	r_xmm0 = _mm256_or_si256(r_xmm0, *((__m256i*) one_corr_256));
	r_xmm2 = r_xmm5;
	r_xmm5 = _mm256_adds_epi16(r_xmm5, r_xmm7);
	r_xmm1 = r_xmm6;
	r_xmm5 = _mm256_adds_epi16(r_xmm5, *((__m256i*) round_inv_col_256_10));
	r_xmm2 = _mm256_subs_epi16(r_xmm2, r_xmm7);
	r_xmm7 = temp7;
	r_xmm6 = _mm256_adds_epi16(r_xmm6, r_xmm3);
	r_xmm6 = _mm256_adds_epi16(r_xmm6, *((__m256i*) round_inv_col_256_10));
	r_xmm7 = _mm256_adds_epi16(r_xmm7, r_xmm5);
	r_xmm7 = _mm256_srai_epi16(r_xmm7, SHIFT_INV_COL10);
	r_xmm1 = _mm256_subs_epi16(r_xmm1, r_xmm3);
	r_xmm1 = _mm256_adds_epi16(r_xmm1, *((__m256i*) round_inv_corr_256_10));
	r_xmm3 = r_xmm6;
	r_xmm2 = _mm256_adds_epi16(r_xmm2, *((__m256i*) round_inv_corr_256_10));
	r_xmm6 = _mm256_adds_epi16(r_xmm6, r_xmm4);

	__m256i vadd = _mm256_set1_epi16(addVal);
	__m256i mmax = _mm256_set1_epi16(1023);
	__m256i mmin = _mm256_setzero_si256();

	r_xmm7 = _mm256_adds_epi16(r_xmm7, vadd);
	r_xmm7 = _mm256_min_epi16(r_xmm7, mmax);
	r_xmm7 = _mm256_max_epi16(r_xmm7, mmin);
	r_xmm7 = _mm256_slli_epi16(r_xmm7, 6);

	_mm256_storeu_si256((__m256i*) (&dst[0]), r_xmm7);
	dst += stride;

	r_xmm6 = _mm256_srai_epi16(r_xmm6, SHIFT_INV_COL10);

	r_xmm6 = _mm256_adds_epi16(r_xmm6, vadd);
	r_xmm6 = _mm256_min_epi16(r_xmm6, mmax);
	r_xmm6 = _mm256_max_epi16(r_xmm6, mmin);
	r_xmm6 = _mm256_slli_epi16(r_xmm6, 6);

	r_xmm7 = r_xmm1;
	r_xmm1 = _mm256_adds_epi16(r_xmm1, r_xmm0);

	r_xmm1 = _mm256_srai_epi16(r_xmm1, SHIFT_INV_COL10);

	_mm256_storeu_si256((__m256i*) (&dst[0]), r_xmm6);
	dst += stride;

	r_xmm6 = temp3;
	r_xmm7 = _mm256_subs_epi16(r_xmm7, r_xmm0);
	r_xmm7 = _mm256_srai_epi16(r_xmm7, SHIFT_INV_COL10);

	r_xmm1 = _mm256_adds_epi16(r_xmm1, vadd);
	r_xmm1 = _mm256_min_epi16(r_xmm1, mmax);
	r_xmm1 = _mm256_max_epi16(r_xmm1, mmin);
	r_xmm1 = _mm256_slli_epi16(r_xmm1, 6);

	r_xmm5 = _mm256_subs_epi16(r_xmm5, temp7);
	r_xmm5 = _mm256_srai_epi16(r_xmm5, SHIFT_INV_COL10);

	r_xmm5 = _mm256_adds_epi16(r_xmm5, vadd);
	r_xmm5 = _mm256_min_epi16(r_xmm5, mmax);
	r_xmm5 = _mm256_max_epi16(r_xmm5, mmin);
	r_xmm5 = _mm256_slli_epi16(r_xmm5, 6);

	r_xmm3 = _mm256_subs_epi16(r_xmm3, r_xmm4);
	r_xmm6 = _mm256_adds_epi16(r_xmm6, r_xmm2);
	r_xmm2 = _mm256_subs_epi16(r_xmm2, temp3);
	r_xmm6 = _mm256_srai_epi16(r_xmm6, SHIFT_INV_COL10);
	r_xmm2 = _mm256_srai_epi16(r_xmm2, SHIFT_INV_COL10);

	r_xmm6 = _mm256_adds_epi16(r_xmm6, vadd);
	r_xmm6 = _mm256_min_epi16(r_xmm6, mmax);
	r_xmm6 = _mm256_max_epi16(r_xmm6, mmin);
	r_xmm6 = _mm256_slli_epi16(r_xmm6, 6);

	r_xmm3 = _mm256_srai_epi16(r_xmm3, SHIFT_INV_COL10);

	r_xmm2 = _mm256_adds_epi16(r_xmm2, vadd);
	r_xmm2 = _mm256_min_epi16(r_xmm2, mmax);
	r_xmm2 = _mm256_max_epi16(r_xmm2, mmin);
	r_xmm2 = _mm256_slli_epi16(r_xmm2, 6);

	r_xmm7 = _mm256_adds_epi16(r_xmm7, vadd);
	r_xmm7 = _mm256_min_epi16(r_xmm7, mmax);
	r_xmm7 = _mm256_max_epi16(r_xmm7, mmin);
	r_xmm7 = _mm256_slli_epi16(r_xmm7, 6);

	_mm256_storeu_si256((__m256i*) (&dst[0]), r_xmm1);
	dst += stride;
	_mm256_storeu_si256((__m256i*) (&dst[0]), r_xmm6);
	dst += stride;

	_mm256_storeu_si256((__m256i*) (&dst[0]), r_xmm2);
	dst += stride;
	_mm256_storeu_si256((__m256i*) (&dst[0]), r_xmm7);
	dst += stride;

	r_xmm3 = _mm256_adds_epi16(r_xmm3, vadd);
	r_xmm3 = _mm256_min_epi16(r_xmm3, mmax);
	r_xmm3 = _mm256_max_epi16(r_xmm3, mmin);
	r_xmm3 = _mm256_slli_epi16(r_xmm3, 6);

	_mm256_storeu_si256((__m256i*) (&dst[0]), r_xmm3);
	dst += stride;
	_mm256_storeu_si256((__m256i*) (&dst[0]), r_xmm5);
	dst += stride;

}

#include "vmxcodec_avx2_idct512_16.inc"

#include "vmxcodec_avx2_fdct512.inc"

// Where the 8-bit samples of a 16x8 block pair come from.
// PLANAR: a plane, 16 bytes per row. The others read the packed UYVY source directly,
// so the encoder can skip VMX_UYVYToPlanar: UYVY_Y takes the Y of 16 pixels (32 bytes),
// UYVY_U / UYVY_V take 16 chroma samples (64 bytes, 32 pixels) per row.
enum { VMX_SRC_PLANAR = 0, VMX_SRC_UYVY_Y = 1, VMX_SRC_UYVY_U = 2, VMX_SRC_UYVY_V = 3 };

// One row of a block pair as 16-bit samples: block A in the low lane, block B in the high lane,
// the same layout _mm256_cvtepu8_epi16 gives for 16 planar bytes.
template<int SRC>
static inline __m256i VMX_LoadBlockPairRow256(const BYTE* src)
{
	if (SRC == VMX_SRC_PLANAR)
		return _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)src));
	if (SRC == VMX_SRC_UYVY_Y) //U Y V Y: Y is the high byte of each 16-bit pair, pixels 0-7 | 8-15 already
		return _mm256_srli_epi16(_mm256_loadu_si256((const __m256i*)src), 8);
	__m256i p0 = _mm256_loadu_si256((const __m256i*)src);        //chroma 0-3 | 4-7, one per dword
	__m256i p1 = _mm256_loadu_si256((const __m256i*)(src + 32)); //chroma 8-11 | 12-15
	if (SRC == VMX_SRC_UYVY_U) {
		const __m256i lowByte = _mm256_set1_epi32(0xFF);
		p0 = _mm256_and_si256(p0, lowByte);
		p1 = _mm256_and_si256(p1, lowByte);
	}
	else {
		p0 = _mm256_srli_epi32(_mm256_slli_epi32(p0, 8), 24);
		p1 = _mm256_srli_epi32(_mm256_slli_epi32(p1, 8), 24);
	}
	__m256i c = _mm256_packus_epi32(p0, p1); //0-3,8-11 | 4-7,12-15
	return _mm256_permute4x64_epi64(c, _MM_SHUFFLE(3, 1, 2, 0));
}

//Forward DCT8x8 + Quantize + ZigZag
template<int SRC>
static VMX_ALWAYS_INLINE void VMX_FDCT_8X8_QUANT_ZIG_256T(const BYTE* src, int stride, unsigned short* matrix, short addVal, __m256i* out0, __m256i* out1, __m256i* out2, __m256i* out3, __m256i* out4, __m256i* out5, __m256i* out6, __m256i* out7) {

	// Load input
	__m256i in0, in1, in2, in3, in4, in5, in6, in7;
	if (SRC == VMX_SRC_PLANAR)
	{
		//Keep the original load-then-widen order: it schedules better than load+widen per row.
		__m128i iin0 = _mm_loadu_si128((__m128i*) & src[0]);
		src += stride;
		__m128i iin1 = _mm_loadu_si128((__m128i*) & src[0]);
		src += stride;
		__m128i iin2 = _mm_loadu_si128((__m128i*) & src[0]);
		src += stride;
		__m128i iin3 = _mm_loadu_si128((__m128i*) & src[0]);
		src += stride;
		__m128i iin4 = _mm_loadu_si128((__m128i*) & src[0]);
		src += stride;
		__m128i iin5 = _mm_loadu_si128((__m128i*) & src[0]);
		src += stride;
		__m128i iin6 = _mm_loadu_si128((__m128i*) & src[0]);
		src += stride;
		__m128i iin7 = _mm_loadu_si128((__m128i*) & src[0]);
		src += stride;
		in0 = _mm256_cvtepu8_epi16(iin0);
		in1 = _mm256_cvtepu8_epi16(iin1);
		in2 = _mm256_cvtepu8_epi16(iin2);
		in3 = _mm256_cvtepu8_epi16(iin3);
		in4 = _mm256_cvtepu8_epi16(iin4);
		in5 = _mm256_cvtepu8_epi16(iin5);
		in6 = _mm256_cvtepu8_epi16(iin6);
		in7 = _mm256_cvtepu8_epi16(iin7);
	}
	else
	{
		in0 = VMX_LoadBlockPairRow256<SRC>(src);
		src += stride;
		in1 = VMX_LoadBlockPairRow256<SRC>(src);
		src += stride;
		in2 = VMX_LoadBlockPairRow256<SRC>(src);
		src += stride;
		in3 = VMX_LoadBlockPairRow256<SRC>(src);
		src += stride;
		in4 = VMX_LoadBlockPairRow256<SRC>(src);
		src += stride;
		in5 = VMX_LoadBlockPairRow256<SRC>(src);
		src += stride;
		in6 = VMX_LoadBlockPairRow256<SRC>(src);
		src += stride;
		in7 = VMX_LoadBlockPairRow256<SRC>(src);
	}

	__m256i vadd = _mm256_set1_epi16(addVal);
	in0 = _mm256_adds_epi16(in0, vadd);
	in1 = _mm256_adds_epi16(in1, vadd);
	in2 = _mm256_adds_epi16(in2, vadd);
	in3 = _mm256_adds_epi16(in3, vadd);
	in4 = _mm256_adds_epi16(in4, vadd);
	in5 = _mm256_adds_epi16(in5, vadd);
	in6 = _mm256_adds_epi16(in6, vadd);
	in7 = _mm256_adds_epi16(in7, vadd);


	// Load input data
	__m256i xmm0 = in0; 
	__m256i xmm2 = in2;
	__m256i xmm3 = xmm0;
	__m256i xmm4 = xmm2;
	__m256i xmm7 = in7;
	__m256i xmm5 = in5;

	// First stage
	xmm0 = _mm256_subs_epi16(xmm0, xmm7); 
	xmm7 = _mm256_adds_epi16(xmm7, xmm3);         
	xmm2 = _mm256_subs_epi16(xmm2, xmm5);        
	xmm5 = _mm256_adds_epi16(xmm5, xmm4); 

	xmm3 = in3;
	xmm4 = in4;
	__m256i xmm1 = xmm3;
	xmm3 = _mm256_subs_epi16(xmm3, xmm4);
	xmm4 = _mm256_adds_epi16(xmm4, xmm1);

	__m256i xmm6 = in6;
	xmm1 = in1;
	__m256i tmp = xmm1;
	xmm1 = _mm256_subs_epi16(xmm1, xmm6);
	xmm6 = _mm256_adds_epi16(xmm6, tmp);

	// Second stage
	__m256i tm03 = _mm256_subs_epi16(xmm7, xmm4);
	__m256i tm12 = _mm256_subs_epi16(xmm6, xmm5);
	xmm4 = _mm256_adds_epi16(xmm4, xmm4);
	xmm5 = _mm256_adds_epi16(xmm5, xmm5);

	__m256i tp03 = _mm256_adds_epi16(xmm4, tm03);
	__m256i tp12 = _mm256_adds_epi16(xmm5, tm12);

	// Shift operations
	xmm2 = _mm256_slli_epi16(xmm2, SHIFT_FRW_COL + 1);  
	xmm1 = _mm256_slli_epi16(xmm1, SHIFT_FRW_COL + 1);    
	tp03 = _mm256_slli_epi16(tp03, SHIFT_FRW_COL);        
	tp12 = _mm256_slli_epi16(tp12, SHIFT_FRW_COL);   
	tm03 = _mm256_slli_epi16(tm03, SHIFT_FRW_COL);  
	tm12 = _mm256_slli_epi16(tm12, SHIFT_FRW_COL);  
	xmm3 = _mm256_slli_epi16(xmm3, SHIFT_FRW_COL); 
	xmm0 = _mm256_slli_epi16(xmm0, SHIFT_FRW_COL);  

	// Output calculations
	in4 = _mm256_subs_epi16(tp03, tp12); 
	__m256i diff = _mm256_subs_epi16(xmm1, xmm2); 
	tp12 = _mm256_adds_epi16(tp12, tp12);
	xmm2 = _mm256_adds_epi16(xmm2, xmm2);
	in0 = _mm256_adds_epi16(tp12, in4); 

	__m256i sum = _mm256_adds_epi16(xmm2, diff); 

	// Tan2
	__m256i tan2v = _mm256_set1_epi16(FDCT_TAN2);
	__m256i tmp1 = _mm256_mulhi_epi16(tan2v, tm03);
	in6 = _mm256_subs_epi16(tmp1, tm12); 
	__m256i tmp2 = _mm256_mulhi_epi16(tan2v, tm12);
	in2 = _mm256_adds_epi16(tmp2, tm03); 

	// Sqrt2
	__m256i sqrt2v = _mm256_set1_epi16(FDCT_SQRT2);
	__m256i rounder = _mm256_set1_epi16(FDCT_ROUND1);

	__m256i tp65 = _mm256_mulhi_epi16(sum, sqrt2v);
	in2 = _mm256_or_si256(in2, rounder);
	in6 = _mm256_or_si256(in6, rounder);
	__m256i tm65 = _mm256_mulhi_epi16(diff, sqrt2v);
	tp65 = _mm256_or_si256(tp65, rounder);

	// Final calculations
	__m256i tm465 = _mm256_subs_epi16(xmm3, tm65);
	__m256i tm765 = _mm256_subs_epi16(xmm0, tp65);
	__m256i tp765 = _mm256_adds_epi16(tp65, xmm0);
	__m256i tp465 = _mm256_adds_epi16(tm65, xmm3);

	__m256i tan3v = _mm256_set1_epi16(FDCT_TAN3);
	__m256i tan1v = _mm256_set1_epi16(FDCT_TAN1);

	__m256i tmp3 = _mm256_mulhi_epi16(tm465, tan3v);
	__m256i tmp4 = _mm256_mulhi_epi16(tp465, tan1v);
	tmp3 = _mm256_adds_epi16(tmp3, tm465);

	__m256i tmp5 = _mm256_mulhi_epi16(tm765, tan3v);
	tmp5 = _mm256_adds_epi16(tmp5, tm765);
	__m256i tmp6 = _mm256_mulhi_epi16(tp765, tan1v);

	in1 = _mm256_adds_epi16(tmp4, tp765);
	in3 = _mm256_subs_epi16(tm765, tmp3);
	in5 = _mm256_adds_epi16(tm465, tmp5);
	in7 = _mm256_subs_epi16(tmp6, tp465);

	__m256i round = _mm256_set1_epi32(RND_FRW_ROW);

	/////////////////////
	//ROW 0
	/////////////////////
	xmm0 = in0;
	xmm1 = _mm256_shufflehi_epi16(xmm0, 0b00011011 );
	xmm0 = _mm256_shuffle_epi32(xmm0, 0b01000100 );
	xmm1 = _mm256_shuffle_epi32(xmm1, 0b11101110);

	xmm2 = xmm0;
	xmm0 = _mm256_adds_epi16(xmm0, xmm1);
	xmm2 = _mm256_subs_epi16(xmm2, xmm1);

	xmm0 = _mm256_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm256_shuffle_epi32(xmm0, 0b01001110);

	__m256i temp1 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab1_256[16]));
	__m256i temp2 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab1_256[32]));
	__m256i temp3 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab1_256[48]));
	__m256i temp4 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab1_256[0]));

	xmm0 = _mm256_add_epi32(temp4, temp1);
	xmm2 = _mm256_add_epi32(temp3, temp2);

	xmm0 = _mm256_add_epi32(xmm0, round);
	xmm2 = _mm256_add_epi32(xmm2, round);

	xmm0 = _mm256_srai_epi32(xmm0, SHIFT_FRW_ROW);
	xmm2 = _mm256_srai_epi32(xmm2, SHIFT_FRW_ROW);

	xmm0 = _mm256_packs_epi32(xmm0, xmm2);

	in0 = xmm0;

	/////////////////////
	//ROW 1
	/////////////////////
	xmm0 = in1;
	xmm1 = _mm256_shufflehi_epi16(xmm0, 0b00011011 );
	xmm0 = _mm256_shuffle_epi32(xmm0, 0b01000100 );
	xmm1 = _mm256_shuffle_epi32(xmm1, 0b11101110);

	xmm2 = xmm0;
	xmm0 = _mm256_adds_epi16(xmm0, xmm1);
	xmm2 = _mm256_subs_epi16(xmm2, xmm1);

	xmm0 = _mm256_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm256_shuffle_epi32(xmm0, 0b01001110);

	temp1 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab2_256[16]));
	temp2 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab2_256[32]));
	temp3 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab2_256[48]));
	temp4 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab2_256[0]));

	xmm0 = _mm256_add_epi32(temp4, temp1);
	xmm2 = _mm256_add_epi32(temp3, temp2);

	xmm0 = _mm256_add_epi32(xmm0, round);
	xmm2 = _mm256_add_epi32(xmm2, round);

	xmm0 = _mm256_srai_epi32(xmm0, SHIFT_FRW_ROW);
	xmm2 = _mm256_srai_epi32(xmm2, SHIFT_FRW_ROW);

	xmm0 = _mm256_packs_epi32(xmm0, xmm2);

	in1 = xmm0;

	/////////////////////
	//ROW 2
	/////////////////////
	xmm0 = in2;
	xmm1 = _mm256_shufflehi_epi16(xmm0, 0b00011011 );
	xmm0 = _mm256_shuffle_epi32(xmm0, 0b01000100 );
	xmm1 = _mm256_shuffle_epi32(xmm1, 0b11101110);

	xmm2 = xmm0;
	xmm0 = _mm256_adds_epi16(xmm0, xmm1);
	xmm2 = _mm256_subs_epi16(xmm2, xmm1);

	xmm0 = _mm256_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm256_shuffle_epi32(xmm0, 0b01001110);

	temp1 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab3_256[16]));
	temp2 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab3_256[32]));
	temp3 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab3_256[48]));
	temp4 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab3_256[0]));

	xmm0 = _mm256_add_epi32(temp4, temp1);
	xmm2 = _mm256_add_epi32(temp3, temp2);

	xmm0 = _mm256_add_epi32(xmm0, round);
	xmm2 = _mm256_add_epi32(xmm2, round);

	xmm0 = _mm256_srai_epi32(xmm0, SHIFT_FRW_ROW);
	xmm2 = _mm256_srai_epi32(xmm2, SHIFT_FRW_ROW);

	xmm0 = _mm256_packs_epi32(xmm0, xmm2);

	in2 = xmm0;

	/////////////////////
	//ROW 3
	/////////////////////
	xmm0 = in3;
	xmm1 = _mm256_shufflehi_epi16(xmm0, 0b00011011 );
	xmm0 = _mm256_shuffle_epi32(xmm0, 0b01000100 );
	xmm1 = _mm256_shuffle_epi32(xmm1, 0b11101110);

	xmm2 = xmm0;
	xmm0 = _mm256_adds_epi16(xmm0, xmm1);
	xmm2 = _mm256_subs_epi16(xmm2, xmm1);

	xmm0 = _mm256_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm256_shuffle_epi32(xmm0, 0b01001110);

	temp1 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab4_256[16]));
	temp2 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab4_256[32]));
	temp3 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab4_256[48]));
	temp4 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab4_256[0]));

	xmm0 = _mm256_add_epi32(temp4, temp1);
	xmm2 = _mm256_add_epi32(temp3, temp2);

	xmm0 = _mm256_add_epi32(xmm0, round);
	xmm2 = _mm256_add_epi32(xmm2, round);

	xmm0 = _mm256_srai_epi32(xmm0, SHIFT_FRW_ROW);
	xmm2 = _mm256_srai_epi32(xmm2, SHIFT_FRW_ROW);

	xmm0 = _mm256_packs_epi32(xmm0, xmm2);

	in3 = xmm0;

	/////////////////////
	//ROW 4
	/////////////////////
	xmm0 = in4;
	xmm1 = _mm256_shufflehi_epi16(xmm0, 0b00011011 );
	xmm0 = _mm256_shuffle_epi32(xmm0, 0b01000100 );
	xmm1 = _mm256_shuffle_epi32(xmm1, 0b11101110);

	xmm2 = xmm0;
	xmm0 = _mm256_adds_epi16(xmm0, xmm1);
	xmm2 = _mm256_subs_epi16(xmm2, xmm1);

	xmm0 = _mm256_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm256_shuffle_epi32(xmm0, 0b01001110);

	temp1 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab1_256[16]));
	temp2 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab1_256[32]));
	temp3 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab1_256[48]));
	temp4 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab1_256[0]));

	xmm0 = _mm256_add_epi32(temp4, temp1);
	xmm2 = _mm256_add_epi32(temp3, temp2);

	xmm0 = _mm256_add_epi32(xmm0, round);
	xmm2 = _mm256_add_epi32(xmm2, round);

	xmm0 = _mm256_srai_epi32(xmm0, SHIFT_FRW_ROW);
	xmm2 = _mm256_srai_epi32(xmm2, SHIFT_FRW_ROW);

	xmm0 = _mm256_packs_epi32(xmm0, xmm2);

	in4 = xmm0;

	/////////////////////
	//ROW 5
	/////////////////////
	xmm0 = in5;
	xmm1 = _mm256_shufflehi_epi16(xmm0, 0b00011011 );
	xmm0 = _mm256_shuffle_epi32(xmm0, 0b01000100 );
	xmm1 = _mm256_shuffle_epi32(xmm1, 0b11101110);

	xmm2 = xmm0;
	xmm0 = _mm256_adds_epi16(xmm0, xmm1);
	xmm2 = _mm256_subs_epi16(xmm2, xmm1);

	xmm0 = _mm256_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm256_shuffle_epi32(xmm0, 0b01001110);

	temp1 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab4_256[16]));
	temp2 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab4_256[32]));
	temp3 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab4_256[48]));
	temp4 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab4_256[0]));

	xmm0 = _mm256_add_epi32(temp4, temp1);
	xmm2 = _mm256_add_epi32(temp3, temp2);

	xmm0 = _mm256_add_epi32(xmm0, round);
	xmm2 = _mm256_add_epi32(xmm2, round);

	xmm0 = _mm256_srai_epi32(xmm0, SHIFT_FRW_ROW);
	xmm2 = _mm256_srai_epi32(xmm2, SHIFT_FRW_ROW);

	xmm0 = _mm256_packs_epi32(xmm0, xmm2);

	in5 = xmm0;

	/////////////////////
	//ROW 6
	/////////////////////
	xmm0 = in6;
	xmm1 = _mm256_shufflehi_epi16(xmm0, 0b00011011);
	xmm0 = _mm256_shuffle_epi32(xmm0, 0b01000100);
	xmm1 = _mm256_shuffle_epi32(xmm1, 0b11101110);

	xmm2 = xmm0;
	xmm0 = _mm256_adds_epi16(xmm0, xmm1);
	xmm2 = _mm256_subs_epi16(xmm2, xmm1);

	xmm0 = _mm256_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm256_shuffle_epi32(xmm0, 0b01001110);

	temp1 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab3_256[16]));
	temp2 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab3_256[32]));
	temp3 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab3_256[48]));
	temp4 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab3_256[0]));

	xmm0 = _mm256_add_epi32(temp4, temp1);
	xmm2 = _mm256_add_epi32(temp3, temp2);

	xmm0 = _mm256_add_epi32(xmm0, round);
	xmm2 = _mm256_add_epi32(xmm2, round);

	xmm0 = _mm256_srai_epi32(xmm0, SHIFT_FRW_ROW);
	xmm2 = _mm256_srai_epi32(xmm2, SHIFT_FRW_ROW);

	xmm0 = _mm256_packs_epi32(xmm0, xmm2);

	in6 = xmm0;

	/////////////////////
	//ROW 7
	/////////////////////
	xmm0 = in7;
	xmm1 = _mm256_shufflehi_epi16(xmm0, 0b00011011 );
	xmm0 = _mm256_shuffle_epi32(xmm0, 0b01000100 );
	xmm1 = _mm256_shuffle_epi32(xmm1, 0b11101110);

	xmm2 = xmm0;
	xmm0 = _mm256_adds_epi16(xmm0, xmm1);
	xmm2 = _mm256_subs_epi16(xmm2, xmm1);

	xmm0 = _mm256_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm256_shuffle_epi32(xmm0, 0b01001110);

	temp1 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab2_256[16]));
	temp2 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab2_256[32]));
	temp3 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab2_256[48]));
	temp4 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab2_256[0]));

	xmm0 = _mm256_add_epi32(temp4, temp1);
	xmm2 = _mm256_add_epi32(temp3, temp2);

	xmm0 = _mm256_add_epi32(xmm0, round);
	xmm2 = _mm256_add_epi32(xmm2, round);

	xmm0 = _mm256_srai_epi32(xmm0, SHIFT_FRW_ROW);
	xmm2 = _mm256_srai_epi32(xmm2, SHIFT_FRW_ROW);

	xmm0 = _mm256_packs_epi32(xmm0, xmm2);

	in7 = xmm0;

	//===================
	//BEGIN QUANTIZATION. We eliminate the 4 shift back and forth by doing DCT and QUANTIZE together! 
	// This also improves the quality slightly due to less rounding errors...
	//===================

	//abs source
	__m256i b0 = _mm256_abs_epi16(in0);
	__m256i b1 = _mm256_abs_epi16(in1);
	__m256i b2 = _mm256_abs_epi16(in2);
	__m256i b3 = _mm256_abs_epi16(in3);
	__m256i b4 = _mm256_abs_epi16(in4);
	__m256i b5 = _mm256_abs_epi16(in5);
	__m256i b6 = _mm256_abs_epi16(in6);
	__m256i b7 = _mm256_abs_epi16(in7);

	//////shift 4 bits
	//b0 = _mm256_slli_epi16(b0, 4);
	//b1 = _mm256_slli_epi16(b1, 4);
	//b2 = _mm256_slli_epi16(b2, 4);
	//b3 = _mm256_slli_epi16(b3, 4);
	//b4 = _mm256_slli_epi16(b4, 4);
	//b5 = _mm256_slli_epi16(b5, 4);
	//b6 = _mm256_slli_epi16(b6, 4);
	//b7 = _mm256_slli_epi16(b7, 4);

	//load correction
	__m256i c0 = _mm256_load_si256((__m256i*) & matrix[0]);
	__m256i c1 = _mm256_load_si256((__m256i*) & matrix[16]);
	__m256i c2 = _mm256_load_si256((__m256i*) & matrix[32]);
	__m256i c3 = _mm256_load_si256((__m256i*) & matrix[48]);
	__m256i c4 = _mm256_load_si256((__m256i*) & matrix[64]);
	__m256i c5 = _mm256_load_si256((__m256i*) & matrix[80]);
	__m256i c6 = _mm256_load_si256((__m256i*) & matrix[96]);
	__m256i c7 = _mm256_load_si256((__m256i*) & matrix[112]);

	//add correction
	b0 = _mm256_add_epi16(b0, c0);
	b1 = _mm256_add_epi16(b1, c1);
	b2 = _mm256_add_epi16(b2, c2);
	b3 = _mm256_add_epi16(b3, c3);
	b4 = _mm256_add_epi16(b4, c4);
	b5 = _mm256_add_epi16(b5, c5);
	b6 = _mm256_add_epi16(b6, c6);
	b7 = _mm256_add_epi16(b7, c7);

	//load reciprocal
	c0 = _mm256_load_si256((__m256i*) & matrix[128]);
	c1 = _mm256_load_si256((__m256i*) & matrix[144]);
	c2 = _mm256_load_si256((__m256i*) & matrix[160]);
	c3 = _mm256_load_si256((__m256i*) & matrix[176]);
	c4 = _mm256_load_si256((__m256i*) & matrix[192]);
	c5 = _mm256_load_si256((__m256i*) & matrix[208]);
	c6 = _mm256_load_si256((__m256i*) & matrix[224]);
	c7 = _mm256_load_si256((__m256i*) & matrix[240]);


	//multiply reciprocal
	b0 = _mm256_mulhi_epu16(b0, c0);
	b1 = _mm256_mulhi_epu16(b1, c1);
	b2 = _mm256_mulhi_epu16(b2, c2);
	b3 = _mm256_mulhi_epu16(b3, c3);
	b4 = _mm256_mulhi_epu16(b4, c4);
	b5 = _mm256_mulhi_epu16(b5, c5);
	b6 = _mm256_mulhi_epu16(b6, c6);
	b7 = _mm256_mulhi_epu16(b7, c7);

	//load scale
	c0 = _mm256_load_si256((__m256i*) & matrix[256]);
	c1 = _mm256_load_si256((__m256i*) & matrix[272]);
	c2 = _mm256_load_si256((__m256i*) & matrix[288]);
	c3 = _mm256_load_si256((__m256i*) & matrix[304]);
	c4 = _mm256_load_si256((__m256i*) & matrix[320]);
	c5 = _mm256_load_si256((__m256i*) & matrix[336]);
	c6 = _mm256_load_si256((__m256i*) & matrix[352]);
	c7 = _mm256_load_si256((__m256i*) & matrix[368]);

	//multiply scale
	b0 = _mm256_mulhi_epu16(b0, c0);
	b1 = _mm256_mulhi_epu16(b1, c1);
	b2 = _mm256_mulhi_epu16(b2, c2);
	b3 = _mm256_mulhi_epu16(b3, c3);
	b4 = _mm256_mulhi_epu16(b4, c4);
	b5 = _mm256_mulhi_epu16(b5, c5);
	b6 = _mm256_mulhi_epu16(b6, c6);
	b7 = _mm256_mulhi_epu16(b7, c7);

	//sign
	in0 = _mm256_sign_epi16(b0, in0);
	in1 = _mm256_sign_epi16(b1, in1);
	in2 = _mm256_sign_epi16(b2, in2);
	in3 = _mm256_sign_epi16(b3, in3);
	in4 = _mm256_sign_epi16(b4, in4);
	in5 = _mm256_sign_epi16(b5, in5);
	in6 = _mm256_sign_epi16(b6, in6);
	in7 = _mm256_sign_epi16(b7, in7);

	//===================
	//BEGIN ZIG ZAG. ~38 instructions. Probably not optimal, but sure beats using a loop!
	//===================

	__m256i r0 = _mm256_unpacklo_epi16(in0, in1); 	//0	8	1	9	2	10	3	11
	__m256i r1 = _mm256_unpackhi_epi16(in0, in1); 	//4	12	5	13	6	14	7	15
	__m256i r2 = _mm256_unpacklo_epi16(in2, in3); 	// 16	24	17	25	18	26	19	27
	__m256i r3 = _mm256_unpackhi_epi16(in2, in3); 	//20	28	21	29	22	30	23	31
	__m256i r4 = _mm256_unpacklo_epi16(in4, in5); 	//32	40	33	41	34	42	35	43
	__m256i r5 = _mm256_unpackhi_epi16(in4, in5); 	//36	44	37	45	38	46	39	47
	__m256i r6 = _mm256_unpacklo_epi16(in6, in7); 	//48	56	49	57	50	58	51	59
	__m256i r7 = _mm256_unpackhi_epi16(in6, in7); 	//52	60	53	61	54	62	55	63		

	in0 = _mm256_shuffle_epi8(r0, _mm256_set_epi8(11, 10, 13, 12, 9, 8, 7, 6, -1, -1, 3, 2, 5, 4, 1, 0, 11, 10, 13, 12, 9, 8, 7, 6, -1, -1, 3, 2, 5, 4, 1, 0));
	in2 = _mm256_slli_si256(in2, 6);
	in0 = _mm256_blend_epi16(in0, in2, 0x8);
	__m256i t = _mm256_blend_epi16(r2, r4, 1);
	in1 = _mm256_blend_epi16(r0, r1, 5);
	t = _mm256_shuffle_epi8(t, _mm256_set_epi8(-1, -1, -1, -1, -1, -1, 9, 8, 7, 6, 1, 0, 3, 2, 5, 4, -1, -1, -1, -1, -1, -1, 9, 8, 7, 6, 1, 0, 3, 2, 5, 4));
	in1 = _mm256_shuffle_epi8(in1, _mm256_set_epi8(5, 4, 1, 0, 15, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 5, 4, 1, 0, 15, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1));
	in1 = _mm256_or_si256(in1, t);
	t = _mm256_alignr_epi8(r6, r1, 2);
	in2 = _mm256_blend_epi16(r4, r2, 96);
	in2 = _mm256_blend_epi16(in2, t, 1 + 128);
	in2 = _mm256_shuffle_epi8(in2, _mm256_set_epi8(9, 8, 7, 6, 15, 14, 3, 2, 5, 4, 11, 10, 13, 12, 1, 0, 9, 8, 7, 6, 15, 14, 3, 2, 5, 4, 11, 10, 13, 12, 1, 0));
	t = _mm256_blend_epi16(r1, r3, 7);
	t = _mm256_blend_epi16(t, r2, 128);
	in3 = _mm256_shuffle_epi8(t, _mm256_set_epi8(3, 2, 5, 4, 11, 10, 13, 12, 9, 8, 7, 6, 1, 0, 15, 14, 3, 2, 5, 4, 11, 10, 13, 12, 9, 8, 7, 6, 1, 0, 15, 14));
	t = _mm256_blend_epi16(r4, r6, 30);
	t = _mm256_blend_epi16(t, r5, 1);
	in4 = _mm256_shuffle_epi8(t, _mm256_set_epi8(1, 0, 15, 14, 9, 8, 7, 6, 3, 2, 5, 4, 11, 10, 13, 12, 1, 0, 15, 14, 9, 8, 7, 6, 3, 2, 5, 4, 11, 10, 13, 12));
	t = _mm256_alignr_epi8(r6, r1, 14);
	in5 = _mm256_blend_epi16(r3, r5, 6);
	in5 = _mm256_blend_epi16(in5, t, 1 + 128);
	in5 = _mm256_shuffle_epi8(in5, _mm256_set_epi8(15, 14, 3, 2, 5, 4, 11, 10, 13, 12, 1, 0, 9, 8, 7, 6, 15, 14, 3, 2, 5, 4, 11, 10, 13, 12, 1, 0, 9, 8, 7, 6));
	in6 = _mm256_blend_epi16(r5, r3, 128);
	t = _mm256_blend_epi16(r6, r7, 1);
	t = _mm256_shuffle_epi8(t, _mm256_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 0, 15, 14, 11, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 0, 15, 14, 11, 10));
	in6 = _mm256_shuffle_epi8(in6, _mm256_set_epi8(11, 10, 13, 12, 15, 14, 9, 8, 7, 6, -1, -1, -1, -1, -1, -1, 11, 10, 13, 12, 15, 14, 9, 8, 7, 6, -1, -1, -1, -1, -1, -1));
	r5 = _mm256_srli_si256(r5, 6);
	in6 = _mm256_or_si256(in6, t);
	in7 = _mm256_shuffle_epi8(r7, _mm256_set_epi8(15, 14, 11, 10, 13, 12, -1, -1, 9, 8, 7, 6, 3, 2, 5, 4, 15, 14, 11, 10, 13, 12, -1, -1, 9, 8, 7, 6, 3, 2, 5, 4));
	in7 = _mm256_blend_epi16(in7, r5, 0x10);

	*out0 = in0;
	*out1 = in1;
	*out2 = in2;
	*out3 = in3;
	*out4 = in4;
	*out5 = in5;
	*out6 = in6;
	*out7 = in7;
}

//Exported entry points for the kernel tests; the encode plane loops call the
//always-inline copies so the eight output vectors never round-trip through memory.
void VMX_FDCT_8X8_QUANT_ZIG_256(const BYTE* src, int stride, unsigned short* matrix, short addVal, __m256i* out0, __m256i* out1, __m256i* out2, __m256i* out3, __m256i* out4, __m256i* out5, __m256i* out6, __m256i* out7) {
	VMX_FDCT_8X8_QUANT_ZIG_256T<VMX_SRC_PLANAR>(src, stride, matrix, addVal, out0, out1, out2, out3, out4, out5, out6, out7);
}




//Forward DCT8x8 + Quantize + ZigZag for 16bit input
static VMX_ALWAYS_INLINE void VMX_FDCT_8X8_QUANT_ZIG_256_16_Inline(const BYTE* src, int stride, unsigned short* matrix, short addVal, __m256i* out0, __m256i* out1, __m256i* out2, __m256i* out3, __m256i* out4, __m256i* out5, __m256i* out6, __m256i* out7) {

	// Load input
	__m256i in0 = _mm256_loadu_si256((__m256i*) & src[0]);
	src += stride;
	__m256i in1 = _mm256_loadu_si256((__m256i*) & src[0]);
	src += stride;
	__m256i in2 = _mm256_loadu_si256((__m256i*) & src[0]);
	src += stride;
	__m256i in3 = _mm256_loadu_si256((__m256i*) & src[0]);
	src += stride;
	__m256i in4 = _mm256_loadu_si256((__m256i*) & src[0]);
	src += stride;
	__m256i in5 = _mm256_loadu_si256((__m256i*) & src[0]);
	src += stride;
	__m256i in6 = _mm256_loadu_si256((__m256i*) & src[0]);
	src += stride;
	__m256i in7 = _mm256_loadu_si256((__m256i*) & src[0]);
	src += stride;

	//Shift down by 6 bits, as actual DCT range is between -512 and +512
	in0 = _mm256_srli_epi16(in0, 6);
	in1 = _mm256_srli_epi16(in1, 6);
	in2 = _mm256_srli_epi16(in2, 6);
	in3 = _mm256_srli_epi16(in3, 6);
	in4 = _mm256_srli_epi16(in4, 6);
	in5 = _mm256_srli_epi16(in5, 6);
	in6 = _mm256_srli_epi16(in6, 6);
	in7 = _mm256_srli_epi16(in7, 6);

	__m256i vadd = _mm256_set1_epi16(addVal);
	in0 = _mm256_adds_epi16(in0, vadd);
	in1 = _mm256_adds_epi16(in1, vadd);
	in2 = _mm256_adds_epi16(in2, vadd);
	in3 = _mm256_adds_epi16(in3, vadd);
	in4 = _mm256_adds_epi16(in4, vadd);
	in5 = _mm256_adds_epi16(in5, vadd);
	in6 = _mm256_adds_epi16(in6, vadd);
	in7 = _mm256_adds_epi16(in7, vadd);


	// Load input data
	__m256i xmm0 = in0;
	__m256i xmm2 = in2;
	__m256i xmm3 = xmm0;
	__m256i xmm4 = xmm2;
	__m256i xmm7 = in7;
	__m256i xmm5 = in5;

	// First stage
	xmm0 = _mm256_subs_epi16(xmm0, xmm7);
	xmm7 = _mm256_adds_epi16(xmm7, xmm3);
	xmm2 = _mm256_subs_epi16(xmm2, xmm5);
	xmm5 = _mm256_adds_epi16(xmm5, xmm4);

	xmm3 = in3;
	xmm4 = in4;
	__m256i xmm1 = xmm3;
	xmm3 = _mm256_subs_epi16(xmm3, xmm4);
	xmm4 = _mm256_adds_epi16(xmm4, xmm1);

	__m256i xmm6 = in6;
	xmm1 = in1;
	__m256i tmp = xmm1;
	xmm1 = _mm256_subs_epi16(xmm1, xmm6);
	xmm6 = _mm256_adds_epi16(xmm6, tmp);

	// Second stage
	__m256i tm03 = _mm256_subs_epi16(xmm7, xmm4);
	__m256i tm12 = _mm256_subs_epi16(xmm6, xmm5);
	xmm4 = _mm256_adds_epi16(xmm4, xmm4);
	xmm5 = _mm256_adds_epi16(xmm5, xmm5);

	__m256i tp03 = _mm256_adds_epi16(xmm4, tm03);
	__m256i tp12 = _mm256_adds_epi16(xmm5, tm12);

	// Shift operations
	xmm2 = _mm256_slli_epi16(xmm2, SHIFT_FRW_COL10 + 1);
	xmm1 = _mm256_slli_epi16(xmm1, SHIFT_FRW_COL10 + 1);
	tp03 = _mm256_slli_epi16(tp03, SHIFT_FRW_COL10);
	tp12 = _mm256_slli_epi16(tp12, SHIFT_FRW_COL10);
	tm03 = _mm256_slli_epi16(tm03, SHIFT_FRW_COL10);
	tm12 = _mm256_slli_epi16(tm12, SHIFT_FRW_COL10);
	xmm3 = _mm256_slli_epi16(xmm3, SHIFT_FRW_COL10);
	xmm0 = _mm256_slli_epi16(xmm0, SHIFT_FRW_COL10);

	// Output calculations
	in4 = _mm256_subs_epi16(tp03, tp12);
	__m256i diff = _mm256_subs_epi16(xmm1, xmm2);
	tp12 = _mm256_adds_epi16(tp12, tp12);
	xmm2 = _mm256_adds_epi16(xmm2, xmm2);
	in0 = _mm256_adds_epi16(tp12, in4);

	__m256i sum = _mm256_adds_epi16(xmm2, diff);

	// Tan2
	__m256i tan2v = _mm256_set1_epi16(FDCT_TAN2);
	__m256i tmp1 = _mm256_mulhi_epi16(tan2v, tm03);
	in6 = _mm256_subs_epi16(tmp1, tm12);
	__m256i tmp2 = _mm256_mulhi_epi16(tan2v, tm12);
	in2 = _mm256_adds_epi16(tmp2, tm03);

	// Sqrt2
	__m256i sqrt2v = _mm256_set1_epi16(FDCT_SQRT2);
	__m256i rounder = _mm256_set1_epi16(FDCT_ROUND1);

	__m256i tp65 = _mm256_mulhi_epi16(sum, sqrt2v);
	in2 = _mm256_or_si256(in2, rounder);
	in6 = _mm256_or_si256(in6, rounder);
	__m256i tm65 = _mm256_mulhi_epi16(diff, sqrt2v);
	tp65 = _mm256_or_si256(tp65, rounder);

	// Final calculations
	__m256i tm465 = _mm256_subs_epi16(xmm3, tm65);
	__m256i tm765 = _mm256_subs_epi16(xmm0, tp65);
	__m256i tp765 = _mm256_adds_epi16(tp65, xmm0);
	__m256i tp465 = _mm256_adds_epi16(tm65, xmm3);

	__m256i tan3v = _mm256_set1_epi16(FDCT_TAN3);
	__m256i tan1v = _mm256_set1_epi16(FDCT_TAN1);

	__m256i tmp3 = _mm256_mulhi_epi16(tm465, tan3v);
	__m256i tmp4 = _mm256_mulhi_epi16(tp465, tan1v);
	tmp3 = _mm256_adds_epi16(tmp3, tm465);

	__m256i tmp5 = _mm256_mulhi_epi16(tm765, tan3v);
	tmp5 = _mm256_adds_epi16(tmp5, tm765);
	__m256i tmp6 = _mm256_mulhi_epi16(tp765, tan1v);

	in1 = _mm256_adds_epi16(tmp4, tp765);
	in3 = _mm256_subs_epi16(tm765, tmp3);
	in5 = _mm256_adds_epi16(tm465, tmp5);
	in7 = _mm256_subs_epi16(tmp6, tp465);

	__m256i round = _mm256_set1_epi32(RND_FRW_ROW10);

	/////////////////////
	//ROW 0
	/////////////////////
	xmm0 = in0;
	xmm1 = _mm256_shufflehi_epi16(xmm0, 0b00011011);
	xmm0 = _mm256_shuffle_epi32(xmm0, 0b01000100);
	xmm1 = _mm256_shuffle_epi32(xmm1, 0b11101110);

	xmm2 = xmm0;
	xmm0 = _mm256_adds_epi16(xmm0, xmm1);
	xmm2 = _mm256_subs_epi16(xmm2, xmm1);

	xmm0 = _mm256_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm256_shuffle_epi32(xmm0, 0b01001110);

	__m256i temp1 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab1_256[16]));
	__m256i temp2 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab1_256[32]));
	__m256i temp3 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab1_256[48]));
	__m256i temp4 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab1_256[0]));

	xmm0 = _mm256_add_epi32(temp4, temp1);
	xmm2 = _mm256_add_epi32(temp3, temp2);

	xmm0 = _mm256_add_epi32(xmm0, round);
	xmm2 = _mm256_add_epi32(xmm2, round);

	xmm0 = _mm256_srai_epi32(xmm0, SHIFT_FRW_ROW10);
	xmm2 = _mm256_srai_epi32(xmm2, SHIFT_FRW_ROW10);

	xmm0 = _mm256_packs_epi32(xmm0, xmm2);

	in0 = xmm0;

	/////////////////////
	//ROW 1
	/////////////////////
	xmm0 = in1;
	xmm1 = _mm256_shufflehi_epi16(xmm0, 0b00011011);
	xmm0 = _mm256_shuffle_epi32(xmm0, 0b01000100);
	xmm1 = _mm256_shuffle_epi32(xmm1, 0b11101110);

	xmm2 = xmm0;
	xmm0 = _mm256_adds_epi16(xmm0, xmm1);
	xmm2 = _mm256_subs_epi16(xmm2, xmm1);

	xmm0 = _mm256_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm256_shuffle_epi32(xmm0, 0b01001110);

	temp1 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab2_256[16]));
	temp2 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab2_256[32]));
	temp3 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab2_256[48]));
	temp4 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab2_256[0]));

	xmm0 = _mm256_add_epi32(temp4, temp1);
	xmm2 = _mm256_add_epi32(temp3, temp2);

	xmm0 = _mm256_add_epi32(xmm0, round);
	xmm2 = _mm256_add_epi32(xmm2, round);

	xmm0 = _mm256_srai_epi32(xmm0, SHIFT_FRW_ROW10);
	xmm2 = _mm256_srai_epi32(xmm2, SHIFT_FRW_ROW10);

	xmm0 = _mm256_packs_epi32(xmm0, xmm2);

	in1 = xmm0;

	/////////////////////
	//ROW 2
	/////////////////////
	xmm0 = in2;
	xmm1 = _mm256_shufflehi_epi16(xmm0, 0b00011011);
	xmm0 = _mm256_shuffle_epi32(xmm0, 0b01000100);
	xmm1 = _mm256_shuffle_epi32(xmm1, 0b11101110);

	xmm2 = xmm0;
	xmm0 = _mm256_adds_epi16(xmm0, xmm1);
	xmm2 = _mm256_subs_epi16(xmm2, xmm1);

	xmm0 = _mm256_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm256_shuffle_epi32(xmm0, 0b01001110);

	temp1 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab3_256[16]));
	temp2 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab3_256[32]));
	temp3 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab3_256[48]));
	temp4 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab3_256[0]));

	xmm0 = _mm256_add_epi32(temp4, temp1);
	xmm2 = _mm256_add_epi32(temp3, temp2);

	xmm0 = _mm256_add_epi32(xmm0, round);
	xmm2 = _mm256_add_epi32(xmm2, round);

	xmm0 = _mm256_srai_epi32(xmm0, SHIFT_FRW_ROW10);
	xmm2 = _mm256_srai_epi32(xmm2, SHIFT_FRW_ROW10);

	xmm0 = _mm256_packs_epi32(xmm0, xmm2);

	in2 = xmm0;

	/////////////////////
	//ROW 3
	/////////////////////
	xmm0 = in3;
	xmm1 = _mm256_shufflehi_epi16(xmm0, 0b00011011);
	xmm0 = _mm256_shuffle_epi32(xmm0, 0b01000100);
	xmm1 = _mm256_shuffle_epi32(xmm1, 0b11101110);

	xmm2 = xmm0;
	xmm0 = _mm256_adds_epi16(xmm0, xmm1);
	xmm2 = _mm256_subs_epi16(xmm2, xmm1);

	xmm0 = _mm256_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm256_shuffle_epi32(xmm0, 0b01001110);

	temp1 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab4_256[16]));
	temp2 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab4_256[32]));
	temp3 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab4_256[48]));
	temp4 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab4_256[0]));

	xmm0 = _mm256_add_epi32(temp4, temp1);
	xmm2 = _mm256_add_epi32(temp3, temp2);

	xmm0 = _mm256_add_epi32(xmm0, round);
	xmm2 = _mm256_add_epi32(xmm2, round);

	xmm0 = _mm256_srai_epi32(xmm0, SHIFT_FRW_ROW10);
	xmm2 = _mm256_srai_epi32(xmm2, SHIFT_FRW_ROW10);

	xmm0 = _mm256_packs_epi32(xmm0, xmm2);

	in3 = xmm0;

	/////////////////////
	//ROW 4
	/////////////////////
	xmm0 = in4;
	xmm1 = _mm256_shufflehi_epi16(xmm0, 0b00011011);
	xmm0 = _mm256_shuffle_epi32(xmm0, 0b01000100);
	xmm1 = _mm256_shuffle_epi32(xmm1, 0b11101110);

	xmm2 = xmm0;
	xmm0 = _mm256_adds_epi16(xmm0, xmm1);
	xmm2 = _mm256_subs_epi16(xmm2, xmm1);

	xmm0 = _mm256_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm256_shuffle_epi32(xmm0, 0b01001110);

	temp1 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab1_256[16]));
	temp2 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab1_256[32]));
	temp3 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab1_256[48]));
	temp4 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab1_256[0]));

	xmm0 = _mm256_add_epi32(temp4, temp1);
	xmm2 = _mm256_add_epi32(temp3, temp2);

	xmm0 = _mm256_add_epi32(xmm0, round);
	xmm2 = _mm256_add_epi32(xmm2, round);

	xmm0 = _mm256_srai_epi32(xmm0, SHIFT_FRW_ROW10);
	xmm2 = _mm256_srai_epi32(xmm2, SHIFT_FRW_ROW10);

	xmm0 = _mm256_packs_epi32(xmm0, xmm2);

	in4 = xmm0;

	/////////////////////
	//ROW 5
	/////////////////////
	xmm0 = in5;
	xmm1 = _mm256_shufflehi_epi16(xmm0, 0b00011011);
	xmm0 = _mm256_shuffle_epi32(xmm0, 0b01000100);
	xmm1 = _mm256_shuffle_epi32(xmm1, 0b11101110);

	xmm2 = xmm0;
	xmm0 = _mm256_adds_epi16(xmm0, xmm1);
	xmm2 = _mm256_subs_epi16(xmm2, xmm1);

	xmm0 = _mm256_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm256_shuffle_epi32(xmm0, 0b01001110);

	temp1 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab4_256[16]));
	temp2 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab4_256[32]));
	temp3 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab4_256[48]));
	temp4 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab4_256[0]));

	xmm0 = _mm256_add_epi32(temp4, temp1);
	xmm2 = _mm256_add_epi32(temp3, temp2);

	xmm0 = _mm256_add_epi32(xmm0, round);
	xmm2 = _mm256_add_epi32(xmm2, round);

	xmm0 = _mm256_srai_epi32(xmm0, SHIFT_FRW_ROW10);
	xmm2 = _mm256_srai_epi32(xmm2, SHIFT_FRW_ROW10);

	xmm0 = _mm256_packs_epi32(xmm0, xmm2);

	in5 = xmm0;

	/////////////////////
	//ROW 6
	/////////////////////
	xmm0 = in6;
	xmm1 = _mm256_shufflehi_epi16(xmm0, 0b00011011);
	xmm0 = _mm256_shuffle_epi32(xmm0, 0b01000100);
	xmm1 = _mm256_shuffle_epi32(xmm1, 0b11101110);

	xmm2 = xmm0;
	xmm0 = _mm256_adds_epi16(xmm0, xmm1);
	xmm2 = _mm256_subs_epi16(xmm2, xmm1);

	xmm0 = _mm256_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm256_shuffle_epi32(xmm0, 0b01001110);

	temp1 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab3_256[16]));
	temp2 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab3_256[32]));
	temp3 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab3_256[48]));
	temp4 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab3_256[0]));

	xmm0 = _mm256_add_epi32(temp4, temp1);
	xmm2 = _mm256_add_epi32(temp3, temp2);

	xmm0 = _mm256_add_epi32(xmm0, round);
	xmm2 = _mm256_add_epi32(xmm2, round);

	xmm0 = _mm256_srai_epi32(xmm0, SHIFT_FRW_ROW10);
	xmm2 = _mm256_srai_epi32(xmm2, SHIFT_FRW_ROW10);

	xmm0 = _mm256_packs_epi32(xmm0, xmm2);

	in6 = xmm0;

	/////////////////////
	//ROW 7
	/////////////////////
	xmm0 = in7;
	xmm1 = _mm256_shufflehi_epi16(xmm0, 0b00011011);
	xmm0 = _mm256_shuffle_epi32(xmm0, 0b01000100);
	xmm1 = _mm256_shuffle_epi32(xmm1, 0b11101110);

	xmm2 = xmm0;
	xmm0 = _mm256_adds_epi16(xmm0, xmm1);
	xmm2 = _mm256_subs_epi16(xmm2, xmm1);

	xmm0 = _mm256_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm256_shuffle_epi32(xmm0, 0b01001110);

	temp1 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab2_256[16]));
	temp2 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab2_256[32]));
	temp3 = _mm256_madd_epi16(xmm2, *((__m256i*) & ftab2_256[48]));
	temp4 = _mm256_madd_epi16(xmm0, *((__m256i*) & ftab2_256[0]));

	xmm0 = _mm256_add_epi32(temp4, temp1);
	xmm2 = _mm256_add_epi32(temp3, temp2);

	xmm0 = _mm256_add_epi32(xmm0, round);
	xmm2 = _mm256_add_epi32(xmm2, round);

	xmm0 = _mm256_srai_epi32(xmm0, SHIFT_FRW_ROW10);
	xmm2 = _mm256_srai_epi32(xmm2, SHIFT_FRW_ROW10);

	xmm0 = _mm256_packs_epi32(xmm0, xmm2);

	in7 = xmm0;

	//===================
	//BEGIN QUANTIZATION. We eliminate the 4 shift back and forth by doing DCT and QUANTIZE together! 
	// This also improves the quality slightly due to less rounding errors...
	//===================

	//abs source
	__m256i b0 = _mm256_abs_epi16(in0);
	__m256i b1 = _mm256_abs_epi16(in1);
	__m256i b2 = _mm256_abs_epi16(in2);
	__m256i b3 = _mm256_abs_epi16(in3);
	__m256i b4 = _mm256_abs_epi16(in4);
	__m256i b5 = _mm256_abs_epi16(in5);
	__m256i b6 = _mm256_abs_epi16(in6);
	__m256i b7 = _mm256_abs_epi16(in7);

	//////shift 4 bits
	//b0 = _mm256_slli_epi16(b0, 4);
	//b1 = _mm256_slli_epi16(b1, 4);
	//b2 = _mm256_slli_epi16(b2, 4);
	//b3 = _mm256_slli_epi16(b3, 4);
	//b4 = _mm256_slli_epi16(b4, 4);
	//b5 = _mm256_slli_epi16(b5, 4);
	//b6 = _mm256_slli_epi16(b6, 4);
	//b7 = _mm256_slli_epi16(b7, 4);

	//load correction
	__m256i c0 = _mm256_load_si256((__m256i*) & matrix[0]);
	__m256i c1 = _mm256_load_si256((__m256i*) & matrix[16]);
	__m256i c2 = _mm256_load_si256((__m256i*) & matrix[32]);
	__m256i c3 = _mm256_load_si256((__m256i*) & matrix[48]);
	__m256i c4 = _mm256_load_si256((__m256i*) & matrix[64]);
	__m256i c5 = _mm256_load_si256((__m256i*) & matrix[80]);
	__m256i c6 = _mm256_load_si256((__m256i*) & matrix[96]);
	__m256i c7 = _mm256_load_si256((__m256i*) & matrix[112]);

	//add correction
	b0 = _mm256_add_epi16(b0, c0);
	b1 = _mm256_add_epi16(b1, c1);
	b2 = _mm256_add_epi16(b2, c2);
	b3 = _mm256_add_epi16(b3, c3);
	b4 = _mm256_add_epi16(b4, c4);
	b5 = _mm256_add_epi16(b5, c5);
	b6 = _mm256_add_epi16(b6, c6);
	b7 = _mm256_add_epi16(b7, c7);

	//load reciprocal
	c0 = _mm256_load_si256((__m256i*) & matrix[128]);
	c1 = _mm256_load_si256((__m256i*) & matrix[144]);
	c2 = _mm256_load_si256((__m256i*) & matrix[160]);
	c3 = _mm256_load_si256((__m256i*) & matrix[176]);
	c4 = _mm256_load_si256((__m256i*) & matrix[192]);
	c5 = _mm256_load_si256((__m256i*) & matrix[208]);
	c6 = _mm256_load_si256((__m256i*) & matrix[224]);
	c7 = _mm256_load_si256((__m256i*) & matrix[240]);


	//multiply reciprocal
	b0 = _mm256_mulhi_epu16(b0, c0);
	b1 = _mm256_mulhi_epu16(b1, c1);
	b2 = _mm256_mulhi_epu16(b2, c2);
	b3 = _mm256_mulhi_epu16(b3, c3);
	b4 = _mm256_mulhi_epu16(b4, c4);
	b5 = _mm256_mulhi_epu16(b5, c5);
	b6 = _mm256_mulhi_epu16(b6, c6);
	b7 = _mm256_mulhi_epu16(b7, c7);

	//load scale
	c0 = _mm256_load_si256((__m256i*) & matrix[256]);
	c1 = _mm256_load_si256((__m256i*) & matrix[272]);
	c2 = _mm256_load_si256((__m256i*) & matrix[288]);
	c3 = _mm256_load_si256((__m256i*) & matrix[304]);
	c4 = _mm256_load_si256((__m256i*) & matrix[320]);
	c5 = _mm256_load_si256((__m256i*) & matrix[336]);
	c6 = _mm256_load_si256((__m256i*) & matrix[352]);
	c7 = _mm256_load_si256((__m256i*) & matrix[368]);

	//multiply scale
	b0 = _mm256_mulhi_epu16(b0, c0);
	b1 = _mm256_mulhi_epu16(b1, c1);
	b2 = _mm256_mulhi_epu16(b2, c2);
	b3 = _mm256_mulhi_epu16(b3, c3);
	b4 = _mm256_mulhi_epu16(b4, c4);
	b5 = _mm256_mulhi_epu16(b5, c5);
	b6 = _mm256_mulhi_epu16(b6, c6);
	b7 = _mm256_mulhi_epu16(b7, c7);

	//sign
	in0 = _mm256_sign_epi16(b0, in0);
	in1 = _mm256_sign_epi16(b1, in1);
	in2 = _mm256_sign_epi16(b2, in2);
	in3 = _mm256_sign_epi16(b3, in3);
	in4 = _mm256_sign_epi16(b4, in4);
	in5 = _mm256_sign_epi16(b5, in5);
	in6 = _mm256_sign_epi16(b6, in6);
	in7 = _mm256_sign_epi16(b7, in7);

	//===================
	//BEGIN ZIG ZAG. ~38 instructions. Probably not optimal, but sure beats using a loop!
	//===================

	__m256i r0 = _mm256_unpacklo_epi16(in0, in1); 	//0	8	1	9	2	10	3	11
	__m256i r1 = _mm256_unpackhi_epi16(in0, in1); 	//4	12	5	13	6	14	7	15
	__m256i r2 = _mm256_unpacklo_epi16(in2, in3); 	// 16	24	17	25	18	26	19	27
	__m256i r3 = _mm256_unpackhi_epi16(in2, in3); 	//20	28	21	29	22	30	23	31
	__m256i r4 = _mm256_unpacklo_epi16(in4, in5); 	//32	40	33	41	34	42	35	43
	__m256i r5 = _mm256_unpackhi_epi16(in4, in5); 	//36	44	37	45	38	46	39	47
	__m256i r6 = _mm256_unpacklo_epi16(in6, in7); 	//48	56	49	57	50	58	51	59
	__m256i r7 = _mm256_unpackhi_epi16(in6, in7); 	//52	60	53	61	54	62	55	63		

	in0 = _mm256_shuffle_epi8(r0, _mm256_set_epi8(11, 10, 13, 12, 9, 8, 7, 6, -1, -1, 3, 2, 5, 4, 1, 0, 11, 10, 13, 12, 9, 8, 7, 6, -1, -1, 3, 2, 5, 4, 1, 0));
	in2 = _mm256_slli_si256(in2, 6);
	in0 = _mm256_blend_epi16(in0, in2, 0x8);
	__m256i t = _mm256_blend_epi16(r2, r4, 1);
	in1 = _mm256_blend_epi16(r0, r1, 5);
	t = _mm256_shuffle_epi8(t, _mm256_set_epi8(-1, -1, -1, -1, -1, -1, 9, 8, 7, 6, 1, 0, 3, 2, 5, 4, -1, -1, -1, -1, -1, -1, 9, 8, 7, 6, 1, 0, 3, 2, 5, 4));
	in1 = _mm256_shuffle_epi8(in1, _mm256_set_epi8(5, 4, 1, 0, 15, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 5, 4, 1, 0, 15, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1));
	in1 = _mm256_or_si256(in1, t);
	t = _mm256_alignr_epi8(r6, r1, 2);
	in2 = _mm256_blend_epi16(r4, r2, 96);
	in2 = _mm256_blend_epi16(in2, t, 1 + 128);
	in2 = _mm256_shuffle_epi8(in2, _mm256_set_epi8(9, 8, 7, 6, 15, 14, 3, 2, 5, 4, 11, 10, 13, 12, 1, 0, 9, 8, 7, 6, 15, 14, 3, 2, 5, 4, 11, 10, 13, 12, 1, 0));
	t = _mm256_blend_epi16(r1, r3, 7);
	t = _mm256_blend_epi16(t, r2, 128);
	in3 = _mm256_shuffle_epi8(t, _mm256_set_epi8(3, 2, 5, 4, 11, 10, 13, 12, 9, 8, 7, 6, 1, 0, 15, 14, 3, 2, 5, 4, 11, 10, 13, 12, 9, 8, 7, 6, 1, 0, 15, 14));
	t = _mm256_blend_epi16(r4, r6, 30);
	t = _mm256_blend_epi16(t, r5, 1);
	in4 = _mm256_shuffle_epi8(t, _mm256_set_epi8(1, 0, 15, 14, 9, 8, 7, 6, 3, 2, 5, 4, 11, 10, 13, 12, 1, 0, 15, 14, 9, 8, 7, 6, 3, 2, 5, 4, 11, 10, 13, 12));
	t = _mm256_alignr_epi8(r6, r1, 14);
	in5 = _mm256_blend_epi16(r3, r5, 6);
	in5 = _mm256_blend_epi16(in5, t, 1 + 128);
	in5 = _mm256_shuffle_epi8(in5, _mm256_set_epi8(15, 14, 3, 2, 5, 4, 11, 10, 13, 12, 1, 0, 9, 8, 7, 6, 15, 14, 3, 2, 5, 4, 11, 10, 13, 12, 1, 0, 9, 8, 7, 6));
	in6 = _mm256_blend_epi16(r5, r3, 128);
	t = _mm256_blend_epi16(r6, r7, 1);
	t = _mm256_shuffle_epi8(t, _mm256_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 0, 15, 14, 11, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 0, 15, 14, 11, 10));
	in6 = _mm256_shuffle_epi8(in6, _mm256_set_epi8(11, 10, 13, 12, 15, 14, 9, 8, 7, 6, -1, -1, -1, -1, -1, -1, 11, 10, 13, 12, 15, 14, 9, 8, 7, 6, -1, -1, -1, -1, -1, -1));
	r5 = _mm256_srli_si256(r5, 6);
	in6 = _mm256_or_si256(in6, t);
	in7 = _mm256_shuffle_epi8(r7, _mm256_set_epi8(15, 14, 11, 10, 13, 12, -1, -1, 9, 8, 7, 6, 3, 2, 5, 4, 15, 14, 11, 10, 13, 12, -1, -1, 9, 8, 7, 6, 3, 2, 5, 4));
	in7 = _mm256_blend_epi16(in7, r5, 0x10);

	*out0 = in0;
	*out1 = in1;
	*out2 = in2;
	*out3 = in3;
	*out4 = in4;
	*out5 = in5;
	*out6 = in6;
	*out7 = in7;
}

void VMX_FDCT_8X8_QUANT_ZIG_256_16(const BYTE* src, int stride, unsigned short* matrix, short addVal, __m256i* out0, __m256i* out1, __m256i* out2, __m256i* out3, __m256i* out4, __m256i* out5, __m256i* out6, __m256i* out7) {
	VMX_FDCT_8X8_QUANT_ZIG_256_16_Inline(src, stride, matrix, addVal, out0, out1, out2, out3, out4, out5, out6, out7);
}

//Flat-block shortcut: an 8x8 block whose 64 pixels are all equal has a forward DCT result that depends only on
//that value, the quantization matrix and addVal. The table below is filled by running the real
//VMX_FDCT_8X8_QUANT_ZIG_256 kernel on flat input for every value, so the shortcut is bit-exact by construction.
//A value is used only if its FDCT output has no non-zero AC coefficient; otherwise the full path runs.
//The table is cached per thread and rebuilt whenever the matrix contents change.
struct VMX_FlatDCTable {
	unsigned short matrix[VMX_ENCODE_MATRIX_COUNT * 2];
	short dc[2][256];
	uint8_t ok[2][256];
	int valid;
};

static void VMX_BuildFlatDCTable(VMX_FlatDCTable* t, const unsigned short* matrix)
{
	memcpy(t->matrix, matrix, sizeof(t->matrix));
	alignas(32) BYTE blk[8 * 16];
	for (int a = 0; a < 2; a++)
	{
		short addVal = a ? -128 : 0;
		for (int v = 0; v < 256; v++)
		{
			memset(blk, v, sizeof(blk));
			__m256i r[8];
			VMX_FDCT_8X8_QUANT_ZIG_256(blk, 16, (unsigned short*)matrix, addVal, &r[0], &r[1], &r[2], &r[3], &r[4], &r[5], &r[6], &r[7]);
			alignas(32) short o[128];
			for (int i = 0; i < 8; i++) _mm256_store_si256((__m256i*) & o[i * 16], r[i]);
			int ok = 1;
			for (int i = 0; i < 128; i++)
			{
				if (i == 0 || i == 8) continue;
				if (o[i]) ok = 0;
			}
			if (o[0] != o[8]) ok = 0;
			t->dc[a][v] = o[0];
			t->ok[a][v] = (uint8_t)ok;
		}
	}
	t->valid = 1;
}

static inline const VMX_FlatDCTable* VMX_GetFlatDCTable(const unsigned short* matrix)
{
	static thread_local VMX_FlatDCTable table;
	if (!table.valid || memcmp(table.matrix, matrix, sizeof(table.matrix)) != 0)
	{
		VMX_BuildFlatDCTable(&table, matrix);
	}
	return &table;
}

//True if both 8x8 blocks of the 16x8 pair at src are flat (each block's 64 pixels equal).
static inline bool VMX_IsFlatPair8(const BYTE* src, int stride)
{
	__m128i r0 = _mm_loadu_si128((const __m128i*)src);
	__m128i b = _mm_shuffle_epi8(r0, _mm_set_epi8(8, 8, 8, 8, 8, 8, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0));
	__m128i x = _mm_xor_si128(r0, b);
	if (!_mm_testz_si128(x, x)) return false; //cheap early exit for textured content
	for (int i = 1; i < 8; i++)
	{
		x = _mm_or_si128(x, _mm_xor_si128(_mm_loadu_si128((const __m128i*)(src + i * stride)), b));
	}
	return _mm_testz_si128(x, x) != 0;
}

//Same check for any source layout (see VMX_SRC_*). On success va/vb are the two blocks' values.
template<int SRC>
static inline bool VMX_IsFlatPair(const BYTE* src, int stride, BYTE* va, BYTE* vb)
{
	if (SRC == VMX_SRC_PLANAR)
	{
		if (!VMX_IsFlatPair8(src, stride)) return false;
		*va = src[0];
		*vb = src[8];
		return true;
	}
	__m256i r0 = VMX_LoadBlockPairRow256<SRC>(src);
	__m256i b = _mm256_shufflelo_epi16(r0, 0);
	b = _mm256_unpacklo_epi64(b, b); //first sample of each block, in every word of its lane
	__m256i x = _mm256_xor_si256(r0, b);
	if (!_mm256_testz_si256(x, x)) return false; //cheap early exit for textured content
	for (int i = 1; i < 8; i++)
	{
		x = _mm256_or_si256(x, _mm256_xor_si256(VMX_LoadBlockPairRow256<SRC>(src + i * stride), b));
	}
	if (!_mm256_testz_si256(x, x)) return false;
	*va = (BYTE)_mm256_extract_epi16(r0, 0);
	*vb = (BYTE)_mm256_extract_epi16(r0, 8);
	return true;
}

//16-bit flat-block shortcut: the 16-bit kernel shifts each sample right by 6 before the transform, so only
//(value >> 6) matters (0..1023) for both addVal choices. The table is again filled by running the real kernel
//on a flat pair of (idx << 6), and a block pair is flat when every one of its 8 rows has low 8 samples equal and
//high 8 samples equal.
struct VMX_FlatDCTable16 {
	unsigned short matrix[VMX_ENCODE_MATRIX_COUNT * 2];
	short dc[2][1024];
	uint8_t ok[2][1024];
	int valid;
};

static void VMX_BuildFlatDCTable16(VMX_FlatDCTable16* t, const unsigned short* matrix)
{
	memcpy(t->matrix, matrix, sizeof(t->matrix));
	alignas(32) BYTE blk[8 * 32];
	for (int a = 0; a < 2; a++)
	{
		short addVal = a ? -512 : 0;
		for (int idx = 0; idx < 1024; idx++)
		{
			unsigned short v = (unsigned short)(idx << 6);
			for (int i = 0; i < 8 * 16; i++) ((unsigned short*)blk)[i] = v;
			__m256i r[8];
			VMX_FDCT_8X8_QUANT_ZIG_256_16(blk, 32, (unsigned short*)matrix, addVal, &r[0], &r[1], &r[2], &r[3], &r[4], &r[5], &r[6], &r[7]);
			alignas(32) short o[128];
			for (int i = 0; i < 8; i++) _mm256_store_si256((__m256i*) & o[i * 16], r[i]);
			int ok = 1;
			for (int i = 0; i < 128; i++)
			{
				if (i == 0 || i == 8) continue;
				if (o[i]) ok = 0;
			}
			if (o[0] != o[8]) ok = 0;
			t->dc[a][idx] = o[0];
			t->ok[a][idx] = (uint8_t)ok;
		}
	}
	t->valid = 1;
}

static inline const VMX_FlatDCTable16* VMX_GetFlatDCTable16(const unsigned short* matrix)
{
	static thread_local VMX_FlatDCTable16 table;
	if (!table.valid || memcmp(table.matrix, matrix, sizeof(table.matrix)) != 0)
	{
		VMX_BuildFlatDCTable16(&table, matrix);
	}
	return &table;
}

static inline bool VMX_IsFlatPair16(const BYTE* src, int stride)
{
	const __m256i r0 = _mm256_loadu_si256((const __m256i*)src);
	const __m256i b = _mm256_shuffle_epi8(r0, _mm256_setr_epi8(
		0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
		0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1));
	__m256i x = _mm256_xor_si256(r0, b);
	if (!_mm256_testz_si256(x, x)) return false; //cheap early exit for textured content
	for (int i = 1; i < 8; i++)
	{
		x = _mm256_or_si256(x, _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(src + i * stride)), b));
	}
	return _mm256_testz_si256(x, x) != 0;
}

// src/srcStride: where the samples come from (a plane, or the packed UYVY slice, see VMX_SRC_*).
#if defined(__GNUC__) || defined(__clang__)
static bool VMX_DetectAVX512();
#endif

// The block layout and the bitstream are the same for every source.
template<int SRC>
static void VMX_EncodePlaneInternal256T(VMX_INSTANCE* instance, VMX_PLANE * pPlane, VMX_SLICE_SET* s, const BYTE* src, int srcStride)
{
	VMX_PLANE plane = *pPlane;

	//int width = plane.Size.width;
	int height = VMX_SLICE_HEIGHT;
	short dcPred = 0;
	int stride = plane.Stride;
	//Source bytes per 16x8 block pair: 16 planar, 32 for UYVY luma, 64 for UYVY chroma.
	const int srcStep = SRC == VMX_SRC_PLANAR ? 16 : (SRC == VMX_SRC_UYVY_Y ? 32 : 64);
	const int srcStrideEff = SRC == VMX_SRC_PLANAR ? stride : srcStride;

	uint32_t numZeros = 0;
	uint64_t mIndex1 = 0;
	uint64_t mIndex2 = 0;
	uint32_t input = 0;
	uint32_t bc = 0;

	short dc1 = 0;
	short dc2 = 0;

	VMX_SLICE_DATA dataDC = s->DC;
	VMX_SLICE_DATA dataAC = s->AC;
	short* TempBlock = s->TempBlock;
	short* TempBlock2 = s->TempBlock2;

	__m256i zo = _mm256_setzero_si256();

	int dcshift = instance->DCShift;
	int dcround = 0;
	if (dcshift) dcround = 1 << (dcshift - 1);

	int addVal = 0;
	if (plane.Index == 0 || plane.Index == 3) addVal = -128;

	unsigned short* matrix = instance->EncodeMatrix256;
	const VMX_FlatDCTable* flat = VMX_GetFlatDCTable(matrix);
	const int flatIdx = addVal ? 1 : 0;
#if defined(__GNUC__) || defined(__clang__)
	const bool has512 = VMX_DetectAVX512();
#endif

	short* pos = TempBlock;
	short* end;
	uint64_t nz = 0; // MSVC Debug runtime checks flag reads on paths where the tzcnt branch never ran; shift-by-0 is a no-op

	GolombZeroCodeLookup zeroLut;

	//AC bit writer kept as (acc, cnt, sp): the low cnt bits of acc are pending (cnt < 8 after every flush).
	//Each symbol is one shift/or into acc and one branchless 8-byte store, so the serial dependency per symbol is
	//shl+or on acc and add+and on cnt (the original MSB-first Temp/BitsLeft writer chains ~8 dependent ops per symbol).
	//The bytes produced are identical; state is converted back to Temp/BitsLeft for the final flush.
	uint64_t acc = (dataAC.BitsLeft < VMX_BITSSIZE) ? (uint64_t)(dataAC.Temp >> dataAC.BitsLeft) : 0;
	uint32_t cnt = VMX_BITSSIZE - dataAC.BitsLeft;
	BYTE* sp = dataAC.StreamPos;
	//cnt can be > 7 only if the caller left more than a byte pending; flush it so the invariant holds.
	if (cnt) { uint64_t o = VMX_BUFFERSWAP(acc << (64 - cnt)); memcpy(sp, &o, 8); sp += cnt >> 3; cnt &= 7; }
#define VMX_PUTBITS(code, len) { \
		acc = (acc << (len)) | (uint64_t)(code); \
		cnt += (len); \
		uint64_t o = VMX_BUFFERSWAP(acc << (64 - cnt)); \
		memcpy(sp, &o, 8); \
		sp += cnt >> 3; \
		cnt &= 7; \
	}
#define VMX_PUTZERORUN(n) { \
		if (n) { \
			uint32_t zb = 32 - __lzcnt(n); \
			VMX_PUTBITS(((uint64_t)1 << (zb + zb - 1)) | (uint64_t)(n), zb + zb); \
		} \
	}

	for (int y = 0; y < height; y += 8)
	{
		const BYTE* rowStart = src;
		for (int x = 0; x < stride; x += 16)
		{
			__m256i a0, a1, a2, a3, a4, a5, a6, a7;
			__m256i h0, h1, h2, h3, h4, h5, h6, h7;
			int pairs = 1;
			bool haveCoeffs = false;
#if defined(__GNUC__) || defined(__clang__)
			if (SRC == VMX_SRC_PLANAR && has512 && x + 16 < stride)
			{
				BYTE va = 0, vb = 0, vc = 0, vd = 0;
				bool flat1 = VMX_IsFlatPair<VMX_SRC_PLANAR>(src, srcStrideEff, &va, &vb) && flat->ok[flatIdx][va] && flat->ok[flatIdx][vb];
				if (flat1)
				{
					bool flat2 = VMX_IsFlatPair<VMX_SRC_PLANAR>(src + 16, srcStrideEff, &vc, &vd) && flat->ok[flatIdx][vc] && flat->ok[flatIdx][vd];
					if (flat2)
					{
						const BYTE vals[4] = { va, vb, vc, vd };
						for (int z = 0; z < 4; z++)
						{
							dc1 = flat->dc[flatIdx][vals[z]];
							dc1 += dcround;
							dc1 >>= dcshift;
							EncodeDC(dataDC, (dc1 - dcPred));
							dcPred = dc1;
							if (z & 1)
							{
								EmitBitsMax(dataDC);
								numZeros += 128;
							}
						}
						src += 32;
						x += 16;
						continue;
					}
				}
				VMX_COEF4_512 c4;
				VMX_FDCT_QUAD_512_8(src, srcStrideEff, matrix, addVal, &c4);
				a0 = c4.lo[0]; a1 = c4.lo[1]; a2 = c4.lo[2]; a3 = c4.lo[3];
				a4 = c4.lo[4]; a5 = c4.lo[5]; a6 = c4.lo[6]; a7 = c4.lo[7];
				h0 = c4.hi[0]; h1 = c4.hi[1]; h2 = c4.hi[2]; h3 = c4.hi[3];
				h4 = c4.hi[4]; h5 = c4.hi[5]; h6 = c4.hi[6]; h7 = c4.hi[7];
				src += 32;
				x += 16;
				pairs = 2;
				haveCoeffs = true;
			}
#endif
			if (!haveCoeffs)
			{
				BYTE va, vb;
				if (VMX_IsFlatPair<SRC>(src, srcStrideEff, &va, &vb))
				{
					if (flat->ok[flatIdx][va] && flat->ok[flatIdx][vb])
					{
						src += srcStep;
						dc1 = flat->dc[flatIdx][va];
						dc1 += dcround;
						dc1 >>= dcshift;
						dc2 = flat->dc[flatIdx][vb];
						dc2 += dcround;
						dc2 >>= dcshift;

						EncodeDC(dataDC, (dc1 - dcPred));
						dcPred = dc1;
						EncodeDC(dataDC, (dc2 - dcPred));
						dcPred = dc2;
						EmitBitsMax(dataDC);
						numZeros += 128;
						continue;
					}
				}
				VMX_FDCT_8X8_QUANT_ZIG_256T<SRC>(src, srcStrideEff, matrix, addVal, &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7);
				src += srcStep;
			}
			for (int q = 0; q < pairs; q++)
			{
				if (q)
				{
					a0 = h0; a1 = h1; a2 = h2; a3 = h3;
					a4 = h4; a5 = h5; a6 = h6; a7 = h7;
				}

			__m256i b0, b2,b4, b6;
			b0 = _mm256_packs_epi16(a0, a1);  //128A = two rows of first block 128B = two rows of second block
			b2 = _mm256_packs_epi16(a2, a3);
			b4 = _mm256_packs_epi16(a4, a5);
			b6 = _mm256_packs_epi16(a6, a7);

			b0 = _mm256_cmpeq_epi8(b0, zo); 
			b2 = _mm256_cmpeq_epi8(b2, zo);
			b4 = _mm256_cmpeq_epi8(b4, zo);
			b6 = _mm256_cmpeq_epi8(b6, zo);

			dc1 = _mm256_extract_epi16(a0, 0);
			dc1 += dcround;
			dc1 >>= dcshift;
			dc2 = _mm256_extract_epi16(a0, 8);
			dc2 += dcround;
			dc2 >>= dcshift;

			EncodeDC(dataDC, (dc1 - dcPred));
			dcPred = dc1;
			EncodeDC(dataDC, (dc2 - dcPred));
			dcPred = dc2;
			EmitBitsMax(dataDC);

			uint32_t i0 = _mm256_movemask_epi8(b0) | 0x10001; //clear first bit always, as DC is separate
			uint32_t i1 = _mm256_movemask_epi8(b2);
			uint32_t i2 = _mm256_movemask_epi8(b4);
			uint32_t i3 = _mm256_movemask_epi8(b6);
			mIndex1 = (uint64_t)((i0 & 0xFFFF));
			mIndex1 |= (uint64_t)(i1 & 0xFFFF) << 16;
			mIndex1 |= (uint64_t)(i2 & 0xFFFF) << 32;
			mIndex1 |= (uint64_t)(i3 & 0xFFFF) << 48;
			mIndex1 = ~mIndex1;

			mIndex2 = (uint64_t)((i0 >> 16));
			mIndex2 |= (uint64_t)(i1 >> 16) << 16;
			mIndex2 |= (uint64_t)(i2 >> 16) << 32;
			mIndex2 |= (uint64_t)(i3 >> 16) << 48;
			mIndex2 = ~mIndex2;

			if ((mIndex1 == 0) && (mIndex2 == 0))
			{
				numZeros += 128;
				continue;
			}

			//This is plus one as it saves an addition at the encoding stage which can be quite costly
			//This doesn't impact the zeros as they are determined exclusively from mIndex from this point onward
			Get2MagSignPlusOneV256(a0); 
			_mm256_storeu2_m128i((__m128i*) & TempBlock2[0], (__m128i*) & TempBlock[0], a0);

			if ((mIndex1 & 0x00000000FFFFFF00) || (mIndex2 & 0x00000000FFFFFF00)) {
				Get2MagSignPlusOneV256(a1);
				Get2MagSignPlusOneV256(a2);
				Get2MagSignPlusOneV256(a3);
				_mm256_storeu2_m128i((__m128i*) & TempBlock2[8], (__m128i*) & TempBlock[8], a1);
				_mm256_storeu2_m128i((__m128i*) & TempBlock2[16], (__m128i*) & TempBlock[16], a2);
				_mm256_storeu2_m128i((__m128i*) & TempBlock2[24], (__m128i*) & TempBlock[24], a3);
			}
			if ((mIndex1 & 0xFFFFFFFF00000000) || (mIndex2 & 0xFFFFFFFF00000000)) {
				Get2MagSignPlusOneV256(a4);
				Get2MagSignPlusOneV256(a5);
				Get2MagSignPlusOneV256(a6);
				Get2MagSignPlusOneV256(a7);
				_mm256_storeu2_m128i((__m128i*) & TempBlock2[32], (__m128i*) & TempBlock[32], a4);
				_mm256_storeu2_m128i((__m128i*) & TempBlock2[40], (__m128i*) & TempBlock[40], a5);
				_mm256_storeu2_m128i((__m128i*) & TempBlock2[48], (__m128i*) & TempBlock[48], a6);
				_mm256_storeu2_m128i((__m128i*) & TempBlock2[56], (__m128i*) & TempBlock[56], a7);
			}	

			{
				short* half = TempBlock;
				uint64_t m = mIndex1;
				for (int z = 0; z < 2; z++)
				{
					if (m)
					{
						//First symbol of the half: the zero run carries over from earlier blocks (any length).
						uint32_t p = (uint32_t)_tzcnt_u64(m);
						m = _blsr_u64(m);
						numZeros += p;
						VMX_PUTZERORUN(numZeros);
						short v = half[p];
						VMX_PUTBITS((uint16_t)v, GolombLengthLut[v]);
						uint32_t last = p;
						while (m)
						{
							p = (uint32_t)_tzcnt_u64(m);
							m = _blsr_u64(m);
							GolombZeroCodeLookup zl = GolombZeroCodeLut[p - last - 1];
							last = p;
							v = half[p];
							uint32_t vl = GolombLengthLut[(uint16_t)v];
							uint64_t c1 = ((uint64_t)zl.value << vl) | (uint64_t)(uint16_t)v;
							uint32_t l1 = (uint32_t)zl.length + vl;
							if (m)
							{
								//Two symbols per write when they fit: PUTBITS takes up to 57 bits.
								uint32_t p2 = (uint32_t)_tzcnt_u64(m);
								GolombZeroCodeLookup zl2 = GolombZeroCodeLut[p2 - last - 1];
								short v2 = half[p2];
								uint32_t vl2 = GolombLengthLut[(uint16_t)v2];
								uint32_t l2 = (uint32_t)zl2.length + vl2;
								if (l1 + l2 <= 56)
								{
									m = _blsr_u64(m);
									last = p2;
									uint64_t c2 = ((uint64_t)zl2.value << vl2) | (uint64_t)(uint16_t)v2;
									VMX_PUTBITS((c1 << l2) | c2, l1 + l2);
									continue;
								}
							}
							VMX_PUTBITS(c1, l1);
						}
						numZeros = 63 - last;
					}
					else {
						numZeros += 64;
					}
					m = mIndex2;
					half = TempBlock2;
				}
			}
			}
		}
		src = rowStart + 8 * srcStrideEff; //the source stride can be wider than one row of blocks (interlaced fields)
	}
	if (numZeros) VMX_PUTZERORUN(numZeros);
	dataAC.StreamPos = sp;
	dataAC.BitsLeft = VMX_BITSSIZE - cnt;
	dataAC.Temp = cnt ? (buffer_t)(acc << (64 - cnt)) : 0;
#undef VMX_PUTBITS
#undef VMX_PUTZERORUN
	FlushRemainingBits(dataAC);
	FlushRemainingBits(dataDC);
	s->DC = dataDC;
	s->AC = dataAC;
}

void VMX_EncodePlaneInternal256(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	VMX_EncodePlaneInternal256T<VMX_SRC_PLANAR>(instance, pPlane, s, pPlane->Data + s->Offset[pPlane->Index], pPlane->Stride);
}

// Encodes the Y, U and V planes of one full slice straight from packed UYVY, skipping the
// copy into the planar buffers. The bitstream is identical to VMX_UYVYToPlanar + VMX_EncodePlaneInternal256.
// Needs the AVX2 plane geometry (chroma width % 16 == 0, so no padding columns) and a full 16-row slice.
void VMX_EncodeSliceFromUYVY256(VMX_INSTANCE* instance, VMX_SLICE_SET* s, const BYTE* src, int srcStride)
{
	VMX_EncodePlaneInternal256T<VMX_SRC_UYVY_Y>(instance, &instance->Planes[0], s, src, srcStride);
	VMX_EncodePlaneInternal256T<VMX_SRC_UYVY_U>(instance, &instance->Planes[1], s, src, srcStride);
	VMX_EncodePlaneInternal256T<VMX_SRC_UYVY_V>(instance, &instance->Planes[2], s, src, srcStride);
}

void VMX_EncodePlaneInternal256_16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	VMX_PLANE plane = *pPlane;

	//int width = plane.Size.width;
	int height = VMX_SLICE_HEIGHT;
	short dcPred = 0;
	BYTE* src = plane.Data + s->Offset16[plane.Index];
	int stride = plane.Stride * 2;

	uint32_t numZeros = 0;
	uint64_t mIndex1 = 0;
	uint64_t mIndex2 = 0;
	uint32_t input = 0;
	uint32_t bc = 0;

	short dc1 = 0;
	short dc2 = 0;

	VMX_SLICE_DATA dataDC = s->DC;
	VMX_SLICE_DATA dataAC = s->AC;
	short* TempBlock = s->TempBlock;
	short* TempBlock2 = s->TempBlock2;

	__m256i zo = _mm256_setzero_si256();

	int dcshift = instance->DCShift;
	int dcround = 0;
	if (dcshift) dcround = 1 << (dcshift - 1);

	int addVal = 0;
	if (plane.Index == 0 || plane.Index == 3) addVal = -512;

	unsigned short* matrix = instance->EncodeMatrix256;

	short* pos = TempBlock;
	short* end;
	uint64_t nz = 0; // MSVC Debug runtime checks flag reads on paths where the tzcnt branch never ran; shift-by-0 is a no-op

	GolombZeroCodeLookup zeroLut;
	const VMX_FlatDCTable16* flat = VMX_GetFlatDCTable16(matrix);
	const int flatIdx = addVal ? 1 : 0;
#if defined(__GNUC__) || defined(__clang__)
	const bool has512 = VMX_DetectAVX512();
#endif

	//Same AC bit writer as VMX_EncodePlaneInternal256, kept as (acc, cnt, sp): the low cnt bits of acc are pending (cnt < 8 after every flush).
	//Each symbol is one shift/or into acc and one branchless 8-byte store, so the serial dependency per symbol is
	//shl+or on acc and add+and on cnt (the original MSB-first Temp/BitsLeft writer chains ~8 dependent ops per symbol).
	//The bytes produced are identical; state is converted back to Temp/BitsLeft for the final flush.
	uint64_t acc = (dataAC.BitsLeft < VMX_BITSSIZE) ? (uint64_t)(dataAC.Temp >> dataAC.BitsLeft) : 0;
	uint32_t cnt = VMX_BITSSIZE - dataAC.BitsLeft;
	BYTE* sp = dataAC.StreamPos;
	//cnt can be > 7 only if the caller left more than a byte pending; flush it so the invariant holds.
	if (cnt) { uint64_t o = VMX_BUFFERSWAP(acc << (64 - cnt)); memcpy(sp, &o, 8); sp += cnt >> 3; cnt &= 7; }
#define VMX_PUTBITS(code, len) { \
		acc = (acc << (len)) | (uint64_t)(code); \
		cnt += (len); \
		uint64_t o = VMX_BUFFERSWAP(acc << (64 - cnt)); \
		memcpy(sp, &o, 8); \
		sp += cnt >> 3; \
		cnt &= 7; \
	}
#define VMX_PUTZERORUN(n) { \
		if (n) { \
			uint32_t zb = 32 - __lzcnt(n); \
			VMX_PUTBITS(((uint64_t)1 << (zb + zb - 1)) | (uint64_t)(n), zb + zb); \
		} \
	}

	for (int y = 0; y < height; y += 8)
	{
		for (int x = 0; x < stride; x += 32)
		{
			__m256i a0, a1, a2, a3, a4, a5, a6, a7;
			__m256i h0, h1, h2, h3, h4, h5, h6, h7;
			int pairs = 1;
			bool haveCoeffs = false;
#if defined(__GNUC__) || defined(__clang__)
			if (has512 && x + 32 < stride)
			{
				if (VMX_IsFlatPair16(src, stride))
				{
					uint16_t va, vb, vc, vd;
					memcpy(&va, src, 2); memcpy(&vb, src + 16, 2);
					uint32_t ia = va >> 6, ib = vb >> 6;
					if (flat->ok[flatIdx][ia] && flat->ok[flatIdx][ib] && VMX_IsFlatPair16(src + 32, stride))
					{
						memcpy(&vc, src + 32, 2); memcpy(&vd, src + 48, 2);
						uint32_t ic = vc >> 6, id = vd >> 6;
						if (flat->ok[flatIdx][ic] && flat->ok[flatIdx][id])
						{
							const uint32_t idx[4] = { ia, ib, ic, id };
							for (int z = 0; z < 4; z++)
							{
								dc1 = flat->dc[flatIdx][idx[z]];
								dc1 += dcround;
								dc1 >>= dcshift;
								EncodeDC(dataDC, (dc1 - dcPred));
								dcPred = dc1;
								if (z & 1)
								{
									EmitBitsMax(dataDC);
									numZeros += 128;
								}
							}
							src += 64;
							x += 32;
							continue;
						}
					}
				}
				VMX_COEF4_512 c4;
				VMX_FDCT_QUAD_512_16(src, stride, matrix, addVal, &c4);
				a0 = c4.lo[0]; a1 = c4.lo[1]; a2 = c4.lo[2]; a3 = c4.lo[3];
				a4 = c4.lo[4]; a5 = c4.lo[5]; a6 = c4.lo[6]; a7 = c4.lo[7];
				h0 = c4.hi[0]; h1 = c4.hi[1]; h2 = c4.hi[2]; h3 = c4.hi[3];
				h4 = c4.hi[4]; h5 = c4.hi[5]; h6 = c4.hi[6]; h7 = c4.hi[7];
				src += 64;
				x += 32;
				pairs = 2;
				haveCoeffs = true;
			}
#endif
			if (!haveCoeffs)
			{
				if (VMX_IsFlatPair16(src, stride))
				{
					uint16_t va, vb;
					memcpy(&va, src, 2);
					memcpy(&vb, src + 16, 2);
					const int ia = va >> 6;
					const int ib = vb >> 6;
					if (flat->ok[flatIdx][ia] && flat->ok[flatIdx][ib])
					{
						src += 32;
						dc1 = flat->dc[flatIdx][ia];
						dc1 += dcround;
						dc1 >>= dcshift;
						dc2 = flat->dc[flatIdx][ib];
						dc2 += dcround;
						dc2 >>= dcshift;

						EncodeDC(dataDC, (dc1 - dcPred));
						dcPred = dc1;
						EncodeDC(dataDC, (dc2 - dcPred));
						dcPred = dc2;
						EmitBitsMax(dataDC);
						numZeros += 128;
						continue;
					}
				}
				VMX_FDCT_8X8_QUANT_ZIG_256_16_Inline(src, stride, matrix, addVal, &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7);
				src += 32;
			}
			for (int q = 0; q < pairs; q++)
			{
				if (q)
				{
					a0 = h0; a1 = h1; a2 = h2; a3 = h3;
					a4 = h4; a5 = h5; a6 = h6; a7 = h7;
				}

			__m256i b0, b2, b4, b6;
			b0 = _mm256_packs_epi16(a0, a1);  //128A = two rows of first block 128B = two rows of second block
			b2 = _mm256_packs_epi16(a2, a3);
			b4 = _mm256_packs_epi16(a4, a5);
			b6 = _mm256_packs_epi16(a6, a7);

			b0 = _mm256_cmpeq_epi8(b0, zo);
			b2 = _mm256_cmpeq_epi8(b2, zo);
			b4 = _mm256_cmpeq_epi8(b4, zo);
			b6 = _mm256_cmpeq_epi8(b6, zo);

			dc1 = _mm256_extract_epi16(a0, 0);
			dc1 += dcround;
			dc1 >>= dcshift;
			dc2 = _mm256_extract_epi16(a0, 8);
			dc2 += dcround;
			dc2 >>= dcshift;

			EncodeDC(dataDC, (dc1 - dcPred));
			dcPred = dc1;
			EncodeDC(dataDC, (dc2 - dcPred));
			dcPred = dc2;
			EmitBitsMax(dataDC);

			uint32_t i0 = _mm256_movemask_epi8(b0) | 0x10001; //clear first bit always, as DC is separate
			uint32_t i1 = _mm256_movemask_epi8(b2);
			uint32_t i2 = _mm256_movemask_epi8(b4);
			uint32_t i3 = _mm256_movemask_epi8(b6);
			mIndex1 = (uint64_t)((i0 & 0xFFFF));
			mIndex1 |= (uint64_t)(i1 & 0xFFFF) << 16;
			mIndex1 |= (uint64_t)(i2 & 0xFFFF) << 32;
			mIndex1 |= (uint64_t)(i3 & 0xFFFF) << 48;
			mIndex1 = ~mIndex1;

			mIndex2 = (uint64_t)((i0 >> 16));
			mIndex2 |= (uint64_t)(i1 >> 16) << 16;
			mIndex2 |= (uint64_t)(i2 >> 16) << 32;
			mIndex2 |= (uint64_t)(i3 >> 16) << 48;
			mIndex2 = ~mIndex2;

			if ((mIndex1 == 0) && (mIndex2 == 0))
			{
				numZeros += 128;
				continue;
			}

			//This is plus one as it saves an addition at the encoding stage which can be quite costly
			//This doesn't impact the zeros as they are determined exclusively from mIndex from this point onward
			Get2MagSignPlusOneV256(a0);
			_mm256_storeu2_m128i((__m128i*) & TempBlock2[0], (__m128i*) & TempBlock[0], a0);

			if ((mIndex1 & 0x00000000FFFFFF00) || (mIndex2 & 0x00000000FFFFFF00)) {
				Get2MagSignPlusOneV256(a1);
				Get2MagSignPlusOneV256(a2);
				Get2MagSignPlusOneV256(a3);
				_mm256_storeu2_m128i((__m128i*) & TempBlock2[8], (__m128i*) & TempBlock[8], a1);
				_mm256_storeu2_m128i((__m128i*) & TempBlock2[16], (__m128i*) & TempBlock[16], a2);
				_mm256_storeu2_m128i((__m128i*) & TempBlock2[24], (__m128i*) & TempBlock[24], a3);
			}
			if ((mIndex1 & 0xFFFFFFFF00000000) || (mIndex2 & 0xFFFFFFFF00000000)) {
				Get2MagSignPlusOneV256(a4);
				Get2MagSignPlusOneV256(a5);
				Get2MagSignPlusOneV256(a6);
				Get2MagSignPlusOneV256(a7);
				_mm256_storeu2_m128i((__m128i*) & TempBlock2[32], (__m128i*) & TempBlock[32], a4);
				_mm256_storeu2_m128i((__m128i*) & TempBlock2[40], (__m128i*) & TempBlock[40], a5);
				_mm256_storeu2_m128i((__m128i*) & TempBlock2[48], (__m128i*) & TempBlock[48], a6);
				_mm256_storeu2_m128i((__m128i*) & TempBlock2[56], (__m128i*) & TempBlock[56], a7);
			}

			{
				short* half = TempBlock;
				uint64_t m = mIndex1;
				for (int z = 0; z < 2; z++)
				{
					if (m)
					{
						//First symbol of the half: the zero run carries over from earlier blocks (any length).
						uint32_t p = (uint32_t)_tzcnt_u64(m);
						m = _blsr_u64(m);
						numZeros += p;
						VMX_PUTZERORUN(numZeros);
						short v = half[p];
						VMX_PUTBITS((uint16_t)v, GolombLengthLut[v]);
						uint32_t last = p;
						while (m)
						{
							p = (uint32_t)_tzcnt_u64(m);
							m = _blsr_u64(m);
							GolombZeroCodeLookup zl = GolombZeroCodeLut[p - last - 1];
							last = p;
							v = half[p];
							uint32_t vl = GolombLengthLut[(uint16_t)v];
							uint64_t c1 = ((uint64_t)zl.value << vl) | (uint64_t)(uint16_t)v;
							uint32_t l1 = (uint32_t)zl.length + vl;
							if (m)
							{
								//Two symbols per write when they fit: PUTBITS takes up to 57 bits.
								uint32_t p2 = (uint32_t)_tzcnt_u64(m);
								GolombZeroCodeLookup zl2 = GolombZeroCodeLut[p2 - last - 1];
								short v2 = half[p2];
								uint32_t vl2 = GolombLengthLut[(uint16_t)v2];
								uint32_t l2 = (uint32_t)zl2.length + vl2;
								if (l1 + l2 <= 56)
								{
									m = _blsr_u64(m);
									last = p2;
									uint64_t c2 = ((uint64_t)zl2.value << vl2) | (uint64_t)(uint16_t)v2;
									VMX_PUTBITS((c1 << l2) | c2, l1 + l2);
									continue;
								}
							}
							VMX_PUTBITS(c1, l1);
						}
						numZeros = 63 - last;
					}
					else {
						numZeros += 64;
					}
					m = mIndex2;
					half = TempBlock2;
				}
			}
			}
		}
		src += (7 * stride);
	}
	if (numZeros) VMX_PUTZERORUN(numZeros);
	dataAC.StreamPos = sp;
	dataAC.BitsLeft = VMX_BITSSIZE - cnt;
	dataAC.Temp = cnt ? (buffer_t)(acc << (64 - cnt)) : 0;
#undef VMX_PUTBITS
#undef VMX_PUTZERORUN
	FlushRemainingBits(dataAC);
	FlushRemainingBits(dataDC);
	s->DC = dataDC;
	s->AC = dataAC;
}

static void VMX_DecodePlaneSingle256(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s);

//8-bit single-slice decode: same AC decode and block reconstruction as the two-slice path (VMX_DecodePlanePairInternal256),
//used for an odd slice left over when slices are decoded in pairs.
void VMX_DecodePlaneInternal256(VMX_INSTANCE* instance, VMX_PLANE * pPlane, VMX_SLICE_SET* s)
{
	VMX_DecodePlaneSingle256(instance, pPlane, s);
}


//Two-slice interleaved decode (bit-exact with VMX_DecodePlaneInternal256).
//The AC Exp-Golomb decode is a serial chain (table lookup -> BitsLeft -> next lookup), about 10 cycles per symbol.
//Slices are independent bitstreams, so decoding plane P of two slices in lockstep gives the CPU two independent
//chains to overlap (the same idea as zstd's 4-stream Huffman decoder). To make lockstep possible the AC symbols
//of each slice are first decoded into a flat coefficient buffer (block j at j*64), then DC + IDCT run per block.
//Block "valid" flags reproduce exactly when the original loop entered a block, so IDCT/DC-broadcast choice is unchanged.
#define VMX_PAIR_AC_STEP(D, P, C, F) { \
	F[P >> 6] = 1; \
	GolombLookup l = GolombLookupLut[(D.TempRead >> (D.BitsLeft - 12)) & 0xFFF]; \
	if (l.length) \
	{ \
		D.BitsLeft -= l.length; \
		C[P] = l.value; \
		P += l.zeros; \
	} \
	else { \
		buffer_t b, bc = 0, val; \
		GETBITB(D, b); \
		if (b) \
		{ \
			GETBITB(D, b); \
			if (b) \
			{ \
				P++; \
			} \
			else { \
				GETZEROSB(D, bc); \
				bc += 2; \
				GETBITSB_BMI(D, bc, val); \
				P += val; \
			} \
		} \
		else { \
			GETZEROSB(D, bc); \
			bc += 2; \
			GETBITSB_BMI(D, bc, val); \
			C[P] = GetIntFrom2MagSign((val - 1)); \
			P++; \
		} \
	} \
	RELOADBITS(D); \
}

struct GolombLookup2 { int8_t value1; int8_t zeros1; int8_t value2; int8_t zeros2; uint8_t length; uint8_t count; int16_t pad; };
//2-symbol AC decode LUT, generated from GolombLookupLut (see tools/gen_golomb_lut2.cpp). count: 0 = manual decode, 1 or 2 symbols.
alignas(64) static const GolombLookup2 GolombLookup2Lut[] = {
{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},
{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},
{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},
{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},
{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},
{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},
{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},
{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},
{-16,1,0,0,11,1,0},{-16,1,0,0,11,1,0},{16,1,0,0,11,1,0},{16,1,0,0,11,1,0},{-17,1,0,0,11,1,0},{-17,1,0,0,11,1,0},{17,1,0,0,11,1,0},{17,1,0,0,11,1,0},
{-18,1,0,0,11,1,0},{-18,1,0,0,11,1,0},{18,1,0,0,11,1,0},{18,1,0,0,11,1,0},{-19,1,0,0,11,1,0},{-19,1,0,0,11,1,0},{19,1,0,0,11,1,0},{19,1,0,0,11,1,0},
{-20,1,0,0,11,1,0},{-20,1,0,0,11,1,0},{20,1,0,0,11,1,0},{20,1,0,0,11,1,0},{-21,1,0,0,11,1,0},{-21,1,0,0,11,1,0},{21,1,0,0,11,1,0},{21,1,0,0,11,1,0},
{-22,1,0,0,11,1,0},{-22,1,0,0,11,1,0},{22,1,0,0,11,1,0},{22,1,0,0,11,1,0},{-23,1,0,0,11,1,0},{-23,1,0,0,11,1,0},{23,1,0,0,11,1,0},{23,1,0,0,11,1,0},
{-24,1,0,0,11,1,0},{-24,1,0,0,11,1,0},{24,1,0,0,11,1,0},{24,1,0,0,11,1,0},{-25,1,0,0,11,1,0},{-25,1,0,0,11,1,0},{25,1,0,0,11,1,0},{25,1,0,0,11,1,0},
{-26,1,0,0,11,1,0},{-26,1,0,0,11,1,0},{26,1,0,0,11,1,0},{26,1,0,0,11,1,0},{-27,1,0,0,11,1,0},{-27,1,0,0,11,1,0},{27,1,0,0,11,1,0},{27,1,0,0,11,1,0},
{-28,1,0,0,11,1,0},{-28,1,0,0,11,1,0},{28,1,0,0,11,1,0},{28,1,0,0,11,1,0},{-29,1,0,0,11,1,0},{-29,1,0,0,11,1,0},{29,1,0,0,11,1,0},{29,1,0,0,11,1,0},
{-30,1,0,0,11,1,0},{-30,1,0,0,11,1,0},{30,1,0,0,11,1,0},{30,1,0,0,11,1,0},{-31,1,0,0,11,1,0},{-31,1,0,0,11,1,0},{31,1,0,0,11,1,0},{31,1,0,0,11,1,0},
{-8,1,0,0,9,1,0},{-8,1,0,0,9,1,0},{-8,1,0,0,9,1,0},{-8,1,0,0,9,1,0},{-8,1,0,0,9,1,0},{-8,1,0,0,9,1,0},{-8,2,0,0,11,1,0},{-8,2,0,0,11,1,0},
{8,1,0,0,9,1,0},{8,1,0,0,9,1,0},{8,1,0,0,9,1,0},{8,1,0,0,9,1,0},{8,1,0,0,9,1,0},{8,1,0,0,9,1,0},{8,2,0,0,11,1,0},{8,2,0,0,11,1,0},
{-9,1,0,0,9,1,0},{-9,1,0,0,9,1,0},{-9,1,0,0,9,1,0},{-9,1,0,0,9,1,0},{-9,1,0,0,9,1,0},{-9,1,0,0,9,1,0},{-9,2,0,0,11,1,0},{-9,2,0,0,11,1,0},
{9,1,0,0,9,1,0},{9,1,0,0,9,1,0},{9,1,0,0,9,1,0},{9,1,0,0,9,1,0},{9,1,0,0,9,1,0},{9,1,0,0,9,1,0},{9,2,0,0,11,1,0},{9,2,0,0,11,1,0},
{-10,1,0,0,9,1,0},{-10,1,0,0,9,1,0},{-10,1,0,0,9,1,0},{-10,1,0,0,9,1,0},{-10,1,0,0,9,1,0},{-10,1,0,0,9,1,0},{-10,2,0,0,11,1,0},{-10,2,0,0,11,1,0},
{10,1,0,0,9,1,0},{10,1,0,0,9,1,0},{10,1,0,0,9,1,0},{10,1,0,0,9,1,0},{10,1,0,0,9,1,0},{10,1,0,0,9,1,0},{10,2,0,0,11,1,0},{10,2,0,0,11,1,0},
{-11,1,0,0,9,1,0},{-11,1,0,0,9,1,0},{-11,1,0,0,9,1,0},{-11,1,0,0,9,1,0},{-11,1,0,0,9,1,0},{-11,1,0,0,9,1,0},{-11,2,0,0,11,1,0},{-11,2,0,0,11,1,0},
{11,1,0,0,9,1,0},{11,1,0,0,9,1,0},{11,1,0,0,9,1,0},{11,1,0,0,9,1,0},{11,1,0,0,9,1,0},{11,1,0,0,9,1,0},{11,2,0,0,11,1,0},{11,2,0,0,11,1,0},
{-12,1,0,0,9,1,0},{-12,1,0,0,9,1,0},{-12,1,0,0,9,1,0},{-12,1,0,0,9,1,0},{-12,1,0,0,9,1,0},{-12,1,0,0,9,1,0},{-12,2,0,0,11,1,0},{-12,2,0,0,11,1,0},
{12,1,0,0,9,1,0},{12,1,0,0,9,1,0},{12,1,0,0,9,1,0},{12,1,0,0,9,1,0},{12,1,0,0,9,1,0},{12,1,0,0,9,1,0},{12,2,0,0,11,1,0},{12,2,0,0,11,1,0},
{-13,1,0,0,9,1,0},{-13,1,0,0,9,1,0},{-13,1,0,0,9,1,0},{-13,1,0,0,9,1,0},{-13,1,0,0,9,1,0},{-13,1,0,0,9,1,0},{-13,2,0,0,11,1,0},{-13,2,0,0,11,1,0},
{13,1,0,0,9,1,0},{13,1,0,0,9,1,0},{13,1,0,0,9,1,0},{13,1,0,0,9,1,0},{13,1,0,0,9,1,0},{13,1,0,0,9,1,0},{13,2,0,0,11,1,0},{13,2,0,0,11,1,0},
{-14,1,0,0,9,1,0},{-14,1,0,0,9,1,0},{-14,1,0,0,9,1,0},{-14,1,0,0,9,1,0},{-14,1,0,0,9,1,0},{-14,1,0,0,9,1,0},{-14,2,0,0,11,1,0},{-14,2,0,0,11,1,0},
{14,1,0,0,9,1,0},{14,1,0,0,9,1,0},{14,1,0,0,9,1,0},{14,1,0,0,9,1,0},{14,1,0,0,9,1,0},{14,1,0,0,9,1,0},{14,2,0,0,11,1,0},{14,2,0,0,11,1,0},
{-15,1,0,0,9,1,0},{-15,1,0,0,9,1,0},{-15,1,0,0,9,1,0},{-15,1,0,0,9,1,0},{-15,1,0,0,9,1,0},{-15,1,0,0,9,1,0},{-15,2,0,0,11,1,0},{-15,2,0,0,11,1,0},
{15,1,0,0,9,1,0},{15,1,0,0,9,1,0},{15,1,0,0,9,1,0},{15,1,0,0,9,1,0},{15,1,0,0,9,1,0},{15,1,0,0,9,1,0},{15,2,0,0,11,1,0},{15,2,0,0,11,1,0},
{-4,1,0,0,7,1,0},{-4,1,0,0,7,1,0},{-4,1,0,0,7,1,0},{-4,1,0,0,7,1,0},{-4,1,0,0,7,1,0},{-4,1,0,0,7,1,0},{-4,1,0,0,7,1,0},{-4,1,0,0,7,1,0},
{-4,1,-1,1,10,2,0},{-4,1,-1,1,10,2,0},{-4,1,0,0,7,1,0},{-4,1,-1,2,12,2,0},{-4,1,1,1,10,2,0},{-4,1,1,1,10,2,0},{-4,1,0,0,7,1,0},{-4,1,1,2,12,2,0},
{-4,1,0,0,7,1,0},{-4,1,0,0,7,1,0},{-4,1,0,0,7,1,0},{-4,1,0,0,7,1,0},{-4,3,0,0,11,1,0},{-4,3,0,0,11,1,0},{-4,4,0,0,11,1,0},{-4,4,0,0,11,1,0},
{-4,2,0,0,9,1,0},{-4,2,0,0,9,1,0},{-4,2,0,0,9,1,0},{-4,2,0,0,9,1,0},{-4,2,0,0,9,1,0},{-4,2,0,0,9,1,0},{-4,2,0,1,11,2,0},{-4,2,0,0,9,1,0},
{4,1,0,0,7,1,0},{4,1,0,0,7,1,0},{4,1,0,0,7,1,0},{4,1,0,0,7,1,0},{4,1,0,0,7,1,0},{4,1,0,0,7,1,0},{4,1,0,0,7,1,0},{4,1,0,0,7,1,0},
{4,1,-1,1,10,2,0},{4,1,-1,1,10,2,0},{4,1,0,0,7,1,0},{4,1,-1,2,12,2,0},{4,1,1,1,10,2,0},{4,1,1,1,10,2,0},{4,1,0,0,7,1,0},{4,1,1,2,12,2,0},
{4,1,0,0,7,1,0},{4,1,0,0,7,1,0},{4,1,0,0,7,1,0},{4,1,0,0,7,1,0},{4,3,0,0,11,1,0},{4,3,0,0,11,1,0},{4,4,0,0,11,1,0},{4,4,0,0,11,1,0},
{4,2,0,0,9,1,0},{4,2,0,0,9,1,0},{4,2,0,0,9,1,0},{4,2,0,0,9,1,0},{4,2,0,0,9,1,0},{4,2,0,0,9,1,0},{4,2,0,1,11,2,0},{4,2,0,0,9,1,0},
{-5,1,0,0,7,1,0},{-5,1,0,0,7,1,0},{-5,1,0,0,7,1,0},{-5,1,0,0,7,1,0},{-5,1,0,0,7,1,0},{-5,1,0,0,7,1,0},{-5,1,0,0,7,1,0},{-5,1,0,0,7,1,0},
{-5,1,-1,1,10,2,0},{-5,1,-1,1,10,2,0},{-5,1,0,0,7,1,0},{-5,1,-1,2,12,2,0},{-5,1,1,1,10,2,0},{-5,1,1,1,10,2,0},{-5,1,0,0,7,1,0},{-5,1,1,2,12,2,0},
{-5,1,0,0,7,1,0},{-5,1,0,0,7,1,0},{-5,1,0,0,7,1,0},{-5,1,0,0,7,1,0},{-5,3,0,0,11,1,0},{-5,3,0,0,11,1,0},{-5,4,0,0,11,1,0},{-5,4,0,0,11,1,0},
{-5,2,0,0,9,1,0},{-5,2,0,0,9,1,0},{-5,2,0,0,9,1,0},{-5,2,0,0,9,1,0},{-5,2,0,0,9,1,0},{-5,2,0,0,9,1,0},{-5,2,0,1,11,2,0},{-5,2,0,0,9,1,0},
{5,1,0,0,7,1,0},{5,1,0,0,7,1,0},{5,1,0,0,7,1,0},{5,1,0,0,7,1,0},{5,1,0,0,7,1,0},{5,1,0,0,7,1,0},{5,1,0,0,7,1,0},{5,1,0,0,7,1,0},
{5,1,-1,1,10,2,0},{5,1,-1,1,10,2,0},{5,1,0,0,7,1,0},{5,1,-1,2,12,2,0},{5,1,1,1,10,2,0},{5,1,1,1,10,2,0},{5,1,0,0,7,1,0},{5,1,1,2,12,2,0},
{5,1,0,0,7,1,0},{5,1,0,0,7,1,0},{5,1,0,0,7,1,0},{5,1,0,0,7,1,0},{5,3,0,0,11,1,0},{5,3,0,0,11,1,0},{5,4,0,0,11,1,0},{5,4,0,0,11,1,0},
{5,2,0,0,9,1,0},{5,2,0,0,9,1,0},{5,2,0,0,9,1,0},{5,2,0,0,9,1,0},{5,2,0,0,9,1,0},{5,2,0,0,9,1,0},{5,2,0,1,11,2,0},{5,2,0,0,9,1,0},
{-6,1,0,0,7,1,0},{-6,1,0,0,7,1,0},{-6,1,0,0,7,1,0},{-6,1,0,0,7,1,0},{-6,1,0,0,7,1,0},{-6,1,0,0,7,1,0},{-6,1,0,0,7,1,0},{-6,1,0,0,7,1,0},
{-6,1,-1,1,10,2,0},{-6,1,-1,1,10,2,0},{-6,1,0,0,7,1,0},{-6,1,-1,2,12,2,0},{-6,1,1,1,10,2,0},{-6,1,1,1,10,2,0},{-6,1,0,0,7,1,0},{-6,1,1,2,12,2,0},
{-6,1,0,0,7,1,0},{-6,1,0,0,7,1,0},{-6,1,0,0,7,1,0},{-6,1,0,0,7,1,0},{-6,3,0,0,11,1,0},{-6,3,0,0,11,1,0},{-6,4,0,0,11,1,0},{-6,4,0,0,11,1,0},
{-6,2,0,0,9,1,0},{-6,2,0,0,9,1,0},{-6,2,0,0,9,1,0},{-6,2,0,0,9,1,0},{-6,2,0,0,9,1,0},{-6,2,0,0,9,1,0},{-6,2,0,1,11,2,0},{-6,2,0,0,9,1,0},
{6,1,0,0,7,1,0},{6,1,0,0,7,1,0},{6,1,0,0,7,1,0},{6,1,0,0,7,1,0},{6,1,0,0,7,1,0},{6,1,0,0,7,1,0},{6,1,0,0,7,1,0},{6,1,0,0,7,1,0},
{6,1,-1,1,10,2,0},{6,1,-1,1,10,2,0},{6,1,0,0,7,1,0},{6,1,-1,2,12,2,0},{6,1,1,1,10,2,0},{6,1,1,1,10,2,0},{6,1,0,0,7,1,0},{6,1,1,2,12,2,0},
{6,1,0,0,7,1,0},{6,1,0,0,7,1,0},{6,1,0,0,7,1,0},{6,1,0,0,7,1,0},{6,3,0,0,11,1,0},{6,3,0,0,11,1,0},{6,4,0,0,11,1,0},{6,4,0,0,11,1,0},
{6,2,0,0,9,1,0},{6,2,0,0,9,1,0},{6,2,0,0,9,1,0},{6,2,0,0,9,1,0},{6,2,0,0,9,1,0},{6,2,0,0,9,1,0},{6,2,0,1,11,2,0},{6,2,0,0,9,1,0},
{-7,1,0,0,7,1,0},{-7,1,0,0,7,1,0},{-7,1,0,0,7,1,0},{-7,1,0,0,7,1,0},{-7,1,0,0,7,1,0},{-7,1,0,0,7,1,0},{-7,1,0,0,7,1,0},{-7,1,0,0,7,1,0},
{-7,1,-1,1,10,2,0},{-7,1,-1,1,10,2,0},{-7,1,0,0,7,1,0},{-7,1,-1,2,12,2,0},{-7,1,1,1,10,2,0},{-7,1,1,1,10,2,0},{-7,1,0,0,7,1,0},{-7,1,1,2,12,2,0},
{-7,1,0,0,7,1,0},{-7,1,0,0,7,1,0},{-7,1,0,0,7,1,0},{-7,1,0,0,7,1,0},{-7,3,0,0,11,1,0},{-7,3,0,0,11,1,0},{-7,4,0,0,11,1,0},{-7,4,0,0,11,1,0},
{-7,2,0,0,9,1,0},{-7,2,0,0,9,1,0},{-7,2,0,0,9,1,0},{-7,2,0,0,9,1,0},{-7,2,0,0,9,1,0},{-7,2,0,0,9,1,0},{-7,2,0,1,11,2,0},{-7,2,0,0,9,1,0},
{7,1,0,0,7,1,0},{7,1,0,0,7,1,0},{7,1,0,0,7,1,0},{7,1,0,0,7,1,0},{7,1,0,0,7,1,0},{7,1,0,0,7,1,0},{7,1,0,0,7,1,0},{7,1,0,0,7,1,0},
{7,1,-1,1,10,2,0},{7,1,-1,1,10,2,0},{7,1,0,0,7,1,0},{7,1,-1,2,12,2,0},{7,1,1,1,10,2,0},{7,1,1,1,10,2,0},{7,1,0,0,7,1,0},{7,1,1,2,12,2,0},
{7,1,0,0,7,1,0},{7,1,0,0,7,1,0},{7,1,0,0,7,1,0},{7,1,0,0,7,1,0},{7,3,0,0,11,1,0},{7,3,0,0,11,1,0},{7,4,0,0,11,1,0},{7,4,0,0,11,1,0},
{7,2,0,0,9,1,0},{7,2,0,0,9,1,0},{7,2,0,0,9,1,0},{7,2,0,0,9,1,0},{7,2,0,0,9,1,0},{7,2,0,0,9,1,0},{7,2,0,1,11,2,0},{7,2,0,0,9,1,0},
{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},
{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},
{-2,1,-2,1,10,2,0},{-2,1,-2,1,10,2,0},{-2,1,0,0,5,1,0},{-2,1,-2,2,12,2,0},{-2,1,2,1,10,2,0},{-2,1,2,1,10,2,0},{-2,1,0,0,5,1,0},{-2,1,2,2,12,2,0},
{-2,1,-3,1,10,2,0},{-2,1,-3,1,10,2,0},{-2,1,0,0,5,1,0},{-2,1,-3,2,12,2,0},{-2,1,3,1,10,2,0},{-2,1,3,1,10,2,0},{-2,1,0,0,5,1,0},{-2,1,3,2,12,2,0},
{-2,1,-1,1,8,2,0},{-2,1,-1,1,8,2,0},{-2,1,-1,1,8,2,0},{-2,1,-1,1,8,2,0},{-2,1,-1,1,8,2,0},{-2,1,-1,1,8,2,0},{-2,1,-1,1,8,2,0},{-2,1,-1,1,8,2,0},
{-2,1,-1,1,8,2,0},{-2,1,0,0,5,1,0},{-2,1,-1,3,12,2,0},{-2,1,-1,4,12,2,0},{-2,1,-1,2,10,2,0},{-2,1,-1,2,10,2,0},{-2,1,-1,2,10,2,0},{-2,1,-1,2,10,2,0},
{-2,1,1,1,8,2,0},{-2,1,1,1,8,2,0},{-2,1,1,1,8,2,0},{-2,1,1,1,8,2,0},{-2,1,1,1,8,2,0},{-2,1,1,1,8,2,0},{-2,1,1,1,8,2,0},{-2,1,1,1,8,2,0},
{-2,1,1,1,8,2,0},{-2,1,0,0,5,1,0},{-2,1,1,3,12,2,0},{-2,1,1,4,12,2,0},{-2,1,1,2,10,2,0},{-2,1,1,2,10,2,0},{-2,1,1,2,10,2,0},{-2,1,1,2,10,2,0},
{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},{-2,1,0,0,5,1,0},
{-2,5,0,0,11,1,0},{-2,5,0,0,11,1,0},{-2,6,0,0,11,1,0},{-2,6,0,0,11,1,0},{-2,7,0,0,11,1,0},{-2,7,0,0,11,1,0},{-2,8,0,0,11,1,0},{-2,8,0,0,11,1,0},
{-2,3,0,0,9,1,0},{-2,3,0,0,9,1,0},{-2,3,0,0,9,1,0},{-2,3,0,0,9,1,0},{-2,3,0,0,9,1,0},{-2,3,0,0,9,1,0},{-2,3,0,1,11,2,0},{-2,3,0,0,9,1,0},
{-2,4,0,0,9,1,0},{-2,4,0,0,9,1,0},{-2,4,0,0,9,1,0},{-2,4,0,0,9,1,0},{-2,4,0,0,9,1,0},{-2,4,0,0,9,1,0},{-2,4,0,1,11,2,0},{-2,4,0,0,9,1,0},
{-2,2,0,0,7,1,0},{-2,2,0,0,7,1,0},{-2,2,0,0,7,1,0},{-2,2,0,0,7,1,0},{-2,2,0,0,7,1,0},{-2,2,0,0,7,1,0},{-2,2,0,0,7,1,0},{-2,2,0,0,7,1,0},
{-2,2,-1,1,10,2,0},{-2,2,-1,1,10,2,0},{-2,2,0,0,7,1,0},{-2,2,-1,2,12,2,0},{-2,2,1,1,10,2,0},{-2,2,1,1,10,2,0},{-2,2,0,0,7,1,0},{-2,2,1,2,12,2,0},
{-2,2,0,0,7,1,0},{-2,2,0,0,7,1,0},{-2,2,0,0,7,1,0},{-2,2,0,0,7,1,0},{-2,2,0,2,11,2,0},{-2,2,0,2,11,2,0},{-2,2,0,3,11,2,0},{-2,2,0,3,11,2,0},
{-2,2,0,1,9,2,0},{-2,2,0,1,9,2,0},{-2,2,0,1,9,2,0},{-2,2,0,1,9,2,0},{-2,2,0,1,9,2,0},{-2,2,0,1,9,2,0},{-2,2,0,2,11,2,0},{-2,2,0,0,7,1,0},
{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},
{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},
{2,1,-2,1,10,2,0},{2,1,-2,1,10,2,0},{2,1,0,0,5,1,0},{2,1,-2,2,12,2,0},{2,1,2,1,10,2,0},{2,1,2,1,10,2,0},{2,1,0,0,5,1,0},{2,1,2,2,12,2,0},
{2,1,-3,1,10,2,0},{2,1,-3,1,10,2,0},{2,1,0,0,5,1,0},{2,1,-3,2,12,2,0},{2,1,3,1,10,2,0},{2,1,3,1,10,2,0},{2,1,0,0,5,1,0},{2,1,3,2,12,2,0},
{2,1,-1,1,8,2,0},{2,1,-1,1,8,2,0},{2,1,-1,1,8,2,0},{2,1,-1,1,8,2,0},{2,1,-1,1,8,2,0},{2,1,-1,1,8,2,0},{2,1,-1,1,8,2,0},{2,1,-1,1,8,2,0},
{2,1,-1,1,8,2,0},{2,1,0,0,5,1,0},{2,1,-1,3,12,2,0},{2,1,-1,4,12,2,0},{2,1,-1,2,10,2,0},{2,1,-1,2,10,2,0},{2,1,-1,2,10,2,0},{2,1,-1,2,10,2,0},
{2,1,1,1,8,2,0},{2,1,1,1,8,2,0},{2,1,1,1,8,2,0},{2,1,1,1,8,2,0},{2,1,1,1,8,2,0},{2,1,1,1,8,2,0},{2,1,1,1,8,2,0},{2,1,1,1,8,2,0},
{2,1,1,1,8,2,0},{2,1,0,0,5,1,0},{2,1,1,3,12,2,0},{2,1,1,4,12,2,0},{2,1,1,2,10,2,0},{2,1,1,2,10,2,0},{2,1,1,2,10,2,0},{2,1,1,2,10,2,0},
{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},{2,1,0,0,5,1,0},
{2,5,0,0,11,1,0},{2,5,0,0,11,1,0},{2,6,0,0,11,1,0},{2,6,0,0,11,1,0},{2,7,0,0,11,1,0},{2,7,0,0,11,1,0},{2,8,0,0,11,1,0},{2,8,0,0,11,1,0},
{2,3,0,0,9,1,0},{2,3,0,0,9,1,0},{2,3,0,0,9,1,0},{2,3,0,0,9,1,0},{2,3,0,0,9,1,0},{2,3,0,0,9,1,0},{2,3,0,1,11,2,0},{2,3,0,0,9,1,0},
{2,4,0,0,9,1,0},{2,4,0,0,9,1,0},{2,4,0,0,9,1,0},{2,4,0,0,9,1,0},{2,4,0,0,9,1,0},{2,4,0,0,9,1,0},{2,4,0,1,11,2,0},{2,4,0,0,9,1,0},
{2,2,0,0,7,1,0},{2,2,0,0,7,1,0},{2,2,0,0,7,1,0},{2,2,0,0,7,1,0},{2,2,0,0,7,1,0},{2,2,0,0,7,1,0},{2,2,0,0,7,1,0},{2,2,0,0,7,1,0},
{2,2,-1,1,10,2,0},{2,2,-1,1,10,2,0},{2,2,0,0,7,1,0},{2,2,-1,2,12,2,0},{2,2,1,1,10,2,0},{2,2,1,1,10,2,0},{2,2,0,0,7,1,0},{2,2,1,2,12,2,0},
{2,2,0,0,7,1,0},{2,2,0,0,7,1,0},{2,2,0,0,7,1,0},{2,2,0,0,7,1,0},{2,2,0,2,11,2,0},{2,2,0,2,11,2,0},{2,2,0,3,11,2,0},{2,2,0,3,11,2,0},
{2,2,0,1,9,2,0},{2,2,0,1,9,2,0},{2,2,0,1,9,2,0},{2,2,0,1,9,2,0},{2,2,0,1,9,2,0},{2,2,0,1,9,2,0},{2,2,0,2,11,2,0},{2,2,0,0,7,1,0},
{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},
{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},
{-3,1,-2,1,10,2,0},{-3,1,-2,1,10,2,0},{-3,1,0,0,5,1,0},{-3,1,-2,2,12,2,0},{-3,1,2,1,10,2,0},{-3,1,2,1,10,2,0},{-3,1,0,0,5,1,0},{-3,1,2,2,12,2,0},
{-3,1,-3,1,10,2,0},{-3,1,-3,1,10,2,0},{-3,1,0,0,5,1,0},{-3,1,-3,2,12,2,0},{-3,1,3,1,10,2,0},{-3,1,3,1,10,2,0},{-3,1,0,0,5,1,0},{-3,1,3,2,12,2,0},
{-3,1,-1,1,8,2,0},{-3,1,-1,1,8,2,0},{-3,1,-1,1,8,2,0},{-3,1,-1,1,8,2,0},{-3,1,-1,1,8,2,0},{-3,1,-1,1,8,2,0},{-3,1,-1,1,8,2,0},{-3,1,-1,1,8,2,0},
{-3,1,-1,1,8,2,0},{-3,1,0,0,5,1,0},{-3,1,-1,3,12,2,0},{-3,1,-1,4,12,2,0},{-3,1,-1,2,10,2,0},{-3,1,-1,2,10,2,0},{-3,1,-1,2,10,2,0},{-3,1,-1,2,10,2,0},
{-3,1,1,1,8,2,0},{-3,1,1,1,8,2,0},{-3,1,1,1,8,2,0},{-3,1,1,1,8,2,0},{-3,1,1,1,8,2,0},{-3,1,1,1,8,2,0},{-3,1,1,1,8,2,0},{-3,1,1,1,8,2,0},
{-3,1,1,1,8,2,0},{-3,1,0,0,5,1,0},{-3,1,1,3,12,2,0},{-3,1,1,4,12,2,0},{-3,1,1,2,10,2,0},{-3,1,1,2,10,2,0},{-3,1,1,2,10,2,0},{-3,1,1,2,10,2,0},
{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},{-3,1,0,0,5,1,0},
{-3,5,0,0,11,1,0},{-3,5,0,0,11,1,0},{-3,6,0,0,11,1,0},{-3,6,0,0,11,1,0},{-3,7,0,0,11,1,0},{-3,7,0,0,11,1,0},{-3,8,0,0,11,1,0},{-3,8,0,0,11,1,0},
{-3,3,0,0,9,1,0},{-3,3,0,0,9,1,0},{-3,3,0,0,9,1,0},{-3,3,0,0,9,1,0},{-3,3,0,0,9,1,0},{-3,3,0,0,9,1,0},{-3,3,0,1,11,2,0},{-3,3,0,0,9,1,0},
{-3,4,0,0,9,1,0},{-3,4,0,0,9,1,0},{-3,4,0,0,9,1,0},{-3,4,0,0,9,1,0},{-3,4,0,0,9,1,0},{-3,4,0,0,9,1,0},{-3,4,0,1,11,2,0},{-3,4,0,0,9,1,0},
{-3,2,0,0,7,1,0},{-3,2,0,0,7,1,0},{-3,2,0,0,7,1,0},{-3,2,0,0,7,1,0},{-3,2,0,0,7,1,0},{-3,2,0,0,7,1,0},{-3,2,0,0,7,1,0},{-3,2,0,0,7,1,0},
{-3,2,-1,1,10,2,0},{-3,2,-1,1,10,2,0},{-3,2,0,0,7,1,0},{-3,2,-1,2,12,2,0},{-3,2,1,1,10,2,0},{-3,2,1,1,10,2,0},{-3,2,0,0,7,1,0},{-3,2,1,2,12,2,0},
{-3,2,0,0,7,1,0},{-3,2,0,0,7,1,0},{-3,2,0,0,7,1,0},{-3,2,0,0,7,1,0},{-3,2,0,2,11,2,0},{-3,2,0,2,11,2,0},{-3,2,0,3,11,2,0},{-3,2,0,3,11,2,0},
{-3,2,0,1,9,2,0},{-3,2,0,1,9,2,0},{-3,2,0,1,9,2,0},{-3,2,0,1,9,2,0},{-3,2,0,1,9,2,0},{-3,2,0,1,9,2,0},{-3,2,0,2,11,2,0},{-3,2,0,0,7,1,0},
{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},
{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},
{3,1,-2,1,10,2,0},{3,1,-2,1,10,2,0},{3,1,0,0,5,1,0},{3,1,-2,2,12,2,0},{3,1,2,1,10,2,0},{3,1,2,1,10,2,0},{3,1,0,0,5,1,0},{3,1,2,2,12,2,0},
{3,1,-3,1,10,2,0},{3,1,-3,1,10,2,0},{3,1,0,0,5,1,0},{3,1,-3,2,12,2,0},{3,1,3,1,10,2,0},{3,1,3,1,10,2,0},{3,1,0,0,5,1,0},{3,1,3,2,12,2,0},
{3,1,-1,1,8,2,0},{3,1,-1,1,8,2,0},{3,1,-1,1,8,2,0},{3,1,-1,1,8,2,0},{3,1,-1,1,8,2,0},{3,1,-1,1,8,2,0},{3,1,-1,1,8,2,0},{3,1,-1,1,8,2,0},
{3,1,-1,1,8,2,0},{3,1,0,0,5,1,0},{3,1,-1,3,12,2,0},{3,1,-1,4,12,2,0},{3,1,-1,2,10,2,0},{3,1,-1,2,10,2,0},{3,1,-1,2,10,2,0},{3,1,-1,2,10,2,0},
{3,1,1,1,8,2,0},{3,1,1,1,8,2,0},{3,1,1,1,8,2,0},{3,1,1,1,8,2,0},{3,1,1,1,8,2,0},{3,1,1,1,8,2,0},{3,1,1,1,8,2,0},{3,1,1,1,8,2,0},
{3,1,1,1,8,2,0},{3,1,0,0,5,1,0},{3,1,1,3,12,2,0},{3,1,1,4,12,2,0},{3,1,1,2,10,2,0},{3,1,1,2,10,2,0},{3,1,1,2,10,2,0},{3,1,1,2,10,2,0},
{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},{3,1,0,0,5,1,0},
{3,5,0,0,11,1,0},{3,5,0,0,11,1,0},{3,6,0,0,11,1,0},{3,6,0,0,11,1,0},{3,7,0,0,11,1,0},{3,7,0,0,11,1,0},{3,8,0,0,11,1,0},{3,8,0,0,11,1,0},
{3,3,0,0,9,1,0},{3,3,0,0,9,1,0},{3,3,0,0,9,1,0},{3,3,0,0,9,1,0},{3,3,0,0,9,1,0},{3,3,0,0,9,1,0},{3,3,0,1,11,2,0},{3,3,0,0,9,1,0},
{3,4,0,0,9,1,0},{3,4,0,0,9,1,0},{3,4,0,0,9,1,0},{3,4,0,0,9,1,0},{3,4,0,0,9,1,0},{3,4,0,0,9,1,0},{3,4,0,1,11,2,0},{3,4,0,0,9,1,0},
{3,2,0,0,7,1,0},{3,2,0,0,7,1,0},{3,2,0,0,7,1,0},{3,2,0,0,7,1,0},{3,2,0,0,7,1,0},{3,2,0,0,7,1,0},{3,2,0,0,7,1,0},{3,2,0,0,7,1,0},
{3,2,-1,1,10,2,0},{3,2,-1,1,10,2,0},{3,2,0,0,7,1,0},{3,2,-1,2,12,2,0},{3,2,1,1,10,2,0},{3,2,1,1,10,2,0},{3,2,0,0,7,1,0},{3,2,1,2,12,2,0},
{3,2,0,0,7,1,0},{3,2,0,0,7,1,0},{3,2,0,0,7,1,0},{3,2,0,0,7,1,0},{3,2,0,2,11,2,0},{3,2,0,2,11,2,0},{3,2,0,3,11,2,0},{3,2,0,3,11,2,0},
{3,2,0,1,9,2,0},{3,2,0,1,9,2,0},{3,2,0,1,9,2,0},{3,2,0,1,9,2,0},{3,2,0,1,9,2,0},{3,2,0,1,9,2,0},{3,2,0,2,11,2,0},{3,2,0,0,7,1,0},
{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},
{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},
{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},
{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},
{-1,1,-4,1,10,2,0},{-1,1,-4,1,10,2,0},{-1,1,0,0,3,1,0},{-1,1,-4,2,12,2,0},{-1,1,4,1,10,2,0},{-1,1,4,1,10,2,0},{-1,1,0,0,3,1,0},{-1,1,4,2,12,2,0},
{-1,1,-5,1,10,2,0},{-1,1,-5,1,10,2,0},{-1,1,0,0,3,1,0},{-1,1,-5,2,12,2,0},{-1,1,5,1,10,2,0},{-1,1,5,1,10,2,0},{-1,1,0,0,3,1,0},{-1,1,5,2,12,2,0},
{-1,1,-6,1,10,2,0},{-1,1,-6,1,10,2,0},{-1,1,0,0,3,1,0},{-1,1,-6,2,12,2,0},{-1,1,6,1,10,2,0},{-1,1,6,1,10,2,0},{-1,1,0,0,3,1,0},{-1,1,6,2,12,2,0},
{-1,1,-7,1,10,2,0},{-1,1,-7,1,10,2,0},{-1,1,0,0,3,1,0},{-1,1,-7,2,12,2,0},{-1,1,7,1,10,2,0},{-1,1,7,1,10,2,0},{-1,1,0,0,3,1,0},{-1,1,7,2,12,2,0},
{-1,1,-2,1,8,2,0},{-1,1,-2,1,8,2,0},{-1,1,-2,1,8,2,0},{-1,1,-2,1,8,2,0},{-1,1,-2,1,8,2,0},{-1,1,-2,1,8,2,0},{-1,1,-2,1,8,2,0},{-1,1,-2,1,8,2,0},
{-1,1,-2,1,8,2,0},{-1,1,0,0,3,1,0},{-1,1,-2,3,12,2,0},{-1,1,-2,4,12,2,0},{-1,1,-2,2,10,2,0},{-1,1,-2,2,10,2,0},{-1,1,-2,2,10,2,0},{-1,1,-2,2,10,2,0},
{-1,1,2,1,8,2,0},{-1,1,2,1,8,2,0},{-1,1,2,1,8,2,0},{-1,1,2,1,8,2,0},{-1,1,2,1,8,2,0},{-1,1,2,1,8,2,0},{-1,1,2,1,8,2,0},{-1,1,2,1,8,2,0},
{-1,1,2,1,8,2,0},{-1,1,0,0,3,1,0},{-1,1,2,3,12,2,0},{-1,1,2,4,12,2,0},{-1,1,2,2,10,2,0},{-1,1,2,2,10,2,0},{-1,1,2,2,10,2,0},{-1,1,2,2,10,2,0},
{-1,1,-3,1,8,2,0},{-1,1,-3,1,8,2,0},{-1,1,-3,1,8,2,0},{-1,1,-3,1,8,2,0},{-1,1,-3,1,8,2,0},{-1,1,-3,1,8,2,0},{-1,1,-3,1,8,2,0},{-1,1,-3,1,8,2,0},
{-1,1,-3,1,8,2,0},{-1,1,0,0,3,1,0},{-1,1,-3,3,12,2,0},{-1,1,-3,4,12,2,0},{-1,1,-3,2,10,2,0},{-1,1,-3,2,10,2,0},{-1,1,-3,2,10,2,0},{-1,1,-3,2,10,2,0},
{-1,1,3,1,8,2,0},{-1,1,3,1,8,2,0},{-1,1,3,1,8,2,0},{-1,1,3,1,8,2,0},{-1,1,3,1,8,2,0},{-1,1,3,1,8,2,0},{-1,1,3,1,8,2,0},{-1,1,3,1,8,2,0},
{-1,1,3,1,8,2,0},{-1,1,0,0,3,1,0},{-1,1,3,3,12,2,0},{-1,1,3,4,12,2,0},{-1,1,3,2,10,2,0},{-1,1,3,2,10,2,0},{-1,1,3,2,10,2,0},{-1,1,3,2,10,2,0},
{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},
{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},
{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},
{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},
{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,1,6,2,0},{-1,1,-1,5,12,2,0},{-1,1,-1,6,12,2,0},{-1,1,-1,7,12,2,0},{-1,1,-1,8,12,2,0},
{-1,1,-1,3,10,2,0},{-1,1,-1,3,10,2,0},{-1,1,-1,3,10,2,0},{-1,1,-1,3,10,2,0},{-1,1,-1,4,10,2,0},{-1,1,-1,4,10,2,0},{-1,1,-1,4,10,2,0},{-1,1,-1,4,10,2,0},
{-1,1,-1,2,8,2,0},{-1,1,-1,2,8,2,0},{-1,1,-1,2,8,2,0},{-1,1,-1,2,8,2,0},{-1,1,-1,2,8,2,0},{-1,1,-1,2,8,2,0},{-1,1,-1,2,8,2,0},{-1,1,-1,2,8,2,0},
{-1,1,-1,2,8,2,0},{-1,1,-1,2,8,2,0},{-1,1,-1,2,8,2,0},{-1,1,-1,2,8,2,0},{-1,1,-1,2,8,2,0},{-1,1,-1,2,8,2,0},{-1,1,-1,2,8,2,0},{-1,1,-1,2,8,2,0},
{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},
{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},
{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},
{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},
{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,1,6,2,0},{-1,1,1,5,12,2,0},{-1,1,1,6,12,2,0},{-1,1,1,7,12,2,0},{-1,1,1,8,12,2,0},
{-1,1,1,3,10,2,0},{-1,1,1,3,10,2,0},{-1,1,1,3,10,2,0},{-1,1,1,3,10,2,0},{-1,1,1,4,10,2,0},{-1,1,1,4,10,2,0},{-1,1,1,4,10,2,0},{-1,1,1,4,10,2,0},
{-1,1,1,2,8,2,0},{-1,1,1,2,8,2,0},{-1,1,1,2,8,2,0},{-1,1,1,2,8,2,0},{-1,1,1,2,8,2,0},{-1,1,1,2,8,2,0},{-1,1,1,2,8,2,0},{-1,1,1,2,8,2,0},
{-1,1,1,2,8,2,0},{-1,1,1,2,8,2,0},{-1,1,1,2,8,2,0},{-1,1,1,2,8,2,0},{-1,1,1,2,8,2,0},{-1,1,1,2,8,2,0},{-1,1,1,2,8,2,0},{-1,1,1,2,8,2,0},
{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},
{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},{-1,1,0,0,3,1,0},
{-1,1,0,8,11,2,0},{-1,1,0,8,11,2,0},{-1,1,0,9,11,2,0},{-1,1,0,9,11,2,0},{-1,1,0,10,11,2,0},{-1,1,0,10,11,2,0},{-1,1,0,11,11,2,0},{-1,1,0,11,11,2,0},
{-1,1,0,12,11,2,0},{-1,1,0,12,11,2,0},{-1,1,0,13,11,2,0},{-1,1,0,13,11,2,0},{-1,1,0,14,11,2,0},{-1,1,0,14,11,2,0},{-1,1,0,15,11,2,0},{-1,1,0,15,11,2,0},
{-1,5,0,0,9,1,0},{-1,5,0,0,9,1,0},{-1,5,0,0,9,1,0},{-1,5,0,0,9,1,0},{-1,5,0,0,9,1,0},{-1,5,0,0,9,1,0},{-1,5,0,1,11,2,0},{-1,5,0,0,9,1,0},
{-1,6,0,0,9,1,0},{-1,6,0,0,9,1,0},{-1,6,0,0,9,1,0},{-1,6,0,0,9,1,0},{-1,6,0,0,9,1,0},{-1,6,0,0,9,1,0},{-1,6,0,1,11,2,0},{-1,6,0,0,9,1,0},
{-1,7,0,0,9,1,0},{-1,7,0,0,9,1,0},{-1,7,0,0,9,1,0},{-1,7,0,0,9,1,0},{-1,7,0,0,9,1,0},{-1,7,0,0,9,1,0},{-1,7,0,1,11,2,0},{-1,7,0,0,9,1,0},
{-1,8,0,0,9,1,0},{-1,8,0,0,9,1,0},{-1,8,0,0,9,1,0},{-1,8,0,0,9,1,0},{-1,8,0,0,9,1,0},{-1,8,0,0,9,1,0},{-1,8,0,1,11,2,0},{-1,8,0,0,9,1,0},
{-1,3,0,0,7,1,0},{-1,3,0,0,7,1,0},{-1,3,0,0,7,1,0},{-1,3,0,0,7,1,0},{-1,3,0,0,7,1,0},{-1,3,0,0,7,1,0},{-1,3,0,0,7,1,0},{-1,3,0,0,7,1,0},
{-1,3,-1,1,10,2,0},{-1,3,-1,1,10,2,0},{-1,3,0,0,7,1,0},{-1,3,-1,2,12,2,0},{-1,3,1,1,10,2,0},{-1,3,1,1,10,2,0},{-1,3,0,0,7,1,0},{-1,3,1,2,12,2,0},
{-1,3,0,0,7,1,0},{-1,3,0,0,7,1,0},{-1,3,0,0,7,1,0},{-1,3,0,0,7,1,0},{-1,3,0,2,11,2,0},{-1,3,0,2,11,2,0},{-1,3,0,3,11,2,0},{-1,3,0,3,11,2,0},
{-1,3,0,1,9,2,0},{-1,3,0,1,9,2,0},{-1,3,0,1,9,2,0},{-1,3,0,1,9,2,0},{-1,3,0,1,9,2,0},{-1,3,0,1,9,2,0},{-1,3,0,2,11,2,0},{-1,3,0,0,7,1,0},
{-1,4,0,0,7,1,0},{-1,4,0,0,7,1,0},{-1,4,0,0,7,1,0},{-1,4,0,0,7,1,0},{-1,4,0,0,7,1,0},{-1,4,0,0,7,1,0},{-1,4,0,0,7,1,0},{-1,4,0,0,7,1,0},
{-1,4,-1,1,10,2,0},{-1,4,-1,1,10,2,0},{-1,4,0,0,7,1,0},{-1,4,-1,2,12,2,0},{-1,4,1,1,10,2,0},{-1,4,1,1,10,2,0},{-1,4,0,0,7,1,0},{-1,4,1,2,12,2,0},
{-1,4,0,0,7,1,0},{-1,4,0,0,7,1,0},{-1,4,0,0,7,1,0},{-1,4,0,0,7,1,0},{-1,4,0,2,11,2,0},{-1,4,0,2,11,2,0},{-1,4,0,3,11,2,0},{-1,4,0,3,11,2,0},
{-1,4,0,1,9,2,0},{-1,4,0,1,9,2,0},{-1,4,0,1,9,2,0},{-1,4,0,1,9,2,0},{-1,4,0,1,9,2,0},{-1,4,0,1,9,2,0},{-1,4,0,2,11,2,0},{-1,4,0,0,7,1,0},
{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},
{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},
{-1,2,-2,1,10,2,0},{-1,2,-2,1,10,2,0},{-1,2,0,0,5,1,0},{-1,2,-2,2,12,2,0},{-1,2,2,1,10,2,0},{-1,2,2,1,10,2,0},{-1,2,0,0,5,1,0},{-1,2,2,2,12,2,0},
{-1,2,-3,1,10,2,0},{-1,2,-3,1,10,2,0},{-1,2,0,0,5,1,0},{-1,2,-3,2,12,2,0},{-1,2,3,1,10,2,0},{-1,2,3,1,10,2,0},{-1,2,0,0,5,1,0},{-1,2,3,2,12,2,0},
{-1,2,-1,1,8,2,0},{-1,2,-1,1,8,2,0},{-1,2,-1,1,8,2,0},{-1,2,-1,1,8,2,0},{-1,2,-1,1,8,2,0},{-1,2,-1,1,8,2,0},{-1,2,-1,1,8,2,0},{-1,2,-1,1,8,2,0},
{-1,2,-1,1,8,2,0},{-1,2,0,0,5,1,0},{-1,2,-1,3,12,2,0},{-1,2,-1,4,12,2,0},{-1,2,-1,2,10,2,0},{-1,2,-1,2,10,2,0},{-1,2,-1,2,10,2,0},{-1,2,-1,2,10,2,0},
{-1,2,1,1,8,2,0},{-1,2,1,1,8,2,0},{-1,2,1,1,8,2,0},{-1,2,1,1,8,2,0},{-1,2,1,1,8,2,0},{-1,2,1,1,8,2,0},{-1,2,1,1,8,2,0},{-1,2,1,1,8,2,0},
{-1,2,1,1,8,2,0},{-1,2,0,0,5,1,0},{-1,2,1,3,12,2,0},{-1,2,1,4,12,2,0},{-1,2,1,2,10,2,0},{-1,2,1,2,10,2,0},{-1,2,1,2,10,2,0},{-1,2,1,2,10,2,0},
{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},{-1,2,0,0,5,1,0},
{-1,2,0,4,11,2,0},{-1,2,0,4,11,2,0},{-1,2,0,5,11,2,0},{-1,2,0,5,11,2,0},{-1,2,0,6,11,2,0},{-1,2,0,6,11,2,0},{-1,2,0,7,11,2,0},{-1,2,0,7,11,2,0},
{-1,2,0,2,9,2,0},{-1,2,0,2,9,2,0},{-1,2,0,2,9,2,0},{-1,2,0,2,9,2,0},{-1,2,0,2,9,2,0},{-1,2,0,2,9,2,0},{-1,2,0,2,9,2,0},{-1,2,0,2,9,2,0},
{-1,2,0,3,9,2,0},{-1,2,0,3,9,2,0},{-1,2,0,3,9,2,0},{-1,2,0,3,9,2,0},{-1,2,0,3,9,2,0},{-1,2,0,3,9,2,0},{-1,2,0,3,9,2,0},{-1,2,0,3,9,2,0},
{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},
{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},
{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},{-1,2,0,1,7,2,0},
{-1,2,0,2,9,2,0},{-1,2,0,2,9,2,0},{-1,2,0,2,9,2,0},{-1,2,0,2,9,2,0},{-1,2,0,2,9,2,0},{-1,2,0,2,9,2,0},{-1,2,0,3,11,2,0},{-1,2,0,0,5,1,0},
{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},
{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},
{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},
{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},
{1,1,-4,1,10,2,0},{1,1,-4,1,10,2,0},{1,1,0,0,3,1,0},{1,1,-4,2,12,2,0},{1,1,4,1,10,2,0},{1,1,4,1,10,2,0},{1,1,0,0,3,1,0},{1,1,4,2,12,2,0},
{1,1,-5,1,10,2,0},{1,1,-5,1,10,2,0},{1,1,0,0,3,1,0},{1,1,-5,2,12,2,0},{1,1,5,1,10,2,0},{1,1,5,1,10,2,0},{1,1,0,0,3,1,0},{1,1,5,2,12,2,0},
{1,1,-6,1,10,2,0},{1,1,-6,1,10,2,0},{1,1,0,0,3,1,0},{1,1,-6,2,12,2,0},{1,1,6,1,10,2,0},{1,1,6,1,10,2,0},{1,1,0,0,3,1,0},{1,1,6,2,12,2,0},
{1,1,-7,1,10,2,0},{1,1,-7,1,10,2,0},{1,1,0,0,3,1,0},{1,1,-7,2,12,2,0},{1,1,7,1,10,2,0},{1,1,7,1,10,2,0},{1,1,0,0,3,1,0},{1,1,7,2,12,2,0},
{1,1,-2,1,8,2,0},{1,1,-2,1,8,2,0},{1,1,-2,1,8,2,0},{1,1,-2,1,8,2,0},{1,1,-2,1,8,2,0},{1,1,-2,1,8,2,0},{1,1,-2,1,8,2,0},{1,1,-2,1,8,2,0},
{1,1,-2,1,8,2,0},{1,1,0,0,3,1,0},{1,1,-2,3,12,2,0},{1,1,-2,4,12,2,0},{1,1,-2,2,10,2,0},{1,1,-2,2,10,2,0},{1,1,-2,2,10,2,0},{1,1,-2,2,10,2,0},
{1,1,2,1,8,2,0},{1,1,2,1,8,2,0},{1,1,2,1,8,2,0},{1,1,2,1,8,2,0},{1,1,2,1,8,2,0},{1,1,2,1,8,2,0},{1,1,2,1,8,2,0},{1,1,2,1,8,2,0},
{1,1,2,1,8,2,0},{1,1,0,0,3,1,0},{1,1,2,3,12,2,0},{1,1,2,4,12,2,0},{1,1,2,2,10,2,0},{1,1,2,2,10,2,0},{1,1,2,2,10,2,0},{1,1,2,2,10,2,0},
{1,1,-3,1,8,2,0},{1,1,-3,1,8,2,0},{1,1,-3,1,8,2,0},{1,1,-3,1,8,2,0},{1,1,-3,1,8,2,0},{1,1,-3,1,8,2,0},{1,1,-3,1,8,2,0},{1,1,-3,1,8,2,0},
{1,1,-3,1,8,2,0},{1,1,0,0,3,1,0},{1,1,-3,3,12,2,0},{1,1,-3,4,12,2,0},{1,1,-3,2,10,2,0},{1,1,-3,2,10,2,0},{1,1,-3,2,10,2,0},{1,1,-3,2,10,2,0},
{1,1,3,1,8,2,0},{1,1,3,1,8,2,0},{1,1,3,1,8,2,0},{1,1,3,1,8,2,0},{1,1,3,1,8,2,0},{1,1,3,1,8,2,0},{1,1,3,1,8,2,0},{1,1,3,1,8,2,0},
{1,1,3,1,8,2,0},{1,1,0,0,3,1,0},{1,1,3,3,12,2,0},{1,1,3,4,12,2,0},{1,1,3,2,10,2,0},{1,1,3,2,10,2,0},{1,1,3,2,10,2,0},{1,1,3,2,10,2,0},
{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},
{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},
{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},
{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},
{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,1,6,2,0},{1,1,-1,5,12,2,0},{1,1,-1,6,12,2,0},{1,1,-1,7,12,2,0},{1,1,-1,8,12,2,0},
{1,1,-1,3,10,2,0},{1,1,-1,3,10,2,0},{1,1,-1,3,10,2,0},{1,1,-1,3,10,2,0},{1,1,-1,4,10,2,0},{1,1,-1,4,10,2,0},{1,1,-1,4,10,2,0},{1,1,-1,4,10,2,0},
{1,1,-1,2,8,2,0},{1,1,-1,2,8,2,0},{1,1,-1,2,8,2,0},{1,1,-1,2,8,2,0},{1,1,-1,2,8,2,0},{1,1,-1,2,8,2,0},{1,1,-1,2,8,2,0},{1,1,-1,2,8,2,0},
{1,1,-1,2,8,2,0},{1,1,-1,2,8,2,0},{1,1,-1,2,8,2,0},{1,1,-1,2,8,2,0},{1,1,-1,2,8,2,0},{1,1,-1,2,8,2,0},{1,1,-1,2,8,2,0},{1,1,-1,2,8,2,0},
{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},
{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},
{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},
{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},
{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,1,6,2,0},{1,1,1,5,12,2,0},{1,1,1,6,12,2,0},{1,1,1,7,12,2,0},{1,1,1,8,12,2,0},
{1,1,1,3,10,2,0},{1,1,1,3,10,2,0},{1,1,1,3,10,2,0},{1,1,1,3,10,2,0},{1,1,1,4,10,2,0},{1,1,1,4,10,2,0},{1,1,1,4,10,2,0},{1,1,1,4,10,2,0},
{1,1,1,2,8,2,0},{1,1,1,2,8,2,0},{1,1,1,2,8,2,0},{1,1,1,2,8,2,0},{1,1,1,2,8,2,0},{1,1,1,2,8,2,0},{1,1,1,2,8,2,0},{1,1,1,2,8,2,0},
{1,1,1,2,8,2,0},{1,1,1,2,8,2,0},{1,1,1,2,8,2,0},{1,1,1,2,8,2,0},{1,1,1,2,8,2,0},{1,1,1,2,8,2,0},{1,1,1,2,8,2,0},{1,1,1,2,8,2,0},
{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},
{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},{1,1,0,0,3,1,0},
{1,1,0,8,11,2,0},{1,1,0,8,11,2,0},{1,1,0,9,11,2,0},{1,1,0,9,11,2,0},{1,1,0,10,11,2,0},{1,1,0,10,11,2,0},{1,1,0,11,11,2,0},{1,1,0,11,11,2,0},
{1,1,0,12,11,2,0},{1,1,0,12,11,2,0},{1,1,0,13,11,2,0},{1,1,0,13,11,2,0},{1,1,0,14,11,2,0},{1,1,0,14,11,2,0},{1,1,0,15,11,2,0},{1,1,0,15,11,2,0},
{1,5,0,0,9,1,0},{1,5,0,0,9,1,0},{1,5,0,0,9,1,0},{1,5,0,0,9,1,0},{1,5,0,0,9,1,0},{1,5,0,0,9,1,0},{1,5,0,1,11,2,0},{1,5,0,0,9,1,0},
{1,6,0,0,9,1,0},{1,6,0,0,9,1,0},{1,6,0,0,9,1,0},{1,6,0,0,9,1,0},{1,6,0,0,9,1,0},{1,6,0,0,9,1,0},{1,6,0,1,11,2,0},{1,6,0,0,9,1,0},
{1,7,0,0,9,1,0},{1,7,0,0,9,1,0},{1,7,0,0,9,1,0},{1,7,0,0,9,1,0},{1,7,0,0,9,1,0},{1,7,0,0,9,1,0},{1,7,0,1,11,2,0},{1,7,0,0,9,1,0},
{1,8,0,0,9,1,0},{1,8,0,0,9,1,0},{1,8,0,0,9,1,0},{1,8,0,0,9,1,0},{1,8,0,0,9,1,0},{1,8,0,0,9,1,0},{1,8,0,1,11,2,0},{1,8,0,0,9,1,0},
{1,3,0,0,7,1,0},{1,3,0,0,7,1,0},{1,3,0,0,7,1,0},{1,3,0,0,7,1,0},{1,3,0,0,7,1,0},{1,3,0,0,7,1,0},{1,3,0,0,7,1,0},{1,3,0,0,7,1,0},
{1,3,-1,1,10,2,0},{1,3,-1,1,10,2,0},{1,3,0,0,7,1,0},{1,3,-1,2,12,2,0},{1,3,1,1,10,2,0},{1,3,1,1,10,2,0},{1,3,0,0,7,1,0},{1,3,1,2,12,2,0},
{1,3,0,0,7,1,0},{1,3,0,0,7,1,0},{1,3,0,0,7,1,0},{1,3,0,0,7,1,0},{1,3,0,2,11,2,0},{1,3,0,2,11,2,0},{1,3,0,3,11,2,0},{1,3,0,3,11,2,0},
{1,3,0,1,9,2,0},{1,3,0,1,9,2,0},{1,3,0,1,9,2,0},{1,3,0,1,9,2,0},{1,3,0,1,9,2,0},{1,3,0,1,9,2,0},{1,3,0,2,11,2,0},{1,3,0,0,7,1,0},
{1,4,0,0,7,1,0},{1,4,0,0,7,1,0},{1,4,0,0,7,1,0},{1,4,0,0,7,1,0},{1,4,0,0,7,1,0},{1,4,0,0,7,1,0},{1,4,0,0,7,1,0},{1,4,0,0,7,1,0},
{1,4,-1,1,10,2,0},{1,4,-1,1,10,2,0},{1,4,0,0,7,1,0},{1,4,-1,2,12,2,0},{1,4,1,1,10,2,0},{1,4,1,1,10,2,0},{1,4,0,0,7,1,0},{1,4,1,2,12,2,0},
{1,4,0,0,7,1,0},{1,4,0,0,7,1,0},{1,4,0,0,7,1,0},{1,4,0,0,7,1,0},{1,4,0,2,11,2,0},{1,4,0,2,11,2,0},{1,4,0,3,11,2,0},{1,4,0,3,11,2,0},
{1,4,0,1,9,2,0},{1,4,0,1,9,2,0},{1,4,0,1,9,2,0},{1,4,0,1,9,2,0},{1,4,0,1,9,2,0},{1,4,0,1,9,2,0},{1,4,0,2,11,2,0},{1,4,0,0,7,1,0},
{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},
{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},
{1,2,-2,1,10,2,0},{1,2,-2,1,10,2,0},{1,2,0,0,5,1,0},{1,2,-2,2,12,2,0},{1,2,2,1,10,2,0},{1,2,2,1,10,2,0},{1,2,0,0,5,1,0},{1,2,2,2,12,2,0},
{1,2,-3,1,10,2,0},{1,2,-3,1,10,2,0},{1,2,0,0,5,1,0},{1,2,-3,2,12,2,0},{1,2,3,1,10,2,0},{1,2,3,1,10,2,0},{1,2,0,0,5,1,0},{1,2,3,2,12,2,0},
{1,2,-1,1,8,2,0},{1,2,-1,1,8,2,0},{1,2,-1,1,8,2,0},{1,2,-1,1,8,2,0},{1,2,-1,1,8,2,0},{1,2,-1,1,8,2,0},{1,2,-1,1,8,2,0},{1,2,-1,1,8,2,0},
{1,2,-1,1,8,2,0},{1,2,0,0,5,1,0},{1,2,-1,3,12,2,0},{1,2,-1,4,12,2,0},{1,2,-1,2,10,2,0},{1,2,-1,2,10,2,0},{1,2,-1,2,10,2,0},{1,2,-1,2,10,2,0},
{1,2,1,1,8,2,0},{1,2,1,1,8,2,0},{1,2,1,1,8,2,0},{1,2,1,1,8,2,0},{1,2,1,1,8,2,0},{1,2,1,1,8,2,0},{1,2,1,1,8,2,0},{1,2,1,1,8,2,0},
{1,2,1,1,8,2,0},{1,2,0,0,5,1,0},{1,2,1,3,12,2,0},{1,2,1,4,12,2,0},{1,2,1,2,10,2,0},{1,2,1,2,10,2,0},{1,2,1,2,10,2,0},{1,2,1,2,10,2,0},
{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},{1,2,0,0,5,1,0},
{1,2,0,4,11,2,0},{1,2,0,4,11,2,0},{1,2,0,5,11,2,0},{1,2,0,5,11,2,0},{1,2,0,6,11,2,0},{1,2,0,6,11,2,0},{1,2,0,7,11,2,0},{1,2,0,7,11,2,0},
{1,2,0,2,9,2,0},{1,2,0,2,9,2,0},{1,2,0,2,9,2,0},{1,2,0,2,9,2,0},{1,2,0,2,9,2,0},{1,2,0,2,9,2,0},{1,2,0,2,9,2,0},{1,2,0,2,9,2,0},
{1,2,0,3,9,2,0},{1,2,0,3,9,2,0},{1,2,0,3,9,2,0},{1,2,0,3,9,2,0},{1,2,0,3,9,2,0},{1,2,0,3,9,2,0},{1,2,0,3,9,2,0},{1,2,0,3,9,2,0},
{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},
{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},
{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},{1,2,0,1,7,2,0},
{1,2,0,2,9,2,0},{1,2,0,2,9,2,0},{1,2,0,2,9,2,0},{1,2,0,2,9,2,0},{1,2,0,2,9,2,0},{1,2,0,2,9,2,0},{1,2,0,3,11,2,0},{1,2,0,0,5,1,0},
{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},
{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},
{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},
{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},{0,0,0,0,0,0,0},
{0,32,0,0,12,1,0},{0,33,0,0,12,1,0},{0,34,0,0,12,1,0},{0,35,0,0,12,1,0},{0,36,0,0,12,1,0},{0,37,0,0,12,1,0},{0,38,0,0,12,1,0},{0,39,0,0,12,1,0},
{0,40,0,0,12,1,0},{0,41,0,0,12,1,0},{0,42,0,0,12,1,0},{0,43,0,0,12,1,0},{0,44,0,0,12,1,0},{0,45,0,0,12,1,0},{0,46,0,0,12,1,0},{0,47,0,0,12,1,0},
{0,48,0,0,12,1,0},{0,49,0,0,12,1,0},{0,50,0,0,12,1,0},{0,51,0,0,12,1,0},{0,52,0,0,12,1,0},{0,53,0,0,12,1,0},{0,54,0,0,12,1,0},{0,55,0,0,12,1,0},
{0,56,0,0,12,1,0},{0,57,0,0,12,1,0},{0,58,0,0,12,1,0},{0,59,0,0,12,1,0},{0,60,0,0,12,1,0},{0,61,0,0,12,1,0},{0,62,0,0,12,1,0},{0,63,0,0,12,1,0},
{0,16,0,0,10,1,0},{0,16,0,0,10,1,0},{0,16,0,0,10,1,0},{0,16,0,0,10,1,0},{0,17,0,0,10,1,0},{0,17,0,0,10,1,0},{0,17,0,0,10,1,0},{0,17,0,0,10,1,0},
{0,18,0,0,10,1,0},{0,18,0,0,10,1,0},{0,18,0,0,10,1,0},{0,18,0,0,10,1,0},{0,19,0,0,10,1,0},{0,19,0,0,10,1,0},{0,19,0,0,10,1,0},{0,19,0,0,10,1,0},
{0,20,0,0,10,1,0},{0,20,0,0,10,1,0},{0,20,0,0,10,1,0},{0,20,0,0,10,1,0},{0,21,0,0,10,1,0},{0,21,0,0,10,1,0},{0,21,0,0,10,1,0},{0,21,0,0,10,1,0},
{0,22,0,0,10,1,0},{0,22,0,0,10,1,0},{0,22,0,0,10,1,0},{0,22,0,0,10,1,0},{0,23,0,0,10,1,0},{0,23,0,0,10,1,0},{0,23,0,0,10,1,0},{0,23,0,0,10,1,0},
{0,24,0,0,10,1,0},{0,24,0,0,10,1,0},{0,24,0,0,10,1,0},{0,24,0,0,10,1,0},{0,25,0,0,10,1,0},{0,25,0,0,10,1,0},{0,25,0,0,10,1,0},{0,25,0,0,10,1,0},
{0,26,0,0,10,1,0},{0,26,0,0,10,1,0},{0,26,0,0,10,1,0},{0,26,0,0,10,1,0},{0,27,0,0,10,1,0},{0,27,0,0,10,1,0},{0,27,0,0,10,1,0},{0,27,0,0,10,1,0},
{0,28,0,0,10,1,0},{0,28,0,0,10,1,0},{0,28,0,0,10,1,0},{0,28,0,0,10,1,0},{0,29,0,0,10,1,0},{0,29,0,0,10,1,0},{0,29,0,0,10,1,0},{0,29,0,0,10,1,0},
{0,30,0,0,10,1,0},{0,30,0,0,10,1,0},{0,30,0,0,10,1,0},{0,30,0,0,10,1,0},{0,31,0,0,10,1,0},{0,31,0,0,10,1,0},{0,31,0,0,10,1,0},{0,31,0,0,10,1,0},
{0,8,0,0,8,1,0},{0,8,0,0,8,1,0},{0,8,0,0,8,1,0},{0,8,0,0,8,1,0},{0,8,-1,1,11,2,0},{0,8,0,0,8,1,0},{0,8,1,1,11,2,0},{0,8,0,0,8,1,0},
{0,8,0,0,8,1,0},{0,8,0,0,8,1,0},{0,8,0,2,12,2,0},{0,8,0,3,12,2,0},{0,8,0,1,10,2,0},{0,8,0,1,10,2,0},{0,8,0,1,10,2,0},{0,8,0,0,8,1,0},
{0,9,0,0,8,1,0},{0,9,0,0,8,1,0},{0,9,0,0,8,1,0},{0,9,0,0,8,1,0},{0,9,-1,1,11,2,0},{0,9,0,0,8,1,0},{0,9,1,1,11,2,0},{0,9,0,0,8,1,0},
{0,9,0,0,8,1,0},{0,9,0,0,8,1,0},{0,9,0,2,12,2,0},{0,9,0,3,12,2,0},{0,9,0,1,10,2,0},{0,9,0,1,10,2,0},{0,9,0,1,10,2,0},{0,9,0,0,8,1,0},
{0,10,0,0,8,1,0},{0,10,0,0,8,1,0},{0,10,0,0,8,1,0},{0,10,0,0,8,1,0},{0,10,-1,1,11,2,0},{0,10,0,0,8,1,0},{0,10,1,1,11,2,0},{0,10,0,0,8,1,0},
{0,10,0,0,8,1,0},{0,10,0,0,8,1,0},{0,10,0,2,12,2,0},{0,10,0,3,12,2,0},{0,10,0,1,10,2,0},{0,10,0,1,10,2,0},{0,10,0,1,10,2,0},{0,10,0,0,8,1,0},
{0,11,0,0,8,1,0},{0,11,0,0,8,1,0},{0,11,0,0,8,1,0},{0,11,0,0,8,1,0},{0,11,-1,1,11,2,0},{0,11,0,0,8,1,0},{0,11,1,1,11,2,0},{0,11,0,0,8,1,0},
{0,11,0,0,8,1,0},{0,11,0,0,8,1,0},{0,11,0,2,12,2,0},{0,11,0,3,12,2,0},{0,11,0,1,10,2,0},{0,11,0,1,10,2,0},{0,11,0,1,10,2,0},{0,11,0,0,8,1,0},
{0,12,0,0,8,1,0},{0,12,0,0,8,1,0},{0,12,0,0,8,1,0},{0,12,0,0,8,1,0},{0,12,-1,1,11,2,0},{0,12,0,0,8,1,0},{0,12,1,1,11,2,0},{0,12,0,0,8,1,0},
{0,12,0,0,8,1,0},{0,12,0,0,8,1,0},{0,12,0,2,12,2,0},{0,12,0,3,12,2,0},{0,12,0,1,10,2,0},{0,12,0,1,10,2,0},{0,12,0,1,10,2,0},{0,12,0,0,8,1,0},
{0,13,0,0,8,1,0},{0,13,0,0,8,1,0},{0,13,0,0,8,1,0},{0,13,0,0,8,1,0},{0,13,-1,1,11,2,0},{0,13,0,0,8,1,0},{0,13,1,1,11,2,0},{0,13,0,0,8,1,0},
{0,13,0,0,8,1,0},{0,13,0,0,8,1,0},{0,13,0,2,12,2,0},{0,13,0,3,12,2,0},{0,13,0,1,10,2,0},{0,13,0,1,10,2,0},{0,13,0,1,10,2,0},{0,13,0,0,8,1,0},
{0,14,0,0,8,1,0},{0,14,0,0,8,1,0},{0,14,0,0,8,1,0},{0,14,0,0,8,1,0},{0,14,-1,1,11,2,0},{0,14,0,0,8,1,0},{0,14,1,1,11,2,0},{0,14,0,0,8,1,0},
{0,14,0,0,8,1,0},{0,14,0,0,8,1,0},{0,14,0,2,12,2,0},{0,14,0,3,12,2,0},{0,14,0,1,10,2,0},{0,14,0,1,10,2,0},{0,14,0,1,10,2,0},{0,14,0,0,8,1,0},
{0,15,0,0,8,1,0},{0,15,0,0,8,1,0},{0,15,0,0,8,1,0},{0,15,0,0,8,1,0},{0,15,-1,1,11,2,0},{0,15,0,0,8,1,0},{0,15,1,1,11,2,0},{0,15,0,0,8,1,0},
{0,15,0,0,8,1,0},{0,15,0,0,8,1,0},{0,15,0,2,12,2,0},{0,15,0,3,12,2,0},{0,15,0,1,10,2,0},{0,15,0,1,10,2,0},{0,15,0,1,10,2,0},{0,15,0,0,8,1,0},
{0,4,0,0,6,1,0},{0,4,0,0,6,1,0},{0,4,0,0,6,1,0},{0,4,0,0,6,1,0},{0,4,0,0,6,1,0},{0,4,0,0,6,1,0},{0,4,0,0,6,1,0},{0,4,0,0,6,1,0},
{0,4,-2,1,11,2,0},{0,4,0,0,6,1,0},{0,4,2,1,11,2,0},{0,4,0,0,6,1,0},{0,4,-3,1,11,2,0},{0,4,0,0,6,1,0},{0,4,3,1,11,2,0},{0,4,0,0,6,1,0},
{0,4,-1,1,9,2,0},{0,4,-1,1,9,2,0},{0,4,-1,1,9,2,0},{0,4,-1,1,9,2,0},{0,4,0,0,6,1,0},{0,4,0,0,6,1,0},{0,4,-1,2,11,2,0},{0,4,-1,2,11,2,0},
{0,4,1,1,9,2,0},{0,4,1,1,9,2,0},{0,4,1,1,9,2,0},{0,4,1,1,9,2,0},{0,4,0,0,6,1,0},{0,4,0,0,6,1,0},{0,4,1,2,11,2,0},{0,4,1,2,11,2,0},
{0,4,0,0,6,1,0},{0,4,0,0,6,1,0},{0,4,0,0,6,1,0},{0,4,0,0,6,1,0},{0,4,0,4,12,2,0},{0,4,0,5,12,2,0},{0,4,0,6,12,2,0},{0,4,0,7,12,2,0},
{0,4,0,2,10,2,0},{0,4,0,2,10,2,0},{0,4,0,2,10,2,0},{0,4,0,2,10,2,0},{0,4,0,3,10,2,0},{0,4,0,3,10,2,0},{0,4,0,3,10,2,0},{0,4,0,3,10,2,0},
{0,4,0,1,8,2,0},{0,4,0,1,8,2,0},{0,4,0,1,8,2,0},{0,4,0,1,8,2,0},{0,4,0,1,8,2,0},{0,4,0,1,8,2,0},{0,4,0,1,8,2,0},{0,4,0,1,8,2,0},
{0,4,0,1,8,2,0},{0,4,0,1,8,2,0},{0,4,0,1,8,2,0},{0,4,0,1,8,2,0},{0,4,0,2,10,2,0},{0,4,0,2,10,2,0},{0,4,0,2,10,2,0},{0,4,0,0,6,1,0},
{0,5,0,0,6,1,0},{0,5,0,0,6,1,0},{0,5,0,0,6,1,0},{0,5,0,0,6,1,0},{0,5,0,0,6,1,0},{0,5,0,0,6,1,0},{0,5,0,0,6,1,0},{0,5,0,0,6,1,0},
{0,5,-2,1,11,2,0},{0,5,0,0,6,1,0},{0,5,2,1,11,2,0},{0,5,0,0,6,1,0},{0,5,-3,1,11,2,0},{0,5,0,0,6,1,0},{0,5,3,1,11,2,0},{0,5,0,0,6,1,0},
{0,5,-1,1,9,2,0},{0,5,-1,1,9,2,0},{0,5,-1,1,9,2,0},{0,5,-1,1,9,2,0},{0,5,0,0,6,1,0},{0,5,0,0,6,1,0},{0,5,-1,2,11,2,0},{0,5,-1,2,11,2,0},
{0,5,1,1,9,2,0},{0,5,1,1,9,2,0},{0,5,1,1,9,2,0},{0,5,1,1,9,2,0},{0,5,0,0,6,1,0},{0,5,0,0,6,1,0},{0,5,1,2,11,2,0},{0,5,1,2,11,2,0},
{0,5,0,0,6,1,0},{0,5,0,0,6,1,0},{0,5,0,0,6,1,0},{0,5,0,0,6,1,0},{0,5,0,4,12,2,0},{0,5,0,5,12,2,0},{0,5,0,6,12,2,0},{0,5,0,7,12,2,0},
{0,5,0,2,10,2,0},{0,5,0,2,10,2,0},{0,5,0,2,10,2,0},{0,5,0,2,10,2,0},{0,5,0,3,10,2,0},{0,5,0,3,10,2,0},{0,5,0,3,10,2,0},{0,5,0,3,10,2,0},
{0,5,0,1,8,2,0},{0,5,0,1,8,2,0},{0,5,0,1,8,2,0},{0,5,0,1,8,2,0},{0,5,0,1,8,2,0},{0,5,0,1,8,2,0},{0,5,0,1,8,2,0},{0,5,0,1,8,2,0},
{0,5,0,1,8,2,0},{0,5,0,1,8,2,0},{0,5,0,1,8,2,0},{0,5,0,1,8,2,0},{0,5,0,2,10,2,0},{0,5,0,2,10,2,0},{0,5,0,2,10,2,0},{0,5,0,0,6,1,0},
{0,6,0,0,6,1,0},{0,6,0,0,6,1,0},{0,6,0,0,6,1,0},{0,6,0,0,6,1,0},{0,6,0,0,6,1,0},{0,6,0,0,6,1,0},{0,6,0,0,6,1,0},{0,6,0,0,6,1,0},
{0,6,-2,1,11,2,0},{0,6,0,0,6,1,0},{0,6,2,1,11,2,0},{0,6,0,0,6,1,0},{0,6,-3,1,11,2,0},{0,6,0,0,6,1,0},{0,6,3,1,11,2,0},{0,6,0,0,6,1,0},
{0,6,-1,1,9,2,0},{0,6,-1,1,9,2,0},{0,6,-1,1,9,2,0},{0,6,-1,1,9,2,0},{0,6,0,0,6,1,0},{0,6,0,0,6,1,0},{0,6,-1,2,11,2,0},{0,6,-1,2,11,2,0},
{0,6,1,1,9,2,0},{0,6,1,1,9,2,0},{0,6,1,1,9,2,0},{0,6,1,1,9,2,0},{0,6,0,0,6,1,0},{0,6,0,0,6,1,0},{0,6,1,2,11,2,0},{0,6,1,2,11,2,0},
{0,6,0,0,6,1,0},{0,6,0,0,6,1,0},{0,6,0,0,6,1,0},{0,6,0,0,6,1,0},{0,6,0,4,12,2,0},{0,6,0,5,12,2,0},{0,6,0,6,12,2,0},{0,6,0,7,12,2,0},
{0,6,0,2,10,2,0},{0,6,0,2,10,2,0},{0,6,0,2,10,2,0},{0,6,0,2,10,2,0},{0,6,0,3,10,2,0},{0,6,0,3,10,2,0},{0,6,0,3,10,2,0},{0,6,0,3,10,2,0},
{0,6,0,1,8,2,0},{0,6,0,1,8,2,0},{0,6,0,1,8,2,0},{0,6,0,1,8,2,0},{0,6,0,1,8,2,0},{0,6,0,1,8,2,0},{0,6,0,1,8,2,0},{0,6,0,1,8,2,0},
{0,6,0,1,8,2,0},{0,6,0,1,8,2,0},{0,6,0,1,8,2,0},{0,6,0,1,8,2,0},{0,6,0,2,10,2,0},{0,6,0,2,10,2,0},{0,6,0,2,10,2,0},{0,6,0,0,6,1,0},
{0,7,0,0,6,1,0},{0,7,0,0,6,1,0},{0,7,0,0,6,1,0},{0,7,0,0,6,1,0},{0,7,0,0,6,1,0},{0,7,0,0,6,1,0},{0,7,0,0,6,1,0},{0,7,0,0,6,1,0},
{0,7,-2,1,11,2,0},{0,7,0,0,6,1,0},{0,7,2,1,11,2,0},{0,7,0,0,6,1,0},{0,7,-3,1,11,2,0},{0,7,0,0,6,1,0},{0,7,3,1,11,2,0},{0,7,0,0,6,1,0},
{0,7,-1,1,9,2,0},{0,7,-1,1,9,2,0},{0,7,-1,1,9,2,0},{0,7,-1,1,9,2,0},{0,7,0,0,6,1,0},{0,7,0,0,6,1,0},{0,7,-1,2,11,2,0},{0,7,-1,2,11,2,0},
{0,7,1,1,9,2,0},{0,7,1,1,9,2,0},{0,7,1,1,9,2,0},{0,7,1,1,9,2,0},{0,7,0,0,6,1,0},{0,7,0,0,6,1,0},{0,7,1,2,11,2,0},{0,7,1,2,11,2,0},
{0,7,0,0,6,1,0},{0,7,0,0,6,1,0},{0,7,0,0,6,1,0},{0,7,0,0,6,1,0},{0,7,0,4,12,2,0},{0,7,0,5,12,2,0},{0,7,0,6,12,2,0},{0,7,0,7,12,2,0},
{0,7,0,2,10,2,0},{0,7,0,2,10,2,0},{0,7,0,2,10,2,0},{0,7,0,2,10,2,0},{0,7,0,3,10,2,0},{0,7,0,3,10,2,0},{0,7,0,3,10,2,0},{0,7,0,3,10,2,0},
{0,7,0,1,8,2,0},{0,7,0,1,8,2,0},{0,7,0,1,8,2,0},{0,7,0,1,8,2,0},{0,7,0,1,8,2,0},{0,7,0,1,8,2,0},{0,7,0,1,8,2,0},{0,7,0,1,8,2,0},
{0,7,0,1,8,2,0},{0,7,0,1,8,2,0},{0,7,0,1,8,2,0},{0,7,0,1,8,2,0},{0,7,0,2,10,2,0},{0,7,0,2,10,2,0},{0,7,0,2,10,2,0},{0,7,0,0,6,1,0},
{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},
{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},
{0,2,-4,1,11,2,0},{0,2,0,0,4,1,0},{0,2,4,1,11,2,0},{0,2,0,0,4,1,0},{0,2,-5,1,11,2,0},{0,2,0,0,4,1,0},{0,2,5,1,11,2,0},{0,2,0,0,4,1,0},
{0,2,-6,1,11,2,0},{0,2,0,0,4,1,0},{0,2,6,1,11,2,0},{0,2,0,0,4,1,0},{0,2,-7,1,11,2,0},{0,2,0,0,4,1,0},{0,2,7,1,11,2,0},{0,2,0,0,4,1,0},
{0,2,-2,1,9,2,0},{0,2,-2,1,9,2,0},{0,2,-2,1,9,2,0},{0,2,-2,1,9,2,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,-2,2,11,2,0},{0,2,-2,2,11,2,0},
{0,2,2,1,9,2,0},{0,2,2,1,9,2,0},{0,2,2,1,9,2,0},{0,2,2,1,9,2,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,2,2,11,2,0},{0,2,2,2,11,2,0},
{0,2,-3,1,9,2,0},{0,2,-3,1,9,2,0},{0,2,-3,1,9,2,0},{0,2,-3,1,9,2,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,-3,2,11,2,0},{0,2,-3,2,11,2,0},
{0,2,3,1,9,2,0},{0,2,3,1,9,2,0},{0,2,3,1,9,2,0},{0,2,3,1,9,2,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,3,2,11,2,0},{0,2,3,2,11,2,0},
{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},
{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},
{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,-1,3,11,2,0},{0,2,-1,3,11,2,0},{0,2,-1,4,11,2,0},{0,2,-1,4,11,2,0},
{0,2,-1,2,9,2,0},{0,2,-1,2,9,2,0},{0,2,-1,2,9,2,0},{0,2,-1,2,9,2,0},{0,2,-1,2,9,2,0},{0,2,-1,2,9,2,0},{0,2,-1,2,9,2,0},{0,2,-1,2,9,2,0},
{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},
{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},
{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,1,3,11,2,0},{0,2,1,3,11,2,0},{0,2,1,4,11,2,0},{0,2,1,4,11,2,0},
{0,2,1,2,9,2,0},{0,2,1,2,9,2,0},{0,2,1,2,9,2,0},{0,2,1,2,9,2,0},{0,2,1,2,9,2,0},{0,2,1,2,9,2,0},{0,2,1,2,9,2,0},{0,2,1,2,9,2,0},
{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},
{0,2,0,8,12,2,0},{0,2,0,9,12,2,0},{0,2,0,10,12,2,0},{0,2,0,11,12,2,0},{0,2,0,12,12,2,0},{0,2,0,13,12,2,0},{0,2,0,14,12,2,0},{0,2,0,15,12,2,0},
{0,2,0,4,10,2,0},{0,2,0,4,10,2,0},{0,2,0,4,10,2,0},{0,2,0,4,10,2,0},{0,2,0,5,10,2,0},{0,2,0,5,10,2,0},{0,2,0,5,10,2,0},{0,2,0,5,10,2,0},
{0,2,0,6,10,2,0},{0,2,0,6,10,2,0},{0,2,0,6,10,2,0},{0,2,0,6,10,2,0},{0,2,0,7,10,2,0},{0,2,0,7,10,2,0},{0,2,0,7,10,2,0},{0,2,0,7,10,2,0},
{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},
{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},
{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},
{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},
{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},
{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},
{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},
{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},
{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},
{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},{0,2,0,1,6,2,0},
{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},
{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,3,10,2,0},{0,2,0,3,10,2,0},{0,2,0,3,10,2,0},{0,2,0,0,4,1,0},
{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},
{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},
{0,3,-4,1,11,2,0},{0,3,0,0,4,1,0},{0,3,4,1,11,2,0},{0,3,0,0,4,1,0},{0,3,-5,1,11,2,0},{0,3,0,0,4,1,0},{0,3,5,1,11,2,0},{0,3,0,0,4,1,0},
{0,3,-6,1,11,2,0},{0,3,0,0,4,1,0},{0,3,6,1,11,2,0},{0,3,0,0,4,1,0},{0,3,-7,1,11,2,0},{0,3,0,0,4,1,0},{0,3,7,1,11,2,0},{0,3,0,0,4,1,0},
{0,3,-2,1,9,2,0},{0,3,-2,1,9,2,0},{0,3,-2,1,9,2,0},{0,3,-2,1,9,2,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,-2,2,11,2,0},{0,3,-2,2,11,2,0},
{0,3,2,1,9,2,0},{0,3,2,1,9,2,0},{0,3,2,1,9,2,0},{0,3,2,1,9,2,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,2,2,11,2,0},{0,3,2,2,11,2,0},
{0,3,-3,1,9,2,0},{0,3,-3,1,9,2,0},{0,3,-3,1,9,2,0},{0,3,-3,1,9,2,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,-3,2,11,2,0},{0,3,-3,2,11,2,0},
{0,3,3,1,9,2,0},{0,3,3,1,9,2,0},{0,3,3,1,9,2,0},{0,3,3,1,9,2,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,3,2,11,2,0},{0,3,3,2,11,2,0},
{0,3,-1,1,7,2,0},{0,3,-1,1,7,2,0},{0,3,-1,1,7,2,0},{0,3,-1,1,7,2,0},{0,3,-1,1,7,2,0},{0,3,-1,1,7,2,0},{0,3,-1,1,7,2,0},{0,3,-1,1,7,2,0},
{0,3,-1,1,7,2,0},{0,3,-1,1,7,2,0},{0,3,-1,1,7,2,0},{0,3,-1,1,7,2,0},{0,3,-1,1,7,2,0},{0,3,-1,1,7,2,0},{0,3,-1,1,7,2,0},{0,3,-1,1,7,2,0},
{0,3,-1,1,7,2,0},{0,3,-1,1,7,2,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,-1,3,11,2,0},{0,3,-1,3,11,2,0},{0,3,-1,4,11,2,0},{0,3,-1,4,11,2,0},
{0,3,-1,2,9,2,0},{0,3,-1,2,9,2,0},{0,3,-1,2,9,2,0},{0,3,-1,2,9,2,0},{0,3,-1,2,9,2,0},{0,3,-1,2,9,2,0},{0,3,-1,2,9,2,0},{0,3,-1,2,9,2,0},
{0,3,1,1,7,2,0},{0,3,1,1,7,2,0},{0,3,1,1,7,2,0},{0,3,1,1,7,2,0},{0,3,1,1,7,2,0},{0,3,1,1,7,2,0},{0,3,1,1,7,2,0},{0,3,1,1,7,2,0},
{0,3,1,1,7,2,0},{0,3,1,1,7,2,0},{0,3,1,1,7,2,0},{0,3,1,1,7,2,0},{0,3,1,1,7,2,0},{0,3,1,1,7,2,0},{0,3,1,1,7,2,0},{0,3,1,1,7,2,0},
{0,3,1,1,7,2,0},{0,3,1,1,7,2,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,1,3,11,2,0},{0,3,1,3,11,2,0},{0,3,1,4,11,2,0},{0,3,1,4,11,2,0},
{0,3,1,2,9,2,0},{0,3,1,2,9,2,0},{0,3,1,2,9,2,0},{0,3,1,2,9,2,0},{0,3,1,2,9,2,0},{0,3,1,2,9,2,0},{0,3,1,2,9,2,0},{0,3,1,2,9,2,0},
{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},{0,3,0,0,4,1,0},
{0,3,0,8,12,2,0},{0,3,0,9,12,2,0},{0,3,0,10,12,2,0},{0,3,0,11,12,2,0},{0,3,0,12,12,2,0},{0,3,0,13,12,2,0},{0,3,0,14,12,2,0},{0,3,0,15,12,2,0},
{0,3,0,4,10,2,0},{0,3,0,4,10,2,0},{0,3,0,4,10,2,0},{0,3,0,4,10,2,0},{0,3,0,5,10,2,0},{0,3,0,5,10,2,0},{0,3,0,5,10,2,0},{0,3,0,5,10,2,0},
{0,3,0,6,10,2,0},{0,3,0,6,10,2,0},{0,3,0,6,10,2,0},{0,3,0,6,10,2,0},{0,3,0,7,10,2,0},{0,3,0,7,10,2,0},{0,3,0,7,10,2,0},{0,3,0,7,10,2,0},
{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},
{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},
{0,3,0,3,8,2,0},{0,3,0,3,8,2,0},{0,3,0,3,8,2,0},{0,3,0,3,8,2,0},{0,3,0,3,8,2,0},{0,3,0,3,8,2,0},{0,3,0,3,8,2,0},{0,3,0,3,8,2,0},
{0,3,0,3,8,2,0},{0,3,0,3,8,2,0},{0,3,0,3,8,2,0},{0,3,0,3,8,2,0},{0,3,0,3,8,2,0},{0,3,0,3,8,2,0},{0,3,0,3,8,2,0},{0,3,0,3,8,2,0},
{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},
{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},
{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},
{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},
{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},
{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},{0,3,0,1,6,2,0},
{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},
{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,2,8,2,0},{0,3,0,3,10,2,0},{0,3,0,3,10,2,0},{0,3,0,3,10,2,0},{0,3,0,0,4,1,0},
{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},
{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},
{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},
{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},
{0,1,-8,1,11,2,0},{0,1,0,0,2,1,0},{0,1,8,1,11,2,0},{0,1,0,0,2,1,0},{0,1,-9,1,11,2,0},{0,1,0,0,2,1,0},{0,1,9,1,11,2,0},{0,1,0,0,2,1,0},
{0,1,-10,1,11,2,0},{0,1,0,0,2,1,0},{0,1,10,1,11,2,0},{0,1,0,0,2,1,0},{0,1,-11,1,11,2,0},{0,1,0,0,2,1,0},{0,1,11,1,11,2,0},{0,1,0,0,2,1,0},
{0,1,-12,1,11,2,0},{0,1,0,0,2,1,0},{0,1,12,1,11,2,0},{0,1,0,0,2,1,0},{0,1,-13,1,11,2,0},{0,1,0,0,2,1,0},{0,1,13,1,11,2,0},{0,1,0,0,2,1,0},
{0,1,-14,1,11,2,0},{0,1,0,0,2,1,0},{0,1,14,1,11,2,0},{0,1,0,0,2,1,0},{0,1,-15,1,11,2,0},{0,1,0,0,2,1,0},{0,1,15,1,11,2,0},{0,1,0,0,2,1,0},
{0,1,-4,1,9,2,0},{0,1,-4,1,9,2,0},{0,1,-4,1,9,2,0},{0,1,-4,1,9,2,0},{0,1,-4,1,9,2,0},{0,1,0,0,2,1,0},{0,1,-4,2,11,2,0},{0,1,-4,2,11,2,0},
{0,1,4,1,9,2,0},{0,1,4,1,9,2,0},{0,1,4,1,9,2,0},{0,1,4,1,9,2,0},{0,1,4,1,9,2,0},{0,1,0,0,2,1,0},{0,1,4,2,11,2,0},{0,1,4,2,11,2,0},
{0,1,-5,1,9,2,0},{0,1,-5,1,9,2,0},{0,1,-5,1,9,2,0},{0,1,-5,1,9,2,0},{0,1,-5,1,9,2,0},{0,1,0,0,2,1,0},{0,1,-5,2,11,2,0},{0,1,-5,2,11,2,0},
{0,1,5,1,9,2,0},{0,1,5,1,9,2,0},{0,1,5,1,9,2,0},{0,1,5,1,9,2,0},{0,1,5,1,9,2,0},{0,1,0,0,2,1,0},{0,1,5,2,11,2,0},{0,1,5,2,11,2,0},
{0,1,-6,1,9,2,0},{0,1,-6,1,9,2,0},{0,1,-6,1,9,2,0},{0,1,-6,1,9,2,0},{0,1,-6,1,9,2,0},{0,1,0,0,2,1,0},{0,1,-6,2,11,2,0},{0,1,-6,2,11,2,0},
{0,1,6,1,9,2,0},{0,1,6,1,9,2,0},{0,1,6,1,9,2,0},{0,1,6,1,9,2,0},{0,1,6,1,9,2,0},{0,1,0,0,2,1,0},{0,1,6,2,11,2,0},{0,1,6,2,11,2,0},
{0,1,-7,1,9,2,0},{0,1,-7,1,9,2,0},{0,1,-7,1,9,2,0},{0,1,-7,1,9,2,0},{0,1,-7,1,9,2,0},{0,1,0,0,2,1,0},{0,1,-7,2,11,2,0},{0,1,-7,2,11,2,0},
{0,1,7,1,9,2,0},{0,1,7,1,9,2,0},{0,1,7,1,9,2,0},{0,1,7,1,9,2,0},{0,1,7,1,9,2,0},{0,1,0,0,2,1,0},{0,1,7,2,11,2,0},{0,1,7,2,11,2,0},
{0,1,-2,1,7,2,0},{0,1,-2,1,7,2,0},{0,1,-2,1,7,2,0},{0,1,-2,1,7,2,0},{0,1,-2,1,7,2,0},{0,1,-2,1,7,2,0},{0,1,-2,1,7,2,0},{0,1,-2,1,7,2,0},
{0,1,-2,1,7,2,0},{0,1,-2,1,7,2,0},{0,1,-2,1,7,2,0},{0,1,-2,1,7,2,0},{0,1,-2,1,7,2,0},{0,1,-2,1,7,2,0},{0,1,-2,1,7,2,0},{0,1,-2,1,7,2,0},
{0,1,-2,1,7,2,0},{0,1,-2,1,7,2,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,-2,3,11,2,0},{0,1,-2,3,11,2,0},{0,1,-2,4,11,2,0},{0,1,-2,4,11,2,0},
{0,1,-2,2,9,2,0},{0,1,-2,2,9,2,0},{0,1,-2,2,9,2,0},{0,1,-2,2,9,2,0},{0,1,-2,2,9,2,0},{0,1,-2,2,9,2,0},{0,1,-2,2,9,2,0},{0,1,-2,2,9,2,0},
{0,1,2,1,7,2,0},{0,1,2,1,7,2,0},{0,1,2,1,7,2,0},{0,1,2,1,7,2,0},{0,1,2,1,7,2,0},{0,1,2,1,7,2,0},{0,1,2,1,7,2,0},{0,1,2,1,7,2,0},
{0,1,2,1,7,2,0},{0,1,2,1,7,2,0},{0,1,2,1,7,2,0},{0,1,2,1,7,2,0},{0,1,2,1,7,2,0},{0,1,2,1,7,2,0},{0,1,2,1,7,2,0},{0,1,2,1,7,2,0},
{0,1,2,1,7,2,0},{0,1,2,1,7,2,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,2,3,11,2,0},{0,1,2,3,11,2,0},{0,1,2,4,11,2,0},{0,1,2,4,11,2,0},
{0,1,2,2,9,2,0},{0,1,2,2,9,2,0},{0,1,2,2,9,2,0},{0,1,2,2,9,2,0},{0,1,2,2,9,2,0},{0,1,2,2,9,2,0},{0,1,2,2,9,2,0},{0,1,2,2,9,2,0},
{0,1,-3,1,7,2,0},{0,1,-3,1,7,2,0},{0,1,-3,1,7,2,0},{0,1,-3,1,7,2,0},{0,1,-3,1,7,2,0},{0,1,-3,1,7,2,0},{0,1,-3,1,7,2,0},{0,1,-3,1,7,2,0},
{0,1,-3,1,7,2,0},{0,1,-3,1,7,2,0},{0,1,-3,1,7,2,0},{0,1,-3,1,7,2,0},{0,1,-3,1,7,2,0},{0,1,-3,1,7,2,0},{0,1,-3,1,7,2,0},{0,1,-3,1,7,2,0},
{0,1,-3,1,7,2,0},{0,1,-3,1,7,2,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,-3,3,11,2,0},{0,1,-3,3,11,2,0},{0,1,-3,4,11,2,0},{0,1,-3,4,11,2,0},
{0,1,-3,2,9,2,0},{0,1,-3,2,9,2,0},{0,1,-3,2,9,2,0},{0,1,-3,2,9,2,0},{0,1,-3,2,9,2,0},{0,1,-3,2,9,2,0},{0,1,-3,2,9,2,0},{0,1,-3,2,9,2,0},
{0,1,3,1,7,2,0},{0,1,3,1,7,2,0},{0,1,3,1,7,2,0},{0,1,3,1,7,2,0},{0,1,3,1,7,2,0},{0,1,3,1,7,2,0},{0,1,3,1,7,2,0},{0,1,3,1,7,2,0},
{0,1,3,1,7,2,0},{0,1,3,1,7,2,0},{0,1,3,1,7,2,0},{0,1,3,1,7,2,0},{0,1,3,1,7,2,0},{0,1,3,1,7,2,0},{0,1,3,1,7,2,0},{0,1,3,1,7,2,0},
{0,1,3,1,7,2,0},{0,1,3,1,7,2,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,3,3,11,2,0},{0,1,3,3,11,2,0},{0,1,3,4,11,2,0},{0,1,3,4,11,2,0},
{0,1,3,2,9,2,0},{0,1,3,2,9,2,0},{0,1,3,2,9,2,0},{0,1,3,2,9,2,0},{0,1,3,2,9,2,0},{0,1,3,2,9,2,0},{0,1,3,2,9,2,0},{0,1,3,2,9,2,0},
{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},
{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},
{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},
{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},
{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},
{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},
{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},
{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},
{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},{0,1,-1,1,5,2,0},
{0,1,-1,5,11,2,0},{0,1,-1,5,11,2,0},{0,1,-1,6,11,2,0},{0,1,-1,6,11,2,0},{0,1,-1,7,11,2,0},{0,1,-1,7,11,2,0},{0,1,-1,8,11,2,0},{0,1,-1,8,11,2,0},
{0,1,-1,3,9,2,0},{0,1,-1,3,9,2,0},{0,1,-1,3,9,2,0},{0,1,-1,3,9,2,0},{0,1,-1,3,9,2,0},{0,1,-1,3,9,2,0},{0,1,-1,3,9,2,0},{0,1,-1,3,9,2,0},
{0,1,-1,4,9,2,0},{0,1,-1,4,9,2,0},{0,1,-1,4,9,2,0},{0,1,-1,4,9,2,0},{0,1,-1,4,9,2,0},{0,1,-1,4,9,2,0},{0,1,-1,4,9,2,0},{0,1,-1,4,9,2,0},
{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},
{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},
{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},
{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},{0,1,-1,2,7,2,0},
{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},
{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},
{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},
{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},
{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},
{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},
{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},
{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},
{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},{0,1,1,1,5,2,0},
{0,1,1,5,11,2,0},{0,1,1,5,11,2,0},{0,1,1,6,11,2,0},{0,1,1,6,11,2,0},{0,1,1,7,11,2,0},{0,1,1,7,11,2,0},{0,1,1,8,11,2,0},{0,1,1,8,11,2,0},
{0,1,1,3,9,2,0},{0,1,1,3,9,2,0},{0,1,1,3,9,2,0},{0,1,1,3,9,2,0},{0,1,1,3,9,2,0},{0,1,1,3,9,2,0},{0,1,1,3,9,2,0},{0,1,1,3,9,2,0},
{0,1,1,4,9,2,0},{0,1,1,4,9,2,0},{0,1,1,4,9,2,0},{0,1,1,4,9,2,0},{0,1,1,4,9,2,0},{0,1,1,4,9,2,0},{0,1,1,4,9,2,0},{0,1,1,4,9,2,0},
{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},
{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},
{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},
{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},{0,1,1,2,7,2,0},
{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},
{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},{0,1,0,0,2,1,0},
{0,1,0,16,12,2,0},{0,1,0,17,12,2,0},{0,1,0,18,12,2,0},{0,1,0,19,12,2,0},{0,1,0,20,12,2,0},{0,1,0,21,12,2,0},{0,1,0,22,12,2,0},{0,1,0,23,12,2,0},
{0,1,0,24,12,2,0},{0,1,0,25,12,2,0},{0,1,0,26,12,2,0},{0,1,0,27,12,2,0},{0,1,0,28,12,2,0},{0,1,0,29,12,2,0},{0,1,0,30,12,2,0},{0,1,0,31,12,2,0},
{0,1,0,8,10,2,0},{0,1,0,8,10,2,0},{0,1,0,8,10,2,0},{0,1,0,8,10,2,0},{0,1,0,9,10,2,0},{0,1,0,9,10,2,0},{0,1,0,9,10,2,0},{0,1,0,9,10,2,0},
{0,1,0,10,10,2,0},{0,1,0,10,10,2,0},{0,1,0,10,10,2,0},{0,1,0,10,10,2,0},{0,1,0,11,10,2,0},{0,1,0,11,10,2,0},{0,1,0,11,10,2,0},{0,1,0,11,10,2,0},
{0,1,0,12,10,2,0},{0,1,0,12,10,2,0},{0,1,0,12,10,2,0},{0,1,0,12,10,2,0},{0,1,0,13,10,2,0},{0,1,0,13,10,2,0},{0,1,0,13,10,2,0},{0,1,0,13,10,2,0},
{0,1,0,14,10,2,0},{0,1,0,14,10,2,0},{0,1,0,14,10,2,0},{0,1,0,14,10,2,0},{0,1,0,15,10,2,0},{0,1,0,15,10,2,0},{0,1,0,15,10,2,0},{0,1,0,15,10,2,0},
{0,1,0,4,8,2,0},{0,1,0,4,8,2,0},{0,1,0,4,8,2,0},{0,1,0,4,8,2,0},{0,1,0,4,8,2,0},{0,1,0,4,8,2,0},{0,1,0,4,8,2,0},{0,1,0,4,8,2,0},
{0,1,0,4,8,2,0},{0,1,0,4,8,2,0},{0,1,0,4,8,2,0},{0,1,0,4,8,2,0},{0,1,0,4,8,2,0},{0,1,0,4,8,2,0},{0,1,0,4,8,2,0},{0,1,0,4,8,2,0},
{0,1,0,5,8,2,0},{0,1,0,5,8,2,0},{0,1,0,5,8,2,0},{0,1,0,5,8,2,0},{0,1,0,5,8,2,0},{0,1,0,5,8,2,0},{0,1,0,5,8,2,0},{0,1,0,5,8,2,0},
{0,1,0,5,8,2,0},{0,1,0,5,8,2,0},{0,1,0,5,8,2,0},{0,1,0,5,8,2,0},{0,1,0,5,8,2,0},{0,1,0,5,8,2,0},{0,1,0,5,8,2,0},{0,1,0,5,8,2,0},
{0,1,0,6,8,2,0},{0,1,0,6,8,2,0},{0,1,0,6,8,2,0},{0,1,0,6,8,2,0},{0,1,0,6,8,2,0},{0,1,0,6,8,2,0},{0,1,0,6,8,2,0},{0,1,0,6,8,2,0},
{0,1,0,6,8,2,0},{0,1,0,6,8,2,0},{0,1,0,6,8,2,0},{0,1,0,6,8,2,0},{0,1,0,6,8,2,0},{0,1,0,6,8,2,0},{0,1,0,6,8,2,0},{0,1,0,6,8,2,0},
{0,1,0,7,8,2,0},{0,1,0,7,8,2,0},{0,1,0,7,8,2,0},{0,1,0,7,8,2,0},{0,1,0,7,8,2,0},{0,1,0,7,8,2,0},{0,1,0,7,8,2,0},{0,1,0,7,8,2,0},
{0,1,0,7,8,2,0},{0,1,0,7,8,2,0},{0,1,0,7,8,2,0},{0,1,0,7,8,2,0},{0,1,0,7,8,2,0},{0,1,0,7,8,2,0},{0,1,0,7,8,2,0},{0,1,0,7,8,2,0},
{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},
{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},
{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},
{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},
{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},
{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},
{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},
{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},{0,1,0,2,6,2,0},
{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},
{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},
{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},
{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},
{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},
{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},
{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},
{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},{0,1,0,3,6,2,0},
{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},
{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},
{0,2,-4,1,11,2,0},{0,2,0,0,4,1,0},{0,2,4,1,11,2,0},{0,2,0,0,4,1,0},{0,2,-5,1,11,2,0},{0,2,0,0,4,1,0},{0,2,5,1,11,2,0},{0,2,0,0,4,1,0},
{0,2,-6,1,11,2,0},{0,2,0,0,4,1,0},{0,2,6,1,11,2,0},{0,2,0,0,4,1,0},{0,2,-7,1,11,2,0},{0,2,0,0,4,1,0},{0,2,7,1,11,2,0},{0,2,0,0,4,1,0},
{0,2,-2,1,9,2,0},{0,2,-2,1,9,2,0},{0,2,-2,1,9,2,0},{0,2,-2,1,9,2,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,-2,2,11,2,0},{0,2,-2,2,11,2,0},
{0,2,2,1,9,2,0},{0,2,2,1,9,2,0},{0,2,2,1,9,2,0},{0,2,2,1,9,2,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,2,2,11,2,0},{0,2,2,2,11,2,0},
{0,2,-3,1,9,2,0},{0,2,-3,1,9,2,0},{0,2,-3,1,9,2,0},{0,2,-3,1,9,2,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,-3,2,11,2,0},{0,2,-3,2,11,2,0},
{0,2,3,1,9,2,0},{0,2,3,1,9,2,0},{0,2,3,1,9,2,0},{0,2,3,1,9,2,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,3,2,11,2,0},{0,2,3,2,11,2,0},
{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},
{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},
{0,2,-1,1,7,2,0},{0,2,-1,1,7,2,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,-1,3,11,2,0},{0,2,-1,3,11,2,0},{0,2,-1,4,11,2,0},{0,2,-1,4,11,2,0},
{0,2,-1,2,9,2,0},{0,2,-1,2,9,2,0},{0,2,-1,2,9,2,0},{0,2,-1,2,9,2,0},{0,2,-1,2,9,2,0},{0,2,-1,2,9,2,0},{0,2,-1,2,9,2,0},{0,2,-1,2,9,2,0},
{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},
{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},
{0,2,1,1,7,2,0},{0,2,1,1,7,2,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,1,3,11,2,0},{0,2,1,3,11,2,0},{0,2,1,4,11,2,0},{0,2,1,4,11,2,0},
{0,2,1,2,9,2,0},{0,2,1,2,9,2,0},{0,2,1,2,9,2,0},{0,2,1,2,9,2,0},{0,2,1,2,9,2,0},{0,2,1,2,9,2,0},{0,2,1,2,9,2,0},{0,2,1,2,9,2,0},
{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},{0,2,0,0,4,1,0},
{0,2,0,8,12,2,0},{0,2,0,9,12,2,0},{0,2,0,10,12,2,0},{0,2,0,11,12,2,0},{0,2,0,12,12,2,0},{0,2,0,13,12,2,0},{0,2,0,14,12,2,0},{0,2,0,15,12,2,0},
{0,2,0,4,10,2,0},{0,2,0,4,10,2,0},{0,2,0,4,10,2,0},{0,2,0,4,10,2,0},{0,2,0,5,10,2,0},{0,2,0,5,10,2,0},{0,2,0,5,10,2,0},{0,2,0,5,10,2,0},
{0,2,0,6,10,2,0},{0,2,0,6,10,2,0},{0,2,0,6,10,2,0},{0,2,0,6,10,2,0},{0,2,0,7,10,2,0},{0,2,0,7,10,2,0},{0,2,0,7,10,2,0},{0,2,0,7,10,2,0},
{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},
{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},{0,2,0,2,8,2,0},
{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},
{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},{0,2,0,3,8,2,0},
{0,3,0,0,6,1,0},{0,3,0,0,6,1,0},{0,3,0,0,6,1,0},{0,3,0,0,6,1,0},{0,3,0,0,6,1,0},{0,3,0,0,6,1,0},{0,3,0,0,6,1,0},{0,3,0,0,6,1,0},
{0,3,-2,1,11,2,0},{0,3,0,0,6,1,0},{0,3,2,1,11,2,0},{0,3,0,0,6,1,0},{0,3,-3,1,11,2,0},{0,3,0,0,6,1,0},{0,3,3,1,11,2,0},{0,3,0,0,6,1,0},
{0,3,-1,1,9,2,0},{0,3,-1,1,9,2,0},{0,3,-1,1,9,2,0},{0,3,-1,1,9,2,0},{0,3,0,0,6,1,0},{0,3,0,0,6,1,0},{0,3,-1,2,11,2,0},{0,3,-1,2,11,2,0},
{0,3,1,1,9,2,0},{0,3,1,1,9,2,0},{0,3,1,1,9,2,0},{0,3,1,1,9,2,0},{0,3,0,0,6,1,0},{0,3,0,0,6,1,0},{0,3,1,2,11,2,0},{0,3,1,2,11,2,0},
{0,3,0,0,6,1,0},{0,3,0,0,6,1,0},{0,3,0,0,6,1,0},{0,3,0,0,6,1,0},{0,3,0,4,12,2,0},{0,3,0,5,12,2,0},{0,3,0,6,12,2,0},{0,3,0,7,12,2,0},
{0,3,0,2,10,2,0},{0,3,0,2,10,2,0},{0,3,0,2,10,2,0},{0,3,0,2,10,2,0},{0,3,0,3,10,2,0},{0,3,0,3,10,2,0},{0,3,0,3,10,2,0},{0,3,0,3,10,2,0},
{0,4,0,0,8,1,0},{0,4,0,0,8,1,0},{0,4,0,0,8,1,0},{0,4,0,0,8,1,0},{0,4,-1,1,11,2,0},{0,4,0,0,8,1,0},{0,4,1,1,11,2,0},{0,4,0,0,8,1,0},
{0,4,0,0,8,1,0},{0,4,0,0,8,1,0},{0,4,0,2,12,2,0},{0,4,0,3,12,2,0},{0,5,0,0,10,1,0},{0,5,0,0,10,1,0},{0,5,0,0,10,1,0},{0,6,0,0,12,1,0},
};

//Two-symbol AC decode step. One 12-bit lookup decodes the next symbol exactly as GolombLookupLut does and, when the
//following symbol also fits in the same 12 bits (and its single-symbol decode does not depend on any unseen bit),
//that one too, so the parse and the written coefficients/flags are identical to two VMX_PAIR_AC_STEP calls.
//Callers only use it while P < n - 64: a first symbol advances P by at most 63, so the second one still starts
//inside the plane, exactly where a second single step would have started.
//When there is no second symbol, value2/zeros2 are 0, so it writes a 0 to the not yet decoded position P (harmless)
//and leaves P unchanged.
#define VMX_PAIR_AC_STEP2(D, P, C, F) { \
	buffer_t p0 = P; \
	GolombLookup2 l = GolombLookup2Lut[(D.TempRead >> (D.BitsLeft - 12)) & 0xFFF]; \
	if (l.count) \
	{ \
		F[p0 >> 6] = 1; \
		D.BitsLeft -= l.length; \
		C[p0] = l.value1; \
		buffer_t p1 = p0 + (buffer_t)l.zeros1; \
		C[p1] = l.value2; \
		F[((l.count & 2) ? p1 : p0) >> 6] = 1; \
		P = p1 + (buffer_t)l.zeros2; \
		RELOADBITS(D); \
	} \
	else { \
		VMX_PAIR_AC_STEP(D, P, C, F); \
	} \
}

//AVX-512 F/BW/VL/DQ with OS support for the ZMM state: the four-block IDCT is used only where the CPU has it.
static bool VMX_DetectAVX512()
{
#if defined(__GNUC__) || defined(__clang__)
	return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq");
#else
	return false;
#endif
}

struct VMX_PairScratch
{
	short* Coef[2] = { nullptr, nullptr };
	BYTE* Flags[2] = { nullptr, nullptr };
	int Blocks = 0;
	~VMX_PairScratch() { for (int i = 0; i < 2; i++) { if (Coef[i]) _mm_free(Coef[i]); if (Flags[i]) _mm_free(Flags[i]); } }
	void Ensure(int blocks)
	{
		if (blocks <= Blocks) return;
		for (int i = 0; i < 2; i++)
		{
			if (Coef[i]) _mm_free(Coef[i]);
			if (Flags[i]) _mm_free(Flags[i]);
			Coef[i] = (short*)_mm_malloc((size_t)blocks * 64 * sizeof(short), 64);
			Flags[i] = (BYTE*)_mm_malloc((size_t)blocks + 64, 64);
			//Zero once at allocation: the tail clears every block it touches, so the
			//buffers stay zero between calls without a per-call memset.
			memset(Coef[i], 0, (size_t)blocks * 64 * sizeof(short));
			memset(Flags[i], 0, (size_t)blocks + 64);
		}
		Blocks = blocks;
	}
};

static inline void VMX_ClearCoefBlock256(short* block)
{
	const __m256i zero = _mm256_setzero_si256();
	_mm256_storeu_si256((__m256i*)(block + 0), zero);
	_mm256_storeu_si256((__m256i*)(block + 16), zero);
	_mm256_storeu_si256((__m256i*)(block + 32), zero);
	_mm256_storeu_si256((__m256i*)(block + 48), zero);
}

template<bool USE512>
static void VMX_DecodePlaneTail256T(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s, VMX_SLICE_DATA dataAC, buffer_t termsToDecode, short* coef, BYTE* flags)
{
	buffer_t b = 0;
	buffer_t bc = 0;
	buffer_t val = 0;
	VMX_PLANE plane = *pPlane;
	int height = VMX_SLICE_HEIGHT;
	int shift = 0;
	if (plane.Index == 0 || plane.Index == 3) shift = 128;
	char* pDst = (char*)(plane.Data + s->Offset[plane.Index]);
	int stride = plane.Stride;
	int dcPred = 0;
	int dcshift = instance->DCShift;
	VMX_SLICE_DATA dataDC = s->DC;
	unsigned short* matrix256 = instance->DecodeMatrix256;
	unsigned short* matrix128 = instance->DecodeMatrix;
	short* blk = coef;
	BYTE* f = flags;
	for (int y = 0; y < height; y += 8)
	{
		for (int x = 0; x < stride; x += 16)
		{
			//Two adjacent pairs that both need the full IDCT: one AVX-512 IDCT for all four blocks.
			//DC symbols are still read in block order, so the parse and the output are unchanged.
#if defined(__GNUC__) || defined(__clang__)
			if (USE512 && x + 16 < stride && (f[0] & f[1] & f[2] & f[3]))
			{
				for (int z = 0; z < 4; z++)
				{
					short* cb = blk + z * 64;
					GETBIT(dataDC, b);
					if (b)
					{
						GETBIT(dataDC, b);
					}
					else {
						GETZEROS(dataDC, bc);
						bc += 2;
						GETBITS(dataDC, bc, val);
						cb[0] = GetIntFrom2MagSign((val - 1));
						cb[0] = static_cast<short>(static_cast<int>(cb[0]) * (1 << dcshift));
					}
					cb[0] += dcPred;
					dcPred = cb[0];
				}
				VMX_ZIG_INVQUANTIZE_IDCT_8X8_512(blk, matrix256, (BYTE*)pDst, stride, shift);
				//All four flags are set, so all four blocks are cleared (see the lazy clear below).
				const __m256i zero4 = _mm256_setzero_si256();
				for (int k = 0; k < 16; k++) _mm256_store_si256((__m256i*)(blk + k * 16), zero4);
				f[0] = 0;
				f[1] = 0;
				f[2] = 0;
				f[3] = 0;
				pDst += 32;
				blk += 256;
				f += 4;
				x += 16;
				continue;
			}
#endif
			short* TempBlockA = blk;
			short* TempBlockB = blk + 64;
			short* CurrentBlock = TempBlockA;
			for (int z = 0; z < 2; z++)
			{
				GETBIT(dataDC, b);
				if (b)
				{
					GETBIT(dataDC, b);
				}
				else {
					GETZEROS(dataDC, bc);
					bc += 2;
					GETBITS(dataDC, bc, val);
					CurrentBlock[0] = GetIntFrom2MagSign((val - 1));
					CurrentBlock[0] = static_cast<short>(static_cast<int>(CurrentBlock[0]) * (1 << dcshift));
				}
				CurrentBlock[0] += dcPred;
				dcPred = CurrentBlock[0];
				CurrentBlock = TempBlockB;
			}
			if (f[0] == 0 && f[1] == 0)
			{
				VMX_BROADCAST_DC_PAIR_8X8(TempBlockA[0], TempBlockB[0], (BYTE*)pDst, stride, shift);
				TempBlockA[0] = 0;
				TempBlockB[0] = 0;
			}
			else if (f[0] == 0)
			{
				_mm256_zeroupper();
				VMX_BROADCAST_DC_8X8_INL(TempBlockA[0], (BYTE*)pDst, stride, shift);
				VMX_ZIG_INVQUANTIZE_IDCT_8X8_128(TempBlockB, matrix128, (BYTE*)pDst + 8, stride, shift);
				TempBlockA[0] = 0;
				VMX_ClearCoefBlock256(TempBlockB);
			}
			else if (f[1] == 0)
			{
				_mm256_zeroupper();
				VMX_ZIG_INVQUANTIZE_IDCT_8X8_128(TempBlockA, matrix128, (BYTE*)pDst, stride, shift);
				VMX_BROADCAST_DC_8X8_INL(TempBlockB[0], (BYTE*)pDst + 8, stride, shift);
				VMX_ClearCoefBlock256(TempBlockA);
				TempBlockB[0] = 0;
			}
			else {
				VMX_ZIG_INVQUANTIZE_IDCT_8X8_256(TempBlockA, TempBlockB, matrix256, (BYTE*)pDst, stride, shift);
				VMX_ClearCoefBlock256(TempBlockA);
				VMX_ClearCoefBlock256(TempBlockB);
			}
			f[0] = 0;
			f[1] = 0;
			pDst += 16;
			blk += 128;
			f += 2;
		}
		pDst += (7 * stride);
	}
	REWINDOVERREAD(dataAC);
	FLUSHREMAININGREADBITS(dataDC);
	FLUSHREMAININGREADBITS(dataAC);
	s->AC = dataAC;
	s->DC = dataDC;
}

//On an AVX-512 host, only pay for the per-pair four-block check when most blocks in the
//slice have AC coefficients (dense content); smooth/flat content keeps the plain AVX2 loop.
static inline bool VMX_TailDenseBlocks(const BYTE* flags, int blocks)
{
	const int need = (blocks * 3) / 4;
	const __m256i zero = _mm256_setzero_si256();
	int count = 0;
	int i = 0;
	for (; i + 32 <= blocks; i += 32)
	{
		const __m256i v = _mm256_loadu_si256((const __m256i*)(flags + i));
		const __m256i nz = _mm256_xor_si256(_mm256_cmpeq_epi8(v, zero), _mm256_set1_epi8(-1));
#if defined(_MSC_VER)
		count += (int)__popcnt((unsigned)_mm256_movemask_epi8(nz));
#else
		count += __builtin_popcount((unsigned)_mm256_movemask_epi8(nz));
#endif
		if (count > need) return true;
	}
	for (; i < blocks; i++)
	{
		if (flags[i] && ++count > need) return true;
	}
	return false;
}

static inline bool VMX_TailDense8(const BYTE* flags, int stride)
{
	return VMX_TailDenseBlocks(flags, (stride >> 3) * (VMX_SLICE_HEIGHT >> 3));
}

static inline bool VMX_TailDense16(const BYTE* flags, int stride)
{
	return VMX_TailDenseBlocks(flags, (stride >> 4) * (VMX_SLICE_HEIGHT >> 3));
}

static void VMX_DecodePlaneTail256(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s, VMX_SLICE_DATA dataAC, buffer_t termsToDecode, short* coef, BYTE* flags)
{
	static const bool has512 = VMX_DetectAVX512();
	if (has512 && VMX_TailDense8(flags, pPlane->Stride))
	{
		VMX_DecodePlaneTail256T<true>(instance, pPlane, s, dataAC, termsToDecode, coef, flags);
		return;
	}
	VMX_DecodePlaneTail256T<false>(instance, pPlane, s, dataAC, termsToDecode, coef, flags);
}

void VMX_DecodePlanePairInternal256(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* sA, VMX_SLICE_SET* sB)
{
	static thread_local VMX_PairScratch scratch;
	int stride = pPlane->Stride;
	int blocks = (stride >> 3) * (VMX_SLICE_HEIGHT >> 3);
	scratch.Ensure(blocks);
	short* cA = scratch.Coef[0];
	short* cB = scratch.Coef[1];
	BYTE* fA = scratch.Flags[0];
	BYTE* fB = scratch.Flags[1];

	VMX_SLICE_DATA dA = sA->AC;
	VMX_SLICE_DATA dB = sB->AC;
	buffer_t n = (buffer_t)blocks * 64;
	buffer_t pA = 0;
	buffer_t pB = 0;
	const buffer_t n2 = (n > 64) ? n - 64 : 0;
	while (pA < n2 && pB < n2)
	{
		VMX_PAIR_AC_STEP2(dA, pA, cA, fA);
		VMX_PAIR_AC_STEP2(dB, pB, cB, fB);
	}
	while (pA < n && pB < n)
	{
		VMX_PAIR_AC_STEP(dA, pA, cA, fA);
		VMX_PAIR_AC_STEP(dB, pB, cB, fB);
	}
	while (pA < n2) VMX_PAIR_AC_STEP2(dA, pA, cA, fA);
	while (pB < n2) VMX_PAIR_AC_STEP2(dB, pB, cB, fB);
	while (pA < n) VMX_PAIR_AC_STEP(dA, pA, cA, fA);
	while (pB < n) VMX_PAIR_AC_STEP(dB, pB, cB, fB);

	VMX_DecodePlaneTail256(instance, pPlane, sA, dA, pA - n, cA, fA);
	VMX_DecodePlaneTail256(instance, pPlane, sB, dB, pB - n, cB, fB);
}
template<bool USE512>
static void VMX_DecodePlaneTail256_16T(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s, VMX_SLICE_DATA dataAC, buffer_t termsToDecode, short* coef, BYTE* flags)
{
	buffer_t b = 0;
	buffer_t bc = 0;
	buffer_t val = 0;
	VMX_PLANE plane = *pPlane;
	int height = VMX_SLICE_HEIGHT;
	int shift = 0;
	if (plane.Index == 0 || plane.Index == 3) shift = 512;
	char* pDst = (char*)(plane.Data + s->Offset16[plane.Index]);
	int stride = plane.Stride * 2;
	int dcPred = 0;
	int dcshift = instance->DCShift;
	VMX_SLICE_DATA dataDC = s->DC;
	unsigned short* matrix256 = instance->DecodeMatrix256;
	unsigned short* matrix128 = instance->DecodeMatrix;
	short* blk = coef;
	BYTE* f = flags;
	for (int y = 0; y < height; y += 8)
	{
		for (int x = 0; x < stride; x += 32)
		{
#if defined(__GNUC__) || defined(__clang__)
			if (USE512 && x + 32 < stride && (f[0] & f[1] & f[2] & f[3]))
			{
				for (int z = 0; z < 4; z++)
				{
					short* cb = blk + z * 64;
					GETBIT(dataDC, b);
					if (b)
					{
						GETBIT(dataDC, b);
					}
					else {
						GETZEROS(dataDC, bc);
						bc += 2;
						GETBITS(dataDC, bc, val);
						cb[0] = GetIntFrom2MagSign((val - 1));
						cb[0] = static_cast<short>(static_cast<int>(cb[0]) * (1 << dcshift));
					}
					cb[0] += dcPred;
					dcPred = cb[0];
				}
				VMX_ZIG_INVQUANTIZE_IDCT_8X8_512_16(blk, matrix256, (BYTE*)pDst, stride, shift);
				const __m256i zero4 = _mm256_setzero_si256();
				for (int k = 0; k < 16; k++) _mm256_store_si256((__m256i*)(blk + k * 16), zero4);
				f[0] = 0;
				f[1] = 0;
				f[2] = 0;
				f[3] = 0;
				pDst += 64;
				blk += 256;
				f += 4;
				x += 32;
				continue;
			}
#endif
			short* TempBlockA = blk;
			short* TempBlockB = blk + 64;
			short* CurrentBlock = TempBlockA;
			for (int z = 0; z < 2; z++)
			{
				GETBIT(dataDC, b);
				if (b)
				{
					GETBIT(dataDC, b);
				}
				else {
					GETZEROS(dataDC, bc);
					bc += 2;
					GETBITS(dataDC, bc, val);
					CurrentBlock[0] = GetIntFrom2MagSign((val - 1));
					CurrentBlock[0] = static_cast<short>(static_cast<int>(CurrentBlock[0]) * (1 << dcshift));
				}
				CurrentBlock[0] += dcPred;
				dcPred = CurrentBlock[0];
				CurrentBlock = TempBlockB;
			}
			if (f[0] == 0 && f[1] == 0)
			{
				VMX_BROADCAST_DC_PAIR_8X8_16(TempBlockA[0], TempBlockB[0], (BYTE*)pDst, stride, shift);
				TempBlockA[0] = 0;
				TempBlockB[0] = 0;
			}
			else if (f[0] == 0)
			{
				_mm256_zeroupper();
				VMX_BROADCAST_DC_8X8_128_16(TempBlockA[0], (BYTE*)pDst, stride, shift);
				VMX_ZIG_INVQUANTIZE_IDCT_8X8_128_16(TempBlockB, matrix128, (BYTE*)pDst + 16, stride, shift);
				TempBlockA[0] = 0;
				VMX_ClearCoefBlock256(TempBlockB);
			}
			else if (f[1] == 0)
			{
				_mm256_zeroupper();
				VMX_ZIG_INVQUANTIZE_IDCT_8X8_128_16(TempBlockA, matrix128, (BYTE*)pDst, stride, shift);
				VMX_BROADCAST_DC_8X8_128_16(TempBlockB[0], (BYTE*)pDst + 16, stride, shift);
				VMX_ClearCoefBlock256(TempBlockA);
				TempBlockB[0] = 0;
			}
			else {
				VMX_ZIG_INVQUANTIZE_IDCT_8X8_256_16(TempBlockA, TempBlockB, matrix256, (BYTE*)pDst, stride, shift);
				VMX_ClearCoefBlock256(TempBlockA);
				VMX_ClearCoefBlock256(TempBlockB);
			}
			f[0] = 0;
			f[1] = 0;
			pDst += 32;
			blk += 128;
			f += 2;
		}
		pDst += (7 * stride);
	}
	REWINDOVERREAD(dataAC);
	FLUSHREMAININGREADBITS(dataDC);
	FLUSHREMAININGREADBITS(dataAC);
	s->AC = dataAC;
	s->DC = dataDC;
}

static void VMX_DecodePlaneTail256_16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s, VMX_SLICE_DATA dataAC, buffer_t termsToDecode, short* coef, BYTE* flags)
{
	static const bool has512 = VMX_DetectAVX512();
	if (has512 && VMX_TailDense16(flags, pPlane->Stride * 2))
	{
		VMX_DecodePlaneTail256_16T<true>(instance, pPlane, s, dataAC, termsToDecode, coef, flags);
		return;
	}
	VMX_DecodePlaneTail256_16T<false>(instance, pPlane, s, dataAC, termsToDecode, coef, flags);
}

void VMX_DecodePlanePairInternal256_16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* sA, VMX_SLICE_SET* sB)
{
	static thread_local VMX_PairScratch scratch;
	int stride = pPlane->Stride * 2;
	int blocks = (stride >> 4) * (VMX_SLICE_HEIGHT >> 3);
	scratch.Ensure(blocks);
	short* cA = scratch.Coef[0];
	short* cB = scratch.Coef[1];
	BYTE* fA = scratch.Flags[0];
	BYTE* fB = scratch.Flags[1];

	VMX_SLICE_DATA dA = sA->AC;
	VMX_SLICE_DATA dB = sB->AC;
	buffer_t n = (buffer_t)blocks * 64;
	buffer_t pA = 0;
	buffer_t pB = 0;
	const buffer_t n2 = (n > 64) ? n - 64 : 0;
	while (pA < n2 && pB < n2)
	{
		VMX_PAIR_AC_STEP2(dA, pA, cA, fA);
		VMX_PAIR_AC_STEP2(dB, pB, cB, fB);
	}
	while (pA < n && pB < n)
	{
		VMX_PAIR_AC_STEP(dA, pA, cA, fA);
		VMX_PAIR_AC_STEP(dB, pB, cB, fB);
	}
	while (pA < n2) VMX_PAIR_AC_STEP2(dA, pA, cA, fA);
	while (pB < n2) VMX_PAIR_AC_STEP2(dB, pB, cB, fB);
	while (pA < n) VMX_PAIR_AC_STEP(dA, pA, cA, fA);
	while (pB < n) VMX_PAIR_AC_STEP(dB, pB, cB, fB);

	VMX_DecodePlaneTail256_16(instance, pPlane, sA, dA, pA - n, cA, fA);
	VMX_DecodePlaneTail256_16(instance, pPlane, sB, dB, pB - n, cB, fB);
}

static void VMX_DecodePlaneSingle256(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	static thread_local VMX_PairScratch scratch;
	int stride = pPlane->Stride;
	int blocks = (stride >> 3) * (VMX_SLICE_HEIGHT >> 3);
	scratch.Ensure(blocks);
	short* c = scratch.Coef[0];
	BYTE* f = scratch.Flags[0];

	VMX_SLICE_DATA d = s->AC;
	buffer_t n = (buffer_t)blocks * 64;
	buffer_t p = 0;
	const buffer_t n2 = (n > 64) ? n - 64 : 0;
	while (p < n2) VMX_PAIR_AC_STEP2(d, p, c, f);
	while (p < n) VMX_PAIR_AC_STEP(d, p, c, f);

	VMX_DecodePlaneTail256(instance, pPlane, s, d, p - n, c, f);
}

static void VMX_DecodePlaneSingle256_16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	static thread_local VMX_PairScratch scratch;
	int stride = pPlane->Stride * 2;
	int blocks = (stride >> 4) * (VMX_SLICE_HEIGHT >> 3);
	scratch.Ensure(blocks);
	short* c = scratch.Coef[0];
	BYTE* f = scratch.Flags[0];

	VMX_SLICE_DATA d = s->AC;
	buffer_t n = (buffer_t)blocks * 64;
	buffer_t p = 0;
	const buffer_t n2 = (n > 64) ? n - 64 : 0;
	while (p < n2) VMX_PAIR_AC_STEP2(d, p, c, f);
	while (p < n) VMX_PAIR_AC_STEP(d, p, c, f);

	VMX_DecodePlaneTail256_16(instance, pPlane, s, d, p - n, c, f);
}

void VMX_DecodePlaneInternal256_16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	VMX_DecodePlaneSingle256_16(instance, pPlane, s);
}


//===========================================================================
// AVX2 colour conversion (planar 4:2:2:4 <-> BGRA).
// Bit-exact with the 128-bit VMX_BGRAToYUV4224 / VMX_YUV4224ToBGRA versions.
// Only used when instance->avx2 is set, which already guarantees width % 32 == 0.
//===========================================================================

// Per-pixel 16-bit Y in natural order for 16 pixels held in two 8-pixel vectors.
static inline __m256i VMX_RGBToY16_256(__m256i m0, __m256i m1, __m256i cY)
{
	const __m256i signBit = _mm256_set1_epi8(-128);
	m0 = _mm256_maddubs_epi16(cY, _mm256_xor_si256(m0, signBit));
	m1 = _mm256_maddubs_epi16(cY, _mm256_xor_si256(m1, signBit));
	__m256i y = _mm256_hadd_epi16(m0, m1); //px 0-3,8-11 | 4-7,12-15
	//32384 includes 8-bit rounding, the Y offset, and the 128*220 centering correction.
	y = _mm256_add_epi16(y, _mm256_set1_epi16(32384));
	y = _mm256_srli_epi16(y, 8);
	return _mm256_permute4x64_epi64(y, _MM_SHUFFLE(3, 1, 2, 0)); //px 0-15
}

// Per-pixel 16-bit U or V (without +128 offset) in natural order for 16 pixels.
static inline __m256i VMX_RGBToUV16_256(__m256i m0, __m256i m1, __m256i c)
{
	m0 = _mm256_maddubs_epi16(m0, c);
	m1 = _mm256_maddubs_epi16(m1, c);
	__m256i u = _mm256_hadd_epi16(m0, m1);
	u = _mm256_add_epi16(u, _mm256_set1_epi16(128));
	u = _mm256_srai_epi16(u, 8);
	return _mm256_permute4x64_epi64(u, _MM_SHUFFLE(3, 1, 2, 0));
}

void VMX_BGRAToYUV4224_256(BYTE* pSrc, int srcStride, BYTE* pDstY, int iStrideY, BYTE* pDstU, int iStrideU, BYTE* pDstV, int iStrideV, BYTE* pDstA, int iStrideA, VMX_SIZE sz, const ByteBGRXVec* colorTables)
{
	const __m256i cY = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)&colorTables[0]));
	const __m256i cU = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)&colorTables[1]));
	const __m256i cV = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)&colorTables[2]));
	const __m256i dwordOrder = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
	const __m256i off128 = _mm256_set1_epi16(128);
	// Gathers the alpha byte of each of the 4 pixels in a lane into dword slot k of that lane.
	const __m256i aShuf0 = _mm256_setr_epi8(3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
	const __m256i aShuf1 = _mm256_setr_epi8(-1, -1, -1, -1, 3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1, -1);
	const __m256i aShuf2 = _mm256_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 3, 7, 11, 15, -1, -1, -1, -1);
	const __m256i aShuf3 = _mm256_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 3, 7, 11, 15);

	const int width = sz.width;
	for (int y = 0; y < sz.height; y++)
	{
		const BYTE* s = pSrc;
		BYTE* pY = pDstY;
		BYTE* pU = pDstU;
		BYTE* pV = pDstV;
		BYTE* pA = pDstA;
		for (int x = 0; x < width; x += 32)
		{
			__m256i m0 = _mm256_loadu_si256((const __m256i*)(s + 0));
			__m256i m1 = _mm256_loadu_si256((const __m256i*)(s + 32));
			__m256i m2 = _mm256_loadu_si256((const __m256i*)(s + 64));
			__m256i m3 = _mm256_loadu_si256((const __m256i*)(s + 96));
			s += 128;

			__m256i y01 = VMX_RGBToY16_256(m0, m1, cY);
			__m256i y23 = VMX_RGBToY16_256(m2, m3, cY);
			__m256i yb = _mm256_packus_epi16(y01, y23); //px 0-7,16-23 | 8-15,24-31
			yb = _mm256_permute4x64_epi64(yb, _MM_SHUFFLE(3, 1, 2, 0));
			_mm256_storeu_si256((__m256i*)pY, yb);

			__m256i u01 = VMX_RGBToUV16_256(m0, m1, cU);
			__m256i u23 = VMX_RGBToUV16_256(m2, m3, cU);
			__m256i v01 = VMX_RGBToUV16_256(m0, m1, cV);
			__m256i v23 = VMX_RGBToUV16_256(m2, m3, cV);
			__m256i u = _mm256_hadd_epi16(u01, u23); //c 0-3,8-11 | 4-7,12-15
			__m256i v = _mm256_hadd_epi16(v01, v23);
			u = _mm256_add_epi16(_mm256_srai_epi16(u, 1), off128);
			v = _mm256_add_epi16(_mm256_srai_epi16(v, 1), off128);
			__m256i uv = _mm256_packus_epi16(u, v);
			uv = _mm256_permutevar8x32_epi32(uv, dwordOrder); //U c0-15 | V c0-15
			_mm_storeu_si128((__m128i*)pU, _mm256_castsi256_si128(uv));
			_mm_storeu_si128((__m128i*)pV, _mm256_extracti128_si256(uv, 1));

			if (pA)
			{
				__m256i a = _mm256_or_si256(
					_mm256_or_si256(_mm256_shuffle_epi8(m0, aShuf0), _mm256_shuffle_epi8(m1, aShuf1)),
					_mm256_or_si256(_mm256_shuffle_epi8(m2, aShuf2), _mm256_shuffle_epi8(m3, aShuf3)));
				a = _mm256_permutevar8x32_epi32(a, dwordOrder);
				_mm256_storeu_si256((__m256i*)pA, a);
				pA += 32;
			}
			pY += 32;
			pU += 16;
			pV += 16;
		}
		pSrc += srcStride;
		pDstY += iStrideY;
		pDstU += iStrideU;
		pDstV += iStrideV;
		if (pDstA) pDstA += iStrideA;
	}
}

// 16 pixels -> BGRA, same arithmetic as the 128-bit path.
static inline void VMX_YUV16ToBGRA_256(__m256i y, __m256i u, __m256i v, __m256i a, const short* colorTable, BYTE* d)
{
	const __m256i rounding = _mm256_set1_epi16(8);
	y = _mm256_slli_epi16(y, 6);
	y = _mm256_mulhi_epi16(y, _mm256_set1_epi16(colorTable[0]));

	v = _mm256_slli_epi16(v, 6);
	__m256i r = _mm256_mulhi_epi16(v, _mm256_set1_epi16(colorTable[1]));
	r = _mm256_adds_epi16(r, y);

	__m256i b = _mm256_slli_epi16(u, 7);
	b = _mm256_mulhi_epi16(b, _mm256_set1_epi16(colorTable[4]));
	b = _mm256_adds_epi16(b, y);

	u = _mm256_slli_epi16(u, 6);
	__m256i g = _mm256_mulhi_epi16(u, _mm256_set1_epi16(colorTable[2]));
	__m256i tmp = _mm256_mulhi_epi16(v, _mm256_set1_epi16(colorTable[3]));
	g = _mm256_subs_epi16(y, g);
	g = _mm256_subs_epi16(g, tmp);

	r = _mm256_srai_epi16(_mm256_adds_epi16(r, rounding), 4);
	g = _mm256_srai_epi16(_mm256_adds_epi16(g, rounding), 4);
	b = _mm256_srai_epi16(_mm256_adds_epi16(b, rounding), 4);

	__m256i bg = _mm256_packus_epi16(_mm256_unpacklo_epi16(b, g), _mm256_unpackhi_epi16(b, g));
	__m256i ra = _mm256_packus_epi16(_mm256_unpacklo_epi16(r, a), _mm256_unpackhi_epi16(r, a));
	__m256i lo = _mm256_unpacklo_epi16(bg, ra); //px 0-3 | 8-11
	__m256i hi = _mm256_unpackhi_epi16(bg, ra); //px 4-7 | 12-15
	_mm256_storeu_si256((__m256i*)d, _mm256_permute2x128_si256(lo, hi, 0x20));
	_mm256_storeu_si256((__m256i*)(d + 32), _mm256_permute2x128_si256(lo, hi, 0x31));
}

void VMX_YUV4224ToBGRA_256(BYTE* pSrcY, int iStrideY, BYTE* pSrcU, int iStrideU, BYTE* pSrcV, int iStrideV, BYTE* pSrcA, int iStrideA, BYTE* pDst, int dstStride, VMX_SIZE sz, const short* colorTable)
{
	const __m128i sixteen = _mm_set1_epi8(16);
	const __m256i off128 = _mm256_set1_epi16(128);
	for (int y = 0; y < sz.height; y++)
	{
		const BYTE* pY = pSrcY;
		const BYTE* pU = pSrcU;
		const BYTE* pV = pSrcV;
		const BYTE* pA = pSrcA;
		BYTE* d = pDst;
		for (int x = 0; x < sz.width; x += 16)
		{
			__m128i yLine = _mm_subs_epu8(_mm_loadu_si128((const __m128i*)pY), sixteen);
			__m128i u8 = _mm_loadl_epi64((const __m128i*)pU);
			__m128i v8 = _mm_loadl_epi64((const __m128i*)pV);
			__m256i yy = _mm256_cvtepu8_epi16(yLine);
			__m256i uu = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_unpacklo_epi8(u8, u8)), off128);
			__m256i vv = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_unpacklo_epi8(v8, v8)), off128);
			__m256i aa = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)pA));
			VMX_YUV16ToBGRA_256(yy, uu, vv, aa, colorTable, d);
			pY += 16; pU += 8; pV += 8; pA += 16; d += 64;
		}
		pSrcY += iStrideY;
		pSrcU += iStrideU;
		pSrcV += iStrideV;
		pSrcA += iStrideA;
		pDst += dstStride;
	}
}

void VMX_YUV4224ToBGRX_256(BYTE* pSrcY, int iStrideY, BYTE* pSrcU, int iStrideU, BYTE* pSrcV, int iStrideV, BYTE* pDst, int dstStride, VMX_SIZE sz, const short* colorTable)
{
	const __m128i sixteen = _mm_set1_epi8(16);
	const __m256i off128 = _mm256_set1_epi16(128);
	const __m256i aa = _mm256_set1_epi16(255);
	for (int y = 0; y < sz.height; y++)
	{
		const BYTE* pY = pSrcY;
		const BYTE* pU = pSrcU;
		const BYTE* pV = pSrcV;
		BYTE* d = pDst;
		for (int x = 0; x < sz.width; x += 16)
		{
			__m128i yLine = _mm_subs_epu8(_mm_loadu_si128((const __m128i*)pY), sixteen);
			__m128i u8 = _mm_loadl_epi64((const __m128i*)pU);
			__m128i v8 = _mm_loadl_epi64((const __m128i*)pV);
			__m256i yy = _mm256_cvtepu8_epi16(yLine);
			__m256i uu = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_unpacklo_epi8(u8, u8)), off128);
			__m256i vv = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_unpacklo_epi8(v8, v8)), off128);
			VMX_YUV16ToBGRA_256(yy, uu, vv, aa, colorTable, d);
			pY += 16; pU += 8; pV += 8; d += 64;
		}
		pSrcY += iStrideY;
		pSrcU += iStrideU;
		pSrcV += iStrideV;
		pDst += dstStride;
	}
}

//===========================================================================
// AVX2 4:2:2 / NV12 / P216 conversion kernels.
// The 256-bit loops handle full blocks and a scalar tail for the remaining
// pixels, so they are safe for every even width (no row/slice overrun).
//===========================================================================

static inline __m256i VMX_Join128_256(__m128i lo, __m128i hi)
{
	return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static inline void VMX_Deinterleave422_256(bool isYUY2, const BYTE* src, int srcStride,
                                           BYTE* ydst, int ystride, BYTE* udst, int ustride,
                                           BYTE* vdst, int vstride, VMX_SIZE size)
{
	const __m256i mask = isYUY2
		? _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 5, 9, 13, 3, 7, 11, 15,
		                   0, 2, 4, 6, 8, 10, 12, 14, 1, 5, 9, 13, 3, 7, 11, 15)
		: _mm256_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, 0, 4, 8, 12, 2, 6, 10, 14,
		                   1, 3, 5, 7, 9, 11, 13, 15, 0, 4, 8, 12, 2, 6, 10, 14);
	const int width = size.width;
	const int fullPixels = width & ~31;

	for (int y = 0; y < size.height; y++)
	{
		const BYTE* rowSrc = src + static_cast<size_t>(y) * srcStride;
		BYTE* pY = ydst + static_cast<size_t>(y) * ystride;
		BYTE* pU = udst + static_cast<size_t>(y) * ustride;
		BYTE* pV = vdst + static_cast<size_t>(y) * vstride;

		for (int x = 0; x < fullPixels; x += 32)
		{
			const BYTE* s = rowSrc + x * 2;
			__m256i s0 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)s), mask);
			__m256i s1 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(s + 32)), mask);
			__m128i a0 = _mm256_castsi256_si128(s0);
			__m128i a1 = _mm256_extracti128_si256(s0, 1);
			__m128i b0 = _mm256_castsi256_si128(s1);
			__m128i b1 = _mm256_extracti128_si256(s1, 1);

			_mm_storeu_si128((__m128i*)(pY + x), _mm_unpacklo_epi64(a0, a1));
			_mm_storeu_si128((__m128i*)(pY + x + 16), _mm_unpacklo_epi64(b0, b1));

			__m128i q0 = _mm_srli_si128(a0, 8);
			__m128i q1 = _mm_srli_si128(a1, 8);
			__m128i q2 = _mm_srli_si128(b0, 8);
			__m128i q3 = _mm_srli_si128(b1, 8);
			__m128i u01 = _mm_unpacklo_epi32(q0, q1);
			__m128i u23 = _mm_unpacklo_epi32(q2, q3);
			_mm_storeu_si128((__m128i*)(pU + (x >> 1)), _mm_unpacklo_epi64(u01, u23));
			_mm_storeu_si128((__m128i*)(pV + (x >> 1)), _mm_unpackhi_epi64(u01, u23));
		}
		for (int x = fullPixels; x + 1 < width; x += 2)
		{
			const BYTE* q = rowSrc + x * 2;
			const int pair = x >> 1;
			if (isYUY2) {
				pY[x] = q[0]; pU[pair] = q[1]; pY[x + 1] = q[2]; pV[pair] = q[3];
			} else {
				pU[pair] = q[0]; pY[x] = q[1]; pV[pair] = q[2]; pY[x + 1] = q[3];
			}
		}
	}
}

void VMX_UYVYToPlanar_256(BYTE* src, int srcStride, BYTE* ydst, int ystride, BYTE* udst, int ustride, BYTE* vdst, int vstride, VMX_SIZE size)
{
	VMX_Deinterleave422_256(false, src, srcStride, ydst, ystride, udst, ustride, vdst, vstride, size);
}

void VMX_YUY2ToPlanar_256(BYTE* src, int srcStride, BYTE* ydst, int ystride, BYTE* udst, int ustride, BYTE* vdst, int vstride, VMX_SIZE size)
{
	VMX_Deinterleave422_256(true, src, srcStride, ydst, ystride, udst, ustride, vdst, vstride, size);
}

static inline void VMX_Interleave422_256(bool isYUY2, const BYTE* ysrc, int ystride,
                                         const BYTE* usrc, int ustride, const BYTE* vsrc, int vstride,
                                         BYTE* dst, int dstStride, VMX_SIZE size)
{
	const int width = size.width;
	const int fullPixels = width & ~31;
	for (int y = 0; y < size.height; y++)
	{
		const BYTE* pY = ysrc + static_cast<size_t>(y) * ystride;
		const BYTE* pU = usrc + static_cast<size_t>(y) * ustride;
		const BYTE* pV = vsrc + static_cast<size_t>(y) * vstride;
		BYTE* d = dst + static_cast<size_t>(y) * dstStride;

		for (int x = 0; x < fullPixels; x += 32)
		{
			__m256i yv = _mm256_loadu_si256((const __m256i*)(pY + x));
			__m128i u = _mm_loadu_si128((const __m128i*)(pU + (x >> 1)));
			__m128i v = _mm_loadu_si128((const __m128i*)(pV + (x >> 1)));
			__m256i uv = VMX_Join128_256(_mm_unpacklo_epi8(u, v), _mm_unpackhi_epi8(u, v));
			__m256i a, b;
			if (isYUY2) {
				a = _mm256_unpacklo_epi8(yv, uv);
				b = _mm256_unpackhi_epi8(yv, uv);
			} else {
				a = _mm256_unpacklo_epi8(uv, yv);
				b = _mm256_unpackhi_epi8(uv, yv);
			}
			__m256i o0 = _mm256_permute2x128_si256(a, b, 0x20);
			__m256i o1 = _mm256_permute2x128_si256(a, b, 0x31);
			BYTE* out = d + x * 2;
			_mm256_storeu_si256((__m256i*)out, o0);
			_mm256_storeu_si256((__m256i*)(out + 32), o1);
		}
		for (int x = fullPixels; x + 1 < width; x += 2)
		{
			const int pair = x >> 1;
			BYTE* q = d + x * 2;
			if (isYUY2) {
				q[0] = pY[x]; q[1] = pU[pair]; q[2] = pY[x + 1]; q[3] = pV[pair];
			} else {
				q[0] = pU[pair]; q[1] = pY[x]; q[2] = pV[pair]; q[3] = pY[x + 1];
			}
		}
	}
}

void VMX_PlanarToUYVY_256(BYTE* ysrc, int ystride, BYTE* usrc, int ustride, BYTE* vsrc, int vstride, BYTE* dst, int dstStride, VMX_SIZE size)
{
	VMX_Interleave422_256(false, ysrc, ystride, usrc, ustride, vsrc, vstride, dst, dstStride, size);
}

void VMX_PlanarToYUY2_256(BYTE* ysrc, int ystride, BYTE* usrc, int ustride, BYTE* vsrc, int vstride, BYTE* dst, int dstStride, VMX_SIZE size)
{
	VMX_Interleave422_256(true, ysrc, ystride, usrc, ustride, vsrc, vstride, dst, dstStride, size);
}

void VMX_NV12ToPlanar_256(BYTE* srcY, int srcStrideY, BYTE* srcUV, int srcStrideUV, BYTE* ydst, int ystride, BYTE* udst, int ustride, BYTE* vdst, int vstride, VMX_SIZE size)
{
	const int width = size.width;
	const int uvHeight = size.height >> 1;
	const int chroma = width >> 1;
	const __m256i mask = _mm256_setr_epi8(
		0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
		0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);

	if (ydst)
		for (int y = 0; y < size.height; ++y)
			memcpy(ydst + static_cast<size_t>(y) * ystride,
			       srcY + static_cast<size_t>(y) * srcStrideY,
			       static_cast<size_t>(width));

	for (int yuv = 0; yuv < uvHeight; ++yuv)
	{
		const BYTE* uv = srcUV + static_cast<size_t>(yuv) * srcStrideUV;
		BYTE* u0 = udst + static_cast<size_t>(yuv * 2) * ustride;
		BYTE* u1 = u0 + ustride;
		BYTE* v0 = vdst + static_cast<size_t>(yuv * 2) * vstride;
		BYTE* v1 = v0 + vstride;
		int c = 0;
		for (; c + 16 <= chroma; c += 16)
		{
			__m256i m = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(uv + c * 2)), mask);
			__m128i lo = _mm256_castsi256_si128(m);
			__m128i hi = _mm256_extracti128_si256(m, 1);
			__m128i u = _mm_unpacklo_epi64(lo, hi);
			__m128i v = _mm_unpackhi_epi64(lo, hi);
			_mm_storeu_si128((__m128i*)(u0 + c), u);
			_mm_storeu_si128((__m128i*)(u1 + c), u);
			_mm_storeu_si128((__m128i*)(v0 + c), v);
			_mm_storeu_si128((__m128i*)(v1 + c), v);
		}
		for (; c < chroma; ++c)
		{
			BYTE ub = uv[c * 2];
			BYTE vb = uv[c * 2 + 1];
			u0[c] = ub; u1[c] = ub;
			v0[c] = vb; v1[c] = vb;
		}
	}
}

static inline unsigned short VMX_LoadU16(const BYTE* p)
{
	unsigned short v;
	memcpy(&v, p, 2);
	return v;
}
static inline void VMX_StoreU16(BYTE* p, unsigned short v)
{
	memcpy(p, &v, 2);
}

void VMX_P216ToPlanar_256(BYTE* srcY, int srcStrideY, BYTE* srcUV, int srcStrideUV, BYTE* ydst, int ystride, BYTE* udst, int ustride, BYTE* vdst, int vstride, VMX_SIZE size)
{
	const int width = size.width;
	const int chroma = width >> 1;
	const __m256i maskU = _mm256_setr_epi8(
		0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
		0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
	const __m256i maskV = _mm256_setr_epi8(
		2, 3, 6, 7, 10, 11, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1,
		2, 3, 6, 7, 10, 11, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1);

	for (int y = 0; y < size.height; y++)
	{
		if (ydst)
			memcpy(ydst + static_cast<size_t>(y) * ystride,
			       srcY + static_cast<size_t>(y) * srcStrideY,
			       static_cast<size_t>(width) * 2);
		const BYTE* uvRow = srcUV + static_cast<size_t>(y) * srcStrideUV;
		BYTE* uRow = udst + static_cast<size_t>(y) * ustride;
		BYTE* vRow = vdst + static_cast<size_t>(y) * vstride;
		int c = 0;
		for (; c + 16 <= chroma; c += 16)
		{
			const BYTE* s = uvRow + static_cast<size_t>(c) * 4;
			__m256i uv0 = _mm256_loadu_si256((const __m256i*)s);
			__m256i uv1 = _mm256_loadu_si256((const __m256i*)(s + 32));
			__m256i u0 = _mm256_shuffle_epi8(uv0, maskU);
			__m256i u1 = _mm256_shuffle_epi8(uv1, maskU);
			__m256i v0 = _mm256_shuffle_epi8(uv0, maskV);
			__m256i v1 = _mm256_shuffle_epi8(uv1, maskV);
			__m256i u0p = _mm256_permute4x64_epi64(u0, 0xD8); // [U0-3,U4-7,0,0]
			__m256i u1p = _mm256_permute4x64_epi64(u1, 0xD8); // [U8-11,U12-15,0,0]
			__m256i v0p = _mm256_permute4x64_epi64(v0, 0xD8);
			__m256i v1p = _mm256_permute4x64_epi64(v1, 0xD8);
			_mm256_storeu_si256((__m256i*)(uRow + static_cast<size_t>(c) * 2),
			                    _mm256_permute2x128_si256(u0p, u1p, 0x20));
			_mm256_storeu_si256((__m256i*)(vRow + static_cast<size_t>(c) * 2),
			                    _mm256_permute2x128_si256(v0p, v1p, 0x20));
		}
		for (; c < chroma; ++c)
		{
			const BYTE* s = uvRow + static_cast<size_t>(c) * 4;
			VMX_StoreU16(uRow + static_cast<size_t>(c) * 2, VMX_LoadU16(s));
			VMX_StoreU16(vRow + static_cast<size_t>(c) * 2, VMX_LoadU16(s + 2));
		}
	}
}

void VMX_PlanarToP216_256(BYTE* ysrc, int ystride, BYTE* usrc, int ustride, BYTE* vsrc, int vstride, BYTE* dstY, int dstStrideY, BYTE* dstUV, int dstStrideUV, VMX_SIZE size)
{
	const int width = size.width;
	const int chroma = width >> 1;
	for (int y = 0; y < size.height; y++)
	{
		if (ysrc)
			memcpy(dstY + static_cast<size_t>(y) * dstStrideY,
			       ysrc + static_cast<size_t>(y) * ystride,
			       static_cast<size_t>(width) * 2);
		const BYTE* pU = usrc + static_cast<size_t>(y) * ustride;
		const BYTE* pV = vsrc + static_cast<size_t>(y) * vstride;
		BYTE* d = dstUV + static_cast<size_t>(y) * dstStrideUV;
		int c = 0;
		for (; c + 16 <= chroma; c += 16)
		{
			__m256i u = _mm256_loadu_si256((const __m256i*)(pU + static_cast<size_t>(c) * 2));
			__m256i v = _mm256_loadu_si256((const __m256i*)(pV + static_cast<size_t>(c) * 2));
			__m256i lo = _mm256_unpacklo_epi16(u, v);
			__m256i hi = _mm256_unpackhi_epi16(u, v);
			__m256i out0 = _mm256_permute2x128_si256(lo, hi, 0x20);
			__m256i out1 = _mm256_permute2x128_si256(lo, hi, 0x31);
			_mm256_storeu_si256((__m256i*)(d + static_cast<size_t>(c) * 4), out0);
			_mm256_storeu_si256((__m256i*)(d + static_cast<size_t>(c) * 4 + 32), out1);
		}
		for (; c < chroma; ++c)
		{
			VMX_StoreU16(d + static_cast<size_t>(c) * 4, VMX_LoadU16(pU + static_cast<size_t>(c) * 2));
			VMX_StoreU16(d + static_cast<size_t>(c) * 4 + 2, VMX_LoadU16(pV + static_cast<size_t>(c) * 2));
		}
	}
}

// Width contract: multiple of 32 pixels (same as the BGRA 256-bit converters).
static inline void VMX_ConvertBGRX32ToUYVY_256(const BYTE* src, BYTE* dst,
                                               const __m256i cY, const __m256i cU, const __m256i cV,
                                               const __m256i off128, const __m256i dwordOrder)
{
	__m256i m0 = _mm256_loadu_si256((const __m256i*)(src + 0));
	__m256i m1 = _mm256_loadu_si256((const __m256i*)(src + 32));
	__m256i m2 = _mm256_loadu_si256((const __m256i*)(src + 64));
	__m256i m3 = _mm256_loadu_si256((const __m256i*)(src + 96));

	__m256i y01 = VMX_RGBToY16_256(m0, m1, cY);
	__m256i y23 = VMX_RGBToY16_256(m2, m3, cY);
	__m256i yb = _mm256_packus_epi16(y01, y23);
	yb = _mm256_permute4x64_epi64(yb, _MM_SHUFFLE(3, 1, 2, 0)); // Y0..Y31

	__m256i u01 = VMX_RGBToUV16_256(m0, m1, cU);
	__m256i u23 = VMX_RGBToUV16_256(m2, m3, cU);
	__m256i v01 = VMX_RGBToUV16_256(m0, m1, cV);
	__m256i v23 = VMX_RGBToUV16_256(m2, m3, cV);
	__m256i u = _mm256_hadd_epi16(u01, u23);
	__m256i v = _mm256_hadd_epi16(v01, v23);
	u = _mm256_add_epi16(_mm256_srai_epi16(u, 1), off128);
	v = _mm256_add_epi16(_mm256_srai_epi16(v, 1), off128);
	__m256i uv = _mm256_packus_epi16(u, v);
	uv = _mm256_permutevar8x32_epi32(uv, dwordOrder); // U0..U15 | V0..V15

	__m128i uvec = _mm256_castsi256_si128(uv);
	__m128i vvec = _mm256_extracti128_si256(uv, 1);
	__m128i uvlo = _mm_unpacklo_epi8(uvec, vvec); // pairs 0..7 (U,V)
	__m128i uvhi = _mm_unpackhi_epi8(uvec, vvec); // pairs 8..15

	__m128i ylo = _mm256_castsi256_si128(yb);     // Y0..Y15
	__m128i yhi = _mm256_extracti128_si256(yb, 1); // Y16..Y31
	const __m128i perm = _mm_setr_epi8(0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15);

	__m128i p0 = _mm_shuffle_epi8(_mm_unpacklo_epi16(uvlo, ylo), perm);
	__m128i p1 = _mm_shuffle_epi8(_mm_unpackhi_epi16(uvlo, ylo), perm);
	_mm256_storeu_si256((__m256i*)(dst + 0), VMX_Join128_256(p0, p1));

	__m128i p2 = _mm_shuffle_epi8(_mm_unpacklo_epi16(uvhi, yhi), perm);
	__m128i p3 = _mm_shuffle_epi8(_mm_unpackhi_epi16(uvhi, yhi), perm);
	_mm256_storeu_si256((__m256i*)(dst + 32), VMX_Join128_256(p2, p3));
}

void VMX_BGRXToUYVYInternal_256(BYTE* pSrc, int srcStride, BYTE* pDst, int iStride, VMX_SIZE sz, const ByteBGRXVec* colorTables)
{
	const __m256i cY = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)&colorTables[0]));
	const __m256i cU = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)&colorTables[1]));
	const __m256i cV = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)&colorTables[2]));
	const __m256i off128 = _mm256_set1_epi16(128);
	const __m256i dwordOrder = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
	for (int y = 0; y < sz.height; y++)
	{
		const BYTE* s = pSrc + static_cast<size_t>(y) * srcStride;
		BYTE* d = pDst + static_cast<size_t>(y) * iStride;
		for (int x = 0; x < sz.width; x += 32)
			VMX_ConvertBGRX32ToUYVY_256(s + x * 4, d + x * 2, cY, cU, cV, off128, dwordOrder);
	}
}

int VMX_BGRXToUYVYConditionalInternal_256(BYTE* pSrc, BYTE* pSrcPrev, int srcStride, BYTE* pDst, int iStride, VMX_SIZE sz, const ByteBGRXVec* colorTables)
{
	const __m256i cY = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)&colorTables[0]));
	const __m256i cU = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)&colorTables[1]));
	const __m256i cV = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)&colorTables[2]));
	const __m256i off128 = _mm256_set1_epi16(128);
	const __m256i dwordOrder = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
	int changed = 0;
	for (int y = 0; y < sz.height; y++)
	{
		const BYTE* s = pSrc + static_cast<size_t>(y) * srcStride;
		const BYTE* sp = pSrcPrev + static_cast<size_t>(y) * srcStride;
		BYTE* d = pDst + static_cast<size_t>(y) * iStride;
		for (int x = 0; x < sz.width; x += 32)
		{
			const BYTE* bp = s + x * 4;
			const BYTE* bpp = sp + x * 4;
			__m256i d0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(bp + 0)), _mm256_loadu_si256((const __m256i*)(bpp + 0)));
			__m256i d1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(bp + 32)), _mm256_loadu_si256((const __m256i*)(bpp + 32)));
			__m256i d2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(bp + 64)), _mm256_loadu_si256((const __m256i*)(bpp + 64)));
			__m256i d3 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(bp + 96)), _mm256_loadu_si256((const __m256i*)(bpp + 96)));
			__m256i any = _mm256_or_si256(_mm256_or_si256(d0, d1), _mm256_or_si256(d2, d3));
			if (_mm256_testz_si256(any, any)) continue;
			VMX_ConvertBGRX32ToUYVY_256(bp, d + x * 2, cY, cU, cV, off128, dwordOrder);
			changed = 1;
		}
	}
	return changed;
}
#endif

#if defined(VMX_AVX2_BMI2_PUSHED)
#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif
#endif
