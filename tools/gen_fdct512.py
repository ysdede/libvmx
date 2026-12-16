#!/usr/bin/env python3
# Generates the AVX-512 four-block forward DCT + quantization kernels (8-bit and 16-bit planar input)
# from the AVX2 two-block versions. Every AVX2 operation works inside 128-bit lanes (one block per lane),
# so widening to 512 bits processes four blocks with the same arithmetic.
# Usage: python3 tools/gen_fdct512.py src/vmxcodec_avx2.cpp src/vmxcodec_avx2_fdct512.inc
import re,sys
src=open(sys.argv[1]).read()

def grab_body(start):
    i=src.index(start)
    ob=src.index('{',i)
    d=0; j=ob
    while True:
        if src[j]=='{': d+=1
        elif src[j]=='}':
            d-=1
            if d==0: break
        j+=1
    return src[ob+1:j]

b8=grab_body('static VMX_ALWAYS_INLINE void VMX_FDCT_8X8_QUANT_ZIG_256T(')
b16=grab_body('static VMX_ALWAYS_INLINE void VMX_FDCT_8X8_QUANT_ZIG_256_16_Inline(')

# strip the template input branch from the 8-bit body, keep from "__m256i vadd"
i=b8.index('\t__m256i vadd =')
rest8=b8[i:]
# for 16-bit keep from "//Shift down by 6 bits"
i=b16.index('\t//Shift down by 6 bits')
rest16=b16[i:]

def conv(t):
    # byte shuffles with repeated 32-entry pattern -> broadcast 16-entry pattern
    def shuf(m):
        vals=[v.strip() for v in m.group(2).split(',')]
        if len(vals)==32 and vals[:16]==vals[16:]:
            return '_mm512_shuffle_epi8(%s, _mm512_broadcast_i32x4(_mm_set_epi8(%s)))'%(m.group(1), ', '.join(vals[16:]))
        if len(vals)==16:
            return '_mm512_shuffle_epi8(%s, _mm512_broadcast_i32x4(_mm_set_epi8(%s)))'%(m.group(1), ', '.join(vals))
        raise SystemExit('unexpected shuffle set_epi8 size %d: %s'%(len(vals),m.group(0)))
    t=re.sub(r'_mm256_shuffle_epi8\(([^,]+), _mm256_set_epi8\(([^)]*)\)\)', shuf, t)
    # blends: imm8 selects 16-bit words per 128-bit lane; replicate to 32 mask bits
    t=re.sub(r'_mm256_blend_epi16\(([^,]+), ([^,]+), ([^)]+)\)',
             lambda m:'_mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(%s)), %s, %s)'%(m.group(3).strip(),m.group(1),m.group(2)), t)
    t=re.sub(r'_mm256_shuffle_epi32\(([^,]+), ([^)]+)\)',
             lambda m:'_mm512_shuffle_epi32(%s, (_MM_PERM_ENUM)(%s))'%(m.group(1), m.group(2).strip()), t)
    t=re.sub(r'_mm256_srli_si256\(', '_mm512_bsrli_epi128(', t)
    t=re.sub(r'_mm256_slli_si256\(', '_mm512_bslli_epi128(', t)
    # constant table loads: matrix rows and ftab entries
    t=re.sub(r'_mm256_load_si256\(\(__m256i\*\) & matrix\[(\d+)\]\)', r'VMX_B4(&matrix[\1])', t)
    t=re.sub(r'\*\(\(__m256i\*\) & (\w+)\[(\d+)\]\)', r'VMX_B4(&\1[\2])', t)
    # vpsignw has no AVX-512 form; preserve its exact semantics
    t=re.sub(r'_mm256_sign_epi16\((\w+), (\w+)\)', r'VMX_SIGN_EPI16_512(\1, \2)', t)
    t=t.replace('or_si256','or_si512')
    t=t.replace('__m256i','__m512i').replace('_mm256_','_mm512_')
    return t

r8=conv(rest8); r16=conv(rest16)
for tag,body in [('8',r8),('16',r16)]:
    left=set(re.findall(r'_mm256\w*|__m256i|_mm512_set_epi8|_mm512_sign_epi16|_mm512_or_si256',body))
    if left: raise SystemExit('leftover 256/vpsign in %s: %s'%(tag,sorted(left)))

hdr=r'''//AVX-512 (F+BW) four-block forward DCT + quantization, generated from the AVX2 two-block kernels.
//Every AVX2 operation works inside 128-bit lanes (one block per lane), so widening to 512 bits
//processes four horizontally adjacent blocks with bit-identical arithmetic.
#if defined(__GNUC__) || defined(__clang__)
VMX_AVX512_FN static inline __attribute__((always_inline)) __m512i VMX_SIGN_EPI16_512(__m512i a, __m512i b)
{
	const __mmask32 neg = (__mmask32)_mm512_movepi16_mask(b);
	const __mmask32 zero = (__mmask32)_mm512_cmpeq_epi16_mask(b, _mm512_setzero_si512());
	const __m512i negated = _mm512_sub_epi16(_mm512_setzero_si512(), a);
	const __m512i r = _mm512_mask_blend_epi16(neg, a, negated);
	return _mm512_maskz_mov_epi16((__mmask32)~zero, r);
}

VMX_AVX512_FN static VMX_ALWAYS_INLINE void VMX_FDCT_8X8_QUANT_ZIG_512_8(const BYTE* src, int stride, unsigned short* matrix, short addVal, __m512i* out0, __m512i* out1, __m512i* out2, __m512i* out3, __m512i* out4, __m512i* out5, __m512i* out6, __m512i* out7)
{
	// Load four horizontally adjacent 8x8 blocks (32 bytes per row) and widen each byte to a word.
	__m256i iin0 = _mm256_loadu_si256((const __m256i*)&src[0]); src += stride;
	__m256i iin1 = _mm256_loadu_si256((const __m256i*)&src[0]); src += stride;
	__m256i iin2 = _mm256_loadu_si256((const __m256i*)&src[0]); src += stride;
	__m256i iin3 = _mm256_loadu_si256((const __m256i*)&src[0]); src += stride;
	__m256i iin4 = _mm256_loadu_si256((const __m256i*)&src[0]); src += stride;
	__m256i iin5 = _mm256_loadu_si256((const __m256i*)&src[0]); src += stride;
	__m256i iin6 = _mm256_loadu_si256((const __m256i*)&src[0]); src += stride;
	__m256i iin7 = _mm256_loadu_si256((const __m256i*)&src[0]);
	__m512i in0 = _mm512_cvtepu8_epi16(iin0);
	__m512i in1 = _mm512_cvtepu8_epi16(iin1);
	__m512i in2 = _mm512_cvtepu8_epi16(iin2);
	__m512i in3 = _mm512_cvtepu8_epi16(iin3);
	__m512i in4 = _mm512_cvtepu8_epi16(iin4);
	__m512i in5 = _mm512_cvtepu8_epi16(iin5);
	__m512i in6 = _mm512_cvtepu8_epi16(iin6);
	__m512i in7 = _mm512_cvtepu8_epi16(iin7);
'''
hdr16=r'''
VMX_AVX512_FN static VMX_ALWAYS_INLINE void VMX_FDCT_8X8_QUANT_ZIG_512_16(const BYTE* src, int stride, unsigned short* matrix, short addVal, __m512i* out0, __m512i* out1, __m512i* out2, __m512i* out3, __m512i* out4, __m512i* out5, __m512i* out6, __m512i* out7)
{
	// Load four horizontally adjacent 8x8 blocks (64 bytes = 32 samples per row).
	__m512i in0 = _mm512_loadu_si512((const void*)&src[0]); src += stride;
	__m512i in1 = _mm512_loadu_si512((const void*)&src[0]); src += stride;
	__m512i in2 = _mm512_loadu_si512((const void*)&src[0]); src += stride;
	__m512i in3 = _mm512_loadu_si512((const void*)&src[0]); src += stride;
	__m512i in4 = _mm512_loadu_si512((const void*)&src[0]); src += stride;
	__m512i in5 = _mm512_loadu_si512((const void*)&src[0]); src += stride;
	__m512i in6 = _mm512_loadu_si512((const void*)&src[0]); src += stride;
	__m512i in7 = _mm512_loadu_si512((const void*)&src[0]);
'''

def quad_wrapper(name, fn):
    L=[]
    L.append('VMX_AVX512_FN static void %s(const BYTE* src, int stride, unsigned short* matrix, short addVal, VMX_COEF4_512* out)' % name)
    L.append('{')
    L.append('\t__m512i q0, q1, q2, q3, q4, q5, q6, q7;')
    L.append('\t%s(src, stride, matrix, addVal, &q0, &q1, &q2, &q3, &q4, &q5, &q6, &q7);' % fn)
    for k in range(8):
        L.append('\tout->lo[%d] = _mm512_castsi512_si256(q%d);' % (k,k))
        L.append('\tout->hi[%d] = _mm512_extracti64x4_epi64(q%d, 1);' % (k,k))
    L.append('}')
    return '\n'.join(L)

struct='struct alignas(32) VMX_COEF4_512\n{\n\t__m256i lo[8];\n\t__m256i hi[8];\n};\n'
out=hdr+r8.rstrip()+'\n}\n'+hdr16+r16.rstrip()+'\n}\n'+struct+quad_wrapper('VMX_FDCT_QUAD_512_8','VMX_FDCT_8X8_QUANT_ZIG_512_8')+'\n'+quad_wrapper('VMX_FDCT_QUAD_512_16','VMX_FDCT_8X8_QUANT_ZIG_512_16')+'\n#endif\n'
open(sys.argv[2],'w').write(out)
