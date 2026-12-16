#!/usr/bin/env python3
# Generates the AVX-512 four-block inverse DCT in src/vmxcodec_avx2.cpp from the AVX2 two-block version.
# Every AVX2 operation in VMX_IDCT256_Tail and VMX_ZIG_INVQUANTIZE_IDCT_8X8_256 works inside 128-bit lanes
# (one block per lane), so widening each one to 512 bits processes four blocks with the same arithmetic.
# Usage: python3 tools/gen_idct512.py src/vmxcodec_avx2.cpp out.inc   (then paste out.inc after VMX_IDCT256_Tail)
import re,sys
src=open(sys.argv[1]).read()
def grab(start):
    i=src.index(start); j=src.index('\n}\n',i)+2
    return src[i:j]
zig=grab('void VMX_ZIG_INVQUANTIZE_IDCT_8X8_256(short* srca, short* srcb, unsigned short* matrix, BYTE* dst, int stride, short addVal) {')
tail=grab('static inline __attribute__((always_inline)) void VMX_IDCT256_Tail(__m256i a0, __m256i a1, __m256i a2, __m256i a3, __m256i a4, __m256i a5, __m256i a6, __m256i a7, unsigned short* matrix, BYTE* dst, int stride, short addVal) {')
def conv(t):
    # loads of 4 block rows
    t=re.sub(r'_mm256_loadu2_m128i\(\(__m128i\*\) & srcb\[(\d+)\], \(__m128i\*\) & srca\[(\d+)\]\)', r'VMX_LOAD4ROWS(src, \1)', t)
    # byte shuffles with a repeated 32-entry pattern -> broadcast 16-entry pattern
    def shuf(m):
        vals=[v.strip() for v in m.group(2).split(',')]
        assert len(vals)==32 and vals[:16]==vals[16:], m.group(0)
        return '_mm512_shuffle_epi8(%s, _mm512_broadcast_i32x4(_mm_set_epi8(%s)))'%(m.group(1), ', '.join(vals[16:]))
    t=re.sub(r'_mm256_shuffle_epi8\((\w+), _mm256_set_epi8\(([^)]*)\)\)', shuf, t)
    t=re.sub(r'_mm256_blend_epi16\((\w+), (\w+), (0x[0-9A-Fa-f]+|\d+)\)', lambda m:'_mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(%s)), %s, %s)'%(m.group(3),m.group(1),m.group(2)), t)
    t=re.sub(r'_mm256_srli_si256\(', '_mm512_bsrli_epi128(', t)
    t=re.sub(r'_mm256_slli_si256\(', '_mm512_bslli_epi128(', t)
    t=re.sub(r'_mm256_testz_si256\((\w+), (\w+)\)', r'(_mm512_test_epi64_mask(\1, \2) == 0)', t)
    t=re.sub(r'_mm256_load_si256\(\(__m256i\*\) & matrix\[(\d+)\]\)', r'VMX_B4(&matrix[\1])', t)
    t=re.sub(r'\*\(\(__m256i\*\) & (\w+)\[(\d+)\]\)', r'VMX_B4(&\1[\2])', t)
    t=re.sub(r'\*\(\(__m256i\*\) (\w+)\)', r'VMX_B4(\1)', t)
    t=re.sub(r'_mm256_loadu_si256\(\(__m256i\*\) (\w+)\)', r'VMX_B4(\1)', t)
    t=re.sub(r'_mm256_load_si256\(\(__m256i\*\) (\w+)\)', r'VMX_B4(\1)', t)
    t=re.sub(r'_mm256_shuffle_epi32\((\w+), (0x[0-9a-fA-F]+|\d+)\)', r'_mm512_shuffle_epi32(\1, (_MM_PERM_ENUM)(\2))', t)
    # 2-row stores
    st=re.compile(r'\t_mm256_storeu_si256\(\(__m256i\*\) \(&itemp\[0\]\), (\w+)\);\n\tmemcpy\(dst, &itemp\[0\], 8\);\n\tmemcpy\(dst \+ 8, &itemp\[16\], 8\);\n\tdst \+= stride;\n\tmemcpy\(dst, &itemp\[8\], 8\);\n\tmemcpy\(dst \+ 8, &itemp\[24\], 8\);\n\tdst \+= stride;\n')
    t,n=st.subn(r'\tVMX_STORE2ROWS_512(\1);\n', t)
    t=t.replace('\tBYTE itemp[32];\n','')
    t=t.replace('__m256i','__m512i').replace('_mm256_','_mm512_').replace('si256','si512')
    return t,n
z,_=conv(zig); tl,n=conv(tail)
assert n==4, n
z=z.replace('void VMX_ZIG_INVQUANTIZE_IDCT_8X8_256(short* srca, short* srcb,','VMX_AVX512_FN void VMX_ZIG_INVQUANTIZE_IDCT_8X8_512(short* src,')
z=z.replace('VMX_IDCT256_Tail<','VMX_IDCT512_Tail<')
tl=tl.replace('static inline __attribute__((always_inline)) void VMX_IDCT256_Tail(','VMX_AVX512_FN static inline __attribute__((always_inline)) void VMX_IDCT512_Tail(')
left=[w for w in set(re.findall(r'_mm256\w*|__m256i|itemp|memcpy|srca|srcb', z+tl))]
print('LEFT:',left, file=sys.stderr)
hdr='''
//AVX-512 (F+BW) inverse DCT for four horizontally adjacent 8x8 blocks (two block pairs, 32x8 pixels), generated
//from the AVX2 two-block version by widening every 128-bit-lane operation to four lanes. Lane k holds block k, so
//each block goes through exactly the same arithmetic as in the AVX2 code and the output is bit-exact.
#define VMX_AVX512_FN __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq")))
#define VMX_B4(p) _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)(p)))
#define VMX_LOAD4ROWS(s, k) _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512( \\
	_mm_loadu_si128((const __m128i*)&(s)[k])), _mm_loadu_si128((const __m128i*)&(s)[64 + (k)]), 1), \\
	_mm_loadu_si128((const __m128i*)&(s)[128 + (k)]), 2), _mm_loadu_si128((const __m128i*)&(s)[192 + (k)]), 3)
//Lane k holds [block k row i (8 bytes), block k row i+1 (8 bytes)]; write row i and row i+1 of all four blocks.
#define VMX_STORE2ROWS_512(x) { \\
	__m512i t_ = _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), (x)); \\
	_mm256_storeu_si256((__m256i*)dst, _mm512_castsi512_si256(t_)); dst += stride; \\
	_mm256_storeu_si256((__m256i*)dst, _mm512_extracti64x4_epi64(t_, 1)); dst += stride; }

template<int NR>
'''
out=hdr+tl.rstrip()+'\n\n'+z.rstrip()+'\n'
out=out.replace('template<int NR>\nVMX_AVX512_FN static inline','VMX_AVX512_FN static inline',0)
open(sys.argv[2],'w').write(out)
