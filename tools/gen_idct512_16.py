#!/usr/bin/env python3
# Generates the AVX-512 four-block 16-bit inverse DCT from the AVX2 two-block 16-bit version.
# Every AVX2 operation works inside 128-bit lanes (one block per lane); widening to 512 bits processes
# four horizontally adjacent blocks with the same arithmetic (output rows are 64 contiguous bytes).
# Usage: python3 tools/gen_idct512_16.py src/vmxcodec_avx2.cpp src/vmxcodec_avx2_idct512_16.inc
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
    return src[i:j+1]

zig_start=src.index('void VMX_ZIG_INVQUANTIZE_IDCT_8X8_256_16(')
zig=grab_body('void VMX_ZIG_INVQUANTIZE_IDCT_8X8_256_16(')
after_zig=zig_start+len(zig)
tstart=src.index('template<int NR>\nstatic inline __attribute__((always_inline)) void VMX_IDCT256_16_Tail(', after_zig)
tail=src[tstart:]
ob=tail.index('{'); d=0; j=ob
while True:
    if tail[j]=='{': d+=1
    elif tail[j]=='}':
        d-=1
        if d==0: break
    j+=1
tail=tail[tail.index('static inline'):j+1]

def conv(t, is_zig):
    def shuf(m):
        vals=[v.strip() for v in m.group(2).split(',')]
        assert len(vals)==32 and vals[:16]==vals[16:], m.group(0)
        return '_mm512_shuffle_epi8(%s, _mm512_broadcast_i32x4(_mm_set_epi8(%s)))'%(m.group(1), ', '.join(vals[16:]))
    t=re.sub(r'_mm256_shuffle_epi8\(([^,]+), _mm256_set_epi8\(([^)]*)\)\)', shuf, t)
    t=re.sub(r'_mm256_blend_epi16\(([^,]+), ([^,]+), ([^)]+)\)',
             lambda m:'_mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(%s)), %s, %s)'%(m.group(3).strip(),m.group(1),m.group(2)), t)
    t=re.sub(r'_mm256_shuffle_epi32\(([^,]+), ([^)]+)\)',
             lambda m:'_mm512_shuffle_epi32(%s, (_MM_PERM_ENUM)(%s))'%(m.group(1), m.group(2).strip()), t)
    t=re.sub(r'_mm256_srli_si256\(', '_mm512_bsrli_epi128(', t)
    t=re.sub(r'_mm256_slli_si256\(', '_mm512_bslli_epi128(', t)
    t=re.sub(r'_mm256_load_si256\(\(__m256i\*\) & matrix\[(\d+)\]\)', r'VMX_B4(&matrix[\1])', t)
    t=re.sub(r'\*\(\(__m256i\*\) & (\w+)\[(\d+)\]\)', r'VMX_B4(&\1[\2])', t)
    t=re.sub(r'\*\(\(__m256i\*\)\s*(\w+)\)', r'VMX_B4(\1)', t)
    t=re.sub(r'_mm256_loadu_si256\(\(__m256i\*\) (\w+)\)', r'VMX_B4(\1)', t)
    t=re.sub(r'_mm256_load_si256\(\(__m256i\*\) (\w+)\)', r'VMX_B4(\1)', t)
    t=t.replace('setzero_si256','setzero_si512')
    t=re.sub(r'_mm256_storeu_si256\(\(__m256i\*\) \(&dst\[0\]\), (\w+)\);', r'_mm512_storeu_si512((void*) (&dst[0]), \1);', t)
    if is_zig:
        t=re.sub(r'_mm256_loadu2_m128i\(\(__m128i\*\) & srcb\[(\d+)\], \(__m128i\*\) & srca\[(\d+)\]\)', r'VMX_LOAD4ROWS_16(src, \1)', t)
        t=t.replace('VMX_IDCT256_16_Tail<','VMX_IDCT512_16_Tail<')
    t=re.sub(r'_mm256_testz_si256\((\w+), (\w+)\)', r'(_mm512_test_epi64_mask(\1, \2) == 0)', t)
    t=t.replace('or_si256','or_si512')
    t=t.replace('__m256i','__m512i').replace('_mm256_','_mm512_')
    return t

z=conv(zig, True); tl=conv(tail, False)
for tag,body in [('zig',z),('tail',tl)]:
    left=set(re.findall(r'_mm256\w*|__m256i|_mm512_or_si256|si256',body))
    if left: raise SystemExit('leftover in %s: %s'%(tag,sorted(left)))

hdr='''//AVX-512 (F+BW) 16-bit inverse DCT for four horizontally adjacent 8x8 blocks, generated from
//the AVX2 two-block 16-bit version. Lane k holds block k, so the arithmetic is bit-identical.
#if defined(__GNUC__) || defined(__clang__)
#define VMX_LOAD4ROWS_16(s, k) _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512( \\
	_mm_loadu_si128((const __m128i*)&(s)[0 + (k)])), _mm_loadu_si128((const __m128i*)&(s)[64 + (k)]), 1), \\
	_mm_loadu_si128((const __m128i*)&(s)[128 + (k)]), 2), _mm_loadu_si128((const __m128i*)&(s)[192 + (k)]), 3)
'''
z=z.replace('void VMX_ZIG_INVQUANTIZE_IDCT_8X8_256_16(short* srca, short* srcb,','VMX_AVX512_FN void VMX_ZIG_INVQUANTIZE_IDCT_8X8_512_16(short* src,')
tl=tl.replace('void VMX_IDCT256_16_Tail(', 'void VMX_IDCT512_16_Tail(')
tl=tl.replace('static inline __attribute__((always_inline)) void VMX_IDCT512_16_Tail(', 'VMX_AVX512_FN static inline __attribute__((always_inline)) void VMX_IDCT512_16_Tail(')
tl='template<int NR>\n'+tl
# drop template<int NR> lines inside tail (the AVX2 source has template<int NR> before tail)
# Actually grab_body starts at static inline after template<int NR>; the template line precedes, so no template in body.
out=hdr+tl+'\n\n'+z+'\n#endif\n'
open(sys.argv[2],'w').write(out)
