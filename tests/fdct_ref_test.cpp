// Checks the 128-bit forward DCT + quantize + zigzag kernels against a scalar
// model of the original SSE code, on whichever architecture is being built.
// On x86 it guards the SSE kernel and the model itself; on ARM64 it proves
// that the native NEON port in vmxcodec_arm.cpp stays bit-exact with x86.
//
// The model follows the SSE instructions one by one: saturating 16-bit adds,
// wrapping shifts, _mm_mulhi_epi16, _mm_madd_epi16 sums with 32-bit wrap,
// _mm_packs_epi32, _mm_mulhi_epu16 and _mm_sign_epi16. Inputs cover real
// quality presets, random matrices, and extreme pixel and addVal values.
//
// Usage: vmx_fdct_ref [seed] [blocks]
#include "../src/vmxcodec.h"
#include "../src/vmxcodec_common.h"
#if defined(ARM64)
#include "../src/vmxcodec_arm.h"
#else
#include "../src/vmxcodec_x86.h"
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint64_t rnd64() {
    uint64_t z = (g_rng += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static int16_t sat16(int32_t v) { return static_cast<int16_t>(v > 32767 ? 32767 : (v < -32768 ? -32768 : v)); }
static int16_t adds(int16_t a, int16_t b) { return sat16(static_cast<int32_t>(a) + b); }
static int16_t subs(int16_t a, int16_t b) { return sat16(static_cast<int32_t>(a) - b); }
static int16_t shl(int16_t a, int n) { return static_cast<int16_t>(static_cast<uint16_t>(static_cast<uint16_t>(a) << n)); }
static int16_t mulhi(int16_t a, uint16_t c) { return static_cast<int16_t>((static_cast<int32_t>(a) * static_cast<int16_t>(c)) >> 16); }
static uint16_t mulhu(uint16_t a, uint16_t b) { return static_cast<uint16_t>((static_cast<uint32_t>(a) * b) >> 16); }

// AP-922 row tables as in vmxcodec_x86.cpp; rows use them in the order 1,2,3,4,1,4,3,2.
static const uint16_t kTab[4][32] = {
    { 16384, 16384, 22725, 19266, 56669, 44129, 42811, 52663, 16384, 16384, 12873, 4520, 21407, 8867, 19266, 61016,
      16384, 49152, 12873, 42811, 21407, 56669, 19266, 42811, 49152, 16384, 4520, 19266, 8867, 44129, 4520, 52663 },
    { 22725, 22725, 31521, 26722, 53237, 35844, 34015, 47681, 22725, 22725, 17855, 6270, 29692, 12299, 26722, 59266,
      22725, 42811, 17855, 34015, 29692, 53237, 26722, 34015, 42811, 22725, 6270, 26722, 12299, 35844, 6270, 47681 },
    { 21407, 21407, 29692, 25172, 53951, 37567, 35844, 48717, 21407, 21407, 16819, 5906, 27969, 11585, 25172, 59630,
      21407, 44129, 16819, 35844, 27969, 53951, 25172, 35844, 44129, 21407, 5906, 25172, 11585, 37567, 5906, 48717 },
    { 19266, 19266, 26722, 22654, 55110, 40364, 38814, 50399, 19266, 19266, 15137, 5315, 25172, 10426, 22654, 60221,
      19266, 46270, 15137, 38814, 25172, 55110, 22654, 38814, 46270, 19266, 5315, 22654, 10426, 40364, 5315, 50399 },
};
static const int kRowTab[8] = { 0, 1, 2, 3, 0, 3, 2, 1 };
static const int kZigZag[64] = {
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63 };

// in[r][c]: the input after widening (and >> 6 for 16-bit) and the saturating add of addVal.
static void ref_fdct(int16_t in[8][8], int shiftCol, int shiftRow, int32_t roundRow, const uint16_t* matrix, int16_t out[64]) {
    int16_t r[8][8];
    for (int c = 0; c < 8; ++c) {
        int16_t x0 = in[0][c], x1 = in[1][c], x2 = in[2][c], x3 = in[3][c];
        int16_t x4 = in[4][c], x5 = in[5][c], x6 = in[6][c], x7 = in[7][c];
        int16_t x0m7 = subs(x0, x7), x07 = adds(x7, x0);
        int16_t x2m5 = subs(x2, x5), x25 = adds(x5, x2);
        int16_t x3m4 = subs(x3, x4), x34 = adds(x4, x3);
        int16_t x1m6 = subs(x1, x6), x16 = adds(x6, x1);
        int16_t tm03 = subs(x07, x34), tm12 = subs(x16, x25);
        x34 = adds(x34, x34); x25 = adds(x25, x25);
        int16_t tp03 = adds(x34, tm03), tp12 = adds(x25, tm12);
        x2m5 = shl(x2m5, shiftCol + 1); x1m6 = shl(x1m6, shiftCol + 1);
        tp03 = shl(tp03, shiftCol); tp12 = shl(tp12, shiftCol);
        tm03 = shl(tm03, shiftCol); tm12 = shl(tm12, shiftCol);
        x3m4 = shl(x3m4, shiftCol); x0m7 = shl(x0m7, shiftCol);
        int16_t o4 = subs(tp03, tp12);
        int16_t diff = subs(x1m6, x2m5);
        tp12 = adds(tp12, tp12); x2m5 = adds(x2m5, x2m5);
        int16_t o0 = adds(tp12, o4);
        int16_t sum = adds(x2m5, diff);
        int16_t o6 = subs(mulhi(tm03, FDCT_TAN2), tm12);
        int16_t o2 = adds(mulhi(tm12, FDCT_TAN2), tm03);
        int16_t tp65 = static_cast<int16_t>(mulhi(sum, FDCT_SQRT2) | 1);
        o2 = static_cast<int16_t>(o2 | 1); o6 = static_cast<int16_t>(o6 | 1);
        int16_t tm65 = mulhi(diff, FDCT_SQRT2);
        int16_t tm465 = subs(x3m4, tm65), tm765 = subs(x0m7, tp65);
        int16_t tp765 = adds(tp65, x0m7), tp465 = adds(tm65, x3m4);
        int16_t tmp3 = adds(mulhi(tm465, FDCT_TAN3), tm465);
        int16_t tmp4 = mulhi(tp465, FDCT_TAN1);
        int16_t tmp5 = adds(mulhi(tm765, FDCT_TAN3), tm765);
        int16_t tmp6 = mulhi(tp765, FDCT_TAN1);
        r[0][c] = o0; r[1][c] = adds(tmp4, tp765); r[2][c] = o2; r[3][c] = subs(tm765, tmp3);
        r[4][c] = o4; r[5][c] = adds(tm465, tmp5); r[6][c] = o6; r[7][c] = subs(tmp6, tp465);
    }
    int16_t q[64];
    for (int row = 0; row < 8; ++row) {
        const int16_t* x = r[row];
        int16_t s[4], d[4];
        for (int i = 0; i < 4; ++i) { s[i] = adds(x[i], x[7 - i]); d[i] = subs(x[i], x[7 - i]); }
        // Lane order after the SSE shuffles: v0 = s0 s1 d0 d1 s2 s3 d2 d3, v2 = v0 with halves swapped.
        int16_t v0[8] = { s[0], s[1], d[0], d[1], s[2], s[3], d[2], d[3] };
        int16_t v2[8] = { s[2], s[3], d[2], d[3], s[0], s[1], d[0], d[1] };
        const uint16_t* t = kTab[kRowTab[row]];
        auto madd = [](const int16_t* v, const uint16_t* tab, int lane) {
            uint32_t a = static_cast<uint32_t>(static_cast<int32_t>(v[2 * lane]) * static_cast<int16_t>(tab[2 * lane]));
            uint32_t b = static_cast<uint32_t>(static_cast<int32_t>(v[2 * lane + 1]) * static_cast<int16_t>(tab[2 * lane + 1]));
            return a + b;
        };
        for (int lane = 0; lane < 4; ++lane) {
            uint32_t lo = madd(v0, t + 0, lane) + madd(v2, t + 8, lane) + static_cast<uint32_t>(roundRow);
            uint32_t hi = madd(v0, t + 16, lane) + madd(v2, t + 24, lane) + static_cast<uint32_t>(roundRow);
            q[row * 8 + lane] = sat16(static_cast<int32_t>(lo) >> shiftRow);
            q[row * 8 + 4 + lane] = sat16(static_cast<int32_t>(hi) >> shiftRow);
        }
    }
    for (int i = 0; i < 64; ++i) {
        int16_t v = q[i];
        uint16_t b = static_cast<uint16_t>(v < 0 ? -static_cast<int32_t>(v) : v);
        b = static_cast<uint16_t>(b + matrix[i]);
        b = mulhu(b, matrix[64 + i]);
        b = mulhu(b, matrix[128 + i]);
        q[i] = v < 0 ? static_cast<int16_t>(-static_cast<int32_t>(b)) : (v == 0 ? 0 : static_cast<int16_t>(b));
    }
    for (int i = 0; i < 64; ++i) out[i] = q[kZigZag[i]];
}

static uint64_t g_fails = 0;

static void check(const char* name, const int16_t* got, const int16_t* want, uint64_t block) {
    if (std::memcmp(got, want, 64 * sizeof(int16_t)) == 0) return;
    if (g_fails++ < 10) {
        int i = 0;
        while (got[i] == want[i]) ++i;
        std::printf("FAIL %s block %llu: coefficient %d is %d, want %d\n", name,
                    static_cast<unsigned long long>(block), i, got[i], want[i]);
    }
}

int main(int argc, char** argv) {
    if (argc > 1) g_rng = std::strtoull(argv[1], nullptr, 0);
    const uint64_t blocks = argc > 2 ? std::strtoull(argv[2], nullptr, 0) : 200000;

    VMX_INSTANCE* inst = VMX_Create({ 64, 16 }, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
    if (!inst) { std::printf("VMX_Create failed\n"); return 1; }

    alignas(16) uint16_t matrix[192];
    alignas(16) BYTE src8[8 * 8];
    alignas(16) uint16_t src16[8 * 8];
    int16_t want[64];
    alignas(16) int16_t got[64];

    for (uint64_t blk = 0; blk < blocks; ++blk) {
        const int mode = static_cast<int>(blk % 8);
        // Matrices: real presets most of the time, otherwise any 16-bit values.
        if (mode < 5) {
            std::memcpy(matrix, inst->EncodeQualityPresets[rnd64() % VMX_QUALITY_COUNT], sizeof(matrix));
        } else {
            for (auto& m : matrix) m = static_cast<uint16_t>(rnd64());
        }
        // Pixels: noise, flat, black/white extremes, or small ramps.
        for (int i = 0; i < 64; ++i) {
            uint64_t n = rnd64();
            uint16_t v = static_cast<uint16_t>(n);
            if (mode == 1) v = static_cast<uint16_t>(blk * 2654435761u);
            if (mode == 2 || mode == 6) v = (n >> 40) & 1 ? 0xFFFF : 0;
            if (mode == 3) v = static_cast<uint16_t>((i * 37 + blk) << 6);
            src16[i] = v;
            src8[i] = static_cast<BYTE>(v >> 8);
        }
        // addVal: the codec uses -128 / -512 (or 0); the rest pushes saturation.
        short add8 = -128, add16 = -512;
        if (mode == 4 || mode == 7) { add8 = static_cast<short>(rnd64()); add16 = static_cast<short>(rnd64()); }
        if (mode == 6) { add8 = (rnd64() & 1) ? 32767 : -32768; add16 = (rnd64() & 1) ? 32767 : -32768; }
        if (mode == 0 && (blk & 8)) { add8 = 0; add16 = 0; }

        __m128i o[8];
        int16_t in[8][8];

        for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x) in[y][x] = adds(src8[y * 8 + x], add8);
        ref_fdct(in, SHIFT_FRW_COL, SHIFT_FRW_ROW, RND_FRW_ROW, matrix, want);
        VMX_FDCT_8X8_QUANT_ZIG_128(src8, 8, matrix, add8, &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &o[7]);
        std::memcpy(got, o, sizeof(got));
        check("FDCT_128", got, want, blk);

        for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x) in[y][x] = adds(static_cast<int16_t>(src16[y * 8 + x] >> 6), add16);
        ref_fdct(in, SHIFT_FRW_COL10, SHIFT_FRW_ROW10, RND_FRW_ROW10, matrix, want);
        VMX_FDCT_8X8_QUANT_ZIG_128_16(reinterpret_cast<const BYTE*>(src16), 16, matrix, add16, &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &o[7]);
        std::memcpy(got, o, sizeof(got));
        check("FDCT_128_16", got, want, blk);
    }
    VMX_Destroy(inst);
    std::printf("vmx_fdct_ref: %llu blocks x 2 kernels, %llu failures\n",
                static_cast<unsigned long long>(blocks), static_cast<unsigned long long>(g_fails));
    return g_fails ? 1 : 0;
}
