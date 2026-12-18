// Checks the 128-bit inverse zigzag + dequantize + inverse DCT kernels against a
// scalar model of the original SSE code, on whichever architecture is being built.
// On x86 it guards the SSE kernel and the model itself; on ARM64 it proves that
// the native NEON port in vmxcodec_arm.cpp stays bit-exact with x86.
//
// The model follows the SSE instructions one by one: 16-bit wrapping dequantize,
// _mm_madd_epi16 row sums with 32-bit wrap, _mm_packs_epi32, then the column pass
// register by register with saturating adds, _mm_mulhi_epi16 and arithmetic
// shifts, and finally _mm_packus_epi16 (8-bit) or the 10-bit clamp and << 6.
// Inputs cover real decode presets, random matrices, sparse and dense
// coefficients, full-range noise, and extreme addVal values.
//
// Usage: vmx_idct_ref [seed] [blocks]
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

typedef int16_t V[8];

static int16_t sat16(int32_t v) { return static_cast<int16_t>(v > 32767 ? 32767 : (v < -32768 ? -32768 : v)); }
static void adds(V d, const V a, const V b) { for (int i = 0; i < 8; ++i) d[i] = sat16(static_cast<int32_t>(a[i]) + b[i]); }
static void subs(V d, const V a, const V b) { for (int i = 0; i < 8; ++i) d[i] = sat16(static_cast<int32_t>(a[i]) - b[i]); }
static void mulhi(V d, const V a, const V b) { for (int i = 0; i < 8; ++i) d[i] = static_cast<int16_t>((static_cast<int32_t>(a[i]) * b[i]) >> 16); }
static void srai(V d, const V a, int n) { for (int i = 0; i < 8; ++i) d[i] = static_cast<int16_t>(a[i] >> n); }
static void orv(V d, const V a, const V b) { for (int i = 0; i < 8; ++i) d[i] = static_cast<int16_t>(a[i] | b[i]); }
static void cp(V d, const V a) { std::memcpy(d, a, sizeof(V)); }
static void splat(V d, int16_t v) { for (int i = 0; i < 8; ++i) d[i] = v; }

// AP-922 inverse row tables, as in vmxcodec_x86.cpp (tab_i_04, tab_i_17, tab_i_26, tab_i_35).
static const int16_t kTab[4][32] = {
    { 16384, 21407, 16384, 8867, 16384, -8867, 16384, -21407, 16384, 8867, -16384, -21407, -16384, 21407, 16384, -8867,
      22725, 19266, 19266, -4520, 12873, -22725, 4520, -12873, 12873, 4520, -22725, -12873, 4520, 19266, 19266, -22725 },
    { 22725, 29692, 22725, 12299, 22725, -12299, 22725, -29692, 22725, 12299, -22725, -29692, -22725, 29692, 22725, -12299,
      31521, 26722, 26722, -6270, 17855, -31521, 6270, -17855, 17855, 6270, -31521, -17855, 6270, 26722, 26722, -31521 },
    { 21407, 27969, 21407, 11585, 21407, -11585, 21407, -27969, 21407, 11585, -21407, -27969, -21407, 27969, 21407, -11585,
      29692, 25172, 25172, -5906, 16819, -29692, 5906, -16819, 16819, 5906, -29692, -16819, 5906, 25172, 25172, -29692 },
    { 19266, 25172, 19266, 10426, 19266, -10426, 19266, -25172, 19266, 10426, -19266, -25172, -19266, 25172, 19266, -10426,
      26722, 22654, 22654, -5315, 15137, -26722, 5315, -15137, 15137, 5315, -26722, -15137, 5315, 22654, 22654, -26722 },
};
// Rows 0..7 use tab_i_04, 17, 26, 35, 04, 35, 26, 17.
static const int kRowTab[8] = { 0, 1, 2, 3, 0, 3, 2, 1 };
static const int kZigZag[64] = {
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63 };

struct IdctParams { int dqShift, shiftRow, shiftCol; int16_t rndRow, rndCol, rndCorr; bool tenBit; };

// out: 8 rows of 8 pixels, as 16-bit values after addVal and the final clamp
// (0..255 for 8-bit, (0..1023) << 6 for 10-bit).
static void ref_idct(const int16_t* src, const uint16_t* matrix, int16_t addVal, const IdctParams& p, uint16_t out[64]) {
    V row[8];
    for (int r = 0; r < 8; ++r) {
        int16_t x[8];
        // Natural position n = r*8+c takes the coefficient at its scan position.
        for (int c = 0; c < 8; ++c) {
            int scanPos = 0;
            while (kZigZag[scanPos] != r * 8 + c) ++scanPos;
            int16_t prod = static_cast<int16_t>(static_cast<uint16_t>(static_cast<uint32_t>(static_cast<uint16_t>(src[scanPos])) * matrix[r * 8 + c]));
            x[c] = static_cast<int16_t>(prod >> p.dqShift);
        }
        const int16_t* t = kTab[kRowTab[r]];
        auto pair = [&](int a, int b, const int16_t* tab, int j) {
            uint32_t u = static_cast<uint32_t>(static_cast<int32_t>(x[a]) * tab[2 * j]);
            uint32_t v = static_cast<uint32_t>(static_cast<int32_t>(x[b]) * tab[2 * j + 1]);
            return u + v;
        };
        for (int j = 0; j < 4; ++j) {
            uint32_t e = pair(0, 2, t, j) + static_cast<uint32_t>(static_cast<int32_t>(p.rndRow)) + pair(4, 6, t + 8, j);
            uint32_t o = pair(1, 3, t + 16, j) + pair(5, 7, t + 24, j);
            row[r][j] = sat16(static_cast<int32_t>(o + e) >> p.shiftRow);
            row[r][7 - j] = sat16(static_cast<int32_t>(e - o) >> p.shiftRow);
        }
    }

    // Column pass, transcribed register by register from the SSE code.
    V tg1, tg2, tg3, cos4, one, rcol, rcorr, vadd;
    splat(tg1, 13036); splat(tg2, 27146); splat(tg3, -21746); splat(cos4, -19195);
    splat(one, 1); splat(rcol, p.rndCol); splat(rcorr, p.rndCorr); splat(vadd, addVal);
    V x0, x1, x2, x3, x4, x5, x6, x7, temp3, temp7;
    cp(x1, tg3); cp(x2, row[5]); cp(x3, row[3]);
    mulhi(x0, row[5], x1);
    mulhi(x1, x1, x3);
    cp(x5, tg1); cp(x6, row[7]);
    mulhi(x4, row[7], x5);
    adds(x0, x0, x2);
    mulhi(x5, x5, row[1]);
    adds(x1, x1, x3);
    cp(x7, row[6]);
    adds(x0, x0, x3);
    cp(x3, tg2);
    subs(x2, x2, x1);
    mulhi(x7, x7, x3);
    cp(x1, x0);
    mulhi(x3, x3, row[2]);
    subs(x5, x5, x6);
    adds(x4, x4, row[1]);
    adds(x0, x0, x4);
    adds(x0, x0, one);
    subs(x4, x4, x1);
    cp(x6, x5);
    subs(x5, x5, x2);
    adds(x5, x5, one);
    adds(x6, x6, x2);
    cp(temp7, x0);
    cp(x1, x4);
    cp(x0, cos4);
    adds(x4, x4, x5);
    cp(x2, cos4);
    mulhi(x2, x2, x4);
    cp(temp3, x6);
    subs(x1, x1, x5);
    adds(x7, x7, row[2]);
    subs(x3, x3, row[6]);
    cp(x6, row[0]);
    mulhi(x0, x0, x1);
    cp(x5, row[4]);
    adds(x5, x5, x6);
    subs(x6, x6, row[4]);
    adds(x4, x4, x2);
    orv(x4, x4, one);
    adds(x0, x0, x1);
    orv(x0, x0, one);
    cp(x2, x5);
    adds(x5, x5, x7);
    cp(x1, x6);
    adds(x5, x5, rcol);
    subs(x2, x2, x7);
    cp(x7, temp7);
    adds(x6, x6, x3);
    adds(x6, x6, rcol);
    adds(x7, x7, x5);
    srai(x7, x7, p.shiftCol);
    subs(x1, x1, x3);
    adds(x1, x1, rcorr);
    cp(x3, x6);
    adds(x2, x2, rcorr);
    adds(x6, x6, x4);

    V o[8];
    adds(o[0], x7, vadd);
    srai(x6, x6, p.shiftCol);
    adds(o[1], x6, vadd);
    cp(x7, x1);
    adds(x1, x1, x0);
    srai(x1, x1, p.shiftCol);
    cp(x6, temp3);
    subs(x7, x7, x0);
    srai(x7, x7, p.shiftCol);
    adds(o[2], x1, vadd);
    subs(x5, x5, temp7);
    srai(x5, x5, p.shiftCol);
    adds(o[7], x5, vadd);
    subs(x3, x3, x4);
    adds(x6, x6, x2);
    subs(x2, x2, temp3);
    srai(x6, x6, p.shiftCol);
    srai(x2, x2, p.shiftCol);
    adds(o[3], x6, vadd);
    srai(x3, x3, p.shiftCol);
    adds(o[4], x2, vadd);
    adds(o[5], x7, vadd);
    adds(o[6], x3, vadd);

    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            int v = o[r][c];
            if (p.tenBit) {
                v = v > 1023 ? 1023 : (v < 0 ? 0 : v);
                out[r * 8 + c] = static_cast<uint16_t>(v << 6);
            } else {
                out[r * 8 + c] = static_cast<uint16_t>(v > 255 ? 255 : (v < 0 ? 0 : v));
            }
        }
    }
}

static uint64_t g_fails = 0;

static void check(const char* name, const uint16_t* got, const uint16_t* want, uint64_t block) {
    if (std::memcmp(got, want, 64 * sizeof(uint16_t)) == 0) return;
    if (g_fails++ < 10) {
        int i = 0;
        while (got[i] == want[i]) ++i;
        std::printf("FAIL %s block %llu: pixel %d is %u, want %u\n", name,
                    static_cast<unsigned long long>(block), i, got[i], want[i]);
    }
}

int main(int argc, char** argv) {
    if (argc > 1) g_rng = std::strtoull(argv[1], nullptr, 0);
    const uint64_t blocks = argc > 2 ? std::strtoull(argv[2], nullptr, 0) : 200000;

    VMX_INSTANCE* inst = VMX_Create({ 64, 16 }, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
    if (!inst) { std::printf("VMX_Create failed\n"); return 1; }

    const IdctParams p8 = { 4, SHIFT_INV_ROW, SHIFT_INV_COL, IRND_INV_ROW, IRND_INV_COL, IRND_INV_CORR, false };
    const IdctParams p10 = { 2, SHIFT_INV_ROW10, SHIFT_INV_COL10, IRND_INV_ROW10, IRND_INV_COL10, IRND_INV_CORR10, true };

    alignas(16) uint16_t matrix[64];
    alignas(16) int16_t coef[64];
    alignas(16) int16_t work[64];
    // Destination with a guard band after each 8-pixel row, to catch stray writes.
    const int stride8 = 24, stride16 = 40;
    alignas(16) BYTE dst8[8 * stride8];
    alignas(16) BYTE dst16[8 * stride16];
    uint16_t want[64], got[64];

    for (uint64_t blk = 0; blk < blocks; ++blk) {
        const int mode = static_cast<int>(blk % 8);
        if (mode < 5) {
            std::memcpy(matrix, inst->DecodeQualityPresets[rnd64() % VMX_QUALITY_COUNT], sizeof(matrix));
        } else {
            for (auto& m : matrix) m = static_cast<uint16_t>(rnd64());
        }
        std::memset(coef, 0, sizeof(coef));
        if (mode == 0 || mode == 5) {
            // Sparse: a few small coefficients, mostly at low frequencies.
            int n = static_cast<int>(rnd64() % 12);
            for (int k = 0; k < n; ++k) {
                uint64_t r = rnd64();
                int pos = static_cast<int>(r % (k < 6 ? 16 : 64));
                coef[pos] = static_cast<int16_t>(static_cast<int>((r >> 8) % 129) - 64);
            }
            coef[0] = static_cast<int16_t>(static_cast<int>(rnd64() % 2049) - 1024);
        } else if (mode == 1) {
            // Dense, moderate.
            for (auto& c : coef) c = static_cast<int16_t>(static_cast<int>(rnd64() % 513) - 256);
        } else if (mode == 2 || mode == 6) {
            // Full-range noise, as a corrupt stream could produce.
            for (auto& c : coef) c = static_cast<int16_t>(rnd64());
        } else if (mode == 3) {
            // Extremes.
            for (auto& c : coef) {
                uint64_t r = rnd64() % 4;
                c = r == 0 ? 32767 : (r == 1 ? -32768 : (r == 2 ? 0 : 1));
            }
        } else {
            // DC only, or DC plus one AC.
            coef[0] = static_cast<int16_t>(rnd64());
            if (mode == 7) coef[1 + rnd64() % 63] = static_cast<int16_t>(rnd64());
        }
        short add8 = 128, add16 = 512;
        if (mode == 4 || mode == 7) { add8 = static_cast<short>(rnd64()); add16 = static_cast<short>(rnd64()); }
        if (mode == 6) { add8 = (rnd64() & 1) ? 32767 : -32768; add16 = (rnd64() & 1) ? 32767 : -32768; }
        if (mode == 1 && (blk & 8)) { add8 = 0; add16 = 0; }

        std::memset(dst8, 0xAB, sizeof(dst8));
        std::memcpy(work, coef, sizeof(work));
        VMX_ZIG_INVQUANTIZE_IDCT_8X8_128(work, matrix, dst8, stride8, add8);
        ref_idct(coef, matrix, add8, p8, want);
        bool guard = true;
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) got[r * 8 + c] = dst8[r * stride8 + c];
            for (int c = 8; c < stride8; ++c) guard &= dst8[r * stride8 + c] == 0xAB;
        }
        check("IDCT_128", got, want, blk);
        if (!guard && g_fails++ < 10) std::printf("FAIL IDCT_128 block %llu: wrote past 8 pixels\n", static_cast<unsigned long long>(blk));

        std::memset(dst16, 0xAB, sizeof(dst16));
        std::memcpy(work, coef, sizeof(work));
        VMX_ZIG_INVQUANTIZE_IDCT_8X8_128_16(work, matrix, dst16, stride16, add16);
        ref_idct(coef, matrix, add16, p10, want);
        guard = true;
        for (int r = 0; r < 8; ++r) {
            std::memcpy(&got[r * 8], dst16 + r * stride16, 16);
            for (int c = 16; c < stride16; ++c) guard &= dst16[r * stride16 + c] == 0xAB;
        }
        check("IDCT_128_16", got, want, blk);
        if (!guard && g_fails++ < 10) std::printf("FAIL IDCT_128_16 block %llu: wrote past 8 pixels\n", static_cast<unsigned long long>(blk));
    }
    VMX_Destroy(inst);
    std::printf("vmx_idct_ref: %llu blocks x 2 kernels, %llu failures\n",
                static_cast<unsigned long long>(blocks), static_cast<unsigned long long>(g_fails));
    return g_fails ? 1 : 0;
}
