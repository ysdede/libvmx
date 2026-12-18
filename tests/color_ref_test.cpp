// Checks the BGRA <-> planar 4:2:2 + A colour converters against a scalar model of the
// original SSE code, on whichever architecture is being built. On x86 it guards the SSE
// and AVX2 converters and the model itself; on ARM64 it proves that the native NEON
// converters in vmxcodec_arm.cpp stay bit-exact with x86.
//
// The model follows the SSE instructions one by one (wrapping _mm_mullo_epi16, saturating
// adds, _mm_hadd_epi16, _mm_mulhi_epi16, _mm_packus_epi16 and _mm_packus_epi32), including the
// zero-padded last partial block of a row. Inputs cover the BT.709 and BT.601 tables, random
// tables that drive the saturating steps, random widths and strides, and extreme pixels.
//
// Usage: vmx_color_ref [seed] [images]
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
#include <vector>

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint64_t rnd64() {
    uint64_t z = (g_rng += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static int rndInt(int lo, int hi) { return lo + static_cast<int>(rnd64() % static_cast<uint64_t>(hi - lo + 1)); }

static int16_t sat16(int32_t v) { return static_cast<int16_t>(v > 32767 ? 32767 : (v < -32768 ? -32768 : v)); }
static uint16_t satu16(int32_t v) { return static_cast<uint16_t>(v > 65535 ? 65535 : (v < 0 ? 0 : v)); }
static uint8_t satu8(int32_t v) { return static_cast<uint8_t>(v > 255 ? 255 : (v < 0 ? 0 : v)); }
static int16_t mullo(int32_t a, int32_t b) { return static_cast<int16_t>(static_cast<uint16_t>(static_cast<uint32_t>(a * b))); }
static int16_t mulhi(int16_t a, int16_t c) { return static_cast<int16_t>((static_cast<int32_t>(a) * c) >> 16); }
static int16_t shl(int16_t a, int n) { return static_cast<int16_t>(static_cast<uint16_t>(static_cast<uint16_t>(a) << n)); }

// One pixel's Y (VMX_ConvertRGBVecU) and the per-pixel U or V before pairing (VMX_ConvertRGBVec).
static uint16_t modelY(int r, int g, int b, const ShortRGB& c) {
    uint16_t y = static_cast<uint16_t>(mullo(r, c.R));
    y = satu16(static_cast<int32_t>(y) + satu16(g * c.G));
    y = satu16(static_cast<int32_t>(y) + static_cast<uint16_t>(mullo(b, c.B)));
    y = satu16(static_cast<int32_t>(y) + 128);
    y = static_cast<uint16_t>(y >> 8);
    return satu16(static_cast<int32_t>(y) + 16);
}
static int16_t modelC(int r, int g, int b, const ShortRGB& c) {
    int16_t v = sat16(static_cast<int32_t>(mullo(r, c.R)) + mullo(g, c.G));
    v = sat16(static_cast<int32_t>(v) + mullo(b, c.B));
    v = sat16(static_cast<int32_t>(v) + 128);
    v = static_cast<int16_t>(v >> 8);
    return sat16(static_cast<int32_t>(v) + 128);
}

// Encode model over a row zero-padded to whole 16-pixel blocks.
static void modelEncodeRow(const uint8_t* bgra, int width, const ShortRGB* t, uint8_t* y, uint8_t* u, uint8_t* v, uint8_t* a) {
    const int padded = (width + 15) & ~15;
    std::vector<uint8_t> row(static_cast<size_t>(padded) * 4, 0);
    std::memcpy(row.data(), bgra, static_cast<size_t>(width) * 4);
    for (int x = 0; x < padded; x += 2) {
        int16_t cu[2], cv[2];
        for (int k = 0; k < 2; k++) {
            const uint8_t* p = &row[static_cast<size_t>(x + k) * 4];
            y[x + k] = satu8(static_cast<int16_t>(modelY(p[2], p[1], p[0], t[0])));
            a[x + k] = p[3];
            cu[k] = modelC(p[2], p[1], p[0], t[1]);
            cv[k] = modelC(p[2], p[1], p[0], t[2]);
        }
        u[x >> 1] = satu8(static_cast<int16_t>(cu[0] + cu[1]) >> 1);
        v[x >> 1] = satu8(static_cast<int16_t>(cv[0] + cv[1]) >> 1);
    }
}

// Decode model for one pixel (VMX_ConvertYUV16ToBGRA_128).
static void modelDecodePixel(int Y, int U, int V, int A, const short* k, uint8_t* d) {
    const int16_t y = mulhi(shl(static_cast<int16_t>(Y > 16 ? Y - 16 : 0), 6), k[0]);
    const int16_t u = static_cast<int16_t>(U - 128), v = static_cast<int16_t>(V - 128);
    int16_t r = sat16(static_cast<int32_t>(mulhi(shl(v, 6), k[1])) + y);
    int16_t b = sat16(static_cast<int32_t>(mulhi(shl(u, 7), k[4])) + y);
    int16_t g = sat16(static_cast<int32_t>(y) - mulhi(shl(u, 6), k[2]));
    g = sat16(static_cast<int32_t>(g) - mulhi(shl(v, 6), k[3]));
    r = static_cast<int16_t>(sat16(static_cast<int32_t>(r) + 8) >> 4);
    g = static_cast<int16_t>(sat16(static_cast<int32_t>(g) + 8) >> 4);
    b = static_cast<int16_t>(sat16(static_cast<int32_t>(b) + 8) >> 4);
    d[0] = satu8(b); d[1] = satu8(g); d[2] = satu8(r); d[3] = static_cast<uint8_t>(A);
}

static int pixelValue(int mode) {
    switch (mode) {
    case 0: return rndInt(0, 255);
    case 1: return rnd64() & 1 ? 255 : 0;
    case 2: return rndInt(0, 3) == 0 ? rndInt(0, 255) : 128;
    default: return rndInt(250, 255);
    }
}

static long g_failures = 0;
static void fail(const char* what, int img, int row, int x, int got, int want) {
    if (g_failures < 10)
        std::printf("FAIL %s image %d row %d x %d: got %d want %d\n", what, img, row, x, got, want);
    g_failures++;
}

int main(int argc, char** argv) {
    if (argc > 1) g_rng ^= std::strtoull(argv[1], nullptr, 0);
    const int images = argc > 2 ? std::atoi(argv[2]) : 3000;

    for (int img = 0; img < images; img++) {
        // Even widths, as the 4:2:2 planes need; about a third are whole 16-pixel blocks.
        int width = rndInt(1, 160) * 2;
        if (img % 3 == 0) width = rndInt(1, 12) * 16;
        const int height = rndInt(1, 6);
        const int mode = rndInt(0, 3);

        ShortRGB enc[3];
        short dec[5];
        const int table = img % 4;
        if (table == 0) { std::memcpy(enc, RGB_YUV_709, sizeof(enc)); std::memcpy(dec, YUV_RGB_709, sizeof(dec)); }
        else if (table == 1) { std::memcpy(enc, RGB_YUV_601, sizeof(enc)); std::memcpy(dec, YUV_RGB_601, sizeof(dec)); }
        else {
            for (auto& c : enc) { c.R = static_cast<short>(rndInt(-300, 300)); c.G = static_cast<short>(rndInt(-300, 300)); c.B = static_cast<short>(rndInt(-300, 300)); }
            for (auto& c : dec) c = static_cast<short>(rndInt(-32768, 32767));
        }
        const bool realTable = table < 2;

        // Encode: BGRA rows -> Y, U, V, A planes with strides that leave room past the width.
        const int srcStride = width * 4 + rndInt(0, 3) * 16;
        const int yStride = ((width + 15) & ~15) + rndInt(0, 2) * 16;
        const int cStride = yStride / 2;
        std::vector<uint8_t> src(static_cast<size_t>(srcStride) * height);
        for (auto& p : src) p = static_cast<uint8_t>(pixelValue(mode));
        std::vector<uint8_t> Y(static_cast<size_t>(yStride) * height, 0xCD), U(static_cast<size_t>(cStride) * height, 0xCD),
            V(static_cast<size_t>(cStride) * height, 0xCD), A(static_cast<size_t>(yStride) * height, 0xCD);
        VMX_SIZE sz = { width, height };
#if defined(ARM64)
        VMX_BGRAToYUV4224(src.data(), srcStride, Y.data(), yStride, U.data(), cStride, V.data(), cStride, A.data(), yStride, sz, enc);
#else
        // The AVX2 converter takes the table as bytes, so only the real tables go through the dispatcher.
        if (realTable) VMX_BGRAToYUV4224(src.data(), srcStride, Y.data(), yStride, U.data(), cStride, V.data(), cStride, A.data(), yStride, sz, enc);
        else VMX_BGRAToYUV4224_128(src.data(), srcStride, Y.data(), yStride, U.data(), cStride, V.data(), cStride, A.data(), yStride, sz, enc);
#endif
        const size_t padded = static_cast<size_t>((width + 15) & ~15);
        std::vector<uint8_t> my(padded), mu(padded / 2), mv(padded / 2), ma(padded);
        for (int r = 0; r < height; r++) {
            modelEncodeRow(&src[static_cast<size_t>(r) * srcStride], width, enc, my.data(), mu.data(), mv.data(), ma.data());
            for (int x = 0; x < width; x++) {
                if (Y[static_cast<size_t>(r) * yStride + x] != my[x]) fail("Y", img, r, x, Y[static_cast<size_t>(r) * yStride + x], my[x]);
                if (A[static_cast<size_t>(r) * yStride + x] != ma[x]) fail("A", img, r, x, A[static_cast<size_t>(r) * yStride + x], ma[x]);
            }
            for (int x = 0; x < width / 2; x++) {
                if (U[static_cast<size_t>(r) * cStride + x] != mu[x]) fail("U", img, r, x, U[static_cast<size_t>(r) * cStride + x], mu[x]);
                if (V[static_cast<size_t>(r) * cStride + x] != mv[x]) fail("V", img, r, x, V[static_cast<size_t>(r) * cStride + x], mv[x]);
            }
        }

        // Decode: random planes -> BGRA and BGRX, with a guard band after each row.
        for (auto& p : Y) p = static_cast<uint8_t>(pixelValue(mode));
        for (auto& p : U) p = static_cast<uint8_t>(pixelValue(mode));
        for (auto& p : V) p = static_cast<uint8_t>(pixelValue(mode));
        for (auto& p : A) p = static_cast<uint8_t>(pixelValue(mode));
        const int dstStride = width * 4 + 32;
        for (int opaque = 0; opaque < 2; opaque++) {
            std::vector<uint8_t> dst(static_cast<size_t>(dstStride) * height, 0xAB);
#if defined(ARM64)
            const bool viaDispatch = true;
#else
            const bool viaDispatch = realTable;
#endif
            if (opaque) {
#if defined(ARM64)
                VMX_YUV4224ToBGRX(Y.data(), yStride, U.data(), cStride, V.data(), cStride, dst.data(), dstStride, sz, dec);
#else
                if (viaDispatch) VMX_YUV4224ToBGRX(Y.data(), yStride, U.data(), cStride, V.data(), cStride, dst.data(), dstStride, sz, dec);
                else VMX_YUV4224ToBGRX_128(Y.data(), yStride, U.data(), cStride, V.data(), cStride, dst.data(), dstStride, sz, dec);
#endif
            } else {
#if defined(ARM64)
                VMX_YUV4224ToBGRA(Y.data(), yStride, U.data(), cStride, V.data(), cStride, A.data(), yStride, dst.data(), dstStride, sz, dec);
#else
                if (viaDispatch) VMX_YUV4224ToBGRA(Y.data(), yStride, U.data(), cStride, V.data(), cStride, A.data(), yStride, dst.data(), dstStride, sz, dec);
                else VMX_YUV4224ToBGRA_128(Y.data(), yStride, U.data(), cStride, V.data(), cStride, A.data(), yStride, dst.data(), dstStride, sz, dec);
#endif
            }
            (void)viaDispatch;
            for (int r = 0; r < height; r++) {
                const uint8_t* row = &dst[static_cast<size_t>(r) * dstStride];
                for (int x = 0; x < width; x++) {
                    uint8_t want[4];
                    const size_t yi = static_cast<size_t>(r) * yStride + x, ci = static_cast<size_t>(r) * cStride + (x >> 1);
                    modelDecodePixel(Y[yi], U[ci], V[ci], opaque ? 255 : A[yi], dec, want);
                    for (int c = 0; c < 4; c++)
                        if (row[x * 4 + c] != want[c]) fail(opaque ? "BGRX" : "BGRA", img, r, x * 4 + c, row[x * 4 + c], want[c]);
                }
                for (int x = width * 4; x < dstStride; x++)
                    if (row[x] != 0xAB) fail("guard", img, r, x, row[x], 0xAB);
            }
        }
    }

    if (g_failures) {
        std::printf("vmx_color_ref: %ld mismatches\n", g_failures);
        return 1;
    }
    std::printf("vmx_color_ref: %d images bit-exact\n", images);
    return 0;
}
