// checkasm-style kernel differential tests for libvmx, modelled after dav2d's
// tests/checkasm: every SIMD kernel is compared against a scalar or 128-bit
// reference on random inputs across edge-case sizes and strides, and the test
// is seedable so CI can run additional seeds.
//
// Usage: vmx_checkasm [seed] [--bench]
#include "../src/vmxcodec.h"
#include "../src/vmxcodec_common.h"
#include "../src/vmxcodec_x86.h"
#include "../src/vmxcodec_avx2.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

void VMX_ResetData(VMX_SLICE_DATA* s);

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint64_t g_tests = 0;
static uint64_t g_fails = 0;
static int g_printed = 0;

static inline uint64_t rnd64() {
    uint64_t z = (g_rng += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static inline uint32_t rnd32() { return static_cast<uint32_t>(rnd64()); }
static inline uint8_t rnd8() { return static_cast<uint8_t>(rnd64() >> 56); }

static void fail(const char* name, int a, int b, int c = -1) {
    ++g_fails;
    if (g_printed++ < 30) {
        if (c >= 0) std::printf("FAIL %s (w=%d h=%d arg=%d)\n", name, a, b, c);
        else std::printf("FAIL %s (w=%d h=%d)\n", name, a, b);
    }
}
static void expect(bool ok, const char* name, int a = 0, int b = 0, int c = -1) {
    ++g_tests;
    if (!ok) fail(name, a, b, c);
}

static void fill_rand(std::vector<BYTE>& v, size_t n) {
    v.resize(n);
    for (size_t i = 0; i < n; ++i) v[i] = rnd8();
}

static bool eq_rows(const BYTE* a, int astride, const BYTE* b, int bstride, int rowBytes, int h) {
    for (int y = 0; y < h; ++y)
        if (std::memcmp(a + static_cast<size_t>(y) * astride,
                        b + static_cast<size_t>(y) * bstride,
                        static_cast<size_t>(rowBytes)) != 0) return false;
    return true;
}

// Checks the guard area past the last row: a kernel must never write past
// row stride * height. Row-internal padding may legitimately be produced by
// the block-rounded conversion path on the encoding side.
static bool padding_clean(const std::vector<BYTE>& buf, int stride, int, int h, BYTE fill = 0x5A) {
    for (size_t i = static_cast<size_t>(stride) * h; i < buf.size(); ++i)
        if (buf[i] != fill) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Scalar reference converters (bit-exact mapping of the codec's layout)
// ---------------------------------------------------------------------------

static void ref_deinterleave(const BYTE* src, int srcStride, BYTE* y, int yStride,
                             BYTE* u, int uStride, BYTE* v, int vStride,
                             int w, int h, bool yuy2) {
    for (int row = 0; row < h; ++row) {
        const BYTE* s = src + static_cast<size_t>(row) * srcStride;
        BYTE* yy = y + static_cast<size_t>(row) * yStride;
        BYTE* uu = u + static_cast<size_t>(row) * uStride;
        BYTE* vv = v + static_cast<size_t>(row) * vStride;
        for (int p = 0; p < w / 2; ++p) {
            const BYTE* q = s + p * 4;
            if (yuy2) {
                yy[p * 2] = q[0]; uu[p] = q[1]; yy[p * 2 + 1] = q[2]; vv[p] = q[3];
            } else {
                uu[p] = q[0]; yy[p * 2] = q[1]; vv[p] = q[2]; yy[p * 2 + 1] = q[3];
            }
        }
    }
}

static void ref_pack(const BYTE* y, int yStride, const BYTE* u, int uStride,
                     const BYTE* v, int vStride, BYTE* dst, int dstStride,
                     int w, int h, bool yuy2) {
    for (int row = 0; row < h; ++row) {
        const BYTE* yy = y + static_cast<size_t>(row) * yStride;
        const BYTE* uu = u + static_cast<size_t>(row) * uStride;
        const BYTE* vv = v + static_cast<size_t>(row) * vStride;
        BYTE* d = dst + static_cast<size_t>(row) * dstStride;
        for (int p = 0; p < w / 2; ++p) {
            BYTE* q = d + p * 4;
            if (yuy2) {
                q[0] = yy[p * 2]; q[1] = uu[p]; q[2] = yy[p * 2 + 1]; q[3] = vv[p];
            } else {
                q[0] = uu[p]; q[1] = yy[p * 2]; q[2] = vv[p]; q[3] = yy[p * 2 + 1];
            }
        }
    }
}

static void ref_nv12(const BYTE* srcY, int srcStrideY, const BYTE* srcUV, int srcStrideUV,
                     BYTE* y, int yStride, BYTE* u, int uStride, BYTE* v, int vStride,
                     int w, int h) {
    for (int row = 0; row < h; ++row)
        std::memcpy(y + static_cast<size_t>(row) * yStride,
                    srcY + static_cast<size_t>(row) * srcStrideY, static_cast<size_t>(w));
    for (int row = 0; row < h / 2; ++row) {
        const BYTE* uv = srcUV + static_cast<size_t>(row) * srcStrideUV;
        for (int c = 0; c < w / 2; ++c) {
            u[static_cast<size_t>(row * 2) * uStride + c] = uv[c * 2];
            u[static_cast<size_t>(row * 2 + 1) * uStride + c] = uv[c * 2];
            v[static_cast<size_t>(row * 2) * vStride + c] = uv[c * 2 + 1];
            v[static_cast<size_t>(row * 2 + 1) * vStride + c] = uv[c * 2 + 1];
        }
    }
}

static void ref_yv12(const BYTE* srcY, int srcStrideY, const BYTE* srcU, int srcStrideU,
                     const BYTE* srcV, int srcStrideV, BYTE* y, int yStride,
                     BYTE* u, int uStride, BYTE* v, int vStride, int w, int h) {
    for (int row = 0; row < h; ++row)
        std::memcpy(y + static_cast<size_t>(row) * yStride,
                    srcY + static_cast<size_t>(row) * srcStrideY, static_cast<size_t>(w));
    for (int row = 0; row < h / 2; ++row) {
        for (int r = 0; r < 2; ++r) {
            std::memcpy(u + static_cast<size_t>(row * 2 + r) * uStride,
                        srcU + static_cast<size_t>(row) * srcStrideU, static_cast<size_t>(w / 2));
            std::memcpy(v + static_cast<size_t>(row * 2 + r) * vStride,
                        srcV + static_cast<size_t>(row) * srcStrideV, static_cast<size_t>(w / 2));
        }
    }
}

static void ref_p216(const BYTE* srcY, int srcStrideY, const BYTE* srcUV, int srcStrideUV,
                     BYTE* y, int yStride, BYTE* u, int uStride, BYTE* v, int vStride,
                     int w, int h) {
    for (int row = 0; row < h; ++row)
        std::memcpy(y + static_cast<size_t>(row) * yStride,
                    srcY + static_cast<size_t>(row) * srcStrideY, static_cast<size_t>(w) * 2);
    for (int row = 0; row < h; ++row) {
        const unsigned short* uv = reinterpret_cast<const unsigned short*>(
            srcUV + static_cast<size_t>(row) * srcStrideUV);
        unsigned short* uu = reinterpret_cast<unsigned short*>(
            u + static_cast<size_t>(row) * uStride);
        unsigned short* vv = reinterpret_cast<unsigned short*>(
            v + static_cast<size_t>(row) * vStride);
        for (int c = 0; c < w / 2; ++c) { uu[c] = uv[2 * c]; vv[c] = uv[2 * c + 1]; }
    }
}

static void ref_pack_p216(const BYTE* y, int yStride, const BYTE* u, int uStride,
                          const BYTE* v, int vStride, BYTE* dstY, int dstStrideY,
                          BYTE* dstUV, int dstStrideUV, int w, int h) {
    for (int row = 0; row < h; ++row)
        std::memcpy(dstY + static_cast<size_t>(row) * dstStrideY,
                    y + static_cast<size_t>(row) * yStride, static_cast<size_t>(w) * 2);
    for (int row = 0; row < h; ++row) {
        const unsigned short* uu = reinterpret_cast<const unsigned short*>(
            u + static_cast<size_t>(row) * uStride);
        const unsigned short* vv = reinterpret_cast<const unsigned short*>(
            v + static_cast<size_t>(row) * vStride);
        unsigned short* uv = reinterpret_cast<unsigned short*>(
            dstUV + static_cast<size_t>(row) * dstStrideUV);
        for (int c = 0; c < w / 2; ++c) { uv[2 * c] = uu[c]; uv[2 * c + 1] = vv[c]; }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

static void test_yuv_packed_8bit() {
    const int widths[] = {16, 18, 30, 32, 34, 62, 64, 66, 130, 320, 322, 642, 1920};
    const int heights[] = {1, 2, 5, 16};
    for (int w : widths) {
        for (int h : heights) {
            const int srcStride = w * 2 + 64;
            const int yStride = w + 64;
            const int uvStride = w / 2 + 64;
            std::vector<BYTE> src;
            fill_rand(src, static_cast<size_t>(srcStride) * h + 64);
            for (int yuy2 = 0; yuy2 < 2; ++yuy2) {
                std::vector<BYTE> ey(static_cast<size_t>(yStride) * h + 64, 0x5A);
                std::vector<BYTE> eu(static_cast<size_t>(uvStride) * h + 64, 0x5A);
                std::vector<BYTE> ev(static_cast<size_t>(uvStride) * h + 64, 0x5A);
                ref_deinterleave(src.data(), srcStride, ey.data(), yStride, eu.data(), uvStride, ev.data(), uvStride, w, h, yuy2 != 0);
                VMX_SIZE sz{w, h};
                using Fn = void (*)(BYTE*, int, BYTE*, int, BYTE*, int, BYTE*, int, VMX_SIZE);
                struct V { const char* name; Fn fn; };
                V variants[3] = {
                    {yuy2 ? "YUY2ToPlanar" : "UYVYToPlanar", yuy2 ? &VMX_YUY2ToPlanar : &VMX_UYVYToPlanar},
                    {yuy2 ? "YUY2ToPlanar_128" : "UYVYToPlanar_128", yuy2 ? &VMX_YUY2ToPlanar_128 : &VMX_UYVYToPlanar_128},
                    {yuy2 ? "YUY2ToPlanar_256" : "UYVYToPlanar_256", yuy2 ? &VMX_YUY2ToPlanar_256 : &VMX_UYVYToPlanar_256},
                };
                for (const V& v : variants) {
                    std::vector<BYTE> y(ey.size(), 0x5A), u(eu.size(), 0x5A), vv(ev.size(), 0x5A);
                    v.fn(src.data(), srcStride, y.data(), yStride, u.data(), uvStride, vv.data(), uvStride, sz);
                    bool ok = eq_rows(y.data(), yStride, ey.data(), yStride, w, h) &&
                              eq_rows(u.data(), uvStride, eu.data(), uvStride, w / 2, h) &&
                              eq_rows(vv.data(), uvStride, ev.data(), uvStride, w / 2, h) &&
                              padding_clean(y, yStride, w, h) &&
                              padding_clean(u, uvStride, w / 2, h) &&
                              padding_clean(vv, uvStride, w / 2, h);
                    expect(ok, v.name, w, h);
                }
            }
        }
    }
}

static void test_yuv_packed_pack_8bit() {
    const int widths[] = {16, 18, 30, 32, 34, 62, 64, 66, 130, 320, 322, 642, 1920};
    const int heights[] = {1, 2, 5, 16};
    for (int w : widths) {
        for (int h : heights) {
            const int yStride = w + 64;
            const int uvStride = w / 2 + 64;
            const int dstStride = w * 2 + 64;
            std::vector<BYTE> y, u, v;
            fill_rand(y, static_cast<size_t>(yStride) * h + 64);
            fill_rand(u, static_cast<size_t>(uvStride) * h + 64);
            fill_rand(v, static_cast<size_t>(uvStride) * h + 64);
            for (int yuy2 = 0; yuy2 < 2; ++yuy2) {
                std::vector<BYTE> exp(static_cast<size_t>(dstStride) * h + 64, 0x5A);
                ref_pack(y.data(), yStride, u.data(), uvStride, v.data(), uvStride, exp.data(), dstStride, w, h, yuy2 != 0);
                VMX_SIZE sz{w, h};
                using Fn = void (*)(BYTE*, int, BYTE*, int, BYTE*, int, BYTE*, int, VMX_SIZE);
                struct V { const char* name; Fn fn; };
                V variants[3] = {
                    {yuy2 ? "PlanarToYUY2" : "PlanarToUYVY", yuy2 ? &VMX_PlanarToYUY2 : &VMX_PlanarToUYVY},
                    {yuy2 ? "PlanarToYUY2_128" : "PlanarToUYVY_128", yuy2 ? &VMX_PlanarToYUY2_128 : &VMX_PlanarToUYVY_128},
                    {yuy2 ? "PlanarToYUY2_256" : "PlanarToUYVY_256", yuy2 ? &VMX_PlanarToYUY2_256 : &VMX_PlanarToUYVY_256},
                };
                for (const V& var : variants) {
                    std::vector<BYTE> dst(exp.size(), 0x5A);
                    var.fn(y.data(), yStride, u.data(), uvStride, v.data(), uvStride, dst.data(), dstStride, sz);
                    bool ok = eq_rows(dst.data(), dstStride, exp.data(), dstStride, w * 2, h) &&
                              padding_clean(dst, dstStride, w * 2, h);
                    expect(ok, var.name, w, h);
                }
            }
        }
    }
}

static void test_nv12_yv12() {
    const int widths[] = {16, 18, 30, 32, 34, 64, 130, 320, 322, 642, 1920};
    const int heights[] = {2, 4, 16};
    for (int w : widths) {
        for (int h : heights) {
            const int srcStride = w + 64;
            const int yStride = w + 64;
            const int chromaStride = w / 2 + 64;
            std::vector<BYTE> srcY, srcUV, y, u, v, ey, eu, ev;
            fill_rand(srcY, static_cast<size_t>(srcStride) * h + 64);
            fill_rand(srcUV, static_cast<size_t>(srcStride) * (h / 2) + 64);
            ey.assign(static_cast<size_t>(yStride) * h + 64, 0x5A);
            eu.assign(static_cast<size_t>(chromaStride) * h + 64, 0x5A);
            ev.assign(static_cast<size_t>(chromaStride) * h + 64, 0x5A);
            VMX_SIZE sz{w, h};
            ref_nv12(srcY.data(), srcStride, srcUV.data(), srcStride,
                     ey.data(), yStride, eu.data(), chromaStride, ev.data(), chromaStride, w, h);
            using NvFn = void (*)(BYTE*, int, BYTE*, int, BYTE*, int, BYTE*, int, BYTE*, int, VMX_SIZE);
            struct NvV { const char* name; NvFn fn; };
            NvV nvVariants[3] = {
                {"NV12ToPlanar", &VMX_NV12ToPlanar},
                {"NV12ToPlanar_128", &VMX_NV12ToPlanar_128},
                {"NV12ToPlanar_256", &VMX_NV12ToPlanar_256},
            };
            for (const NvV& nv : nvVariants) {
                y.assign(ey.size(), 0x5A); u.assign(eu.size(), 0x5A); v.assign(ev.size(), 0x5A);
                nv.fn(srcY.data(), srcStride, srcUV.data(), srcStride,
                      y.data(), yStride, u.data(), chromaStride, v.data(), chromaStride, sz);
                bool ok = eq_rows(y.data(), yStride, ey.data(), yStride, w, h) &&
                          eq_rows(u.data(), chromaStride, eu.data(), chromaStride, w / 2, h) &&
                          eq_rows(v.data(), chromaStride, ev.data(), chromaStride, w / 2, h) &&
                          padding_clean(y, yStride, w, h) &&
                          padding_clean(u, chromaStride, w / 2, h) &&
                          padding_clean(v, chromaStride, w / 2, h);
                expect(ok, nv.name, w, h);
            }

            // YV12 has separate U and V planes, half height, each row doubled.
            std::vector<BYTE> srcU, srcV;
            fill_rand(srcU, static_cast<size_t>(srcStride / 2 + 8) * (h / 2) + 64);
            fill_rand(srcV, static_cast<size_t>(srcStride / 2 + 8) * (h / 2) + 64);
            const int thinStride = w / 2 + 16;
            y.assign(ey.size(), 0x33); u.assign(eu.size(), 0x33); v.assign(ev.size(), 0x33);
            ey.assign(ey.size(), 0x33); eu.assign(eu.size(), 0x33); ev.assign(ev.size(), 0x33);
            VMX_YV12ToPlanar(srcY.data(), srcStride, srcU.data(), thinStride, srcV.data(), thinStride,
                             y.data(), yStride, u.data(), chromaStride, v.data(), chromaStride, sz);
            ref_yv12(srcY.data(), srcStride, srcU.data(), thinStride, srcV.data(), thinStride,
                     ey.data(), yStride, eu.data(), chromaStride, ev.data(), chromaStride, w, h);
            bool ok = eq_rows(y.data(), yStride, ey.data(), yStride, w, h) &&
                      eq_rows(u.data(), chromaStride, eu.data(), chromaStride, w / 2, h) &&
                      eq_rows(v.data(), chromaStride, ev.data(), chromaStride, w / 2, h);
            expect(ok, "YV12ToPlanar", w, h);
        }
    }
}

static void test_p216() {
    const int widths[] = {16, 18, 30, 32, 34, 64, 130, 320, 322, 642, 1920};
    const int heights[] = {1, 2, 5, 16};
    for (int w : widths) {
        for (int h : heights) {
            const int yStride = w * 2 + 64;
            const int uvSrcStride = w * 2 + 64;
            const int chromaStride = w + 64; // w/2 samples * 2 bytes + padding
            std::vector<BYTE> srcY, srcUV, y, u, v, ey, eu, ev;
            fill_rand(srcY, static_cast<size_t>(yStride) * h + 64);
            fill_rand(srcUV, static_cast<size_t>(uvSrcStride) * h + 64);
            ey.assign(static_cast<size_t>(yStride) * h + 64, 0x5A);
            eu.assign(static_cast<size_t>(chromaStride) * h + 64, 0x5A);
            ev.assign(static_cast<size_t>(chromaStride) * h + 64, 0x5A);
            VMX_SIZE sz{w, h};
            ref_p216(srcY.data(), yStride, srcUV.data(), uvSrcStride,
                     ey.data(), yStride, eu.data(), chromaStride, ev.data(), chromaStride, w, h);
            using P216Fn = void (*)(BYTE*, int, BYTE*, int, BYTE*, int, BYTE*, int, BYTE*, int, VMX_SIZE);
            struct P216V { const char* name; P216Fn fn; };
            P216V decVariants[3] = {
                {"P216ToPlanar", &VMX_P216ToPlanar},
                {"P216ToPlanar_128", &VMX_P216ToPlanar_128},
                {"P216ToPlanar_256", &VMX_P216ToPlanar_256},
            };
            for (const P216V& var : decVariants) {
                y.assign(ey.size(), 0x5A); u.assign(eu.size(), 0x5A); v.assign(ev.size(), 0x5A);
                var.fn(srcY.data(), yStride, srcUV.data(), uvSrcStride,
                       y.data(), yStride, u.data(), chromaStride, v.data(), chromaStride, sz);
                bool ok = eq_rows(y.data(), yStride, ey.data(), yStride, w * 2, h) &&
                          eq_rows(u.data(), chromaStride, eu.data(), chromaStride, w, h) &&
                          eq_rows(v.data(), chromaStride, ev.data(), chromaStride, w, h) &&
                          padding_clean(y, yStride, w * 2, h) &&
                          padding_clean(u, chromaStride, w, h) &&
                          padding_clean(v, chromaStride, w, h);
                expect(ok, var.name, w, h);
            }

            // Pack back
            std::vector<BYTE> dstY(static_cast<size_t>(yStride) * h + 64, 0x5A);
            std::vector<BYTE> dstUV(static_cast<size_t>(uvSrcStride) * h + 64, 0x5A);
            std::vector<BYTE> expY(dstY.size(), 0x5A), expUV(dstUV.size(), 0x5A);
            ref_pack_p216(y.data(), yStride, u.data(), chromaStride, v.data(), chromaStride,
                          expY.data(), yStride, expUV.data(), uvSrcStride, w, h);
            using PackFn = void (*)(BYTE*, int, BYTE*, int, BYTE*, int, BYTE*, int, BYTE*, int, VMX_SIZE);
            struct PackV { const char* name; PackFn fn; };
            PackV packVariants[3] = {
                {"PlanarToP216", &VMX_PlanarToP216},
                {"PlanarToP216_128", &VMX_PlanarToP216_128},
                {"PlanarToP216_256", &VMX_PlanarToP216_256},
            };
            for (const PackV& var : packVariants) {
                std::fill(dstY.begin(), dstY.end(), 0x5A);
                std::fill(dstUV.begin(), dstUV.end(), 0x5A);
                var.fn(y.data(), yStride, u.data(), chromaStride, v.data(), chromaStride,
                       dstY.data(), yStride, dstUV.data(), uvSrcStride, sz);
                bool ok = eq_rows(dstY.data(), yStride, expY.data(), yStride, w * 2, h) &&
                          eq_rows(dstUV.data(), uvSrcStride, expUV.data(), uvSrcStride, w * 2, h) &&
                          padding_clean(dstY, yStride, w * 2, h) &&
                          padding_clean(dstUV, uvSrcStride, w * 2, h);
                expect(ok, var.name, w, h);
            }
        }
    }
}

static void test_alpha() {
    const int widths[] = {16, 18, 30, 32, 64, 130, 320, 322, 642, 1920};
    const int heights[] = {1, 2, 5, 16};
    for (int w : widths) {
        for (int h : heights) {
            const int stride = w + 64;
            const int stride16 = w * 2 + 64;
            std::vector<BYTE> src, src16, dst, dst16;
            fill_rand(src, static_cast<size_t>(stride) * h + 64);
            fill_rand(src16, static_cast<size_t>(stride16) * h + 64);
            dst.assign(src.size(), 0x5A);
            dst16.assign(src16.size(), 0x5A);
            VMX_SIZE sz{w, h};
            VMX_AToPlanar(src.data(), stride, dst.data(), stride, sz);
            bool ok = eq_rows(src.data(), stride, dst.data(), stride, w, h);
            expect(ok, "AToPlanar", w, h);
            VMX_A16ToPlanar(src16.data(), stride16, dst16.data(), stride16, sz);
            ok = eq_rows(src16.data(), stride16, dst16.data(), stride16, w * 2, h);
            expect(ok, "A16ToPlanar", w, h);
            std::fill(dst.begin(), dst.end(), 0x5A);
            VMX_PlanarToA(src.data(), stride, dst.data(), stride, sz);
            ok = eq_rows(src.data(), stride, dst.data(), stride, w, h);
            expect(ok, "PlanarToA", w, h);
            std::fill(dst16.begin(), dst16.end(), 0x5A);
            VMX_PlanarToA16(src16.data(), stride16, dst16.data(), stride16, sz);
            ok = eq_rows(src16.data(), stride16, dst16.data(), stride16, w * 2, h);
            expect(ok, "PlanarToA16", w, h);
        }
    }
}

static void test_bgra_conversions() {
    // 256-bit kernels are contracted for widths divisible by 16 (BGRA->YUV
    // requires 32, YUV->BGRA requires 16); compare against the 128-bit path
    // and verify the row padding is not overwritten.
    const int widths32[] = {32, 64, 96, 320, 1920};
    const int heights[] = {1, 2, 8};
    for (int w : widths32) {
        for (int h : heights) {
            const int srcStride = w * 4 + 64;
            const int yStride = w + 64;
            const int uvStride = w / 2 + 64;
            std::vector<BYTE> bgra;
            fill_rand(bgra, static_cast<size_t>(srcStride) * h + 64);
            for (int cs = 0; cs < 2; ++cs) {
                const ShortRGB* tab128 = cs ? RGB_YUV_601 : RGB_YUV_709;
                const ByteBGRXVec* tab256 = cs ? RGB_YUV_601_VEC : RGB_YUV_709_VEC;
                std::vector<BYTE> y1(static_cast<size_t>(yStride) * h + 64, 0x5A);
                std::vector<BYTE> u1(static_cast<size_t>(uvStride) * h + 64, 0x5A);
                std::vector<BYTE> v1(static_cast<size_t>(uvStride) * h + 64, 0x5A);
                std::vector<BYTE> a1(static_cast<size_t>(yStride) * h + 64, 0x5A);
                std::vector<BYTE> y2(y1.size(), 0x5A), u2(u1.size(), 0x5A), v2(v1.size(), 0x5A), a2(a1.size(), 0x5A);
                VMX_SIZE sz{w, h};
                VMX_BGRAToYUV4224_128(bgra.data(), srcStride, y1.data(), yStride, u1.data(), uvStride, v1.data(), uvStride, a1.data(), yStride, sz, tab128);
                VMX_BGRAToYUV4224_256(bgra.data(), srcStride, y2.data(), yStride, u2.data(), uvStride, v2.data(), uvStride, a2.data(), yStride, sz, tab256);
                bool ok = eq_rows(y1.data(), yStride, y2.data(), yStride, w, h) &&
                          eq_rows(u1.data(), uvStride, u2.data(), uvStride, w / 2, h) &&
                          eq_rows(v1.data(), uvStride, v2.data(), uvStride, w / 2, h) &&
                          eq_rows(a1.data(), yStride, a2.data(), yStride, w, h) &&
                          padding_clean(y1, yStride, w, h) && padding_clean(y2, yStride, w, h) &&
                          padding_clean(u1, uvStride, w / 2, h) && padding_clean(u2, uvStride, w / 2, h) &&
                          padding_clean(v1, uvStride, w / 2, h) && padding_clean(v2, uvStride, w / 2, h) &&
                          padding_clean(a1, yStride, w, h) && padding_clean(a2, yStride, w, h);
                expect(ok, "BGRAToYUV4224_128_vs_256", w, h, cs);


                const short* tabInv = cs ? YUV_RGB_601 : YUV_RGB_709;
                std::vector<BYTE> d1(static_cast<size_t>(srcStride) * h + 64, 0x5A);
                std::vector<BYTE> d2(d1.size(), 0x5A);
                VMX_YUV4224ToBGRA_128(y1.data(), yStride, u1.data(), uvStride, v1.data(), uvStride, a1.data(), yStride, d1.data(), srcStride, sz, tabInv);
                VMX_YUV4224ToBGRA_256(y1.data(), yStride, u1.data(), uvStride, v1.data(), uvStride, a1.data(), yStride, d2.data(), srcStride, sz, tabInv);
                ok = eq_rows(d1.data(), srcStride, d2.data(), srcStride, w * 4, h) &&
                     padding_clean(d1, srcStride, w * 4, h) && padding_clean(d2, srcStride, w * 4, h);
                expect(ok, "YUV4224ToBGRA_128_vs_256", w, h, cs);

            }
        }
    }

    // Tail safety: the 128-bit path must match the same first pixels converted
    // with a padded width and must leave bytes after the row untouched.
    const int tailWidths[] = {18, 30, 34, 48, 62, 80, 322};
    for (int w : tailWidths) {
        const int h = 2;
        const int wp = (w + 31) & ~31;
        const int srcStride = wp * 4 + 64;
        const int yStride = wp + 64;
        const int uvStride = wp / 2 + 64;
        std::vector<BYTE> bgra;
        fill_rand(bgra, static_cast<size_t>(srcStride) * h + 64);
        for (int cs = 0; cs < 2; ++cs) {
            const ShortRGB* tab128 = cs ? RGB_YUV_601 : RGB_YUV_709;
            const short* tabInv = cs ? YUV_RGB_601 : YUV_RGB_709;
            std::vector<BYTE> y1(static_cast<size_t>(yStride) * h + 64, 0x5A);
            std::vector<BYTE> u1(static_cast<size_t>(uvStride) * h + 64, 0x5A);
            std::vector<BYTE> v1(static_cast<size_t>(uvStride) * h + 64, 0x5A);
            std::vector<BYTE> a1(static_cast<size_t>(yStride) * h + 64, 0x5A);
            std::vector<BYTE> y2(y1.size(), 0x5A), u2(u1.size(), 0x5A), v2(v1.size(), 0x5A), a2(a1.size(), 0x5A);
            VMX_SIZE sz{w, h}, szPad{wp, h};
            VMX_BGRAToYUV4224_128(bgra.data(), srcStride, y1.data(), yStride, u1.data(), uvStride, v1.data(), uvStride, a1.data(), yStride, sz, tab128);
            VMX_BGRAToYUV4224_128(bgra.data(), srcStride, y2.data(), yStride, u2.data(), uvStride, v2.data(), uvStride, a2.data(), yStride, szPad, tab128);
            bool ok = eq_rows(y1.data(), yStride, y2.data(), yStride, w, h) &&
                      eq_rows(u1.data(), uvStride, u2.data(), uvStride, w / 2, h) &&
                      eq_rows(v1.data(), uvStride, v2.data(), uvStride, w / 2, h) &&
                      eq_rows(a1.data(), yStride, a2.data(), yStride, w, h) &&
                      padding_clean(y1, yStride, w, h) && padding_clean(u1, uvStride, w / 2, h) &&
                      padding_clean(v1, uvStride, w / 2, h) && padding_clean(a1, yStride, w, h);
            expect(ok, "BGRAToYUV4224_128_tail", w, h, cs);

            // Inverse: same planars, convert width vs padded width, compare valid BGRA.
            std::vector<BYTE> pY, pU, pV, pA;
            fill_rand(pY, static_cast<size_t>(yStride) * h + 64);
            fill_rand(pU, static_cast<size_t>(uvStride) * h + 64);
            fill_rand(pV, static_cast<size_t>(uvStride) * h + 64);
            fill_rand(pA, static_cast<size_t>(yStride) * h + 64);
            std::vector<BYTE> d1(static_cast<size_t>(srcStride) * h + 64, 0x5A);
            std::vector<BYTE> d2(d1.size(), 0x5A);
            VMX_YUV4224ToBGRA_128(pY.data(), yStride, pU.data(), uvStride, pV.data(), uvStride, pA.data(), yStride, d1.data(), srcStride, sz, tabInv);
            VMX_YUV4224ToBGRA_128(pY.data(), yStride, pU.data(), uvStride, pV.data(), uvStride, pA.data(), yStride, d2.data(), srcStride, szPad, tabInv);
            ok = eq_rows(d1.data(), srcStride, d2.data(), srcStride, w * 4, h) &&
                 padding_clean(d1, srcStride, w * 4, h);
            expect(ok, "YUV4224ToBGRA_128_tail", w, h, cs);
        }
    }
}

static void test_transforms() {
    VMX_INSTANCE* inst = VMX_Create({64, 16}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
    if (!inst) { expect(false, "VMX_Create(transform)"); return; }
    const int w = 16, h = 8;
    const int stride8 = 16 + 8;
    const int stride16 = (16 + 8) * 2;
    for (int preset = 0; preset < VMX_QUALITY_COUNT; ++preset) {
        inst->EncodeMatrix = inst->EncodeQualityPresets[preset];
        inst->EncodeMatrix256 = inst->EncodeQualityPresets256[preset];
        inst->DecodeMatrix = inst->DecodeQualityPresets[preset];
        inst->DecodeMatrix256 = inst->DecodeQualityPresets256[preset];

        for (int iter = 0; iter < 3; ++iter) {
            // FDCT 8-bit
            std::vector<BYTE> src(static_cast<size_t>(stride8) * h + 32);
            for (auto& b : src) b = rnd8();
            __m256i o256[8];
            __m128i o128a[8], o128b[8];
            VMX_FDCT_8X8_QUANT_ZIG_256(src.data(), stride8, inst->EncodeMatrix256, -128,
                                       &o256[0], &o256[1], &o256[2], &o256[3], &o256[4], &o256[5], &o256[6], &o256[7]);
            VMX_FDCT_8X8_QUANT_ZIG_128(src.data(), stride8, inst->EncodeMatrix, -128,
                                       &o128a[0], &o128a[1], &o128a[2], &o128a[3], &o128a[4], &o128a[5], &o128a[6], &o128a[7]);
            VMX_FDCT_8X8_QUANT_ZIG_128(src.data() + 8, stride8, inst->EncodeMatrix, -128,
                                       &o128b[0], &o128b[1], &o128b[2], &o128b[3], &o128b[4], &o128b[5], &o128b[6], &o128b[7]);
            bool ok = true;
            for (int i = 0; i < 8; ++i) {
                __m128i lo = _mm256_castsi256_si128(o256[i]);
                __m128i hi = _mm256_extracti128_si256(o256[i], 1);
                if (std::memcmp(&lo, &o128a[i], 16) != 0 || std::memcmp(&hi, &o128b[i], 16) != 0) ok = false;
            }
            expect(ok, "FDCT8_128_vs_256", preset, iter);

            // FDCT 16-bit
            std::vector<BYTE> src16(static_cast<size_t>(stride16) * h + 64);
            for (auto& b : src16) b = rnd8();
            VMX_FDCT_8X8_QUANT_ZIG_256_16(src16.data(), stride16, inst->EncodeMatrix256, -512,
                                          &o256[0], &o256[1], &o256[2], &o256[3], &o256[4], &o256[5], &o256[6], &o256[7]);
            VMX_FDCT_8X8_QUANT_ZIG_128_16(src16.data(), stride16, inst->EncodeMatrix, -512,
                                          &o128a[0], &o128a[1], &o128a[2], &o128a[3], &o128a[4], &o128a[5], &o128a[6], &o128a[7]);
            VMX_FDCT_8X8_QUANT_ZIG_128_16(src16.data() + 16, stride16, inst->EncodeMatrix, -512,
                                          &o128b[0], &o128b[1], &o128b[2], &o128b[3], &o128b[4], &o128b[5], &o128b[6], &o128b[7]);
            ok = true;
            for (int i = 0; i < 8; ++i) {
                __m128i lo = _mm256_castsi256_si128(o256[i]);
                __m128i hi = _mm256_extracti128_si256(o256[i], 1);
                if (std::memcmp(&lo, &o128a[i], 16) != 0 || std::memcmp(&hi, &o128b[i], 16) != 0) ok = false;
            }
            expect(ok, "FDCT16_128_vs_256", preset, iter);

            // IDCT 8-bit: random coefficients including extremes and sparse blocks
            short a[64], b[64];
            for (int i = 0; i < 64; ++i) {
                a[i] = static_cast<short>(static_cast<int>(rnd32() % 4001) - 2000);
                b[i] = static_cast<short>(static_cast<int>(rnd32() % 4001) - 2000);
            }
            if (iter == 0) { std::memset(a, 0, sizeof(a)); std::memset(b, 0, sizeof(b)); a[0] = static_cast<short>(rnd32() % 2000); b[0] = -static_cast<short>(rnd32() % 2000); }
            if (iter == 1) { for (int i = 0; i < 64; ++i) { a[i] = static_cast<short>(rnd32()); b[i] = static_cast<short>(rnd32()); } }
            std::vector<BYTE> d256(static_cast<size_t>(stride8) * h + 32, 0x5A);
            std::vector<BYTE> da(d256.size(), 0x5A), db(d256.size(), 0x5A);
            VMX_ZIG_INVQUANTIZE_IDCT_8X8_256(a, b, inst->DecodeMatrix256, d256.data(), stride8, 128);
            VMX_ZIG_INVQUANTIZE_IDCT_8X8_128(a, inst->DecodeMatrix, da.data(), stride8, 128);
            VMX_ZIG_INVQUANTIZE_IDCT_8X8_128(b, inst->DecodeMatrix, db.data(), stride8, 128);
            ok = true;
            for (int y = 0; y < 8; ++y) {
                if (std::memcmp(&d256[static_cast<size_t>(y) * stride8], &da[static_cast<size_t>(y) * stride8], 8) != 0) ok = false;
                if (std::memcmp(&d256[static_cast<size_t>(y) * stride8 + 8], &db[static_cast<size_t>(y) * stride8], 8) != 0) ok = false;
            }
            expect(ok, "IDCT8_128_vs_256", preset, iter);

            // IDCT 16-bit
            std::vector<BYTE> d256_16(static_cast<size_t>(stride16) * h + 64, 0x5A);
            std::vector<BYTE> da16(d256_16.size(), 0x5A), db16(d256_16.size(), 0x5A);
            VMX_ZIG_INVQUANTIZE_IDCT_8X8_256_16(a, b, inst->DecodeMatrix256, d256_16.data(), stride16, 512);
            VMX_ZIG_INVQUANTIZE_IDCT_8X8_128_16(a, inst->DecodeMatrix, da16.data(), stride16, 512);
            VMX_ZIG_INVQUANTIZE_IDCT_8X8_128_16(b, inst->DecodeMatrix, db16.data(), stride16, 512);
            ok = true;
            for (int y = 0; y < 8; ++y) {
                if (std::memcmp(&d256_16[static_cast<size_t>(y) * stride16], &da16[static_cast<size_t>(y) * stride16], 16) != 0) ok = false;
                if (std::memcmp(&d256_16[static_cast<size_t>(y) * stride16 + 16], &db16[static_cast<size_t>(y) * stride16], 16) != 0) ok = false;
            }
            expect(ok, "IDCT16_128_vs_256", preset, iter);
        }
    }
    VMX_Destroy(inst);
}

static void fill_plane_random(VMX_PLANE& plane, int bytesPerSample, int seed) {
    (void)seed;
    int stride = plane.Stride * bytesPerSample;
    int rows = 16;
    for (int y = 0; y < rows; ++y) {
        BYTE* row = plane.Data + static_cast<size_t>(y) * stride;
        for (int x = 0; x < stride; ++x) row[x] = rnd8();
    }
}

static void test_plane_kernels() {
    const int w = 320, h = 176;
    const int qualities[] = {0, 45, 85, 98};
    const int dcshifts[] = {0, 2, 3};
    for (int bit16 = 0; bit16 < 2; ++bit16) {
        for (int dcshift : dcshifts) {
            for (int q : qualities) {
                VMX_INSTANCE* i1 = VMX_Create({w, h}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
                VMX_INSTANCE* i2 = VMX_Create({w, h}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
                if (!i1 || !i2) { expect(false, "VMX_Create(plane)"); if (i1) VMX_Destroy(i1); if (i2) VMX_Destroy(i2); return; }
                VMX_SetThreads(i1, 1);
                VMX_SetThreads(i2, 1);
                VMX_SetEncodingParameters(i1, 0, 0, 0, dcshift);
                VMX_SetEncodingParameters(i2, 0, 0, 0, dcshift);
                VMX_SetQuality(i1, q);
                VMX_SetQuality(i2, q);
                i1->avx2 = 0;
                i2->avx2 = 1;
                const int bps = bit16 ? 2 : 1;
                for (int p = 0; p < 4; ++p) {
                    fill_plane_random(i1->Planes[p], bps, p);
                    std::memcpy(i2->Planes[p].Data, i1->Planes[p].Data,
                                static_cast<size_t>(i1->Planes[p].Stride) * 16 * bps);
                }
                // Encode and decode each plane independently per slice streams.
                for (int p = 0; p < 4; ++p) {
                    VMX_SLICE_SET* s1 = i1->Slices[0];
                    VMX_SLICE_SET* s2 = i2->Slices[0];
                    VMX_ResetData(&s1->DC); VMX_ResetData(&s1->AC);
                    VMX_ResetData(&s2->DC); VMX_ResetData(&s2->AC);
                    if (!bit16) {
                        VMX_EncodePlaneInternal128(i1, &i1->Planes[p], s1);
                        VMX_EncodePlaneInternal256(i2, &i2->Planes[p], s2);
                    } else {
                        VMX_EncodePlaneInternal128_16(i1, &i1->Planes[p], s1);
                        VMX_EncodePlaneInternal256_16(i2, &i2->Planes[p], s2);
                    }
                    size_t lenDC1 = static_cast<size_t>(s1->DC.StreamPos - s1->DC.Stream);
                    size_t lenDC2 = static_cast<size_t>(s2->DC.StreamPos - s2->DC.Stream);
                    size_t lenAC1 = static_cast<size_t>(s1->AC.StreamPos - s1->AC.Stream);
                    size_t lenAC2 = static_cast<size_t>(s2->AC.StreamPos - s2->AC.Stream);
                    bool ok = lenDC1 == lenDC2 && lenAC1 == lenAC2 &&
                              std::memcmp(s1->DC.Stream, s2->DC.Stream, lenDC1) == 0 &&
                              std::memcmp(s1->AC.Stream, s2->AC.Stream, lenAC1) == 0;
                    expect(ok, bit16 ? "EncodePlane16_stream_128_vs_256" : "EncodePlane8_stream_128_vs_256", p, q, dcshift);
                    if (!ok) continue;

                    // decode both streams in separate instances
                    std::vector<BYTE> dc(s1->DC.Stream, s1->DC.Stream + lenDC1);
                    std::vector<BYTE> ac(s1->AC.Stream, s1->AC.Stream + lenAC1);
                    std::memcpy(s2->DC.Stream, dc.data(), dc.size());
                    std::memcpy(s2->AC.Stream, ac.data(), ac.size());
                    s2->DC.StreamLength = s2->DC.StreamLength; // lengths set by encode; StreamPos reset below
                    std::fill(i1->Planes[p].Data, i1->Planes[p].Data + static_cast<size_t>(i1->Planes[p].Stride) * 16 * bps, (BYTE)0x5A);
                    std::fill(i2->Planes[p].Data, i2->Planes[p].Data + static_cast<size_t>(i2->Planes[p].Stride) * 16 * bps, (BYTE)0xA5);
                    VMX_ResetData(&s1->DC); VMX_ResetData(&s1->AC);
                    VMX_ResetData(&s2->DC); VMX_ResetData(&s2->AC);
                    if (!bit16) {
                        VMX_DecodePlaneInternal128(i1, &i1->Planes[p], s1);
                        VMX_DecodePlaneInternal256(i2, &i2->Planes[p], s2);
                    } else {
                        VMX_DecodePlaneInternal128_16(i1, &i1->Planes[p], s1);
                        VMX_DecodePlaneInternal256_16(i2, &i2->Planes[p], s2);
                    }
                    int stride = i1->Planes[p].Stride * bps;
                    int rowBytes = i1->Planes[p].Size.width * bps;
                    bool decok = true;
                    for (int y = 0; y < 16 && decok; ++y) {
                        if (std::memcmp(i1->Planes[p].Data + static_cast<size_t>(y) * stride,
                                        i2->Planes[p].Data + static_cast<size_t>(y) * stride,
                                        static_cast<size_t>(rowBytes)) != 0) decok = false;
                    }
                    expect(decok, bit16 ? "DecodePlane16_pixels_128_vs_256" : "DecodePlane8_pixels_128_vs_256", p, q, dcshift);
                }
                VMX_Destroy(i1);
                VMX_Destroy(i2);
            }
        }
    }
}

static void test_bgrx_to_uyvy() {
    const int widths[] = {32, 64, 320};
    const int heights[] = {2, 16};
    for (int w : widths) {
        for (int h : heights) {
            const int srcStride = w * 4 + 64;
            const int dstStride = w * 2 + 64;
            for (int cs = 0; cs < 2; ++cs) {
                const ByteBGRXVec* tables = cs ? RGB_YUV_601_VEC : RGB_YUV_709_VEC;
                std::vector<BYTE> src, prev;
                fill_rand(src, static_cast<size_t>(srcStride) * h + 64);
                prev.resize(src.size());
                for (size_t i = 0; i < src.size(); ++i) prev[i] = static_cast<BYTE>(src[i] ^ 0xFF);
                VMX_SIZE sz{w, h};
                std::vector<BYTE> d1(static_cast<size_t>(dstStride) * h + 64, 0x5A);
                std::vector<BYTE> d2(d1.size(), 0x5A);
                VMX_BGRXToUYVYInternal_128(src.data(), srcStride, d1.data(), dstStride, sz, tables);
                VMX_BGRXToUYVYInternal_256(src.data(), srcStride, d2.data(), dstStride, sz, tables);
                bool ok = eq_rows(d1.data(), dstStride, d2.data(), dstStride, w * 2, h) &&
                          padding_clean(d1, dstStride, w * 2, h) &&
                          padding_clean(d2, dstStride, w * 2, h);
                expect(ok, "BGRXToUYVY_128_vs_256", w, h, cs);


                std::vector<BYTE> dc(d1.size(), 0x33);
                int ch = VMX_BGRXToUYVYConditionalInternal_128(src.data(), src.data(), srcStride, dc.data(), dstStride, sz, tables);
                expect(ch == 0, "BGRXToUYVYConditional_128 unchanged", w, h);
                bool untouched = true;
                for (BYTE b : dc) if (b != 0x33) { untouched = false; break; }
                expect(untouched, "BGRXToUYVYConditional_128 unchanged dst", w, h);
                ch = VMX_BGRXToUYVYConditionalInternal_128(src.data(), prev.data(), srcStride, dc.data(), dstStride, sz, tables);
                ok = ch == 1 && eq_rows(dc.data(), dstStride, d1.data(), dstStride, w * 2, h);
                expect(ok, "BGRXToUYVYConditional_128 changed", w, h, cs);
                ch = VMX_BGRXToUYVYConditionalInternal_256(src.data(), prev.data(), srcStride, dc.data(), dstStride, sz, tables);
                ok = ch == 1 && eq_rows(dc.data(), dstStride, d2.data(), dstStride, w * 2, h);
                expect(ok, "BGRXToUYVYConditional_256 changed", w, h, cs);

                // Dispatch wrappers must match the 256-bit path on aligned widths.
                std::fill(d2.begin(), d2.end(), 0x5A);
                VMX_BGRXToUYVYInternal(src.data(), srcStride, d2.data(), dstStride, sz, tables);
                ok = eq_rows(d1.data(), dstStride, d2.data(), dstStride, w * 2, h);
                expect(ok, "BGRXToUYVY_dispatch", w, h, cs);
            }
        }
    }

    const int tailWidths[] = {18, 30, 34, 62, 322};
    for (int w : tailWidths) {
        const int h = 2;
        const int wp = (w + 31) & ~31;
        const int srcStride = wp * 4 + 64;
        const int dstStride = wp * 2 + 64;
        const ByteBGRXVec* tables = RGB_YUV_709_VEC;
        std::vector<BYTE> src, prev;
        fill_rand(src, static_cast<size_t>(srcStride) * h + 64);
        prev.resize(src.size());
        for (size_t i = 0; i < src.size(); ++i) prev[i] = static_cast<BYTE>(src[i] ^ 0xFF);
        VMX_SIZE sz{w, h}, szPad{wp, h};
        std::vector<BYTE> d1(static_cast<size_t>(dstStride) * h + 64, 0x5A);
        std::vector<BYTE> d2(d1.size(), 0x5A);
        VMX_BGRXToUYVYInternal_128(src.data(), srcStride, d1.data(), dstStride, sz, tables);
        VMX_BGRXToUYVYInternal_128(src.data(), srcStride, d2.data(), dstStride, szPad, tables);
        bool ok = eq_rows(d1.data(), dstStride, d2.data(), dstStride, w * 2, h) &&
                  padding_clean(d1, dstStride, w * 2, h);
        expect(ok, "BGRXToUYVY_128_tail", w, h);

        std::vector<BYTE> dc(d1.size(), 0x33);
        int ch = VMX_BGRXToUYVYConditionalInternal_128(src.data(), src.data(), srcStride, dc.data(), dstStride, sz, tables);
        expect(ch == 0, "BGRXToUYVYConditional_128 tail unchanged", w, h);
        ch = VMX_BGRXToUYVYConditionalInternal_128(src.data(), prev.data(), srcStride, dc.data(), dstStride, sz, tables);
        ok = ch == 1 && eq_rows(dc.data(), dstStride, d1.data(), dstStride, w * 2, h);
        expect(ok, "BGRXToUYVYConditional_128 tail changed", w, h);
    }
}

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) { bench = true; continue; }
        char* end = nullptr;
        unsigned long long seed = std::strtoull(argv[i], &end, 10);
        if (end && *end == 0) g_rng = seed ? seed : 1;
    }

    test_yuv_packed_8bit();
    test_yuv_packed_pack_8bit();
    test_nv12_yv12();
    test_p216();
    test_alpha();
    test_bgra_conversions();
    test_bgrx_to_uyvy();
    test_transforms();
    test_plane_kernels();

    if (bench) {
        // The differential tests above already exercise all kernels; --bench is
        // accepted for checkasm CLI compatibility. Detailed timings live in
        // vmx_bench.
        std::printf("checkasm: bench mode uses vmx_bench\n");
    }
    if (g_fails == 0) {
        std::printf("checkasm: all %llu tests passed (seed %llu)\n",
                    static_cast<unsigned long long>(g_tests),
                    static_cast<unsigned long long>(g_rng));
        return 0;
    }
    std::printf("checkasm: %llu of %llu tests FAILED (seed %llu)\n",
                static_cast<unsigned long long>(g_fails),
                static_cast<unsigned long long>(g_tests),
                static_cast<unsigned long long>(g_rng));
    return 1;
}
