// API contract, threading and format round-trip tests for libvmx.
// Complements checkasm (kernel differential tests) and golden (frozen bitstream
// hashes) with the API-level stress checks dav2d's gate performs.
#include "../src/vmxcodec.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <thread>
#if defined(__linux__)
#include <sched.h>
#endif

static int g_tests = 0, g_fails = 0;
static void expect(bool ok, const char* what) {
    ++g_tests;
    if (!ok) { ++g_fails; if (g_fails <= 40) std::printf("FAIL %s\n", what); }
}

static uint64_t fnv_bytes(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const BYTE* b = static_cast<const BYTE*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
static uint64_t mix(uint64_t cur, uint64_t v) {
    return cur ^ (v + 0x9e3779b97f4a7c15ull + (cur << 6) + (cur >> 2));
}

enum class Fmt { BGRA, BGRX, UYVY, YUY2, NV12, YV12, P216, PA16, NV21 };
static const Fmt kAllFormats[] = {Fmt::BGRA, Fmt::BGRX, Fmt::UYVY, Fmt::YUY2,
                                  Fmt::NV12, Fmt::YV12, Fmt::P216, Fmt::PA16, Fmt::NV21};
static const char* fmt_name(Fmt f) {
    switch (f) {
    case Fmt::BGRA: return "BGRA"; case Fmt::BGRX: return "BGRX";
    case Fmt::UYVY: return "UYVY"; case Fmt::YUY2: return "YUY2";
    case Fmt::NV12: return "NV12"; case Fmt::YV12: return "YV12";
    case Fmt::P216: return "P216"; case Fmt::PA16: return "PA16";
    case Fmt::NV21: return "NV21";
    }
    return "?";
}

static void fill_input(std::vector<BYTE>& buf, int w, int h, Fmt fmt, int frame) {
    uint32_t s = 0x51ed270bu + static_cast<uint32_t>(frame) * 2654435761u;
    auto next = [&]() { s = s * 1664525u + 1013904223u; return s; };
    switch (fmt) {
    case Fmt::BGRA:
    case Fmt::BGRX:
        buf.resize(static_cast<size_t>(w) * h * 4 + 64);
        for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
            uint32_t n = next();
            unsigned x = static_cast<unsigned>(i % w), y = static_cast<unsigned>(i / w);
            buf[i * 4 + 0] = static_cast<BYTE>((x / 3 + y * 5 + frame * 3 + ((n >> 24) & 15)) & 255);
            buf[i * 4 + 1] = static_cast<BYTE>(((x ^ (y * 3)) + frame * 7 + ((n >> 16) & 15)) & 255);
            buf[i * 4 + 2] = static_cast<BYTE>((x * 3 + y * 2 + frame * 5 + ((n >> 8) & 15)) & 255);
            buf[i * 4 + 3] = static_cast<BYTE>((x + y + frame) & 255);
        }
        break;
    case Fmt::UYVY:
    case Fmt::YUY2:
        buf.resize(static_cast<size_t>(w) * h * 2 + 64);
        for (int y = 0; y < h; ++y) for (int x = 0; x < w; x += 2) {
            uint32_t n = next();
            int y0 = (x * 3 + y * 2 + frame * 5 + ((n >> 8) & 15)) & 255;
            int y1 = ((x + 1) * 3 + y * 2 + frame * 5 + ((n >> 12) & 15)) & 255;
            int u = (x + y * 2 + frame * 3 + ((n >> 16) & 15)) & 255;
            int v = (x * 2 - y + frame * 7 + ((n >> 20) & 15)) & 255;
            size_t i = (static_cast<size_t>(y) * w + x) * 2;
            if (fmt == Fmt::YUY2) { buf[i] = y0; buf[i+1] = u; buf[i+2] = y1; buf[i+3] = v; }
            else { buf[i] = u; buf[i+1] = y0; buf[i+2] = v; buf[i+3] = y1; }
        }
        break;
    case Fmt::NV12:
    case Fmt::NV21:
        buf.resize(static_cast<size_t>(w) * h * 2 + 64);
        for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
            uint32_t n = next();
            buf[static_cast<size_t>(y) * w + x] = static_cast<BYTE>((x * 3 + y * 2 + frame * 5 + ((n >> 8) & 15)) & 255);
        }
        for (int y = 0; y < h / 2; ++y) for (int x = 0; x < w; x += 2) {
            uint32_t n = next();
            BYTE* uv = buf.data() + static_cast<size_t>(w) * h + static_cast<size_t>(y) * w + x;
            uv[0] = static_cast<BYTE>((x + y * 2 + frame * 3 + ((n >> 8) & 15)) & 255);
            uv[1] = static_cast<BYTE>((x * 2 - y + frame * 7 + ((n >> 16) & 15)) & 255);
            if (fmt == Fmt::NV21) std::swap(uv[0], uv[1]); // same picture as NV12, chroma stored V,U
        }
        break;
    case Fmt::YV12:
        buf.resize(static_cast<size_t>(w) * h * 2 + 64);
        for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
            uint32_t n = next();
            buf[static_cast<size_t>(y) * w + x] = static_cast<BYTE>((x * 3 + y * 2 + frame * 5 + ((n >> 8) & 15)) & 255);
        }
        for (int y = 0; y < h / 2; ++y) for (int x = 0; x < w / 2; ++x) {
            uint32_t n = next();
            buf[static_cast<size_t>(w) * h + static_cast<size_t>(y) * (w / 2) + x] =
                static_cast<BYTE>((x * 2 + y * 2 + frame * 3 + ((n >> 8) & 15)) & 255);
            buf[static_cast<size_t>(w) * h + static_cast<size_t>(w / 2) * (h / 2) + static_cast<size_t>(y) * (w / 2) + x] =
                static_cast<BYTE>((x * 4 - y + frame * 7 + ((n >> 16) & 15)) & 255);
        }
        break;
    case Fmt::P216:
    case Fmt::PA16: {
        buf.resize(static_cast<size_t>(w) * h * (fmt == Fmt::PA16 ? 6 : 4) + 64);
        unsigned short* p = reinterpret_cast<unsigned short*>(buf.data());
        for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
            uint32_t n = next();
            p[static_cast<size_t>(y) * w + x] =
                static_cast<unsigned short>(((x * 3 + y * 2 + frame * 5 + ((n >> 8) & 15)) & 255) * 257);
        }
        unsigned short* uv = p + static_cast<size_t>(w) * h;
        for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
            uint32_t n = next();
            unsigned v = (x & 1) ? ((x * 2 - y + frame * 7 + ((n >> 16) & 15)) & 255)
                                 : ((x + y * 2 + frame * 3 + ((n >> 8) & 15)) & 255);
            uv[static_cast<size_t>(y) * w + x] = static_cast<unsigned short>(v * 257);
        }
        if (fmt == Fmt::PA16) {
            unsigned short* a = p + static_cast<size_t>(w) * h * 2;
            for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
                uint32_t n = next();
                a[static_cast<size_t>(y) * w + x] =
                    static_cast<unsigned short>(((x + y + frame + ((n >> 8) & 7)) & 255) * 257);
            }
        }
        break;
    }
    }
}

//Solid 8x8 tiles with differing neighbours: exercises the AVX2 flat-block FDCT shortcuts
//(8-bit BGRA/BGRX and 16-bit P216/PA16 planes, including values with non-zero low bits).
static void fill_flat_tiles(std::vector<BYTE>& buf, int w, int h, Fmt fmt, int frame) {
    if (fmt == Fmt::BGRA || fmt == Fmt::BGRX) {
        for (int by = 0; by < h / 8; ++by) for (int bx = 0; bx < w / 8; ++bx) {
            BYTE v0 = static_cast<BYTE>((bx * 13 + by * 29 + frame * 7) & 255);
            BYTE v1 = static_cast<BYTE>((bx * 53 + by * 11 + frame * 3) & 255);
            for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x) {
                size_t i = (static_cast<size_t>(by * 8 + y) * w + bx * 8 + x) * 4;
                buf[i] = v0; buf[i + 1] = v1; buf[i + 2] = static_cast<BYTE>((v0 * 3 + v1 * 5) & 255); buf[i + 3] = 255;
            }
        }
        return;
    }
    if (fmt != Fmt::P216 && fmt != Fmt::PA16) return;
    unsigned short* p = reinterpret_cast<unsigned short*>(buf.data());
    for (int by = 0; by < h / 8; ++by) for (int bx = 0; bx < w / 8; ++bx) {
        unsigned short yv = static_cast<unsigned short>(((((bx * 13 + by * 29 + frame * 7) & 1023) << 6) | ((bx * 7 + by) & 63)));
        for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x)
            p[static_cast<size_t>(by * 8 + y) * w + bx * 8 + x] = yv;
    }
    unsigned short* uv = p + static_cast<size_t>(w) * h;
    for (int by = 0; by < h / 8; ++by) for (int bx = 0; bx < w / 16; ++bx) {
        unsigned short uval = static_cast<unsigned short>(((((bx * 53 + by * 11 + frame * 3) & 1023) << 6) | ((bx + by) & 63)));
        unsigned short vval = static_cast<unsigned short>(((((bx * 31 + by * 17 + frame * 5) & 1023) << 6) | ((bx * 3 + by) & 63)));
        for (int y = 0; y < 8; ++y) for (int x = 0; x < 16; ++x)
            uv[static_cast<size_t>(by * 8 + y) * w + bx * 16 + x] = (x & 1) ? vval : uval;
    }
    if (fmt == Fmt::PA16) {
        unsigned short* a = p + static_cast<size_t>(w) * h * 2;
        for (int by = 0; by < h / 8; ++by) for (int bx = 0; bx < w / 8; ++bx) {
            unsigned short av = static_cast<unsigned short>(((((bx * 41 + by * 23 + frame * 9) & 1023) << 6) | ((bx + by * 5) & 63)));
            for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x)
                a[static_cast<size_t>(by * 8 + y) * w + bx * 8 + x] = av;
        }
    }
}

static VMX_ERR encode_frame(VMX_INSTANCE* inst, Fmt fmt, int w, int h, int interlaced, std::vector<BYTE>& input) {
    switch (fmt) {
    case Fmt::BGRA: return VMX_EncodeBGRA(inst, input.data(), w * 4, interlaced);
    case Fmt::BGRX: return VMX_EncodeBGRX(inst, input.data(), w * 4, interlaced);
    case Fmt::UYVY: return VMX_EncodeUYVY(inst, input.data(), w * 2, interlaced);
    case Fmt::YUY2: return VMX_EncodeYUY2(inst, input.data(), w * 2, interlaced);
    case Fmt::NV12:
        return VMX_EncodeNV12(inst, input.data(), w, input.data() + static_cast<size_t>(w) * h, w, interlaced);
    case Fmt::NV21:
        return VMX_EncodeNV21(inst, input.data(), w, input.data() + static_cast<size_t>(w) * h, w, interlaced);
    case Fmt::YV12: {
        BYTE* u = input.data() + static_cast<size_t>(w) * h;
        BYTE* v = u + static_cast<size_t>(w / 2) * (h / 2);
        return VMX_EncodeYV12(inst, input.data(), w, u, w / 2, v, w / 2, interlaced);
    }
    case Fmt::P216: return VMX_EncodeP216(inst, input.data(), w * 2, interlaced);
    case Fmt::PA16: return VMX_EncodePA16(inst, input.data(), w * 2, interlaced);
    }
    return VMX_ERR_UNKNOWN;
}

static VMX_ERR decode_frame(VMX_INSTANCE* inst, Fmt fmt, int w, int h, std::vector<BYTE>& out, int stride) {
    (void)w; (void)h;
    switch (fmt) {
    case Fmt::BGRA: return VMX_DecodeBGRA(inst, out.data(), stride);
    case Fmt::BGRX: return VMX_DecodeBGRX(inst, out.data(), stride);
    case Fmt::UYVY:
    case Fmt::NV12:
    case Fmt::NV21:
    case Fmt::YV12: return VMX_DecodeUYVY(inst, out.data(), stride);
    case Fmt::YUY2: return VMX_DecodeYUY2(inst, out.data(), stride);
    case Fmt::P216: return VMX_DecodeP216(inst, out.data(), stride);
    case Fmt::PA16: return VMX_DecodePA16(inst, out.data(), stride);
    }
    return VMX_ERR_UNKNOWN;
}

struct RunResult {
    uint64_t stream, out, preview;
    bool ok;
    int avx2;
};

static RunResult run_roundtrip(int w, int h, Fmt fmt, int threads, bool disableAvx2,
                               int interlaced, int quality, int dcshift, int frames,
                               bool previewOnly = false,
                               VMX_COLORSPACE colorSpace = VMX_COLORSPACE_BT709,
                               bool flatTiles = false) {
    VMX_INSTANCE* inst = VMX_Create({w, h}, VMX_PROFILE_OMT_HQ, colorSpace);
    if (!inst) return {0, 0, 0, false, 0};
    VMX_SetThreads(inst, threads);
    if (disableAvx2) inst->avx2 = 0;
    int avx2 = inst->avx2;
    VMX_SetEncodingParameters(inst, 0, 0, 0, dcshift);
    VMX_SetQuality(inst, quality);

    const int outBpp = (fmt == Fmt::BGRA || fmt == Fmt::BGRX) ? 4 : 2;
    const int outPlanes = (fmt == Fmt::PA16) ? 3 : (fmt == Fmt::P216) ? 2 : 1;
    const int outStride = w * outBpp + 64;
    std::vector<BYTE> out(static_cast<size_t>(outStride) * h * outPlanes + 4096, 0);
    const int pw = inst->PreviewSize.width, ph = inst->PreviewSize.height;
    const int prevStride = pw * 2 + 64;
    std::vector<BYTE> prev(static_cast<size_t>(prevStride) * (ph + 8) + 4096, 0);
    std::vector<BYTE> input, wire(static_cast<size_t>(w) * h * 8 + 65536);
    uint64_t hs = 0, ho = 0, hp = 0;
    bool ok = true;

    for (int f = 0; f < frames && ok; ++f) {
        fill_input(input, w, h, fmt, f);
        if (flatTiles) fill_flat_tiles(input, w, h, fmt, f);
        if (encode_frame(inst, fmt, w, h, interlaced, input) != VMX_ERR_OK) { ok = false; break; }
        int n = VMX_SaveTo(inst, wire.data(), static_cast<int>(wire.size()));
        if (n <= 0) { ok = false; break; }
        hs = mix(hs, fnv_bytes(wire.data(), static_cast<size_t>(n)));

        if (previewOnly) {
            int plen = VMX_GetEncodedPreviewLength(inst);
            if (plen <= 0 || VMX_LoadFrom(inst, wire.data(), plen) != VMX_ERR_OK) { ok = false; break; }
            VMX_SIZE psz = inst->PreviewSize;
            if (inst->Format == VMX_FORMAT_INTERLACED) psz = inst->PreviewSizeInterlaced;
            int pstride = psz.width * 2 + 64;
            std::fill(prev.begin(), prev.end(), 0);
            if (VMX_DecodePreviewUYVY(inst, prev.data(), pstride) != VMX_ERR_OK) { ok = false; break; }
            uint64_t hcur = 0;
            for (int y = 0; y < psz.height; ++y)
                hcur = fnv_bytes(prev.data() + static_cast<size_t>(y) * pstride, static_cast<size_t>(psz.width) * 2, hcur);
            hp = mix(hp, hcur);
            continue;
        }

        if (VMX_LoadFrom(inst, wire.data(), n) != VMX_ERR_OK) { ok = false; break; }
        if (decode_frame(inst, fmt, w, h, out, outStride) != VMX_ERR_OK) { ok = false; break; }
        uint64_t hcur = 0;
        if (outPlanes == 1) {
            for (int y = 0; y < h; ++y)
                hcur = fnv_bytes(out.data() + static_cast<size_t>(y) * outStride, static_cast<size_t>(w * outBpp), hcur);
        } else {
            for (int p = 0; p < outPlanes; ++p)
                for (int y = 0; y < h; ++y)
                    hcur = fnv_bytes(out.data() + (static_cast<size_t>(p) * h + y) * outStride,
                                     static_cast<size_t>(w) * 2, hcur);
        }
        ho = mix(ho, hcur);

        VMX_SIZE psz = inst->PreviewSize;
        if (inst->Format == VMX_FORMAT_INTERLACED) psz = inst->PreviewSizeInterlaced;
        int pstride = psz.width * 2 + 64;
        std::fill(prev.begin(), prev.end(), 0);
        if (VMX_DecodePreviewUYVY(inst, prev.data(), pstride) != VMX_ERR_OK) { ok = false; break; }
        hcur = 0;
        for (int y = 0; y < psz.height; ++y)
            hcur = fnv_bytes(prev.data() + static_cast<size_t>(y) * pstride, static_cast<size_t>(psz.width) * 2, hcur);
        hp = mix(hp, hcur);
    }
    VMX_Destroy(inst);
    return {hs, ho, hp, ok, avx2};
}

static void test_create_and_param_checks() {
    expect(VMX_Create({15, 16}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709) == nullptr, "create width<16");
    expect(VMX_Create({16, 15}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709) == nullptr, "create height<16");
    expect(VMX_Create({17, 16}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709) == nullptr, "create odd width");
    expect(VMX_Create({7681, 16}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709) == nullptr, "create width>max");
    expect(VMX_Create({16, 4321}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709) == nullptr, "create height>max");
    VMX_INSTANCE* inst = VMX_Create({16, 16}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
    expect(inst != nullptr, "create min size");
    if (!inst) return;
    VMX_Destroy(nullptr);
    expect(VMX_GetQuality(nullptr) == 0, "GetQuality null");
    expect(VMX_GetThreads(nullptr) == 0, "GetThreads null");
    VMX_SetQuality(nullptr, 50);
    VMX_SetThreads(nullptr, 2);

    int lo, hi, mq, shift;
    VMX_GetEncodingParameters(inst, &lo, &hi, &mq, &shift);
    expect(shift == 0, "default shift 0");
    VMX_SetEncodingParameters(inst, 100, 200, 10, -5);
    VMX_GetEncodingParameters(inst, &lo, &hi, &mq, &shift);
    expect(lo == 100 && hi == 200 && mq == 10 && shift == 0, "params negative shift clamp");
    VMX_SetEncodingParameters(inst, 0, 0, 0, 99);
    VMX_GetEncodingParameters(inst, &lo, &hi, &mq, &shift);
    expect(shift == 15, "params high shift clamp");

    VMX_SetEncodingParameters(inst, 0, 0, 30, 0);
    VMX_SetQuality(inst, 5);
    int qmin = VMX_GetQuality(inst);
    VMX_SetQuality(inst, 1000);
    int qmax = VMX_GetQuality(inst);
    expect(qmin <= qmax, "quality clamp ordering");
    VMX_SetEncodingParameters(inst, 0, 0, 0, 0);
    VMX_SetQuality(inst, 255);
    int q255 = VMX_GetQuality(inst);
    VMX_SetQuality(inst, 98);
    expect(q255 == VMX_GetQuality(inst), "quality clamp max 98");

    int t0 = VMX_GetThreads(inst);
    VMX_SetThreads(inst, 0);
    expect(VMX_GetThreads(inst) == t0, "SetThreads 0 ignored");
    VMX_SetThreads(inst, -3);
    expect(VMX_GetThreads(inst) == t0, "SetThreads negative ignored");
    VMX_SetThreads(inst, 3);
    expect(VMX_GetThreads(inst) == 3, "SetThreads 3");
    int ids[8] = {};
    expect(VMX_GetThreadIds(nullptr, ids, 8) == 0, "GetThreadIds null");
    expect(VMX_GetThreadIds(inst, ids, 0) == 0, "GetThreadIds no room");
#if defined(__linux__) || defined(__ANDROID__)
    expect(VMX_GetThreadIds(inst, ids, 8) == 3, "GetThreadIds count");
    expect(ids[0] > 0 && ids[1] > 0 && ids[2] > 0 && ids[0] != ids[1] && ids[1] != ids[2] && ids[0] != ids[2],
        "GetThreadIds distinct ids");
    expect(VMX_GetThreadIds(inst, ids, 2) == 2, "GetThreadIds capped");
#endif
    VMX_Destroy(inst);
}

static void test_roundtrip_matrix() {
    struct Dim { int w, h; int frames; };
    // 720x486: width not a multiple of 32 plus a partial bottom slice. The old packed-4:2:2
    // conversion wrote past the row end into the never-converted padding row, which made
    // multi-threaded output nondeterministic; four frames give the race several chances.
    const Dim dims[] = {{16, 16, 1}, {18, 16, 1}, {30, 18, 1}, {64, 32, 1}, {322, 178, 1}, {322, 177, 1}, {640, 360, 1}, {720, 486, 4}};
    for (const Dim& d : dims) {
        for (Fmt f : kAllFormats) {
            RunResult r1 = run_roundtrip(d.w, d.h, f, 1, false, 0, 80, 0, d.frames);
            expect(r1.ok, (std::string("roundtrip ") + fmt_name(f) + " 1T").c_str());
            if (!r1.ok) continue;
            RunResult r4 = run_roundtrip(d.w, d.h, f, 4, false, 0, 80, 0, d.frames);
            expect(r4.ok && r4.stream == r1.stream && r4.out == r1.out && r4.preview == r1.preview,
                   (std::string("threads bit-exact ") + fmt_name(f)).c_str());
            RunResult r128 = run_roundtrip(d.w, d.h, f, 1, true, 0, 80, 0, d.frames);
            expect(r128.ok && r128.stream == r1.stream && r128.out == r1.out && r128.preview == r1.preview,
                   (std::string("simd bit-exact ") + fmt_name(f)).c_str());
            RunResult rp = run_roundtrip(d.w, d.h, f, 1, false, 0, 80, 0, d.frames, true);
            expect(rp.ok && rp.preview == r1.preview,
                   (std::string("preview-only bit-exact ") + fmt_name(f)).c_str());
        }
    }
    // Flat 8x8 blocks with differing neighbours: exercises the AVX2 flat-block FDCT shortcuts
    // on both the 8-bit and 16-bit encode paths against the 128-bit reference encoder.
    for (Fmt f : {Fmt::BGRA, Fmt::P216, Fmt::PA16}) {
        RunResult fa = run_roundtrip(64, 32, f, 1, false, 0, 80, 0, 2, false, VMX_COLORSPACE_BT709, true);
        RunResult fb = run_roundtrip(64, 32, f, 1, true, 0, 80, 0, 2, false, VMX_COLORSPACE_BT709, true);
        expect(fa.ok && fb.ok && fa.stream == fb.stream && fa.out == fb.out && fa.preview == fb.preview,
               (std::string("flat-block bit-exact ") + fmt_name(f)).c_str());
    }
    // 1920x1080 one frame: catches slice-count/threading paths and stride 1920.
    RunResult a = run_roundtrip(1920, 1080, Fmt::BGRA, 1, false, 0, 80, 0, 1);
    RunResult b = run_roundtrip(1920, 1080, Fmt::BGRA, 4, false, 0, 80, 0, 1);
    expect(a.ok && b.ok && a.stream == b.stream && a.out == b.out && a.preview == b.preview, "1920x1080 BGRA 1T/4T bit-exact");
    // Threads > slice count: 322x178 has 12 slices, so 16 threads must cap workers
    // without changing output or deadlocking the task pool.
    RunResult c1 = run_roundtrip(322, 178, Fmt::BGRX, 1, false, 0, 80, 0, 1);
    RunResult c16 = run_roundtrip(322, 178, Fmt::BGRX, 16, false, 0, 80, 0, 1);
    expect(c1.ok && c16.ok && c1.stream == c16.stream && c1.out == c16.out && c1.preview == c16.preview,
           "threads > slices preview/encode/decode bit-exact");
    // BT601 color tables and interlaced odd-height/format coverage.
    RunResult bt1 = run_roundtrip(320, 180, Fmt::BGRA, 1, false, 0, 80, 0, 1, false, VMX_COLORSPACE_BT601);
    RunResult bt4 = run_roundtrip(320, 180, Fmt::BGRA, 4, false, 0, 80, 0, 1, false, VMX_COLORSPACE_BT601);
    expect(bt1.ok && bt4.ok && bt1.stream == bt4.stream && bt1.out == bt4.out && bt1.preview == bt4.preview,
           "BT601 1T/4T bit-exact");
}

static void test_interlaced() {
    const int heights[] = {480, 576, 1080};
    const Fmt fmts[] = {Fmt::BGRA, Fmt::BGRX, Fmt::UYVY, Fmt::YUY2, Fmt::NV12, Fmt::YV12, Fmt::P216, Fmt::PA16, Fmt::NV21};
    for (int h : heights) {
        for (Fmt f : fmts) {
            RunResult r1 = run_roundtrip(64, h, f, 1, false, 1, 80, 0, 1);
            expect(r1.ok, (std::string("interlaced ") + fmt_name(f)).c_str());
            if (!r1.ok) continue;
            RunResult r4 = run_roundtrip(64, h, f, 4, false, 1, 80, 0, 1);
            expect(r4.ok && r4.stream == r1.stream && r4.out == r1.out && r4.preview == r1.preview,
                   (std::string("interlaced threads ") + fmt_name(f)).c_str());
            RunResult r128 = run_roundtrip(64, h, f, 1, true, 1, 80, 0, 1);
            expect(r128.ok && r128.stream == r1.stream && r128.out == r1.out && r128.preview == r1.preview,
                   (std::string("interlaced simd ") + fmt_name(f)).c_str());
            RunResult rp = run_roundtrip(64, h, f, 1, false, 1, 80, 0, 1, true);
            expect(rp.ok && rp.preview == r1.preview, (std::string("interlaced preview-only ") + fmt_name(f)).c_str());
        }
    }
    // Unsupported interlaced height must fall back to progressive output.
    RunResult p = run_roundtrip(64, 200, Fmt::BGRA, 1, false, 0, 80, 0, 1);
    RunResult i = run_roundtrip(64, 200, Fmt::BGRA, 1, false, 1, 80, 0, 1);
    expect(p.ok && i.ok && p.stream == i.stream && p.out == i.out, "interlaced unsupported height fallback");
}

// NV21 holds the same picture as NV12 with each chroma pair stored V,U, so both must produce the same stream.
static void test_nv21_matches_nv12() {
    const int dims[][2] = {{16, 16}, {18, 16}, {30, 18}, {64, 32}, {322, 178}, {640, 360}, {1920, 1080}};
    for (const auto& d : dims) {
        for (int threads : {1, 4}) {
            for (bool noAvx2 : {false, true}) {
                RunResult a = run_roundtrip(d[0], d[1], Fmt::NV12, threads, noAvx2, 0, 80, 0, 1);
                RunResult b = run_roundtrip(d[0], d[1], Fmt::NV21, threads, noAvx2, 0, 80, 0, 1);
                expect(a.ok && b.ok && a.stream == b.stream && a.out == b.out && a.preview == b.preview,
                       "NV21 matches NV12");
            }
        }
    }
    for (int h : {480, 576, 1080}) {
        RunResult a = run_roundtrip(64, h, Fmt::NV12, 4, false, 1, 80, 0, 1);
        RunResult b = run_roundtrip(64, h, Fmt::NV21, 4, false, 1, 80, 0, 1);
        expect(a.ok && b.ok && a.stream == b.stream && a.out == b.out, "NV21 matches NV12 interlaced");
    }
}

static void test_encoding_modes() {
    for (int q : {0, 20, 55, 80, 98}) {
        for (int dc : {0, 1, 2, 3}) {
            RunResult a = run_roundtrip(160, 96, Fmt::BGRA, 1, false, 0, q, dc, 1);
            RunResult b = run_roundtrip(160, 96, Fmt::BGRA, 4, false, 0, q, dc, 1);
            expect(a.ok && b.ok && a.stream == b.stream && a.out == b.out, "quality/dcshift mode bit-exact");
        }
    }
    for (int q : {0, 50, 98}) {
        for (int dc : {0, 2}) {
            RunResult a = run_roundtrip(160, 96, Fmt::P216, 1, false, 0, q, dc, 1);
            RunResult b = run_roundtrip(160, 96, Fmt::P216, 1, true, 0, q, dc, 1);
            expect(a.ok && b.ok && a.stream == b.stream && a.out == b.out, "16-bit quality/dcshift SIMD parity");
        }
    }
}

static void test_preview_apis() {
    // Preview APIs must agree between a full stream and its DC-only prefix,
    // for all preview output formats and for a non-32-aligned width.
    const int widths[] = {16, 18, 320, 322};
    for (int w : widths) {
        const int h = 176;
        VMX_INSTANCE* full = VMX_Create({w, h}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
        VMX_INSTANCE* pre = VMX_Create({w, h}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
        if (!full || !pre) { expect(false, "preview create"); if (full) VMX_Destroy(full); if (pre) VMX_Destroy(pre); return; }
        VMX_SetThreads(full, 1);
        VMX_SetThreads(pre, 1);
        std::vector<BYTE> input, wire(static_cast<size_t>(w) * h * 8 + 65536);
        fill_input(input, w, h, Fmt::BGRA, 0);
        expect(VMX_EncodeBGRA(full, input.data(), w * 4, 0) == VMX_ERR_OK, "preview encode");
        int n = VMX_SaveTo(full, wire.data(), static_cast<int>(wire.size()));
        int plen = VMX_GetEncodedPreviewLength(full);
        expect(n > plen && plen > 0, "preview length");
        expect(VMX_LoadFrom(full, wire.data(), n) == VMX_ERR_OK, "preview full load");
        expect(VMX_LoadFrom(pre, wire.data(), plen) == VMX_ERR_OK, "preview prefix load");

        VMX_SIZE psz = full->PreviewSize;
        const int pw = psz.width, ph = psz.height;
        struct Spec { const char* name; int bpp; int planes; };
        const Spec specs[] = {{"UYVY", 2, 1}, {"YUY2", 2, 1}, {"BGRA", 4, 1}, {"BGRX", 4, 1}, {"UYVA", 2, 2}};
        for (const Spec& sp : specs) {
            int stride = pw * sp.bpp + 64;
            size_t len = static_cast<size_t>(stride) * (ph * 2 + 8) + 4096;
            std::vector<BYTE> a(len, 0x5A), b(len, 0x5A);
            VMX_ERR ea, eb;
            if (!std::strcmp(sp.name, "UYVY")) {
                ea = VMX_DecodePreviewUYVY(full, a.data(), stride);
                eb = VMX_DecodePreviewUYVY(pre, b.data(), stride);
            } else if (!std::strcmp(sp.name, "YUY2")) {
                ea = VMX_DecodePreviewYUY2(full, a.data(), stride);
                eb = VMX_DecodePreviewYUY2(pre, b.data(), stride);
            } else if (!std::strcmp(sp.name, "BGRA")) {
                ea = VMX_DecodePreviewBGRA(full, a.data(), stride);
                eb = VMX_DecodePreviewBGRA(pre, b.data(), stride);
            } else if (!std::strcmp(sp.name, "BGRX")) {
                ea = VMX_DecodePreviewBGRX(full, a.data(), stride);
                eb = VMX_DecodePreviewBGRX(pre, b.data(), stride);
            } else {
                ea = VMX_DecodePreviewUYVA(full, a.data(), stride);
                eb = VMX_DecodePreviewUYVA(pre, b.data(), stride);
            }
            expect(ea == VMX_ERR_OK && eb == VMX_ERR_OK && a == b,
                   (std::string("preview API full vs prefix ") + sp.name).c_str());
        }
        // Exact minimum BGRA/BGRX stride must succeed (the previous check only tested stride-1 failure).
        std::vector<BYTE> exact(static_cast<size_t>(pw * 4) * ph + 64, 0);
        expect(VMX_DecodePreviewBGRA(pre, exact.data(), pw * 4) == VMX_ERR_OK, "preview BGRA exact stride");
        std::fill(exact.begin(), exact.end(), 0);
        expect(VMX_DecodePreviewBGRX(pre, exact.data(), pw * 4) == VMX_ERR_OK, "preview BGRX exact stride");
        // Preview BGRX must force alpha to 255.
        std::vector<BYTE> bgra(static_cast<size_t>(pw * 4 + 64) * ph + 4096, 0);
        std::vector<BYTE> bgrx(bgra.size(), 0);
        int stride = pw * 4 + 64;
        expect(VMX_DecodePreviewBGRX(pre, bgrx.data(), stride) == VMX_ERR_OK, "preview BGRX decode");
        bool alpha255 = true;
        for (int y = 0; y < ph; ++y) for (int x = 0; x < pw; ++x)
            if (bgrx[static_cast<size_t>(y) * stride + x * 4 + 3] != 255) alpha255 = false;
        expect(alpha255, "preview BGRX alpha=255");
        // Invalid strides must fail.
        expect(VMX_DecodePreviewBGRA(pre, bgra.data(), pw * 4 - 1) == VMX_ERR_INVALID_PARAMETERS, "preview BGRA small stride");
        expect(VMX_DecodePreviewUYVY(pre, bgra.data(), 0) == VMX_ERR_INVALID_PARAMETERS, "preview UYVY zero stride");
        VMX_Destroy(full);
        VMX_Destroy(pre);
    }
}

// Rows only need byte alignment: the same frame read from a 16-byte aligned buffer and from rows that
// start at odd offsets (stride 4 mod 16, base offset 4) must convert to the same UYVY bytes. Under the
// UBSan build this also catches a row pointer being treated as a 16-byte aligned __m128i*.
static void test_bgrx_to_uyvy_unaligned_rows() {
    const int widths[] = {17, 18, 31, 33, 100};
    for (int w : widths) {
        const int h = 6;
        const int alignedStride = (w * 4 + 15) & ~15;
        const int oddStride = w * 4 + 4;
        std::vector<BYTE> alignedSrc(static_cast<size_t>(alignedStride) * h + 64, 0);
        std::vector<BYTE> alignedPrev(alignedSrc.size(), 0);
        std::vector<BYTE> oddSrc(static_cast<size_t>(oddStride) * h + 64, 0);
        std::vector<BYTE> oddPrev(oddSrc.size(), 0);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w * 4; ++x) {
                const BYTE v = static_cast<BYTE>((y * 131 + x * 29 + 7) & 255);
                const BYTE pv = (x % 61 == 0) ? static_cast<BYTE>(v ^ 0x40) : v;
                alignedSrc[static_cast<size_t>(y) * alignedStride + x] = v;
                alignedPrev[static_cast<size_t>(y) * alignedStride + x] = pv;
                oddSrc[4 + static_cast<size_t>(y) * oddStride + x] = v;
                oddPrev[4 + static_cast<size_t>(y) * oddStride + x] = pv;
            }
        const int dstStride = w * 2 + 32;
        VMX_SIZE sz{w, h};
        std::vector<BYTE> a(static_cast<size_t>(dstStride) * h, 0x5A), b(a), ca(a), cb(a);
        VMX_BGRXToUYVY(alignedSrc.data(), alignedStride, a.data(), dstStride, sz);
        VMX_BGRXToUYVY(oddSrc.data() + 4, oddStride, b.data(), dstStride, sz);
        expect(a == b, "BGRXToUYVY from unaligned rows matches aligned rows");
        const int chA = VMX_BGRXToUYVYConditional(alignedSrc.data(), alignedPrev.data(), alignedStride, ca.data(), dstStride, sz);
        const int chB = VMX_BGRXToUYVYConditional(oddSrc.data() + 4, oddPrev.data() + 4, oddStride, cb.data(), dstStride, sz);
        expect(chA == chB && ca == cb, "BGRXToUYVYConditional from unaligned rows matches aligned rows");
    }
}

static void test_bgrx_to_uyvy() {
    const int widths[] = {16, 18, 32, 64, 322};
    const int heights[] = {2, 16, 720};
    VMX_INSTANCE dummy{}; (void)dummy;
    for (int w : widths) {
        for (int h : heights) {
            std::vector<BYTE> src(static_cast<size_t>(w * 4 + 32) * h + 64);
            for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<BYTE>((i * 37 + 11) & 255);
            std::vector<BYTE> prev(src.size());
            for (size_t i = 0; i < prev.size(); ++i) prev[i] = static_cast<BYTE>((i * 53 + 7) & 255);
            int dstStride = w * 2 + 64;
            std::vector<BYTE> dst(static_cast<size_t>(dstStride) * h + 256, 0x5A);
            VMX_SIZE sz{w, h};
            VMX_BGRXToUYVY(src.data(), w * 4 + 32, dst.data(), dstStride, sz);
            bool ok = true;
            for (int y = 0; y < h && ok; ++y)
                for (int x = 0; x < w * 2; ++x)
                    if (dst[static_cast<size_t>(y) * dstStride + x] == 0x5A) { /* not a validity test */ }
            // Conditional with identical previous frame: returns 0 and does not touch dst.
            std::vector<BYTE> out2(dst.size(), 0xAA);
            int ch = VMX_BGRXToUYVYConditional(src.data(), src.data(), w * 4 + 32, out2.data(), dstStride, sz);
            expect(ch == 0, "BGRXToUYVYConditional unchanged returns 0");
            bool untouched = true;
            for (BYTE b : out2) if (b != 0xAA) { untouched = false; break; }
            expect(untouched, "BGRXToUYVYConditional unchanged leaves dst");
            // Conditional with different previous frame: returns 1 and matches unconditional output.
            std::fill(out2.begin(), out2.end(), 0x55);
            ch = VMX_BGRXToUYVYConditional(src.data(), prev.data(), w * 4 + 32, out2.data(), dstStride, sz);
            expect(ch == 1, "BGRXToUYVYConditional changed returns 1");
            bool same = true;
            for (int y = 0; y < h && same; ++y)
                if (std::memcmp(dst.data() + static_cast<size_t>(y) * dstStride, out2.data() + static_cast<size_t>(y) * dstStride,
                                static_cast<size_t>(w) * 2) != 0) same = false;
            expect(same, "BGRXToUYVYConditional matches unconditional");
            // Tail pixels must not corrupt the next row (valid region only).
            expect(VMX_BGRXToUYVYConditional(src.data(), prev.data(), w * 4 + 32, out2.data(), dstStride, sz) == 1,
                   "BGRXToUYVYConditional repeated returns 1");
            (void)ok;
        }
    }
}

static void test_psnr() {
    int widths[] = {16, 32};
    for (int w : widths) {
        for (int bpp : {1, 2, 4}) {
            int h = 8;
            int stride = w * bpp + 16;
            std::vector<BYTE> a(static_cast<size_t>(stride) * h), b(a.size());
            for (size_t i = 0; i < a.size(); ++i) { a[i] = static_cast<BYTE>((i * 17 + 3) & 255); b[i] = static_cast<BYTE>((i * 29 + 5) & 255); }
            VMX_SIZE sz{w, h};
            float got = VMX_CalculatePSNR(a.data(), b.data(), stride, bpp, sz);
            int64_t sums = 0;
            for (int y = 0; y < h; ++y) for (int x = 0; x < w * bpp; ++x) {
                int d = static_cast<int>(a[static_cast<size_t>(y) * stride + x]) -
                        static_cast<int>(b[static_cast<size_t>(y) * stride + x]);
                sums += d * d;
            }
            double mse = static_cast<double>(sums) / (static_cast<double>(w) * h * bpp);
            float want = static_cast<float>(10.0 * std::log10((224.0 * 224.0) / mse));
            expect(std::fabs(got - want) < 1e-3f, "PSNR value");
        }
    }
    std::vector<BYTE> a(256, 7);
    VMX_SIZE sz{16, 4};
    float inf = VMX_CalculatePSNR(a.data(), a.data(), 16, 1, sz);
    expect(std::isinf(inf), "PSNR identical infinite");
    expect(VMX_CalculatePSNR(nullptr, a.data(), 16, 1, sz) == 0.0f, "PSNR null p1");
    expect(VMX_CalculatePSNR(a.data(), nullptr, 16, 1, sz) == 0.0f, "PSNR null p2");
    expect(VMX_CalculatePSNR(a.data(), a.data(), 16, 0, sz) == 0.0f, "PSNR zero bpp");
    expect(VMX_CalculatePSNR(a.data(), a.data(), 15, 1, sz) == 0.0f, "PSNR small stride");
}

static void test_save_load_contract() {
    VMX_INSTANCE* inst = VMX_Create({64, 32}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
    expect(inst != nullptr, "save/load create");
    if (!inst) return;
    // Disable bitrate adaptation so repeated SaveTo calls are pure serialization.
    VMX_SetEncodingParameters(inst, 0, 0, 0, 0);
    std::vector<BYTE> input;
    fill_input(input, 64, 32, Fmt::BGRA, 0);
    expect(VMX_EncodeBGRA(inst, input.data(), 64 * 4, 0) == VMX_ERR_OK, "save/load encode");
    std::vector<BYTE> wire(1 << 20);
    int n = VMX_SaveTo(inst, wire.data(), static_cast<int>(wire.size()));
    expect(n > 0, "SaveTo success");

    // SaveTo failure contract and no overrun past maxLen.
    expect(VMX_SaveTo(nullptr, wire.data(), static_cast<int>(wire.size())) == 0, "SaveTo null inst");
    expect(VMX_SaveTo(inst, nullptr, 100) == 0, "SaveTo null dst");
    expect(VMX_SaveTo(inst, wire.data(), 0) == 0, "SaveTo zero len");
    expect(VMX_SaveTo(inst, wire.data(), -5) == 0, "SaveTo negative len");
    for (int cap : {1, 2, 3, 4, 5, 16, n / 2, n - 1}) {
        std::vector<BYTE> buf(static_cast<size_t>(cap) + 32, 0xCC);
        int r = VMX_SaveTo(inst, buf.data(), cap);
        expect(r == 0, "SaveTo truncated returns 0");
        bool guard = true;
        for (int i = cap; i < cap + 32; ++i) if (buf[static_cast<size_t>(i)] != 0xCC) guard = false;
        expect(guard, "SaveTo truncated guard");
    }
    {
        std::vector<BYTE> buf(static_cast<size_t>(n) + 32, 0xCC);
        int r = VMX_SaveTo(inst, buf.data(), n);
        expect(r == n, "SaveTo exact len");
        expect(std::memcmp(buf.data(), wire.data(), static_cast<size_t>(n)) == 0, "SaveTo exact bytes");
        bool guard = true;
        for (int i = n; i < n + 32; ++i) if (buf[static_cast<size_t>(i)] != 0xCC) guard = false;
        expect(guard, "SaveTo exact guard");
    }

    // LoadFrom argument validation.
    expect(VMX_LoadFrom(nullptr, wire.data(), n) == VMX_ERR_INVALID_INSTANCE, "LoadFrom null inst");
    expect(VMX_LoadFrom(inst, nullptr, n) == VMX_ERR_INVALID_PARAMETERS, "LoadFrom null data");
    expect(VMX_LoadFrom(inst, wire.data(), 0) == VMX_ERR_INVALID_PARAMETERS, "LoadFrom len 0");
    expect(VMX_LoadFrom(inst, wire.data(), -1) == VMX_ERR_INVALID_PARAMETERS, "LoadFrom len -1");
    for (int len = 1; len <= 4; ++len)
        expect(VMX_LoadFrom(inst, wire.data(), len) == VMX_ERR_BUFFER_OVERFLOW, "LoadFrom tiny guard");
    {
        std::vector<BYTE> bad = wire;
        bad[0] = 200;
        expect(VMX_LoadFrom(inst, bad.data(), n) == VMX_ERR_INVALID_CODEC_FORMAT, "LoadFrom bad format");
        bad = wire;
        if (bad[0] == VMX_CODEC_FORMAT_EXTENDED) bad[4] = 3; else bad[2] = 3;
        expect(VMX_LoadFrom(inst, bad.data(), n) == VMX_ERR_INVALID_SLICE_COUNT, "LoadFrom bad slices");
        // Extended header with dcshift > 15
        std::vector<BYTE> ext;
        ext.push_back(VMX_CODEC_FORMAT_EXTENDED); ext.push_back(16);
        ext.push_back(VMX_CODEC_FORMAT_PROGRESSIVE); ext.push_back(80); ext.push_back(4);
        expect(VMX_LoadFrom(inst, ext.data(), static_cast<int>(ext.size())) == VMX_ERR_INVALID_PARAMETERS, "LoadFrom bad dcshift");
    }
    // Truncated prefixes: every length must either fail cleanly or be the
    // exact preview-only prefix; the DC-only stream must decode a preview.
    int plen = VMX_GetEncodedPreviewLength(inst);
    for (int len = 1; len < n; ++len) {
        VMX_ERR e = VMX_LoadFrom(inst, wire.data(), len);
        if (e == VMX_ERR_OK) {
            expect(len == plen, "LoadFrom truncated only succeeds at preview length");
            std::vector<BYTE> prev(1 << 20, 0);
            expect(VMX_DecodePreviewUYVY(inst, prev.data(), inst->PreviewSize.width * 2 + 64) == VMX_ERR_OK,
                   "preview decode of truncated prefix");
        } else {
            expect(e == VMX_ERR_BUFFER_OVERFLOW || e == VMX_ERR_INVALID_PARAMETERS ||
                   e == VMX_ERR_INVALID_SLICE_COUNT || e == VMX_ERR_INVALID_CODEC_FORMAT,
                   "LoadFrom truncated error code");
        }
    }
    expect(VMX_LoadFrom(inst, wire.data(), plen) == VMX_ERR_OK, "LoadFrom preview prefix");
    VMX_Destroy(inst);

    // Encode/decode parameter validation.
    VMX_INSTANCE* inst2 = VMX_Create({64, 32}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
    if (!inst2) return;
    std::vector<BYTE> buf(64 * 32 * 8 + 4096, 0);
    expect(VMX_EncodeBGRA(nullptr, buf.data(), 64 * 4, 0) == VMX_ERR_INVALID_INSTANCE, "EncodeBGRA null inst");
    expect(VMX_EncodeBGRA(inst2, buf.data(), 63 * 4, 0) == VMX_ERR_INVALID_PARAMETERS, "EncodeBGRA small stride");
    expect(VMX_EncodeBGRX(inst2, buf.data(), 63 * 4, 0) == VMX_ERR_INVALID_PARAMETERS, "EncodeBGRX small stride");
    expect(VMX_EncodeUYVY(inst2, buf.data(), 63 * 2, 0) == VMX_ERR_INVALID_PARAMETERS, "EncodeUYVY small stride");
    expect(VMX_EncodeYUY2(inst2, buf.data(), 63 * 2, 0) == VMX_ERR_INVALID_PARAMETERS, "EncodeYUY2 small stride");
    expect(VMX_EncodeUYVA(inst2, buf.data(), 63 * 2, 0) == VMX_ERR_INVALID_PARAMETERS, "EncodeUYVA small stride");
    expect(VMX_EncodeP216(inst2, buf.data(), 63 * 2, 0) == VMX_ERR_INVALID_PARAMETERS, "EncodeP216 small stride");
    expect(VMX_EncodePA16(inst2, buf.data(), 63 * 2, 0) == VMX_ERR_INVALID_PARAMETERS, "EncodePA16 small stride");
    expect(VMX_EncodeNV12(inst2, buf.data(), 63, buf.data(), 64, 0) == VMX_ERR_INVALID_PARAMETERS, "EncodeNV12 small stride");
    expect(VMX_EncodeYV12(inst2, buf.data(), 63, buf.data(), 32, buf.data(), 32, 0) == VMX_ERR_INVALID_PARAMETERS, "EncodeYV12 small stride");
    expect(VMX_DecodeBGRA(nullptr, buf.data(), 64 * 4) == VMX_ERR_INVALID_INSTANCE, "DecodeBGRA null inst");
    expect(VMX_DecodeBGRA(inst2, buf.data(), 63 * 4) == VMX_ERR_INVALID_PARAMETERS, "DecodeBGRA small stride");
    expect(VMX_DecodeBGRX(inst2, buf.data(), 63 * 4) == VMX_ERR_INVALID_PARAMETERS, "DecodeBGRX small stride");
    expect(VMX_DecodeUYVY(inst2, buf.data(), 63 * 2) == VMX_ERR_INVALID_PARAMETERS, "DecodeUYVY small stride");
    expect(VMX_DecodeYUY2(inst2, buf.data(), 63 * 2) == VMX_ERR_INVALID_PARAMETERS, "DecodeYUY2 small stride");
    expect(VMX_DecodeUYVA(inst2, buf.data(), 63 * 2) == VMX_ERR_INVALID_PARAMETERS, "DecodeUYVA small stride");
    expect(VMX_DecodeP216(inst2, buf.data(), 63 * 2) == VMX_ERR_INVALID_PARAMETERS, "DecodeP216 small stride");
    expect(VMX_DecodePA16(inst2, buf.data(), 63 * 2) == VMX_ERR_INVALID_PARAMETERS, "DecodePA16 small stride");
    expect(VMX_DecodePreviewBGRA(nullptr, buf.data(), 64) == VMX_ERR_INVALID_INSTANCE, "DecodePreviewBGRA null inst");
    expect(VMX_DecodePreviewBGRA(inst2, buf.data(), 0) == VMX_ERR_INVALID_PARAMETERS, "DecodePreviewBGRA small stride");
    VMX_Destroy(inst2);
}

static void test_bgrx_alpha_and_misc() {
    // DecodeBGRX must set the unused alpha byte to 255.
    VMX_INSTANCE* inst = VMX_Create({64, 32}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
    if (!inst) return;
    std::vector<BYTE> input;
    fill_input(input, 64, 32, Fmt::BGRX, 0);
    expect(VMX_EncodeBGRX(inst, input.data(), 64 * 4, 0) == VMX_ERR_OK, "BGRX encode");
    std::vector<BYTE> wire(1 << 16);
    int n = VMX_SaveTo(inst, wire.data(), static_cast<int>(wire.size()));
    expect(n > 0 && VMX_LoadFrom(inst, wire.data(), n) == VMX_ERR_OK, "BGRX load");
    std::vector<BYTE> out(64 * 32 * 4 + 4096, 0);
    expect(VMX_DecodeBGRX(inst, out.data(), 64 * 4) == VMX_ERR_OK, "BGRX decode");
    bool alpha255 = true;
    for (int i = 0; i < 64 * 32; ++i)
        if (out[static_cast<size_t>(i) * 4 + 3] != 255) alpha255 = false;
    expect(alpha255, "DecodeBGRX alpha=255");
    expect(VMX_Test(inst, nullptr, nullptr) == 0, "VMX_Test stub");
    VMX_Destroy(inst);
}

// A slice whose stream position sits before its start (a corrupted or wrapped length) must make
// VMX_SaveTo fail with 0. The serial copy loops check len + 4 bytes; with len == -4 that is 0, so
// a check of the remaining bytes alone passes and memcpy is handed (size_t)-4.
static void test_save_rejects_negative_slice_len() {
    VMX_SIZE sz = {64, 64};
    VMX_INSTANCE* inst = VMX_Create(sz, VMX_PROFILE_HQ, VMX_COLORSPACE_BT709);
    expect(inst != nullptr, "negative slice len: create");
    if (!inst) return;
    std::vector<BYTE> px(64 * 64 * 4 + 64);
    for (size_t i = 0; i < px.size(); ++i) px[i] = static_cast<BYTE>(i * 7);
    std::vector<BYTE> wire(1 << 20);
    for (int plane = 0; plane < 2; ++plane) {
        for (int back : {4, 8}) {
            expect(VMX_EncodeBGRA(inst, px.data(), 64 * 4, 0) == VMX_ERR_OK, "negative slice len: encode");
            VMX_SLICE_DATA& d = plane ? inst->Slices[0]->AC : inst->Slices[0]->DC;
            BYTE* saved = d.StreamPos;
            d.StreamPos = d.Stream - back;
            int n = VMX_SaveTo(inst, wire.data(), static_cast<int>(wire.size()));
            d.StreamPos = saved;
            expect(n == 0, plane ? "negative AC slice len refused" : "negative DC slice len refused");
        }
    }
    VMX_Destroy(inst);
}

static int runnable_cpus() {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0 && CPU_COUNT(&set) >= 1) return CPU_COUNT(&set);
#endif
    unsigned n = std::thread::hardware_concurrency();
    return n > 0 ? (int)n : 1;
}

// The default thread count never exceeds the CPUs the process may run on, and on ARM it uses
// clamp(runnable / 2, 4, 8) capped to runnable from 720p through 4K.
static void check_default_threads_for_current_affinity() {
    const int runnable = runnable_cpus();
    const int heights[] = {480, 720, 1080, 1440, 2160, 4320};
    for (int h : heights) {
        VMX_INSTANCE* inst = VMX_Create({1920, h}, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
        expect(inst != nullptr, "create for default threads");
        if (!inst) continue;
        const int t = VMX_GetThreads(inst);
        std::string what = "default threads " + std::to_string(t) + " at " + std::to_string(h) + "p, " +
            std::to_string(runnable) + " runnable cpus";
        expect(t >= 1 && t <= runnable, (what + ": within 1..runnable").c_str());
#if defined(_M_ARM64) || defined(__arm64) || defined(__aarch64__) || defined(__ANDROID__)
        const int armTarget = std::min(runnable, std::max(4, std::min(8, runnable / 2)));
        if (h >= 720 && h < 4320) expect(t == armTarget, (what + ": clamp(runnable/2, 4, 8)").c_str());
#endif
        VMX_Destroy(inst);
    }
}

static void test_default_threads() {
    check_default_threads_for_current_affinity();
#if defined(__linux__)
    cpu_set_t orig;
    CPU_ZERO(&orig);
    if (sched_getaffinity(0, sizeof(orig), &orig) == 0 && CPU_COUNT(&orig) >= 2) {
        std::vector<int> cpus;
        for (int c = 0; c < CPU_SETSIZE; c++) {
            if (CPU_ISSET(c, &orig)) cpus.push_back(c);
        }
        const int counts[] = {1, 2, 3, 4, 6, 8, 12, 16};
        for (int want : counts) {
            if (want > (int)cpus.size()) break;
            cpu_set_t sub;
            CPU_ZERO(&sub);
            for (int i = 0; i < want; i++) CPU_SET(cpus[i], &sub);
            if (sched_setaffinity(0, sizeof(sub), &sub) == 0) {
                check_default_threads_for_current_affinity();
            }
        }
        sched_setaffinity(0, sizeof(orig), &orig);
    }
#endif
}

static void test_pa16_high_quality_noise_roundtrip() {
    const struct { int w, h; } dims[] = { {16, 16}, {1920, 1080} };
    for (const auto& d : dims) {
        const int stride = d.w * 2;
        std::vector<BYTE> src(static_cast<size_t>(stride) * d.h * 3u);
        uint32_t s = 0x12345678u;
        for (size_t i = 0; i < src.size(); i += 2) {
            s = s * 1664525u + 1013904223u;
            const uint16_t v = (s & 0x80000000u) ? 0xFFC0u : 0x0000u;
            src[i] = static_cast<BYTE>(v & 0xFFu);
            src[i + 1] = static_cast<BYTE>(v >> 8);
        }
        VMX_INSTANCE* enc = VMX_Create({d.w, d.h}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
        VMX_INSTANCE* dec = VMX_Create({d.w, d.h}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
        expect(enc && dec, "pa16 q98 noise create");
        if (!enc || !dec) { if (enc) VMX_Destroy(enc); if (dec) VMX_Destroy(dec); continue; }
        VMX_SetQuality(enc, 98);
        expect(VMX_EncodePA16(enc, src.data(), stride, 0) == VMX_ERR_OK, "pa16 q98 noise encode");
        std::vector<BYTE> wire(static_cast<size_t>(stride) * d.h * 12u + 65536u);
        const int n = VMX_SaveTo(enc, wire.data(), static_cast<int>(wire.size()));
        expect(n > 0, "pa16 q98 noise save");
        expect(n > 0 && VMX_LoadFrom(dec, wire.data(), n) == VMX_ERR_OK, "pa16 q98 noise load");
        std::vector<BYTE> dst(src.size(), 0);
        expect(n > 0 && VMX_DecodePA16(dec, dst.data(), stride) == VMX_ERR_OK, "pa16 q98 noise decode");
        VMX_Destroy(enc);
        VMX_Destroy(dec);
    }
}

int main() {
    test_default_threads();
    test_create_and_param_checks();
    test_roundtrip_matrix();
    test_interlaced();
    test_nv21_matches_nv12();
    test_encoding_modes();
    test_preview_apis();
    test_bgrx_to_uyvy();
    test_bgrx_to_uyvy_unaligned_rows();
    test_psnr();
    test_save_load_contract();
    test_save_rejects_negative_slice_len();
    test_bgrx_alpha_and_misc();
    test_pa16_high_quality_noise_roundtrip();
    if (g_fails == 0) {
        std::printf("api: all %d tests passed\n", g_tests);
        return 0;
    }
    std::printf("api: %d of %d tests FAILED\n", g_fails, g_tests);
    return 1;
}
