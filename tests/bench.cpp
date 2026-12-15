// Benchmark / bit-exactness harness for libvmx.
// Measures encode, save, load, decode and preview decode per frame and prints
// stable FNV-1a hashes of the bitstream, decoded output and preview pixels.
#include "../src/vmxcodec.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static uint64_t fnv1a(const void* p, size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static void fill_bgra(std::vector<BYTE>& buf, int w, int h, int frame) {
    uint32_t s = 12345u + static_cast<uint32_t>(frame) * 7919u;
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
        s = s * 1664525u + 1013904223u;
        unsigned n = s >> 24;
        unsigned r = static_cast<unsigned>((x * 3 + y * 2 + frame * 5) & 255);
        unsigned g = static_cast<unsigned>((x ^ (y * 3) ^ frame * 7) & 255);
        unsigned b = static_cast<unsigned>((x / 3 + y * 5 + frame * 3) & 255);
        if (((x / 24 + y / 16 + frame) & 3) == 1) { r ^= 0x55; g ^= 0x33; b ^= 0x77; }
        int usable = ((x ^ y) & 7) == 0 ? 48 : 8;
        r = (r + (n % usable)) & 255;
        g = (g + ((n >> 3) % usable)) & 255;
        b = (b + ((n >> 5) % usable)) & 255;
        size_t i = (static_cast<size_t>(y) * w + x) * 4;
        buf[i] = static_cast<BYTE>(b); buf[i+1] = static_cast<BYTE>(g);
        buf[i+2] = static_cast<BYTE>(r); buf[i+3] = static_cast<BYTE>((x + y + frame) & 255);
    }
}

static void fill_422_packed(std::vector<BYTE>& buf, int w, int h, int frame, bool yuy2) {
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; x += 2) {
        int y0 = (x * 3 + y * 2 + frame * 5 + ((x ^ y) & 15)) & 255;
        int y1 = ((x + 1) * 3 + y * 2 + frame * 5 + (((x + 1) ^ y) & 15)) & 255;
        int u = (x + y * 2 + frame * 3 + 24) & 255;
        int v = (x * 2 - y + frame * 7 + 80) & 255;
        size_t i = (static_cast<size_t>(y) * w + x) * 2;
        if (yuy2) { buf[i] = y0; buf[i+1] = u; buf[i+2] = y1; buf[i+3] = v; }
        else      { buf[i] = u;  buf[i+1] = y0; buf[i+2] = v;  buf[i+3] = y1; }
    }
}

static void fill_nv12_yv12(std::vector<BYTE>& buf, int w, int h, int frame, bool yv12) {
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x)
        buf[static_cast<size_t>(y) * w + x] = static_cast<BYTE>((x * 3 + y * 2 + frame * 5 + ((x ^ y) & 15)) & 255);
    if (!yv12) {
        BYTE* uv = buf.data() + static_cast<size_t>(w) * h;
        for (int y = 0; y < h / 2; ++y) for (int x = 0; x < w; x += 2) {
            uv[static_cast<size_t>(y) * w + x] = static_cast<BYTE>((x + y * 2 + frame * 3 + 24) & 255);
            uv[static_cast<size_t>(y) * w + x + 1] = static_cast<BYTE>((x * 2 - y + frame * 7 + 80) & 255);
        }
    } else {
        BYTE* u = buf.data() + static_cast<size_t>(w) * h;
        BYTE* v = u + static_cast<size_t>(w / 2) * (h / 2);
        for (int y = 0; y < h / 2; ++y) for (int x = 0; x < w / 2; ++x) {
            u[static_cast<size_t>(y) * (w / 2) + x] = static_cast<BYTE>((x * 2 + y * 2 + frame * 3 + 24) & 255);
            v[static_cast<size_t>(y) * (w / 2) + x] = static_cast<BYTE>((x * 4 - y + frame * 7 + 80) & 255);
        }
    }
}

static void fill_16(std::vector<BYTE>& buf, int w, int h, int frame, bool alpha) {
    unsigned short* p = reinterpret_cast<unsigned short*>(buf.data());
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
        unsigned v = ((x * 3 + y * 2 + frame * 5 + ((x ^ y) & 15)) & 255) * 257u;
        p[static_cast<size_t>(y) * w + x] = static_cast<unsigned short>(v);
    }
    unsigned short* uv = p + static_cast<size_t>(w) * h;
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
        size_t idx = static_cast<size_t>(y) * w + x;
        unsigned v = ((x & 1) == 0)
            ? ((x + y * 2 + frame * 3 + 24) & 255)
            : ((x * 2 - y + frame * 7 + 80) & 255);
        uv[idx] = static_cast<unsigned short>(v * 257u);
    }
    if (alpha) {
        unsigned short* a = p + static_cast<size_t>(w) * h * 2;
        for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x)
            a[static_cast<size_t>(y) * w + x] = static_cast<unsigned short>(((x + y + frame) & 255) * 257u);
    }
}

struct Options {
    int w = 1920, h = 1080;
    int threads = 8;
    int quality = 85;
    int frames = 24;
    int rounds = 3;
    std::string format = "bgra";
};

enum class Fmt { BGRA, BGRX, UYVY, YUY2, NV12, YV12, P216, PA16 };

static Fmt parse_fmt(const std::string& s) {
    if (s == "bgra") return Fmt::BGRA;
    if (s == "bgrx") return Fmt::BGRX;
    if (s == "uyvy") return Fmt::UYVY;
    if (s == "yuy2") return Fmt::YUY2;
    if (s == "nv12") return Fmt::NV12;
    if (s == "yv12") return Fmt::YV12;
    if (s == "p216") return Fmt::P216;
    if (s == "pa16") return Fmt::PA16;
    std::fprintf(stderr, "unknown format %s\n", s.c_str());
    std::exit(2);
}

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--width") o.w = std::atoi(next());
        else if (a == "--height") o.h = std::atoi(next());
        else if (a == "--threads") o.threads = std::atoi(next());
        else if (a == "--quality") o.quality = std::atoi(next());
        else if (a == "--frames") o.frames = std::atoi(next());
        else if (a == "--rounds") o.rounds = std::atoi(next());
        else if (a == "--format") o.format = next();
        else { std::fprintf(stderr, "usage: %s [--width N] [--height N] [--format NAME] [--threads N] [--quality N] [--frames N] [--rounds N]\n", argv[0]); return 2; }
    }
    Fmt fmt = parse_fmt(o.format);
    const int w = o.w, h = o.h;

    VMX_INSTANCE* inst = VMX_Create({w, h}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
    if (!inst) { std::fprintf(stderr, "VMX_Create failed\n"); return 1; }
    VMX_SetThreads(inst, o.threads);
    VMX_SetQuality(inst, o.quality);

    std::vector<BYTE> input;
    switch (fmt) {
    case Fmt::BGRA: case Fmt::BGRX: input.resize(static_cast<size_t>(w) * h * 4 + 64); break;
    case Fmt::UYVY: case Fmt::YUY2: input.resize(static_cast<size_t>(w) * h * 2 + 64); break;
    case Fmt::NV12: case Fmt::YV12: input.resize(static_cast<size_t>(w) * h * 2 + 64); break;
    case Fmt::P216: input.resize(static_cast<size_t>(w) * h * 4 + 64); break;
    case Fmt::PA16: input.resize(static_cast<size_t>(w) * h * 6 + 64); break;
    }
    std::vector<BYTE> wire(static_cast<size_t>(w) * h * 8 + 65536);
    std::vector<BYTE> out(static_cast<size_t>(w) * h * 6 + 4096);
    std::vector<BYTE> preview(static_cast<size_t>((w / 8 + 8) * (h / 8 + 8)) * 4 + 4096, 0);

    double encMs = 0, saveMs = 0, loadMs = 0, decMs = 0, prevMs = 0;
    uint64_t streamHash = 0, outHash = 0, prevHash = 0;
    int totalBytes = 0;
    size_t outBytes = 0;
    int frames = 0;

    for (int r = 0; r < o.rounds; ++r) {
        for (int fr = 0; fr < o.frames; ++fr) {
            int frame = r * o.frames + fr;
            switch (fmt) {
            case Fmt::BGRA: case Fmt::BGRX: fill_bgra(input, w, h, frame); break;
            case Fmt::UYVY: fill_422_packed(input, w, h, frame, false); break;
            case Fmt::YUY2: fill_422_packed(input, w, h, frame, true); break;
            case Fmt::NV12: fill_nv12_yv12(input, w, h, frame, false); break;
            case Fmt::YV12: fill_nv12_yv12(input, w, h, frame, true); break;
            case Fmt::P216: fill_16(input, w, h, frame, false); break;
            case Fmt::PA16: fill_16(input, w, h, frame, true); break;
            }

            double t0 = now_ms();
            VMX_ERR e = VMX_ERR_OK;
            switch (fmt) {
            case Fmt::BGRA: e = VMX_EncodeBGRA(inst, input.data(), w * 4, 0); break;
            case Fmt::BGRX: e = VMX_EncodeBGRX(inst, input.data(), w * 4, 0); break;
            case Fmt::UYVY: e = VMX_EncodeUYVY(inst, input.data(), w * 2, 0); break;
            case Fmt::YUY2: e = VMX_EncodeYUY2(inst, input.data(), w * 2, 0); break;
            case Fmt::NV12: e = VMX_EncodeNV12(inst, input.data(), w, input.data() + static_cast<size_t>(w) * h, w, 0); break;
            case Fmt::YV12: {
                BYTE* u = input.data() + static_cast<size_t>(w) * h;
                BYTE* v = u + static_cast<size_t>(w / 2) * (h / 2);
                e = VMX_EncodeYV12(inst, input.data(), w, u, w / 2, v, w / 2, 0); break;
            }
            case Fmt::P216: e = VMX_EncodeP216(inst, input.data(), w * 2, 0); break;
            case Fmt::PA16: e = VMX_EncodePA16(inst, input.data(), w * 2, 0); break;
            }
            double t1 = now_ms();
            int n = VMX_SaveTo(inst, wire.data(), static_cast<int>(wire.size()));
            double t2 = now_ms();
            if (e != VMX_ERR_OK || n <= 0) { std::fprintf(stderr, "encode/save failed e=%d n=%d\n", e, n); return 2; }

            totalBytes += n;

            e = VMX_LoadFrom(inst, wire.data(), n);
            double t3 = now_ms();
            if (e != VMX_ERR_OK) { std::fprintf(stderr, "load failed %d\n", e); return 3; }

            switch (fmt) {
            case Fmt::BGRA: e = VMX_DecodeBGRA(inst, out.data(), w * 4); outBytes = static_cast<size_t>(w) * h * 4; break;
            case Fmt::BGRX: e = VMX_DecodeBGRX(inst, out.data(), w * 4); outBytes = static_cast<size_t>(w) * h * 4; break;
            case Fmt::UYVY: e = VMX_DecodeUYVY(inst, out.data(), w * 2); outBytes = static_cast<size_t>(w) * h * 2; break;
            case Fmt::YUY2: e = VMX_DecodeYUY2(inst, out.data(), w * 2); outBytes = static_cast<size_t>(w) * h * 2; break;
            case Fmt::NV12: e = VMX_DecodeUYVY(inst, out.data(), w * 2); outBytes = static_cast<size_t>(w) * h * 2; break;
            case Fmt::YV12: e = VMX_DecodeUYVY(inst, out.data(), w * 2); outBytes = static_cast<size_t>(w) * h * 2; break;
            case Fmt::P216: e = VMX_DecodeP216(inst, out.data(), w * 2); outBytes = static_cast<size_t>(w) * h * 4; break;
            case Fmt::PA16: e = VMX_DecodePA16(inst, out.data(), w * 2); outBytes = static_cast<size_t>(w) * h * 6; break;
            }
            double t4 = now_ms();
            if (e != VMX_ERR_OK) { std::fprintf(stderr, "decode failed %d\n", e); return 4; }

            uint64_t sh = fnv1a(wire.data(), static_cast<size_t>(n));
            streamHash ^= sh + 0x9e3779b97f4a7c15ull + (streamHash << 6) + (streamHash >> 2);
            uint64_t oh = fnv1a(out.data(), outBytes);
            outHash ^= oh + 0x9e3779b97f4a7c15ull + (outHash << 6) + (outHash >> 2);

            double p0 = now_ms();
            if (fmt == Fmt::BGRA || fmt == Fmt::BGRX) {
                e = VMX_DecodePreviewBGRA(inst, preview.data(), (w / 8) * 4);
            }
            double p1 = now_ms();
            if (e == VMX_ERR_OK && (fmt == Fmt::BGRA || fmt == Fmt::BGRX)) {
                uint64_t ph = fnv1a(preview.data(), static_cast<size_t>(w / 8) * (h / 8) * 4);
                prevHash ^= ph + 0x9e3779b97f4a7c15ull + (prevHash << 6) + (prevHash >> 2);
            }

            encMs += t1 - t0; saveMs += t2 - t1; loadMs += t3 - t2; decMs += t4 - t3; prevMs += p1 - p0;
            ++frames;
        }
    }
    VMX_Destroy(inst);
    std::printf("%dx%d %s T=%d Q=%d frames=%d | enc %.3f save %.3f load %.3f dec %.3f prev %.3f total %.3f ms | bytes/frame %d | stream %016llx out %016llx prev %016llx\n",
        w, h, o.format.c_str(), o.threads, o.quality, frames,
        encMs / frames, saveMs / frames, loadMs / frames, decMs / frames, prevMs / frames,
        (encMs + saveMs + loadMs + decMs + prevMs) / frames, totalBytes / frames,
        static_cast<unsigned long long>(streamHash),
        static_cast<unsigned long long>(outHash),
        static_cast<unsigned long long>(prevHash));
    return 0;
}
