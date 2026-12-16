// Golden bit-exactness regression test for libvmx.
// Frozen hashes were produced by the unmodified fork before the optimization
// series. Any change to the bitstream, decoded pixels or preview output fails.
//
// Run with --print to regenerate the initializer table after an intentional
// bitstream change.
#include "../src/vmxcodec.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static uint64_t h = 1469598103934665603ull;
static void hash_reset() { h = 1469598103934665603ull; }
static void hash_bytes(const void* p, size_t n) {
    const BYTE* b = static_cast<const BYTE*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
}
static uint64_t mix(uint64_t cur, uint64_t v) {
    return cur ^ (v + 0x9e3779b97f4a7c15ull + (cur << 6) + (cur >> 2));
}

enum class Fmt { BGRA, BGRX, UYVY, YUY2, NV12, YV12, P216, PA16 };

struct Case {
    const char* name;
    int w, h;
    Fmt fmt;
    int quality;
    int dcshift;
    int interlaced;
    int frames;
    uint64_t streamHash;
    uint64_t outHash;
    uint64_t previewHash;
};

static void fill_input(std::vector<BYTE>& buf, int w, int h, Fmt fmt, int frame) {
    uint32_t s = 0x12345u + static_cast<uint32_t>(frame) * 7919u;
    auto next = [&]() { s = s * 1664525u + 1013904223u; return s; };
    switch (fmt) {
    case Fmt::BGRA:
    case Fmt::BGRX:
        buf.resize(static_cast<size_t>(w) * h * 4 + 64);
        for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
            uint32_t n = next();
            unsigned x = static_cast<unsigned>(i % w), y = static_cast<unsigned>(i / w);
            unsigned r = (x * 3 + y * 2 + frame * 5 + ((n >> 8) & 15)) & 255;
            unsigned g = ((x ^ (y * 3)) + frame * 7 + ((n >> 16) & 15)) & 255;
            unsigned b = (x / 3 + y * 5 + frame * 3 + ((n >> 24) & 15)) & 255;
            buf[i * 4 + 0] = static_cast<BYTE>(b);
            buf[i * 4 + 1] = static_cast<BYTE>(g);
            buf[i * 4 + 2] = static_cast<BYTE>(r);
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

struct Result { uint64_t stream, out, preview; };

static Result run_case(const Case& c, int threads, bool force_avx2_off, bool preview_only_check) {
    VMX_INSTANCE* inst = VMX_Create({c.w, c.h}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
    if (!inst) { std::fprintf(stderr, "create failed %s\n", c.name); std::exit(2); }
    VMX_SetThreads(inst, threads);
    if (force_avx2_off) inst->avx2 = 0;
    VMX_SetEncodingParameters(inst, 0, 0, 0, c.dcshift);
    VMX_SetQuality(inst, c.quality);

    int outBpp = (c.fmt == Fmt::BGRA || c.fmt == Fmt::BGRX) ? 4 :
                 (c.fmt == Fmt::P216 || c.fmt == Fmt::PA16) ? 2 : 2;
    int outPlanes = (c.fmt == Fmt::PA16) ? 3 : (c.fmt == Fmt::P216) ? 2 : 1;
    int outStride = c.w * outBpp + 64;
    std::vector<BYTE> out(static_cast<size_t>(outStride) * c.h * outPlanes + 256, 0);

    int pw = inst->PreviewSize.width, ph = inst->PreviewSize.height;
    int prevStride = pw * 2 + 64;
    std::vector<BYTE> prev(static_cast<size_t>(prevStride) * ph + 256, 0);

    std::vector<BYTE> input;
    std::vector<BYTE> wire(static_cast<size_t>(c.w) * c.h * 8 + 65536);

    uint64_t hs = 0, ho = 0, hp = 0;
    for (int f = 0; f < c.frames; ++f) {
        fill_input(input, c.w, c.h, c.fmt, f);
        VMX_ERR e = VMX_ERR_OK;
        switch (c.fmt) {
        case Fmt::BGRA: e = VMX_EncodeBGRA(inst, input.data(), c.w * 4, c.interlaced); break;
        case Fmt::BGRX: e = VMX_EncodeBGRX(inst, input.data(), c.w * 4, c.interlaced); break;
        case Fmt::UYVY: e = VMX_EncodeUYVY(inst, input.data(), c.w * 2, c.interlaced); break;
        case Fmt::YUY2: e = VMX_EncodeYUY2(inst, input.data(), c.w * 2, c.interlaced); break;
        case Fmt::NV12: e = VMX_EncodeNV12(inst, input.data(), c.w, input.data() + static_cast<size_t>(c.w) * c.h, c.w, c.interlaced); break;
        case Fmt::YV12: {
            BYTE* u = input.data() + static_cast<size_t>(c.w) * c.h;
            BYTE* v = u + static_cast<size_t>(c.w / 2) * (c.h / 2);
            e = VMX_EncodeYV12(inst, input.data(), c.w, u, c.w / 2, v, c.w / 2, c.interlaced); break;
        }
        case Fmt::P216: e = VMX_EncodeP216(inst, input.data(), c.w * 2, c.interlaced); break;
        case Fmt::PA16: e = VMX_EncodePA16(inst, input.data(), c.w * 2, c.interlaced); break;
        }
        int n = VMX_SaveTo(inst, wire.data(), static_cast<int>(wire.size()));
        if (e != VMX_ERR_OK || n <= 0) { std::fprintf(stderr, "encode failed %s\n", c.name); std::exit(2); }
        hash_reset();
        hash_bytes(wire.data(), static_cast<size_t>(n));
        hs = mix(hs, h);

        int previewLen = VMX_GetEncodedPreviewLength(inst);
        if (preview_only_check) {
            VMX_SetEncodingParameters(inst, 0, 0, 0, c.dcshift);
            if (VMX_LoadFrom(inst, wire.data(), previewLen) != VMX_ERR_OK) {
                std::fprintf(stderr, "preview load failed %s\n", c.name); std::exit(2);
            }
            VMX_SIZE psz0 = inst->PreviewSize;
            if (c.interlaced) psz0 = inst->PreviewSizeInterlaced;
            int pstride0 = psz0.width * 2 + 64;
            std::fill(prev.begin(), prev.end(), 0);
            e = VMX_DecodePreviewUYVY(inst, prev.data(), pstride0);
            if (e != VMX_ERR_OK) { std::fprintf(stderr, "preview failed %s\n", c.name); std::exit(2); }
            hash_reset();
            for (int y = 0; y < psz0.height; ++y)
                hash_bytes(prev.data() + static_cast<size_t>(y) * pstride0, static_cast<size_t>(psz0.width) * 2);
            hp = mix(hp, h);
            continue;
        }
        if (VMX_LoadFrom(inst, wire.data(), n) != VMX_ERR_OK) {
            std::fprintf(stderr, "load failed %s\n", c.name); std::exit(2);
        }

        switch (c.fmt) {
        case Fmt::BGRA: e = VMX_DecodeBGRA(inst, out.data(), outStride); break;
        case Fmt::BGRX: e = VMX_DecodeBGRX(inst, out.data(), outStride); break;
        case Fmt::UYVY:
        case Fmt::NV12:
        case Fmt::YV12: e = VMX_DecodeUYVY(inst, out.data(), outStride); break;
        case Fmt::YUY2: e = VMX_DecodeYUY2(inst, out.data(), outStride); break;
        case Fmt::P216: e = VMX_DecodeP216(inst, out.data(), outStride); break;
        case Fmt::PA16: e = VMX_DecodePA16(inst, out.data(), outStride); break;
        }
        if (e != VMX_ERR_OK) { std::fprintf(stderr, "decode failed %s\n", c.name); std::exit(2); }
        hash_reset();
        if (outPlanes == 1) {
            for (int y = 0; y < c.h; ++y) hash_bytes(out.data() + static_cast<size_t>(y) * outStride, static_cast<size_t>(c.w * outBpp));
        } else {
            for (int p = 0; p < outPlanes; ++p)
                for (int y = 0; y < c.h; ++y)
                    hash_bytes(out.data() + (static_cast<size_t>(p) * c.h + y) * outStride, static_cast<size_t>(c.w) * 2);
        }
        ho = mix(ho, h);

        VMX_SIZE psz = inst->PreviewSize;
        if (c.interlaced) psz = inst->PreviewSizeInterlaced;
        int pstride = psz.width * 2 + 64;
        int nbytes = psz.width * psz.height * 2;
        std::fill(prev.begin(), prev.end(), 0);
        e = VMX_DecodePreviewUYVY(inst, prev.data(), pstride);
        if (e != VMX_ERR_OK) { std::fprintf(stderr, "preview failed %s\n", c.name); std::exit(2); }
        hash_reset();
        for (int y = 0; y < psz.height; ++y)
            hash_bytes(prev.data() + static_cast<size_t>(y) * pstride, static_cast<size_t>(psz.width) * 2);
        (void)nbytes;
        hp = mix(hp, h);
        // Preview output must not depend on the encoding parameters left after LoadFrom.
    }
    VMX_Destroy(inst);
    return {hs, ho, hp};
}

static Case cases[] = {
    {"bgra_320x176", 320, 176, Fmt::BGRA, 80, 0, 0, 2, 0x21ec5bcc36cdde18ull, 0x3991b143fc717094ull, 0x23622266edba8402ull},
    {"bgrx_320x176", 320, 176, Fmt::BGRX, 80, 0, 0, 2, 0x3419eb5f1b29d1f6ull, 0xbffe89f0bfa07538ull, 0x23622266edba8402ull},
    {"uyvy_320x176", 320, 176, Fmt::UYVY, 80, 0, 0, 2, 0x1a19513ba1e71e1cull, 0x28f04d9bc1d393ebull, 0x9f2f64e085d6fc6dull},
    {"yuy2_320x176", 320, 176, Fmt::YUY2, 80, 0, 0, 2, 0x1a19513ba1e71e1cull, 0xaab2c698c38d07bbull, 0x9f2f64e085d6fc6dull},
    {"nv12_320x176", 320, 176, Fmt::NV12, 80, 0, 0, 2, 0x800e559d5dad2d1cull, 0xdd4f819f3778ad35ull, 0x979c8d6e3c55b2eeull},
    {"yv12_320x176", 320, 176, Fmt::YV12, 80, 0, 0, 2, 0x800e559d5dad2d1cull, 0xdd4f819f3778ad35ull, 0x979c8d6e3c55b2eeull},
    {"p216_320x176", 320, 176, Fmt::P216, 80, 0, 0, 2, 0x4ddc90e8e55989bdull, 0x33c96f5b7cf002edull, 0x371fb50c898e276full},
    {"pa16_320x176", 320, 176, Fmt::PA16, 80, 0, 0, 2, 0x576b0e82160737dbull, 0xf1198e5b93bb4af7ull, 0x371fb50c898e276full},
    // 322-wide rows are not a multiple of the 16/32-pixel SIMD block. These two
    // hashes were regenerated after the row-tail fix removed the old cross-row
    // write (which made the padding byte stream thread-order dependent).
    {"bgra_322x178", 322, 178, Fmt::BGRA, 80, 0, 0, 1, 0xf7fdf6298531c287ull, 0x81f8be39502cc1a6ull, 0xf7527d803fb2e374ull},
    {"uyvy_322x178", 322, 178, Fmt::UYVY, 80, 0, 0, 1, 0x241a588a739e712bull, 0xc5d0c90f54bf805aull, 0x23a9ac1fccdd4e7bull},
    {"p216_322x178", 322, 178, Fmt::P216, 80, 0, 0, 1, 0x08d2fc817a91e15cull, 0xb454ff1264ca3c3eull, 0x8b18a3ce96960574ull},
    {"pa16_322x178", 322, 178, Fmt::PA16, 80, 0, 0, 1, 0xabab4ce519f2d00eull, 0x5a68b592f6f5ba97ull, 0x8b18a3ce96960574ull},
    {"bgra_16x16", 16, 16, Fmt::BGRA, 80, 0, 0, 1, 0x327765fcb05af882ull, 0x45677837aebff976ull, 0x9973bd67a2f7dd42ull},
    {"uyvy_18x16", 18, 16, Fmt::UYVY, 80, 0, 0, 1, 0x385b2a3805ab28a7ull, 0x233ffa56b44f20b7ull, 0x52d0ca6eb81d7b51ull},
    {"p216_30x18", 30, 18, Fmt::P216, 80, 0, 0, 1, 0x7c7e3f6ce0526e25ull, 0xe45b59608ee279e6ull, 0x966554dd5a1da915ull},
    {"bgra_64x480_i", 64, 480, Fmt::BGRA, 80, 0, 1, 1, 0xe510c744bee1f976ull, 0x3b233da940233abbull, 0xace11cd340aa7281ull},
    {"uyvy_64x480_i", 64, 480, Fmt::UYVY, 80, 0, 1, 1, 0x9135c93767b4ccb5ull, 0x6e5c2bb492f7dffaull, 0xa0beb9afb7d455aaull},
    {"p216_64x480_i", 64, 480, Fmt::P216, 80, 0, 1, 1, 0xf9b4dd28537d52afull, 0x57f4c8229a1b6679ull, 0xe702af1f0c840a12ull},
    {"pa16_64x480_i", 64, 480, Fmt::PA16, 80, 0, 1, 1, 0x1dfb218a18b57be4ull, 0xff0b64338fd98595ull, 0xe702af1f0c840a12ull},
    {"bgra_320x176_q0", 320, 176, Fmt::BGRA, 0, 0, 0, 1, 0x782a8ce4768c54f3ull, 0x5be71efb9c458cc3ull, 0xb5b12dcc9965a54eull},
    {"bgra_320x176_q98", 320, 176, Fmt::BGRA, 98, 0, 0, 1, 0x742328f5bb7ae129ull, 0x36ba538d2907e59full, 0xb5b12dcc9965a54eull},
    {"bgra_320x176_dc1", 320, 176, Fmt::BGRA, 80, 1, 0, 1, 0x9c026292b8ce38a7ull, 0xa8c4978b7900c0aeull, 0xa3fda5235a93c83bull},
    {"bgra_320x176_dc2", 320, 176, Fmt::BGRA, 80, 2, 0, 1, 0xedc7401255bf61faull, 0x5a04cb62fee7a5efull, 0x47ffead05386ef45ull},
    {"bgra_320x176_dc3", 320, 176, Fmt::BGRA, 80, 3, 0, 1, 0xd11c4f03e1aaf8fdull, 0x7c26e27c3a111d98ull, 0xb5b12dcc9965a54eull},
};

int main(int argc, char** argv) {
    bool printMode = argc > 1 && std::strcmp(argv[1], "--print") == 0;
    if (printMode) {
        std::printf("static Case cases[] = {\n");
        for (const Case& c : cases) {
            Result r = run_case(c, 1, false, false);
            std::printf("    {\"%s\", %d, %d, Fmt::%s, %d, %d, %d, %d, 0x%016llxull, 0x%016llxull, 0x%016llxull},\n",
                        c.name, c.w, c.h,
                        c.fmt == Fmt::BGRA ? "BGRA" : c.fmt == Fmt::BGRX ? "BGRX" : c.fmt == Fmt::UYVY ? "UYVY" :
                        c.fmt == Fmt::YUY2 ? "YUY2" : c.fmt == Fmt::NV12 ? "NV12" : c.fmt == Fmt::YV12 ? "YV12" :
                        c.fmt == Fmt::P216 ? "P216" : "PA16",
                        c.quality, c.dcshift, c.interlaced, c.frames,
                        static_cast<unsigned long long>(r.stream),
                        static_cast<unsigned long long>(r.out),
                        static_cast<unsigned long long>(r.preview));
        }
        std::printf("};\n");
        return 0;
    }
    int fails = 0;
    for (const Case& c : cases) {
        Result r = run_case(c, 1, false, false);
        if (r.stream != c.streamHash || r.out != c.outHash || r.preview != c.previewHash) {
            std::printf("GOLDEN MISMATCH %s: got stream=%016llx out=%016llx prev=%016llx want stream=%016llx out=%016llx prev=%016llx\n",
                c.name,
                static_cast<unsigned long long>(r.stream),
                static_cast<unsigned long long>(r.out),
                static_cast<unsigned long long>(r.preview),
                static_cast<unsigned long long>(c.streamHash),
                static_cast<unsigned long long>(c.outHash),
                static_cast<unsigned long long>(c.previewHash));
            ++fails;
        }
        // Other thread counts and the 128-bit path must be bit-exact with the golden reference.
        for (int threads : {2, 4}) {
            Result t = run_case(c, threads, false, false);
            if (t.stream != r.stream || t.out != r.out || t.preview != r.preview) {
                std::printf("THREAD MISMATCH %s T=%d: stream=%016llx/%016llx out=%016llx/%016llx prev=%016llx/%016llx\n",
                    c.name, threads,
                    static_cast<unsigned long long>(t.stream), static_cast<unsigned long long>(r.stream),
                    static_cast<unsigned long long>(t.out), static_cast<unsigned long long>(r.out),
                    static_cast<unsigned long long>(t.preview), static_cast<unsigned long long>(r.preview));
                ++fails;
            }
        }
        if ((c.w % 32) == 0) {
            Result noAvx = run_case(c, 1, true, false);
            if (noAvx.stream != r.stream || noAvx.out != r.out || noAvx.preview != r.preview) {
                std::printf("AVX2/128 MISMATCH %s: stream=%016llx/%016llx out=%016llx/%016llx prev=%016llx/%016llx\n",
                    c.name,
                    static_cast<unsigned long long>(noAvx.stream), static_cast<unsigned long long>(r.stream),
                    static_cast<unsigned long long>(noAvx.out), static_cast<unsigned long long>(r.out),
                    static_cast<unsigned long long>(noAvx.preview), static_cast<unsigned long long>(r.preview));
                ++fails;
            }
        }
        // Preview-only stream must decode the same preview image.
        Result pv = run_case(c, 1, false, true);
        if (pv.preview != r.preview) {
            std::printf("PREVIEW-ONLY MISMATCH %s: prev=%016llx/%016llx\n", c.name,
                static_cast<unsigned long long>(pv.preview), static_cast<unsigned long long>(r.preview));
            ++fails;
        }
    }
    if (!fails) {
        std::printf("golden: all %d cases bit-exact (threads, 128-bit path, preview-only)\n", static_cast<int>(sizeof(cases) / sizeof(cases[0])));
        return 0;
    }
    std::printf("golden: %d failures\n", fails);
    return 1;
}
