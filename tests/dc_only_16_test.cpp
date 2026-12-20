// 10-bit DC-only block regression test.
// Near-flat P216 and PA16 frames produce many 8x8 blocks whose AC coefficients
// all quantize to zero. Every decode path must fill such a block the same way:
// the AVX2 path and the 128-bit path (x86 SSE, ARM NEON) are compared directly
// where AVX2 is available, and the frozen hashes tie every platform together.
//
// Run with --print to regenerate the hash table.
#include "../src/vmxcodec.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint64_t fnv(const BYTE* p, size_t n, uint64_t h) {
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

struct Case { bool alpha; int quality; uint64_t stream, out; };

static const int W = 256, H = 128;

static void fill(std::vector<unsigned short>& buf, bool alpha, int frame) {
    const int planes = alpha ? 3 : 2;
    buf.assign(static_cast<size_t>(W) * H * planes, 0);
    uint32_t s = 0x9e3779b9u + static_cast<uint32_t>(frame) * 7919u;
    auto next = [&]() { s = s * 1664525u + 1013904223u; return s >> 8; };
    static const int amps[] = { 0, 1, 2, 3, 5, 8, 16, 40 };
    for (int p = 0; p < planes; ++p) {
        unsigned short* d = buf.data() + static_cast<size_t>(p) * W * H;
        for (int ty = 0; ty < H; ty += 8) for (int tx = 0; tx < W; tx += 16) {
            int base = static_cast<int>(next() % 1024);
            int amp = amps[next() % 8];
            bool ramp = (next() % 6) == 0;
            for (int y = 0; y < 8; ++y) for (int x = 0; x < 16; ++x) {
                int v = base + (ramp ? (x + y) : 0);
                if (amp) v += static_cast<int>(next() % (2 * amp + 1)) - amp;
                v = v < 0 ? 0 : v > 1023 ? 1023 : v;
                d[static_cast<size_t>(ty + y) * W + tx + x] = static_cast<unsigned short>(v << 6);
            }
        }
    }
}

// Encodes and decodes 2 frames; returns stream and output hashes.
static bool run(const Case& c, int avx2, uint64_t& stream, uint64_t& out) {
    VMX_INSTANCE* inst = VMX_Create({W, H}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
    if (!inst) return false;
    if (avx2 == 0) inst->avx2 = 0;
    else if (!inst->avx2) { VMX_Destroy(inst); return false; }
    VMX_SetThreads(inst, 1);
    VMX_SetQuality(inst, c.quality);
    const int planes = c.alpha ? 3 : 2;
    std::vector<unsigned short> in;
    std::vector<BYTE> wire(static_cast<size_t>(W) * H * 16);
    std::vector<unsigned short> dec(static_cast<size_t>(W) * H * planes);
    stream = 1469598103934665603ull;
    out = 1469598103934665603ull;
    bool ok = true;
    for (int f = 0; f < 2 && ok; ++f) {
        fill(in, c.alpha, f);
        BYTE* src = reinterpret_cast<BYTE*>(in.data());
        VMX_ERR e = c.alpha ? VMX_EncodePA16(inst, src, W * 2, 0) : VMX_EncodeP216(inst, src, W * 2, 0);
        int n = VMX_SaveTo(inst, wire.data(), static_cast<int>(wire.size()));
        ok = e == VMX_ERR_OK && n > 0 && VMX_LoadFrom(inst, wire.data(), n) == VMX_ERR_OK;
        if (!ok) break;
        stream = fnv(wire.data(), static_cast<size_t>(n), stream);
        BYTE* dst = reinterpret_cast<BYTE*>(dec.data());
        e = c.alpha ? VMX_DecodePA16(inst, dst, W * 2) : VMX_DecodeP216(inst, dst, W * 2);
        ok = e == VMX_ERR_OK;
        out = fnv(dst, dec.size() * 2, out);
    }
    VMX_Destroy(inst);
    return ok;
}

static Case cases[] = {
    {false, 30, 0xab9c46786006ba87ull, 0x9618d7f080050ec3ull},
    {false, 60, 0x6fe6b09770502669ull, 0xb40d1da4ec45b643ull},
    {false, 85, 0x53c296628db58e52ull, 0x937159d89e19e5f2ull},
    {false, 100, 0xdd1ef7e14538ecfeull, 0x4e9e36a12c26f612ull},
    {true, 30, 0xf970d12143352bd3ull, 0xf41cf50f6c59f0a3ull},
    {true, 60, 0x11deb06db6a881e9ull, 0xdc102efbbea4de23ull},
    {true, 85, 0x99bc51c8b84bc0fcull, 0x2b39f2e629243393ull},
    {true, 100, 0x2cd2c0d32c43120cull, 0xef0c9c97573e6082ull},
};

int main(int argc, char** argv) {
    const bool print = argc > 1 && std::strcmp(argv[1], "--print") == 0;
    int fails = 0;
    for (Case& c : cases) {
        uint64_t s0, o0;
        if (!run(c, 0, s0, o0)) { std::printf("FAIL %s q%d: encode/decode error\n", c.alpha ? "PA16" : "P216", c.quality); ++fails; continue; }
        uint64_t s1, o1;
        if (run(c, 1, s1, o1) && (s1 != s0 || o1 != o0)) {
            std::printf("AVX2/128 MISMATCH %s q%d: stream %016llx/%016llx out %016llx/%016llx\n",
                c.alpha ? "PA16" : "P216", c.quality,
                (unsigned long long)s1, (unsigned long long)s0, (unsigned long long)o1, (unsigned long long)o0);
            ++fails;
        }
        if (print) {
            std::printf("    {%s, %d, 0x%016llxull, 0x%016llxull},\n", c.alpha ? "true" : "false", c.quality,
                (unsigned long long)s0, (unsigned long long)o0);
        } else if (s0 != c.stream || o0 != c.out) {
            std::printf("HASH MISMATCH %s q%d: got stream=%016llx out=%016llx want stream=%016llx out=%016llx\n",
                c.alpha ? "PA16" : "P216", c.quality,
                (unsigned long long)s0, (unsigned long long)o0, (unsigned long long)c.stream, (unsigned long long)c.out);
            ++fails;
        }
    }
    std::printf("dc_only_16: %d failures\n", fails);
    return fails ? 1 : 0;
}
