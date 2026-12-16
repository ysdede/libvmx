// libFuzzer-compatible decoder fuzz target for libvmx, with a deterministic
// standalone corpus driver so the same entry point runs under plain CTest
// (and under ASan/UBSan) without requiring Clang/libFuzzer.
#include "../src/vmxcodec.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static void exercise_decode(VMX_INSTANCE* inst) {
    const int w = inst->Planes[0].Size.width;
    const int h = inst->Planes[0].Size.height;
    const int prevW = inst->PreviewSize.width;
    const int prevH = inst->PreviewSize.height;
    const int strideY = std::max(16, w + 64);
    const int strideBgra = std::max(64, w * 4 + 64);
    std::vector<BYTE> out(static_cast<size_t>(strideBgra) * h * 4 + 4096, 0);
    std::vector<BYTE> prev(static_cast<size_t>(std::max(prevW * 4 + 64, 64)) * prevH * 2 + 4096, 0);
    int prevStride = std::max(prevW * 4 + 64, 64);
    VMX_DecodeBGRA(inst, out.data(), strideBgra);
    VMX_DecodeBGRX(inst, out.data(), strideBgra);
    VMX_DecodeUYVY(inst, out.data(), strideY);
    VMX_DecodeYUY2(inst, out.data(), strideY);
    VMX_DecodeUYVA(inst, out.data(), strideY);
    VMX_DecodeP216(inst, out.data(), strideY);
    VMX_DecodePA16(inst, out.data(), strideY);
    VMX_DecodePreviewBGRA(inst, prev.data(), prevStride);
    VMX_DecodePreviewUYVY(inst, prev.data(), prevStride);
    VMX_DecodePreviewYUY2(inst, prev.data(), prevStride);
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (!data || size == 0) return 0;
    VMX_INSTANCE* inst = VMX_Create({64, 64}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
    if (!inst) return 0;
    int len = static_cast<int>(std::min<size_t>(size, 1u << 20));
    if (VMX_LoadFrom(inst, const_cast<BYTE*>(data), len) == VMX_ERR_OK) {
        exercise_decode(inst);
        // SaveTo contract on whatever stream was accepted.
        BYTE small[16];
        for (int cap : {0, 1, 4, 8, 16}) VMX_SaveTo(inst, small, cap);
    }
    VMX_Destroy(inst);
    return 0;
}

#ifndef VMX_LIBFUZZER
static uint64_t rng_state = 0x123456789abcdef0ull;
static uint64_t rnd64() {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static std::vector<BYTE> make_valid(int fmtSel) {
    VMX_INSTANCE* inst = VMX_Create({64, 64}, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
    std::vector<BYTE> wire(1 << 20);
    std::vector<BYTE> in(64 * 64 * 8 + 64);
    for (size_t i = 0; i < in.size(); ++i) in[i] = static_cast<BYTE>((i * 37 + fmtSel * 11) & 255);
    VMX_ERR e = VMX_ERR_OK;
    switch (fmtSel) {
    case 0: e = VMX_EncodeBGRA(inst, in.data(), 64 * 4, 0); break;
    case 1: e = VMX_EncodeUYVY(inst, in.data(), 64 * 2, 0); break;
    case 2: e = VMX_EncodeP216(inst, in.data(), 64 * 2, 0); break;
    case 3: e = VMX_EncodePA16(inst, in.data(), 64 * 2, 0); break;
    case 4: e = VMX_EncodeNV12(inst, in.data(), 64, in.data() + 64 * 64, 64, 0); break;
    default: e = VMX_EncodeBGRX(inst, in.data(), 64 * 4, 0); break;
    }
    int n = (e == VMX_ERR_OK) ? VMX_SaveTo(inst, wire.data(), static_cast<int>(wire.size())) : 0;
    VMX_Destroy(inst);
    wire.resize(n > 0 ? static_cast<size_t>(n) : 0);
    return wire;
}

int main() {
    std::vector<std::vector<BYTE>> corpus;
    for (int f = 0; f < 6; ++f) corpus.push_back(make_valid(f));
    size_t ran = 0;
    // Seed with valid streams and preview prefixes.
    for (const auto& c : corpus) {
        LLVMFuzzerTestOneInput(c.data(), c.size());
        ++ran;
        for (size_t cut : {size_t(1), c.size() / 4, c.size() / 2, c.size() - 1}) {
            if (cut > 0 && cut < c.size()) {
                std::vector<BYTE> t(c.begin(), c.begin() + static_cast<ptrdiff_t>(cut));
                LLVMFuzzerTestOneInput(t.data(), t.size());
                ++ran;
            }
        }
    }
    // Random mutations of valid streams (header flips, truncation, byte corruption).
    for (int iter = 0; iter < 4000; ++iter) {
        const auto& base = corpus[static_cast<size_t>(rnd64() % corpus.size())];
        if (base.empty()) continue;
        std::vector<BYTE> m = base;
        int kind = static_cast<int>(rnd64() % 4);
        if (kind == 0) {
            size_t pos = static_cast<size_t>(rnd64() % m.size());
            m[pos] ^= static_cast<BYTE>(1u << (rnd64() & 7));
        } else if (kind == 1) {
            int flips = 1 + static_cast<int>(rnd64() % 8);
            for (int i = 0; i < flips; ++i) {
                size_t pos = static_cast<size_t>(rnd64() % m.size());
                m[pos] = static_cast<BYTE>(rnd64());
            }
        } else if (kind == 2) {
            size_t cut = static_cast<size_t>(rnd64() % m.size());
            m.resize(cut ? cut : 1);
        } else {
            size_t extra = static_cast<size_t>(rnd64() % 64);
            for (size_t i = 0; i < extra; ++i) m.push_back(static_cast<BYTE>(rnd64()));
        }
        if (m.size() > (1u << 20)) m.resize(1u << 20);
        LLVMFuzzerTestOneInput(m.data(), m.size());
        ++ran;
    }
    // Raw random buffers.
    for (int iter = 0; iter < 1000; ++iter) {
        size_t len = 1 + static_cast<size_t>(rnd64() % 512);
        std::vector<BYTE> m(len);
        for (auto& b : m) b = static_cast<BYTE>(rnd64());
        LLVMFuzzerTestOneInput(m.data(), m.size());
        ++ran;
    }
    std::printf("fuzz: %zu inputs exercised\n", ran);
    return 0;
}
#endif
