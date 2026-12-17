# Hybrid Vulkan Compute + CPU Entropy Guide

`libvmx` provides an optional, **100% VMX1 bit-exact** hybrid architecture that splits intra-frame video coding between GPU compute and CPU entropy:

- **GPU Compute** handles massively parallel per-pixel / per-block work:
  - Color conversion (`BGRA` / `BGRX` ↔ `YUV4224`, BT.601 & BT.709)
  - 8×8 integer FDCT / IDCT
  - Quantization / inverse quantization and zigzag compaction
  - Optional GPU alpha-presence scan (`nonOpaqueFlag`)
- **CPU (AVX2/BMI2, AVX-512, or portable scalar/NEON)** handles sequential Exp-Golomb AC entropy coding and slice framing (`VMX_EncodeFromCompactBlocks` / `VMX_DecodeToCompactBlocks`).

Existing CPU-only callers (`VMX_Create`, `VMX_EncodeBGRA`, `VMX_DecodeBGRA`, `VMX_SaveTo`, `VMX_LoadFrom`, etc.) are completely unaffected, and Vulkan is strictly opt-in (`-DVMX_BUILD_VULKAN=ON`).

---

## Architecture & Data Flow

### Hybrid Encode (GPU texture/buffer → VMX1 bitstream)
1. Call `VMX_GetHybridQuantParams(instance, &qp)` and `VMX_GetHybridLayout(instance, planeCount, layout)`.
2. Run the GPU compute pass (`vulkan/shaders/vmx_encode_bgra.comp` or your own Metal/HLSL/WGSL equivalent) to produce:
   - Per-block headers (`VMX_HYBRID_BLOCK_HDR`: quantized DC, per-slice AC word offset, 64-bit nonzero AC mask).
   - Compact packed `int16` AC pairs (`uint32_t[]`), written only for nonzero coefficients.
   - Optional `nonOpaqueFlag` in `AtomicCur.Cursors[4 * SliceCount]` (eliminates full-frame CPU alpha scanning).
3. Read back only the block headers and the actually used AC words per slice (~4–8 MiB at 4K instead of 31.6 MiB raw BGRA).
4. Call `VMX_EncodeFromCompactBlocks(instance, planes, planeCount, interlaced)` followed by `VMX_SaveTo(instance, dst, maxLen)`.

> **Adaptive bitrate note:** `VMX_SaveTo` updates `instance->Quality` after each frame to track the profile's target bitrate. Always synchronize `VMX_GetQuality` / `VMX_SetQuality` (and re-fetch `VMX_GetHybridQuantParams` when `qp.quality` changes) so the GPU quantization matrix matches the quality written into the VMX1 frame header.

### Hybrid Decode (VMX1 bitstream → GPU texture/buffer)
1. Call `VMX_LoadFrom(instance, src, len)`.
2. Call `VMX_GetHybridQuantParams(instance, &qp)` and `VMX_GetHybridLayout(instance, planeCount, layout)`.
3. Call `VMX_DecodeToCompactBlocks(instance, planes, planeCount)` to decode DC + sparse AC coefficients on CPU (skipping CPU IDCT, YUV→RGB, and full-frame output zero-fill).
4. Upload only the block headers and used AC words to GPU (4.6×–7.5× smaller than raw BGRA).
5. Run the GPU compute pass (`vulkan/shaders/vmx_decode_bgra.comp` or your own shader) to reconstruct bit-exact `BGRA` / `RGBA` pixels directly into GPU memory.

---

## Building with Vulkan Support

### Prerequisites
- CMake 3.16+
- C++17 compiler (MSVC 2022, Clang, or GCC)
- Vulkan SDK (only required when `-DVMX_BUILD_VULKAN=ON`; `glslc` is only needed if you modify `.comp` shaders and regenerate `vulkan/shaders/vmx_vulkan_shaders.inl`)

### Windows (MSVC)
```powershell
cmake -S tests -B build-vk -G "Visual Studio 17 2022" -A x64 -DVMX_BUILD_VULKAN=ON
cmake --build build-vk --config Release --parallel
ctest --test-dir build-vk -C Release --output-on-failure
```

### Linux (GCC / Clang)
```bash
cmake -S tests -B build-vk -DCMAKE_BUILD_TYPE=Release -DVMX_BUILD_VULKAN=ON
cmake --build build-vk -j
ctest --test-dir build-vk --output-on-failure
```

### CPU-Only Build (Windows, Linux, macOS, ARM64 / Android)
Omit `-DVMX_BUILD_VULKAN=ON` (default `OFF`). No Vulkan headers or libraries are required. The compact-block C API (`src/vmxcodec_hybrid.h`) is always compiled in with AVX2/BMI2 fast paths on x86_64 and portable scalar fallbacks on ARM64 / NEON.

---

## Quick Start: Standalone Vulkan Helper (`vulkan/vmx_vulkan.h`)

```cpp
#include "vmxcodec.h"
#include "vmxcodec_hybrid.h"
#include "vmx_vulkan.h"

// 1. Create a Vulkan context (its own VkDevice), or wrap your engine's device with
//    VMX_VulkanCreateExternal(physDev, device, computeQueue, queueFamilyIndex).
VMX_VulkanContext* vk = VMX_VulkanCreateStandalone();
if (vk) {
    VMX_SIZE sz = { 3840, 2160 };   // width must be a multiple of 16 for the GPU path
    VMX_INSTANCE* enc = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
    VMX_INSTANCE* dec = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);

    // Hybrid GPU encode: BGRA pixels already in a device-local VkBuffer -> VMX1 bitstream.
    // Returns the encoded length, or 0 on error (fall back to VMX_EncodeBGRA then).
    int encodedLen = VMX_VulkanEncodeFromDeviceBuffer(vk, enc, srcBgraBuf, /*stridePixels=*/sz.width,
                                                      /*hasAlpha=*/true, bitstreamBuf, bitstreamCap);

    // Hybrid GPU decode: VMX1 bitstream -> BGRA pixels in a device-local VkBuffer.
    VMX_ERR err = VMX_VulkanDecodeToDeviceBuffer(vk, dec, bitstreamBuf, encodedLen,
                                                 dstBgraBuf, /*stridePixels=*/sz.width, /*hasAlpha=*/true);

    VMX_Destroy(enc);
    VMX_Destroy(dec);
    VMX_VulkanDestroy(vk);
}
```

### Integrating into Existing GPU Engines (Vulkan / Android / Metal / DX12)
- **Vulkan (Windows, Linux, Android):** All three shaders (`vmx_encode_bgra.comp`, `vmx_decode_bgra.comp`, and `vmx_encode_nv12.comp` for camera NV12 and NV21 input) use pure `#version 450` GLSL with **no** `int16`/`int64`/`subgroup` extensions, making them compatible with desktop and mobile Vulkan 1.1+ GPUs. For maximum performance, keep `AtomicCur` (`SliceCursors`) in `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT` memory (zeroed via `vkCmdFillBuffer` or a transfer copy) rather than host-visible RAM.
- **Android GLES 3.1 & iOS Metal:** Pre-generated, validated `#version 310 es` compute shaders live in `vulkan/shaders/gles31/`, and all three shaders cross-compile cleanly to Metal MSL 2.1 via `spirv-cross`. See [docs/ANDROID_MOBILE.md](ANDROID_MOBILE.md) for mobile workgroup sizing, camera NV12 / NV21 integration, and Android NDK CMake setup.
- **DirectX 12 / WebGPU:** Port only the compute kernels to HLSL/WGSL and call `VMX_GetHybridQuantParams`, `VMX_GetHybridLayout`, `VMX_EncodeFromCompactBlocks`, and `VMX_DecodeToCompactBlocks` from `src/vmxcodec_hybrid.h`.

---

## Bit-Exactness & Performance

Verified with `tests/vulkan_hybrid_test.cpp` (**0 bit differences** on encode, **0 pixel differences** on decode across 1080p/4K, BT.601/BT.709, BGRA/BGRX, LQ/SQ/HQ profiles):

### GPU-Resident 4K (`3840×2160`, 8 threads) vs Optimized CPU `libvmx`

| Hardware | Mode | CPU (ms) | Hybrid GPU (ms) | Speedup |
| --- | --- | ---: | ---: | ---: |
| RTX A6000 + Threadripper PRO 3945WX | 4K BGRA Decode | 7.41 | 2.97 | **2.50×** |
| RTX A6000 + Threadripper PRO 3945WX | 4K BGRX Decode | 6.43 | 1.78 | **3.62×** |
| RTX A6000 + Threadripper PRO 3945WX | 4K BGRX Encode | 3.52 | 2.40 | **1.47×** (2.05× CPU savings) |
| RTX 5090 + Ryzen 9 9950X3D | 4K BGRA Decode | 6.21 | 2.23 | **2.78×** |
| RTX 5090 + Ryzen 9 9950X3D | 4K BGRX Decode | 5.35 | 1.30 | **4.12×** (770 FPS) |
| RTX 5090 + Ryzen 9 9950X3D | 4K BGRX Encode | 4.36 | 2.80 | **1.56×** (2.29× CPU savings) |

### End-to-end benchmark (`vmx_vulkan_e2e_bench`)

The table above is the GPU-resident case on one synthetic frame. `tests/vulkan_e2e_bench.cpp`
measures the rest: four content types (graphics, camera-like, mixed, noise), 1080p and 4K,
BGRA and BGRX, and both data placements:

- **Source/destination on the GPU** (render engine, Unreal texture): the CPU path pays a
  full-frame readback (encode) or upload (decode).
- **Source/destination in system RAM** (capture card, file, CPU renderer): the hybrid path pays a
  full-frame upload (encode) or readback (decode).

It prints wall time and process CPU time per frame (median), the GPU wait vs CPU entropy split,
the Vulkan submit+fence round trip, and checks that every case is bit-exact.

```powershell
cmake -S tests -B build-vk -G "Visual Studio 17 2022" -A x64 -DVMX_BUILD_VULKAN=ON
cmake --build build-vk --config Release --target vmx_vulkan_e2e_bench
.\build-vk\Release\vmx_vulkan_e2e_bench.exe > e2e.md
```

Options: `--res 1080|4k|all`, `--threads N` (default 8), `--iters N`, `--content graphics,camera,mixed,noise`,
`--device N`. On a software Vulkan device (llvmpipe/lavapipe, SwiftShader) it warns that GPU and transfer
timings are not GPU speed; only the CPU-side columns are meaningful there.

Results from Dec 17, 2026 (8 threads, OMT_SQ Q85, Unreal Editor and another application running on the same GPU at about
40% load, all 16 cases bit-exact). "Before" is the first run; "after" is the same machines and load once the
compact entropy code was vectorized (#33). Speedup is CPU wall time / hybrid wall time; below 1 the CPU path is
faster. Runs vary by about ±15% between them, so only the noise rows changed beyond that.

| Case | RTX A6000 + TR PRO 3945WX, before | after | RTX 5090 + Ryzen 9 9950X3D, before | after |
| --- | ---: | ---: | ---: | ---: |
| Encode, frame on GPU, graphics/camera/mixed BGRX, 1080p | 1.28–1.54× | 1.24–1.38× | 1.17–1.70× | 1.24–1.73× |
| Encode, frame on GPU, graphics/camera/mixed BGRX, 4K | 1.51–1.80× | 1.64–1.98× | 1.27–1.97× | 1.39–2.58× |
| Decode, frame to GPU, graphics/camera/mixed BGRX, 1080p | 1.77–2.44× | 1.74–2.26× | 1.73–2.23× | 1.85–2.24× |
| Decode, frame to GPU, graphics/camera/mixed BGRX, 4K | 2.08–2.80× | 1.90–2.58× | 1.54–2.81× | 1.65–2.36× |
| Mixed content with alpha (BGRA), frame on GPU | 0.99–1.52× | 1.19–1.58× | 0.84–1.64× | 0.84–1.75× |
| Noise (worst case), frame on GPU | 0.73–0.98× | 0.96–1.15× | 0.58–0.76× | 0.70–1.02× |
| Frame in system RAM, any content | 0.31–0.65× | 0.31–0.71× | 0.20–0.65× | 0.27–0.64× |

4K noise, CPU entropy step of the hybrid path, ms per frame (before → after):

| Card | Encode BGRA | Encode BGRX | Decode BGRA | Decode BGRX |
| --- | ---: | ---: | ---: | ---: |
| RTX A6000 | 11.66 → 9.15 | 7.12 → 5.34 | 8.19 → 7.36 | 4.93 → 4.49 |
| RTX 5090 | 6.96 → 4.88 | 4.57 → 3.18 | 5.15 → 3.71 | 3.28 → 2.38 |

The gain on the GPU side comes mostly from not moving the raw frame over PCIe (about 0.5 ms at 1080p and
1.4–2.3 ms at 4K each way); a frame that already sits in RAM pays that transfer on the hybrid side instead.
Before #33, the hybrid path's CPU entropy step on noise took longer than the whole CPU encode; it is now below
it on both cards. What remains on high-entropy content is the GPU wait, which grows with the amount of compact
data the shader writes to (encode) or reads from (decode) system memory: at 4K about 4 MB for graphics against
25–40 MB for noise. The hybrid wall time is the GPU wait plus the entropy step, since the two run one after the
other within a frame.

