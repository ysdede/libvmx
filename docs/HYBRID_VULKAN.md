# Hybrid Vulkan Compute + Entropy Guide

`libvmx` provides an optional, **100% VMX1 bit-exact** hybrid architecture that splits intra-frame video coding between GPU compute and CPU entropy:

- **GPU Compute** handles massively parallel per-pixel / per-block work:
  - Color conversion (`BGRA` / `BGRX` ↔ `YUV4224`, BT.601 & BT.709)
  - 8×8 integer FDCT / IDCT
  - Quantization / inverse quantization and zigzag compaction
  - Optional GPU alpha-presence scan (`nonOpaqueFlag`)
- **CPU (AVX2/BMI2, AVX-512, or portable scalar/NEON)** handles sequential Exp-Golomb AC entropy coding and slice framing (`VMX_EncodeFromCompactBlocks` / `VMX_DecodeToCompactBlocks`).
- **GPU entropy (encode, Vulkan wrapper, on by default):** `vulkan/shaders/vmx_entropy_encode.comp` writes the Exp-Golomb DC/AC slice streams on the GPU as well, and the CPU only frames them (`VMX_SaveFromSliceStreams`). Output is byte-identical to the CPU entropy path. Decode entropy stays on the CPU.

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

#### GPU entropy variant (default in `vulkan/vmx_vulkan.cpp`)
2b. Keep the block headers and AC words in VRAM and run `vulkan/shaders/vmx_entropy_encode.comp` right after the encode pass in the same submit: one 256-thread workgroup per slice writes that slice's DC and AC Exp-Golomb streams, plus a per-slice byte length table and an overflow flag.
3b. Read back only the used stream words (the size of the final frame) and the length table.
4b. Call `VMX_SaveFromSliceStreams(instance, planeCount, interlaced, dcStreams, dcStride, acStreams, acStride, lengths, dst, maxLen)`. It writes the same header and slice framing as `VMX_SaveTo`, runs the same adaptive bitrate update, and returns 0 if a length is over the slice capacity.

If the shader reports an overflow, the wrapper re-encodes the frame on the CPU entropy path, so the result is always a valid frame. `VMX_VulkanSetGpuEntropy(ctx, false)` turns the GPU entropy pass off; `VMX_VulkanTiming::gpuEntropy` says which path encoded a frame.

The entropy shader needs 256 invocations per workgroup and 5 storage buffers, both above the Vulkan guaranteed minimums. On a device without them, or whose driver rejects the pipeline, the wrapper uses the CPU entropy path and `VMX_VulkanGetGpuEntropy` returns false.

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

### Pipelined & Multi-Channel Encode Ring (`VMX_VulkanEncodeRing`)

The synchronous `VMX_VulkanEncodeFromDeviceBuffer` call waits on a fence before returning, so each frame pays the full submit → compute → fence round trip sequentially. For high-FPS or multi-channel 4K streams, `VMX_VulkanEncodeRing` maintains `depth` (1–8, typically 2–3) independent slot pipelines (command buffer, fence, device-local compact buffers, host-cached stream output, and optional pinned host-staging upload buffer) on a single `VMX_VulkanContext`:

```cpp
// GPU-resident ring (enableHostStaging=false) or RAM-input ring (enableHostStaging=true).
VMX_VulkanEncodeRing* ring = VMX_VulkanCreateEncodeRing(vk, enc, /*hasAlpha=*/true,
                                                        /*depth=*/3, /*enableHostStaging=*/false);
if (ring) {
    const int depth = VMX_VulkanEncodeRingDepth(ring);
    for (int i = 0; i < totalFrames; i++) {
        int slot = i % depth;
        if (i >= depth) {
            int len = VMX_VulkanEncodeRingWait(ring, enc, slot, dstBuf, dstCap);
            // send/write VMX1 frame (len bytes)
        }
        VMX_VulkanEncodeRingSubmitDeviceBuffer(ring, enc, slot, gpuFrameBuf[slot], sz.width);
    }
    // Drain remaining in-flight slots
    for (int i = 0; i < depth; i++) {
        int slot = (totalFrames + i) % depth;
        int len = VMX_VulkanEncodeRingWait(ring, enc, slot, dstBuf, dstCap);
    }
    VMX_VulkanDestroyEncodeRing(ring);
}
```

- **Zero-copy RAM staging:** Create the ring with `enableHostStaging = true`, let your capture card or decoder write directly into `VMX_VulkanEncodeRingMapHostInput(ring, slot)`, and call `VMX_VulkanEncodeRingSubmitHost(ring, enc, slot, nullptr)` to avoid an extra CPU `memcpy`.
- **Multi-channel concurrency:** Multiple threads can each own a `VMX_INSTANCE*` + `VMX_VulkanEncodeRing*` sharing a single `VMX_VulkanContext*`; queue submissions are serialized internally.
- **Adaptive bitrate safety:** Each slot records the quantization quality and DC shift active at submit time and frames its stream with them in `VMX_VulkanEncodeRingWait`, so the VMX1 header always matches the GPU quantization. The settings you have on the `VMX_INSTANCE` are then put back and the bitrate step (`VMX_SetEncodingParameters` targets, `VMX_AdjustBitrate`) is applied to them, so changing the quality while frames are in flight works. Frames complete in the order you `Wait` for them: with depth N the quality reacts to a frame's size up to N-1 frames later than with the synchronous calls.
- **Overflow fallback:** If a slice stream does not fit, `Wait` entropy-codes the slot's own compact blocks on the CPU (read back from the slot, or the slot's host staging copy). It does not read your source buffer again once the GPU is done with it and does not touch the shared context, so other rings keep running. A device source buffer must stay unchanged until `Wait` returns, because the GPU reads it until then.
- **Threads and lifetime:** A ring and its `VMX_INSTANCE` belong to one thread at a time (submit and wait from the same thread, or lock). Destroy every ring before `VMX_VulkanDestroy` of its context.
- **Measured benefits (RTX 5090, 4K OMT_SQ Q85):** **1.51–1.98×** faster RAM upload than synchronous `depth=1`; **0.18–0.98 ms/frame** GPU-resident encode (`1,020–5,550 FPS`); **1,696–4,087 aggregate FPS** across 8× concurrent 4K channels using **0.3–0.5 CPU cores** (**60–97×** less CPU than saturating a 32-thread host).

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

- **Source/destination on the GPU** (render engine texture): the CPU path pays a
  full-frame readback (encode) or upload (decode).
- **Source/destination in system RAM** (capture card, file, CPU renderer): the hybrid path pays a
  full-frame upload (encode) or readback (decode).

It prints wall time and process CPU time per frame (median), the GPU wait vs CPU entropy split,
the Vulkan submit+fence round trip, the GPU execution time of each compute pass from timestamp queries
(`VMX_VulkanTiming::gpuShaderMs` / `gpuEntropyShaderMs`), and checks that every case is bit-exact. The
timestamp table is the one to read when other work shares the GPU: the wall time and GPU wait include
waiting for that work, the pass times do not.

```powershell
cmake -S tests -B build-vk -G "Visual Studio 17 2022" -A x64 -DVMX_BUILD_VULKAN=ON
cmake --build build-vk --config Release --target vmx_vulkan_e2e_bench
.\build-vk\Release\vmx_vulkan_e2e_bench.exe > e2e.md
```

Options: `--res 1080|4k|all`, `--threads N` (default 8), `--iters N`, `--content graphics,camera,mixed,noise`,
`--device N`, `--cpu-entropy` (encode with the CPU entropy path instead of the default GPU entropy pass). On a software Vulkan device (llvmpipe/lavapipe, SwiftShader) it warns that GPU and transfer
timings are not GPU speed; only the CPU-side columns are meaningful there.

Results from Dec 17, 2026 (8 threads, OMT_SQ Q85, 3D render workload running on the same GPU at about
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


#### GPU entropy on the encode side

Measured Dec 17, 2026 on the RTX A6000 + TR PRO 3945WX with this library path (`vmx_vulkan_e2e_bench --res all`,
default GPU entropy against `--cpu-entropy`). A 3D render workload was running on the same GPU (56–57% load),
for both runs. All cases were bit-exact. Hybrid encode with the frame on the GPU, ms per frame:

| Case | Wall, CPU entropy | Wall, GPU entropy | Entropy step, CPU → GPU | Process CPU time, CPU → GPU |
| --- | ---: | ---: | ---: | ---: |
| 1080p graphics BGRA | 0.92 | 0.79 | 0.28 → 0.10 | 1.32 → 0.26 |
| 1080p camera BGRA | 1.10 | 0.75 | 0.26 → 0.10 | 1.25 → 0.27 |
| 1080p mixed BGRA | 1.86 | 0.91 | 0.76 → 0.17 | 3.68 → 0.35 |
| 1080p noise BGRA | 3.95 | 1.19 | 2.79 → 0.26 | 16.56 → 1.12 |
| 1080p noise BGRX | 2.97 | 1.08 | 1.97 → 0.30 | 10.04 → 0.47 |
| 4K graphics BGRA | 2.69 | 1.77 | 1.09 → 0.23 | 4.20 → 0.43 |
| 4K camera BGRA | 2.96 | 1.45 | 0.79 → 0.24 | 3.87 → 0.45 |
| 4K mixed BGRA | 4.80 | 1.76 | 1.85 → 0.33 | 13.24 → 1.15 |
| 4K mixed BGRX | 2.72 | 1.24 | 1.00 → 0.31 | 6.30 → 0.50 |
| 4K noise BGRA | 12.18 | 4.02 | 8.85 → 0.89 | 63.09 → 2.82 |
| 4K noise BGRX | 7.88 | 2.45 | 5.25 → 0.48 | 38.99 → 2.22 |

"Entropy step" with GPU entropy is the CPU framing (`VMX_SaveFromSliceStreams`); the entropy shader's own time is
inside the GPU wait, which did not grow. Against the plain CPU encoder the hybrid encode with the frame on the GPU
went from 1.0–1.9× (0.97× on 4K noise BGRA) to 1.6–3.9×. With the frame in system RAM the upload still costs more
than the hybrid path saves at 1080p (0.31–0.70×) and on 4K graphics and camera content (0.51–0.68×); 4K mixed BGRA is
about even (1.02×) and 4K noise is ahead (1.44–1.94×). Decode is unchanged.

### Pipelined & multi-channel benchmark (`vmx_vulkan_pipeline_bench`)

`tests/vulkan_pipeline_bench.cpp` benchmarks the public `VMX_VulkanEncodeRing` API across a 4-frame rotating pool
(~132 MiB at 4K, larger than CPU L3 cache). Bit-exactness against CPU `VMX_EncodeBGRA`/`VMX_EncodeBGRX` is verified
in a pre-timing pass so verification overhead (`memcmp`) is excluded from the timed window.

```powershell
cmake -S tests -B build-vk -G "Visual Studio 17 2022" -A x64 -DVMX_BUILD_VULKAN=ON
cmake --build build-vk --config Release --target vmx_vulkan_pipeline_bench
.\build-vk\Release\vmx_vulkan_pipeline_bench.exe
```

Measured on an idle **NVIDIA GeForce RTX 5090 + AMD Ryzen 9 9950X3D (32 threads)**, OMT_SQ Q85, all 22 single-stream
and multi-channel cases verified bit-exact (`yes`):

#### Single-stream pipelined encode (ms/frame, lower is better)

`RAM ZeroCopy d=3` models a producer (e.g. capture card or decoder) writing directly into
`VMX_VulkanEncodeRingMapHostInput` and submitting with `srcHostPixels = nullptr`.

| Size | Content | Fmt | Stream MB | CPU 8T (RAM) | RAM Sync d=1 | RAM Pipe d=3 | RAM ZeroCopy d=3 | GPU Sync d=1 | GPU Pipe d=3 | CPU ms: CPU → RAM Pipe |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1080p | graphics | BGRX | 0.07 | 0.09 | 0.76 | 0.41 | 0.41 | 0.15 | **0.10** | 0.64 → 0.37 |
| 1080p | camera | BGRA | 0.08 | 0.21 | 0.79 | 0.40 | 0.40 | 0.13 | **0.09** | 1.51 → 0.37 |
| 1080p | mixed | BGRA | 1.68 | 0.61 | 0.99 | 0.58 | 0.56 | 0.36 | **0.25** | 4.32 → 0.46 |
| 1080p | noise | BGRA | 2.69 | 0.91 | 1.08 | 0.64 | 0.63 | 0.45 | **0.32** | 6.78 → 0.46 |
| 4K | graphics | BGRX | 0.23 | 0.69 | 2.84 | 1.88 | 1.46 | 0.30 | **0.24** | 5.29 → 1.85 |
| 4K | camera | BGRX | 0.07 | 0.74 | 2.84 | 1.70 | 1.41 | 0.25 | **0.18** | 5.68 → 1.67 |
| 4K | camera | BGRA | 0.11 | 1.02 | 2.84 | 1.62 | 1.46 | 0.31 | **0.25** | 7.75 → 1.56 |
| 4K | mixed | BGRX | 3.25 | 1.52 | 3.52 | 1.86 | 1.69 | 0.62 | **0.46** | 11.71 → 1.74 |
| 4K | mixed | BGRA | 4.69 | 2.06 | 3.30 | 2.03 | 1.81 | 0.80 | **0.59** | 15.93 → 1.89 |
| 4K | noise | BGRA | 10.51 | 3.94 | 3.85 | 2.34 | 2.20 | 1.28 | **0.98** | 30.45 → 1.99 |

#### Multi-channel 4K concurrent encode scaling (RTX 5090 + 32T host, `depth=2` per channel)

| Content | Fmt | Channels | CPU Total FPS (per-ch / cores) | RAM Pipe Total FPS (per-ch / cores) | GPU-Res Pipe Total FPS (per-ch / cores) |
| --- | --- | ---: | --- | --- | --- |
| camera | BGRA | 1 | 1374 fps (1374.2/ch, 25.5 cores) | 586 fps (586.0/ch, 1.0 cores) | **3555 fps** (3555.0/ch, 0.2 cores) |
| camera | BGRA | 4 | 918 fps (229.5/ch, 29.4 cores) | 588 fps (146.9/ch, 2.3 cores) | **4077 fps** (1019.2/ch, 0.2 cores) |
| camera | BGRA | 8 | 774 fps (96.8/ch, 29.0 cores) | 601 fps (75.2/ch, 2.4 cores) | **4087 fps** (510.9/ch, 0.3 cores) |
| mixed | BGRX | 1 | 1148 fps (1147.7/ch, 24.5 cores) | 520 fps (520.4/ch, 0.9 cores) | **2028 fps** (2027.5/ch, 0.3 cores) |
| mixed | BGRX | 4 | 868 fps (217.1/ch, 28.7 cores) | 511 fps (127.8/ch, 2.2 cores) | **2134 fps** (533.6/ch, 0.3 cores) |
| mixed | BGRX | 8 | 763 fps (95.3/ch, 29.8 cores) | 521 fps (65.1/ch, 2.7 cores) | **2141 fps** (267.7/ch, 0.4 cores) |
| mixed | BGRA | 1 | 890 fps (890.2/ch, 24.6 cores) | 502 fps (501.7/ch, 0.9 cores) | **1601 fps** (1600.9/ch, 0.3 cores) |
| mixed | BGRA | 4 | 658 fps (164.6/ch, 29.0 cores) | 475 fps (118.8/ch, 2.5 cores) | **1557 fps** (389.3/ch, 0.7 cores) |
| mixed | BGRA | 8 | 579 fps (72.3/ch, 30.2 cores) | 481 fps (60.1/ch, 3.7 cores) | **1696 fps** (212.0/ch, 0.5 cores) |

**Selection policy summary:**
- **Frame already on GPU:** Always prefer `VMX_VulkanEncodeRing` (GPU entropy). Pipelining pushes 4K encode to **0.18–0.98 ms/frame** and **1,696–4,087 aggregate FPS across 8× 4K streams** using **0.3–0.5 CPU cores** (60–97× less CPU than full-host CPU encoding).
- **Frame in system RAM:** For light content (`graphics` / `camera`), CPU SIMD remains faster because uploading 33 MiB of raw 4K BGRA over PCIe sets a ~1.4 ms floor even with zero-copy staging. For high-entropy content (`mixed BGRA` / `noise`) or CPU-constrained hosts, `RAM Pipe d=3` is **1.5–2.0× faster** than synchronous GPU upload, matches or beats 8-thread CPU on heavy frames, and cuts CPU time by **8–15×**.
- **Decode:** Use hybrid GPU decode (`VMX_VulkanDecodeToDeviceBuffer`) when the destination is GPU memory; use CPU SIMD when the destination is system RAM.
