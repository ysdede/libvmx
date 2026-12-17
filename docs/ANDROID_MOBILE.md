# Android & Mobile GPU Integration Guide

`libvmx` ships portable compute shaders and a GPU-agnostic compact-block C API (`src/vmxcodec_hybrid.h`) suitable for **Android (Vulkan 1.1 + GLES 3.1 fallback)** and **iOS / macOS (Metal via `spirv-cross`)**.

## Shader Portability & Resource Footprint

All three canonical shaders (`vulkan/shaders/*.comp`) use pure `#version 450` GLSL with **zero** optional extensions (no `int16`, `int64`, `8bit_storage`, or `subgroup` ops):

| Shader | Workgroup | Shared Memory | Storage Buffers | UBOs | Use Case |
| --- | --- | ---: | ---: | ---: | --- |
| `vmx_encode_bgra.comp` | `16×8` (128) | ~4.4 KB | 4 | 1 | BGRA / BGRX screen or render-target encode |
| `vmx_decode_bgra.comp` | `16×8` (128) | ~1.6 KB | 3 | 1 | VMX1 → BGRA decode |
| `vmx_encode_nv12.comp` | `8×8` (64) | ~2.0 KB | 4 | 1 | **Camera NV12 / NV21 (YUV 4:2:0) direct encode** |

All three fit within **OpenGL ES 3.1 minimum guaranteed limits** (`MAX_COMPUTE_WORK_GROUP_INVOCATIONS >= 128`, `MAX_COMPUTE_SHADER_STORAGE_BLOCKS >= 4`, `MAX_COMPUTE_SHARED_MEMORY_SIZE >= 16 KB`).

### Pre-generated GLSL ES 3.1 Shaders (`vulkan/shaders/gles31/`)
For Android devices without reliable Vulkan compute drivers, ready-to-use `#version 310 es` compute shaders are generated directly from the canonical Vulkan SPIR-V binaries (single source of truth) and validated with `glslangValidator`:

- `vulkan/shaders/gles31/vmx_encode_bgra.comp`
- `vulkan/shaders/gles31/vmx_decode_bgra.comp`
- `vulkan/shaders/gles31/vmx_encode_nv12.comp`

Regenerate both embedded SPIR-V (`vmx_vulkan_shaders.inl`) and GLSL ES 3.1 outputs after any shader edit:
```bash
python vulkan/shaders/compile_shaders.py
```

### iOS / macOS (Metal)
iOS does not provide native Vulkan or GLES compute. Cross-compile the same SPIR-V shaders to Metal Shading Language 2.1 using `spirv-cross`:
```bash
glslc -O --target-env=vulkan1.1 vulkan/shaders/vmx_encode_nv12.comp -o vmx_encode_nv12.spv
spirv-cross vmx_encode_nv12.spv --msl --msl-version 20100 --output vmx_encode_nv12.metal
```
All three shaders cross-compile cleanly to MSL 2.1.

---

## Android Camera NV12 / NV21 Pipeline (Zero BGRA Conversion)

Android `Camera2` / `CameraX` / `ImageReader` deliver `YUV_420_888`, which is a description of three planes, not a fixed memory layout. On most devices the chroma planes are interleaved (U and V `pixelStride == 2`) and the V plane starts one byte before the U plane, which is **NV21** (V,U pairs). Some devices give NV12 (U plane first), and some give fully planar I420 (`pixelStride == 1`). Pick the entry point from the plane layout, not from the format constant:

| `YUV_420_888` chroma layout | CPU entry point | GPU entry point |
|---|---|---|
| `pixelStride == 2`, U plane address + 1 == V plane address (NV12) | `VMX_EncodeNV12` | `VMX_VulkanEncodeNV12FromDeviceBuffer` |
| `pixelStride == 2`, V plane address + 1 == U plane address (NV21) | `VMX_EncodeNV21` (pass the V plane address as `srcVU`) | `VMX_VulkanEncodeNV21FromDeviceBuffer` |
| `pixelStride == 1` (I420) | `VMX_EncodeYV12` with the U and V planes | no GPU path yet; use CPU |

Instead of converting the camera frame to BGRA on CPU, feed the NV12 or NV21 buffer directly to `vmx_encode_nv12.comp`. NV21 uses the same shader: `PlaneBlockCols.w != 0` in the UBO makes it read each chroma pair as V,U. The Vulkan helper sets this for you; a GLES host must set it itself.

- Single SSBO (`SrcNV12`) holding the Y plane at byte offset `0` and the interleaved UV plane at `UvOffsetBytes` (supports arbitrary `StrideYBytes`, `StrideUVBytes`, and `UvOffsetBytes` via 32-bit word byte extraction).
- 64-thread (`8×8`) workgroup tuned for mobile wave/warp sizes (50% active threads during 1D column/row FDCT vs 25% with 128-thread workgroups for 4 blocks).
- Bit-exact with CPU `VMX_EncodeNV12` / `VMX_EncodeNV21` for any frame with `width % 16 == 0` and even `height`.
- For widths not divisible by 16 (e.g. `1366×768`), `VMX_VulkanPrepare` returns `VMX_ERR_INVALID_PARAMETERS` so the caller falls back cleanly to CPU `VMX_EncodeNV12` / `VMX_EncodeNV21`.

### Android NDK CMake Integration
```cmake
add_library(vmx STATIC
    src/vmxcodec.cpp
    src/vmxcodec_arm.cpp
)
target_include_directories(vmx PUBLIC src)
target_compile_definitions(vmx PRIVATE ARM64)

# Optional Vulkan compute helper (links Android's libvulkan.so; API 24+ / Vulkan 1.1+)
if(ANDROID_PLATFORM_LEVEL GREATER_EQUAL 24)
    target_sources(vmx PRIVATE vulkan/vmx_vulkan.cpp)
    target_include_directories(vmx PUBLIC vulkan)
    target_link_libraries(vmx PRIVATE vulkan)
endif()
```

---

## Performance Caveats on Mobile SoCs

Do not extrapolate desktop PCIe speedups directly to phones without benchmarking on the target SoC:

1. **Unified Memory:** Mobile GPUs share LPDDR with the CPU, so there is no PCIe upload/readback bottleneck to eliminate — hybrid gains come solely from offloading color conversion + FDCT/IDCT + quantization from CPU cores (and saving CPU thermals/power).
2. **CPU Entropy Path on ARM64:** `VMX_EncodeFromCompactBlocks` and `VMX_DecodeToCompactBlocks` currently use the portable scalar path on ARM64 (bit-exact with x86). On high-entropy scenes, scalar Exp-Golomb entropy can be the primary bottleneck on mobile CPUs.
3. **Synchronous Helper Caveat:** The reference helper `vulkan/vmx_vulkan.cpp` uses a single command buffer and calls `vkWaitForFences` synchronously per frame (not thread-safe for concurrent calls on one context). Production engines should integrate the shaders into their own multi-buffered / pipelined command queues (or create one `VMX_VulkanContext` per stream).
4. **Adaptive Quality Sync:** Always call `VMX_GetQuality` after `VMX_SaveTo` and refresh `VMX_GetHybridQuantParams` when quality changes so the GPU quantizer stays bit-exact with the VMX1 frame header.
