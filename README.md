# VMX Codec

VMX is video codec designed for very high encoding/decoding performance in software.
VMX began as the "vMix Video Codec" used for the vMix Instant Replay feature.
It has since been expanded with alpha channel support and incorporated into the Open Media Transport protocol.

## Features
* Low latency intra-frame only
* 4:2:2:4 with alpha channel support
* 10 bit support
* Highly optimized AVX2 / AVX-512 SIMD paths for software encoding and decoding
* Optional bit-exact **Hybrid Vulkan Compute + CPU** backend (`src/vmxcodec_hybrid.h` + `vulkan/`, including GPU entropy encode and multi-slot `VMX_VulkanEncodeRing` pipelining) for GPU-resident and multi-channel workflows on Windows, Linux, and Android, plus GPU-agnostic compact-block C API for Metal/DX12/WebGPU integrations
* Cross platform (Windows, macOS, Linux, Android/ARM64) with ARM NEON support provided via sse2neon

## Performance & Benefits

All CPU and Vulkan optimizations are **100% VMX1 bit-exact** (verified across 41 Vulkan hybrid/ring cases and 960 CPU matrix cells).

### Key Gains
* **CPU SIMD (`AVX2`/`BMI2`, 1080p/4K):** **1.5–2.5×** faster encode and **2.3–3.4×** faster decode vs stock `libvmx` (flat-block FDCT skip, two-symbol Exp-Golomb LUT, sparse-row IDCT, vectorized compact entropy).
* **GPU-Resident Hybrid Encode (`VMX_VulkanEncodeRing`, GPU entropy):** **4.2×** faster than optimized CPU (+readback) and **5.6×** faster than stock on RTX 5090; **0.18–0.98 ms/frame** at 4K (`1,020–5,550 FPS` single-stream) while reducing CPU usage by **12–17×** (single-stream) to **60–97×** (8× 4K multi-channel).
* **8× 4K Concurrent Encode (RTX 5090 + 32T host, `depth=2`):**
  * 4K camera BGRA: **4,087 FPS** (`510.9 fps/ch`, **0.3 CPU cores**) vs CPU `774 FPS` (`96.8/ch`, **29.0 cores**)
  * 4K mixed BGRX: **2,141 FPS** (`267.7 fps/ch`, **0.4 CPU cores**) vs CPU `763 FPS` (`95.3/ch`, **29.8 cores**)
  * 4K mixed BGRA: **1,696 FPS** (`212.0 fps/ch`, **0.5 CPU cores**) vs CPU `579 FPS` (`72.3/ch`, **30.2 cores**)
* **RAM-Source Pipelined Encode (`VMX_VulkanEncodeRing`, `enableHostStaging=true`):** **1.51–1.98×** faster than synchronous GPU upload; beats 8-thread CPU on high-entropy 4K (`mixed BGRA` / `noise`) while using **8–15× less CPU**. Zero-copy `VMX_VulkanEncodeRingMapHostInput()` lets capture cards write directly into pinned staging memory.
* **GPU-Resident Hybrid Decode (`VMX_VulkanDecodeToDeviceBuffer`):** **1.5–4.1×** faster than CPU decode + upload at 4K.

### When to Use CPU vs Hybrid Vulkan

| Workflow | Recommended Path | Why |
| --- | --- | --- |
| Frame already on GPU (render engine / compositor) | **Vulkan `VMX_VulkanEncodeRing`** (GPU entropy) | Eliminates 31.6 MiB/frame 4K PCIe readback; 0.18–0.98 ms/frame, <0.5 CPU cores for 8× 4K |
| Frame in system RAM, light content (`graphics`/`camera`) | **CPU SIMD** (`VMX_EncodeBGRA`/`BGRX`) | Uploading 33 MiB raw 4K BGRA over PCIe sets a ~1.4 ms floor; CPU finishes in 0.69–1.02 ms |
| Frame in system RAM, heavy content or CPU-constrained host | **Vulkan `VMX_VulkanEncodeRing`** (`enableHostStaging=true`) | Matches/beats 8T CPU on 4K mixed/noise and cuts CPU load by 8–15× |
| Decode to GPU texture/buffer | **Vulkan `VMX_VulkanDecodeToDeviceBuffer`** | Eliminates 4K raw upload; 1.5–4.1× faster than CPU + upload |
| Decode to system RAM | **CPU SIMD** (`VMX_DecodeBGRA`/`BGRX`) | Avoids GPU readback; 1.9–2.4× faster than hybrid + readback |

Full tables, methodology, and API examples: [docs/HYBRID_VULKAN.md](docs/HYBRID_VULKAN.md) and [docs/optimization-log.md](docs/optimization-log.md).

## License
VMX is distributed under a permissive MIT license. Further details can be found in the LICENSE file

## System Requirements

### x86_64
Minimum: 64bit CPU with SSE4.2 and SSSE3
Recommended: 64bit CPU with AVX2 support (Intel Haswell (2013) and newer)

### ARM64
64bit ARM CPU with NEON instructions (ARMv8)

## Documentation

* Protocol & codec docs: https://www.openmediatransport.org/docs/
* Hybrid Vulkan Compute + CPU usage guide & benchmarks: [docs/HYBRID_VULKAN.md](docs/HYBRID_VULKAN.md)
* Android & mobile GPU guide (Vulkan 1.1, GLES 3.1, NV12 camera shader, Metal MSL): [docs/ANDROID_MOBILE.md](docs/ANDROID_MOBILE.md)

## Getting Started

Binaries with Library files are available in the Releases section of the libomtnet repo.
These are available for Windows and MacOS and are the recommended way to get started.

### C/C++
Include vmxcodec.h, reference libvmx.lib and you're ready to go.

### C#/VB.Net
All functions can be called with DllImport

Use IntPtr for the instance type. No structs need to be defined.

## Compiling

### CMake (Windows / Linux / Vulkan Hybrid)

CPU-only build and test suite (no Vulkan SDK required):
```bash
cmake -S tests -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

With optional Vulkan Compute hybrid backend:
```bash
cmake -S tests -B build-vk -DCMAKE_BUILD_TYPE=Release -DVMX_BUILD_VULKAN=ON
cmake --build build-vk --config Release --parallel
ctest --test-dir build-vk -C Release --output-on-failure
```

See [docs/HYBRID_VULKAN.md](docs/HYBRID_VULKAN.md) for the compact-block C API,
shader integration (Windows, Linux, Android, Metal/DX12), and RTX A6000 / RTX 5090
4K bit-exact benchmark results.

### Windows (Visual Studio Solution)

1. Install Visual Studio 2022 and Intel C++ Compiler 2024 or higher
2. Open libvmx.sln
3. Build

### Linux

1. Install Clang
2. cd ./build
3. Run ./buildlinuxx64.sh or ./buildlinuxarm64.sh depending on platform

### Mac (ARM64)

1. Install xcode with Apple Clang Compiler
2. cd ./build
3. Run ./buildmacuniversal.sh

