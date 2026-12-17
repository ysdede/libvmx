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

