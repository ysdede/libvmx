# libvmx performance matrix

- Date: 2026-12-17 23:44
- GPU: NVIDIA GeForce RTX 5090 (driver: NVIDIA GeForce RTX 5090, 610.47); CPU: AMD Ryzen 9 9950X3D 16-Core Processor; OS: Windows-11-10.0.26200-SP0
- 8 threads, 200 iterations, 2 passes, res all per instance, OMT_SQ, quality 85, alternating order; values are the mean of the passes, `*` marks a spread over 10% between passes
- Every version built with the flags of tests/CMakeLists.txt (MSVC /O2, vmxcodec_avx2.cpp with /arch:AVX2)

## Variants

| Name | Ref | Commit | Kind | Subject |
|---|---|---|---|---|
| stock | a1828cb | a1828cb | cpu | Fixed RGB<>YUV constants causing compiler error on Clang |
| cpu-opt | 58b1997 | 58b1997 | cpu | Merge pull request #10 from ysdede/perf/comprehensive-tests-and-simd |
| hybrid-v1 | 1bb39c7 | 1bb39c7 | hybrid | Merge pull request #30 from ysdede/bench/vulkan-e2e |
| hybrid-v2 | 86d1baf | 86d1baf | hybrid | Merge pull request #34 from ysdede/docs/e2e-after-entropy |
| gpu-stack | 365984e | 365984e | hybrid | Merge commit '3b2939f' into bench/gpu-stack |
| latest | 0664933 | 0664933 | hybrid | Vulkan: read encode timestamps outside cpuEntropyMs; keep docs generic |
| latest-cpuent | 0664933 | 0664933 | hybrid-cpuent | Vulkan: read encode timestamps outside cpuEntropyMs; keep docs generic |

## Correctness

Bitstream and decoded-frame hashes of the CPU codec, against `stock`:

| Variant | Same bitstream | Same decoded frame | Repeatable |
|---|---|---|---|
| stock | yes | yes | yes |
| cpu-opt | yes | yes | yes |
| hybrid-v1 | yes | yes | yes |
| hybrid-v2 | yes | yes | yes |
| gpu-stack | yes | yes | yes |
| latest | yes | yes | yes |

vmx_vulkan_hybrid_test of each hybrid commit (run once):

- hybrid-v1: 13 PASS, 0 FAIL; ALL VULKAN HYBRID BIT-EXACT TESTS PASSED!
- hybrid-v2: 15 PASS, 0 FAIL; ALL VULKAN HYBRID BIT-EXACT TESTS PASSED!
- gpu-stack: 30 PASS, 0 FAIL; ALL VULKAN HYBRID BIT-EXACT TESTS PASSED!
- latest: 34 PASS, 0 FAIL; ALL VULKAN HYBRID BIT-EXACT TESTS PASSED!

Hybrid runs (the e2e bench compares hybrid and CPU output within each run):

- hybrid-v1 pass 1: Bit-exact (hybrid encode == CPU encode, hybrid decode == CPU decode) for every case: yes
- hybrid-v1 pass 2: Bit-exact (hybrid encode == CPU encode, hybrid decode == CPU decode) for every case: yes
- hybrid-v2 pass 1: Bit-exact (hybrid encode == CPU encode, hybrid decode == CPU decode) for every case: yes
- hybrid-v2 pass 2: Bit-exact (hybrid encode == CPU encode, hybrid decode == CPU decode) for every case: yes
- gpu-stack pass 1: Bit-exact (hybrid encode == CPU encode, hybrid decode == CPU decode) for every case: yes
- gpu-stack pass 2: Bit-exact (hybrid encode == CPU encode, hybrid decode == CPU decode) for every case: yes
- latest pass 1: Bit-exact (hybrid encode == CPU encode, hybrid decode == CPU decode) for every case: yes
- latest pass 2: Bit-exact (hybrid encode == CPU encode, hybrid decode == CPU decode) for every case: yes
- latest-cpuent pass 1: Bit-exact (hybrid encode == CPU encode, hybrid decode == CPU decode) for every case: yes
- latest-cpuent pass 2: Bit-exact (hybrid encode == CPU encode, hybrid decode == CPU decode) for every case: yes

## Encode, frame in a host-visible staging buffer: wall ms per frame

CPU columns: the CPU codec of that version. Hybrid columns: DMA upload from a Vulkan host-visible staging buffer that already holds the frame, then hybrid encode. Copying a frame from ordinary system memory into that staging buffer is not included. Measured single-threaded on a Ryzen 9 9950X3D system, that copy takes about 0.2 ms at 1080p and 1.05 ms at 4K with a rotating 4-frame source pool (0.11 and 0.8 ms with one repeated frame). Add it to the hybrid columns when the producer cannot write into the staging buffer directly.

| Size | Content | Fmt | stock CPU | cpu-opt CPU | hybrid-v1 CPU | hybrid-v2 CPU | gpu-stack CPU | latest CPU | hybrid-v1 hybrid | hybrid-v2 hybrid | gpu-stack hybrid | latest hybrid | latest-cpuent hybrid | Fastest mode of the newest commit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1080p | graphics | BGRA | 0.49 | 0.14 | 0.13 | 0.13 | 0.13 | 0.13 | 0.72 | 0.70 | 0.58 | 0.59 | 0.71 | latest CPU |
| 1080p | graphics | BGRX | 0.40 | 0.11 | 0.10 | 0.11 | 0.10 | 0.10 | 0.65 | 0.64 | 0.55 | 0.56 | 0.64 | latest CPU |
| 1080p | camera | BGRA | 0.47 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.80 | 0.81 | 0.54 | 0.54 | 0.81 | latest CPU |
| 1080p | camera | BGRX | 0.41 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.75 | 0.76 | 0.52 | 0.52 | 0.77 | latest CPU |
| 1080p | mixed | BGRA | 0.86 | 0.39 | 0.37 | 0.37 | 0.37 | 0.38 | 1.25 | 1.15 | 0.62 | 0.62 | 1.15 | latest CPU |
| 1080p | mixed | BGRX | 0.56 | 0.23 | 0.23 | 0.23 | 0.23 | 0.23 | 0.86 | 0.84 | 0.55 | 0.55 | 0.85 | latest CPU |
| 1080p | noise | BGRA | 1.60 | 0.98 | 0.95 | 0.97 | 0.96 | 0.95 | 2.37 | 1.98 | 0.87 | 0.87 | 1.98 | latest hybrid |
| 1080p | noise | BGRX | 1.12 | 0.61 | 0.60 | 0.60 | 0.61 | 0.61 | 1.70 | 1.44 | 0.73 | 0.73 | 1.44 | latest CPU |
| 4K | graphics | BGRA | 1.83 | 1.19* | 1.42 | 1.42 | 1.41 | 1.42 | 2.46 | 2.40 | 1.79 | 1.79 | 2.40 | latest CPU |
| 4K | graphics | BGRX | 1.52 | 0.84* | 1.11 | 1.12 | 1.12 | 1.12 | 2.19 | 2.13 | 1.71 | 1.71 | 2.14 | latest CPU |
| 4K | camera | BGRA | 1.90 | 1.42 | 1.44 | 1.44 | 1.46 | 1.44 | 2.83 | 2.83 | 1.68 | 1.68 | 2.83 | latest CPU |
| 4K | camera | BGRX | 1.60 | 1.10* | 1.13 | 1.13 | 1.13 | 1.12 | 2.67 | 2.67 | 1.62 | 1.62 | 2.67 | latest CPU |
| 4K | mixed | BGRA | 3.41 | 1.99 | 2.01 | 2.03 | 2.04 | 2.00 | 4.54 | 4.30 | 1.95 | 1.96 | 4.30 | latest hybrid |
| 4K | mixed | BGRX | 2.20 | 1.33 | 1.35 | 1.35 | 1.34 | 1.35 | 3.15 | 3.06 | 1.73 | 1.73 | 3.05 | latest CPU |
| 4K | noise | BGRA | 6.54 | 4.33 | 4.44 | 4.41 | 4.42 | 4.40 | 9.38 | 7.94 | 3.03 | 3.04 | 7.99 | latest hybrid |
| 4K | noise | BGRX | 4.46 | 2.69 | 2.70 | 2.68 | 2.67 | 2.68 | 6.60 | 5.63 | 2.40 | 2.40 | 5.69 | latest hybrid |
| **Sum** | | | **29.38** | **17.71** | **18.35** | **18.35** | **18.35** | **18.31** | **42.91** | **39.27** | **20.87** | **20.91** | **39.40** | |
| **vs first column** | | | 1.00x | 1.66x | 1.60x | 1.60x | 1.60x | 1.60x | 0.68x | 0.75x | 1.41x | 1.40x | 0.75x | |

## Encode, frame already on the GPU: wall ms per frame

CPU columns are derived: that version's CPU encode plus the frame readback measured in `latest`.

| Size | Content | Fmt | stock CPU + readback | cpu-opt CPU + readback | hybrid-v1 CPU + readback | hybrid-v2 CPU + readback | gpu-stack CPU + readback | latest CPU + readback | hybrid-v1 hybrid | hybrid-v2 hybrid | gpu-stack hybrid | latest hybrid | latest-cpuent hybrid | Fastest mode of the newest commit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1080p | graphics | BGRA | 0.85 | 0.50 | 0.49 | 0.49 | 0.49 | 0.49 | 0.35 | 0.34 | 0.23 | 0.23 | 0.34 | latest hybrid |
| 1080p | graphics | BGRX | 0.76 | 0.46 | 0.46 | 0.46 | 0.46 | 0.46 | 0.29 | 0.28 | 0.20 | 0.20 | 0.28 | latest hybrid |
| 1080p | camera | BGRA | 0.83 | 0.55 | 0.55 | 0.55 | 0.55 | 0.55 | 0.43 | 0.44 | 0.18 | 0.18 | 0.45 | latest hybrid |
| 1080p | camera | BGRX | 0.77 | 0.53 | 0.53 | 0.53 | 0.53 | 0.53 | 0.39 | 0.41 | 0.16 | 0.16 | 0.41 | latest hybrid |
| 1080p | mixed | BGRA | 1.22 | 0.74 | 0.73 | 0.73 | 0.73 | 0.73 | 0.88 | 0.79 | 0.26 | 0.26 | 0.78 | latest hybrid |
| 1080p | mixed | BGRX | 0.92 | 0.60 | 0.59 | 0.59 | 0.59 | 0.59 | 0.51 | 0.48 | 0.19 | 0.19 | 0.49 | latest hybrid |
| 1080p | noise | BGRA | 1.96 | 1.34 | 1.31 | 1.33 | 1.32 | 1.31 | 2.00 | 1.60 | 0.49 | 0.50 | 1.60 | latest hybrid |
| 1080p | noise | BGRX | 1.48 | 0.97 | 0.96 | 0.96 | 0.97 | 0.97 | 1.32 | 1.06 | 0.36 | 0.36 | 1.06 | latest hybrid |
| 4K | graphics | BGRA | 3.13 | 2.49* | 2.72 | 2.72 | 2.71 | 2.72 | 1.13 | 1.07 | 0.49 | 0.50 | 1.07 | latest hybrid |
| 4K | graphics | BGRX | 2.83 | 2.15* | 2.41 | 2.42 | 2.42 | 2.42 | 0.87 | 0.81 | 0.42 | 0.42 | 0.82 | latest hybrid |
| 4K | camera | BGRA | 3.20 | 2.71 | 2.75 | 2.75 | 2.75 | 2.75 | 1.51 | 1.50 | 0.39 | 0.39 | 1.50 | latest hybrid |
| 4K | camera | BGRX | 2.90 | 2.41* | 2.43 | 2.43 | 2.43 | 2.42 | 1.35 | 1.35 | 0.34 | 0.34 | 1.35 | latest hybrid |
| 4K | mixed | BGRA | 4.71 | 3.29 | 3.31 | 3.33 | 3.33 | 3.30 | 3.23 | 2.97 | 0.65 | 0.65 | 2.98 | latest hybrid |
| 4K | mixed | BGRX | 3.50 | 2.63 | 2.65 | 2.65 | 2.64 | 2.66 | 1.79 | 1.71 | 0.43 | 0.42 | 1.71 | latest hybrid |
| 4K | noise | BGRA | 7.86 | 5.64 | 5.75 | 5.72 | 5.73 | 5.71 | 8.12 | 6.65 | 1.68 | 1.69 | 6.72 | latest hybrid |
| 4K | noise | BGRX | 5.75 | 3.99 | 4.00 | 3.98 | 3.97 | 3.98 | 5.17 | 4.24 | 1.08 | 1.08 | 4.27 | latest hybrid |
| **Sum** | | | **42.67** | **31.01** | **31.64** | **31.64** | **31.64** | **31.61** | **29.33** | **25.68** | **7.53** | **7.56** | **25.83** | |
| **vs first column** | | | 1.00x | 1.38x | 1.35x | 1.35x | 1.35x | 1.35x | 1.46x | 1.66x | 5.66x | 5.64x | 1.65x | |

## Encode, process CPU time ms per frame (all threads), frame in a host-visible staging buffer

| Size | Content | Fmt | stock CPU | cpu-opt CPU | hybrid-v1 CPU | hybrid-v2 CPU | gpu-stack CPU | latest CPU | hybrid-v1 hybrid | hybrid-v2 hybrid | gpu-stack hybrid | latest hybrid | latest-cpuent hybrid | Fastest mode of the newest commit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1080p | graphics | BGRA | 2.83 | 1.16 | 1.08 | 1.06 | 1.06 | 1.06 | 0.69 | 0.62 | 0.10 | 0.11 | 0.62 | latest hybrid |
| 1080p | graphics | BGRX | 2.17 | 0.67 | 0.62 | 0.63 | 0.62 | 0.62 | 0.54 | 0.47 | 0.10 | 0.10 | 0.48 | latest hybrid |
| 1080p | camera | BGRA | 2.52 | 1.33 | 1.29 | 1.30 | 1.28 | 1.29 | 0.55 | 0.55 | 0.10 | 0.10 | 0.56 | latest hybrid |
| 1080p | camera | BGRX | 2.17 | 1.19 | 1.16 | 1.16 | 1.15 | 1.16 | 0.47 | 0.46 | 0.10 | 0.10 | 0.47 | latest hybrid |
| 1080p | mixed | BGRA | 3.71 | 2.63 | 2.54 | 2.56 | 2.55 | 2.56 | 2.28 | 1.78 | 0.13 | 0.13 | 1.79 | latest hybrid |
| 1080p | mixed | BGRX | 2.54 | 1.57 | 1.52 | 1.54 | 1.54 | 1.56 | 1.12 | 0.94 | 0.13 | 0.13 | 0.94 | latest hybrid |
| 1080p | noise | BGRA | 8.93 | 7.24 | 7.11 | 7.24 | 7.13 | 7.12 | 10.30 | 7.36 | 0.87 | 0.89 | 7.34 | latest hybrid |
| 1080p | noise | BGRX | 6.08 | 4.37 | 4.33 | 4.33 | 4.33 | 4.34 | 6.40 | 4.46 | 0.17 | 0.17 | 4.46 | latest hybrid |
| 4K | graphics | BGRA | 11.00 | 8.70* | 10.62 | 10.57 | 10.59 | 10.63 | 2.59 | 2.19 | 0.18 | 0.18 | 2.19 | latest hybrid |
| 4K | graphics | BGRX | 9.43 | 6.50* | 8.41 | 8.32 | 8.31 | 8.31 | 1.92 | 1.57 | 0.18 | 0.18 | 1.60 | latest hybrid |
| 4K | camera | BGRA | 11.59 | 10.82 | 11.00 | 11.12 | 11.04 | 10.99 | 2.04 | 2.01 | 0.18 | 0.18 | 2.01 | latest hybrid |
| 4K | camera | BGRX | 10.04 | 8.50* | 8.62 | 8.59 | 8.65 | 8.53 | 1.72 | 1.71 | 0.18 | 0.18 | 1.69 | latest hybrid |
| 4K | mixed | BGRA | 15.66 | 15.20 | 15.52 | 15.59 | 15.58 | 15.32 | 9.86 | 8.03 | 1.04 | 1.01 | 8.00 | latest hybrid |
| 4K | mixed | BGRX | 11.25 | 9.89 | 10.05 | 10.10 | 10.05 | 10.16 | 4.52 | 3.87 | 0.23 | 0.23 | 3.88 | latest hybrid |
| 4K | noise | BGRA | 36.88 | 33.42 | 34.28 | 34.06 | 34.09 | 33.97 | 43.54 | 32.36 | 4.68 | 4.72 | 32.77 | latest hybrid |
| 4K | noise | BGRX | 25.61 | 20.75 | 20.90 | 20.76 | 20.75 | 20.77 | 28.34 | 20.91 | 2.63 | 2.66 | 21.25 | latest hybrid |
| **Sum** | | | **162.41** | **133.94** | **139.06** | **138.94** | **138.72** | **138.41** | **116.86** | **89.28** | **11.03** | **11.07** | **90.06** | |
| **vs first column** | | | 1.00x | 1.21x | 1.17x | 1.17x | 1.17x | 1.17x | 1.39x | 1.82x | 14.73x | 14.68x | 1.80x | |

## Decode, frame to a host-visible staging buffer: wall ms per frame

Hybrid columns: hybrid decode, then readback into a host-visible staging buffer. The final copy from that buffer to ordinary memory is not included.

| Size | Content | Fmt | stock CPU | cpu-opt CPU | hybrid-v1 CPU | hybrid-v2 CPU | gpu-stack CPU | latest CPU | hybrid-v1 hybrid | hybrid-v2 hybrid | gpu-stack hybrid | latest hybrid | latest-cpuent hybrid | Fastest mode of the newest commit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1080p | graphics | BGRA | 0.48* | 0.15 | 0.14 | 0.14 | 0.14 | 0.14 | 0.63 | 0.62 | 0.63 | 0.63 | 0.63 | latest CPU |
| 1080p | graphics | BGRX | 0.41* | 0.12 | 0.11 | 0.11 | 0.11 | 0.11 | 0.57 | 0.56 | 0.56 | 0.56 | 0.57 | latest CPU |
| 1080p | camera | BGRA | 0.29* | 0.15 | 0.14 | 0.14 | 0.14 | 0.14 | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | latest CPU |
| 1080p | camera | BGRX | 0.32* | 0.14 | 0.12 | 0.12 | 0.13 | 0.12 | 0.55 | 0.55 | 0.56 | 0.55 | 0.55 | latest CPU |
| 1080p | mixed | BGRA | 1.18 | 0.33 | 0.31 | 0.31 | 0.31 | 0.32 | 0.90* | 0.87 | 0.86 | 0.86 | 0.86 | latest CPU |
| 1080p | mixed | BGRX | 0.68 | 0.21 | 0.20 | 0.20 | 0.20 | 0.20 | 0.64 | 0.66 | 0.65 | 0.66 | 0.65 | latest CPU |
| 1080p | noise | BGRA | 2.75 | 0.86 | 0.82 | 0.85 | 0.83 | 0.83 | 2.29 | 1.99 | 1.98 | 1.98 | 1.99 | latest CPU |
| 1080p | noise | BGRX | 1.84 | 0.55 | 0.53 | 0.53 | 0.53 | 0.53 | 1.56 | 1.38 | 1.38 | 1.38 | 1.38 | latest CPU |
| 4K | graphics | BGRA | 1.81* | 1.40* | 1.67 | 1.65 | 1.68 | 1.66 | 2.17 | 2.15 | 2.16 | 2.16 | 2.16 | latest CPU |
| 4K | graphics | BGRX | 1.80* | 1.06* | 1.38 | 1.35 | 1.37 | 1.34 | 1.94 | 1.92 | 1.93 | 1.93 | 1.93 | latest CPU |
| 4K | camera | BGRA | 1.35 | 1.73 | 1.75 | 1.73 | 1.74 | 1.73 | 2.06 | 2.06 | 2.06 | 2.06 | 2.06 | latest CPU |
| 4K | camera | BGRX | 1.48 | 1.38 | 1.40 | 1.42 | 1.42 | 1.40 | 1.86 | 1.87 | 1.87 | 1.86 | 1.87 | latest CPU |
| 4K | mixed | BGRA | 4.63 | 1.85 | 1.85 | 1.85 | 1.85 | 1.81 | 3.11 | 3.13 | 3.13 | 3.13 | 3.14 | latest CPU |
| 4K | mixed | BGRX | 2.75 | 1.44 | 1.48 | 1.48 | 1.50 | 1.47 | 2.23 | 2.29 | 2.29 | 2.29 | 2.29 | latest CPU |
| 4K | noise | BGRA | 11.07 | 3.65 | 3.58 | 3.57 | 3.59 | 3.59 | 8.77 | 7.71 | 7.63 | 7.62 | 7.77 | latest CPU |
| 4K | noise | BGRX | 7.50 | 2.39 | 2.38 | 2.37 | 2.36 | 2.41 | 5.81 | 5.23 | 5.18 | 5.17 | 5.24 | latest CPU |
| **Sum** | | | **40.35** | **17.40** | **17.86** | **17.83** | **17.90** | **17.80** | **35.67** | **33.60** | **33.48** | **33.45** | **33.69** | |
| **vs first column** | | | 1.00x | 2.32x | 2.26x | 2.26x | 2.25x | 2.27x | 1.13x | 1.20x | 1.21x | 1.21x | 1.20x | |

## Decode, frame to the GPU: wall ms per frame

CPU columns are derived: that version's CPU decode plus the upload measured in `latest`.

| Size | Content | Fmt | stock CPU + upload | cpu-opt CPU + upload | hybrid-v1 CPU + upload | hybrid-v2 CPU + upload | gpu-stack CPU + upload | latest CPU + upload | hybrid-v1 hybrid | hybrid-v2 hybrid | gpu-stack hybrid | latest hybrid | latest-cpuent hybrid | Fastest mode of the newest commit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1080p | graphics | BGRA | 0.83* | 0.51 | 0.49 | 0.49 | 0.49 | 0.49 | 0.28 | 0.27 | 0.27 | 0.28 | 0.27 | latest-cpuent hybrid |
| 1080p | graphics | BGRX | 0.76* | 0.47 | 0.46 | 0.46 | 0.46 | 0.46 | 0.22 | 0.21 | 0.21 | 0.21 | 0.21 | latest hybrid |
| 1080p | camera | BGRA | 0.64* | 0.50 | 0.49 | 0.49 | 0.49 | 0.49 | 0.24 | 0.24 | 0.25 | 0.24 | 0.25 | latest hybrid |
| 1080p | camera | BGRX | 0.67* | 0.48 | 0.47 | 0.47 | 0.48 | 0.47 | 0.20 | 0.20 | 0.20 | 0.20 | 0.20 | latest hybrid |
| 1080p | mixed | BGRA | 1.53 | 0.68 | 0.66 | 0.66 | 0.66 | 0.67 | 0.54* | 0.53 | 0.52 | 0.51 | 0.52 | latest hybrid |
| 1080p | mixed | BGRX | 1.02 | 0.56 | 0.55 | 0.55 | 0.54 | 0.55 | 0.29 | 0.30 | 0.30 | 0.30 | 0.31 | latest hybrid |
| 1080p | noise | BGRA | 3.11 | 1.22 | 1.19 | 1.21 | 1.19 | 1.19 | 1.92 | 1.63 | 1.62 | 1.62 | 1.63 | latest CPU + upload |
| 1080p | noise | BGRX | 2.19 | 0.90 | 0.88 | 0.88 | 0.88 | 0.88 | 1.20 | 1.04 | 1.02 | 1.02 | 1.04 | latest CPU + upload |
| 4K | graphics | BGRA | 3.09* | 2.67* | 2.95 | 2.93 | 2.96 | 2.94 | 0.89 | 0.86 | 0.86 | 0.86 | 0.86 | latest hybrid |
| 4K | graphics | BGRX | 3.08* | 2.34* | 2.67 | 2.63 | 2.65 | 2.62 | 0.65 | 0.64 | 0.64 | 0.64 | 0.64 | latest hybrid |
| 4K | camera | BGRA | 2.63 | 3.01 | 3.04 | 3.01 | 3.02 | 3.01 | 0.78 | 0.78 | 0.77 | 0.77 | 0.78 | latest hybrid |
| 4K | camera | BGRX | 2.75 | 2.66 | 2.67 | 2.70 | 2.71 | 2.68 | 0.57 | 0.58 | 0.58 | 0.57 | 0.58 | latest hybrid |
| 4K | mixed | BGRA | 5.91 | 3.13 | 3.13 | 3.13 | 3.13 | 3.09 | 1.85 | 1.87 | 1.85 | 1.85 | 1.87 | latest hybrid |
| 4K | mixed | BGRX | 4.04 | 2.72 | 2.76 | 2.76 | 2.78 | 2.75 | 0.94 | 1.02 | 1.02 | 1.00 | 1.02 | latest hybrid |
| 4K | noise | BGRA | 12.37 | 4.95 | 4.88 | 4.87 | 4.89 | 4.89 | 7.46 | 6.42 | 6.42 | 6.41 | 6.46 | latest CPU + upload |
| 4K | noise | BGRX | 8.79 | 3.68 | 3.67 | 3.66 | 3.65 | 3.70 | 4.60 | 4.04 | 3.96 | 3.96 | 4.04 | latest CPU + upload |
| **Sum** | | | **53.43** | **30.48** | **30.94** | **30.91** | **30.98** | **30.88** | **22.62** | **20.61** | **20.48** | **20.46** | **20.67** | |
| **vs first column** | | | 1.00x | 1.75x | 1.73x | 1.73x | 1.72x | 1.73x | 2.36x | 2.59x | 2.61x | 2.61x | 2.58x | |

## Hybrid encode, GPU wait and CPU entropy: ms per frame (frame on the GPU)

| Size | Content | Fmt | hybrid-v1 wait | hybrid-v2 wait | gpu-stack wait | latest wait | latest-cpuent wait | hybrid-v1 entropy | hybrid-v2 entropy | gpu-stack entropy | latest entropy | latest-cpuent entropy |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1080p | graphics | BGRA | 0.26 | 0.26 | 0.18 | 0.18 | 0.26 | 0.10 | 0.08 | 0.04 | 0.04 | 0.08 |
| 1080p | graphics | BGRX | 0.21 | 0.21 | 0.15 | 0.16 | 0.21 | 0.08 | 0.07 | 0.04 | 0.04 | 0.07 |
| 1080p | camera | BGRA | 0.36 | 0.38 | 0.13 | 0.13 | 0.38 | 0.07 | 0.07 | 0.04* | 0.04 | 0.07 |
| 1080p | camera | BGRX | 0.33 | 0.34 | 0.12 | 0.12 | 0.34 | 0.06 | 0.06 | 0.04 | 0.04 | 0.06 |
| 1080p | mixed | BGRA | 0.55 | 0.53 | 0.19 | 0.19 | 0.53 | 0.33 | 0.26 | 0.07 | 0.07 | 0.25 |
| 1080p | mixed | BGRX | 0.34 | 0.35 | 0.14 | 0.14 | 0.36 | 0.15 | 0.13 | 0.05 | 0.05 | 0.13 |
| 1080p | noise | BGRA | 0.65 | 0.65 | 0.36 | 0.36 | 0.65 | 1.35 | 0.95 | 0.13 | 0.13 | 0.95 |
| 1080p | noise | BGRX | 0.46 | 0.45 | 0.26 | 0.26 | 0.46 | 0.86 | 0.60 | 0.10 | 0.10 | 0.61 |
| 4K | graphics | BGRA | 0.80 | 0.80 | 0.39 | 0.40 | 0.81 | 0.33 | 0.27 | 0.10 | 0.10 | 0.27 |
| 4K | graphics | BGRX | 0.61 | 0.61 | 0.32 | 0.32 | 0.62 | 0.25 | 0.20 | 0.10 | 0.10 | 0.20 |
| 4K | camera | BGRA | 1.27 | 1.27 | 0.29 | 0.29 | 1.27 | 0.23 | 0.23 | 0.10 | 0.10 | 0.23 |
| 4K | camera | BGRX | 1.15 | 1.15 | 0.23 | 0.24 | 1.16 | 0.20 | 0.19 | 0.10 | 0.10 | 0.19 |
| 4K | mixed | BGRA | 1.96 | 1.96 | 0.46 | 0.46 | 1.96 | 1.27 | 1.02 | 0.18 | 0.18 | 1.02 |
| 4K | mixed | BGRX | 1.25 | 1.24 | 0.30 | 0.30 | 1.23 | 0.53 | 0.46 | 0.12 | 0.12 | 0.46 |
| 4K | noise | BGRA | 2.49 | 2.46 | 1.03 | 1.04 | 2.48 | 5.62 | 4.18 | 0.65 | 0.65 | 4.24 |
| 4K | noise | BGRX | 1.64 | 1.63 | 0.69 | 0.70 | 1.65 | 3.53 | 2.59 | 0.38 | 0.38 | 2.60 |
| **Sum** | | | **14.33** | **14.28** | **5.23** | **5.29** | **14.37** | **14.96** | **11.35** | **2.25** | **2.24** | **11.43** |

## GPU execution time per frame, ms (timestamp queries)

| Size | Content | Fmt | gpu-stack DCT | latest DCT | latest-cpuent DCT | gpu-stack entropy | latest entropy | latest-cpuent entropy | gpu-stack IDCT | latest IDCT | latest-cpuent IDCT |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1080p | graphics | BGRA | 0.05 | 0.05 | 0.20 | 0.07 | 0.07 | - | 0.12 | 0.12 | 0.12 |
| 1080p | graphics | BGRX | 0.04 | 0.04 | 0.16 | 0.06 | 0.06 | - | 0.09 | 0.09 | 0.09 |
| 1080p | camera | BGRA | 0.05 | 0.05 | 0.31 | 0.02 | 0.02 | - | 0.11 | 0.11 | 0.11 |
| 1080p | camera | BGRX | 0.04 | 0.04 | 0.28 | 0.02 | 0.02* | - | 0.07 | 0.07 | 0.07 |
| 1080p | mixed | BGRA | 0.06 | 0.06 | 0.47 | 0.08 | 0.08 | - | 0.19 | 0.19 | 0.19 |
| 1080p | mixed | BGRX | 0.04 | 0.04 | 0.30 | 0.04 | 0.04 | - | 0.09 | 0.09 | 0.09 |
| 1080p | noise | BGRA | 0.07 | 0.07 | 0.59 | 0.24 | 0.24 | - | 0.78 | 0.78 | 0.77 |
| 1080p | noise | BGRX | 0.05 | 0.05 | 0.40 | 0.15 | 0.15 | - | 0.50 | 0.50 | 0.50 |
| 4K | graphics | BGRA | 0.20 | 0.20 | 0.74 | 0.13 | 0.14 | - | 0.47 | 0.47 | 0.47 |
| 4K | graphics | BGRX | 0.15 | 0.15 | 0.55 | 0.11 | 0.11 | - | 0.32 | 0.32 | 0.32 |
| 4K | camera | BGRA | 0.19 | 0.19 | 1.21 | 0.03 | 0.03 | - | 0.41 | 0.41 | 0.41 |
| 4K | camera | BGRX | 0.15 | 0.15 | 1.09 | 0.03 | 0.03 | - | 0.28 | 0.28 | 0.28 |
| 4K | mixed | BGRA | 0.21 | 0.21 | 1.88 | 0.18 | 0.18 | - | 0.74 | 0.74 | 0.74 |
| 4K | mixed | BGRX | 0.16 | 0.16 | 1.17 | 0.08 | 0.08 | - | 0.36 | 0.36 | 0.36 |
| 4K | noise | BGRA | 0.24 | 0.24 | 2.36 | 0.71 | 0.72 | - | 3.07 | 3.07 | 3.07 |
| 4K | noise | BGRX | 0.19 | 0.19 | 1.57 | 0.43 | 0.43 | - | 1.97 | 1.97 | 1.97 |
| **Sum** | | | **1.90** | **1.90** | **13.26** | **2.37** | **2.41** | - | **9.56** | **9.56** | **9.56** |

## Calibration

The CPU bench against the CPU columns of the e2e bench built from the same commit (sum over all cases; 1.00 means the two harnesses measure the same thing):

| Variant | Encode ratio | Decode ratio |
|---|---:|---:|
| hybrid-v1 | 0.95 | 0.94 |
| hybrid-v2 | 0.95 | 0.95 |
| gpu-stack | 0.96 | 0.98 |
| latest | 0.96 | 0.97 |
| latest-cpuent | 0.95 | 0.95 |

## Runs

| Pass | Variant | Bench | GPU util, temp before | Start | Seconds | Exit |
|---|---|---|---|---|---:|---:|
| 1 | stock | cpu | 29 %, 61 | 23:44:58 | 15 | 0 |
| 1 | cpu-opt | cpu | 0 %, 60 | 23:45:13 | 8 | 0 |
| 1 | hybrid-v1 | cpu | 0 %, 60 | 23:45:22 | 8 | 0 |
| 1 | hybrid-v1 | e2e | 0 %, 60 | 23:45:30 | 53 | 0 |
| 1 | hybrid-v2 | cpu | 19 %, 52 | 23:46:23 | 8 | 0 |
| 1 | hybrid-v2 | e2e | 0 %, 49 | 23:46:31 | 50 | 0 |
| 1 | gpu-stack | cpu | 36 %, 45 | 23:47:21 | 8 | 0 |
| 1 | gpu-stack | e2e | 0 %, 43 | 23:47:30 | 42 | 0 |
| 1 | latest | cpu | 36 %, 43 | 23:48:12 | 8 | 0 |
| 1 | latest | e2e | 0 %, 41 | 23:48:21 | 42 | 0 |
| 1 | latest-cpuent | e2e | 38 %, 41 | 23:49:03 | 50 | 0 |
| 2 | latest-cpuent | cpu | 35 %, 40 | 23:49:53 | 9 | 0 |
| 2 | latest-cpuent | e2e | 0 %, 38 | 23:50:02 | 50 | 0 |
| 2 | latest | e2e | 36 %, 39 | 23:50:52 | 42 | 0 |
| 2 | gpu-stack | cpu | 38 %, 39 | 23:51:34 | 8 | 0 |
| 2 | gpu-stack | e2e | 0 %, 37 | 23:51:43 | 42 | 0 |
| 2 | hybrid-v2 | cpu | 38 %, 38 | 23:52:26 | 8 | 0 |
| 2 | hybrid-v2 | e2e | 0 %, 37 | 23:52:34 | 50 | 0 |
| 2 | hybrid-v1 | cpu | 35 %, 38 | 23:53:24 | 8 | 0 |
| 2 | hybrid-v1 | e2e | 0 %, 37 | 23:53:33 | 52 | 0 |
| 2 | cpu-opt | cpu | 33 %, 38 | 23:54:25 | 8 | 0 |
| 2 | stock | cpu | 0 %, 36 | 23:54:33 | 16 | 0 |

Raw output of every run is in `raw/`.
