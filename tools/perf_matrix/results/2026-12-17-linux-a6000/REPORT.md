# libvmx performance matrix

- Date: 2026-12-17 20:47
- GPU: NVIDIA RTX A6000 (driver: NVIDIA RTX A6000, 620.70.06); CPU: 13th Gen Intel(R) Core(TM) i9-13900KS; OS: Linux-6.8.0-155-generic-x86_64-with-glibc2.39
- 8 threads, 200 iterations, 2 passes, res all per instance, OMT_SQ, quality 85, alternating order; values are the mean of the passes, `*` marks a spread over 10% between passes
- Every version built with the flags of tests/CMakeLists.txt and CXXFLAGS=-march=haswell

## Variants

| Name | Ref | Commit | Kind | Subject |
|---|---|---|---|---|
| stock | bench/a1828cb-linux | 61a8b44 | cpu | GCC: alignas for __declspec(align) |
| cpu-opt | bench/58b1997 | 58b1997 | cpu | Merge pull request #10 from ysdede/perf/comprehensive-tests-and-simd |
| hybrid-v1 | bench/1bb39c7 | 1bb39c7 | hybrid | Merge pull request #30 from ysdede/bench/vulkan-e2e |
| hybrid-v2 | bench/86d1baf | 86d1baf | hybrid | Merge pull request #34 from ysdede/docs/e2e-after-entropy |
| gpu-stack | bench/365984e | 365984e | hybrid | Merge commit '3b2939f' into bench/gpu-stack |
| latest | bench/0664933 | 0664933 | hybrid | Vulkan: read encode timestamps outside cpuEntropyMs; keep docs generic |
| latest-cpuent | bench/0664933 | 0664933 | hybrid-cpuent | Vulkan: read encode timestamps outside cpuEntropyMs; keep docs generic |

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
| 1080p | graphics | BGRA | 0.94 | 0.16 | 0.17 | 0.16 | 0.16 | 0.17 | 0.83 | 0.83 | 0.86 | 0.89 | 0.86 | latest CPU |
| 1080p | graphics | BGRX | 0.73 | 0.15 | 0.13 | 0.15 | 0.14* | 0.13 | 0.85 | 0.84 | 0.82 | 0.81 | 0.85 | latest CPU |
| 1080p | camera | BGRA | 0.65 | 0.25 | 0.27* | 0.24* | 0.24 | 0.25* | 0.71 | 0.74 | 0.71 | 0.70 | 0.76 | latest CPU |
| 1080p | camera | BGRX | 0.52 | 0.23 | 0.25* | 0.27* | 0.23 | 0.21* | 0.71* | 0.73 | 0.68 | 0.66 | 0.74* | latest CPU |
| 1080p | mixed | BGRA | 1.37* | 0.38 | 0.41 | 0.38 | 0.39 | 0.41 | 0.96 | 0.94 | 0.82 | 0.81 | 0.97 | latest CPU |
| 1080p | mixed | BGRX | 0.66 | 0.25 | 0.28* | 0.26 | 0.33* | 0.27 | 0.77 | 0.80 | 0.70 | 0.70 | 0.76 | latest CPU |
| 1080p | noise | BGRA | 2.41* | 0.88 | 0.89 | 0.90 | 0.87 | 0.87 | 2.10 | 1.83 | 1.14 | 1.15 | 1.85 | latest CPU |
| 1080p | noise | BGRX | 1.50* | 0.67 | 0.65 | 0.65* | 0.69 | 0.68 | 1.53 | 1.39 | 0.93 | 0.93 | 1.37 | latest CPU |
| 4K | graphics | BGRA | 2.54* | 1.12 | 1.12 | 1.14 | 1.13 | 1.13 | 2.73 | 2.68 | 2.75 | 2.71 | 2.71 | latest CPU |
| 4K | graphics | BGRX | 2.59 | 0.88 | 0.90 | 0.89 | 0.89 | 0.87 | 2.44 | 2.33 | 2.31 | 2.31 | 2.40 | latest CPU |
| 4K | camera | BGRA | 3.01* | 1.25 | 1.26 | 1.27 | 1.25 | 1.28 | 2.65 | 2.58 | 2.62 | 2.54 | 2.62 | latest CPU |
| 4K | camera | BGRX | 2.62 | 1.08 | 1.08 | 1.07 | 1.06 | 1.10 | 2.41 | 2.35 | 2.16 | 2.20 | 2.47 | latest CPU |
| 4K | mixed | BGRA | 4.92 | 1.86 | 1.83 | 1.84 | 1.86 | 1.86 | 3.75 | 3.58 | 2.92 | 2.98 | 3.66 | latest CPU |
| 4K | mixed | BGRX | 3.38* | 1.30 | 1.29 | 1.29 | 1.29 | 1.30 | 2.87 | 2.79 | 2.35 | 2.31 | 2.88 | latest CPU |
| 4K | noise | BGRA | 9.11* | 3.98 | 3.87 | 3.89 | 3.90 | 3.90 | 9.04 | 7.62 | 4.41 | 4.42 | 7.70 | latest CPU |
| 4K | noise | BGRX | 5.90* | 2.55 | 2.58 | 2.59 | 2.81 | 2.61 | 6.08 | 5.24 | 3.25 | 3.35 | 5.18 | latest CPU |
| **Sum** | | | **42.85** | **16.99** | **16.96** | **16.97** | **17.25** | **17.03** | **40.42** | **37.28** | **29.41** | **29.46** | **37.78** | |
| **vs first column** | | | 1.00x | 2.52x | 2.53x | 2.53x | 2.48x | 2.52x | 1.06x | 1.15x | 1.46x | 1.45x | 1.13x | |

## Encode, frame already on the GPU: wall ms per frame

CPU columns are derived: that version's CPU encode plus the frame readback measured in `latest`.

| Size | Content | Fmt | stock CPU + readback | cpu-opt CPU + readback | hybrid-v1 CPU + readback | hybrid-v2 CPU + readback | gpu-stack CPU + readback | latest CPU + readback | hybrid-v1 hybrid | hybrid-v2 hybrid | gpu-stack hybrid | latest hybrid | latest-cpuent hybrid | Fastest mode of the newest commit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1080p | graphics | BGRA | 1.46 | 0.67 | 0.68 | 0.67 | 0.67 | 0.69 | 0.40 | 0.38 | 0.39 | 0.39 | 0.40 | latest hybrid |
| 1080p | graphics | BGRX | 1.24 | 0.66 | 0.64 | 0.66 | 0.65* | 0.64 | 0.33* | 0.33 | 0.29 | 0.29 | 0.34 | latest hybrid |
| 1080p | camera | BGRA | 1.06* | 0.67* | 0.68* | 0.66* | 0.66* | 0.67* | 0.30 | 0.33 | 0.30 | 0.30 | 0.34* | latest hybrid |
| 1080p | camera | BGRX | 0.95 | 0.65 | 0.68* | 0.69* | 0.65 | 0.64* | 0.30* | 0.29* | 0.23 | 0.23 | 0.30* | latest hybrid |
| 1080p | mixed | BGRA | 1.79* | 0.79 | 0.82 | 0.79 | 0.80 | 0.82 | 0.57 | 0.57 | 0.44 | 0.43 | 0.58 | latest hybrid |
| 1080p | mixed | BGRX | 1.07 | 0.66 | 0.69* | 0.67 | 0.74* | 0.68 | 0.35 | 0.39 | 0.29 | 0.29 | 0.36 | latest hybrid |
| 1080p | noise | BGRA | 2.79* | 1.26 | 1.27 | 1.28 | 1.25 | 1.25 | 1.69 | 1.39 | 0.75 | 0.77 | 1.42 | latest hybrid |
| 1080p | noise | BGRX | 1.92* | 1.08 | 1.06 | 1.06* | 1.10 | 1.09 | 1.14 | 0.96 | 0.54 | 0.54 | 0.96 | latest hybrid |
| 4K | graphics | BGRA | 3.98* | 2.56 | 2.56 | 2.58 | 2.57 | 2.57 | 1.28* | 1.19 | 1.27 | 1.23* | 1.24 | latest hybrid |
| 4K | graphics | BGRX | 4.06 | 2.35 | 2.37 | 2.36 | 2.36 | 2.34 | 0.97 | 0.86 | 0.86 | 0.85 | 0.94 | latest hybrid |
| 4K | camera | BGRA | 4.39* | 2.63 | 2.64 | 2.65 | 2.63 | 2.66 | 1.15 | 1.07 | 1.10 | 1.02* | 1.14 | latest hybrid |
| 4K | camera | BGRX | 4.03 | 2.50 | 2.49 | 2.48 | 2.48 | 2.51 | 0.91 | 0.87 | 0.68 | 0.69* | 0.95 | latest hybrid |
| 4K | mixed | BGRA | 6.33 | 3.27 | 3.25 | 3.25 | 3.27 | 3.27 | 2.20 | 2.07 | 1.38 | 1.40 | 2.10 | latest hybrid |
| 4K | mixed | BGRX | 4.73* | 2.65 | 2.64 | 2.63 | 2.64 | 2.65 | 1.39 | 1.32 | 0.83 | 0.81 | 1.39 | latest hybrid |
| 4K | noise | BGRA | 10.52* | 5.39 | 5.29 | 5.30 | 5.31 | 5.31 | 7.37 | 5.99 | 2.77 | 2.74 | 5.96 | latest hybrid |
| 4K | noise | BGRX | 7.29* | 3.94 | 3.97 | 3.98 | 4.21 | 4.00 | 4.50 | 3.65 | 1.71 | 1.75 | 3.59 | latest hybrid |
| **Sum** | | | **57.59** | **31.73** | **31.71** | **31.71** | **31.99** | **31.77** | **24.84** | **21.64** | **13.86** | **13.74** | **22.02** | |
| **vs first column** | | | 1.00x | 1.81x | 1.82x | 1.82x | 1.80x | 1.81x | 2.32x | 2.66x | 4.16x | 4.19x | 2.62x | |

## Encode, process CPU time ms per frame (all threads), frame in a host-visible staging buffer

| Size | Content | Fmt | stock CPU | cpu-opt CPU | hybrid-v1 CPU | hybrid-v2 CPU | gpu-stack CPU | latest CPU | hybrid-v1 hybrid | hybrid-v2 hybrid | gpu-stack hybrid | latest hybrid | latest-cpuent hybrid | Fastest mode of the newest commit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1080p | graphics | BGRA | 3.16 | 1.15 | 1.10 | 1.12 | 1.07 | 1.18 | 0.96 | 0.87* | 0.09 | 0.10* | 0.82* | latest hybrid |
| 1080p | graphics | BGRX | 2.58 | 1.06* | 0.92* | 1.02 | 0.99 | 0.88 | 0.81 | 0.75* | 0.11 | 0.11 | 0.86 | latest hybrid |
| 1080p | camera | BGRA | 2.87 | 1.83 | 1.88 | 1.79* | 1.82* | 1.75* | 0.78* | 0.64* | 0.25* | 0.28* | 0.68* | latest hybrid |
| 1080p | camera | BGRX | 2.65 | 1.72 | 1.88 | 1.82* | 1.73* | 1.69* | 0.82* | 0.55 | 0.12* | 0.17* | 0.54* | latest hybrid |
| 1080p | mixed | BGRA | 4.58 | 2.79 | 3.00 | 2.93* | 2.89 | 2.92 | 1.63 | 1.53 | 0.09 | 0.10* | 1.69* | latest hybrid |
| 1080p | mixed | BGRX | 3.10 | 1.94* | 2.13 | 2.00 | 2.35 | 1.94 | 0.94 | 1.00* | 0.12* | 0.11* | 0.92 | latest hybrid |
| 1080p | noise | BGRA | 10.88 | 6.84 | 6.87 | 7.18 | 6.68 | 6.78 | 7.95 | 5.77 | 0.58 | 0.60 | 5.84 | latest hybrid |
| 1080p | noise | BGRX | 7.35 | 4.69 | 4.64 | 4.65* | 4.64 | 4.88 | 5.13 | 3.83 | 0.17 | 0.17 | 3.69 | latest hybrid |
| 4K | graphics | BGRA | 12.75 | 8.75 | 8.83 | 8.91 | 8.75 | 8.84 | 2.42* | 2.12 | 0.26* | 0.23 | 2.20 | latest hybrid |
| 4K | graphics | BGRX | 11.89 | 6.87 | 6.97 | 6.96 | 7.00 | 6.76 | 2.23* | 1.86 | 0.23 | 0.23 | 1.83 | latest hybrid |
| 4K | camera | BGRA | 13.34 | 9.93 | 9.82 | 9.95 | 9.98 | 9.95 | 2.12 | 2.11 | 0.28 | 0.28* | 2.11 | latest hybrid |
| 4K | camera | BGRX | 11.97 | 8.56 | 8.32 | 8.44 | 8.27 | 8.71 | 1.83 | 1.86 | 0.20 | 0.22* | 1.92 | latest hybrid |
| 4K | mixed | BGRA | 17.89 | 14.55 | 14.41 | 14.52 | 14.38 | 14.36 | 6.86 | 6.21 | 0.82 | 0.79* | 6.25 | latest hybrid |
| 4K | mixed | BGRX | 13.35 | 9.85 | 9.78 | 9.80 | 10.11 | 9.98 | 3.35 | 3.38 | 0.29* | 0.25* | 3.36 | latest hybrid |
| 4K | noise | BGRA | 42.53 | 30.00 | 29.22 | 29.63 | 29.57 | 29.59 | 32.64 | 23.05 | 2.65 | 2.54 | 23.02 | latest hybrid |
| 4K | noise | BGRX | 29.16 | 20.11 | 20.12 | 20.52 | 21.74 | 20.50 | 20.66 | 14.54 | 1.60 | 1.61 | 14.40 | latest hybrid |
| **Sum** | | | **190.07** | **130.63** | **129.88** | **131.27** | **131.97** | **130.68** | **91.12** | **70.07** | **7.87** | **7.78** | **70.14** | |
| **vs first column** | | | 1.00x | 1.45x | 1.46x | 1.45x | 1.44x | 1.45x | 2.09x | 2.71x | 24.17x | 24.45x | 2.71x | |

## Decode, frame to a host-visible staging buffer: wall ms per frame

Hybrid columns: hybrid decode, then readback into a host-visible staging buffer. The final copy from that buffer to ordinary memory is not included.

| Size | Content | Fmt | stock CPU | cpu-opt CPU | hybrid-v1 CPU | hybrid-v2 CPU | gpu-stack CPU | latest CPU | hybrid-v1 hybrid | hybrid-v2 hybrid | gpu-stack hybrid | latest hybrid | latest-cpuent hybrid | Fastest mode of the newest commit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1080p | graphics | BGRA | 0.46 | 0.19* | 0.20 | 0.17* | 0.16* | 0.21 | 0.71 | 0.73 | 0.79 | 0.80 | 0.74 | latest CPU |
| 1080p | graphics | BGRX | 0.42 | 0.14* | 0.15 | 0.15* | 0.14* | 0.15 | 0.71 | 0.72 | 0.76 | 0.74 | 0.72 | latest CPU |
| 1080p | camera | BGRA | 0.29 | 0.17 | 0.18 | 0.17* | 0.17 | 0.16* | 0.61* | 0.64 | 0.62* | 0.61* | 0.65 | latest CPU |
| 1080p | camera | BGRX | 0.36* | 0.16 | 0.17* | 0.15 | 0.17 | 0.15 | 0.58* | 0.61 | 0.61 | 0.61 | 0.62 | latest CPU |
| 1080p | mixed | BGRA | 1.31 | 0.35* | 0.33 | 0.33 | 0.39* | 0.34 | 0.85 | 0.84 | 0.83 | 0.84 | 0.86 | latest CPU |
| 1080p | mixed | BGRX | 0.70 | 0.24* | 0.21 | 0.26 | 0.26 | 0.24* | 0.66 | 0.68 | 0.69 | 0.69 | 0.66 | latest CPU |
| 1080p | noise | BGRA | 3.34* | 0.80 | 0.80 | 0.81 | 0.80 | 0.80 | 1.87 | 1.75 | 1.74 | 1.74 | 1.75 | latest CPU |
| 1080p | noise | BGRX | 2.21* | 0.53 | 0.57 | 0.56 | 0.55 | 0.55 | 1.37 | 1.27 | 1.25 | 1.26 | 1.27 | latest CPU |
| 4K | graphics | BGRA | 1.98 | 1.02 | 0.99 | 0.99 | 1.01 | 1.00 | 2.22 | 2.27 | 2.44 | 2.42* | 2.24 | latest CPU |
| 4K | graphics | BGRX | 2.07 | 0.80 | 0.79 | 0.80 | 0.81 | 0.81 | 2.14 | 2.13 | 2.24 | 2.22 | 2.12 | latest CPU |
| 4K | camera | BGRA | 1.75* | 0.99 | 0.98 | 0.99 | 0.99 | 0.99 | 2.16 | 2.12 | 2.30 | 2.19 | 2.13 | latest CPU |
| 4K | camera | BGRX | 2.17 | 0.81 | 0.82 | 0.81 | 0.82 | 0.81 | 2.01 | 2.01 | 2.06 | 2.13 | 2.05 | latest CPU |
| 4K | mixed | BGRA | 5.32 | 1.54* | 1.48 | 1.50 | 1.54 | 1.50 | 3.10 | 3.06 | 3.12 | 3.19 | 3.10 | latest CPU |
| 4K | mixed | BGRX | 3.62* | 1.04 | 1.05 | 1.06 | 1.06 | 1.06 | 2.37 | 2.38 | 2.45 | 2.40 | 2.40 | latest CPU |
| 4K | noise | BGRA | 12.46* | 3.08 | 3.08 | 3.08 | 3.10 | 3.09 | 7.71 | 7.07 | 6.85 | 6.88 | 7.10 | latest CPU |
| 4K | noise | BGRX | 9.11 | 2.05 | 2.01 | 2.02 | 2.21 | 2.04 | 5.25 | 5.03 | 4.72 | 4.85 | 4.88 | latest CPU |
| **Sum** | | | **47.58** | **13.93** | **13.82** | **13.86** | **14.16** | **13.92** | **34.32** | **33.32** | **33.46** | **33.56** | **33.29** | |
| **vs first column** | | | 1.00x | 3.42x | 3.44x | 3.43x | 3.36x | 3.42x | 1.39x | 1.43x | 1.42x | 1.42x | 1.43x | |

## Decode, frame to the GPU: wall ms per frame

CPU columns are derived: that version's CPU decode plus the upload measured in `latest`.

| Size | Content | Fmt | stock CPU + upload | cpu-opt CPU + upload | hybrid-v1 CPU + upload | hybrid-v2 CPU + upload | gpu-stack CPU + upload | latest CPU + upload | hybrid-v1 hybrid | hybrid-v2 hybrid | gpu-stack hybrid | latest hybrid | latest-cpuent hybrid | Fastest mode of the newest commit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1080p | graphics | BGRA | 1.03 | 0.76* | 0.77 | 0.74* | 0.73* | 0.78 | 0.29 | 0.30* | 0.33 | 0.32 | 0.29 | latest-cpuent hybrid |
| 1080p | graphics | BGRX | 0.99 | 0.71* | 0.73 | 0.72* | 0.71* | 0.73 | 0.24 | 0.24 | 0.27 | 0.26 | 0.26 | latest hybrid |
| 1080p | camera | BGRA | 0.76 | 0.64 | 0.66 | 0.64* | 0.64 | 0.63* | 0.23* | 0.24 | 0.24* | 0.23 | 0.24* | latest hybrid |
| 1080p | camera | BGRX | 0.83* | 0.63 | 0.64* | 0.62 | 0.64 | 0.62 | 0.21* | 0.22* | 0.21 | 0.22* | 0.21 | latest-cpuent hybrid |
| 1080p | mixed | BGRA | 1.75 | 0.79* | 0.77 | 0.77 | 0.82* | 0.78 | 0.48* | 0.47 | 0.48 | 0.48 | 0.49 | latest hybrid |
| 1080p | mixed | BGRX | 1.15 | 0.69* | 0.66 | 0.70 | 0.71 | 0.69* | 0.29 | 0.30 | 0.33* | 0.31 | 0.29 | latest-cpuent hybrid |
| 1080p | noise | BGRA | 3.77* | 1.23 | 1.23 | 1.24 | 1.23 | 1.23 | 1.45 | 1.33 | 1.33 | 1.33 | 1.33 | latest CPU + upload |
| 1080p | noise | BGRX | 2.65* | 0.97 | 1.00 | 1.00 | 0.99 | 0.99 | 0.99 | 0.89 | 0.87 | 0.88 | 0.89 | latest hybrid |
| 4K | graphics | BGRA | 3.58 | 2.62 | 2.60 | 2.60 | 2.61 | 2.60 | 0.86* | 0.86 | 0.94 | 0.94* | 0.86 | latest-cpuent hybrid |
| 4K | graphics | BGRX | 3.71 | 2.44 | 2.42 | 2.44 | 2.44 | 2.45 | 0.71 | 0.70 | 0.76 | 0.77 | 0.70 | latest-cpuent hybrid |
| 4K | camera | BGRA | 3.33* | 2.58 | 2.57 | 2.58 | 2.58 | 2.58 | 0.84 | 0.83 | 0.93 | 0.88 | 0.84 | latest-cpuent hybrid |
| 4K | camera | BGRX | 3.81 | 2.46 | 2.46 | 2.46 | 2.46 | 2.46 | 0.68 | 0.69 | 0.72 | 0.77 | 0.72 | latest-cpuent hybrid |
| 4K | mixed | BGRA | 6.98 | 3.21* | 3.14 | 3.17 | 3.21 | 3.16 | 1.70 | 1.67 | 1.75 | 1.81 | 1.69 | latest-cpuent hybrid |
| 4K | mixed | BGRX | 5.21* | 2.63 | 2.63 | 2.65 | 2.65 | 2.65 | 1.09 | 1.12 | 1.14 | 1.13 | 1.13 | latest hybrid |
| 4K | noise | BGRA | 14.09* | 4.70 | 4.70 | 4.71 | 4.72 | 4.72 | 6.14 | 5.57 | 5.41 | 5.44 | 5.58 | latest CPU + upload |
| 4K | noise | BGRX | 10.73 | 3.67 | 3.63 | 3.64 | 3.83 | 3.67 | 3.94 | 3.67 | 3.40 | 3.46 | 3.55 | latest hybrid |
| **Sum** | | | **64.35** | **30.71** | **30.59** | **30.64** | **30.95** | **30.70** | **20.16** | **19.12** | **19.12** | **19.23** | **19.07** | |
| **vs first column** | | | 1.00x | 2.10x | 2.10x | 2.10x | 2.08x | 2.10x | 3.19x | 3.37x | 3.37x | 3.35x | 3.37x | |

## Hybrid encode, GPU wait and CPU entropy: ms per frame (frame on the GPU)

| Size | Content | Fmt | hybrid-v1 wait | hybrid-v2 wait | gpu-stack wait | latest wait | latest-cpuent wait | hybrid-v1 entropy | hybrid-v2 entropy | gpu-stack entropy | latest entropy | latest-cpuent entropy |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1080p | graphics | BGRA | 0.24 | 0.24 | 0.33 | 0.34 | 0.26 | 0.15 | 0.13 | 0.05 | 0.05 | 0.14 |
| 1080p | graphics | BGRX | 0.21 | 0.21 | 0.24 | 0.25 | 0.21 | 0.13* | 0.12* | 0.05 | 0.05 | 0.14 |
| 1080p | camera | BGRA | 0.23 | 0.23 | 0.27 | 0.27 | 0.23 | 0.08* | 0.09 | 0.04* | 0.04* | 0.11* |
| 1080p | camera | BGRX | 0.18* | 0.20 | 0.19 | 0.20 | 0.20 | 0.10* | 0.09* | 0.04 | 0.04 | 0.11* |
| 1080p | mixed | BGRA | 0.34 | 0.35 | 0.37 | 0.37 | 0.34 | 0.23 | 0.21 | 0.06 | 0.06 | 0.23* |
| 1080p | mixed | BGRX | 0.23 | 0.24 | 0.24 | 0.25 | 0.23 | 0.13* | 0.14* | 0.04* | 0.04* | 0.13* |
| 1080p | noise | BGRA | 0.69 | 0.69 | 0.63 | 0.62 | 0.69 | 1.00 | 0.70 | 0.12* | 0.15 | 0.72 |
| 1080p | noise | BGRX | 0.46 | 0.46 | 0.41 | 0.42 | 0.47 | 0.68 | 0.49 | 0.12 | 0.12 | 0.48 |
| 4K | graphics | BGRA | 0.84 | 0.82* | 1.12 | 1.09* | 0.85 | 0.44* | 0.37 | 0.14 | 0.14 | 0.39 |
| 4K | graphics | BGRX | 0.61 | 0.55 | 0.74 | 0.74 | 0.62 | 0.35* | 0.30 | 0.11 | 0.11 | 0.32 |
| 4K | camera | BGRA | 0.80 | 0.74 | 0.98 | 0.91* | 0.80 | 0.34 | 0.33 | 0.12 | 0.11* | 0.34 |
| 4K | camera | BGRX | 0.65 | 0.59 | 0.57 | 0.60* | 0.67 | 0.26 | 0.27 | 0.09 | 0.10* | 0.29 |
| 4K | mixed | BGRA | 1.28 | 1.24 | 1.18 | 1.19 | 1.27 | 0.91 | 0.82 | 0.20 | 0.20* | 0.81 |
| 4K | mixed | BGRX | 0.84 | 0.77 | 0.69 | 0.67* | 0.83 | 0.55 | 0.55 | 0.14 | 0.14 | 0.56 |
| 4K | noise | BGRA | 2.94* | 2.84 | 2.30 | 2.26 | 2.82 | 4.36 | 3.09 | 0.46 | 0.47 | 3.08 |
| 4K | noise | BGRX | 1.69 | 1.73 | 1.39 | 1.42 | 1.69 | 2.79 | 1.91 | 0.33 | 0.33 | 1.90 |
| **Sum** | | | **12.22** | **11.89** | **11.67** | **11.59** | **12.17** | **12.50** | **9.62** | **2.10** | **2.13** | **9.74** |

## GPU execution time per frame, ms (timestamp queries)

| Size | Content | Fmt | gpu-stack DCT | latest DCT | latest-cpuent DCT | gpu-stack entropy | latest entropy | latest-cpuent entropy | gpu-stack IDCT | latest IDCT | latest-cpuent IDCT |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1080p | graphics | BGRA | 0.18 | 0.18 | 0.21 | 0.10 | 0.11 | - | 0.11 | 0.11 | 0.11 |
| 1080p | graphics | BGRX | 0.11 | 0.11 | 0.16 | 0.08 | 0.09 | - | 0.08 | 0.08 | 0.08 |
| 1080p | camera | BGRA | 0.19 | 0.19 | 0.19 | 0.03 | 0.03 | - | 0.10 | 0.10 | 0.10 |
| 1080p | camera | BGRX | 0.12 | 0.12 | 0.15 | 0.03 | 0.03 | - | 0.07 | 0.07 | 0.07 |
| 1080p | mixed | BGRA | 0.22 | 0.21 | 0.30 | 0.11 | 0.11 | - | 0.17 | 0.17 | 0.17 |
| 1080p | mixed | BGRX | 0.15 | 0.15 | 0.19 | 0.05 | 0.05 | - | 0.09 | 0.09 | 0.09 |
| 1080p | noise | BGRA | 0.23 | 0.22 | 0.64 | 0.36 | 0.36 | - | 0.63 | 0.63 | 0.63 |
| 1080p | noise | BGRX | 0.16* | 0.16* | 0.42 | 0.21 | 0.22 | - | 0.39 | 0.40 | 0.40 |
| 4K | graphics | BGRA | 0.81 | 0.76* | 0.78 | 0.24 | 0.24 | - | 0.41 | 0.41 | 0.42 |
| 4K | graphics | BGRX | 0.47 | 0.47 | 0.56 | 0.20 | 0.21 | - | 0.30 | 0.30 | 0.29 |
| 4K | camera | BGRA | 0.81 | 0.76* | 0.74 | 0.05 | 0.06 | - | 0.38 | 0.38 | 0.38 |
| 4K | camera | BGRX | 0.47 | 0.46 | 0.61 | 0.05 | 0.05 | - | 0.27 | 0.27 | 0.27 |
| 4K | mixed | BGRA | 0.82 | 0.78 | 1.18 | 0.28 | 0.28 | - | 0.65 | 0.65 | 0.65 |
| 4K | mixed | BGRX | 0.48* | 0.47 | 0.77 | 0.12 | 0.12 | - | 0.34 | 0.34 | 0.34 |
| 4K | noise | BGRA | 0.90 | 0.87 | 2.57 | 1.22 | 1.25 | - | 2.45 | 2.46 | 2.48 |
| 4K | noise | BGRX | 0.57* | 0.57* | 1.56 | 0.71 | 0.71 | - | 1.55 | 1.58 | 1.63 |
| **Sum** | | | **6.68** | **6.48** | **11.05** | **3.85** | **3.92** | - | **8.00** | **8.05** | **8.12** |

## Calibration

The CPU bench against the CPU columns of the e2e bench built from the same commit (sum over all cases; 1.00 means the two harnesses measure the same thing):

| Variant | Encode ratio | Decode ratio |
|---|---:|---:|
| hybrid-v1 | 0.91 | 0.91 |
| hybrid-v2 | 0.90 | 0.91 |
| gpu-stack | 0.90 | 0.90 |
| latest | 0.89 | 0.89 |
| latest-cpuent | 0.91 | 0.91 |

## Runs

| Pass | Variant | Bench | GPU util, temp before | Start | Seconds | Exit |
|---|---|---|---|---|---:|---:|
| 1 | stock | cpu | 20 %, 59.06 | 20:47:09 | 20 | 0 |
| 1 | cpu-opt | cpu | 0 %, 58.06 | 20:47:29 | 7 | 0 |
| 1 | hybrid-v1 | cpu | 0 %, 58.00 | 20:47:37 | 7 | 0 |
| 1 | hybrid-v1 | e2e | 0 %, 58.00 | 20:47:44 | 49 | 0 |
| 1 | hybrid-v2 | cpu | 36 %, 60.53 | 20:48:33 | 7 | 0 |
| 1 | hybrid-v2 | e2e | 0 %, 60.09 | 20:48:41 | 48 | 0 |
| 1 | gpu-stack | cpu | 39 %, 62.09 | 20:49:28 | 7 | 0 |
| 1 | gpu-stack | e2e | 0 %, 61.50 | 20:49:36 | 45 | 0 |
| 1 | latest | cpu | 41 %, 64.22 | 20:50:21 | 7 | 0 |
| 1 | latest | e2e | 0 %, 62.78 | 20:50:28 | 45 | 0 |
| 1 | latest-cpuent | e2e | 41 %, 64.62 | 20:51:13 | 48 | 0 |
| 2 | latest-cpuent | cpu | 38 %, 63.31 | 20:52:01 | 7 | 0 |
| 2 | latest-cpuent | e2e | 0 %, 62.59 | 20:52:08 | 48 | 0 |
| 2 | latest | e2e | 36 %, 62.72 | 20:52:57 | 45 | 0 |
| 2 | gpu-stack | cpu | 42 %, 64.28 | 20:53:42 | 7 | 0 |
| 2 | gpu-stack | e2e | 0 %, 62.62 | 20:53:49 | 45 | 0 |
| 2 | hybrid-v2 | cpu | 42 %, 64.28 | 20:54:35 | 7 | 0 |
| 2 | hybrid-v2 | e2e | 0 %, 62.69 | 20:54:42 | 48 | 0 |
| 2 | hybrid-v1 | cpu | 39 %, 62.72 | 20:55:30 | 7 | 0 |
| 2 | hybrid-v1 | e2e | 0 %, 61.94 | 20:55:37 | 50 | 0 |
| 2 | cpu-opt | cpu | 35 %, 62.03 | 20:56:27 | 7 | 0 |
| 2 | stock | cpu | 0 %, 61.38 | 20:56:35 | 20 | 0 |

Raw output of every run is in `raw/`.
