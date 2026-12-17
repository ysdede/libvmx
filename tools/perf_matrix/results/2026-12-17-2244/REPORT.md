# libvmx performance matrix

- Date: 2026-12-17 23:16
- GPU: NVIDIA RTX A6000; CPU: AMD64 Family 23 Model 49 Stepping 0, AuthenticAMD; OS: Windows-10-10.0.19045-SP0
- 8 threads per instance, OMT_SQ, quality 85, 200 iterations, 2 passes (alternating order); values are the mean of the passes, `*` marks a spread over 10% between passes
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

| Size | Content | Fmt | stock CPU | cpu-opt CPU | hybrid-v1 CPU | hybrid-v2 CPU | gpu-stack CPU | latest CPU | hybrid-v1 hybrid | hybrid-v2 hybrid | gpu-stack hybrid | latest hybrid | latest-cpuent hybrid |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1080p | graphics | BGRA | 1.96 | 0.83* | 0.80* | 0.69* | 0.71* | 0.66* | 2.55* | 2.09* | 1.50* | 1.50 | 1.68* |
| 1080p | graphics | BGRX | 1.54 | 0.64* | 0.59* | 0.54* | 0.56* | 0.57* | 2.18* | 1.79 | 1.35* | 1.44 | 1.65 |
| 1080p | camera | BGRA | 1.84 | 1.00* | 0.88* | 0.82* | 0.81* | 0.69 | 2.26* | 1.81* | 1.33 | 1.42 | 1.68 |
| 1080p | camera | BGRX | 1.56 | 0.89* | 0.87 | 0.75 | 0.69* | 0.64* | 1.91* | 1.63 | 1.33* | 1.42 | 1.63* |
| 1080p | mixed | BGRA | 2.46 | 1.39* | 1.42* | 1.48 | 1.31 | 1.29* | 3.21* | 2.62 | 1.59 | 1.60 | 2.57* |
| 1080p | mixed | BGRX | 1.58* | 0.88* | 0.94* | 1.06* | 0.83* | 0.83 | 2.09* | 1.92 | 1.45* | 1.43* | 1.95* |
| 1080p | noise | BGRA | 5.40 | 3.81* | 3.94* | 3.84* | 3.22* | 3.44 | 6.25 | 5.24* | 2.23* | 2.02* | 4.93 |
| 1080p | noise | BGRX | 3.28* | 2.49* | 3.08 | 2.38* | 2.56 | 2.33* | 4.63* | 3.56* | 1.85* | 1.65 | 3.95 |
| 4K | graphics | BGRA | 5.45* | 2.72* | 2.94* | 3.06* | 2.92 | 2.94* | 5.35* | 5.01 | 4.38 | 3.68 | 5.04* |
| 4K | graphics | BGRX | 4.43* | 2.38* | 2.42* | 2.47 | 2.25* | 2.35* | 4.79 | 4.30* | 4.26* | 3.24 | 4.77* |
| 4K | camera | BGRA | 4.88* | 3.22* | 2.92* | 3.37* | 2.88* | 3.06 | 5.48* | 5.51 | 4.67* | 4.16 | 5.66* |
| 4K | camera | BGRX | 4.62* | 2.50* | 2.88* | 2.92* | 2.47* | 3.20 | 5.60* | 4.96* | 4.33 | 3.62 | 5.60* |
| 4K | mixed | BGRA | 7.81 | 4.92 | 4.95* | 4.96* | 4.68* | 4.37* | 9.06* | 7.94* | 4.77* | 4.04* | 8.50* |
| 4K | mixed | BGRX | 4.73 | 3.32 | 3.29* | 3.49* | 2.93* | 2.83* | 6.64* | 6.13* | 4.43* | 3.98 | 6.08* |
| 4K | noise | BGRA | 17.87* | 12.32 | 15.32* | 13.27* | 12.69* | 11.30* | 21.98* | 17.79* | 6.54 | 5.62* | 17.19* |
| 4K | noise | BGRX | 11.17 | 8.54* | 10.08* | 9.09* | 8.95* | 7.49 | 16.08* | 12.71 | 4.96 | 4.86* | 12.72* |
| **Sum** | | | **80.57** | **51.86** | **57.32** | **54.18** | **50.48** | **48.01** | **100.05** | **85.04** | **50.99** | **45.66** | **85.59** |
| **vs first column** | | | 1.00x | 1.55x | 1.41x | 1.49x | 1.60x | 1.68x | 0.81x | 0.95x | 1.58x | 1.76x | 0.94x |

## Encode, frame already on the GPU: wall ms per frame

CPU columns are derived: that version's CPU encode plus the frame readback measured in `latest`.

| Size | Content | Fmt | stock CPU + readback | cpu-opt CPU + readback | hybrid-v1 CPU + readback | hybrid-v2 CPU + readback | gpu-stack CPU + readback | latest CPU + readback | hybrid-v1 hybrid | hybrid-v2 hybrid | gpu-stack hybrid | latest hybrid | latest-cpuent hybrid |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1080p | graphics | BGRA | 2.54 | 1.42* | 1.39* | 1.27* | 1.29* | 1.24* | 1.33* | 1.11* | 0.74 | 0.76 | 0.92 |
| 1080p | graphics | BGRX | 2.12 | 1.22* | 1.17* | 1.11* | 1.15* | 1.15* | 1.15* | 0.95 | 0.64 | 0.67 | 0.89 |
| 1080p | camera | BGRA | 2.43 | 1.60* | 1.47* | 1.42* | 1.41* | 1.28 | 1.33* | 1.00* | 0.69* | 0.70* | 0.99 |
| 1080p | camera | BGRX | 2.15 | 1.48* | 1.46 | 1.34 | 1.28* | 1.23* | 1.08* | 0.93 | 0.60* | 0.65 | 0.95* |
| 1080p | mixed | BGRA | 3.07 | 1.99* | 2.02* | 2.08 | 1.92 | 1.90* | 2.29* | 1.92* | 0.91* | 0.86 | 1.84* |
| 1080p | mixed | BGRX | 2.17* | 1.46* | 1.52* | 1.64* | 1.42* | 1.42* | 1.26* | 1.22 | 0.70* | 0.69 | 1.25* |
| 1080p | noise | BGRA | 6.03 | 4.44* | 4.57* | 4.47* | 3.85* | 4.06 | 5.46 | 4.38* | 1.33* | 1.23* | 4.29* |
| 1080p | noise | BGRX | 3.87* | 3.08* | 3.67 | 2.96* | 3.15 | 2.92* | 3.80 | 2.86* | 1.13* | 1.04 | 3.08 |
| 4K | graphics | BGRA | 7.21* | 4.49* | 4.71* | 4.83* | 4.69* | 4.71* | 2.73 | 2.56* | 1.71 | 1.64 | 2.67 |
| 4K | graphics | BGRX | 6.12* | 4.07* | 4.12* | 4.16* | 3.94* | 4.04* | 2.54 | 2.10 | 1.69* | 1.24 | 2.33* |
| 4K | camera | BGRA | 6.86* | 5.21* | 4.89* | 5.35* | 4.86* | 5.04 | 3.16* | 2.92* | 1.83* | 1.50 | 3.29* |
| 4K | camera | BGRX | 6.44* | 4.31* | 4.70* | 4.73* | 4.29* | 5.02 | 2.98* | 2.68* | 1.24* | 1.18* | 2.85* |
| 4K | mixed | BGRA | 9.66 | 6.77 | 6.80* | 6.81* | 6.53* | 6.22* | 6.64* | 5.72* | 2.14 | 1.83* | 6.11* |
| 4K | mixed | BGRX | 6.62 | 5.21 | 5.18* | 5.38* | 4.82* | 4.71* | 4.20* | 3.68 | 1.60* | 1.38* | 3.56* |
| 4K | noise | BGRA | 19.71* | 14.16 | 17.16* | 15.11* | 14.53* | 13.14* | 19.95* | 15.72* | 3.86 | 3.33* | 15.22* |
| 4K | noise | BGRX | 13.02 | 10.38* | 11.93* | 10.94* | 10.80* | 9.34 | 13.44* | 10.19* | 2.59 | 2.58* | 10.16* |
| **Sum** | | | **100.00** | **71.29** | **76.75** | **73.61** | **69.92** | **67.44** | **73.33** | **59.94** | **23.41** | **21.29** | **60.41** |
| **vs first column** | | | 1.00x | 1.40x | 1.30x | 1.36x | 1.43x | 1.48x | 1.36x | 1.67x | 4.27x | 4.70x | 1.66x |

## Encode, process CPU time ms per frame (all threads), frame in a host-visible staging buffer

| Size | Content | Fmt | stock CPU | cpu-opt CPU | hybrid-v1 CPU | hybrid-v2 CPU | gpu-stack CPU | latest CPU | hybrid-v1 hybrid | hybrid-v2 hybrid | gpu-stack hybrid | latest hybrid | latest-cpuent hybrid |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1080p | graphics | BGRA | 6.55 | 3.56 | 3.62 | 4.00 | 3.61 | 3.42 | 1.60 | 1.38 | 0.36 | 0.39 | 1.44 |
| 1080p | graphics | BGRX | 5.15 | 2.73 | 2.83* | 2.85 | 2.61* | 2.53 | 1.31 | 1.13 | 0.36 | 0.37 | 1.17 |
| 1080p | camera | BGRA | 6.03 | 4.21 | 4.22 | 4.29 | 4.18 | 4.13 | 1.33 | 1.33 | 0.36 | 0.39 | 1.33 |
| 1080p | camera | BGRX | 5.12 | 3.62 | 3.77 | 3.86 | 3.62 | 3.54 | 1.12 | 1.13 | 0.39 | 0.41 | 1.13 |
| 1080p | mixed | BGRA | 8.23 | 6.70 | 6.81 | 6.88 | 6.77 | 6.63 | 4.61 | 3.75 | 0.46 | 0.48 | 3.75 |
| 1080p | mixed | BGRX | 5.77 | 4.30 | 4.41 | 4.29 | 4.35 | 4.23 | 2.17 | 1.98 | 0.41 | 0.41 | 2.00 |
| 1080p | noise | BGRA | 22.09 | 18.97 | 19.11 | 19.76 | 18.99 | 18.66 | 24.62 | 16.38 | 1.22 | 1.19 | 16.83 |
| 1080p | noise | BGRX | 14.70 | 12.09 | 12.33 | 12.16 | 12.20 | 11.97 | 15.07 | 9.97 | 0.63* | 0.57 | 10.19 |
| 4K | graphics | BGRA | 23.29 | 12.57* | 12.68 | 13.61 | 12.73 | 12.79 | 5.04 | 4.25 | 0.57 | 0.53 | 4.33 |
| 4K | graphics | BGRX | 19.09 | 10.48* | 10.91 | 11.06 | 10.88 | 11.05 | 3.96 | 3.30 | 0.56 | 0.53 | 3.33 |
| 4K | camera | BGRA | 22.98 | 15.28 | 15.92 | 15.88 | 15.73 | 15.93 | 3.95 | 3.97 | 0.62 | 0.59* | 4.02 |
| 4K | camera | BGRX | 19.46 | 13.74 | 13.79 | 14.06 | 13.94 | 13.96 | 3.26 | 3.31 | 0.59 | 0.56* | 3.35 |
| 4K | mixed | BGRA | 31.23 | 25.75 | 26.02 | 26.39 | 25.91 | 26.35 | 17.43 | 13.89 | 1.19 | 1.19 | 14.12 |
| 4K | mixed | BGRX | 21.36 | 16.11 | 16.39 | 16.51 | 16.57 | 16.70 | 7.23 | 6.58 | 0.67 | 0.65* | 6.60 |
| 4K | noise | BGRA | 86.86 | 74.59 | 75.53 | 75.73 | 75.33 | 73.65 | 97.59 | 65.98 | 3.29 | 3.58* | 67.22 |
| 4K | noise | BGRX | 57.41 | 48.11 | 49.20 | 49.03 | 48.69 | 47.81 | 60.26 | 40.84 | 2.25 | 2.27 | 41.49 |
| **Sum** | | | **355.31** | **272.81** | **277.55** | **280.37** | **276.11** | **273.37** | **250.55** | **179.17** | **13.93** | **14.11** | **182.31** |
| **vs first column** | | | 1.00x | 1.30x | 1.28x | 1.27x | 1.29x | 1.30x | 1.42x | 1.98x | 25.51x | 25.18x | 1.95x |

## Decode, frame to a host-visible staging buffer: wall ms per frame

Hybrid columns: hybrid decode, then readback into a host-visible staging buffer. The final copy from that buffer to ordinary memory is not included.

| Size | Content | Fmt | stock CPU | cpu-opt CPU | hybrid-v1 CPU | hybrid-v2 CPU | gpu-stack CPU | latest CPU | hybrid-v1 hybrid | hybrid-v2 hybrid | gpu-stack hybrid | latest hybrid | latest-cpuent hybrid |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1080p | graphics | BGRA | 1.52 | 0.83* | 0.83* | 0.74* | 0.76* | 0.75* | 1.88* | 1.79* | 1.39* | 1.54 | 1.42 |
| 1080p | graphics | BGRX | 1.52* | 0.72* | 0.66* | 0.57* | 0.65* | 0.62* | 1.60* | 1.36 | 1.29 | 1.35 | 1.29 |
| 1080p | camera | BGRA | 1.46* | 0.97* | 0.83* | 0.75* | 0.76* | 0.70 | 2.00* | 1.41 | 1.37* | 1.57 | 1.35 |
| 1080p | camera | BGRX | 1.39 | 0.74* | 0.75 | 0.66 | 0.63* | 0.61* | 1.57* | 1.40 | 1.43* | 1.52 | 1.34* |
| 1080p | mixed | BGRA | 2.71* | 1.41* | 1.44* | 1.42 | 1.28 | 1.22* | 2.51* | 2.38* | 2.45* | 2.25 | 2.29* |
| 1080p | mixed | BGRX | 1.86 | 0.89* | 0.94* | 0.98* | 0.82* | 0.88 | 1.79* | 1.69 | 1.88* | 1.79 | 1.69* |
| 1080p | noise | BGRA | 5.99* | 3.08* | 3.13* | 3.19 | 2.60* | 2.98 | 5.21 | 4.70* | 5.55* | 5.04* | 4.91 |
| 1080p | noise | BGRX | 4.11* | 2.23* | 2.65 | 2.00* | 2.10* | 1.95* | 3.68* | 3.15* | 3.62* | 3.42* | 3.48 |
| 4K | graphics | BGRA | 4.38* | 2.77* | 2.96* | 3.21 | 2.85 | 3.02* | 3.98 | 3.58 | 4.21 | 3.56 | 4.00* |
| 4K | graphics | BGRX | 4.08* | 2.40* | 2.46* | 2.55 | 2.27* | 2.40* | 3.68 | 3.29 | 4.39* | 3.25 | 3.60* |
| 4K | camera | BGRA | 3.88* | 3.05* | 2.84* | 3.33* | 2.73* | 2.88 | 4.30* | 3.71 | 4.94* | 4.06* | 4.21* |
| 4K | camera | BGRX | 3.89* | 2.21* | 2.62* | 2.69* | 2.23* | 2.90 | 3.85* | 3.58* | 4.03* | 3.55* | 3.89* |
| 4K | mixed | BGRA | 8.90 | 4.52 | 4.65* | 4.47* | 4.27* | 4.00 | 6.71 | 6.11* | 7.50 | 6.11* | 6.71* |
| 4K | mixed | BGRX | 5.86 | 3.18 | 3.16* | 3.56* | 2.82* | 2.59* | 4.87* | 4.79 | 5.47 | 4.78* | 4.64* |
| 4K | noise | BGRA | 20.12 | 9.57 | 11.13* | 10.75 | 10.11* | 9.04* | 17.94* | 17.54* | 19.37 | 15.21* | 16.61* |
| 4K | noise | BGRX | 13.34 | 6.73* | 7.77* | 7.25* | 7.11* | 6.13 | 12.87* | 11.15 | 11.47* | 11.04* | 10.88* |
| **Sum** | | | **84.99** | **45.31** | **48.82** | **48.12** | **43.98** | **42.67** | **78.44** | **71.64** | **80.36** | **70.06** | **72.33** |
| **vs first column** | | | 1.00x | 1.88x | 1.74x | 1.77x | 1.93x | 1.99x | 1.08x | 1.19x | 1.06x | 1.21x | 1.18x |

## Decode, frame to the GPU: wall ms per frame

CPU columns are derived: that version's CPU decode plus the upload measured in `latest`.

| Size | Content | Fmt | stock CPU + upload | cpu-opt CPU + upload | hybrid-v1 CPU + upload | hybrid-v2 CPU + upload | gpu-stack CPU + upload | latest CPU + upload | hybrid-v1 hybrid | hybrid-v2 hybrid | gpu-stack hybrid | latest hybrid | latest-cpuent hybrid |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1080p | graphics | BGRA | 2.26 | 1.57* | 1.57* | 1.48* | 1.50* | 1.49* | 1.12* | 0.93* | 0.78* | 0.88* | 0.77 |
| 1080p | graphics | BGRX | 2.25* | 1.45* | 1.39* | 1.30* | 1.38* | 1.35* | 0.90* | 0.72 | 0.71* | 0.75 | 0.68 |
| 1080p | camera | BGRA | 2.20* | 1.71* | 1.58* | 1.50* | 1.50* | 1.44 | 1.05* | 0.78* | 0.79* | 0.91 | 0.72* |
| 1080p | camera | BGRX | 2.13 | 1.48* | 1.49 | 1.40 | 1.37* | 1.35* | 0.86* | 0.74 | 0.74* | 0.83 | 0.70* |
| 1080p | mixed | BGRA | 3.42* | 2.12* | 2.15* | 2.13 | 1.99 | 1.93* | 1.80* | 1.67 | 1.65* | 1.52 | 1.49* |
| 1080p | mixed | BGRX | 2.60 | 1.63* | 1.68* | 1.72* | 1.56* | 1.61 | 1.02* | 0.97 | 1.04* | 1.15 | 1.02* |
| 1080p | noise | BGRA | 6.73* | 3.81* | 3.86* | 3.93 | 3.33* | 3.71 | 4.40 | 4.03* | 4.54* | 4.01* | 3.96* |
| 1080p | noise | BGRX | 4.81* | 2.94* | 3.35 | 2.71* | 2.80* | 2.65* | 2.83* | 2.45* | 2.97* | 2.77* | 2.63 |
| 4K | graphics | BGRA | 6.15* | 4.54* | 4.73* | 4.98* | 4.63* | 4.80* | 2.08 | 1.98 | 2.39* | 1.91 | 2.21 |
| 4K | graphics | BGRX | 5.91* | 4.23* | 4.29* | 4.38 | 4.10* | 4.22* | 1.77 | 1.73* | 2.33* | 1.60* | 1.81* |
| 4K | camera | BGRA | 5.75* | 4.92* | 4.72* | 5.21* | 4.61* | 4.76 | 2.07 | 2.09* | 2.62* | 2.21* | 2.20* |
| 4K | camera | BGRX | 5.80* | 4.13* | 4.54* | 4.61* | 4.15* | 4.82 | 2.12* | 1.92* | 2.16 | 1.90* | 2.26* |
| 4K | mixed | BGRA | 10.74 | 6.36 | 6.50* | 6.31* | 6.11* | 5.84 | 4.62* | 4.09* | 5.15* | 4.33* | 4.34* |
| 4K | mixed | BGRX | 7.74 | 5.06 | 5.04* | 5.44* | 4.70* | 4.47* | 2.81* | 2.88* | 3.38 | 2.94* | 2.84* |
| 4K | noise | BGRA | 22.13* | 11.59* | 13.15* | 12.76* | 12.12* | 11.05* | 14.98* | 14.38* | 17.02 | 12.57* | 13.36* |
| 4K | noise | BGRX | 15.24 | 8.63* | 9.67* | 9.14* | 9.01* | 8.04 | 9.88* | 8.39 | 8.74* | 8.50* | 8.31* |
| **Sum** | | | **105.87** | **66.19** | **69.69** | **69.00** | **64.86** | **63.55** | **54.32** | **49.75** | **57.02** | **48.80** | **49.31** |
| **vs first column** | | | 1.00x | 1.60x | 1.52x | 1.53x | 1.63x | 1.67x | 1.95x | 2.13x | 1.86x | 2.17x | 2.15x |

## Hybrid encode, GPU wait and CPU entropy: ms per frame (frame on the GPU)

| Size | Content | Fmt | hybrid-v1 wait | hybrid-v2 wait | gpu-stack wait | latest wait | latest-cpuent wait | hybrid-v1 entropy | hybrid-v2 entropy | gpu-stack entropy | latest entropy | latest-cpuent entropy |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1080p | graphics | BGRA | 0.73 | 0.69* | 0.64* | 0.64 | 0.61 | 0.46* | 0.36* | 0.10 | 0.10 | 0.24* |
| 1080p | graphics | BGRX | 0.69* | 0.60 | 0.53 | 0.56 | 0.58 | 0.34* | 0.27 | 0.09 | 0.09 | 0.23 |
| 1080p | camera | BGRA | 0.84* | 0.69 | 0.57* | 0.57 | 0.70 | 0.33* | 0.25* | 0.10 | 0.11 | 0.24* |
| 1080p | camera | BGRX | 0.71* | 0.64 | 0.49* | 0.52 | 0.64 | 0.27* | 0.23* | 0.10* | 0.10 | 0.21* |
| 1080p | mixed | BGRA | 0.98 | 0.98 | 0.70* | 0.66 | 0.97 | 1.06* | 0.79* | 0.17 | 0.18 | 0.75* |
| 1080p | mixed | BGRX | 0.74 | 0.71 | 0.55* | 0.54 | 0.73 | 0.43* | 0.42* | 0.12 | 0.13 | 0.40* |
| 1080p | noise | BGRA | 1.22* | 1.08 | 0.96 | 0.91 | 1.10 | 3.92 | 3.05* | 0.31* | 0.29* | 2.95* |
| 1080p | noise | BGRX | 0.88 | 0.87 | 0.78* | 0.71 | 0.88 | 2.54 | 1.77* | 0.30* | 0.30 | 1.84 |
| 4K | graphics | BGRA | 1.49 | 1.44 | 1.43 | 1.36 | 1.50* | 1.00* | 0.85* | 0.24 | 0.22 | 0.92 |
| 4K | graphics | BGRX | 1.41 | 1.29* | 1.41* | 0.98 | 1.39* | 0.89* | 0.67* | 0.23 | 0.21 | 0.73* |
| 4K | camera | BGRA | 2.10 | 1.94 | 1.48* | 1.22 | 2.19* | 0.85* | 0.81* | 0.26 | 0.25* | 0.85* |
| 4K | camera | BGRX | 2.04* | 1.80 | 0.96* | 0.92* | 1.87* | 0.72* | 0.79* | 0.24 | 0.22* | 0.80* |
| 4K | mixed | BGRA | 3.01 | 2.97 | 1.51 | 1.39 | 2.90* | 3.08* | 2.48* | 0.40* | 0.35* | 2.81* |
| 4K | mixed | BGRX | 2.19* | 2.09 | 1.16 | 0.98* | 2.03 | 1.69* | 1.43* | 0.33 | 0.34* | 1.37* |
| 4K | noise | BGRA | 3.71* | 3.55 | 2.56 | 2.42 | 3.67 | 15.80* | 11.63* | 1.09* | 0.78* | 11.14* |
| 4K | noise | BGRX | 2.79* | 2.47 | 1.84* | 1.83 | 2.58 | 10.39* | 7.31* | 0.62* | 0.58* | 7.25* |
| **Sum** | | | **25.55** | **23.85** | **17.56** | **16.21** | **24.35** | **43.80** | **33.11** | **4.70** | **4.25** | **32.74** |

## GPU execution time per frame, ms (timestamp queries)

| Size | Content | Fmt | gpu-stack DCT | latest DCT | latest-cpuent DCT | gpu-stack entropy | latest entropy | latest-cpuent entropy | gpu-stack IDCT | latest IDCT | latest-cpuent IDCT |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1080p | graphics | BGRA | 0.17 | 0.17 | 0.27 | 0.10 | 0.10 | - | 0.12 | 0.12 | 0.12 |
| 1080p | graphics | BGRX | 0.11 | 0.11 | 0.23 | 0.08 | 0.08 | - | 0.08 | 0.08 | 0.08 |
| 1080p | camera | BGRA | 0.17 | 0.17 | 0.34 | 0.03 | 0.03 | - | 0.11 | 0.11 | 0.11 |
| 1080p | camera | BGRX | 0.11 | 0.11 | 0.29 | 0.03 | 0.03 | - | 0.07 | 0.08 | 0.07 |
| 1080p | mixed | BGRA | 0.17 | 0.17 | 0.58 | 0.10 | 0.11 | - | 0.18 | 0.18 | 0.18 |
| 1080p | mixed | BGRX | 0.11 | 0.11 | 0.35 | 0.05 | 0.05 | - | 0.10 | 0.10 | 0.10 |
| 1080p | noise | BGRA | 0.18 | 0.18 | 0.69 | 0.32 | 0.33 | - | 0.67 | 0.67 | 0.67 |
| 1080p | noise | BGRX | 0.13 | 0.13 | 0.48 | 0.20 | 0.20 | - | 0.42 | 0.42 | 0.42 |
| 4K | graphics | BGRA | 0.66 | 0.66 | 0.94 | 0.22 | 0.23 | - | 0.45 | 0.45 | 0.45 |
| 4K | graphics | BGRX | 0.39 | 0.39 | 0.81 | 0.19 | 0.19 | - | 0.32 | 0.32 | 0.32 |
| 4K | camera | BGRA | 0.65 | 0.65 | 1.39* | 0.05 | 0.05 | - | 0.41 | 0.41 | 0.41 |
| 4K | camera | BGRX | 0.39 | 0.39 | 1.23* | 0.04 | 0.05 | - | 0.28 | 0.28 | 0.28 |
| 4K | mixed | BGRA | 0.67 | 0.67 | 2.24* | 0.25 | 0.25 | - | 0.68 | 0.68 | 0.68 |
| 4K | mixed | BGRX | 0.40 | 0.40 | 1.43 | 0.11 | 0.11 | - | 0.36 | 0.36 | 0.36 |
| 4K | noise | BGRA | 0.69 | 0.69 | 2.96 | 1.11* | 1.05 | - | 2.86 | 2.90 | 2.92 |
| 4K | noise | BGRX | 0.48 | 0.48 | 1.94 | 0.61 | 0.62 | - | 1.64 | 1.65 | 1.64 |
| **Sum** | | | **5.46** | **5.46** | **16.17** | **3.49** | **3.47** | - | **8.75** | **8.79** | **8.81** |

## Calibration

The CPU bench against the CPU columns of the e2e bench built from the same commit (sum over all cases; 1.00 means the two harnesses measure the same thing):

| Variant | Encode ratio | Decode ratio |
|---|---:|---:|
| hybrid-v1 | 1.17 | 1.12 |
| hybrid-v2 | 1.07 | 1.06 |
| gpu-stack | 0.85 | 0.82 |
| latest | 0.97 | 0.95 |
| latest-cpuent | 0.97 | 0.95 |

## Runs

| Pass | Variant | Bench | GPU util, temp before | Start | Seconds | Exit |
|---|---|---|---|---|---:|---:|
| 1 | stock | cpu | 73 %, 75 | 22:47:56 | 40 | 0 |
| 1 | cpu-opt | cpu | 37 %, 75 | 22:48:36 | 22 | 0 |
| 1 | hybrid-v1 | cpu | 53 %, 76 | 22:48:58 | 23 | 0 |
| 1 | hybrid-v1 | e2e | 40 %, 75 | 22:49:21 | 118 | 0 |
| 1 | hybrid-v2 | cpu | 56 %, 77 | 22:51:18 | 29 | 0 |
| 1 | hybrid-v2 | e2e | 31 %, 75 | 22:51:47 | 117 | 0 |
| 1 | gpu-stack | cpu | 55 %, 77 | 22:53:45 | 19 | 0 |
| 1 | gpu-stack | e2e | 38 %, 75 | 22:54:04 | 127 | 0 |
| 1 | latest | cpu | 40 %, 76 | 22:56:11 | 22 | 0 |
| 1 | latest | e2e | 38 %, 75 | 22:56:33 | 93 | 0 |
| 1 | latest-cpuent | e2e | 43 %, 77 | 22:58:06 | 111 | 0 |
| 2 | latest-cpuent | cpu | 43 %, 76 | 22:59:57 | 23 | 0 |
| 2 | latest-cpuent | e2e | 37 %, 74 | 23:00:21 | 137 | 0 |
| 2 | latest | e2e | 38 %, 75 | 23:02:38 | 132 | 0 |
| 2 | gpu-stack | cpu | 56 %, 76 | 23:04:51 | 26 | 0 |
| 2 | gpu-stack | e2e | 42 %, 75 | 23:05:17 | 163 | 0 |
| 2 | hybrid-v2 | cpu | 39 %, 76 | 23:08:00 | 24 | 0 |
| 2 | hybrid-v2 | e2e | 38 %, 72 | 23:08:24 | 143 | 0 |
| 2 | hybrid-v1 | cpu | 41 %, 75 | 23:10:47 | 32 | 0 |
| 2 | hybrid-v1 | e2e | 40 %, 71 | 23:11:20 | 181 | 0 |
| 2 | cpu-opt | cpu | 46 %, 74 | 23:14:21 | 36 | 0 |
| 2 | stock | cpu | 38 %, 74 | 23:14:58 | 38 | 0 |

Raw output of every run is in `raw/`.
