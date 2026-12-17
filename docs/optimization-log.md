# libvmx optimization log

All numbers are bit-exact-preserving changes unless noted. A/B protocol: 1920x1080 (unless stated), alternating baseline/candidate binaries pinned with `taskset`, 7 repetitions, medians reported. Stream/pixel hashes are checked in every cell. Hosts are referred to by CPU model only.

Bit-exactness gates for every change: `vmx_checkasm` (1847 differential kernel tests, multiple seeds), `vmx_golden` (frozen stream/decoded/preview hashes, 1/2/4 threads, forced 128-bit path, preview-only), `vmx_api` (all formats, interlaced, BT601, odd sizes, threads > slices, exact strides, 720x486 multi-frame), `vmx_fuzz_load`, header tests, ASan+UBSan build (`-DVMX_TEST_SANITIZE=ON`), and ThreadSanitizer (`-fsanitize=thread`, run with `setarch -R`).

The 16-bit IDCT rounding fix (#10) is the only approved difference from the old encoder output; 16-bit comparisons use that reference.

## Kept

| Change | Files | Result (vs previous commit) | Commit |
| --- | --- | --- | --- |
| dav2d-style test suite (checkasm differential, golden hashes, API/fuzz, bench harness) | `tests/` | catches the 720x486 UYVY/YUY2 multi-thread race 10/10 on 1792bd8; enables every later gate | #10 branch |
| Bit-exact fixes: 16-bit AVX2 IDCT row rounding, odd-width row-tail write/race, BGRX skips alpha | `src/` | no speed claim; 720x486 deterministic at all thread counts | #10 branch |
| AVX2 colour/format conversions (UYVY/YUY2/NV12/P216 <-> planar, BGRX), 128-bit buffer reuse, preview task pool, worker cap | `src/` | first integrated head vs 1792bd8: geomean x1.049 (Ryzen 9 9950X3D) / x1.055 (i9-13900KS); T=8 BGRA x1.19 / x1.18, BGRX x1.17 / x1.22 | #10 branch |
| `-falign-functions=64 -falign-loops=32` | `tests/CMakeLists.txt`, build scripts | ~+1.3% geomean | #10 branch |
| Two-symbol Exp-Golomb AC decode (4096-entry `GolombLookup2`, generator `tools/gen_golomb_lut2.cpp`) | `src/vmxcodec_avx2.cpp`, `tools/` | geomean x1.062 (i9-13900KS) / x1.076 (Ryzen 9950X3D); decode T=1 x1.29-1.38, T=8 x1.05-1.13; P216 unchanged | 02809a3 |
| AVX2 feature cache as C++11 magic static (TSan-found data race) | `src/vmxcodec_x86.cpp` | race clean under TSan (7/7); no measurable speed change expected | 37af92f |
| Inline FDCT kernels into encode plane loops (keep exported wrappers for tests) | `src/vmxcodec_avx2.cpp` | encode +1.7-11.6% (i9-13900KS) / +1.5-4.1% (Ryzen 9950X3D); total geomean x1.011 / x1.025 (T=1 cells +1.0-8.5% / +1.0-2.6%, P216 T=1 decode-noise cell 0.994) | 16f8ed0 |
| Pair/single decode scratch cleared in the tail loop instead of per-call memsets | `src/vmxcodec_avx2.cpp` | callgrind memset 9.0% -> 5.6% Ir; i9-13900KS geomean x1.010 (decode T=8 x1.00-1.048); 9950X3D neutral within noise | eadad9d |
| Flat 8x8 block-pair FDCT shortcut (#13, 8-bit) | `src/vmxcodec_avx2.cpp` | encode (i9-13900KS / Ryzen 9950X3D): flat x2.85/x2.77, solid tiles x2.83/x2.74, gradient x1.25/x1.17, testsrc2 x2.22/x2.16, noise x1.08/x1.04; per-pixel-noise bench content total x0.994 on both (probe ~1.4% when nothing is flat) | 11715f2 |
| 16-bit lockstep pair decode (#12) + 16-bit single-slice scratch/two-symbol path + tail clearing | `src/vmxcodec.cpp`, `src/vmxcodec_avx2.cpp/x86/arm` | P216/PA16 decode x1.02-1.12, total x1.00-1.06 over both hosts; 8-bit formats unchanged; pair path only reached at T>1 since T=1 schedules one slice per call, hence the single-slice rewrite | 411d246 |
| Flat-block FDCT shortcut for 16-bit encode (P216/PA16) | `src/vmxcodec_avx2.cpp` | encode (i9-13900KS): flat x2.405, tiles x2.400, gradient x0.981, noise x0.995; textured bench total x0.999 on both hosts | f80af0e |
| Flat-block tiles AVX2==128 API regression case (BGRA/P216/PA16) | `tests/api_test.cpp` | guards both flat shortcuts against the 128-bit encoder | 22fda11 |
| Vectorized compact-block entropy encode/decode (#33) | `src/vmxcodec_avx2.cpp`, `src/vmxcodec.cpp` | 4K noise hybrid CPU entropy: RTX 5090 6.96 -> 4.88 ms (encode), 5.15 -> 3.71 ms (decode); RTX A6000 11.66 -> 9.15 ms | #33 |
| GPU Exp-Golomb entropy encode shader + Hillis-Steele parallel scans + GPU timestamps (#36, #37, #38) | `vulkan/shaders/vmx_entropy_encode.comp`, `vulkan/vmx_vulkan.cpp` | 16-case GPU-resident encode sum vs full CPU+readback: 4.2x (RTX 5090), 2.3x (RTX A6000); entropy shader -7% to -30% from parallel scans; 12–17x lower CPU time; 34/34 bit-exact incl. 4096/7680px 34-bit zero-run | b2ebc1f / 0664933 |
| Multi-slot async pipelined encode ring (`VMX_VulkanEncodeRing`) + zero-copy `MapHostInput` + benchmark | `vulkan/vmx_vulkan.{h,cpp}`, `tests/vulkan_pipeline_bench.cpp` | RTX 5090 (pre-timing bit-exact verify): RAM Pipe d=3 1.51–1.98x over sync d=1; GPU Pipe d=3 0.18–0.98 ms at 4K; 8x 4K concurrent 1,696–4,087 FPS at 0.3–0.5 CPU cores (60–97x less CPU than 32T host); 41/41 + 22/22 bit-exact | 81a87b5 |

## Dropped (measured, do not repeat without a new angle)

| Idea | Result | Why dropped |
| --- | --- | --- |
| 16-bit lockstep decode + 16-bit accumulator AC writer (first attempt, single-symbol step) | geomean x0.988 (9950X3D) / x1.004 (i9-13900KS); PA16 T=1 -4% | neutral/slower before the two-symbol LUT; superseded by 411d246 |
| AVX-512 colour/format conversion kernels | colour-only x1.001; P216/PA16 format kernels up to x0.948 | no consistent gain on AVX-512 host |
| Transparent huge pages + 2 MiB plane alignment | x0.999-1.002 | no gain |
| Packed 32-bit Golomb LUT load | neutral within +/-1-2% | noise |
| `-O2` instead of `-O3` | -6% | slower |
| `-funroll-loops` | x0.983 on 9950X3D | slower |
| Three-symbol Golomb LUT (584 of 4096 entries fit a third symbol in the 12-bit peek) | decode x0.71-0.80 (8-bit formats), hashes equal | extra count==3 branch and third write per lookup cost far more than the saved lookups |
| Separate dedicated Vulkan DMA transfer queue (`Pipe2Q d=3`) vs single-queue ring (`Pipe1Q d=3`) | identical ms/frame on RTX 5090 & RTX A6000 | GPU compute (0.25–0.98 ms) is already shorter than 33 MiB PCIe upload (~1.4–1.6 ms), so single-queue ring achieves full overlap and works with single-queue external contexts |

## Verification matrix

Ran a 960-cell matrix (6 sizes x 8 formats x quality {50,90} x interlaced {0,1} x threads {1,2,3,4,7}) on a native 24-thread host, comparing three builds: master 1792bd8, the initial #10 commit a8624a0, and the current branch. Sizes: 322x177, 720x486, 720x576, 1280x720, 1920x1080, 3840x2160. Formats: BGRA, BGRX, UYVY, YUY2, NV12, YV12, P216, PA16. Each cell hashes stream, decoded output and preview for a 2-frame textured sequence and a 1-frame solid 8x8 tile sequence (flat shortcut path). All 960 cells succeeded on all three builds.

- **Current branch vs a8624a0 (initial #10 commit): all 960 cells identical** (stream, output, preview). This is the bit-exactness gate for every optimization commit after a8624a0.
- **Current branch vs master 1792bd8 (8-bit): 162 of 720 cells differ**, all explained by #10 fixes already in a8624a0:
  - 322x177 BGRA/BGRX/UYVY/YUY2 and 720x486/720x576 UYVY/YUY2: master has the odd-width row-tail write / conversion race; master itself is not thread-invariant there (32 non-invariant groups), current branch is thread-invariant on every cell (0 groups).
  - 1920x1080 BGRX interlaced: output only, stream identical; the unused X byte is 255 in current (#10 BGRX fix) vs master's stale alpha-plane byte.
- **Current branch vs master (16-bit): 120 of 240 cells differ** in decoded output from the approved 16-bit IDCT rounding fix; streams are identical except 1920x1080 interlaced, where the pre-existing partial-slice encoder history leak below propagates the decoded difference into the next frame's stream.

### Bug found while running the matrix (pre-existing in master, still present)

Partial-height frames can encode the same input frame differently depending on whether a decode happened before (because the last slice has PixelSize.height < 16):
- Repro `leak2 1920 1080 1` (P216, q50): encode -> hash `2a16f0ac2cbecf1f`, load+decode, encode same input again -> hash `93a9e2cc9de3ff8e`. Master shows the same difference (`cc2ef61ba2f78528` after its decode).
- Also differs: 64x486 BGRA progressive and interlaced, 64x1080 P216 interlaced, 320x486 P216 interlaced, 64x1080 BGRA interlaced. Identical: 64x576 interlaced (multiple of 16), 64x1080 BGRA progressive (decode of the initial flat padding happens to round-trip), 1280x720 P216 interlaced.
- Cause: `VMX_EncodePlaneInternal256` / `_16` loop over `height = VMX_SLICE_HEIGHT` (16 rows), while the input conversion is called with `s->PixelSize` (for the last slice height < 16), so rows below the valid image area keep plane contents left by the previous decode (or the initial fill on a fresh instance). The bitstream is still deterministic for a fixed call sequence, so golden hashes pass, but it depends on decoder history instead of only the current input. Fixing it would change encoder output for partial-height frames vs master/golden and needs explicit approval.

## Notes / known limitations

- ARM NEON kernels are untouched; ARM cross-compile (`aarch64-linux-gnu-g++ -c`) is checked for touched files. No ARM runtime available.
- Flat-block probes cost ~1-2% encode on content with no flat blocks (per-pixel synthetic noise) and give 1.2-2.9x encode on flat/tiled/gradient/screen-like content; real clips (testsrc2) measured x2.22 on 8-bit.
- The flat-block tables are built once per worker thread by running the production FDCT kernels, so they are bit-exact by construction; 8x8 solid-block frames cycling all 256 (8-bit) / 1024 (16-bit) values with differing neighbours and low-bit variants match the non-shortcut build byte for byte.
- TSan on WSL2 kernels fails with "unexpected memory mapping" unless run under `setarch $(uname -m) -R` (or on a native kernel).
- Header notes: `VMX_PAIR_AC_STEP2` handles up to 2 symbols (the 3-symbol prototype was reverted); the table's `count` is 0/1/2.
