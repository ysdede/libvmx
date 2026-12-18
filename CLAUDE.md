# libvmx

Fork of openmediatransport/libvmx. Open PRs only on ysdede/libvmx and leave merging to the owner; never push, open PRs or issues upstream.

Every encoded byte and decoded pixel stays identical to master for all formats, profiles, sizes, interlace modes and thread counts, because OMT receivers already in use decode these streams. The 16-bit IDCT rounding fix from #10 is the one approved difference, and it is on master now.

Done means `bash scripts/check.sh` passes; paste its summary and an A/B table (alternating binaries, 5+ rounds, medians) into the PR.

The golden hashes in `tests/golden.cpp` decide what is bit-exact. If one looks wrong, stop and say so instead of changing it.

The default build must not require AVX-512 or BMI2 at compile time, and ARM64 must keep building and passing, because the codec also ships in Android and Linux apps.

GPU timings from cloud machines are not measurements: their Vulkan device is a software renderer.

Experiment history and dropped ideas: `docs/optimization-log.md`.
