# Review guide

Failure here means a decoded pixel or encoded byte differs from master, or a data race between slices. Either is always Important.

A speed claim needs an A/B table from alternating binaries; a claim without one is Important.

Every finding names a file and line. Check new SIMD paths for over-reads at the end of a row or plane and for a scalar or SSE fallback.

Skip generated files and `docs/optimization-log.md` wording.

Style is a Nit, five at most.
