# Changelog

## 0.2.0 (2026-12-08)

### Upgrading from 0.1.0

Install the new version, reconnect (existing backends keep the previously loaded library), then run
`ALTER EXTENSION pg_maxsim UPDATE;` in each database. The on-disk `multivec` format is unchanged, so no data
needs rewriting. Until a database is updated, its functions keep their 0.1.0 signatures and defaults; the exact
text format, input validation, and new kernels apply as soon as the new library is loaded. Text exports made
while 0.1.0 was installed (`pg_dump`, `COPY`) contain rounded floats, so export again after installing 0.2.0 if
you need exact copies.
The update recreates the four functions whose signatures changed (`maxsim_score`, both `maxsim_localize`
overloads, `multivec_from_int8`): drop views or expression indexes that call them before updating and recreate
them afterwards. MUVERA FDEs can differ from 0.1.0's in the last bits (and, very rarely, in a bucket
assignment), so re-encode stored document FDEs if you need them bit-identical to query FDEs.

### Breaking changes

- `maxsim_localize` now uses the same defaults as `maxsim_score` (classic MaxSim: `noise_theta => 0`,
  `noise_beta => 0`, `length_norm => false`). In 0.1.0 it defaulted to the OmniEVIE settings, so the two
  functions returned different scores for the same arguments. Pass `0.38, 2.5, true` explicitly for OmniEVIE.
- `noise_theta`, `noise_beta`, and `multivec_from_int8(..., scale)` are `float8`. Drivers bind floating-point
  parameters as `float8`, which previously failed with "function ... does not exist".
- `multivec` text output is exact: int8 codes plus scale, e.g. `[[127,0,-5],[3,90,-64]]/127`. Input accepts this
  form and float literals as before. The 0.1.0 output (floats rounded to 4 decimals) was lossy: `pg_dump` and
  restore, text `COPY`, and logical replication changed stored vectors (254 of 300 sparse test documents) and
  dropped a custom `scale`.
- PostgreSQL 15 or later is required (tested on 15–19).

### Fixed

- The default build no longer hard-codes `-mavx2 -mfma -mpopcnt`, which crashed the server with `SIGILL` on
  CPUs without AVX2 (and made packaged builds unsafe). SIMD kernels are now selected at runtime; the Docker
  image, previously built with portable flags and therefore scalar, now uses AVX2 when available.
- Input validation: 2-D arrays whose inner length differs from `dim` are rejected instead of being silently
  reshaped; NaN, infinite, or out-of-range noise parameters and scales are rejected; stored-value header checks
  also cover stride, flags, and scale. Subnormal float literals are accepted.
- The integration tests ran `DROP EXTENSION vector CASCADE` on the target database; they now use a throwaway
  database.
- `LICENSE` now contains the complete, unmodified Apache License 2.0 (0.1.0 shipped an abridged copy); added
  `NOTICE`.
- The release workflow checks that the tag matches the extension version.

### Performance

Measured against 0.1.0 on the same data (500 documents, K=128, PostgreSQL 17, Xeon with AVX2, server-side
execution time):

- `maxsim_score` / `maxsim_localize`: 1.5–1.9× faster (register-blocked AVX2/NEON kernels that widen each tile
  of document codes once, and the normalized query is prepared once per statement instead of per row).
- `maxsim_hamming` / `<~>`: 1.2–1.4× faster; only the header and sign bitmaps of TOASTed documents are read.
- `maxsim_int8` / `<#>`: up to 1.1× faster.
- `multivec_k` / `multivec_dim` / `multivec_bytes`: 1.6–2.0× faster; only the 16-byte header is read.
- Text `COPY` / `pg_dump` of `multivec` columns: about 30× faster, with 2.6× smaller output.
- Function costs are set so PostgreSQL evaluates select-list `maxsim_localize()` calls only for rows that
  survive `ORDER BY ... LIMIT`.

### Added

- `pg_maxsim_simd()` reports the kernel set selected for the server's CPU: `avx2`, `popcnt`, `neon`, or `scalar`.
- MUVERA FDEs no longer depend on which SIMD kernels are in use (SimHash projections use exact arithmetic).
- `make installcheck` regression suite with expected output, and `tests/upgrade_test.sh`.
- CI on PostgreSQL 15–19, x86-64 and ARM64, dispatched and portable kernels, with warnings as errors, the
  upgrade test, NumPy parity tests, and a Docker smoke test.
- The Python query builders validate table and column identifiers.

## 0.1.0 (2026-12-08)

Initial release.
