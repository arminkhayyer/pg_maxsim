# Contributing to `pg_maxsim`

Contributions, bug reports, benchmarks, and new SIMD kernels are very welcome!

## Local Development Setup

### Prerequisites
- PostgreSQL 14–17 with server development headers (`postgresql-server-dev-17` on Debian/Ubuntu, or Homebrew `postgresql@17` on macOS)
- `pgvector` installed (for integration tests and benchmarks)
- `gcc` or `clang` and `make`
- Python 3.10+ with `psycopg[binary]` and `numpy` (for integration tests)

### Build & Test

```bash
# Build and install the extension
make -j
sudo make install

# Run SQL regression tests
psql -d your_test_db -v ON_ERROR_STOP=1 -f tests/sql/pg_maxsim.sql

# Run Python numerical parity + pgvector HNSW integration tests
PG_DSN="dbname=your_test_db" python3 tests/test_pg_maxsim.py

# Run benchmark vs pgvector PL/pgSQL UNNEST
PG_DSN="dbname=your_test_db" python3 benchmarks/bench_vs_pgvector.py
```

## Coding Guidelines

- **PostgreSQL C portability:** Keep C code strictly warning-free under PostgreSQL's default PGXS warning flags (`-Wall -Wmissing-prototypes -Wdeclaration-after-statement -Werror=vla`). In particular, declare variables at the top of each block (ISO C90 style) so builds stay clean across older toolchains.
- **SIMD parity:** Any SIMD optimization (`AVX2`, `AVX-512`, `ARM NEON`) must keep a portable scalar fallback and match the NumPy reference in `tests/test_pg_maxsim.py` within `< 1e-4` with 100% exact `argmax` centroid indices.
- **Keep dependencies zero:** The C extension must link only against PostgreSQL core headers and standard C/math libraries.

## Submitting Pull Requests

1. Fork the repository and create a feature branch from `main`.
2. Add or update tests in `tests/sql/pg_maxsim.sql` and/or `tests/test_pg_maxsim.py`.
3. Verify both portable (`make OPTFLAGS="-O3"`) and SIMD builds compile with zero warnings.
4. Open a pull request describing the change and any benchmark impact.
