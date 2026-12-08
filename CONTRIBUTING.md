# Contributing to `pg_maxsim`

Contributions, bug reports, benchmarks, and new SIMD kernels are very welcome!

## Local Development Setup

### Prerequisites
- PostgreSQL 15–19 with server development headers (`postgresql-server-dev-17` on Debian/Ubuntu, or Homebrew `postgresql@17` on macOS)
- `pgvector` 0.8+ (for the integration tests and benchmarks)
- `gcc` or `clang` and `make`
- Python 3.10+ with `psycopg` 3 and `numpy` (for the integration tests)

### Build & Test

```bash
# Build (warnings are errors in CI) and install
make COPT=-Werror -j
sudo make install

# Regression tests (pg_regress) against the running server
make installcheck

# Upgrade test from 0.1.0 (needs the released 0.1.0 install script in the extension directory)
git show v0.1.0:sql/pg_maxsim--0.1.0.sql | sudo tee "$(pg_config --sharedir)/extension/pg_maxsim--0.1.0.sql" >/dev/null
bash tests/upgrade_test.sh

# NumPy parity, pgvector HNSW, and round-trip tests (creates and drops a scratch database; needs CREATEDB)
PG_DSN="dbname=postgres" python3 tests/test_pg_maxsim.py

# Benchmark vs pgvector PL/pgSQL UNNEST (creates tables in the target database)
PG_DSN="dbname=your_bench_db" python3 benchmarks/bench_vs_pgvector.py
```

Connection settings come from `PG_DSN` or the standard libpq variables (`PGHOST`, `PGPORT`, `PGUSER`). If the
regression output changes intentionally, review `regression.diffs` and copy `results/pg_maxsim.out` over
`tests/expected/pg_maxsim.out`.

## Coding Guidelines

- **PostgreSQL C portability:** Keep C code warning-free under PostgreSQL's PGXS flags (`-Wall -Wmissing-prototypes -Wdeclaration-after-statement -Werror=vla`) with both gcc and clang.
- **SIMD kernels:** x86-64 kernels use function-level `__attribute__((target(...)))` and are selected at runtime in `pg_maxsim_init_kernels()`; never add global `-m` ISA flags. Every SIMD kernel needs a portable fallback (build it with `make OPTFLAGS="-O3 -DPG_MAXSIM_NO_SIMD"`) and must match the NumPy reference in `tests/test_pg_maxsim.py` within `1e-4`, with `argmax` centroids at the true maximum.
- **SQL API changes:** Once a version is released, its install script is frozen. Changes go into a new `sql/pg_maxsim--<new>.sql` plus an upgrade script `sql/pg_maxsim--<old>--<new>.sql`, and `tests/upgrade_test.sh` must show the upgraded catalog is identical to a fresh install. If a C function's SQL signature changes, add a new C symbol and keep the old one working, because databases that have not run `ALTER EXTENSION ... UPDATE` keep calling it with the old calling convention.
- **Keep dependencies zero:** The C extension must link only against PostgreSQL core headers and standard C/math libraries.

## Submitting Pull Requests

1. Fork the repository and create a feature branch from `main`.
2. Add or update tests in `tests/sql/pg_maxsim.sql` (with `tests/expected/pg_maxsim.out`) and/or `tests/test_pg_maxsim.py`.
3. Verify the default and portable (`-DPG_MAXSIM_NO_SIMD`) builds compile with zero warnings and pass the tests.
4. Add an entry to `CHANGELOG.md` and open a pull request describing the change and any benchmark impact.
