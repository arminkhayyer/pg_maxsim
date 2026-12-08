# Security Policy

## Supported versions

Security fixes are made in the latest release.

## Reporting a vulnerability

Please do not open a public issue for security problems. Report them privately through GitHub's
[private vulnerability reporting](https://github.com/arminkhayyer/pg_maxsim/security/advisories/new),
including the PostgreSQL and `pg_maxsim` versions, the CPU architecture, and steps to reproduce.

`pg_maxsim` runs inside the PostgreSQL server process, so memory-safety bugs (for example, crafted
`multivec` input, binary `COPY` data, or corrupted stored values that lead to out-of-bounds reads) are in
scope.
