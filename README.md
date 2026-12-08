# `pg_maxsim`

[![CI](https://github.com/arminkhayyer/pg_maxsim/actions/workflows/ci.yml/badge.svg)](https://github.com/arminkhayyer/pg_maxsim/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![PostgreSQL 14–17](https://img.shields.io/badge/PostgreSQL-14%E2%80%9317-336791.svg)](https://www.postgresql.org/)

**SIMD-accelerated multi-vector late-interaction (MaxSim), 1-bit Hamming filtering, weighted spherical noise-floor scoring, free `argmax` evidence localization, and MUVERA FDE encoding for PostgreSQL.**

Designed as a lightweight, pure-C companion extension to [`pgvector`](https://github.com/pgvector/pgvector) so you keep `pgvector`’s battle-tested HNSW/IVFFlat indexes for Stage-1 recall while getting first-class support for **OmniEVIE-4B**, **ColBERTv2**, **Jina-ColBERT-v2**, **ColPali**, and **ColQwen**.

---

## How `pg_maxsim` Differs from `pgvector`

**`pg_maxsim` is a companion to `pgvector`, not a replacement.**

`pgvector` excels at **single-vector** ANN indexing (HNSW / IVFFlat) over one embedding per row. Modern late-interaction models — **ColBERTv2**, **Jina-ColBERT-v2**, **ColPali**, **ColQwen**, and **OmniEVIE-4B** — emit a **matrix of vectors per document** (e.g., `128 × 64` or `128 × 128`) and score queries with **MaxSim**:

$$\operatorname{MaxSim}(Q, D) = \sum_{i=1}^{L_q} w_i \cdot s\!\left(\max_{1 \le j \le K} \langle q_i, v_j \rangle\right)$$

Because `pgvector` intentionally keeps its scope focused on single vectors (`pgvector/pgvector#640`, `#970`), users trying to run late interaction in plain `pgvector` hit two painful workarounds:
- **Option A (`vector(d)[]` + PL/pgSQL `UNNEST`):** Stores an array of vectors in one column and runs a SQL `CROSS JOIN` + `GROUP BY` per row. Every sub-vector carries its own Postgres varlena header plus 4 bytes/float (**~35.5 KB/doc** for `128 × 64`), and scoring just 500 documents takes **~176 ms** of SQL executor overhead.
- **Option B (Flattened child table):** Splits each document into 128–1,024 separate rows and runs `L_q` separate HNSW queries + `UNION`. That multiplies row count ~100×, breaks relational simplicity, and blows past RAM limits quickly.

`pg_maxsim` takes a third path: **reuse `pgvector`'s HNSW index for coarse Stage-1 recall**, and execute **Stages 2 & 3 inside a compact, SIMD-accelerated C type (`multivec`)**.

| Dimension | `pgvector` (`vector` / `vector[]`) | `pg_maxsim` (`multivec`) + `pgvector` |
|---|---|---|
| **Data model** | 1 vector per row (`[D]`), or unindexed `vector(D)[]` array | 1 packed multi-vector matrix per row (`[K, D]`, up to `4096 × 4096`) |
| **On-disk / TOAST storage (`K=128, D=64`)** | `~35,488 B/doc` (`vector(64)[]` float32 + per-element headers) | **`~10,715 B/doc` (`3.3×` smaller)** — fixed-scale `int8` + 1-bit sign bitmap in one blob |
| **Multi-vector scoring engine** | PL/pgSQL `UNNEST` cross-join (`176 ms` / 500 docs) | Zero-overhead C with **4-way AVX2 FMA / NEON / hardware `POPCNT`** (`4–17 ms` / 500 docs) |
| **Index architecture** | Custom HNSW & IVFFlat access methods for single vectors | **Zero custom index AM to maintain** — plugs directly into `pgvector` HNSW via `multivec_mean()` or `muvera_encode_doc()` |
| **1-bit Hamming pre-filter** | Separate `bit(D)[]` column + manual SQL loop | **Built into every `multivec`** (`<~>` operator; **42.7× faster** than PL/pgSQL `UNNEST`) |
| **Saliency weights & noise floor** | Not supported | Native per-token weights (`QueryGate`) + spherical noise floor `r + β·ReLU(r − θ)` + length normalization |
| **Evidence localization (`argmax`)** | Not supported (scalar score only) | **`maxsim_localize()`** returns winning centroid IDs, token similarities, and heat per query token |

---

## How It Works Under the Hood

### 1. Single-Allocation Packed Binary Layout (`STORAGE = external`)

Unlike PostgreSQL's `vector(D)[]` — which stores an array header, null bitmap, and an individual 8-byte varlena header for every single sub-vector — `multivec` packs **everything into one contiguous byte allocation**:

```text
+----------------------- 16-Byte Header -----------------------+
| vl_len_ (4B) | k (2B) | dim (2B) | ver(1B) | flags(1B)       |
| stride_u64 = ceil(dim/64) (2B)   | scale = 127.0f (4B)       |
+----------------- View 1: 1-Bit Sign Bitmaps -----------------+
| uint64 bits[k * stride_u64]     (8 bytes per 64d centroid)   |
|   -> bit j is 1 iff code[j] > 0  (pre-packed at insert time) |
+---------------- View 2: Fixed-Scale int8 Codes --------------+
| int8 codes[k * dim]             (64 bytes per 64d centroid)  |
|   -> clip(round(unit_vec * 127), -127, 127)                  |
+--------------------------------------------------------------+
Total payload for K=128, D=64: 16 + 1,024 + 8,192 = 9,232 bytes
```

- **Why `STORAGE = external`?** Quantized `int8` embeddings and sign bitmaps are high-entropy and incompressible. Setting `STORAGE = external` tells PostgreSQL TOAST to store the blob out-of-line **without wasting CPU on LZ4/pglz compression and decompression** on every row read.
- **Why fixed global scale (`1/127`)?** Unit-normalized vectors have every coordinate in `[-1, 1]`. Quantizing with a single global scale `1/127` needs **zero bytes** of per-vector scale metadata, introduces `< 0.004` max per-coordinate error, and enables pure integer arithmetic and append-only inserts.

### 2. SIMD & Hardware `POPCNT` Execution Kernels (`src/simd_kernels.c`)

When PostgreSQL runs a `pgvector` PL/pgSQL `UNNEST` MaxSim query on 500 docs (`K=128, L_q=20`), it materializes `500 × 20 × 128 = 1.28 million` virtual tuples through the SQL executor and runs `500` hash aggregations. `pg_maxsim` collapses each document's entire scoring into **one tight C loop** with zero allocations:

- **Stage 2 — 1-Bit Hamming (`maxsim_hamming` / `<~>`):**
  For `d ≤ 64`, an entire centroid's 64 sign bits fit in **one `uint64` CPU register**. Comparing a query token against a document centroid is literally **1 `XOR` + 1 hardware `POPCNT`** (`__builtin_popcountll`), 4-way unrolled across document centroids (`4.13 ms` for 500 docs — **42.7× faster** than PL/pgSQL `UNNEST`). For `64 < d ≤ 128` (ColBERT/ColPali), a dedicated 2-word fast path uses 2 `XOR` + 2 `POPCNT`.
- **Stage 3 — 4-Way AVX2 FMA Register Tiling (`maxsim_score` / `maxsim_localize`):**
  Instead of computing one dot product at a time (which stalls on FMA latency and reloads the query vector 128 times), `dot4_f32_i8_avx2()` and `dot4_i8_i8_avx2()` load each query chunk into an AVX2 `YMM` register **once** and accumulate **4 document centroids simultaneously** across 4 independent accumulator registers (`a0..a3`), then horizontally fold all 4 sums in one batched shuffle. This cuts L1 cache load traffic **4×** and keeps modern superscalar FMA pipes saturated. ARM64 builds automatically use NEON (`vmlaq_f32` / `vpadalq_s16`), and other CPUs fall back cleanly to portable C.

### 3. Three-Stage Retrieval Funnel + Free `argmax` Localization

```text
  All Docs (N_db)
       │
       ▼  Stage 1: pgvector HNSW (+ native SQL WHERE filters)
       │           on `mean_vec` (64d) OR `muvera_encode_doc(mvec)` (1024d)
  N1 candidates (e.g. 2,000–5,000)
       │
       ▼  Stage 2: pg_maxsim 1-bit Hamming (<~>)
       │           1 XOR + POPCNT per centroid (42.7x faster than UNNEST)
  N2 candidates (e.g. 200–1,000)
       │
       ▼  Stage 3: pg_maxsim maxsim_localize()
       │           4-way AVX2 f32×int8 MaxSim
       │           + per-token weights w_i (e.g. QueryGate)
       │           + spherical noise floor: r_i + beta * ReLU(r_i - theta)
       │           + length normalization (/ sum(w_i))
  Top-K hits + (score, matched_centroids[], token_sims[], token_contribs[])
```

Because Stage 3 already tracks the winning centroid index `best_idx = argmax_j <q_i, d_j>` to compute the maximum similarity, **`maxsim_localize()` returns exact per-token localization at virtually zero extra cost**. Map `matched_centroids` back to your paragraph IDs, product attribute fields, document bounding boxes, or video timestamps to show the user (or an LLM) the exact evidence that drove the match.

### 4. Stateless Asymmetric MUVERA FDE (`src/muvera.c`)

When documents are long and multi-topic, averaging all centroids into one `mean_vec` can lose Stage-1 recall. `muvera_encode_doc()` and `muvera_encode_query()` implement **MUVERA** (Dhulipala et al., *arXiv:2405.19504*) completely statelessly inside PostgreSQL:

1. **Deterministic PRNG (`SplitMix64`):** Regenerates the exact same `r_reps` sets of `k_sim` Gaussian SimHash hyperplanes and Rademacher (`±1`) Johnson-Lindenstrauss projection matrices from a single integer `seed` — zero lookup tables to persist or synchronize.
2. **Asymmetric bucket aggregation:**
   - **Document (`muvera_encode_doc`):** Averages vectors falling into each of the `2^k_sim` SimHash partitions, then fills empty partitions with the document vector having the closest SimHash code (`fill_empty_partitions`).
   - **Query (`muvera_encode_query`):** Sums query vectors per SimHash partition (empty partitions remain `0`).
3. **Output:** A single `float4[]` of dimension `r_reps × 2^k_sim × d_proj` (default `4 × 16 × 16 = 1024`) whose inner product approximates `MaxSim(Q, D)` and casts straight into a standard `pgvector` HNSW column (`::vector(1024)`).

---

## Measured Benchmarks (PostgreSQL 17.2 + `pgvector` 0.8.0, AVX2 CPU)

Workload: **OmniEVIE-4B record shape (`K = 128 × d = 64`, `L_q = 20` query tokens)**:

| Benchmark | Method | Median Latency | Speedup vs. `pgvector` UNNEST | Storage / Doc (incl. TOAST) |
|---|---|---:|---:|---:|
| **500 docs** *(exact scan)* | `pgvector` PL/pgSQL `UNNEST` (`vector(64)[]`) | `176.25 ms` | `1.0×` | `35,488 B` |
| **500 docs** *(exact scan)* | `pg_maxsim` **1-bit Hamming** (`maxsim_hamming`) | **`4.13 ms`** | **`42.7×`** | **`10,715 B` (`3.31×` smaller)** |
| **500 docs** *(exact scan)* | `pg_maxsim` **AVX2 `int8 × int8`** (`maxsim_int8`) | **`8.77 ms`** | **`20.1×`** | `10,715 B` |
| **500 docs** *(exact scan)* | `pg_maxsim` **AVX2 `f32 × int8` S3 + Gate + Noise Floor** | **`17.19 ms`** | **`10.3×`** | `10,715 B` |
| **10,000 docs** *(3-stage)* | **`pgvector` HNSW (`N1=2000`) → 1-bit (`N2=200`) → `maxsim_localize` (`top-10`)** | **`6.20 ms`** *(p95 `7.42 ms`)* | — | `107.2 MB` total |

*(All `pg_maxsim` scores and `argmax` centroid IDs are verified within `< 1e-4` and 100% exact index parity against NumPy/PyTorch reference implementations across `d=64`, `d=96`, and `d=128`.)*

---

## Quick Start

### Build & Install (PGXS)

Requires PostgreSQL 14–17 development headers (`postgresql-server-dev-*`) and a C compiler:

```bash
git clone https://github.com/arminkhayyer/pg_maxsim.git
cd pg_maxsim
make && sudo make install
```

For portable builds across mixed x86_64 CPUs without AVX2:

```bash
make OPTFLAGS="-O3" && sudo make install
```

Or build the all-in-one Docker image (`Postgres 17 + pgvector + pg_maxsim`):

```bash
docker build -t pg-maxsim:pg17 .
```

### Enable Extensions

```sql
CREATE EXTENSION vector;     -- pgvector (for Stage-1 HNSW)
CREATE EXTENSION pg_maxsim;
```

### Schema & Three-Stage Query with Free `argmax` Localization

```sql
CREATE TABLE documents (
    id         bigint PRIMARY KEY,
    category   text,
    mean_vec   vector(64),   -- Stage-1 HNSW (or use MUVERA FDE vector(1024))
    mvec       multivec      -- Packed int8 centroids + 1-bit sign bitmaps
);

-- Insert from pre-quantized int8 bytes (lossless OmniEVIE path)
WITH mv AS (
    SELECT multivec_from_int8(64, $1::bytea) AS m
)
INSERT INTO documents (id, category, mean_vec, mvec)
SELECT 1, 'returns', multivec_mean(mv.m)::vector(64), mv.m FROM mv;

CREATE INDEX idx_docs_mean ON documents USING hnsw (mean_vec vector_ip_ops);
```

Run the full **OmniEVIE three-stage funnel** with SQL filtering and evidence localization in one query:

```sql
WITH q_mv AS (
    SELECT multivec_from_int8(64, $q_int8_bytes) AS q
),
-- Stage 1: pgvector HNSW coarse recall with native SQL filtering
s1 AS (
    SELECT id, mvec
    FROM documents
    WHERE category = 'returns'
    ORDER BY mean_vec <#> $q_mean::vector(64)
    LIMIT 5000
),
-- Stage 2: SIMD 1-bit XOR + hardware POPCNT Hamming MaxSim
s2 AS (
    SELECT s1.id, s1.mvec
    FROM s1, q_mv
    ORDER BY s1.mvec <~> q_mv.q
    LIMIT 1000
)
-- Stage 3: AVX2 float32 x int8 MaxSim + QueryGate weights + spherical noise floor + argmax!
SELECT
    s2.id,
    loc.score,
    loc.matched_centroids,   -- int4[]: winning centroid index [0..K-1] per query token
    loc.token_sims,          -- float4[]: raw max cosine similarity per query token
    loc.token_contribs       -- float4[]: w_i * ReLU(r_i - theta) heat per query token
FROM s2,
     LATERAL maxsim_localize(
         s2.mvec,
         $q_flat_f32::float4[],
         $q_weights::float4[],   -- optional QueryGate weights (NULL = uniform 1.0)
         0.38,                   -- OmniEVIE spherical noise floor theta
         2.5,                    -- excess slope multiplier beta
         true                    -- length-normalize by sum(weights)
     ) AS loc
ORDER BY loc.score DESC
LIMIT 10;
```

### Optional: MUVERA FDE Stage-1 Recall (No Mean-Vector Dilution)

For long documents where a single mean vector loses recall, generate asymmetric **MUVERA Fixed-Dimensional Encodings** (Dhulipala et al., `arXiv:2405.19504`) directly inside SQL and index them with `pgvector` HNSW:

```sql
-- Default: k_sim=4 (16 buckets), r_reps=4, d_proj=16 -> 1024-d pgvector column
ALTER TABLE documents ADD COLUMN fde_vec vector(1024);
UPDATE documents SET fde_vec = muvera_encode_doc(mvec, 4, 4, 16, 42)::vector(1024);
CREATE INDEX idx_docs_fde ON documents USING hnsw (fde_vec vector_ip_ops);

-- Query Stage 1 via MUVERA FDE, then Stage 3 localize via mvec
WITH q_fde AS (
    SELECT muvera_encode_query(multivec_from_int8(64, $q_int8_bytes), 4, 4, 16, 42)::vector(1024) AS v
)
SELECT id, (maxsim_localize(mvec, $q_flat_f32::float4[])).*
FROM (
    SELECT id, mvec FROM documents, q_fde ORDER BY fde_vec <#> q_fde.v LIMIT 500
) s1
ORDER BY score DESC LIMIT 10;
```

---

## SQL API Reference

| Function / Operator | Signature | Description |
|---|---|---|
| `multivec` | Packed varlena type | Header (16 B) + `uint64` sign bitmaps + fixed-scale `int8` centroids (`1/127`). Accepts `'[[...],[...]]'::multivec` or binary send/recv. |
| `multivec_from_int8` | `(dim int4, raw_codes bytea, scale float4 DEFAULT 127.0) -> multivec` | Zero-overhead lossless constructor from raw `int8` `[K, dim]` bytes. |
| `multivec_from_flat` | `(dim int4, vals float4[]) -> multivec` | L2-normalizes, quantizes to `int8`, and packs 1-bit signs from flat `float4[]`. |
| `multivec_k`, `multivec_dim`, `multivec_bytes` | `(multivec) -> int4` | Returns vector count `K`, dimension `D`, and exact varlena byte size. |
| `multivec_mean` | `(multivec) -> float4[]` | L2-normalized mean centroid (cast to `::vector(D)` for `pgvector` HNSW). |
| `maxsim_hamming` / `<~>` | `(doc multivec, query multivec) -> float4` | Stage-2 symmetric 1-bit Hamming MaxSim similarity (`<~>` returns negative distance for `ORDER BY ASC`). |
| `maxsim_int8` / `<#>` | `(doc multivec, query multivec) -> float4` | AVX2/NEON `int8 × int8` MaxSim similarity (`<#>` returns negative distance). |
| `maxsim_score` | `(doc multivec, query_flat float4[], weights float4[] DEFAULT NULL, noise_theta float4 DEFAULT 0.0, noise_beta float4 DEFAULT 0.0, length_norm bool DEFAULT false) -> float4` | Exact Stage-3 `float32 × int8` MaxSim with optional `QueryGate` weights, spherical noise floor, and length normalization. |
| `maxsim_localize` | `(doc multivec, query_flat float4[] \| multivec, weights, noise_theta=0.38, noise_beta=2.5, length_norm=true) -> maxsim_localization` | Returns `(score, matched_centroids int4[], token_sims float4[], token_contribs float4[])`. |
| `muvera_encode_doc` / `muvera_encode_query` | `(multivec, k_sim=4, r_reps=4, d_proj=16, seed=42) -> float4[]` | Asymmetric MUVERA Fixed-Dimensional Encoding (average + empty-partition fill for docs; sum for queries). |

---

## Project Layout

```text
pg_maxsim/
├── .github/workflows/ci.yml    # GitHub Actions matrix (PostgreSQL 15/16/17 + AVX2/Portable + Docker)
├── Makefile                    # PGXS build with automatic AVX2/FMA/POPCNT or ARM NEON
├── Dockerfile                  # Ready-to-run PostgreSQL 17 + pgvector + pg_maxsim image
├── META.json                   # PGXN package metadata
├── LICENSE                     # Apache-2.0
├── CONTRIBUTING.md             # Contributor & local test guide
├── pg_maxsim.control           # Extension metadata (v0.1.0)
├── sql/
│   └── pg_maxsim--0.1.0.sql    # Types, functions, composite localization record, operators
├── src/
│   ├── pg_maxsim.h             # Packed 16-byte varlena header + payload layout
│   ├── multivec.c              # Text/binary I/O, lossless int8/float constructors, mean
│   ├── simd_kernels.c          # 4-way AVX2 FMA, NEON & POPCNT Hamming/int8/f32xint8 kernels
│   ├── maxsim.c                # SQL-callable scoring, operators & maxsim_localize()
│   └── muvera.c                # Deterministic stateless MUVERA FDE doc/query encoder
├── python/
│   └── pg_maxsim_client.py     # NumPy packing, 3-stage SQL builder & section-heat aggregator
├── tests/
│   ├── sql/pg_maxsim.sql       # SQL regression test script
│   └── test_pg_maxsim.py       # Live Postgres 17 + pgvector numerical parity & HNSW tests
└── benchmarks/
    └── bench_vs_pgvector.py    # Live benchmark vs pgvector PL/pgSQL UNNEST MaxSim
```

## License

Licensed under the [Apache License 2.0](LICENSE) (matches `OmniEVIE`, `Qdrant`, `Milvus`, and `Vespa`, and includes an explicit patent grant for enterprise adoption).
