# `pg_maxsim`

[![CI](https://github.com/arminkhayyer/pg_maxsim/actions/workflows/ci.yml/badge.svg)](https://github.com/arminkhayyer/pg_maxsim/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![PostgreSQL 14–18](https://img.shields.io/badge/PostgreSQL-14%E2%80%9318-336791.svg)](https://www.postgresql.org/)

**SIMD-accelerated multi-vector late-interaction (MaxSim), 1-bit Hamming filtering, weighted spherical noise-floor scoring, free `argmax` evidence localization, and stateless MUVERA FDE encoding for PostgreSQL.**

`pg_maxsim` is a zero-dependency, pure-C (PGXS) companion to [`pgvector`](https://github.com/pgvector/pgvector). It reuses `pgvector`'s battle-tested HNSW indexes for Stage-1 recall while adding compact packed multi-vector storage and SIMD-accelerated late-interaction scoring for **ColBERTv2**, **Jina-ColBERT-v2**, **ColPali**, **ColQwen**, and **OmniEVIE-4B**.

---

## Highlights (Verified on BEIR SciFact & 6.4M-Vector Scaling)

- **`12.2×` smaller storage & `46×` faster index build** than `pgvector`'s official flattened-token ColBERT HNSW recipe on **BEIR SciFact** (`5,183` abstracts, `1.09M` ColBERTv2 tokens): **`168.4 MB` / `1.25s`** vs. **`2,046.8 MB` / `57.8s`**, while achieving **higher nDCG@10** (`0.6478`–`0.6559` vs. `0.6465`) and **`2.7×` lower latency** (`87.2 ms` vs. `236.9 ms`).
- **Virtually lossless `int8` quantization:** Fixed-scale `int8 (1/127)` loses only **`−0.0002` nDCG@10** (`0.6589` vs. `0.6591` exact `fp32`), with **zero Recall@10 drop** (`0.7756`) and **`98.2%`** exact top-10 retention.
- **`5.1×`–`7.5×` pure SIMD speedup** (4-way AVX2/FMA register tiling + hardware `POPCNT` vs. portable `-O3` C) — up to **`49.6×` faster** than `pgvector` PL/pgSQL `UNNEST` MaxSim and **`3.3×` smaller** than `vector(d)[]`.
- **Sub-linear scaling to 6.4M stored vectors (`50,000` docs × `K=128 × d=64`):** `500 → 100` 3-stage funnel grows from **`13.25 ms` (1K docs) → `20.87 ms` (50K docs)** (+7.6 ms across a 50× scale-up), verified with `pgvector 0.8` `hnsw.iterative_scan`.
- **Stateless MUVERA FDE (`muvera_encode_doc`/`query`):** Boosts Stage-1 HNSW gold recall on BEIR SciFact by **`+12.8 pts` @20** (`59.7%` vs. `46.9%`) and **`+12.1 pts` @100** (`76.4%` vs. `64.3%`) over mean-vector pooling.
- **Free `argmax` evidence localization (`maxsim_localize()`):** Returns winning centroid indices, per-token similarities, and noise-floor heat straight from SQL — pinpointing exact supporting sentences, product fields, page regions, or video spans with zero extra compute.

---

## How `pg_maxsim` Differs from `pgvector` & Related Work

**`pg_maxsim` is a companion to `pgvector`, not a replacement.**

`pgvector` intentionally scopes itself to single-vector ANN indexing (`pgvector/pgvector#640`, `#970`). Users running late-interaction models (ColBERT, ColPali, OmniEVIE) in plain `pgvector` face two painful workarounds:
1. **`vector(d)[]` + PL/pgSQL `UNNEST` (`examples/colbert/exact.py`):** Stores an unindexed array of float32 vectors (`~3.3×` storage bloat from per-element varlena headers) and cross-joins `UNNEST(query) × UNNEST(doc)` in SQL (**`5,108 ms`** on 5,183 SciFact abstracts).
2. **Flattened token table + HNSW (`examples/colbert/approximate.py`, ColBERT §3.6):** Expands each document into 100–500 rows (`1.09M` rows for just 5,183 SciFact abstracts → **`2.05 GB`** disk/RAM, **`57.8s`** HNSW build, 32 HNSW probes per query).

| Extension / Approach | Language | Storage (`K=128, d=64`) | Stage-1 Index | Weighted + Noise Floor | `argmax` Localize | MUVERA FDE |
|---|---|---|---|---|---|---|
| **`pgvector` (`vector[]` + UNNEST)** | C (PGXS) | `35.5 KB/doc` | None (brute force) | No | No | No |
| **`pgvector` (Flattened HNSW)** | C (PGXS) | `~12×` blowup (1 row/tok) | `pgvector` HNSW (per token) | No | No | No |
| **[VectorChord](https://github.com/supervc-stack/VectorChord)** (`@#`) | Rust (`pgrx`) | `35.5 KB/doc` (`vector[]`) | Custom IVF + RaBitQ AM | No (linear only) | No | No |
| **[pg_turbovec](https://github.com/gburd/pg_turbovec)** (`max_sim`) | Rust (`pgrx`) | `turbovec.vector[]` | Per-backend RAM cache | No (dot/cos only) | No | No |
| **`pg_maxsim` + `pgvector`** | **Pure C (PGXS)** | **`10.7 KB/doc` (`int8` + 1-bit)** | **Reuses `pgvector` HNSW** | **Yes (`QueryGate` + `θ, β`)** | **Yes (built-in)** | **Yes (stateless)** |

---

## Experimental Evaluation

All benchmarks below were executed on live **PostgreSQL 17.2 + `pgvector` 0.8.0** (`Intel Xeon @ 2.20GHz`, AVX2/FMA/POPCNT, `shared_buffers=2GB`, `work_mem=128MB`, `maintenance_work_mem=2GB`). Raw JSON outputs and reproducible scripts live in [`benchmarks/`](benchmarks/).

### 1. Real IR Benchmark: BEIR SciFact (`5,183` Abstracts · `1.09M` Tokens · `300` Queries)

Evaluated on [`mteb/scifact`](https://huggingface.co/datasets/mteb/scifact) using **`colbert-ir/colbertv2.0`** (`110M`, `d=128`, avg `211.2` non-punctuation tokens/doc, `L_q=32` with `[MASK]` expansion; exact `fp32` upper bound = **`0.6591` nDCG@10**).

![BEIR SciFact Accuracy vs Latency Pareto Curve](benchmarks/results/fig1_scifact_pareto.png)

#### End-to-End Architecture Comparison (ColBERTv2 on BEIR SciFact)

| Method (PostgreSQL 17.2 + `pgvector` 0.8.0) | nDCG@10 | MRR@10 | Recall@10 | Top-10 Ret. vs `fp32` | P50 Latency | P95 Latency | Total DB Size | Index Build |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Exact `fp32` ColBERTv2 (GPU upper bound)* | *0.6591* | *0.6278* | *0.7756* | *100.0%* | — | — | — | — |
| `pgvector` `vector(128)[]` + PL/pgSQL `UNNEST` | 0.6591 | 0.6278 | 0.7756 | 100.0% | 5,107.5 ms | 5,234.0 ms | 566.6 MB | — |
| `pgvector` Flattened Token HNSW + UNNEST *(1.09M rows)* | 0.6465 | 0.6172 | 0.7572 | — | 236.9 ms | 315.5 ms | **2,046.8 MB** | 57.8 s |
| `pgvector` Flattened Token HNSW + `pg_maxsim` S3 rerank | 0.6465 | 0.6172 | 0.7572 | — | 75.1 ms | 88.4 ms | 1,648.6 MB | 57.8 s |
| **`pg_maxsim` 3-Stage (Mean-128d HNSW, `N1=500 → 150`)** | 0.6352 | 0.6112 | 0.7272 | 91.9% | **56.1 ms** | **58.3 ms** | **168.4 MB** | **1.25 s** |
| **`pg_maxsim` 3-Stage (Mean-128d HNSW, `N1=1000 → 250`)** | **0.6478** | **0.6204** | **0.7539** | **96.1%** | **87.2 ms** | **90.2 ms** | **168.4 MB** | **1.25 s** |
| **`pg_maxsim` 3-Stage (MUVERA-2048d HNSW, `N1=1000 → 250`)** | **0.6503** | **0.6217** | **0.7589** | **95.6%** | 110.4 ms | 114.3 ms | 229.4 MB | 10.65 s* |
| **`pg_maxsim` 3-Stage (MUVERA-2048d HNSW, `N1=2000 → 400`)** | **0.6559** | **0.6249** | **0.7722** | **97.8%** | 162.2 ms | 166.7 ms | 229.4 MB | 10.65 s* |

*\*MUVERA-2048d build time = `8.78 s` SQL FDE generation + `1.87 s` `halfvec(2048)` HNSW build. For reference, a 2023 single-vector `BAAI/bge-base-en-v1.5` (`768d`) baseline scores `0.7421` nDCG@10 at `22.3 ms` (`41.1 MB`), reflecting model-era differences (2023 BGE trained with scientific QA pairs vs. 2021 MS-MARCO-only ColBERTv2) — `pg_maxsim` is encoder-agnostic and works identically with newer late-interaction models like OmniEVIE-4B, Jina-ColBERT-v2, and GTE-ModernColBERT.*

#### Quantization Accuracy Ablation (Exact Scan Over All `5,183` SciFact Abstracts)

| Precision Mode (`pg_maxsim` Exact Scan) | nDCG@10 | Δ vs `fp32` | MRR@10 | Recall@10 | Top-10 Ret. | P50 Latency | Speedup vs `UNNEST` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exact `fp32` Reference | 0.6591 | `0.0000` | 0.6278 | 0.7756 | 100.0% | 5,107.5 ms *(UNNEST)* | `1.0×` |
| **`pg_maxsim` `f32 × int8` (`1/127`)** | **0.6589** | **`−0.0002`** | **0.6277** | **0.7756** | **98.2%** | 560.7 ms | `9.1×` |
| **`pg_maxsim` `int8 × int8` (`1/127`)** | **0.6589** | **`−0.0002`** | **0.6277** | **0.7756** | **98.2%** | **298.2 ms** | **`17.1×`** |
| **`pg_maxsim` `1-bit Hamming`** | **0.6470** | `−0.0121` | 0.6158 | 0.7721 | 69.7% | **100.9 ms** | **`50.6×`** |

#### Stage-1 Recall Ablation: MUVERA FDE vs. Mean Vector & Storage Footprint

![Stage-1 MUVERA Recall Ablation and Storage Footprint](benchmarks/results/fig2_muvera_stage1_recall.png)

| Stage-1 Representation (`pgvector` HNSW) | Recall@20 | Recall@50 | Recall@100 | Recall@200 | Recall@500 | Recall@1000 | Recall@2000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mean_vec` (`vector(128)`) | 46.9% | 56.7% | 64.3% | 72.8% | 82.6% | 90.5% | 95.5% |
| `muvera_encode_doc(mvec, 2, 16, 16)` (`vector(1024)`) | 49.6% | 60.8% | 68.5% | 75.2% | 84.7% | 91.5% | **97.2%** |
| **`muvera_encode_doc(mvec, 4, 15, 16)` (`halfvec(3840)`)** | **59.7% (+12.8)** | **68.6% (+11.9)** | **76.4% (+12.1)** | **82.4% (+9.6)** | **89.2% (+6.6)** | **93.7%** | 96.3% |

#### Real SQL `maxsim_localize()` Evidence Extraction Example (BEIR SciFact)

Running `maxsim_localize()` directly inside PostgreSQL on SciFact Claim `#100` retrieved the exact 11-sentence biomedical abstract (`doc_id = 4381486`) and localized the exact refuting sentence via `matched_centroids` + `token_contribs`:

> **Query Claim (`#100`):** *"All hematopoietic stem cells segregate their chromosomes randomly."*
> **Retrieved Abstract (`4381486`, 11 sentences):** *"Haematopoietic stem cells do not asymmetrically segregate chromosomes or retain BrdU."*
> **Top Localized Sentence (`#1`, heat = `2.28`):** *"Stem cells are proposed to segregate chromosomes asymmetrically during self-renewing divisions so that older (‘immortal’) DNA strands are retained in daughter stem cells whereas newly synthesized strands segregate to differentiating cells."*

---

### 2. Controlled SIMD Speedup & Sub-Linear Scaling to `6.4M` Vectors (`50,000` Docs)

![Controlled SIMD Speedup and 1K to 50K Scaling](benchmarks/results/fig3_simd_and_scaling.png)

#### Controlled SIMD Microbenchmark (`500` Docs, Identical Queries & Data)

| Workload (`K=128`) | Kernel | `pgvector` UNNEST | Portable C (`-O3`) | **AVX2 + FMA + POPCNT** | Pure SIMD Speedup | vs. `pgvector` UNNEST | Storage / Doc |
|---|---|---:|---:|---:|---:|---:|---:|
| **OmniEVIE** (`d=64, L_q=20`) | 1-bit Hamming | 184.02 ms | 7.24 ms | **3.71 ms** | `1.95×` | **`49.6×`** | **`10.7 KB`** (`3.33×` smaller) |
| **OmniEVIE** (`d=64, L_q=20`) | `int8 × int8` | 184.02 ms | 19.28 ms | **8.57 ms** | `2.25×` | **`21.5×`** | `10.7 KB` |
| **OmniEVIE** (`d=64, L_q=20`) | `f32 × int8` S3 | 184.02 ms | 88.38 ms | **17.49 ms** | **`5.05×`** | **`10.5×`** | `10.7 KB` |
| **ColBERT** (`d=128, L_q=32`) | 1-bit Hamming | 311.82 ms | 16.41 ms | **6.80 ms** | `2.41×` | **`45.9×`** | **`21.0 KB`** (`3.37×` smaller) |
| **ColBERT** (`d=128, L_q=32`) | `int8 × int8` | 311.82 ms | 52.42 ms | **17.95 ms** | `2.92×` | **`17.4×`** | `21.0 KB` |
| **ColBERT** (`d=128, L_q=32`) | `f32 × int8` S3 | 311.82 ms | 331.62 ms | **44.42 ms** | **`7.47×`** | **`7.0×`** | `21.0 KB` |

#### Corpus Scaling (`1,000 → 10,000 → 50,000` Docs · `K=128 × d=64` · Up to `6.40M` Stored Vectors)

Measured with `SET hnsw.iterative_scan = relaxed_order` (`pgvector` 0.8.0) and verified that Stage 1 delivers the full `N1` candidate window at every scale:

| Corpus Size | Stored Vectors | Total DB Size (Heap+TOAST+HNSW) | Est. `vector(64)[]` Size | HNSW Build | `500 → 100` (P50 / P95) | `2000 → 200` (P50 / P95) | `5000 → 500` (P50 / P95) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1,000 docs** | 0.13M | 10.9 MB | 33.8 MB | 0.18 s | 13.25 / 13.78 ms | 23.01 / 23.87 ms | — |
| **10,000 docs** | 1.28M | 107.6 MB | 338.4 MB | 2.79 s | 16.19 / 17.03 ms | 37.36 / 38.13 ms | 79.08 / 81.82 ms |
| **50,000 docs** | **6.40M** | **537.8 MB** *(HNSW: 28.3 MB)* | 1,692.2 MB | **3.78 s** | **20.87 / 21.99 ms** | **50.03 / 52.73 ms** | **92.45 / 95.08 ms** |

---

## How It Works Under the Hood

### 1. Single-Allocation Packed Binary Layout (`STORAGE = external`)

Unlike `vector(D)[]` — which stores an array header, null bitmap, and an 8-byte varlena header per sub-vector — `multivec` packs everything into **one contiguous byte allocation**:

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

- **`STORAGE = external`:** Quantized embeddings and sign bitmaps are high-entropy and incompressible; `external` stores them out-of-line in TOAST without burning CPU on futile LZ4/pglz compression on every scan.
- **Fixed global scale (`1/127`):** Unit-normalized vectors lie in `[-1, 1]`, requiring zero per-vector scale metadata (`< 0.004` max per-coordinate error, `−0.0002` nDCG@10 on BEIR SciFact).

### 2. SIMD & Hardware `POPCNT` Kernels (`src/simd_kernels.c`)

- **Stage 2 — 1-Bit Hamming (`maxsim_hamming` / `<~>`):** Packs 64 sign bits per `uint64` word (`1 XOR + 1 hardware POPCNT`, 4-way unrolled for `d ≤ 64`; 2-word fast path for `64 < d ≤ 128`).
- **Stage 3 — 4-Way AVX2 FMA Register Tiling (`maxsim_score` / `maxsim_localize`):** `dot4_f32_i8_avx2()` and `dot4_i8_i8_avx2()` load each query chunk into an AVX2 `YMM` register once and score **4 document centroids simultaneously** across 4 independent accumulator chains, cutting L1 load traffic 4× and delivering **5.1×–7.5× speedup** over `-O3` scalar C (with ARM NEON and portable fallbacks).

### 3. Stateless Asymmetric MUVERA FDE (`src/muvera.c`)

Implements **MUVERA** (Dhulipala et al., *arXiv:2405.19504*) statelessly via a deterministic `SplitMix64` PRNG (`seed` → identical Gaussian SimHash hyperplanes + Rademacher `±1` JL projection matrices) cached per query/statement in `fcinfo->flinfo->fn_extra` for fast bulk `UPDATE`s. Documents average vectors per bucket + fill empty partitions from nearest SimHash codes; queries sum per bucket.

---

## Quick Start

### Build & Install (PGXS)

```bash
git clone https://github.com/arminkhayyer/pg_maxsim.git
cd pg_maxsim
make -j && sudo make install
```

For portable builds across older x86_64 CPUs without AVX2:

```bash
make OPTFLAGS="-O3" -j && sudo make install
```

Or build the all-in-one Docker image (`PostgreSQL 17 + pgvector + pg_maxsim`):

```bash
docker build -t pg-maxsim:pg17 .
```

### Schema & Three-Stage Query with Free `argmax` Localization

```sql
CREATE EXTENSION vector;     -- pgvector 0.8+ (Stage-1 HNSW)
CREATE EXTENSION pg_maxsim;

CREATE TABLE documents (
    id         bigint PRIMARY KEY,
    category   text,
    mean_vec   vector(64),     -- Stage-1 HNSW (or use MUVERA halfvec(2048))
    mvec       multivec        -- Packed int8 centroids + 1-bit sign bitmaps
);

WITH mv AS (SELECT multivec_from_int8(64, $1::bytea) AS m)
INSERT INTO documents (id, category, mean_vec, mvec)
SELECT 1, 'returns', multivec_mean(mv.m)::vector(64), mv.m FROM mv;

CREATE INDEX idx_docs_mean ON documents USING hnsw (mean_vec vector_ip_ops);
```

Run the **three-stage funnel** with SQL filtering and evidence localization:

```sql
-- Important for pgvector 0.8+: allow HNSW to scan past ef_search when N1 > ef_search!
SET hnsw.iterative_scan = relaxed_order;

WITH q_mv AS MATERIALIZED (
    SELECT multivec_from_int8(64, $q_int8_bytes) AS q
),
s1 AS (
    SELECT id, mvec
    FROM documents
    WHERE category = 'returns'
    ORDER BY mean_vec <#> $q_mean::vector(64)
    LIMIT 2000
),
s2 AS (
    SELECT s1.id, s1.mvec
    FROM s1, q_mv
    ORDER BY s1.mvec <~> q_mv.q
    LIMIT 200
)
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
         0.38,                   -- spherical noise floor theta
         2.5,                    -- excess slope multiplier beta
         true                    -- length-normalize by sum(weights)
     ) AS loc
ORDER BY loc.score DESC
LIMIT 10;
```

### Using MUVERA FDE in Stage 1 (PostgreSQL HNSW Planner Tip!)

Always pass `muvera_encode_query(...)` inside a **scalar InitPlan subquery** `(SELECT ...)` rather than a CTE cross-join (`FROM docs, q_fde`). PostgreSQL evaluates the scalar subquery once before planning, ensuring `pgvector` uses a true **HNSW Index Scan** instead of a sequential scan:

```sql
ALTER TABLE documents ADD COLUMN fde_2048 halfvec(2048);
UPDATE documents SET fde_2048 = muvera_encode_doc(mvec, 3, 16, 16, 42)::halfvec(2048);
CREATE INDEX idx_docs_fde ON documents USING hnsw (fde_2048 halfvec_ip_ops);

SET hnsw.iterative_scan = relaxed_order;

WITH q_mv AS MATERIALIZED (SELECT multivec_from_int8(64, $q_int8_bytes) AS q),
s1 AS (
    SELECT id, mvec
    FROM documents
    ORDER BY fde_2048 <#> (SELECT muvera_encode_query(q, 3, 16, 16, 42)::halfvec(2048) FROM q_mv)
    LIMIT 500
),
s2 AS (
    SELECT s1.id, s1.mvec FROM s1, q_mv ORDER BY s1.mvec <~> q_mv.q LIMIT 150
)
SELECT s2.id, (maxsim_localize(s2.mvec, $q_flat_f32::float4[])).*
FROM s2
ORDER BY score DESC LIMIT 10;
```

---

## SQL API Reference

| Function / Operator | Signature | Description |
|---|---|---|
| `multivec` | Packed varlena type | 16 B header + `uint64` sign bitmaps + fixed-scale `int8` centroids (`1/127`). Supports `'[[...]]'::multivec` and binary send/recv. |
| `multivec_from_int8` | `(dim int4, raw_codes bytea, scale float4 DEFAULT 127.0) -> multivec` | Lossless constructor from raw `int8` `[K, dim]` bytes. |
| `multivec_from_flat` | `(dim int4, vals float4[]) -> multivec` | L2-normalizes, quantizes to `int8`, and packs 1-bit signs from flat `float4[]`. |
| `multivec_k`, `multivec_dim`, `multivec_bytes` | `(multivec) -> int4` | Returns vector count `K`, dimension `D`, and exact varlena byte size. |
| `multivec_mean` | `(multivec) -> float4[]` | L2-normalized mean centroid (cast to `::vector(D)` for `pgvector` HNSW). |
| `maxsim_hamming` / `<~>` | `(doc multivec, query multivec) -> float4` | Stage-2 symmetric 1-bit Hamming MaxSim (`<~>` returns negative distance for `ORDER BY ASC`). |
| `maxsim_int8` / `<#>` | `(doc multivec, query multivec) -> float4` | AVX2/NEON `int8 × int8` MaxSim (`<#>` returns negative distance). |
| `maxsim_score` | `(doc multivec, query_flat float4[], weights float4[] DEFAULT NULL, noise_theta float4 DEFAULT 0.0, noise_beta float4 DEFAULT 0.0, length_norm bool DEFAULT false) -> float4` | Stage-3 `float32 × int8` MaxSim with optional saliency weights, spherical noise floor, and length normalization. |
| `maxsim_localize` | `(doc multivec, query_flat float4[] \| multivec, weights, noise_theta=0.38, noise_beta=2.5, length_norm=true) -> maxsim_localization` | Returns `(score, matched_centroids int4[], token_sims float4[], token_contribs float4[])`. |
| `muvera_encode_doc` / `muvera_encode_query` | `(multivec, k_sim=2, r_reps=16, d_proj=16, seed=42) -> float4[]` | Stateless asymmetric MUVERA FDE (`fn_extra`-cached projections). |

---

## Reproducing the Benchmarks

```bash
# 1. Run SQL regression + Python parity tests
psql -d bench_db -v ON_ERROR_STOP=1 -f tests/sql/pg_maxsim.sql
PG_DSN="dbname=bench_db" python3 tests/test_pg_maxsim.py

# 2. Reproduce full BEIR SciFact evaluation (downloads mteb/scifact & colbertv2.0)
PG_DSN="dbname=bench_db" python3 benchmarks/bench_beir_scifact.py

# 3. Reproduce SIMD microbenchmark & 1K -> 10K -> 50K scaling
PG_DSN="dbname=bench_db" python3 benchmarks/bench_scaling_simd.py --mode all --include-unnest

# 4. Regenerate all figures under benchmarks/results/
python3 benchmarks/generate_charts.py
```

## Project Layout

```text
pg_maxsim/
├── .github/workflows/
│   ├── ci.yml                     # GitHub Actions matrix (PostgreSQL 15/16/17/18 + Docker)
│   └── release-pgxn.yml           # Auto-bundle & publish to PGXN + GitHub Releases on v* tags
├── Makefile                       # PGXS build with automatic AVX2/FMA/POPCNT or ARM NEON
├── Dockerfile                     # PostgreSQL 17 + pgvector + pg_maxsim image
├── META.json                      # PGXN package manifest
├── LICENSE                        # Apache-2.0
├── CONTRIBUTING.md                # Contributor & local testing guide
├── pg_maxsim.control              # Extension metadata (v0.1.0)
├── sql/pg_maxsim--0.1.0.sql       # Types, functions, composite record, operators
├── src/
│   ├── pg_maxsim.h                # Packed 16-byte varlena header + payload layout
│   ├── multivec.c                 # Text/binary I/O, lossless int8/float constructors, mean
│   ├── simd_kernels.c             # 4-way AVX2 FMA, NEON & POPCNT Hamming/int8/f32xint8 kernels
│   ├── maxsim.c                   # SQL scoring, operators & maxsim_localize()
│   └── muvera.c                   # Stateless fn_extra-cached MUVERA FDE doc/query encoder
├── python/pg_maxsim_client.py     # NumPy packing, 3-stage/MUVERA SQL builders, heat aggregation
├── tests/
│   ├── sql/pg_maxsim.sql          # SQL regression tests
│   └── test_pg_maxsim.py          # Live Postgres + pgvector parity & HNSW integration suite
└── benchmarks/
    ├── bench_beir_scifact.py      # Full BEIR SciFact IR + quantization + MUVERA + flattened HNSW
    ├── bench_scaling_simd.py      # Controlled Portable-C vs AVX2 + 1K->50K scaling benchmark
    ├── generate_charts.py         # Publication figure generator
    └── results/                   # Raw JSON metrics & PNG charts (fig1–fig3)
```

## License

Licensed under the [Apache License 2.0](LICENSE).
