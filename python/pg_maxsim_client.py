"""Zero-bloat Python helper for pg_maxsim + pgvector (OmniEVIE, ColBERT, ColPali).

Handles lossless int8 packing, float normalization, 3-stage SQL query construction,
and mapping returned `matched_centroids` back to document sections / bounding boxes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

# Unquoted or double-quoted SQL identifier, optionally schema-qualified.
_IDENT_PART = r'(?:[A-Za-z_][A-Za-z0-9_$]*|"(?:[^"\x00]|"")+")'
_IDENT_RE = re.compile(rf"^{_IDENT_PART}(?:\.{_IDENT_PART})?$")
_FDE_TYPE_RE = re.compile(r"^(?:vector|halfvec)\(\d{1,5}\)$")


def _ident(name: str) -> str:
    """Return `name` if it is a valid (optionally schema-qualified) SQL identifier, else raise."""
    if not isinstance(name, str) or not _IDENT_RE.match(name):
        raise ValueError(f"Invalid SQL identifier: {name!r}")
    return name


@dataclass
class LocalizedHit:
    doc_id: Any
    score: float
    matched_centroids: list[int]
    token_sims: list[float]
    token_contribs: list[float]


def quantize_to_int8_bytes(vectors: np.ndarray, scale: float = 127.0) -> tuple[int, bytes]:
    """L2-normalize a [K, D] float array and pack as fixed-scale int8 bytes for `multivec_from_int8`."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Expected 2D [K, D] array, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    unit = arr / norms
    codes = np.clip(np.round(unit * scale), -127, 127).astype(np.int8)
    return int(arr.shape[1]), codes.tobytes()


def int8_array_to_bytes(codes_int8: np.ndarray) -> tuple[int, bytes]:
    """Pass pre-quantized int8 [K, D] centroids (e.g., OmniEVIE ThreeStageIndex codes) losslessly."""
    arr = np.asarray(codes_int8, dtype=np.int8)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Expected 2D [K, D] int8 array, got shape {arr.shape}")
    return int(arr.shape[1]), np.ascontiguousarray(arr).tobytes()


def flatten_query_f32(query_vectors: np.ndarray) -> list[float]:
    """L2-normalize a [Lq, D] query matrix and return flat float list for `maxsim_score`/`maxsim_localize`."""
    arr = np.asarray(query_vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Expected 2D [Lq, D] query array, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).reshape(-1).tolist()


def mean_vector_literal(vectors: np.ndarray) -> str:
    """Compute L2-normalized mean vector as a pgvector `[...]` text literal for Stage-1 HNSW."""
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    unit = arr / np.where(norms > 1e-12, norms, 1.0)
    mean = unit.mean(axis=0)
    m_norm = float(np.linalg.norm(mean))
    if m_norm > 1e-12:
        mean = mean / m_norm
    return "[" + ",".join(f"{v:.6f}" for v in mean.tolist()) + "]"


def build_three_stage_query(
    table: str,
    id_col: str = "id",
    mean_col: str = "mean_vec",
    mvec_col: str = "mvec",
    where_sql: str = "",
    n1: int = 5000,
    n2: int = 1000,
    top_k: int = 10,
) -> str:
    """Generate a parameterized 3-stage SQL query (pgvector HNSW -> 1-bit Hamming -> int8 + localize).

    `table` and the column names must be SQL identifiers; `where_sql` is inserted verbatim and
    must be trusted SQL (bind user-supplied values as parameters instead).

    Bind parameters (psycopg3 %s order):
        1. mean_vec literal (`str` or pgvector vector)
        2. query dim (`int`)
        3. query quantized int8 bytes (`bytes`) for Stage-2 Hamming
        4. query flat float4[] (`list[float]`) for Stage-3 exact float32 x int8
        5. weights float4[] (`list[float] | None`)
        6. noise_theta (`float`, e.g. 0.38)
        7. noise_beta (`float`, e.g. 2.5)
        8. normalize (`bool`, e.g. True)
    """
    table, id_col, mean_col, mvec_col = _ident(table), _ident(id_col), _ident(mean_col), _ident(mvec_col)
    where_clause = f"WHERE {where_sql}" if where_sql.strip() else ""
    return f"""
    WITH q_mv AS MATERIALIZED (
        SELECT multivec_from_int8(%s, %s) AS q
    ),
    s1 AS (
        SELECT {id_col}, {mvec_col}
        FROM {table}
        {where_clause}
        ORDER BY {mean_col} <#> %s::vector
        LIMIT {int(n1)}
    ),
    s2 AS (
        SELECT s1.{id_col}, s1.{mvec_col}
        FROM s1, q_mv
        ORDER BY s1.{mvec_col} <~> q_mv.q
        LIMIT {int(n2)}
    )
    SELECT
        s2.{id_col},
        loc.score,
        loc.matched_centroids,
        loc.token_sims,
        loc.token_contribs
    FROM s2,
         LATERAL maxsim_localize(
             s2.{mvec_col},
             %s::float4[],
             %s::float4[],
             %s::float8,
             %s::float8,
             %s::boolean
         ) AS loc
    ORDER BY loc.score DESC
    LIMIT {int(top_k)};
    """.strip()


def build_muvera_three_stage_query(
    table: str,
    id_col: str = "id",
    fde_col: str = "fde_2048",
    fde_type: str = "halfvec(2048)",
    mvec_col: str = "mvec",
    k_sim: int = 3,
    r_reps: int = 16,
    d_proj: int = 16,
    seed: int = 42,
    where_sql: str = "",
    n1: int = 500,
    n2: int = 150,
    top_k: int = 10,
) -> str:
    """Generate a 3-stage MUVERA HNSW -> 1-bit Hamming -> maxsim_localize SQL query.

    Uses a scalar InitPlan subquery `(SELECT muvera_encode_query(...))` so PostgreSQL
    evaluates the FDE once and plans a true `pgvector` HNSW Index Scan on `fde_col`.
    Bind parameters and identifier rules are the same as for `build_three_stage_query`,
    minus the mean vector.
    """
    table, id_col, fde_col, mvec_col = _ident(table), _ident(id_col), _ident(fde_col), _ident(mvec_col)
    if not _FDE_TYPE_RE.match(fde_type):
        raise ValueError(f"fde_type must look like 'vector(N)' or 'halfvec(N)', got {fde_type!r}")
    where_clause = f"WHERE {where_sql}" if where_sql.strip() else ""
    return f"""
    WITH q_mv AS MATERIALIZED (
        SELECT multivec_from_int8(%s, %s) AS q
    ),
    s1 AS (
        SELECT {id_col}, {mvec_col}
        FROM {table}
        {where_clause}
        ORDER BY {fde_col} <#> (
            SELECT muvera_encode_query(q, {int(k_sim)}, {int(r_reps)}, {int(d_proj)}, {int(seed)})::{fde_type}
            FROM q_mv
        )
        LIMIT {int(n1)}
    ),
    s2 AS (
        SELECT s1.{id_col}, s1.{mvec_col}
        FROM s1, q_mv
        ORDER BY s1.{mvec_col} <~> q_mv.q
        LIMIT {int(n2)}
    )
    SELECT
        s2.{id_col},
        loc.score,
        loc.matched_centroids,
        loc.token_sims,
        loc.token_contribs
    FROM s2,
         LATERAL maxsim_localize(
             s2.{mvec_col},
             %s::float4[],
             %s::float4[],
             %s::float8,
             %s::float8,
             %s::boolean
         ) AS loc
    ORDER BY loc.score DESC
    LIMIT {int(top_k)};
    """.strip()


def aggregate_section_heat(
    matched_centroids: Sequence[int],
    token_contribs: Sequence[float],
    centroid_to_section: Sequence[int],
    token_mask: Sequence[bool] | None = None,
) -> list[tuple[int, float]]:
    """Aggregate SQL-returned per-token localization heat onto document section IDs."""
    heat: dict[int, float] = {}
    for qi, (cid, contrib) in enumerate(zip(matched_centroids, token_contribs)):
        if token_mask is not None and not token_mask[qi]:
            continue
        if contrib <= 0.0 or cid < 0 or cid >= len(centroid_to_section):
            continue
        sid = centroid_to_section[cid]
        if sid >= 0:
            heat[sid] = heat.get(sid, 0.0) + float(contrib)
    return sorted(heat.items(), key=lambda kv: -kv[1])
