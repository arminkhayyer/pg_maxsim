"""Generate publication-quality benchmark figures from JSON results in benchmarks/results/."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Clean, modern academic style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_RED = "#c41230"
C_BLUE = "#1d4ed8"
C_GREEN = "#047857"
C_AMBER = "#d97706"
C_SLATE = "#64748b"
C_PURPLE = "#7c3aed"


def make_fig1_pareto(scifact: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=220)

    fp32_ndcg = scifact["exact_fp32_reference"]["ndcg@10"]
    ax.axhline(fp32_ndcg, color="#0f172a", linestyle=":", linewidth=1.5, label=f"Exact fp32 ColBERTv2 ceiling ({fp32_ndcg:.4f})")

    # Pareto sweeps
    mean_pts = [p for p in scifact["pareto_sweep"] if p["stage1"] == "mean_128d"]
    muv_pts = [p for p in scifact["pareto_sweep"] if p["stage1"] == "muvera_2048d"]

    ax.plot(
        [p["p50_ms"] for p in mean_pts],
        [p["ndcg@10"] for p in mean_pts],
        "-o", color=C_BLUE, linewidth=2.2, markersize=6.5,
        label=f"pg_maxsim 3-Stage (Mean-128d HNSW · {mean_pts[0]['size_mb']:.0f} MB)",
    )
    ax.plot(
        [p["p50_ms"] for p in muv_pts],
        [p["ndcg@10"] for p in muv_pts],
        "-s", color=C_GREEN, linewidth=2.2, markersize=6.5,
        label=f"pg_maxsim 3-Stage (MUVERA-2048d halfvec HNSW · {muv_pts[0]['size_mb']:.0f} MB)",
    )

    # Annotate key operating points
    p_m1000 = [p for p in mean_pts if p["n1"] == 1000][0]
    ax.annotate(
        f"N1=1000→250\n({p_m1000['p50_ms']:.0f}ms, {p_m1000['ndcg@10']:.4f})",
        xy=(p_m1000["p50_ms"], p_m1000["ndcg@10"]),
        xytext=(p_m1000["p50_ms"] * 0.48, p_m1000["ndcg@10"] + 0.012),
        fontsize=8.3, color=C_BLUE, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 1.1},
    )
    p_mu2000 = [p for p in muv_pts if p["n1"] == 2000][0]
    ax.annotate(
        f"MUVERA N1=2000→400\n({p_mu2000['p50_ms']:.0f}ms, {p_mu2000['ndcg@10']:.4f})",
        xy=(p_mu2000["p50_ms"], p_mu2000["ndcg@10"]),
        xytext=(p_mu2000["p50_ms"] * 1.15, p_mu2000["ndcg@10"] - 0.022),
        fontsize=8.3, color=C_GREEN, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 1.1},
    )

    # Exact quantized points
    q_1bit = scifact["quantization_ablation"]["pg_maxsim_exact_1bit"]
    q_i8 = scifact["quantization_ablation"]["pg_maxsim_exact_i8_i8"]
    ax.scatter([q_1bit["p50_ms"]], [q_1bit["ndcg@10"]], marker="D", s=65, color=C_PURPLE, zorder=5,
               label=f"pg_maxsim Exact 1-Bit Hamming ({q_1bit['p50_ms']:.0f}ms · {q_1bit['ndcg@10']:.4f})")
    ax.scatter([q_i8["p50_ms"]], [q_i8["ndcg@10"]], marker="^", s=75, color=C_AMBER, zorder=5,
               label=f"pg_maxsim Exact int8×int8 ({q_i8['p50_ms']:.0f}ms · {q_i8['ndcg@10']:.4f})")

    # Official pgvector baselines
    flat = scifact["methods"]["pgvector_flattened_hnsw"]
    unnest = scifact["methods"]["pgvector_unnest_exact"]
    ax.scatter([flat["p50_ms"]], [flat["ndcg@10"]], marker="X", s=110, color=C_RED, zorder=6,
               label=f"pgvector Flattened Token HNSW + UNNEST ({flat['p50_ms']:.0f}ms · 2,047 MB)")
    ax.scatter([unnest["p50_ms"]], [unnest["ndcg@10"]], marker="P", s=110, color="#7f1d1d", zorder=6,
               label=f"pgvector vector(128)[] + PL/pgSQL UNNEST ({unnest['p50_ms']:.0f}ms · 567 MB)")

    ax.annotate(
        f"pgvector Flat HNSW\n({flat['p50_ms']:.0f}ms · 2.05 GB!)",
        xy=(flat["p50_ms"], flat["ndcg@10"]),
        xytext=(flat["p50_ms"] * 1.45, flat["ndcg@10"] - 0.030),
        fontsize=8.3, color=C_RED, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 1.1},
    )
    ax.annotate(
        f"pgvector UNNEST\n({unnest['p50_ms']/1000:.1f}s)",
        xy=(unnest["p50_ms"], unnest["ndcg@10"]),
        xytext=(unnest["p50_ms"] * 0.38, unnest["ndcg@10"] - 0.045),
        fontsize=8.3, color="#7f1d1d", fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#7f1d1d", "lw": 1.1},
    )

    ax.set_xscale("log")
    ax.set_xlim(18, 8000)
    ax.set_ylim(0.535, 0.675)
    ax.set_xlabel("Median Query Latency (ms, log scale — lower is better)")
    ax.set_ylabel("BEIR SciFact nDCG@10 (higher is better)")
    ax.set_title("BEIR SciFact (5,183 Abstracts · 1.09M ColBERTv2 Tokens): Accuracy vs. Latency in PostgreSQL 17")
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig1_scifact_pareto.png")
    plt.close(fig)


def make_fig2_muvera_and_storage(scifact: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=220)

    # Panel A: Stage-1 Recall@N1 (Mean vs MUVERA 1024d vs MUVERA 3840d)
    s1 = scifact["stage1_recall_ablation"]
    n1_vals = [20, 50, 100, 200, 500, 1000, 2000]
    for key, lbl, col, mk in [
        ("mean_128d", "Mean Vector (128d HNSW)", C_SLATE, "o"),
        ("muvera_1024d", "MUVERA FDE 1024d (k=2, r=16)", C_BLUE, "s"),
        ("muvera_3840d_halfvec", "MUVERA FDE 3840d halfvec (k=4, r=15)", C_GREEN, "^"),
    ]:
        ys = [s1[key][str(n)]["gold_recall"] * 100 for n in n1_vals]
        ax1.plot(n1_vals, ys, f"-{mk}", color=col, linewidth=2.2, markersize=6, label=lbl)

    y_m20 = s1["mean_128d"]["20"]["gold_recall"] * 100
    y_f20 = s1["muvera_3840d_halfvec"]["20"]["gold_recall"] * 100
    ax1.annotate(
        f"+{y_f20 - y_m20:.1f} pts @20",
        xy=(20, y_f20), xytext=(38, y_f20 + 6),
        fontsize=8.5, fontweight="bold", color=C_GREEN,
        arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 1.1},
    )
    y_m100 = s1["mean_128d"]["100"]["gold_recall"] * 100
    y_f100 = s1["muvera_3840d_halfvec"]["100"]["gold_recall"] * 100
    ax1.annotate(
        f"+{y_f100 - y_m100:.1f} pts @100",
        xy=(100, y_f100), xytext=(150, y_f100 + 6),
        fontsize=8.5, fontweight="bold", color=C_GREEN,
        arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 1.1},
    )

    ax1.set_xscale("log")
    ax1.set_xticks(n1_vals)
    ax1.set_xticklabels([str(n) for n in n1_vals])
    ax1.set_ylim(40, 102)
    ax1.set_xlabel("Stage-1 Candidate Window N1 (log scale)")
    ax1.set_ylabel("Gold Document Recall@N1 (%)")
    ax1.set_title("(a) Stage-1 Recall: MUVERA FDE vs. Mean Vector")
    ax1.legend(loc="lower right", fontsize=8.2)

    # Panel B: Storage & Index Build Cost Comparison on BEIR SciFact (1.09M tokens)
    flat = scifact["methods"]["pgvector_flattened_hnsw"]
    unnest = scifact["methods"]["pgvector_unnest_exact"]
    p_mean = [p for p in scifact["pareto_sweep"] if p["stage1"] == "mean_128d"][0]
    p_muv = [p for p in scifact["pareto_sweep"] if p["stage1"] == "muvera_2048d"][0]

    labels = [
        "pgvector\nFlattened HNSW\n(1.09M rows)",
        "pgvector\nvector(128)[]\n(UNNEST)",
        "pg_maxsim +\nMUVERA-2048d\n(5,183 rows)",
        "pg_maxsim +\nMean-128d\n(5,183 rows)",
    ]
    sizes_mb = [flat["total_size_mb"], unnest["size_mb"], p_muv["size_mb"], p_mean["size_mb"]]
    colors = [C_RED, "#f97316", C_GREEN, C_BLUE]

    bars = ax2.bar(labels, sizes_mb, color=colors, width=0.56, edgecolor="#1e293b", linewidth=0.6)
    for bar, sz in zip(bars, sizes_mb):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, sz + 45,
            f"{sz:,.0f} MB",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0f172a",
        )
    ax2.annotate(
        f"{flat['total_size_mb'] / p_mean['size_mb']:.1f}× smaller!\n({flat['index_build_s']:.0f}s → {p_mean['index_build_s']:.1f}s build)",
        xy=(3, p_mean["size_mb"] + 160), xytext=(1.65, 1320),
        fontsize=8.8, fontweight="bold", color=C_BLUE,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#eff6ff", "ec": C_BLUE, "lw": 1},
        arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 1.3},
    )
    ax2.set_ylim(0, 2380)
    ax2.set_ylabel("Total PostgreSQL Size (MB, Heap + TOAST + Index)")
    ax2.set_title("(b) Storage Footprint on BEIR SciFact (1.09M Tokens)")

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig2_muvera_stage1_recall.png")
    plt.close(fig)


def make_fig3_simd_and_scaling(scale_data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=220)

    # Panel A: Controlled SIMD Speedup (d=64 OmniEVIE and d=128 ColBERT, 500 docs)
    port = scale_data["simd"]["portable_c"]
    avx2 = scale_data["simd"]["avx2_fma_popcnt"]

    groups = [
        "1-bit Hamming\n(d=64)", "int8×int8\n(d=64)", "f32×int8 S3\n(d=64)",
        "1-bit Hamming\n(d=128)", "int8×int8\n(d=128)", "f32×int8 S3\n(d=128)",
    ]
    port_ms = [
        port["omnievie_d64_k128_q20"]["hamming_1bit"]["p50_ms"],
        port["omnievie_d64_k128_q20"]["int8_x_int8"]["p50_ms"],
        port["omnievie_d64_k128_q20"]["f32_x_int8_s3"]["p50_ms"],
        port["colbert_d128_k128_q32"]["hamming_1bit"]["p50_ms"],
        port["colbert_d128_k128_q32"]["int8_x_int8"]["p50_ms"],
        port["colbert_d128_k128_q32"]["f32_x_int8_s3"]["p50_ms"],
    ]
    avx_ms = [
        avx2["omnievie_d64_k128_q20"]["hamming_1bit"]["p50_ms"],
        avx2["omnievie_d64_k128_q20"]["int8_x_int8"]["p50_ms"],
        avx2["omnievie_d64_k128_q20"]["f32_x_int8_s3"]["p50_ms"],
        avx2["colbert_d128_k128_q32"]["hamming_1bit"]["p50_ms"],
        avx2["colbert_d128_k128_q32"]["int8_x_int8"]["p50_ms"],
        avx2["colbert_d128_k128_q32"]["f32_x_int8_s3"]["p50_ms"],
    ]
    x = np.arange(len(groups))
    w = 0.36
    b1 = ax1.bar(x - w / 2, port_ms, width=w, color=C_SLATE, label="Portable C (-O3)")
    b2 = ax1.bar(x + w / 2, avx_ms, width=w, color=C_RED, label="AVX2 + FMA + POPCNT")

    for i, (pm, am) in enumerate(zip(port_ms, avx_ms)):
        spd = pm / am
        ax1.text(x[i] + w / 2, am * 1.15, f"{spd:.1f}×", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_RED)

    # Reference lines for pgvector UNNEST
    un64 = avx2["omnievie_d64_k128_q20"]["pgvector_unnest"]["p50_ms"]
    un128 = avx2["colbert_d128_k128_q32"]["pgvector_unnest"]["p50_ms"]
    ax1.axhline(un64, xmin=0.02, xmax=0.48, color="#7f1d1d", linestyle=":", linewidth=1.4)
    ax1.text(0.05, un64 * 1.07, f"pgvector UNNEST d=64 ({un64:.0f}ms)", fontsize=7.6, color="#7f1d1d", fontweight="bold")
    ax1.axhline(un128, xmin=0.52, xmax=0.98, color="#7f1d1d", linestyle=":", linewidth=1.4)
    ax1.text(3.05, un128 * 1.07, f"pgvector UNNEST d=128 ({un128:.0f}ms)", fontsize=7.6, color="#7f1d1d", fontweight="bold")

    ax1.set_yscale("log")
    ax1.set_ylim(2, 650)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=8.0)
    ax1.set_ylabel("Exact Scan Latency — 500 Docs (ms, log)")
    ax1.set_title("(a) Controlled SIMD Speedup (AVX2+FMA+POPCNT vs -O3)")
    ax1.legend(loc="lower right", fontsize=8.2)

    # Panel B: Corpus Scaling 1K -> 10K -> 50K docs (up to 6.4M vectors)
    sc = scale_data["scaling"]
    ns = [r["n_docs"] for r in sc]
    ax2.plot(ns, [r["latencies"]["fast_500_100"]["p50_ms"] for r in sc], "-o", color=C_GREEN, lw=2.3, ms=7, label="3-Stage Fast (N1=500 → N2=100)")
    ax2.plot(ns, [r["latencies"]["balanced_2000_200"]["p50_ms"] for r in sc], "-s", color=C_BLUE, lw=2.3, ms=7, label="3-Stage Balanced (N1=2000 → N2=200)")
    ns_hi = [r["n_docs"] for r in sc if "high_recall_5000_500" in r["latencies"]]
    ys_hi = [r["latencies"]["high_recall_5000_500"]["p50_ms"] for r in sc if "high_recall_5000_500" in r["latencies"]]
    ax2.plot(ns_hi, ys_hi, "-^", color=C_RED, lw=2.3, ms=7, label="3-Stage High-Recall (N1=5000 → N2=500)")

    for r in sc:
        n = r["n_docs"]
        y_f = r["latencies"]["fast_500_100"]["p50_ms"]
        y_b = r["latencies"]["balanced_2000_200"]["p50_ms"]
        ax2.text(n, y_f - 4.8, f"{y_f:.1f}ms", ha="center", va="top", fontsize=8, fontweight="bold", color=C_GREEN)
        ax2.text(n, y_b + 3.0, f"{y_b:.1f}ms", ha="center", va="bottom", fontsize=8, fontweight="bold", color=C_BLUE)
    for n, y in zip(ns_hi, ys_hi):
        ax2.text(n, y + 3.0, f"{y:.1f}ms", ha="center", va="bottom", fontsize=8, fontweight="bold", color=C_RED)

    ax2.set_xscale("log")
    ax2.set_xticks(ns)
    ax2.set_xticklabels(["1K docs\n(0.13M vecs)", "10K docs\n(1.28M vecs)", "50K docs\n(6.40M vecs)"])
    ax2.set_ylim(0, 112)
    ax2.set_xlabel("Corpus Size (K=128 × d=64 · pgvector 0.8 iterative_scan)")
    ax2.set_ylabel("Median 3-Stage + Localize Latency (ms)")
    ax2.set_title("(b) Sub-Linear Latency Scaling to 6.4M Vectors")
    ax2.legend(loc="upper left", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig3_simd_and_scaling.png")
    plt.close(fig)


def main() -> None:
    scifact = json.loads((RESULTS_DIR / "scifact_results.json").read_text())
    scale_data = json.loads((RESULTS_DIR / "scaling_simd_results.json").read_text())
    make_fig1_pareto(scifact)
    make_fig2_muvera_and_storage(scifact)
    make_fig3_simd_and_scaling(scale_data)
    for p in sorted(RESULTS_DIR.glob("*.png")):
        print(f"Generated {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
