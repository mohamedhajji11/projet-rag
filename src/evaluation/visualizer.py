#!/usr/bin/env python3
"""
Visualizer — P4 RAG Hybride Contextualisé
==========================================
Génère 5 types de graphiques à partir du CSV d'évaluation :

  1. latency_comparison.png      — Barres latence (échelle log si nécessaire)
  2. precision_recall_mrr.png   — Barres groupées (Precision, Recall, MRR)
  3. radar_chart.png             — Radar des métriques par variante
  4. latency_distribution.png   — Boxplot / scatter latence par variante
  5. score_heatmap.png           — Heatmap métriques × variantes
  6. ragas_metrics.png           — Barres RAGAS si ragas_report.json disponible

Usage :
    python src/evaluation/visualizer.py
    python src/evaluation/visualizer.py --input data/results/evaluation_complete.csv
    python src/evaluation/visualizer.py --input data/results/evaluation_complete.csv \\
                                         --ragas  data/results/ragas_report.json \\
                                         --output data/results/figures
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Palette & style
# --------------------------------------------------------------------------- #

VARIANT_COLORS = {
    "v1": "#4E79A7",
    "v2": "#F28E2B",
    "v3": "#59A14F",
    "v4": "#E15759",
    "v5": "#B07AA1",
}
DEFAULT_COLORS = ["#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#B07AA1",
                  "#76B7B2", "#EDC948", "#FF9DA7", "#9C755F", "#BAB0AC"]

plt.rcParams.update({
    "figure.facecolor": "#1a1a2e",
    "axes.facecolor":   "#16213e",
    "axes.edgecolor":   "#0f3460",
    "axes.labelcolor":  "#e0e0e0",
    "xtick.color":      "#e0e0e0",
    "ytick.color":      "#e0e0e0",
    "text.color":       "#e0e0e0",
    "grid.color":       "#0f3460",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "font.family":      "DejaVu Sans",
    "font.size":        10,
    "axes.titlesize":   12,
    "axes.titleweight": "bold",
    "legend.facecolor": "#1a1a2e",
    "legend.edgecolor": "#0f3460",
})


def _colors(variants: List[str]) -> List[str]:
    return [VARIANT_COLORS.get(v, DEFAULT_COLORS[i % len(DEFAULT_COLORS)])
            for i, v in enumerate(variants)]


def _save(fig: plt.Figure, path: Path, dpi: int = 150) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✓ {path.name}")


# --------------------------------------------------------------------------- #
# 1. Latency Comparison (bar + log scale if spread > 10×)
# --------------------------------------------------------------------------- #

def plot_latency(summary: pd.DataFrame, out_dir: Path) -> None:
    variants = list(summary["variant"])
    latencies = list(summary["latency_ms"])
    colors = _colors(variants)

    use_log = max(latencies) / max(min(latencies), 0.1) > 10

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(variants, latencies, color=colors, width=0.55, zorder=3)

    if use_log:
        ax.set_yscale("log")
        ax.set_ylabel("Latence (ms) — échelle log")
    else:
        ax.set_ylabel("Latence (ms)")

    for bar, val in zip(bars, latencies):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.05,
                f"{val:.0f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_title("⚡ Comparaison Latence de Retrieval par Variante", pad=12)
    ax.set_xlabel("Variante")
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout()
    _save(fig, out_dir / "latency_comparison.png")


# --------------------------------------------------------------------------- #
# 2. Precision / Recall / MRR — Grouped Bars
# --------------------------------------------------------------------------- #

def plot_precision_recall_mrr(summary: pd.DataFrame, out_dir: Path) -> None:
    variants = list(summary["variant"])
    metrics  = ["precision", "mrr", "recall"]
    labels   = ["Precision@K", "MRR", "Recall"]
    metric_colors = ["#4E79A7", "#59A14F", "#F28E2B"]

    x = np.arange(len(variants))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))

    for i, (metric, label, color) in enumerate(zip(metrics, labels, metric_colors)):
        vals = summary[metric].fillna(0).tolist() if metric in summary.columns else [0]*len(variants)
        offset = (i - 1) * width
        bars = ax.bar(x + offset, vals, width, label=label, color=color, zorder=3, alpha=0.9)
        for bar, v in zip(bars, vals):
            if v > 0.01:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([v.upper() for v in variants])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score (0–1)")
    ax.set_title("📊 Precision, Recall et MRR par Variante", pad=12)
    ax.legend(loc="upper right")
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout()
    _save(fig, out_dir / "precision_recall_mrr.png")


# --------------------------------------------------------------------------- #
# 3. Radar Chart (correct for N metrics)
# --------------------------------------------------------------------------- #

def plot_radar(summary: pd.DataFrame, out_dir: Path) -> None:
    metrics = ["precision", "mrr", "recall", "latency_norm"]
    labels  = ["Precision", "MRR", "Recall", "Speed\n(1-norm)"]

    # Normalize latency: 1 = fastest, 0 = slowest
    max_lat = summary["latency_ms"].max()
    min_lat = summary["latency_ms"].min()
    spread  = max_lat - min_lat
    summary = summary.copy()
    summary["latency_norm"] = (
        (max_lat - summary["latency_ms"]) / spread if spread > 0 else 0.5
    )

    N = len(labels)
    angles = np.linspace(0, 2 * math.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    ax.set_facecolor("#16213e")

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], size=7)
    ax.grid(color="#0f3460", linestyle="--", linewidth=0.8)

    variants = list(summary["variant"])
    colors   = _colors(variants)

    for (_, row), color in zip(summary.iterrows(), colors):
        vals = [float(row.get(m, 0) or 0) for m in metrics]
        vals += vals[:1]
        ax.plot(angles, vals, color=color, linewidth=2, label=row["variant"].upper())
        ax.fill(angles, vals, color=color, alpha=0.12)

    ax.set_title("🕸️ Radar — Métriques de Performance par Variante",
                 pad=20, size=12, weight="bold")
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)
    fig.tight_layout()
    _save(fig, out_dir / "radar_chart.png")


# --------------------------------------------------------------------------- #
# 4. Latency Distribution (boxplot per variant if multiple runs, else scatter)
# --------------------------------------------------------------------------- #

def plot_latency_distribution(df_raw: pd.DataFrame, out_dir: Path) -> None:
    """
    If the CSV has per-query rows, show the distribution of latencies.
    """
    if "retrieval_time_ms" not in df_raw.columns or "variant" not in df_raw.columns:
        return

    df_raw = df_raw.copy()
    df_raw["retrieval_time_ms"] = pd.to_numeric(df_raw["retrieval_time_ms"], errors="coerce")

    variants = sorted(df_raw["variant"].dropna().unique())
    groups   = [df_raw[df_raw["variant"] == v]["retrieval_time_ms"].dropna().tolist()
                for v in variants]
    colors   = _colors(variants)

    fig, ax = plt.subplots(figsize=(9, 5))

    if all(len(g) > 1 for g in groups):
        bp = ax.boxplot(groups, patch_artist=True, notch=False,
                        medianprops=dict(color="white", linewidth=2))
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        for whisker in bp["whiskers"]:
            whisker.set(color="#e0e0e0", linewidth=1.2)
        for cap in bp["caps"]:
            cap.set(color="#e0e0e0", linewidth=1.2)
        for flier in bp["fliers"]:
            flier.set(markerfacecolor="#e0e0e0", markersize=4, alpha=0.5)
    else:
        for i, (vals, color) in enumerate(zip(groups, colors), 1):
            ax.scatter([i] * len(vals), vals, color=color, s=60, alpha=0.8, zorder=3)

    ax.set_xticks(range(1, len(variants) + 1))
    ax.set_xticklabels([v.upper() for v in variants])
    ax.set_ylabel("Latence (ms)")
    ax.set_title("📦 Distribution des Latences par Variante", pad=12)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)

    patches = [mpatches.Patch(color=c, label=v.upper()) for v, c in zip(variants, colors)]
    ax.legend(handles=patches, loc="upper right", fontsize=9)

    fig.tight_layout()
    _save(fig, out_dir / "latency_distribution.png")


# --------------------------------------------------------------------------- #
# 5. Score Heatmap (métriques × variantes)
# --------------------------------------------------------------------------- #

def plot_heatmap(summary: pd.DataFrame, out_dir: Path) -> None:
    metrics  = ["precision", "mrr", "recall"]
    existing = [m for m in metrics if m in summary.columns]
    if not existing:
        return

    variants = list(summary["variant"])
    data = summary[existing].fillna(0).values.T  # shape: (n_metrics, n_variants)

    fig, ax = plt.subplots(figsize=(max(6, len(variants) * 1.4), 3.5))
    im = ax.imshow(data, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(variants)))
    ax.set_xticklabels([v.upper() for v in variants], fontsize=10)
    ax.set_yticks(range(len(existing)))
    ax.set_yticklabels([m.replace("_", " ").title() for m in existing], fontsize=10)

    for i in range(len(existing)):
        for j in range(len(variants)):
            val = data[i, j]
            text_color = "black" if 0.35 < val < 0.75 else "white"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=10, fontweight="bold", color=text_color)

    plt.colorbar(im, ax=ax, label="Score (0–1)", pad=0.02)
    ax.set_title("🌡️ Heatmap — Métriques × Variantes", pad=12)
    fig.tight_layout()
    _save(fig, out_dir / "score_heatmap.png")


# --------------------------------------------------------------------------- #
# 6. RAGAS metrics bar chart (if ragas_report.json available)
# --------------------------------------------------------------------------- #

def plot_ragas(ragas_path: Path, out_dir: Path) -> None:
    if not ragas_path.exists():
        return

    try:
        with open(ragas_path, encoding="utf-8") as f:
            report = json.load(f)
    except Exception as e:
        print(f"  ⚠ Cannot read RAGAS report: {e}")
        return

    by_variant = report.get("by_variant", {})
    if not by_variant:
        return

    ragas_metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    metric_labels = ["Faithfulness", "Ans. Relevancy", "Ctx Precision", "Ctx Recall"]
    variants = sorted(by_variant.keys())
    colors   = _colors(variants)

    x     = np.arange(len(ragas_metrics))
    width = 0.8 / max(len(variants), 1)
    fig, ax = plt.subplots(figsize=(10, 5))

    for i, (var, color) in enumerate(zip(variants, colors)):
        vals = [by_variant[var].get(m, 0) for m in ragas_metrics]
        offset = (i - len(variants) / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width * 0.9, label=var.upper(),
                      color=color, zorder=3, alpha=0.9)
        for bar, v in zip(bars, vals):
            if v > 0.02:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=7)

    # Threshold lines
    for thresh, lbl in [(0.78, "Seuil Faithfulness"), (0.80, "Seuil Relevancy")]:
        ax.axhline(thresh, color="#FFD700", linestyle=":", linewidth=1.2, alpha=0.7)
        ax.text(len(ragas_metrics) - 0.1, thresh + 0.01, lbl, color="#FFD700", fontsize=7, ha="right")

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score RAGAS (0–1)")
    ax.set_title("🔬 Métriques RAGAS par Variante — LLM-as-Judge", pad=12)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout()
    _save(fig, out_dir / "ragas_metrics.png")


# --------------------------------------------------------------------------- #
# Markdown summary with embedded figures
# --------------------------------------------------------------------------- #

def write_visual_report(out_dir: Path, figures: List[str]) -> None:
    lines = [
        "# Rapport Visuel — P4 RAG Hybride Contextualisé",
        "",
        "> Graphiques générés automatiquement par `src/evaluation/visualizer.py`",
        "",
    ]
    titles = {
        "latency_comparison.png":    "## ⚡ 1. Comparaison des Latences",
        "precision_recall_mrr.png":  "## 📊 2. Precision, Recall et MRR",
        "radar_chart.png":           "## 🕸️ 3. Radar — Vue d'Ensemble",
        "latency_distribution.png":  "## 📦 4. Distribution des Latences",
        "score_heatmap.png":         "## 🌡️ 5. Heatmap des Métriques",
        "ragas_metrics.png":         "## 🔬 6. Métriques RAGAS",
    }
    for fname in figures:
        if (out_dir / fname).exists():
            title = titles.get(fname, f"## {fname}")
            lines += [title, "", f"![{fname}]({fname})", ""]

    lines += [
        "---",
        "*Projet P4 — IA Agentique — ENSAM — HAJJI Mohamed (T22002)*",
    ]
    report_path = out_dir / "visual_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  ✓ visual_report.md")


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #

def prepare_summary(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["precision", "mrr", "recall", "retrieval_time_ms"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return (
        df.groupby("variant", as_index=False)
        .agg(
            latency_ms=("retrieval_time_ms", "mean"),
            precision=("precision", "mean"),
            mrr=("mrr", "mean"),
            recall=("recall", "mean"),
        )
        .sort_values("variant")
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evaluation figures")
    parser.add_argument("--input",  default="data/results/evaluation_complete.csv",
                        help="Input evaluation CSV")
    parser.add_argument("--ragas",  default="data/results/ragas_report.json",
                        help="RAGAS report JSON (optional)")
    parser.add_argument("--output", default="data/results/figures",
                        help="Output figures directory")
    args = parser.parse_args()

    in_path  = Path(args.input)
    out_dir  = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Try fallback CSV paths
    if not in_path.exists():
        for alt in [
            Path("data/results/evaluation_results_with_embeddings.csv"),
            Path("data/results/evaluation_complete.csv"),
        ]:
            if alt.exists():
                in_path = alt
                break

    if not in_path.exists():
        print(f"ERROR: Input CSV not found: {in_path}")
        print("Run: python evaluate_retrieval.py first")
        return

    df_raw  = pd.read_csv(in_path)
    summary = prepare_summary(df_raw.copy())

    print(f"\n✓ Loaded {len(df_raw)} rows, {len(summary)} variants: {list(summary['variant'])}")
    print(f"📁 Output directory: {out_dir}\n")

    figures_generated: List[str] = []

    print("Generating figures...")

    plot_latency(summary, out_dir)
    figures_generated.append("latency_comparison.png")

    plot_precision_recall_mrr(summary, out_dir)
    figures_generated.append("precision_recall_mrr.png")

    plot_radar(summary, out_dir)
    figures_generated.append("radar_chart.png")

    plot_latency_distribution(df_raw, out_dir)
    figures_generated.append("latency_distribution.png")

    plot_heatmap(summary, out_dir)
    figures_generated.append("score_heatmap.png")

    ragas_path = Path(args.ragas)
    if ragas_path.exists():
        plot_ragas(ragas_path, out_dir)
        figures_generated.append("ragas_metrics.png")
    else:
        print(f"  ℹ RAGAS chart skipped (no file at {ragas_path})")

    write_visual_report(out_dir, figures_generated)

    print(f"\n✅ {len(figures_generated)} figures generated in: {out_dir}")


if __name__ == "__main__":
    main()
