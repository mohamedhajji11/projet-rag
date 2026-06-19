#!/usr/bin/env python3
"""
Benchmark HTML — P4 RAG Hybride Contextualisé
==============================================
Génère un rapport HTML premium complet avec :
  • Dashboard métriques globales (cartes)
  • Tableau comparatif V1–V5 (Precision, MRR, Recall, Latence, RAGAS)
  • Graphiques inline Chart.js (barres latence, grouped precision/MRR, radar)
  • Section RAGAS (si ragas_report.json disponible)
  • Tableau per-question détaillé

Usage :
    python src/evaluation/benchmark.py
    python src/evaluation/benchmark.py --variants v1,v3
    python src/evaluation/benchmark.py --output data/results/benchmark_report.html
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import pandas as pd
except ImportError:
    print("ERROR: pip install pandas")
    sys.exit(1)


# --------------------------------------------------------------------------- #
# Helper
# --------------------------------------------------------------------------- #

def _color_for_score(score: float) -> str:
    if score >= 0.85: return "#4ade80"   # green
    if score >= 0.70: return "#facc15"   # yellow
    if score >= 0.50: return "#fb923c"   # orange
    return "#f87171"                      # red


def _badge(score: float) -> str:
    color = _color_for_score(score)
    label = "Excellent" if score >= 0.85 else ("Bon" if score >= 0.70 else
            ("Acceptable" if score >= 0.50 else "Insuffisant"))
    return f'<span class="badge" style="background:{color};color:#000">{label}</span>'


def _lat_color(ms: float, all_ms: list) -> str:
    if not all_ms: return "#facc15"
    mn, mx = min(all_ms), max(all_ms)
    if mx == mn: return "#facc15"
    ratio = (ms - mn) / (mx - mn)
    if ratio <= 0.33: return "#4ade80"
    if ratio <= 0.66: return "#facc15"
    return "#f87171"


def parse_variants(value: str) -> Optional[List[str]]:
    if not value or value.strip().lower() == "all":
        return None
    return [v.strip() for v in value.split(",") if v.strip()]


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #

def load_eval_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        for alt in [
            Path("data/results/evaluation_complete.csv"),
            Path("data/results/evaluation_results_with_embeddings.csv"),
        ]:
            if alt.exists():
                return pd.read_csv(alt)
        raise FileNotFoundError(f"Evaluation CSV not found at {path}")

    return pd.read_csv(path)


def load_ragas(path: Path) -> Optional[Dict]:
    if path.exists():
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return None


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["precision", "mrr", "recall", "retrieval_time_ms"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return (
        df.groupby("variant", as_index=False)
        .agg(
            queries=("query_id" if "query_id" in df.columns else "query", "count"),
            avg_latency_ms=("retrieval_time_ms", "mean"),
            avg_precision=("precision", "mean"),
            avg_mrr=("mrr", "mean"),
            avg_recall=("recall", "mean"),
        )
        .sort_values("variant")
    )


# --------------------------------------------------------------------------- #
# Chart.js data builders
# --------------------------------------------------------------------------- #

VARIANT_COLORS_JS = {
    "v1": "#4E79A7",
    "v2": "#F28E2B",
    "v3": "#59A14F",
    "v4": "#E15759",
    "v5": "#B07AA1",
}
DEFAULT_JS_COLORS = ["#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#B07AA1"]


def _js_color(var: str, idx: int) -> str:
    return VARIANT_COLORS_JS.get(var, DEFAULT_JS_COLORS[idx % len(DEFAULT_JS_COLORS)])


def build_charts_js(summary: pd.DataFrame, ragas: Optional[Dict]) -> str:
    variants  = list(summary["variant"])
    latencies = [round(float(v), 1) for v in summary["avg_latency_ms"].fillna(0)]
    precision = [round(float(v), 3) for v in summary["avg_precision"].fillna(0)]
    mrr       = [round(float(v), 3) for v in summary["avg_mrr"].fillna(0)]
    recall    = [round(float(v), 3) for v in summary["avg_recall"].fillna(0)]
    bg_colors = [_js_color(v, i) for i, v in enumerate(variants)]
    var_labels = [v.upper() for v in variants]

    # Radar metrics (precision, MRR, recall, speed)
    max_lat = max(latencies) if latencies else 1
    speed   = [round(1 - l / max_lat, 3) for l in latencies]

    radar_datasets = []
    for i, var in enumerate(variants):
        color = _js_color(var, i)
        vals  = [precision[i], mrr[i], recall[i], speed[i]]
        radar_datasets.append(
            f'{{"label":"{var.upper()}","data":{vals},'
            f'"borderColor":"{color}","backgroundColor":"{color}22","borderWidth":2}}'
        )
    radar_datasets_js = "[" + ",".join(radar_datasets) + "]"

    # RAGAS bars (if available)
    ragas_js = ""
    if ragas and ragas.get("by_variant"):
        bv      = ragas["by_variant"]
        r_vars  = sorted(bv.keys())
        r_cols  = [_js_color(v, i) for i, v in enumerate(r_vars)]
        r_lbls  = [v.upper() for v in r_vars]
        metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        m_labels = ["Faithfulness", "Ans. Relevancy", "Ctx Precision", "Ctx Recall"]
        ragas_datasets = []
        for i, var in enumerate(r_vars):
            vals = [round(bv[var].get(m, 0), 3) for m in metrics]
            color = _js_color(var, i)
            ragas_datasets.append(
                f'{{"label":"{var.upper()}","data":{vals},'
                f'"backgroundColor":"{color}cc","borderColor":"{color}","borderWidth":1}}'
            )
        ragas_js = f"""
        // RAGAS chart
        new Chart(document.getElementById('ragasChart'), {{
            type: 'bar',
            data: {{
                labels: {json.dumps(m_labels)},
                datasets: [{",".join(ragas_datasets)}]
            }},
            options: {{
                responsive: true,
                plugins: {{
                    legend: {{ labels: {{ color: '#e0e0e0' }} }},
                    annotation: {{}}
                }},
                scales: {{
                    x: {{ ticks: {{ color: '#e0e0e0' }}, grid: {{ color: '#0f3460' }} }},
                    y: {{ min: 0, max: 1.05, ticks: {{ color: '#e0e0e0' }},
                           grid: {{ color: '#0f3460' }} }}
                }}
            }}
        }});
        """

    return f"""
    // Latency chart
    new Chart(document.getElementById('latencyChart'), {{
        type: 'bar',
        data: {{
            labels: {json.dumps(var_labels)},
            datasets: [{{
                label: 'Latence (ms)',
                data: {latencies},
                backgroundColor: {json.dumps(bg_colors)},
                borderRadius: 6
            }}]
        }},
        options: {{
            responsive: true,
            plugins: {{ legend: {{ display: false }} }},
            scales: {{
                x: {{ ticks: {{ color: '#e0e0e0' }}, grid: {{ color: '#0f3460' }} }},
                y: {{ ticks: {{ color: '#e0e0e0' }}, grid: {{ color: '#0f3460' }} }}
            }}
        }}
    }});

    // Precision/MRR/Recall grouped bar chart
    new Chart(document.getElementById('precisionChart'), {{
        type: 'bar',
        data: {{
            labels: {json.dumps(var_labels)},
            datasets: [
                {{
                    label: 'Precision@K',
                    data: {precision},
                    backgroundColor: '#4E79A7cc',
                    borderColor: '#4E79A7', borderWidth: 1, borderRadius: 4
                }},
                {{
                    label: 'MRR',
                    data: {mrr},
                    backgroundColor: '#59A14Fcc',
                    borderColor: '#59A14F', borderWidth: 1, borderRadius: 4
                }},
                {{
                    label: 'Recall',
                    data: {recall},
                    backgroundColor: '#F28E2Bcc',
                    borderColor: '#F28E2B', borderWidth: 1, borderRadius: 4
                }}
            ]
        }},
        options: {{
            responsive: true,
            plugins: {{ legend: {{ labels: {{ color: '#e0e0e0' }} }} }},
            scales: {{
                x: {{ ticks: {{ color: '#e0e0e0' }}, grid: {{ color: '#0f3460' }} }},
                y: {{ min: 0, max: 1.05, ticks: {{ color: '#e0e0e0' }},
                       grid: {{ color: '#0f3460' }} }}
            }}
        }}
    }});

    // Radar
    new Chart(document.getElementById('radarChart'), {{
        type: 'radar',
        data: {{
            labels: ['Precision', 'MRR', 'Recall', 'Speed'],
            datasets: {radar_datasets_js}
        }},
        options: {{
            responsive: true,
            plugins: {{ legend: {{ labels: {{ color: '#e0e0e0' }} }} }},
            scales: {{
                r: {{
                    min: 0, max: 1,
                    ticks: {{ color: '#e0e0e0', backdropColor: 'transparent' }},
                    grid: {{ color: '#0f3460' }},
                    pointLabels: {{ color: '#e0e0e0', font: {{ size: 11 }} }}
                }}
            }}
        }}
    }});
    {ragas_js}
    """


# --------------------------------------------------------------------------- #
# HTML builder
# --------------------------------------------------------------------------- #

def build_html(
    df_raw: pd.DataFrame,
    summary: pd.DataFrame,
    ragas: Optional[Dict],
    figures_dir: Optional[Path],
) -> str:

    all_lats = list(summary["avg_latency_ms"].fillna(0))
    best_lat_var = summary.loc[summary["avg_latency_ms"].idxmin(), "variant"] if len(summary) else "n/a"
    best_prec_var = summary.loc[summary["avg_precision"].idxmax(), "variant"] if len(summary) else "n/a"
    best_mrr_var  = summary.loc[summary["avg_mrr"].idxmax(), "variant"] if len(summary) else "n/a"
    total_q       = len(df_raw)

    # --- Dashboard cards ---
    def card(icon, label, value, sub=""):
        return f"""
        <div class="card">
            <div class="card-icon">{icon}</div>
            <div class="card-label">{label}</div>
            <div class="card-value">{value}</div>
            {f'<div class="card-sub">{sub}</div>' if sub else ''}
        </div>"""

    cards_html = (
        card("📊", "Questions évaluées", total_q, f"{len(summary)} variantes") +
        card("⚡", "Plus rapide", best_lat_var.upper(),
             f"{summary.loc[summary['variant']==best_lat_var,'avg_latency_ms'].values[0]:.0f} ms") +
        card("🎯", "Meilleure Precision", best_prec_var.upper(),
             f"{summary.loc[summary['variant']==best_prec_var,'avg_precision'].values[0]:.3f}") +
        card("📈", "Meilleur MRR", best_mrr_var.upper(),
             f"{summary.loc[summary['variant']==best_mrr_var,'avg_mrr'].values[0]:.3f}")
    )

    if ragas:
        best_ragas = max(ragas.get("by_variant", {}).items(),
                         key=lambda kv: kv[1].get("ragas_score", 0), default=("n/a", {}))
        cards_html += card("🔬", "Meilleur RAGAS", best_ragas[0].upper(),
                           f"Score: {best_ragas[1].get('ragas_score', 0):.3f}")

    # --- Summary table ---
    def _row(r):
        lat_col = _lat_color(r.avg_latency_ms, all_lats)
        ragas_cells = ""
        if ragas and r.variant in ragas.get("by_variant", {}):
            rv = ragas["by_variant"][r.variant]
            ragas_cells = (
                f'<td style="color:{_color_for_score(rv.get("faithfulness",0))}">'
                f'{rv.get("faithfulness",0):.3f}</td>'
                f'<td style="color:{_color_for_score(rv.get("answer_relevancy",0))}">'
                f'{rv.get("answer_relevancy",0):.3f}</td>'
                f'<td style="color:{_color_for_score(rv.get("context_precision",0))}">'
                f'{rv.get("context_precision",0):.3f}</td>'
                f'<td style="color:{_color_for_score(rv.get("ragas_score",0))}">'
                f'<strong>{rv.get("ragas_score",0):.3f}</strong></td>'
            )
        elif ragas:
            ragas_cells = "<td>—</td><td>—</td><td>—</td><td>—</td>"

        return (
            f'<tr>'
            f'<td><strong>{r.variant.upper()}</strong></td>'
            f'<td>{int(r.queries)}</td>'
            f'<td style="color:{lat_col}"><strong>{r.avg_latency_ms:.1f}</strong></td>'
            f'<td style="color:{_color_for_score(r.avg_precision)}">{r.avg_precision:.3f} {_badge(r.avg_precision)}</td>'
            f'<td style="color:{_color_for_score(r.avg_mrr)}">{r.avg_mrr:.3f}</td>'
            f'<td style="color:{_color_for_score(r.avg_recall)}">{r.avg_recall:.3f}</td>'
            f'{ragas_cells}'
            f'</tr>'
        )

    ragas_th = ""
    if ragas:
        ragas_th = "<th>Faithfulness</th><th>Ans. Relev.</th><th>Ctx Prec.</th><th>RAGAS ▲</th>"

    summary_rows = "".join(_row(r) for r in summary.itertuples())

    # --- Per-question table (max 60 rows) ---
    per_q_rows = ""
    if "query" in df_raw.columns and "variant" in df_raw.columns:
        df_show = df_raw.head(60).copy()
        for col in ["precision", "mrr", "retrieval_time_ms"]:
            if col in df_show.columns:
                df_show[col] = pd.to_numeric(df_show[col], errors="coerce")
        for _, row in df_show.iterrows():
            prec = float(row.get("precision", 0) or 0)
            mrr  = float(row.get("mrr", 0) or 0)
            per_q_rows += (
                f'<tr>'
                f'<td>{row.get("query_id", "")}</td>'
                f'<td class="query-cell">{str(row.get("query", ""))[:80]}</td>'
                f'<td>{str(row.get("variant","")).upper()}</td>'
                f'<td style="color:{_color_for_score(prec)}">{prec:.3f}</td>'
                f'<td style="color:{_color_for_score(mrr)}">{mrr:.3f}</td>'
                f'<td>{float(row.get("retrieval_time_ms", 0) or 0):.0f}</td>'
                f'</tr>'
            )

    # --- RAGAS section ---
    ragas_section = ""
    if ragas:
        overall = ragas.get("overall", {})
        ov_rows = "".join(
            f'<tr><td>{k.replace("_"," ").title()}</td>'
            f'<td style="color:{_color_for_score(v)}">'
            f'<strong>{v:.4f}</strong></td>'
            f'<td>{_badge(v)}</td></tr>'
            for k, v in overall.items()
        )
        ragas_section = f"""
        <section>
            <h2>🔬 Métriques RAGAS (LLM-as-Judge)</h2>
            <p class="method-tag">Méthode : <code>{ragas.get('method','proxy')}</code>
            — Backend : <code>{ragas.get('backend','none')}</code></p>
            <table>
                <thead><tr><th>Métrique</th><th>Score Global</th><th>Qualité</th></tr></thead>
                <tbody>{ov_rows}</tbody>
            </table>
            <div class="chart-container">
                <canvas id="ragasChart"></canvas>
            </div>
        </section>
        """

    # --- Chart.js code ---
    charts_js = build_charts_js(summary, ragas)

    # --- Final HTML ---
    now = datetime.now().strftime("%d/%m/%Y %H:%M")
    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Benchmark RAG — P4 ENSAM</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
/* ===== Reset & Base ===== */
*{{margin:0;padding:0;box-sizing:border-box;}}
body{{
    font-family:'Segoe UI',system-ui,sans-serif;
    background:linear-gradient(135deg,#0f0c29,#302b63,#24243e);
    min-height:100vh;color:#e0e0e0;padding:2rem;
}}
h1{{
    text-align:center;font-size:2rem;font-weight:700;
    background:linear-gradient(90deg,#a78bfa,#60a5fa,#34d399);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
    margin-bottom:.4rem;
}}
.subtitle{{text-align:center;color:#94a3b8;font-size:.95rem;margin-bottom:2rem;}}
section{{
    background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.1);
    border-radius:16px;padding:1.5rem;margin-bottom:1.8rem;
    backdrop-filter:blur(10px);
}}
section h2{{font-size:1.2rem;margin-bottom:1rem;color:#a78bfa;}}
/* ===== Dashboard cards ===== */
.cards{{display:flex;flex-wrap:wrap;gap:1rem;margin-bottom:1.8rem;}}
.card{{
    background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.12);
    border-radius:12px;padding:1.2rem 1.5rem;flex:1;min-width:160px;
    text-align:center;transition:transform .2s;
}}
.card:hover{{transform:translateY(-3px);}}
.card-icon{{font-size:1.8rem;margin-bottom:.3rem;}}
.card-label{{font-size:.75rem;color:#94a3b8;text-transform:uppercase;letter-spacing:.05em;}}
.card-value{{font-size:1.6rem;font-weight:700;color:#a78bfa;margin:.2rem 0;}}
.card-sub{{font-size:.8rem;color:#60a5fa;}}
/* ===== Tables ===== */
table{{width:100%;border-collapse:collapse;font-size:.88rem;}}
th{{background:rgba(167,139,250,.15);color:#a78bfa;font-weight:600;
    padding:.7rem 1rem;text-align:left;border-bottom:2px solid rgba(167,139,250,.3);}}
td{{padding:.55rem 1rem;border-bottom:1px solid rgba(255,255,255,.06);}}
tr:hover td{{background:rgba(255,255,255,.04);}}
.query-cell{{max-width:380px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
             color:#94a3b8;font-size:.82rem;}}
/* ===== Charts ===== */
.charts-grid{{display:grid;grid-template-columns:1fr 1fr;gap:1.5rem;margin-bottom:1.5rem;}}
.chart-container{{
    background:rgba(0,0,0,.3);border-radius:12px;padding:1rem;
    position:relative;height:280px;
}}
.chart-container canvas{{max-height:250px;}}
.chart-container.wide{{grid-column:span 2;height:320px;}}
.chart-container.wide canvas{{max-height:290px;}}
/* ===== Badge ===== */
.badge{{padding:.15rem .55rem;border-radius:20px;font-size:.72rem;font-weight:600;
        margin-left:.3rem;}}
/* ===== Method tag ===== */
.method-tag{{font-size:.82rem;color:#94a3b8;margin-bottom:.8rem;}}
code{{background:rgba(255,255,255,.08);padding:.1rem .35rem;border-radius:4px;
     font-size:.82rem;color:#60a5fa;}}
/* ===== Footer ===== */
footer{{text-align:center;color:#475569;font-size:.8rem;margin-top:2rem;}}
@media(max-width:700px){{
    .charts-grid{{grid-template-columns:1fr;}}
    .chart-container.wide{{grid-column:span 1;}}
}}
</style>
</head>
<body>

<h1>🔬 Benchmark RAG — P4 Hybride Contextualisé</h1>
<p class="subtitle">Étudiant : HAJJI Mohamed (T22002) — Module : IA Agentique — ENSAM &nbsp;|&nbsp; Généré le {now}</p>

<!-- Dashboard cards -->
<div class="cards">
{cards_html}
</div>

<!-- Summary table -->
<section>
    <h2>📋 Tableau Comparatif des Variantes</h2>
    <table>
        <thead>
            <tr>
                <th>Variante</th><th>Queries</th><th>Latence (ms)</th>
                <th>Precision@K</th><th>MRR</th><th>Recall</th>
                {ragas_th}
            </tr>
        </thead>
        <tbody>
            {summary_rows}
        </tbody>
    </table>
</section>

<!-- Charts -->
<section>
    <h2>📊 Visualisations</h2>
    <div class="charts-grid">
        <div class="chart-container">
            <canvas id="latencyChart"></canvas>
        </div>
        <div class="chart-container">
            <canvas id="precisionChart"></canvas>
        </div>
        <div class="chart-container wide">
            <canvas id="radarChart"></canvas>
        </div>
    </div>
</section>

{ragas_section}

<!-- Per-question table -->
<section>
    <h2>🗂️ Détail par Question (aperçu)</h2>
    <table>
        <thead>
            <tr><th>#</th><th>Question</th><th>Variante</th>
                <th>Precision</th><th>MRR</th><th>Latence (ms)</th></tr>
        </thead>
        <tbody>
            {per_q_rows if per_q_rows else '<tr><td colspan="6" style="color:#475569">Aucune donnée par question disponible</td></tr>'}
        </tbody>
    </table>
</section>

<footer>
    P4 RAG Hybride Contextualisé — ENSAM — IA Agentique |
    <a href="ragas_report.json" style="color:#60a5fa">ragas_report.json</a> &nbsp;|&nbsp;
    <a href="figures/visual_report.md" style="color:#60a5fa">visual_report.md</a>
</footer>

<script>
{charts_js}
</script>
</body>
</html>"""

    return html


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate premium benchmark HTML report")
    parser.add_argument("--variants",   default="all", help="v1,v2,v3 or all")
    parser.add_argument("--queries",    default="data/goldset.csv",
                        help="Goldset CSV (unused in report mode, kept for compat)")
    parser.add_argument("--output",     default="data/results/benchmark_report.html",
                        help="HTML output path")
    parser.add_argument("--index-dir",  default="data/index")
    parser.add_argument("--csv-input",  default="data/results/evaluation_complete.csv",
                        help="Pre-computed evaluation CSV (skip live eval if found)")
    parser.add_argument("--csv-output", default="data/results/evaluation_complete.csv",
                        help="CSV output path when running evaluator")
    parser.add_argument("--ragas",      default="data/results/ragas_report.json",
                        help="RAGAS JSON report (optional)")
    parser.add_argument("--figures-dir", default="data/results/figures",
                        help="Directory with pre-generated PNG figures")
    parser.add_argument("--run-eval",   action="store_true",
                        help="Force re-running evaluate_retrieval before building HTML")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- Load or run evaluation CSV ----------------------------------------
    csv_path = Path(args.csv_input)
    if not csv_path.exists():
        for alt in [
            Path("data/results/evaluation_complete.csv"),
            Path("data/results/evaluation_results_with_embeddings.csv"),
        ]:
            if alt.exists():
                csv_path = alt
                break

    if args.run_eval or not csv_path.exists():
        print("▶ Running RetrievalEvaluator...")
        try:
            from evaluate_retrieval import RetrievalEvaluator
            selected = parse_variants(args.variants)
            evaluator = RetrievalEvaluator(
                goldset_path=args.queries,
                index_dir=args.index_dir,
            )
            results = evaluator.run(variants=selected)
            evaluator.save_results(results, args.csv_output)
            csv_path = Path(args.csv_output)
        except Exception as e:
            print(f"⚠ Evaluator failed: {e}")
            if not csv_path.exists():
                print("ERROR: No evaluation CSV available. Run evaluate_retrieval.py first.")
                sys.exit(1)

    df_raw  = load_eval_csv(csv_path)
    print(f"✓ Loaded evaluation CSV: {csv_path} ({len(df_raw)} rows)")

    # Filter variants if specified
    selected = parse_variants(args.variants)
    if selected:
        df_raw = df_raw[df_raw["variant"].isin(selected)]

    for col in ["precision", "mrr", "recall", "retrieval_time_ms"]:
        if col in df_raw.columns:
            df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")

    summary = build_summary(df_raw)

    # ---- Load RAGAS report --------------------------------------------------
    ragas = load_ragas(Path(args.ragas))
    if ragas:
        print(f"✓ Loaded RAGAS report: {args.ragas}")
    else:
        print("  ℹ RAGAS report not found — run: python src/evaluation/ragas_eval.py")

    # ---- Build HTML ---------------------------------------------------------
    figures_dir = Path(args.figures_dir)
    html = build_html(df_raw, summary, ragas, figures_dir if figures_dir.exists() else None)

    out_path.write_text(html, encoding="utf-8")
    print(f"\n✅ Benchmark HTML report: {out_path}")
    print(f"   Open in browser: file:///{out_path.resolve().as_posix()}")


if __name__ == "__main__":
    main()
