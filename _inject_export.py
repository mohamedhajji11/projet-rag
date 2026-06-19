"""Inject export endpoint into app.py"""
import pathlib

export_code = """

# ============================================================================
# Export Results API
# ============================================================================

class ExportRequest(BaseModel):
    format: str = "json"
    question: str = ""
    results: list = []


@app.post("/api/export")
async def export_results(request: ExportRequest):
    \"\"\"Export single or multi-variant results as JSON, CSV, or Markdown.\"\"\"
    from fastapi.responses import Response
    import csv as csv_module, io, json as _json

    fmt = request.format.lower().strip()
    results = request.results
    question = request.question
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    if not results:
        raise HTTPException(status_code=400, detail="Aucun resultat a exporter")

    if fmt == "json":
        payload = {"question": question, "exported_at": datetime.now().isoformat(),
                   "model": _active_model, "results": results}
        return Response(content=_json.dumps(payload, ensure_ascii=False, indent=2),
                        media_type="application/json",
                        headers={"Content-Disposition": f"attachment; filename=rag_export_{ts}.json"})

    elif fmt == "csv":
        buf = io.StringIO()
        w = csv_module.writer(buf)
        w.writerow(["question","variant","answer","total_ms","retrieval_ms","generation_ms","chunks"])
        for r in results:
            m = r.get("metrics", {})
            w.writerow([question, r.get("variant",""), r.get("answer","").replace("\\n"," "),
                        m.get("total_time_ms",""), m.get("retrieval_time_ms",""),
                        m.get("generation_time_ms",""), len(r.get("chunks",[]))])
        return Response(content=buf.getvalue(), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f"attachment; filename=rag_export_{ts}.csv"})

    elif fmt == "markdown":
        lines = ["# Export RAG — P4 RAG Hybride Contextualise", "",
                 f"**Question :** {question}", f"**Modele LLM :** `{_active_model}`",
                 f"**Date :** {datetime.now().strftime('%d/%m/%Y %H:%M')}", "", "---", ""]
        for r in results:
            m = r.get("metrics", {})
            lines += [f"## {r.get('variant','').upper()}", "",
                      f"**Latence :** {m.get('total_time_ms',0):.0f} ms | "
                      f"**Retrieval :** {m.get('retrieval_time_ms',0):.0f} ms | "
                      f"**Generation :** {m.get('generation_time_ms',0):.0f} ms", "",
                      "### Reponse", "", r.get("answer","_Pas de reponse_"), ""]
            chunks = r.get("chunks", [])
            if chunks:
                lines += ["### Sources", "", "| # | Fichier | Score |", "|---|---------|-------|"]
                for i, c in enumerate(chunks[:5], 1):
                    lines.append(f"| {i} | {c.get('source_file','?')} | {c.get('score',0):.4f} |")
                lines.append("")
            lines += ["---", ""]
        lines.append("*P4 RAG Hybride — ENSAM — HAJJI Mohamed (T22002)*")
        return Response(content="\\n".join(lines), media_type="text/markdown; charset=utf-8",
                        headers={"Content-Disposition": f"attachment; filename=rag_export_{ts}.md"})

    raise HTTPException(status_code=400, detail=f"Format non supporte: {fmt}. Utilisez: json, csv, markdown")

"""

p = pathlib.Path("app.py")
src = p.read_text(encoding="utf-8")

marker = "# ============================================================================\n# Dynamic Corpus Management API"
if "/api/export" in src:
    print("Export endpoint already exists — skipping")
else:
    src = src.replace(marker, export_code + marker)
    p.write_text(src, encoding="utf-8")
    print(f"Done — export endpoint added. Lines: {len(src.splitlines())}")
