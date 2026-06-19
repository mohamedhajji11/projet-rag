"""
clean_corpus.py — Phase 2 : Nettoyage du corpus PDF
Projet P4 RAG (HAJJI Mohamed T22002)

Usage:
    python src/ingestion/clean_corpus.py
    python src/ingestion/clean_corpus.py --input corpus/raw --output corpus/cleaned
    python src/ingestion/clean_corpus.py --report  # affiche le rapport détaillé
"""

import os
import re
import sys
import json
import argparse
import unicodedata
from pathlib import Path
from dataclasses import dataclass, asdict

# Vérification dépendances
try:
    import fitz  # PyMuPDF
except ImportError:
    sys.exit("[ERR] PyMuPDF non installé : pip install pymupdf")

try:
    from rich.console import Console
    from rich.table import Table
    from rich.progress import track
    console = Console()
except ImportError:
    class Console:
        def print(self, *a, **k): print(*a)
    console = Console()
    def track(it, description=""): return it

# ─── Chemins par défaut ───────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT  = ROOT / "corpus" / "raw"
DEFAULT_OUTPUT = ROOT / "corpus" / "cleaned"
LOG_PATH       = ROOT / "logs" / "clean_corpus.json"

# ─── Type de document (détection automatique) ─────────────────────────────────
DOC_TYPES = {
    "cours":   ["cours", "chapitre", "introduction", "théorie", "leçon", "module"],
    "td":      ["td ", "travaux dirigés", "exercice", "exercices", "tp ", "travaux pratiques"],
    "examen":  ["examen", "contrôle", "devoir", "ds ", "cc ", "partiel", "épreuve"],
}

@dataclass
class DocMetadata:
    filename: str
    doc_type: str       # cours | td | examen | inconnu
    n_pages: int
    n_chars_raw: int
    n_chars_cleaned: int
    reduction_pct: float
    warnings: list


def detect_doc_type(text: str, filename: str) -> str:
    """Détecte le type de document à partir du contenu et du nom de fichier."""
    combined = (text[:2000] + filename).lower()
    for doc_type, keywords in DOC_TYPES.items():
        if any(kw in combined for kw in keywords):
            return doc_type
    return "inconnu"


def extract_text_from_pdf(pdf_path: Path) -> tuple[str, int]:
    """Extrait le texte brut d'un PDF avec PyMuPDF."""
    doc = fitz.open(str(pdf_path))
    pages_text = []
    for page in doc:
        pages_text.append(page.get_text("text"))
    doc.close()
    return "\n".join(pages_text), len(pages_text)


def clean_text(raw_text: str) -> str:
    """
    Pipeline de nettoyage du texte extrait :
    1. Normalisation Unicode (NFD → NFC)
    2. Suppression des en-têtes/pieds de page répétitifs
    3. Suppression des numéros de page isolés
    4. Nettoyage des lignes parasites courtes
    5. Normalisation des espaces et sauts de ligne
    6. Correction des tirets de coupure de mots
    """
    # 1. Normalisation Unicode
    text = unicodedata.normalize("NFC", raw_text)

    # 2. Suppression des numéros de page isolés (ligne = chiffre seul)
    text = re.sub(r"^\s*\d{1,3}\s*$", "", text, flags=re.MULTILINE)

    # 3. Suppression des en-têtes/pieds répétitifs courants
    #    (ENSAM, université, année universitaire, etc.)
    header_patterns = [
        r"(?i)ensam\s+meknès?",
        r"(?i)école\s+nationale\s+supérieure\s+d.arts\s+et\s+métiers",
        r"(?i)année\s+universitaire\s+\d{4}[-/]\d{2,4}",
        r"(?i)cours\s+préparé\s+par\s*:.*",
        r"(?i)prof(esseur)?\s*:?\s*[A-ZÀÂÉÈÊÙÎÔ][a-zA-ZÀ-ÿ\s]{2,40}",
        r"(?i)page\s+\d+\s*(sur|/|of)\s*\d+",
        r"(?i)©\s*\d{4}.*",
        r"(?i)tous\s+droits\s+réservés.*",
        r"\f",  # form feed
    ]
    for pattern in header_patterns:
        text = re.sub(pattern, "", text)

    # 4. Suppression des lignes très courtes répétitives (artefacts PDF)
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        # Conserver si la ligne a du contenu significatif (> 3 chars)
        # ou si c'est une ligne mathématique/formule courte utile
        if len(stripped) > 3 or re.match(r"^[\d\s\+\-\=\*\/\(\)\.\,]+$", stripped):
            cleaned_lines.append(stripped)

    text = "\n".join(cleaned_lines)

    # 5. Correction des mots coupés en fin de ligne (tiret de coupure)
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)

    # 6. Normalisation des espaces multiples et sauts de ligne excessifs
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 7. Nettoyage des caractères de contrôle (sauf \n et \t)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    return text.strip()


def process_file(input_path: Path, output_dir: Path) -> DocMetadata:
    """Traite un seul fichier PDF et sauvegarde le texte nettoyé."""
    warnings = []

    # Extraction texte brut
    try:
        raw_text, n_pages = extract_text_from_pdf(input_path)
    except Exception as e:
        warnings.append(f"Erreur extraction : {e}")
        return DocMetadata(input_path.name, "erreur", 0, 0, 0, 0.0, warnings)

    if len(raw_text) < 100:
        warnings.append("PDF potentiellement scanné (OCR requis) ou vide.")

    n_chars_raw = len(raw_text)

    # Nettoyage
    cleaned_text = clean_text(raw_text)
    n_chars_cleaned = len(cleaned_text)
    reduction_pct = (1 - n_chars_cleaned / max(n_chars_raw, 1)) * 100

    # Détection du type de document
    doc_type = detect_doc_type(cleaned_text, input_path.stem)

    # Sauvegarde du texte nettoyé
    output_path = output_dir / (input_path.stem + ".txt")
    output_path.write_text(cleaned_text, encoding="utf-8")

    # Sauvegarde des métadonnées JSON associées
    meta_path = output_dir / (input_path.stem + "_meta.json")
    meta = {
        "source_file": input_path.name,
        "doc_type": doc_type,
        "n_pages": n_pages,
        "n_chars_raw": n_chars_raw,
        "n_chars_cleaned": n_chars_cleaned,
        "reduction_pct": round(reduction_pct, 1),
        "warnings": warnings,
        "output_file": output_path.name,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return DocMetadata(
        filename=input_path.name,
        doc_type=doc_type,
        n_pages=n_pages,
        n_chars_raw=n_chars_raw,
        n_chars_cleaned=n_chars_cleaned,
        reduction_pct=round(reduction_pct, 1),
        warnings=warnings,
    )


def print_report(results: list[DocMetadata]):
    """Affiche un rapport de nettoyage formaté."""
    table = Table(title="Rapport de Nettoyage du Corpus", show_lines=True)
    table.add_column("Fichier", style="cyan", max_width=30)
    table.add_column("Type", style="magenta")
    table.add_column("Pages", justify="right")
    table.add_column("Chars brut", justify="right")
    table.add_column("Chars net", justify="right")
    table.add_column("Réduction", justify="right")
    table.add_column("Warnings", style="yellow")

    for r in results:
        color = "green" if r.reduction_pct < 30 else "yellow" if r.reduction_pct < 50 else "red"
        table.add_row(
            r.filename[:28],
            r.doc_type,
            str(r.n_pages),
            f"{r.n_chars_raw:,}",
            f"{r.n_chars_cleaned:,}",
            f"[{color}]{r.reduction_pct:.1f}%[/{color}]",
            "; ".join(r.warnings)[:40] if r.warnings else "—",
        )

    console.print(table)

    # Statistiques globales
    total_docs  = len(results)
    type_counts = {}
    for r in results:
        type_counts[r.doc_type] = type_counts.get(r.doc_type, 0) + 1

    console.print(f"\n[bold]Résumé :[/bold]")
    console.print(f"  Total documents traités : {total_docs}")
    for t, c in type_counts.items():
        console.print(f"  {t.capitalize():12} : {c} document(s)")
    total_chars = sum(r.n_chars_cleaned for r in results)
    console.print(f"  Total caractères nets   : {total_chars:,}")
    console.print(f"  Estimation tokens ~     : {total_chars // 4:,} tokens (÷4)")


def main():
    parser = argparse.ArgumentParser(description="Nettoyage du corpus PDF — Projet P4 RAG")
    parser.add_argument("--input",  default=str(DEFAULT_INPUT),  help="Dossier source des PDF")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Dossier de sortie .txt")
    parser.add_argument("--report", action="store_true", help="Afficher rapport détaillé")
    args = parser.parse_args()

    input_dir  = Path(args.input)
    output_dir = Path(args.output)

    if not input_dir.exists():
        console.print(f"[red]Dossier source introuvable : {input_dir}[/red]")
        console.print(f"Placez vos PDF dans : {input_dir}")
        input_dir.mkdir(parents=True, exist_ok=True)
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Trouver tous les PDF
    pdf_files = list(input_dir.glob("**/*.pdf")) + list(input_dir.glob("**/*.PDF"))
    txt_files = list(input_dir.glob("**/*.txt"))
    all_files = pdf_files + txt_files

    if not all_files:
        console.print(f"[yellow]Aucun fichier PDF/TXT trouvé dans {input_dir}[/yellow]")
        sys.exit(0)

    console.print(f"\n[bold cyan]Traitement de {len(all_files)} fichier(s)...[/bold cyan]\n")

    results = []
    for file_path in track(all_files, description="Nettoyage..."):
        if file_path.suffix.lower() == ".pdf":
            meta = process_file(file_path, output_dir)
        else:
            # Pour les .txt : copie nettoyée directement
            raw = file_path.read_text(encoding="utf-8", errors="replace")
            cleaned = clean_text(raw)
            out = output_dir / file_path.name
            out.write_text(cleaned, encoding="utf-8")
            meta = DocMetadata(file_path.name, detect_doc_type(cleaned, file_path.stem),
                               1, len(raw), len(cleaned),
                               round((1 - len(cleaned)/max(len(raw),1))*100, 1), [])
        results.append(meta)

    # Sauvegarde log JSON global
    log_data = [asdict(r) for r in results]
    LOG_PATH.write_text(json.dumps(log_data, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.report or True:  # toujours afficher
        print_report(results)

    console.print(f"\n[green]✓ Textes nettoyés sauvegardés dans : {output_dir}[/green]")
    console.print(f"[green]✓ Log : {LOG_PATH}[/green]")


if __name__ == "__main__":
    main()
