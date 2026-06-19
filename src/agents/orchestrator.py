#!/usr/bin/env python3
"""
Orchestrateur A2A (Agent-to-Agent).
Pilote le workflow complet:
User -> Agent Retrieval (via MCP) -> Agent Validation -> Log JSON -> User

Corrections appliquées:
- Extraction correcte des textes sources pour la validation
- Utilisation des textes retournés par le serveur MCP
- Meilleure gestion d'erreurs et logging
"""

import sys
import json
import asyncio
import argparse
from pathlib import Path
from datetime import datetime

# Fix Windows console emoji printing
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Add src to Python path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.agent_retrieval import AgentRetrieval
from src.agents.agent_validation import AgentValidation


class A2AOrchestrator:
    """Orchestrateur A2A pour le workflow RAG complet.

    Coordonne le flux:
    1. Agent Retrieval → interroge le serveur MCP pour obtenir une réponse RAG
    2. Agent Validation → vérifie la fidélité (faithfulness) de la réponse
    3. Sauvegarde → enregistre l'interaction dans les logs
    """

    def __init__(self):
        self.retrieval_agent = AgentRetrieval()
        self.validation_agent = AgentValidation()
        self.index_dir = ROOT / "data" / "index"
        self.results_dir = ROOT / "data" / "results"
        self.results_dir.mkdir(parents=True, exist_ok=True)

    async def process_query(self, query: str, variant: str = "v3"):
        """Traite une question complète avec le workflow A2A.

        Args:
            query: La question de l'utilisateur
            variant: La variante RAG à utiliser (v1-v5)
        """
        print(f"\n{'='*60}")
        print(f"🔄 Début du workflow A2A pour: '{query}'")
        print(f"   Variante: {variant.upper()}")
        print(f"{'='*60}")

        # ─── 1. Retrieval ────────────────────────────────────────────
        print("\n[1] 🕵️ Agent Retrieval: Interrogation du serveur MCP...")
        retrieval_result = await self.retrieval_agent.retrieve_answer(query, variant)

        if "error" in retrieval_result:
            print(f"❌ Erreur Retrieval: {retrieval_result['error']}")
            return retrieval_result

        answer = retrieval_result.get("answer", "")
        sources_info = retrieval_result.get("sources", [])
        metrics = retrieval_result.get("metrics", {})

        print(f"\n✅ Réponse générée ({len(answer)} chars):")
        # Show first 300 chars of answer
        preview = answer[:300] + "..." if len(answer) > 300 else answer
        print(f"   {preview}")

        if sources_info:
            print(f"\n📚 Sources ({len(sources_info)}):")
            for src in sources_info:
                print(f"   [{src.get('rank', '?')}] {src.get('file', 'unknown')} "
                      f"(score: {src.get('score', 0):.4f})")

        # ─── 2. Extract source texts for validation ──────────────────
        print("\n[2] 🔄 Extraction des textes sources pour validation...")

        sources_texts = []
        for src in sources_info:
            text = src.get("text", "")
            if text:
                sources_texts.append(text)
            else:
                # Fallback: try to fetch from ChromaDB directly
                chunk_id = src.get("chunk_id", "")
                if chunk_id:
                    fetched_text = self._fetch_chunk_text(chunk_id)
                    if fetched_text:
                        sources_texts.append(fetched_text)

        print(f"   → {len(sources_texts)} textes sources extraits")

        if not sources_texts:
            print("   ⚠ Aucun texte source disponible pour la validation")

        # ─── 3. Validation ───────────────────────────────────────────
        print("\n[3] ⚖️ Agent Validation: Vérification de la faithfulness...")

        val_result = self.validation_agent.validate(query, answer, sources_texts)

        status = val_result.get("status", "UNKNOWN")
        justification = val_result.get("justification", "N/A")
        val_time = val_result.get("validation_time_ms", 0)

        if status == "PASS":
            print(f"\n✅ VALIDATION RÉUSSIE: La réponse est fidèle aux sources.")
        elif status == "FAIL":
            print(f"\n❌ VALIDATION ÉCHOUÉE: Hallucination détectée.")
        else:
            print(f"\n⚠ VALIDATION INDÉTERMINÉE: Statut = {status}")

        print(f"   Justification: {justification}")
        print(f"   Temps de validation: {val_time:.0f}ms")

        # ─── 4. Save interaction ─────────────────────────────────────
        print("\n[4] 💾 Sauvegarde dans les logs...")

        interaction = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "variant": variant,
            "answer": answer,
            "sources": [
                {"file": s.get("file"), "rank": s.get("rank"), "score": s.get("score")}
                for s in sources_info
            ],
            "validation": {
                "status": status,
                "justification": justification,
                "validation_time_ms": val_time,
            },
            "metrics": metrics,
        }

        log_file = self.results_dir / "a2a_session_logs.jsonl"
        try:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(interaction, ensure_ascii=False) + "\n")
            print(f"   ✓ Interaction sauvegardée dans {log_file.name}")
        except Exception as e:
            print(f"   ⚠ Erreur sauvegarde: {e}")

        # ─── Summary ─────────────────────────────────────────────────
        print(f"\n{'='*60}")
        print(f"📋 Résumé du workflow A2A")
        print(f"{'='*60}")
        print(f"   Question:    {query}")
        print(f"   Variante:    {variant.upper()}")
        print(f"   Sources:     {len(sources_info)}")
        print(f"   Validation:  {status}")
        print(f"{'='*60}\n")

        return interaction

    def _fetch_chunk_text(self, chunk_id: str) -> str:
        """Fetch chunk text from ChromaDB by chunk_id.

        Fallback used when the MCP server response doesn't include
        the full text for a source.

        Args:
            chunk_id: The chunk identifier

        Returns:
            The chunk text, or empty string if not found
        """
        try:
            import chromadb
            chromadb_path = self.index_dir / "chromadb"
            if not chromadb_path.exists():
                return ""
            client = chromadb.PersistentClient(path=str(chromadb_path))
            collection = client.get_collection(name="rag_corpus")
            result = collection.get(ids=[chunk_id], include=["documents"])
            if result and result["documents"] and len(result["documents"]) > 0:
                return result["documents"][0]
        except Exception:
            pass
        return ""


def main():
    parser = argparse.ArgumentParser(
        description="A2A Orchestrator — Workflow RAG complet",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/agents/orchestrator.py "Qu'est-ce que le RAG ?"
  python src/agents/orchestrator.py "Comment fonctionne BM25 ?" --variant v1
  python src/agents/orchestrator.py "Expliquer l'attention" --variant v4
        """
    )
    parser.add_argument("query", help="Question à poser")
    parser.add_argument("--variant", default="v3",
                        help="Variante RAG: v1, v2, v3, v4, v5 (défaut: v3)")
    args = parser.parse_args()

    orchestrator = A2AOrchestrator()
    asyncio.run(orchestrator.process_query(args.query, args.variant))


if __name__ == "__main__":
    main()
