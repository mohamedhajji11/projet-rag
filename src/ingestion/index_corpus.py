#!/usr/bin/env python3
"""Contextual corpus indexer for the ENSAM hybrid RAG project.

This script builds three artifacts from `data/corpus/`:
- a BM25 index for lexical retrieval compatibility,
- a SQLite metadata store,
- a persistent ChromaDB collection containing contextualized chunks embedded
  locally with `nomic-embed-text` via Ollama.

For each chunk, the script first asks `llama3.2` through Ollama to generate a
single context sentence derived from the full document, then stores the final
chunk as:

    CONTEXTE: <sentence>

    CONTENU: <original chunk text>

The resulting ChromaDB collection is ready for dense semantic retrieval.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import re
import shutil
import sqlite3
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz  # type: ignore
    except ImportError as exc:
        print(f"ERROR: Missing dependency: {exc}")
        print("Install: pip install pymupdf")
        sys.exit(1)

try:
    import ollama
except ImportError as exc:
    print(f"ERROR: Missing dependency: {exc}")
    print("Install: pip install ollama")
    sys.exit(1)

try:
    from rank_bm25 import BM25Okapi
except ImportError as exc:
    print(f"ERROR: Missing dependency: {exc}")
    print("Install: pip install rank-bm25")
    sys.exit(1)

try:
    from langchain_core.documents import Document as LangChainDocument
except ImportError:
    try:
        from langchain.schema import Document as LangChainDocument
    except ImportError:
        LangChainDocument = None

try:
    import chromadb
except ImportError as exc:
    print(f"ERROR: Missing dependency: {exc}")
    print("Install: pip install chromadb")
    sys.exit(1)

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    except ImportError:
        class RecursiveCharacterTextSplitter:
            def __init__(
                self,
                chunk_size: int = 256,
                chunk_overlap: int = 25,
                separators: Optional[Sequence[str]] = None,
                length_function=None,
            ) -> None:
                self.chunk_size = chunk_size
                self.chunk_overlap = chunk_overlap
                self.separators = list(separators or ["\n\n", "\n", ". ", " ", ""])
                self.length_function = length_function or len

            def split_text(self, text: str) -> List[str]:
                text = text.strip()
                if not text:
                    return []
                chunks = self._split_recursive(text, 0)
                return [chunk.strip() for chunk in chunks if chunk.strip()]

            def _split_recursive(self, text: str, separator_index: int) -> List[str]:
                if self.length_function(text) <= self.chunk_size:
                    return [text]

                if separator_index >= len(self.separators):
                    return self._split_by_words(text)

                separator = self.separators[separator_index]
                if separator:
                    parts = text.split(separator)
                else:
                    parts = list(text)

                if len(parts) <= 1:
                    return self._split_recursive(text, separator_index + 1)

                chunks: List[str] = []
                current = ""
                for part in parts:
                    candidate = part if not current else current + separator + part
                    if self.length_function(candidate) <= self.chunk_size:
                        current = candidate
                        continue

                    if current:
                        chunks.extend(self._split_recursive(current, separator_index + 1))
                    current = part

                if current:
                    chunks.extend(self._split_recursive(current, separator_index + 1))

                return chunks

            def _split_by_words(self, text: str) -> List[str]:
                words = text.split()
                if not words:
                    return []

                chunks: List[str] = []
                step = max(1, self.chunk_size - self.chunk_overlap)
                for start in range(0, len(words), step):
                    end = start + self.chunk_size
                    chunks.append(" ".join(words[start:end]))
                return chunks

try:
    from langchain_chroma import Chroma as LangChainChroma
except ImportError:
    LangChainChroma = None

try:
    from langchain_community.vectorstores import Chroma as CommunityChroma
except ImportError:
    CommunityChroma = None

try:
    from langchain_ollama import OllamaEmbeddings as LangChainOllamaEmbeddings
except ImportError:
    LangChainOllamaEmbeddings = None

try:
    from langchain_community.embeddings import OllamaEmbeddings as CommunityOllamaEmbeddings
except ImportError:
    CommunityOllamaEmbeddings = None

if LangChainDocument is None:
    @dataclass
    class Document:
        page_content: str
        metadata: Dict[str, object]
else:
    Document = LangChainDocument

if LangChainOllamaEmbeddings is not None:
    OllamaEmbeddings = LangChainOllamaEmbeddings
elif CommunityOllamaEmbeddings is not None:
    OllamaEmbeddings = CommunityOllamaEmbeddings
else:
    class OllamaEmbeddings:
        def __init__(self, model: str, base_url: str = "http://localhost:11434") -> None:
            self.model = model
            self.base_url = base_url
            self.client = ollama.Client(host=self.base_url)

        def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
            return [self._embed(text) for text in texts]

        def embed_query(self, text: str) -> List[float]:
            return self._embed(text)

        def _embed(self, text: str) -> List[float]:
            response = self.client.embeddings(model=self.model, prompt=text)
            return response["embedding"]

if LangChainChroma is not None:
    Chroma = LangChainChroma
elif CommunityChroma is not None:
    Chroma = CommunityChroma
else:
    class Chroma:
        def __init__(
            self,
            collection_name: str,
            persist_directory: str,
            embedding_function: object,
        ) -> None:
            self.collection_name = collection_name
            self.persist_directory = persist_directory
            self.embedding_function = embedding_function
            self.client = chromadb.PersistentClient(path=persist_directory)
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )

        def delete_collection(self) -> None:
            try:
                self.client.delete_collection(self.collection_name)
            except Exception:
                pass

        def add_documents(self, documents: Sequence[Document]) -> None:
            texts = [document.page_content for document in documents]
            embeddings = self.embedding_function.embed_documents(texts)
            ids = [document.metadata["chunk_id"] for document in documents]
            metadatas = [document.metadata for document in documents]
            self.collection.upsert(
                ids=ids,
                documents=texts,
                metadatas=metadatas,
                embeddings=embeddings,
            )

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        return iterable


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
DEFAULT_INDEX_DIR = PROJECT_ROOT / "data" / "index"
DEFAULT_CHROMA_DIR = DEFAULT_INDEX_DIR / "chromadb"
DEFAULT_BM25_PATH = DEFAULT_INDEX_DIR / "bm25_index.pkl"
DEFAULT_SQLITE_PATH = DEFAULT_INDEX_DIR / "metadata.db"
DEFAULT_STATS_PATH = DEFAULT_INDEX_DIR / "index_stats.json"
DEFAULT_COLLECTION_NAME = "rag_corpus"
DEFAULT_CONTEXT_MODEL = "llama3.2"
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"


@dataclass
class CorpusDocument:
    """A source document loaded from the corpus."""

    source_path: str
    source_file: str
    source_type: str
    doc_title: str
    text: str


@dataclass
class ChunkRecord:
    """A final contextualized chunk ready for storage and embedding."""

    chunk_id: str
    doc_id: str
    chunk_idx: int
    chunk_number: int
    source_path: str
    source_file: str
    source_type: str
    doc_title: str
    text: str
    context_sentence: str
    contextual_text: str
    token_count: int
    text_length: int
    created_at: str
    context_model: str
    embedding_model: str


class CorpusIndexer:
    """Build BM25, SQLite metadata, and a contextual ChromaDB index."""

    def __init__(
        self,
        corpus_dir: Path = DEFAULT_CORPUS_DIR,
        index_dir: Path = DEFAULT_INDEX_DIR,
        chroma_dir: Path = DEFAULT_CHROMA_DIR,
        bm25_path: Path = DEFAULT_BM25_PATH,
        sqlite_path: Path = DEFAULT_SQLITE_PATH,
        stats_path: Path = DEFAULT_STATS_PATH,
        context_model: str = DEFAULT_CONTEXT_MODEL,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        ollama_host: str = DEFAULT_OLLAMA_HOST,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        chunk_size: int = 256,
        chunk_overlap: int = 25,
    ) -> None:
        self.corpus_dir = Path(corpus_dir)
        self.index_dir = Path(index_dir)
        self.chromadb_dir = Path(chroma_dir)
        self.bm25_path = Path(bm25_path)
        self.sqlite_path = Path(sqlite_path)
        self.stats_path = Path(stats_path)
        self.context_model = context_model
        self.embedding_model = embedding_model
        self.ollama_host = ollama_host
        self.collection_name = collection_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.chromadb_dir.mkdir(parents=True, exist_ok=True)

        self.ollama_client = ollama.Client(host=self.ollama_host)
        self.embedding_function = OllamaEmbeddings(
            model=self.embedding_model,
            base_url=self.ollama_host,
        )

        self._verify_ollama_service()
        self.conn = sqlite3.connect(str(self.sqlite_path))
        self.conn.row_factory = sqlite3.Row
        self._init_sqlite()

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\w+", text.lower(), flags=re.UNICODE)

    @staticmethod
    def _normalize_text(text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def _token_length(text: str) -> int:
        return len(CorpusIndexer._tokenize(text))

    @staticmethod
    def _infer_source_type(path: Path) -> str:
        name = f"{path.parent.name}/{path.name}".lower()
        if any(token in name for token in ["cours", "lecture", "cm"]):
            return "cours"
        if any(token in name for token in ["td", "tp", "exercise", "exercice"]):
            return "tds"
        if any(token in name for token in ["exam", "examen", "controle", "test"]):
            return "examens"
        return "unknown"

    def _relative_source_path(self, path: Path) -> str:
        try:
            return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        except ValueError:
            return str(path).replace("\\", "/")

    def _verify_ollama_service(self) -> None:
        """Ensure Ollama is reachable before any indexing work starts."""
        try:
            response = self.ollama_client.list()
        except Exception as exc:
            raise RuntimeError(
                "Ollama is not reachable. Start it with `ollama serve` before indexing."
            ) from exc

        available_models = self._extract_ollama_model_names(response)
        required_models = [self.context_model, self.embedding_model]
        missing_models = [
            model for model in required_models
            if not any(model in available for available in available_models)
        ]

        if missing_models:
            raise RuntimeError(
                "Missing Ollama model(s): "
                + ", ".join(missing_models)
                + ". Install them with `ollama pull <model>` before indexing."
            )

    @staticmethod
    def _extract_ollama_model_names(response: object) -> List[str]:
        models: List[str] = []
        raw_models: Iterable[object]

        if isinstance(response, list):
            raw_models = response
        elif isinstance(response, dict):
            raw_models = response.get("models", []) or []
        else:
            raw_models = getattr(response, "models", []) or []

        for model in raw_models:
            if isinstance(model, dict):
                name = model.get("name")
            else:
                name = getattr(model, "name", None)
            if name:
                models.append(str(name))

        return models

    def _init_sqlite(self) -> None:
        cursor = self.conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                source_path TEXT NOT NULL,
                source_file TEXT NOT NULL,
                source_type TEXT NOT NULL,
                doc_title TEXT NOT NULL,
                text_length INTEGER NOT NULL,
                num_chunks INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                chunk_idx INTEGER NOT NULL,
                chunk_number INTEGER NOT NULL,
                source_path TEXT NOT NULL,
                source_file TEXT NOT NULL,
                source_type TEXT NOT NULL,
                doc_title TEXT NOT NULL,
                text TEXT NOT NULL,
                context_sentence TEXT NOT NULL,
                contextual_text TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                text_length INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                context_model TEXT NOT NULL,
                embedding_model TEXT NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS index_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def load_documents(self) -> List[CorpusDocument]:
        """Load PDF/TXT/MD files from the corpus directory."""
        if not self.corpus_dir.exists():
            raise FileNotFoundError(f"Corpus directory not found: {self.corpus_dir}")

        documents: List[CorpusDocument] = []
        allowed_suffixes = {".pdf", ".txt", ".md"}

        logger.info("Loading corpus from %s", self.corpus_dir)
        for file_path in sorted(self.corpus_dir.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in allowed_suffixes:
                continue

            try:
                if file_path.suffix.lower() == ".pdf":
                    text = self._extract_pdf_text(file_path)
                else:
                    text = file_path.read_text(encoding="utf-8", errors="ignore")

                text = self._normalize_text(text)
                if not text:
                    logger.warning("Skipping empty file: %s", file_path)
                    continue

                documents.append(
                    CorpusDocument(
                        source_path=self._relative_source_path(file_path),
                        source_file=file_path.name,
                        source_type=self._infer_source_type(file_path),
                        doc_title=file_path.stem.replace("_", " ").strip().title(),
                        text=text,
                    )
                )
                logger.info("Loaded %s", file_path.name)
            except Exception as exc:
                logger.error("Failed to load %s: %s", file_path, exc)

        if not documents:
            raise ValueError(f"No readable documents found in {self.corpus_dir}")

        return documents

    @staticmethod
    def _extract_pdf_text(pdf_path: Path) -> str:
        parts: List[str] = []
        with fitz.open(pdf_path) as pdf:
            for page in pdf:
                parts.append(page.get_text("text"))
        return "\n\n".join(parts)

    def chunk_documents(self, documents: Sequence[CorpusDocument]) -> List[Dict[str, object]]:
        """Split each document into token-aware chunks."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=self._token_length,
        )

        drafts: List[Dict[str, object]] = []
        for doc_index, document in enumerate(documents, start=1):
            split_chunks = splitter.split_text(document.text)
            for chunk_idx, chunk_text in enumerate(split_chunks):
                clean_chunk = self._normalize_text(chunk_text)
                if not clean_chunk:
                    continue

                drafts.append(
                    {
                        "doc_index": doc_index,
                        "doc_id": document.source_file.rsplit(".", 1)[0],
                        "chunk_idx": chunk_idx,
                        "chunk_number": chunk_idx,
                        "source_path": document.source_path,
                        "source_file": document.source_file,
                        "source_type": document.source_type,
                        "doc_title": document.doc_title,
                        "document_text": document.text,
                        "chunk_text": clean_chunk,
                    }
                )

        if not drafts:
            raise ValueError("No chunks were produced from the loaded documents.")

        return drafts

    def _generate_context_sentence(
        self,
        document_text: str,
        chunk_text: str,
        doc_title: str,
        source_file: str,
        source_type: str,
    ) -> str:
        """Use llama3.2 to generate one unique contextual sentence per chunk."""
        prompt = f"""Tu génères une seule phrase de contexte pour indexation RAG.

Document complet:
{document_text}

Passage à contextualiser:
{chunk_text}

Consignes:
- Rédige exactement une seule phrase en français.
- La phrase doit situer ce passage dans le document complet et expliquer son rôle.
- Ne mets pas de titre, pas de liste, pas de guillemets.
- Reste concis et spécifique.

Réponse:
"""

        for attempt in range(2):
            try:
                response = self.ollama_client.generate(
                    model=self.context_model,
                    system=(
                        "Tu es un assistant expert en contextual retrieval. "
                        "Tu produis uniquement des phrases de contexte courtes, "
                        "claires et uniques pour des chunks documentaires."
                    ),
                    prompt=prompt,
                    stream=False,
                    options={
                        "temperature": 0,
                        "top_p": 0.9,
                        "num_predict": 64,
                    },
                )

                raw_text = response.get("response", "") if isinstance(response, dict) else str(response)
                sentence = self._extract_single_sentence(raw_text)
                if sentence:
                    return sentence
            except Exception as exc:
                logger.warning(
                    "Context generation failed for %s (%s, %s) on attempt %s: %s",
                    source_file,
                    doc_title,
                    source_type,
                    attempt + 1,
                    exc,
                )
                if attempt == 1:
                    raise RuntimeError(
                        f"Failed to generate context for chunk from {source_file}"
                    ) from exc

        raise RuntimeError(f"Could not generate a context sentence for {source_file}")

    @staticmethod
    def _extract_single_sentence(text: str) -> str:
        cleaned = re.sub(r"\s+", " ", text).strip().strip('"\'`')
        if not cleaned:
            return ""

        sentence = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)[0].strip()
        sentence = sentence.rstrip(";")
        if sentence and sentence[-1] not in ".!?":
            sentence += "."
        return sentence

    def build_contextual_documents(
        self,
        drafts: Sequence[Dict[str, object]],
    ) -> List[ChunkRecord]:
        """Add generated context to every chunk and build the final records."""
        records: List[ChunkRecord] = []

        for draft in tqdm(drafts, desc="Contextualizing chunks"):
            document_text = str(draft["document_text"])
            chunk_text = str(draft["chunk_text"])

            context_sentence = self._generate_context_sentence(
                document_text=document_text,
                chunk_text=chunk_text,
                doc_title=str(draft["doc_title"]),
                source_file=str(draft["source_file"]),
                source_type=str(draft["source_type"]),
            )

            contextual_text = f"CONTEXTE: {context_sentence}\n\nCONTENU: {chunk_text}"
            chunk_id = f"{draft['doc_id']}_chunk_{int(draft['chunk_idx']):04d}"
            created_at = datetime.now().isoformat(timespec="seconds")

            records.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    doc_id=str(draft["doc_id"]),
                    chunk_idx=int(draft["chunk_idx"]),
                    chunk_number=int(draft["chunk_number"]),
                    source_path=str(draft["source_path"]),
                    source_file=str(draft["source_file"]),
                    source_type=str(draft["source_type"]),
                    doc_title=str(draft["doc_title"]),
                    text=chunk_text,
                    context_sentence=context_sentence,
                    contextual_text=contextual_text,
                    token_count=self._token_length(chunk_text),
                    text_length=len(chunk_text),
                    created_at=created_at,
                    context_model=self.context_model,
                    embedding_model=self.embedding_model,
                )
            )

        return records

    def build_bm25_index(self, records: Sequence[ChunkRecord]) -> BM25Okapi:
        """Build the BM25 index on the original chunk content."""
        tokenized_corpus = [self._tokenize(record.text) for record in records]
        if not tokenized_corpus:
            raise ValueError("Cannot build BM25 index from an empty corpus.")
        return BM25Okapi(tokenized_corpus)

    def build_chromadb_index(self, records: Sequence[ChunkRecord]) -> Chroma:
        """Embed contextual chunks locally and persist them in ChromaDB."""
        documents = [
            Document(
                page_content=record.contextual_text,
                metadata={
                    "chunk_id": record.chunk_id,
                    "doc_id": record.doc_id,
                    "chunk_idx": record.chunk_idx,
                    "chunk_number": record.chunk_number,
                    "source_path": record.source_path,
                    "source_file": record.source_file,
                    "source_type": record.source_type,
                    "doc_title": record.doc_title,
                    "context_sentence": record.context_sentence,
                    "context_model": record.context_model,
                    "embedding_model": record.embedding_model,
                    "token_count": record.token_count,
                    "text_length": record.text_length,
                    "created_at": record.created_at,
                },
            )
            for record in records
        ]

        vectorstore = Chroma(
            collection_name=self.collection_name,
            persist_directory=str(self.chromadb_dir),
            embedding_function=self.embedding_function,
        )

        try:
            vectorstore.delete_collection()
        except Exception:
            pass

        vectorstore = Chroma(
            collection_name=self.collection_name,
            persist_directory=str(self.chromadb_dir),
            embedding_function=self.embedding_function,
        )
        vectorstore.add_documents(documents)
        return vectorstore

    def save_bm25_index(self, bm25_index: BM25Okapi) -> None:
        with open(self.bm25_path, "wb") as handle:
            pickle.dump(bm25_index, handle)

    def save_sqlite_metadata(
        self,
        documents: Sequence[CorpusDocument],
        records: Sequence[ChunkRecord],
        duration_seconds: float,
    ) -> None:
        cursor = self.conn.cursor()
        cursor.execute("DELETE FROM chunks")
        cursor.execute("DELETE FROM documents")
        cursor.execute("DELETE FROM index_metadata")

        now = datetime.now().isoformat(timespec="seconds")
        documents_by_id: Dict[str, List[ChunkRecord]] = {}
        for record in records:
            documents_by_id.setdefault(record.doc_id, []).append(record)

        for document in documents:
            doc_id = document.source_file.rsplit(".", 1)[0]
            cursor.execute(
                """
                INSERT INTO documents (
                    doc_id, source_path, source_file, source_type,
                    doc_title, text_length, num_chunks, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    document.source_path,
                    document.source_file,
                    document.source_type,
                    document.doc_title,
                    len(document.text),
                    len(documents_by_id.get(doc_id, [])),
                    now,
                ),
            )

        for record in records:
            cursor.execute(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, chunk_idx, chunk_number, source_path,
                    source_file, source_type, doc_title, text, context_sentence,
                    contextual_text, token_count, text_length, created_at,
                    context_model, embedding_model
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.chunk_id,
                    record.doc_id,
                    record.chunk_idx,
                    record.chunk_number,
                    record.source_path,
                    record.source_file,
                    record.source_type,
                    record.doc_title,
                    record.text,
                    record.context_sentence,
                    record.contextual_text,
                    record.token_count,
                    record.text_length,
                    record.created_at,
                    record.context_model,
                    record.embedding_model,
                ),
            )

        total_tokens = sum(record.token_count for record in records)
        avg_tokens = total_tokens / len(records) if records else 0

        metadata = {
            "created_at": now,
            "project_root": str(PROJECT_ROOT),
            "corpus_dir": str(self.corpus_dir),
            "index_dir": str(self.index_dir),
            "chromadb_dir": str(self.chromadb_dir),
            "collection_name": self.collection_name,
            "context_model": self.context_model,
            "embedding_model": self.embedding_model,
            "chunk_size": str(self.chunk_size),
            "chunk_overlap": str(self.chunk_overlap),
            "document_count": str(len(documents)),
            "chunk_count": str(len(records)),
            "total_tokens": str(total_tokens),
            "avg_chunk_tokens": f"{avg_tokens:.2f}",
            "index_duration_seconds": f"{duration_seconds:.2f}",
        }

        for key, value in metadata.items():
            cursor.execute(
                "INSERT INTO index_metadata (key, value) VALUES (?, ?)",
                (key, value),
            )

        self.conn.commit()

    def save_stats(
        self,
        documents: Sequence[CorpusDocument],
        records: Sequence[ChunkRecord],
        bm25_index: BM25Okapi,
        duration_seconds: float,
    ) -> None:
        bm25_corpus_size = int(getattr(bm25_index, "corpus_size", len(records)))
        stats = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "corpus_dir": str(self.corpus_dir),
            "index_dir": str(self.index_dir),
            "chromadb_dir": str(self.chromadb_dir),
            "collection_name": self.collection_name,
            "context_model": self.context_model,
            "embedding_model": self.embedding_model,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "document_count": len(documents),
            "chunk_count": len(records),
            "bm25_corpus_size": bm25_corpus_size,
            "total_tokens": sum(record.token_count for record in records),
            "avg_chunk_tokens": (
                sum(record.token_count for record in records) / len(records)
                if records else 0
            ),
            "index_duration_seconds": duration_seconds,
        }
        self.stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    def cleanup_outputs(self) -> None:
        """Remove previous index artifacts before rebuilding."""
        if self.bm25_path.exists():
            self.bm25_path.unlink()
        if self.sqlite_path.exists():
            self.sqlite_path.unlink()
        if self.stats_path.exists():
            self.stats_path.unlink()
        if self.chromadb_dir.exists():
            shutil.rmtree(self.chromadb_dir)
        self.chromadb_dir.mkdir(parents=True, exist_ok=True)

    def index_corpus(self, clean: bool = False) -> None:
        """Run the complete contextual indexing pipeline."""
        start = time.perf_counter()

        if clean:
            self.cleanup_outputs()

        documents = self.load_documents()
        drafts = self.chunk_documents(documents)
        records = self.build_contextual_documents(drafts)
        bm25_index = self.build_bm25_index(records)
        self.build_chromadb_index(records)
        self.save_bm25_index(bm25_index)

        duration_seconds = time.perf_counter() - start
        self.save_sqlite_metadata(documents, records, duration_seconds)
        self.save_stats(documents, records, bm25_index, duration_seconds)

        logger.info("%s", "=" * 72)
        logger.info("Indexation completed successfully")
        logger.info("Documents: %s", len(documents))
        logger.info("Chunks: %s", len(records))
        logger.info("BM25: %s", self.bm25_path)
        logger.info("ChromaDB: %s", self.chromadb_dir)
        logger.info("SQLite: %s", self.sqlite_path)
        logger.info("Stats: %s", self.stats_path)
        logger.info("Duration: %.2fs", duration_seconds)
        logger.info("%s", "=" * 72)

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Contextual corpus indexer for hybrid RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/ingestion/index_corpus.py
  python src/ingestion/index_corpus.py --clean
  python src/ingestion/index_corpus.py --corpus-dir data/corpus --index-dir data/index
  python src/ingestion/index_corpus.py --chunk-size 256 --chunk-overlap 25
        """,
    )
    parser.add_argument("--corpus-dir", default=str(DEFAULT_CORPUS_DIR), help="Input corpus directory")
    parser.add_argument("--index-dir", default=str(DEFAULT_INDEX_DIR), help="Output index directory")
    parser.add_argument("--chromadb-dir", default=str(DEFAULT_CHROMA_DIR), help="Persistent ChromaDB directory")
    parser.add_argument("--bm25-path", default=str(DEFAULT_BM25_PATH), help="BM25 pickle output path")
    parser.add_argument("--sqlite-path", default=str(DEFAULT_SQLITE_PATH), help="SQLite metadata output path")
    parser.add_argument("--stats-path", default=str(DEFAULT_STATS_PATH), help="Index statistics JSON path")
    parser.add_argument("--context-model", default=DEFAULT_CONTEXT_MODEL, help="Ollama LLM used to generate context")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL, help="Ollama embedding model")
    parser.add_argument("--ollama-host", default=DEFAULT_OLLAMA_HOST, help="Ollama host URL")
    parser.add_argument("--collection-name", default=DEFAULT_COLLECTION_NAME, help="ChromaDB collection name")
    parser.add_argument("--chunk-size", type=int, default=256, help="Chunk size measured in approximate tokens")
    parser.add_argument("--chunk-overlap", type=int, default=25, help="Chunk overlap measured in approximate tokens")
    parser.add_argument("--clean", action="store_true", help="Remove previous index artifacts before rebuilding")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    indexer = CorpusIndexer(
        corpus_dir=Path(args.corpus_dir),
        index_dir=Path(args.index_dir),
        chroma_dir=Path(args.chromadb_dir),
        bm25_path=Path(args.bm25_path),
        sqlite_path=Path(args.sqlite_path),
        stats_path=Path(args.stats_path),
        context_model=args.context_model,
        embedding_model=args.embedding_model,
        ollama_host=args.ollama_host,
        collection_name=args.collection_name,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    try:
        indexer.index_corpus(clean=args.clean)
    finally:
        indexer.close()


if __name__ == "__main__":
    main()