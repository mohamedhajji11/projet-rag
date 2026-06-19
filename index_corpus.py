#!/usr/bin/env python3
"""
Script d'indexation du corpus P4 RAG.

Étape Phase 2 : Charge, nettoie, chunke et indexe le corpus en double :
- Index BM25 (lexical retrieval)
- ChromaDB + embeddings (dense retrieval)
- SQLite (métadonnées et traçabilité)

Étudiant: HAJJI Mohamed (T22002)
Module: IA Agentique — P4 RAG Hybride Contextualisé

Usage:
    python src/ingestion/index_corpus.py
    python src/ingestion/index_corpus.py --corpus-path data/corpus --chunk-size 256 --overlap 25
    python src/ingestion/index_corpus.py --reindex  # Force la réindexation
"""

import os
import sys
import time
import json
import sqlite3
import pickle
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
from tqdm import tqdm

try:
    from dotenv import load_dotenv
    import fitz  # PyMuPDF for PDF extraction
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    import chromadb
    from rank_bm25 import BM25Okapi
    import ollama
except ImportError as e:
    print(f"Error: Missing dependencies. Run: pip install -r requirements.txt")
    print(f"Details: {e}")
    sys.exit(1)

# Load environment
load_dotenv()

# ============================================================================
# Configuration & Data Classes
# ============================================================================

@dataclass
class ChunkMetadata:
    """Metadata for indexed chunk."""
    chunk_id: str
    source_file: str
    source_type: str  # 'cours' | 'td' | 'examen'
    page_number: int = None
    chunk_number: int = None
    text_length: int = 0
    token_count: int = 0
    indexed_at: str = None
    embedding_model: str = None

@dataclass
class CorpusStats:
    """Statistics about indexed corpus."""
    total_documents: int = 0
    total_pages: int = 0
    total_chunks: int = 0
    total_tokens: int = 0
    chunk_size: int = 256
    chunk_overlap: int = 25
    embedding_model: str = "nomic-embed-text"
    bm25_index_size: int = 0
    chromadb_index_size: int = 0
    indexed_at: str = None
    index_duration_seconds: float = 0.0

class CorpusIndexer:
    """Unified indexer for BM25 + ChromaDB + SQLite."""
    
    def __init__(self, config: Dict = None):
        """Initialize indexer."""
        self.config = config or self._default_config()
        self.chunk_size = self.config['chunk_size']
        self.chunk_overlap = self.config['chunk_overlap']
        self.ollama_base_url = self.config['ollama_base_url']
        self.embedding_model = self.config['embedding_model']
        
        # Initialize paths
        self.corpus_path = Path(self.config['corpus_path'])
        self.index_path = Path(self.config['index_path'])
        self.index_path.mkdir(parents=True, exist_ok=True)
        
        self.chromadb_path = self.index_path / 'chromadb'
        self.bm25_path = self.index_path / 'bm25_index.pkl'
        self.sqlite_path = self.index_path / 'metadata.db'
        self.stats_path = self.index_path / 'index_stats.json'
        
        # Initialize clients
        self.chromadb_client = chromadb.PersistentClient(path=str(self.chromadb_path))
        self.ollama_client = ollama.Client(host=self.ollama_base_url)
        
        # Initialize data structures
        self.chunks = []
        self.chunk_texts = []
        self.bm25_corpus = []
        self.metadata_records = []
        self.stats = CorpusStats(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            embedding_model=self.embedding_model
        )
    
    @staticmethod
    def _default_config() -> Dict:
        """Default configuration."""
        return {
            'corpus_path': os.getenv('CORPUS_PATH', 'data/corpus'),
            'index_path': os.getenv('INDEX_PATH', 'data/index'),
            'chunk_size': int(os.getenv('CHUNK_SIZE', '256')),
            'chunk_overlap': int(os.getenv('CHUNK_OVERLAP', '25')),
            'ollama_base_url': os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434'),
            'embedding_model': os.getenv('EMBEDDING_MODEL', 'nomic-embed-text'),
        }
    
    def load_documents(self) -> List[Tuple[str, str, str]]:
        """Load documents from corpus directory.
        
        Returns:
            List of (file_path, content, source_type)
        """
        print("\n📁 Loading documents from corpus...")
        documents = []
        
        if not self.corpus_path.exists():
            raise FileNotFoundError(f"Corpus path not found: {self.corpus_path}")
        
        # Infer source type from filename/directory
        source_type_patterns = {
            'cours': ['cours', 'lecture', 'chapter'],
            'td': ['td', 'exercice', 'exercise'],
            'examen': ['exam', 'examen', 'test']
        }
        
        for file_path in sorted(self.corpus_path.glob('**/*')):
            if not file_path.is_file():
                continue
            
            # Skip hidden files
            if file_path.name.startswith('.'):
                continue
            
            suffix = file_path.suffix.lower()
            
            # Infer source type
            source_type = 'unknown'
            filename_lower = file_path.name.lower()
            for stype, patterns in source_type_patterns.items():
                if any(p in filename_lower for p in patterns):
                    source_type = stype
                    break
            
            # Extract content based on file type
            try:
                if suffix == '.pdf':
                    content = self._extract_pdf(file_path)
                elif suffix in ['.txt', '.md']:
                    content = file_path.read_text(encoding='utf-8', errors='ignore')
                elif suffix == '.docx':
                    content = self._extract_docx(file_path)
                else:
                    print(f"⚠ Unsupported file type: {file_path.suffix}")
                    continue
                
                if content.strip():
                    documents.append((str(file_path), content, source_type))
                    print(f"  ✓ {file_path.name} ({len(content)} chars, type: {source_type})")
            
            except Exception as e:
                print(f"  ✗ Failed to load {file_path.name}: {e}")
        
        if not documents:
            raise ValueError("No documents found in corpus!")
        
        print(f"\n✓ Loaded {len(documents)} documents")
        self.stats.total_documents = len(documents)
        return documents
    
    @staticmethod
    def _extract_pdf(pdf_path: Path) -> str:
        """Extract text from PDF."""
        text_parts = []
        try:
            doc = fitz.open(pdf_path)
            for page_num, page in enumerate(doc):
                text = page.get_text()
                # Basic cleaning: remove headers/footers repetitions
                text_parts.append(f"\n--- Page {page_num + 1} ---\n{text}")
            doc.close()
        except Exception as e:
            raise ValueError(f"PDF extraction failed: {e}")
        
        return "\n".join(text_parts)
    
    @staticmethod
    def _extract_docx(docx_path: Path) -> str:
        """Extract text from DOCX."""
        try:
            from docx import Document
            doc = Document(docx_path)
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except ImportError:
            raise ImportError("python-docx required for DOCX support")
        except Exception as e:
            raise ValueError(f"DOCX extraction failed: {e}")
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        import re
        
        # Normalize whitespace
        text = re.sub(r'\n\s*\n', '\n\n', text)  # Normalize multiple newlines
        text = re.sub(r'[ \t]+', ' ', text)  # Normalize spaces/tabs
        
        # Remove common header/footer patterns
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            # Skip page numbers and repetitive headers
            if re.match(r'^\s*\d+\s*$', line):  # Page number only
                continue
            if len(line.strip()) < 2:  # Skip empty lines
                continue
            
            cleaned_lines.append(line)
        
        text = '\n'.join(cleaned_lines)
        
        # Normalize UTF-8
        text = text.encode('utf-8', errors='ignore').decode('utf-8')
        
        return text.strip()
    
    def chunk_documents(self, documents: List[Tuple[str, str, str]]) -> List[Dict]:
        """Chunk documents with overlap."""
        print("\n✂️  Chunking documents...")
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""]
        )
        
        chunks = []
        chunk_id_counter = 0
        
        for file_path, content, source_type in tqdm(documents, desc="Chunking"):
            # Clean content
            content = self.clean_text(content)
            
            # Split into chunks
            doc_chunks = splitter.split_text(content)
            
            for chunk_num, chunk_text in enumerate(doc_chunks):
                chunk_id = f"chunk_{chunk_id_counter:06d}"
                chunk_id_counter += 1
                
                # Estimate token count (rough: 1 token ≈ 4 chars)
                token_count = len(chunk_text) // 4
                
                metadata = ChunkMetadata(
                    chunk_id=chunk_id,
                    source_file=Path(file_path).name,
                    source_type=source_type,
                    chunk_number=chunk_num,
                    text_length=len(chunk_text),
                    token_count=token_count,
                    indexed_at=datetime.now().isoformat(),
                    embedding_model=self.embedding_model
                )
                
                chunks.append({
                    'chunk_id': chunk_id,
                    'text': chunk_text,
                    'metadata': asdict(metadata)
                })
            
            self.stats.total_pages += len(doc_chunks)
        
        self.stats.total_chunks = len(chunks)
        self.stats.total_tokens = sum(c['metadata']['token_count'] for c in chunks)
        
        print(f"✓ Created {len(chunks)} chunks")
        print(f"  Total tokens: {self.stats.total_tokens}")
        print(f"  Avg chunk size: {self.stats.total_tokens // len(chunks) if chunks else 0} tokens")
        
        return chunks
    
    def index_bm25(self, chunks: List[Dict]):
        """Create BM25 index."""
        print("\n📚 Building BM25 index...")
        
        # Tokenize corpus for BM25
        corpus = []
        for chunk in tqdm(chunks, desc="BM25 tokenization"):
            tokens = chunk['text'].lower().split()
            corpus.append(tokens)
        
        # Create BM25 index
        bm25 = BM25Okapi(corpus)
        
        # Save to disk
        with open(self.bm25_path, 'wb') as f:
            pickle.dump(bm25, f)
        
        self.stats.bm25_index_size = self.bm25_path.stat().st_size
        
        print(f"✓ BM25 index created and saved")
        print(f"  Index size: {self.stats.bm25_index_size / 1024 / 1024:.2f} MB")
    
    def index_chromadb(self, chunks: List[Dict]):
        """Create ChromaDB vector index with embeddings."""
        print("\n🧠 Building ChromaDB index with embeddings...")
        
        # Delete old collection to start clean if it exists
        try:
            self.chromadb_client.delete_collection(name="rag_corpus")
        except Exception:
            pass

        # Create collection
        collection = self.chromadb_client.get_or_create_collection(
            name="rag_corpus",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Process chunks and generate embeddings
        chunk_texts = []
        chunk_ids = []
        chunk_metadatas = []
        
        for chunk in tqdm(chunks, desc="Processing chunks"):
            chunk_ids.append(chunk['chunk_id'])
            chunk_texts.append(chunk['text'])
            chunk_metadatas.append(chunk['metadata'])
        
        # Generate embeddings via Ollama
        print(f"\n  Generating embeddings with {self.embedding_model}...")
        embeddings = []
        
        for i, text in enumerate(tqdm(chunk_texts, desc="Embedding")):
            try:
                response = self.ollama_client.embeddings(
                    model=self.embedding_model,
                    prompt=text
                )
                embeddings.append(response['embedding'])
            except Exception as e:
                print(f"  ⚠ Embedding failed for chunk {i}: {e}")
                embeddings.append([0.0] * 768)  # Fallback embedding
        
        # Add to ChromaDB - clean metadata to ensure only primitives
        cleaned_metadatas = []
        for meta in chunk_metadatas:
            cleaned_meta = {}
            for key, value in meta.items():
                # Only include strings, ints, floats, bools
                if value is None:
                    cleaned_meta[key] = ""  # Convert None to empty string
                elif isinstance(value, (str, int, float, bool)):
                    cleaned_meta[key] = value
                else:
                    cleaned_meta[key] = str(value)  # Convert to string
            cleaned_metadatas.append(cleaned_meta)
        
        collection.add(
            ids=chunk_ids,
            embeddings=embeddings,
            documents=chunk_texts,
            metadatas=cleaned_metadatas
        )
        
        self.stats.chromadb_index_size = len(chunk_ids)
        
        print(f"✓ ChromaDB index created")
        print(f"  Embeddings: {len(embeddings)}")
        print(f"  Embedding dimension: {len(embeddings[0]) if embeddings else 0}")
    
    def index_sqlite(self, chunks: List[Dict]):
        """Store metadata in SQLite for traceability."""
        print("\n🗄️  Storing metadata in SQLite...")
        
        # Create connection
        conn = sqlite3.connect(self.sqlite_path)
        cursor = conn.cursor()
        
        # Drop existing tables to ensure clean schema
        cursor.execute("DROP TABLE IF EXISTS corpus_stats")
        cursor.execute("DROP TABLE IF EXISTS chunks")
        
        # Create tables
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                source_file TEXT,
                source_type TEXT,
                chunk_number INTEGER,
                text_length INTEGER,
                token_count INTEGER,
                indexed_at TEXT,
                embedding_model TEXT
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS corpus_stats (
                id INTEGER PRIMARY KEY,
                total_documents INTEGER,
                total_chunks INTEGER,
                total_tokens INTEGER,
                chunk_size INTEGER,
                chunk_overlap INTEGER,
                indexed_at TEXT
            )
        """)
        
        # Insert chunks
        for chunk in tqdm(chunks, desc="SQLite insert"):
            meta = chunk['metadata']
            cursor.execute("""
                INSERT OR REPLACE INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                meta['chunk_id'],
                meta['source_file'],
                meta['source_type'],
                meta['chunk_number'],
                meta['text_length'],
                meta['token_count'],
                meta['indexed_at'],
                meta['embedding_model']
            ))
        
        # Insert stats
        cursor.execute("""
            INSERT INTO corpus_stats VALUES (NULL, ?, ?, ?, ?, ?, ?)
        """, (
            self.stats.total_documents,
            self.stats.total_chunks,
            self.stats.total_tokens,
            self.stats.chunk_size,
            self.stats.chunk_overlap,
            datetime.now().isoformat()
        ))
        
        conn.commit()
        conn.close()
        
        print(f"✓ Metadata stored in SQLite")
        print(f"  Records: {len(chunks)}")
    
    def save_index_report(self):
        """Save index report for reproducibility."""
        print("\n📊 Saving index report...")
        
        self.stats.indexed_at = datetime.now().isoformat()
        
        report = {
            'stats': asdict(self.stats),
            'config': {
                'corpus_path': str(self.corpus_path),
                'chunk_size': self.chunk_size,
                'chunk_overlap': self.chunk_overlap,
                'embedding_model': self.embedding_model,
            },
            'paths': {
                'bm25_index': str(self.bm25_path),
                'chromadb_index': str(self.chromadb_path),
                'sqlite_db': str(self.sqlite_path),
            }
        }
        
        with open(self.stats_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"✓ Report saved to {self.stats_path}")
        print(f"\nIndex Summary:")
        print(f"  Documents: {self.stats.total_documents}")
        print(f"  Chunks: {self.stats.total_chunks}")
        print(f"  Tokens: {self.stats.total_tokens}")
        print(f"  BM25 size: {self.stats.bm25_index_size / 1024 / 1024:.2f} MB")
        print(f"  Duration: {self.stats.index_duration_seconds:.1f}s")
    
    def run(self, reindex: bool = False):
        """Run complete indexing pipeline."""
        print("=" * 70)
        print("🚀 P4 RAG Corpus Indexing")
        print("=" * 70)
        
        # Check if already indexed
        if self.bm25_path.exists() and self.chromadb_path.exists() and not reindex:
            print("\n⚠ Index already exists!")
            print(f"  BM25: {self.bm25_path}")
            print(f"  ChromaDB: {self.chromadb_path}")
            print("\nTo reindex, use: --reindex")
            return
        
        start_time = time.perf_counter()
        
        try:
            # Load documents
            documents = self.load_documents()
            
            # Chunk documents
            chunks = self.chunk_documents(documents)
            
            # Index BM25
            self.index_bm25(chunks)
            
            # Index ChromaDB
            self.index_chromadb(chunks)
            
            # Index SQLite
            self.index_sqlite(chunks)
            
            # Save report
            self.stats.index_duration_seconds = time.perf_counter() - start_time
            self.save_index_report()
            
            print("\n" + "=" * 70)
            print("✅ Indexing Complete!")
            print("=" * 70)
            print("\nNext steps:")
            print("1. Test retrieval: python src/rag/v1_lexical.py")
            print("2. Run evaluation: python src/evaluation/benchmark.py")
            
        except Exception as e:
            print(f"\n❌ Indexing failed: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

# ============================================================================
# CLI
# ============================================================================

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Index P4 RAG corpus for BM25 + ChromaDB",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/ingestion/index_corpus.py
  python src/ingestion/index_corpus.py --corpus-path data/corpus --chunk-size 512
  python src/ingestion/index_corpus.py --reindex
        """
    )
    
    parser.add_argument('--corpus-path', default='data/corpus', help='Path to corpus')
    parser.add_argument('--index-path', default='data/index', help='Path to save indices')
    parser.add_argument('--chunk-size', type=int, default=256, help='Chunk size in tokens')
    parser.add_argument('--overlap', type=int, default=25, help='Chunk overlap')
    parser.add_argument('--reindex', action='store_true', help='Force reindexing')
    
    args = parser.parse_args()
    
    config = {
        'corpus_path': args.corpus_path,
        'index_path': args.index_path,
        'chunk_size': args.chunk_size,
        'chunk_overlap': args.overlap,
        'ollama_base_url': os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434'),
        'embedding_model': os.getenv('EMBEDDING_MODEL', 'nomic-embed-text'),
    }
    
    indexer = CorpusIndexer(config)
    indexer.run(reindex=args.reindex)

if __name__ == "__main__":
    main()
