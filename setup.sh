#!/usr/bin/env bash
# =============================================================================
# setup.sh — Projet P4 RAG Hybride (HAJJI Mohamed T22002)
# Ubuntu 22.04+ | CPU uniquement | Python 3.11
# Usage : chmod +x setup.sh && ./setup.sh
# =============================================================================

set -euo pipefail
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
log()  { echo -e "${GREEN}[OK]${NC}  $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
err()  { echo -e "${RED}[ERR]${NC}  $1"; exit 1; }
info() { echo -e "${BLUE}[INFO]${NC} $1"; }

echo "============================================================"
echo "  Projet P4 — RAG Hybride ENSAM — Setup complet"
echo "  Étudiant : HAJJI Mohamed (T22002)"
echo "============================================================"
echo ""

# =============================================================================
# 0. PRÉREQUIS SYSTÈME
# =============================================================================
info "Vérification des prérequis système..."
[[ "$(uname -s)" == "Linux" ]] || err "Ce script requiert Linux/Ubuntu."
command -v apt-get &>/dev/null || err "apt-get non trouvé. Ubuntu/Debian requis."

sudo apt-get update -qq
sudo apt-get install -y -qq \
    curl wget git build-essential \
    software-properties-common ca-certificates \
    sqlite3 libsqlite3-dev \
    poppler-utils \
    2>/dev/null
log "Dépendances système installées."

# =============================================================================
# 1. PYTHON 3.11
# =============================================================================
info "Installation Python 3.11..."
if ! command -v python3.11 &>/dev/null; then
    sudo add-apt-repository -y ppa:deadsnakes/ppa 2>/dev/null
    sudo apt-get update -qq
    sudo apt-get install -y -qq python3.11 python3.11-venv python3.11-dev python3-pip
    log "Python 3.11 installé."
else
    PY_VER=$(python3.11 --version 2>&1)
    log "Python déjà disponible : $PY_VER"
fi

# =============================================================================
# 2. OLLAMA
# =============================================================================
info "Installation Ollama..."
if ! command -v ollama &>/dev/null; then
    curl -fsSL https://ollama.com/install.sh | sh
    log "Ollama installé."
else
    OLLAMA_VER=$(ollama --version 2>&1 | head -1)
    log "Ollama déjà disponible : $OLLAMA_VER"
fi

# Démarrer le serveur Ollama en arrière-plan
info "Démarrage du serveur Ollama..."
if ! pgrep -x "ollama" > /dev/null; then
    ollama serve &>/tmp/ollama.log &
    OLLAMA_PID=$!
    sleep 5
    log "Ollama démarré (PID: $OLLAMA_PID)"
else
    log "Ollama déjà en cours d'exécution."
fi

# =============================================================================
# 3. TÉLÉCHARGEMENT DES MODÈLES OLLAMA
# =============================================================================
info "Téléchargement mistral:7b-q4_K_M (LLM principal — ~4.1 Go)..."
info ">>> Cela peut prendre 10-30 minutes selon votre connexion..."
ollama pull mistral:7b-instruct-q4_K_M || ollama pull mistral:7b || warn "Téléchargement mistral partiellement échoué — réessayez manuellement."
log "LLM Mistral prêt."

info "Téléchargement nomic-embed-text (embedding multilingue — ~274 Mo)..."
ollama pull nomic-embed-text
log "Embedding nomic-embed-text prêt."

# =============================================================================
# 4. STRUCTURE DE DOSSIERS DU PROJET
# =============================================================================
info "Création de l'arborescence du projet..."
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$PROJECT_ROOT"/{corpus/{raw,cleaned,chunks},src/{ingestion,rag,evaluation,mcp_server,agents},data/{chroma_db,bm25_index,goldset,results},tests,logs,notebooks,docs}

# Fichier .gitignore
cat > "$PROJECT_ROOT/.gitignore" <<'EOF'
__pycache__/
*.py[cod]
.env
venv/
data/chroma_db/
data/bm25_index/*.pkl
corpus/raw/
*.log
.DS_Store
EOF

# Fichier README rapide
cat > "$PROJECT_ROOT/README.md" <<'EOF'
# Projet P4 — RAG Hybride ENSAM

**Étudiant :** HAJJI Mohamed (T22002)  
**Encadrant :** Prof. Hajji Tarik  
**Contrainte :** CPU uniquement

## Lancement rapide
```bash
source venv/bin/activate
ollama serve &
python src/rag/v3_hybrid.py --question "Qu'est-ce que la rétropropagation ?"
```

## Variantes RAG
| Variante | Fichier |
|---|---|
| V1 BM25 | src/rag/v1_lexical.py |
| V2 Dense | src/rag/v2_dense.py |
| V3 Hybride | src/rag/v3_hybrid.py |
| V4 +Reranker | src/rag/v4_hybrid_reranker.py |
| V5 +QueryRewriting | src/rag/v5_hybrid_qr.py |
EOF

log "Arborescence créée."

# =============================================================================
# 5. ENVIRONNEMENT VIRTUEL PYTHON
# =============================================================================
info "Création de l'environnement virtuel Python 3.11..."
cd "$PROJECT_ROOT"
python3.11 -m venv venv
source venv/bin/activate
pip install --upgrade pip --quiet
log "venv activé."

# =============================================================================
# 6. DÉPENDANCES PYTHON
# =============================================================================
info "Installation des dépendances Python (peut prendre 5-10 min)..."

cat > "$PROJECT_ROOT/requirements.txt" <<'EOF'
# ── LLM & Embeddings ──────────────────────────────────────────────────────────
ollama==0.3.3
langchain==0.2.16
langchain-community==0.2.16
langchain-chroma==0.1.4

# ── Vector Store ──────────────────────────────────────────────────────────────
chromadb==0.5.15

# ── Retrieval Lexical ─────────────────────────────────────────────────────────
rank-bm25==0.2.2

# ── Reranker Cross-Encoder ───────────────────────────────────────────────────
sentence-transformers==3.1.1
torch==2.4.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu

# ── Évaluation RAG ───────────────────────────────────────────────────────────
ragas==0.1.21
datasets==2.20.0

# ── Ingestion PDF ─────────────────────────────────────────────────────────────
pymupdf==1.24.10
pdfplumber==0.11.4

# ── MCP ──────────────────────────────────────────────────────────────────────
fastmcp==0.4.1

# ── Données & Persistance ─────────────────────────────────────────────────────
pandas==2.2.3
numpy==1.26.4
sqlalchemy==2.0.35

# ── Utilitaires ───────────────────────────────────────────────────────────────
python-dotenv==1.0.1
tqdm==4.66.5
rich==13.8.1
pyyaml==6.0.2
httpx==0.27.2

# ── Tests ────────────────────────────────────────────────────────────────────
pytest==8.3.3
pytest-asyncio==0.24.0
EOF

pip install --quiet -r requirements.txt
log "Toutes les dépendances Python installées."

# Télécharger le modèle cross-encoder une seule fois
info "Téléchargement cross-encoder ms-marco-MiniLM-L-6-v2 (HuggingFace ~80 Mo)..."
python3 -c "
from sentence_transformers import CrossEncoder
print('Téléchargement cross-encoder...')
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
print('Cross-encoder téléchargé.')
"
log "Cross-encoder prêt."

# =============================================================================
# 7. FICHIER .env
# =============================================================================
info "Création du fichier .env..."
cat > "$PROJECT_ROOT/.env" <<EOF
# Configuration Projet P4 RAG
OLLAMA_BASE_URL=http://localhost:11434
LLM_MODEL=mistral:7b-instruct-q4_K_M
EMBED_MODEL=nomic-embed-text
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
CHROMA_DB_PATH=./data/chroma_db
BM25_INDEX_PATH=./data/bm25_index/bm25.pkl
SQLITE_DB_PATH=./data/memory.db
GOLDSET_PATH=./data/goldset/goldset.csv
CHUNK_SIZE=256
CHUNK_OVERLAP=25
TOP_K=5
RRF_K=60
TEMPERATURE=0
MAX_TOKENS=512
LOG_LEVEL=INFO
EOF
log ".env créé."

# =============================================================================
# 8. FICHIERS __init__.py
# =============================================================================
touch "$PROJECT_ROOT/src/__init__.py"
touch "$PROJECT_ROOT/src/ingestion/__init__.py"
touch "$PROJECT_ROOT/src/rag/__init__.py"
touch "$PROJECT_ROOT/src/evaluation/__init__.py"
touch "$PROJECT_ROOT/src/mcp_server/__init__.py"
touch "$PROJECT_ROOT/src/agents/__init__.py"
touch "$PROJECT_ROOT/tests/__init__.py"
log "Packages Python initialisés."

# =============================================================================
# 9. TESTS DE SANITÉ
# =============================================================================
info "Tests de sanité..."
echo ""

# Test 1 : Ollama répond
echo -n "  [TEST 1] Ollama API accessible... "
HTTP_STATUS=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:11434/api/tags)
if [[ "$HTTP_STATUS" == "200" ]]; then
    echo -e "${GREEN}PASS${NC}"
else
    echo -e "${RED}FAIL (HTTP $HTTP_STATUS)${NC}"
    warn "Ollama ne répond pas. Lancez : ollama serve &"
fi

# Test 2 : Modèles chargés
echo -n "  [TEST 2] Modèles Ollama disponibles... "
MODELS=$(curl -s http://localhost:11434/api/tags | python3 -c "import sys,json; d=json.load(sys.stdin); print([m['name'] for m in d.get('models',[])])" 2>/dev/null)
echo -e "${GREEN}$MODELS${NC}"

# Test 3 : Import Python
echo -n "  [TEST 3] Imports Python critiques... "
python3 -c "
import chromadb, rank_bm25, sentence_transformers, ragas, langchain, fastmcp
print('OK')
" && echo -e "${GREEN}PASS${NC}" || echo -e "${RED}FAIL${NC}"

# Test 4 : SQLite
echo -n "  [TEST 4] SQLite... "
python3 -c "import sqlite3; conn=sqlite3.connect(':memory:'); conn.close(); print('OK')" \
    && echo -e "${GREEN}PASS${NC}" || echo -e "${RED}FAIL${NC}"

# Test 5 : ChromaDB init
echo -n "  [TEST 5] ChromaDB init... "
python3 -c "
import chromadb
client = chromadb.PersistentClient(path='/tmp/test_chroma')
col = client.get_or_create_collection('test')
col.add(documents=['test doc'], ids=['1'])
results = col.query(query_texts=['test'], n_results=1)
assert len(results['documents'][0]) == 1
print('OK')
" && echo -e "${GREEN}PASS${NC}" || echo -e "${RED}FAIL${NC}"

echo ""
echo "============================================================"
log "Setup complet ! Récapitulatif :"
echo ""
echo "  Python   : $(python3.11 --version)"
echo "  Ollama   : $(ollama --version 2>&1 | head -1)"
echo "  venv     : $PROJECT_ROOT/venv/"
echo "  .env     : $PROJECT_ROOT/.env"
echo ""
echo "  Activer l'environnement :"
echo "    source $PROJECT_ROOT/venv/bin/activate"
echo ""
echo "  Étape suivante :"
echo "    python src/ingestion/clean_corpus.py"
echo "============================================================"
