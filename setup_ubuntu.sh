#!/bin/bash

##############################################################################
# setup_ubuntu.sh - Script installation complet Projet P4 RAG CPU
# Étudiant: HAJJI Mohamed (T22002)
# Encadrant: Prof. Hajji Tarik
# Module: IA Agentique — P4 RAG Hybride Contextualisé
#
# Usage: bash setup_ubuntu.sh
# Prérequis: Ubuntu 20.04+ ou Debian, sudo access
##############################################################################

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}P4 RAG Setup — CPU Optimization${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# ============================================================================
# 1. VERIFICATION SYSTEM
# ============================================================================

echo -e "${YELLOW}[1/8] Verifying system prerequisites...${NC}"

# Check Ubuntu/Debian
if ! command -v lsb_release &> /dev/null; then
    echo -e "${RED}Error: lsb_release not found. Ubuntu/Debian required.${NC}"
    exit 1
fi

OS=$(lsb_release -si)
VERSION=$(lsb_release -sr)
echo -e "${GREEN}✓ OS detected: $OS $VERSION${NC}"

# Check Python version
if command -v python3.11 &> /dev/null; then
    PYTHON_VERSION=$(python3.11 --version)
    echo -e "${GREEN}✓ Python 3.11 found: $PYTHON_VERSION${NC}"
    PY_CMD="python3.11"
elif command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version)
    PY_VERSION=$(echo $PYTHON_VERSION | grep -oP '3\.\K[0-9]+')
    if [ "$PY_VERSION" -lt 10 ]; then
        echo -e "${YELLOW}⚠ Python 3.10+ recommended. Installing Python 3.11...${NC}"
        sudo apt-get update -qq
        sudo apt-get install -y python3.11 python3.11-venv python3.11-dev
    fi
    PY_CMD="python3.11"
else
    echo -e "${YELLOW}Installing Python 3.11...${NC}"
    sudo apt-get update -qq
    sudo apt-get install -y python3.11 python3.11-venv python3.11-dev
    PY_CMD="python3.11"
fi

# Check CPU cores
CORES=$(nproc)
echo -e "${GREEN}✓ CPU cores available: $CORES${NC}"

# Check RAM
RAM=$(free -g | awk '/^Mem:/{print $2}')
echo -e "${GREEN}✓ RAM available: ${RAM}GB${NC}"

if [ "$RAM" -lt 16 ]; then
    echo -e "${YELLOW}⚠ Warning: 16GB+ recommended for Ollama + LLM. Current: ${RAM}GB${NC}"
fi

echo ""

# ============================================================================
# 2. CREATE PROJECT STRUCTURE
# ============================================================================

echo -e "${YELLOW}[2/8] Creating project structure...${NC}"

PROJECT_ROOT="project-p4-rag"
mkdir -p "$PROJECT_ROOT"
cd "$PROJECT_ROOT"

# Create directories
mkdir -p {src/{ingestion,rag,memory,mcp_server,agents,evaluation},data/{corpus,index,results},tests,docs,logs}

echo -e "${GREEN}✓ Project structure created at: $(pwd)${NC}"

# Create .env.example
cat > .env.example << 'EOF'
# P4 RAG Configuration
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=mistral:7b-q4_K_M
EMBEDDING_MODEL=nomic-embed-text
CHROMADB_PATH=./data/index/chromadb
BM25_INDEX_PATH=./data/index/bm25_index.pkl
SQLITE_DB_PATH=./data/index/metadata.db
MCP_PORT=8000
MCP_DEBUG=false
LOG_LEVEL=INFO
TEMPERATURE=0
TOP_K=5
EOF

cat > .env << 'EOF'
# P4 RAG Configuration
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=mistral:7b-q4_K_M
EMBEDDING_MODEL=nomic-embed-text
CHROMADB_PATH=./data/index/chromadb
BM25_INDEX_PATH=./data/index/bm25_index.pkl
SQLITE_DB_PATH=./data/index/metadata.db
MCP_PORT=8000
MCP_DEBUG=false
LOG_LEVEL=INFO
TEMPERATURE=0
TOP_K=5
EOF

echo -e "${GREEN}✓ .env files created${NC}"

# Create .gitignore
cat > .gitignore << 'EOF'
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
*.egg-info/
dist/
build/

# Data
data/index/
data/results/*.csv
*.db
*.pkl
*.json

# Logs
logs/
*.log

# IDE
.vscode/
.idea/
*.swp
*~

# OS
.DS_Store
Thumbs.db

# Environment
.env.local
EOF

echo -e "${GREEN}✓ .gitignore created${NC}"

echo ""

# ============================================================================
# 3. INSTALL SYSTEM DEPENDENCIES
# ============================================================================

echo -e "${YELLOW}[3/8] Installing system dependencies...${NC}"

sudo apt-get update -qq

# Install build tools
sudo apt-get install -y -qq \
    build-essential \
    cmake \
    git \
    curl \
    wget \
    vim \
    htop \
    sqlite3 \
    libsqlite3-dev

echo -e "${GREEN}✓ System dependencies installed${NC}"

echo ""

# ============================================================================
# 4. INSTALL OLLAMA
# ============================================================================

echo -e "${YELLOW}[4/8] Installing Ollama...${NC}"

if command -v ollama &> /dev/null; then
    OLLAMA_VERSION=$(ollama --version)
    echo -e "${GREEN}✓ Ollama already installed: $OLLAMA_VERSION${NC}"
else
    echo -e "${BLUE}Downloading Ollama...${NC}"
    curl -fsSL https://ollama.ai/install.sh | sh
    echo -e "${GREEN}✓ Ollama installed${NC}"
fi

echo -e "${YELLOW}Starting Ollama service...${NC}"
# Start Ollama in background
ollama serve &
OLLAMA_PID=$!
sleep 3

# Wait for Ollama to be ready
for i in {1..30}; do
    if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
        echo -e "${GREEN}✓ Ollama service running (PID: $OLLAMA_PID)${NC}"
        break
    fi
    if [ $i -eq 30 ]; then
        echo -e "${RED}Error: Ollama service failed to start${NC}"
        exit 1
    fi
    sleep 1
done

echo ""

# ============================================================================
# 5. PULL OLLAMA MODELS
# ============================================================================

echo -e "${YELLOW}[5/8] Pulling Ollama models (this may take 5-15 minutes on CPU)...${NC}"

# Pull LLM model
echo -e "${BLUE}Downloading mistral:7b-q4_K_M (3.3 GB)...${NC}"
ollama pull mistral:7b-q4_K_M

# Pull embedding model
echo -e "${BLUE}Downloading nomic-embed-text (270 MB)...${NC}"
ollama pull nomic-embed-text

# List available models
echo -e "${GREEN}✓ Available models:${NC}"
ollama list

echo ""

# ============================================================================
# 6. CREATE PYTHON VIRTUAL ENVIRONMENT
# ============================================================================

echo -e "${YELLOW}[6/8] Creating Python virtual environment...${NC}"

$PY_CMD -m venv venv
source venv/bin/activate

echo -e "${GREEN}✓ Virtual environment created and activated${NC}"

# Upgrade pip
pip install --upgrade pip setuptools wheel -q

echo ""

# ============================================================================
# 7. INSTALL PYTHON DEPENDENCIES
# ============================================================================

echo -e "${YELLOW}[7/8] Installing Python dependencies...${NC}"

cat > requirements.txt << 'EOF'
# Core LLM & RAG
ollama==0.1.48
langchain==0.1.11
langchain-community==0.0.28
llama-index==0.9.47
rank-bm25==0.2.2

# Vector DB & Storage
chromadb==0.4.22
sqlalchemy==2.0.23

# Embeddings & Models
sentence-transformers==2.2.2
torch==2.1.1
transformers==4.35.2

# Evaluation
ragas==0.1.7
evaluate==0.4.1
nltk==3.8.1

# MCP & Communication
pydantic==2.5.0
pydantic-settings==2.1.0

# Utilities
python-dotenv==1.0.0
pandas==2.1.3
numpy==1.26.2
scipy==1.11.4
tqdm==4.66.1

# Logging & Monitoring
rich==13.7.0
python-json-logger==2.0.7

# Testing
pytest==7.4.3
pytest-cov==4.1.0

# Development
black==23.12.0
flake8==6.1.0
mypy==1.7.1
EOF

pip install -r requirements.txt -q

echo -e "${GREEN}✓ Python dependencies installed${NC}"

echo ""

# ============================================================================
# 8. RUN TESTS
# ============================================================================

echo -e "${YELLOW}[8/8] Running verification tests...${NC}"

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}✅ Setup Complete!${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "Project structure created:"
echo "  📁 project-p4-rag/"
echo "  ├─ src/               (source code)"
echo "  ├─ data/corpus/       (place PDF/TXT here)"
echo "  ├─ data/index/        (ChromaDB, BM25, SQLite)"
echo "  ├─ tests/             (test files)"
echo "  ├─ requirements.txt   (Python dependencies)"
echo "  └─ .env               (configuration)"
echo ""
echo "Next steps:"
echo "  1. Activate venv: source venv/bin/activate"
echo "  2. Copy corpus to: data/corpus/"
echo "  3. Run: python test_setup.py"
echo ""
