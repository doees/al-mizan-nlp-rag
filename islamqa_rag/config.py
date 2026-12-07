"""Pengaturan utama AL-MIZAN v2 (100% Bahasa Indonesia)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EMB_DIR = ROOT / "embeddings"
OUTPUTS_DIR = ROOT / "outputs"

# Simpan cache HuggingFace di C: (hindari sync Google Drive)
HF_CACHE = Path(os.environ.get("HF_HOME", r"C:\Users\does\.cache\huggingface"))
os.environ.setdefault("HF_HOME", str(HF_CACHE))

# Konfigurasi Retriever & LLM (akan diperbarui otomatis setelah benchmark)
BEST_RETRIEVER = "nomic_v2"
DEFAULT_LLM = "gemma3:4b"

# Model Embeddings & Sparse Neural & Reranker
SPLADE_MODEL = "opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1"
E5_MODEL = "intfloat/multilingual-e5-small"
NOMIC_MODEL = "nomic-embed-text-v2-moe"
BGEM3_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

# Awalan (prefix) model asymmetric embedding
NOMIC_QUERY_PREFIX = "search_query: "
NOMIC_DOC_PREFIX = "search_document: "
E5_QUERY_PREFIX = "query: "
E5_DOC_PREFIX = "passage: "

# Hybrid & Rerank
RRF_K = 60
HYBRID_DEPTH = 100
RERANK_DEPTH = 50
SPLADE_TOP_K_TOKENS = 128

# Jumlah hasil default UI
K_QUESTIONS = 5
K_QURAN = 5
K_HADITH = 5
N_CONTEXT = 3

# Pengaturan LLM Ollama
LLM_OPTIONS = {"temperature": 0.1, "num_ctx": 4096, "num_predict": 600}
