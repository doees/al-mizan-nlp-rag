"""Orkestrasi data + 12 metode retrieval + LLM RAG Bahasa Indonesia."""
from __future__ import annotations

from .config import BEST_RETRIEVER, K_HADITH, K_QUESTIONS, K_QURAN, N_CONTEXT
from .data import load_corpora
from .generator import build_prompt, check_citations, generate
from .retrievers import (
    BM25OkapiRetriever,
    BM25PlusRetriever,
    DenseBgeM3Retriever,
    DenseE5Retriever,
    DenseNomicRetriever,
    Doc2VecRetriever,
    HybridRRFRetriever,
    RerankRetriever,
    SpladeRetriever,
    TfidfRetriever,
    WeightedHybridRetriever,
    Word2VecRetriever,
)

METHODS = [
    "tfidf",
    "bm25",
    "bm25plus",
    "word2vec",
    "doc2vec",
    "splade",
    "e5_small",
    "nomic_v2",
    "bge_m3",
    "hybrid_rrf",
    "hybrid_weighted_3way",
    "rerank",
]

_built: dict[tuple, object] = {}


def build_retriever(
    method: str,
    corpus_name: str,
    df,
    best_dense_method: str = "bge_m3",
    weighted_weights: tuple[float, float, float] = (0.15, 0.25, 0.60),
    rerank_base: str | None = None,
):
    """Membuat (atau mengambil dari cache) retriever `method` untuk satu korpus."""
    key = (method, corpus_name, len(df), best_dense_method, weighted_weights, rerank_base)
    if key not in _built:
        _built[key] = _make_retriever(
            method, corpus_name, df, best_dense_method, weighted_weights, rerank_base
        )
    return _built[key]


def _make_retriever(
    method: str,
    corpus_name: str,
    df,
    best_dense_method: str,
    weighted_weights: tuple[float, float, float],
    rerank_base: str | None,
):
    if method == "tfidf":
        return TfidfRetriever(df.index, df["search_text"])
    if method == "bm25":
        return BM25OkapiRetriever(df.index, df["search_text"])
    if method == "bm25plus":
        return BM25PlusRetriever(df.index, df["search_text"])
    if method == "word2vec":
        return Word2VecRetriever(corpus_name, df.index)
    if method == "doc2vec":
        return Doc2VecRetriever(corpus_name, df.index)
    if method == "splade":
        return SpladeRetriever(corpus_name, df.index)
    if method == "e5_small":
        return DenseE5Retriever(corpus_name, df.index)
    if method in ("nomic_v2", "dense"):
        return DenseNomicRetriever(corpus_name, df.index)
    if method == "bge_m3":
        return DenseBgeM3Retriever(corpus_name, df.index)
    if method in ("hybrid_rrf", "hybrid"):
        return HybridRRFRetriever([
            build_retriever("bm25", corpus_name, df),
            build_retriever(best_dense_method, corpus_name, df),
        ])
    if method == "hybrid_weighted_3way":
        return WeightedHybridRetriever(
            [
                build_retriever("bm25plus", corpus_name, df),
                build_retriever("splade", corpus_name, df),
                build_retriever(best_dense_method, corpus_name, df),
            ],
            weights=list(weighted_weights),
        )
    if method == "rerank":
        base_name = rerank_base or "hybrid_weighted_3way"
        base = build_retriever(
            base_name, corpus_name, df, best_dense_method=best_dense_method, weighted_weights=weighted_weights
        )
        return RerankRetriever(base, df["search_text"])
    raise ValueError(f"method tidak dikenali: {method}. Pilih dari {METHODS}")


def shorten(text: str, n_words: int) -> str:
    words = str(text).split()
    return " ".join(words[:n_words]) + (" ..." if len(words) > n_words else "")


class IslamQAChatbot:
    def __init__(self, method: str = BEST_RETRIEVER, corpora=None):
        self.method = method
        self.corpora = corpora if corpora is not None else load_corpora()
        self.retrievers = {name: build_retriever(method, name, df) for name, df in self.corpora.items()}

    def search(self, corpus: str, query: str, k: int):
        df = self.corpora[corpus]
        return [{**df.loc[doc_id].to_dict(), "score": score}
                for doc_id, score in self.retrievers[corpus].search(query, k)]

    def retrieve_questions(self, query: str, k: int = K_QUESTIONS):
        return {"islamqa": self.search("islamqa", query, k)}

    def retrieve_dalil(self, query: str, k_quran: int = K_QURAN, k_hadith: int = K_HADITH):
        return {"quran": self.search("quran", query, k_quran),
                "hadith": self.search("hadith", query, k_hadith)}

    @staticmethod
    def sources_for_llm(results: dict, n: int = N_CONTEXT):
        sources = []
        for r in results.get("islamqa", [])[:n]:
            sources.append((f"QA-{r['doc_id']}", f"Pertanyaan: {r['judul']}\nJawaban: {shorten(r['jawaban'], 150)}"))
        for r in results.get("quran", [])[:n]:
            sources.append((f"QS {r['doc_id']}", r["text_id"]))
        for r in results.get("hadith", [])[:n]:
            sources.append((r["doc_id"], shorten(r["text_id"], 100)))
        return sources

    def answer(self, query: str, results: dict, model: str, stream: bool = False):
        prompt = build_prompt(query, self.sources_for_llm(results))
        return generate(prompt, model, stream=stream)

    def citations(self, answer: str, results: dict):
        ids = [sid for sid, _ in self.sources_for_llm(results)]
        return check_citations(answer, ids)
