"""Hybrid retrieval over the page-cited course corpus."""

from __future__ import annotations

import gzip
import json
import math
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import os

import numpy as np
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

# FAISS là tùy chọn: nếu không nạp được (ví dụ Windows Smart App Control chặn DLL
# chưa ký, hoặc đặt RAG_DISABLE_FAISS=1) thì dùng bản numpy tương đương.
# Với vài nghìn vector, tìm kiếm brute-force bằng numpy chỉ mất vài mili-giây.
try:
    if os.environ.get("RAG_DISABLE_FAISS") == "1":
        raise ImportError("FAISS disabled by RAG_DISABLE_FAISS")
    import faiss  # type: ignore

    def normalize_l2(vectors: np.ndarray) -> None:
        faiss.normalize_L2(vectors)

    def make_flat_ip_index(dim: int):
        return faiss.IndexFlatIP(dim)

    VECTOR_BACKEND = "faiss"
except Exception as _faiss_error:  # noqa: BLE001
    import logging as _logging

    _logging.getLogger("rag_engine").warning(
        "FAISS không dùng được (%s: %s) - chuyển sang tìm kiếm numpy.",
        type(_faiss_error).__name__,
        _faiss_error,
    )

    def normalize_l2(vectors: np.ndarray) -> None:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors /= norms

    class _NumpyFlatIP:
        def __init__(self, dim: int) -> None:
            self.vectors = np.zeros((0, dim), dtype=np.float32)

        def add(self, vectors: np.ndarray) -> None:
            self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)

        def search(self, queries: np.ndarray, k: int):
            scores = queries @ self.vectors.T
            k = min(k, scores.shape[1])
            top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            top_scores = np.take_along_axis(scores, top, axis=1)
            order = np.argsort(-top_scores, axis=1)
            return (
                np.take_along_axis(top_scores, order, axis=1),
                np.take_along_axis(top, order, axis=1),
            )

    def make_flat_ip_index(dim: int):
        return _NumpyFlatIP(dim)

    VECTOR_BACKEND = "numpy"


APP_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = APP_DIR / "data"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RRF_K = 60
BM25_CANDIDATES = 8
FAISS_CANDIDATES = 8
STRATEGIES = ("fixed", "recursive")
MODES = ("semantic", "hybrid")


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text).lower()
    return re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)


def load_gzip_json(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON list in {path.name}")
    return value


def page_key(hit: dict[str, Any]) -> tuple[str, int]:
    return hit["source"], int(hit["page"])


class RagEngine:
    def __init__(self) -> None:
        self.status = "loading"
        self.error: str | None = None
        self.model: TextEmbedding | None = None
        self.indices: dict[str, dict[str, Any]] = {}
        self.questions: list[dict[str, Any]] = []
        self.stats: dict[str, Any] = {}
        self._evaluation_cache: dict[str, Any] | None = None

    def initialize(self) -> None:
        try:
            stats_path = DATA_DIR / "corpus_stats.json"
            if not stats_path.exists():
                raise FileNotFoundError(
                    "Corpus data is missing. Run backend/ingest.py to process the two PDFs."
                )
            self.stats = json.loads(stats_path.read_text(encoding="utf-8"))
            self.questions = json.loads(
                (DATA_DIR / "evaluation_questions.json").read_text(encoding="utf-8")
            )
            self.model = TextEmbedding(model_name=MODEL_NAME)

            for strategy in STRATEGIES:
                chunks = load_gzip_json(DATA_DIR / f"chunks_{strategy}.json.gz")
                if not chunks:
                    raise ValueError(f"No chunks were generated for {strategy}.")
                vectors = np.asarray(
                    list(self.model.embed([chunk["text"] for chunk in chunks])),
                    dtype=np.float32,
                )
                normalize_l2(vectors)
                index = make_flat_ip_index(vectors.shape[1])
                index.add(vectors)
                tokenized_chunks = [tokenize(chunk["text"]) for chunk in chunks]
                bm25 = BM25Okapi(tokenized_chunks)
                self.indices[strategy] = {
                    "chunks": chunks,
                    "faiss": index,
                    "bm25": bm25,
                }

            self.status = "ready"
        except Exception as error:  # surfaced through the status endpoint
            self.error = f"{type(error).__name__}: {error}"
            self.status = "error"

    def search(
        self, question: str, strategy: str, retrieval_mode: str, top_k: int
    ) -> dict[str, Any]:
        if self.status != "ready" or self.model is None:
            raise RuntimeError(self.error or "The retrieval model is still loading.")
        if strategy not in self.indices:
            raise ValueError("Unknown chunking strategy.")
        if retrieval_mode not in MODES:
            raise ValueError("Unknown retrieval mode.")

        started = time.perf_counter()
        collection = self.indices[strategy]
        chunks: list[dict[str, Any]] = collection["chunks"]
        query_vector = np.asarray(
            list(self.model.embed([question])), dtype=np.float32
        )
        normalize_l2(query_vector)
        similarities, semantic_indices = collection["faiss"].search(
            query_vector, min(FAISS_CANDIDATES, len(chunks))
        )

        semantic_rank: dict[int, int] = {}
        semantic_score: dict[int, float] = {}
        for rank, (chunk_index, similarity) in enumerate(
            zip(semantic_indices[0], similarities[0]), start=1
        ):
            if chunk_index >= 0:
                semantic_rank[int(chunk_index)] = rank
                semantic_score[int(chunk_index)] = float(similarity)

        keyword_rank: dict[int, int] = {}
        terms = tokenize(question)
        if terms:
            scores = collection["bm25"].get_scores(terms)
            sorted_indices = np.argsort(scores)[::-1]
            rank = 0
            for chunk_index in sorted_indices:
                if scores[chunk_index] <= 0:
                    break
                rank += 1
                keyword_rank[int(chunk_index)] = rank
                if rank >= BM25_CANDIDATES:
                    break

        if retrieval_mode == "semantic":
            candidate_indices = list(semantic_rank)
            candidate_indices.sort(key=lambda idx: semantic_rank[idx])
            scored = [
                (idx, semantic_score[idx]) for idx in candidate_indices[:top_k]
            ]
        else:
            fused: dict[int, float] = {}
            for chunk_index, rank in semantic_rank.items():
                fused[chunk_index] = fused.get(chunk_index, 0.0) + 1 / (
                    RRF_K + rank
                )
            for chunk_index, rank in keyword_rank.items():
                fused[chunk_index] = fused.get(chunk_index, 0.0) + 1 / (
                    RRF_K + rank
                )
            ordered = sorted(fused, key=lambda idx: (-fused[idx], idx))
            scored = [(idx, fused[idx]) for idx in ordered]

        results: list[dict[str, Any]] = []
        seen_pages: set[tuple[str, int]] = set()
        for chunk_index, score in scored:
            chunk = chunks[chunk_index]
            key = page_key(chunk)
            if key in seen_pages:
                continue
            seen_pages.add(key)
            results.append(
                {
                    "chunkId": int(chunk["chunk_id"]),
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "documentTitle": chunk["document_title"],
                    "course": chunk["course"],
                    "page": int(chunk["page"]),
                    "section": chunk["section"],
                    "score": float(score),
                    "semanticRank": semantic_rank.get(chunk_index),
                    "keywordRank": keyword_rank.get(chunk_index),
                    "semanticScore": semantic_score.get(chunk_index, 0.0),
                }
            )
            if len(results) >= top_k:
                break

        return {
            "results": results,
            "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
            "bestSimilarity": max(semantic_score.values(), default=0.0),
            "candidateCounts": {
                "bm25": len(keyword_rank),
                "faiss": len(semantic_rank),
            },
        }

    def keyword_search(self, question: str, strategy: str, top_k: int) -> dict[str, Any]:
        """BM25 đứng riêng (không embedding): baseline cho thực nghiệm so sánh.

        Dùng cùng danh sách chunk, cùng số ứng viên (BM25_CANDIDATES) và cùng cách
        loại trùng trang như search(), nên so sánh với semantic/hybrid là công bằng.
        """
        if self.status != "ready":
            raise RuntimeError(self.error or "The retrieval model is still loading.")
        if strategy not in self.indices:
            raise ValueError("Unknown chunking strategy.")
        started = time.perf_counter()
        collection = self.indices[strategy]
        chunks: list[dict[str, Any]] = collection["chunks"]
        terms = tokenize(question)
        keyword_rank: dict[int, int] = {}
        scores = np.zeros(len(chunks))
        if terms:
            scores = collection["bm25"].get_scores(terms)
            for rank, chunk_index in enumerate(np.argsort(scores)[::-1], start=1):
                if scores[chunk_index] <= 0 or rank > BM25_CANDIDATES:
                    break
                keyword_rank[int(chunk_index)] = rank
        results: list[dict[str, Any]] = []
        seen_pages: set[tuple[str, int]] = set()
        for chunk_index, rank in keyword_rank.items():
            chunk = chunks[chunk_index]
            key = page_key(chunk)
            if key in seen_pages:
                continue
            seen_pages.add(key)
            results.append(
                {
                    "chunkId": int(chunk["chunk_id"]),
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "documentTitle": chunk["document_title"],
                    "course": chunk["course"],
                    "page": int(chunk["page"]),
                    "section": chunk["section"],
                    "score": float(scores[chunk_index]),
                    "semanticRank": None,
                    "keywordRank": rank,
                    "semanticScore": 0.0,
                }
            )
            if len(results) >= top_k:
                break
        return {
            "results": results,
            "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
        }

    def evaluate(self) -> dict[str, Any]:
        if self.status != "ready":
            raise RuntimeError(self.error or "The retrieval model is still loading.")
        if self._evaluation_cache is not None:
            return self._evaluation_cache

        results: list[dict[str, Any]] = []
        result_lookup: dict[tuple[str, str], dict[str, Any]] = {}
        for strategy in STRATEGIES:
            for mode in MODES:
                precisions: list[float] = []
                recalls: list[float] = []
                hits: list[float] = []
                reciprocal_ranks: list[float] = []
                ndcgs: list[float] = []
                query_times: list[float] = []

                for question in self.questions:
                    retrieval = self.search(
                        question["question"], strategy, mode, top_k=3
                    )
                    query_times.append(retrieval["elapsedMs"])
                    hits_found = retrieval["results"]
                    gold = {
                        (reference["source"], int(reference["page"]))
                        for reference in question["groundTruth"]
                    }
                    ranked = [page_key(hit) for hit in hits_found]
                    relevant_ranks = [
                        rank for rank, key in enumerate(ranked, start=1) if key in gold
                    ]
                    relevant_count = len(set(ranked) & gold)
                    precisions.append(relevant_count / 3)
                    recalls.append(relevant_count / len(gold) if gold else 0.0)
                    hits.append(1.0 if relevant_ranks else 0.0)
                    reciprocal_ranks.append(
                        1 / relevant_ranks[0] if relevant_ranks else 0.0
                    )
                    dcg = sum(
                        1 / math.log2(rank + 1) for rank in relevant_ranks if rank <= 3
                    )
                    ideal_count = min(len(gold), 3)
                    ideal_dcg = sum(
                        1 / math.log2(rank + 1)
                        for rank in range(1, ideal_count + 1)
                    )
                    ndcgs.append(dcg / ideal_dcg if ideal_dcg else 0.0)

                item = {
                    "strategy": strategy,
                    "retrievalMode": mode,
                    "precisionAt3": round(float(np.mean(precisions)), 4),
                    "recallAt3": round(float(np.mean(recalls)), 4),
                    "hitAt3": round(float(np.mean(hits)), 4),
                    "mrr": round(float(np.mean(reciprocal_ranks)), 4),
                    "ndcgAt3": round(float(np.mean(ndcgs)), 4),
                    "averageQueryTimeMs": round(float(np.mean(query_times)), 2),
                }
                results.append(item)
                result_lookup[(strategy, mode)] = item

        difference = max(
            self.questions,
            key=lambda question: self._strategy_difference(question),
        )
        fixed_hits = self.search(difference["question"], "fixed", "hybrid", 3)[
            "results"
        ]
        recursive_hits = self.search(
            difference["question"], "recursive", "hybrid", 3
        )["results"]
        fixed_keys = {page_key(hit) for hit in fixed_hits}
        recursive_keys = {page_key(hit) for hit in recursive_hits}
        best_question = max(
            self.questions,
            key=lambda question: self._question_hit(question, "recursive", "hybrid"),
        )
        failure_question = min(
            self.questions,
            key=lambda question: self._question_hit(question, "fixed", "hybrid"),
        )
        failed_hits = self.search(
            failure_question["question"], "fixed", "hybrid", 3
        )["results"]
        notes = [
            (
                "Trường hợp tốt: "
                f"{best_question['question']} — Hybrid/recursive "
                f"Hit@3={self._question_hit(best_question, 'recursive', 'hybrid'):.0f}; "
                "đối chiếu citation với trang ground truth."
            ),
            (
                "Trường hợp cần phân tích lỗi: "
                f"{failure_question['question']} — Fixed/Hybrid "
                f"Hit@3={self._question_hit(failure_question, 'fixed', 'hybrid'):.0f}; "
                f"Top-3 trả về {self._format_pages(failed_hits) or 'không có đoạn'}."
            ),
            (
                "Khác biệt chunking: "
                f"{difference['question']} — số trang Top-3 riêng biệt giữa Fixed và "
                f"Recursive là {len(fixed_keys.symmetric_difference(recursive_keys))}; "
                f"Fixed: {self._format_pages(fixed_hits) or 'trống'}, "
                f"Recursive: {self._format_pages(recursive_hits) or 'trống'}."
            ),
            (
                "Cấu hình: BM25 Top-8 + FAISS Top-8, RRF k=60, lấy tối đa Top-5; "
                "cùng một chunk_id được chia sẻ giữa BM25 và FAISS."
            ),
            (
                "Precision@3 = số trang liên quan trong 3 kết quả chia 3; "
                "Recall@3 = số trang ground truth tìm được chia tổng số trang ground truth."
            ),
        ]
        self._evaluation_cache = {
            "questions": self.questions,
            "results": results,
            "notes": notes,
        }
        return self._evaluation_cache

    def _question_hit(self, question: dict[str, Any], strategy: str, mode: str) -> float:
        found = self.search(question["question"], strategy, mode, 3)["results"]
        actual = {page_key(hit) for hit in found}
        gold = {
            (reference["source"], int(reference["page"]))
            for reference in question["groundTruth"]
        }
        return 1.0 if actual & gold else 0.0

    def _strategy_difference(self, question: dict[str, Any]) -> int:
        fixed = self.search(question["question"], "fixed", "hybrid", 3)["results"]
        recursive = self.search(
            question["question"], "recursive", "hybrid", 3
        )["results"]
        return len(
            {page_key(hit) for hit in fixed}.symmetric_difference(
                {page_key(hit) for hit in recursive}
            )
        )

    @staticmethod
    def _format_pages(hits: list[dict[str, Any]]) -> str:
        return ", ".join(
            f"{hit['source']} trang {hit['page']}" for hit in hits
        )
