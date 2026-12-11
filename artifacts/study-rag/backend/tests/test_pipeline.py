"""Kiểm thử pipeline bằng model embedding GIẢ (băm từ -> vector).

Mục đích chỉ là kiểm tra logic code (metrics, file xuất ra) mà không cần tải model
thật. KẾT QUẢ THỰC NGHIỆM THẬT phải lấy từ `python backend/pipeline.py`.

Chạy:  python -m unittest discover -s artifacts/study-rag/backend/tests -v
"""

import csv
import json
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

import pipeline  # noqa: E402
import rag_engine  # noqa: E402


class FakeEmbedding:
    """Bag-of-words băm 384 chiều, xác định (không phụ thuộc PYTHONHASHSEED)."""

    def __init__(self, model_name: str = "") -> None:
        self.model_name = model_name

    def embed(self, texts):
        for text in texts:
            vector = np.zeros(384, dtype=np.float32)
            for token in rag_engine.tokenize(text):
                code = zlib.crc32(token.encode("utf-8"))
                vector[code % 384] += 1.0 if (code >> 9) & 1 else -1.0
            yield vector


_ENGINE = None


def get_engine() -> rag_engine.RagEngine:
    global _ENGINE
    if _ENGINE is None:
        rag_engine.TextEmbedding = FakeEmbedding
        engine = rag_engine.RagEngine()
        engine.initialize()
        assert engine.status == "ready", engine.error
        _ENGINE = engine
    return _ENGINE


class MetricTests(unittest.TestCase):
    def test_retrieval_metrics_known_values(self):
        gold = {("a.pdf", 1), ("a.pdf", 2)}
        metrics = pipeline.retrieval_metrics([("a.pdf", 9), ("a.pdf", 2), ("a.pdf", 1)], gold)
        self.assertEqual(metrics["hit_at_3"], 1.0)
        self.assertAlmostEqual(metrics["reciprocal_rank"], 0.5)
        self.assertAlmostEqual(metrics["precision_at_3"], 2 / 3)
        self.assertAlmostEqual(metrics["recall_at_3"], 1.0)
        miss = pipeline.retrieval_metrics([("b.pdf", 1)], gold)
        self.assertEqual((miss["hit_at_3"], miss["reciprocal_rank"], miss["ndcg_at_3"]), (0.0, 0.0, 0.0))

    def test_metrics_match_app_evaluation(self):
        """pipeline.py phải cho đúng số mà trang Đánh giá của ứng dụng hiển thị."""
        engine = get_engine()
        rows = pipeline.evaluate_all(engine)
        mine = {(s["strategy"], s["method"]): s for s in pipeline.summarize(rows)}
        for app in engine.evaluate()["results"]:
            ours = mine[(app["strategy"], app["retrievalMode"])]
            self.assertAlmostEqual(ours["precision_at_3"], app["precisionAt3"], places=3)
            self.assertAlmostEqual(ours["recall_at_3"], app["recallAt3"], places=3)
            self.assertAlmostEqual(ours["hit_at_3"], app["hitAt3"], places=3)
            self.assertAlmostEqual(ours["mrr"], app["mrr"], places=3)
            self.assertAlmostEqual(ours["ndcg_at_3"], app["ndcgAt3"], places=3)


class RetrievalTests(unittest.TestCase):
    def test_keyword_search_shape(self):
        engine = get_engine()
        found = engine.keyword_search("Machine learning là gì", "recursive", 5)["results"]
        self.assertTrue(1 <= len(found) <= 5)
        pages = [(h["source"], h["page"]) for h in found]
        self.assertEqual(len(pages), len(set(pages)), "phải loại trùng trang")
        self.assertEqual([h["keywordRank"] for h in found][0], 1)
        self.assertEqual(engine.keyword_search("   ", "fixed", 3)["results"], [])

    def test_rrf_scores_use_both_rankings(self):
        engine = get_engine()
        hits = engine.search("hồi quy tuyến tính là gì", "recursive", "hybrid", 5)["results"]
        for hit in hits:
            expected = sum(
                1 / (rag_engine.RRF_K + r)
                for r in (hit["semanticRank"], hit["keywordRank"])
                if r
            )
            self.assertAlmostEqual(hit["score"], expected, places=9)


class EndToEndTests(unittest.TestCase):
    def test_pipeline_outputs(self):
        get_engine()
        with tempfile.TemporaryDirectory() as tmp:
            code = pipeline.main(["--results-dir", tmp])
            self.assertEqual(code, 0)
            out = Path(tmp)
            with (out / "per_question_results.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 15 * 2 * 3)
            with (out / "evaluation_questions_with_metrics.csv").open(encoding="utf-8-sig") as f:
                wide = list(csv.DictReader(f))
            self.assertEqual(len(wide), 15)
            for col in ("id", "query_type", "question", "ground_truth_source_page_section", "recursive/hybrid Hit@3"):
                self.assertIn(col, wide[0])
            analysis = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
            for key in ("hybrid_vs_single", "failures_recursive_hybrid", "chunking_differences", "rrf_example"):
                self.assertIn(key, analysis)
            log = json.loads((out / "pipeline_log.json").read_text(encoding="utf-8"))
            self.assertEqual(log["embedding_dimension"], 384)
            try:
                import openpyxl
            except ImportError:
                return
            book = openpyxl.load_workbook(out / "evaluation_questions_with_metrics.xlsx")
            self.assertEqual(book.sheetnames, ["Cau_hoi_va_ket_qua", "Tong_hop", "Theo_loai_cau_hoi"])


class CleaningTests(unittest.TestCase):
    def test_clean_page_text_counts(self):
        try:
            import ingest
        except ImportError:  # chưa cài pymupdf
            self.skipTest("pymupdf chưa được cài")
        ingest.reset_clean_stats()
        cleaned = ingest.clean_page_text("tự động-\nhóa   rất  hay\n\n\n\nđoạn mới")
        self.assertEqual(cleaned, "tự độnghóa rất hay\n\nđoạn mới")
        self.assertEqual(ingest.CLEAN_STATS["dehyphenated_words"], 1)
        self.assertEqual(ingest.CLEAN_STATS["blank_line_runs_collapsed"], 1)


if __name__ == "__main__":
    unittest.main()
