#!/usr/bin/env python3
"""Pipeline xử lý dữ liệu và đánh giá truy xuất cho Study RAG.

Chạy từ đầu đến cuối các bước của đồ án:

    1. Đọc dữ liệu      : trích văn bản từng trang PDF   (ingest.py, cần PDF trong data/raw/)
    2. Làm sạch         : nối từ bị ngắt dòng, gom khoảng trắng
    3. Chunking         : fixed-size và recursive (có overlap, giữ nguồn/trang/mục)
    4. Embedding        : paraphrase-multilingual-MiniLM-L12-v2 (FastEmbed, chạy cục bộ)
    5. Chỉ mục          : BM25 (từ khóa) + FAISS IndexFlatIP (ngữ nghĩa)
    6. Hợp nhất RRF     : Reciprocal Rank Fusion, k = 60
    7. Đánh giá         : 15 câu hỏi x 2 chunking x 3 phương pháp (BM25 / FAISS / Hybrid-RRF)

Kết quả ghi vào thư mục results/ (CSV, XLSX, JSON) để dùng cho báo cáo.

Cách dùng (từ thư mục gốc dự án):

    python artifacts/study-rag/backend/pipeline.py                # dùng chunk có sẵn trong data/
    python artifacts/study-rag/backend/pipeline.py --reingest     # đọc lại PDF trong data/raw/
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

import rag_engine  # noqa: E402
from rag_engine import RRF_K, STRATEGIES, RagEngine, page_key  # noqa: E402

ROOT_DIR = BACKEND_DIR.parents[2]
DEFAULT_RESULTS_DIR = ROOT_DIR / "results"

METHODS = ("bm25", "semantic", "hybrid")
METHOD_LABELS = {
    "bm25": "BM25",
    "semantic": "FAISS (semantic)",
    "hybrid": "Hybrid (BM25 + FAISS, RRF)",
}
STRATEGY_LABELS = {"fixed": "Fixed-size", "recursive": "Recursive"}
TOP_K = 3  # các metric @3 như trang Đánh giá của ứng dụng


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def retrieval_metrics(
    ranked: list[tuple[str, int]], gold: set[tuple[str, int]], k: int = TOP_K
) -> dict[str, float]:
    """Metric mức *trang* (nguồn + số trang), cùng định nghĩa với RagEngine.evaluate()."""
    relevant_ranks = [rank for rank, key in enumerate(ranked, start=1) if key in gold]
    relevant_count = len(set(ranked) & gold)
    dcg = sum(1 / math.log2(rank + 1) for rank in relevant_ranks if rank <= k)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(gold), k) + 1))
    return {
        "precision_at_3": relevant_count / k,
        "recall_at_3": relevant_count / len(gold) if gold else 0.0,
        "hit_at_3": 1.0 if relevant_ranks else 0.0,
        "reciprocal_rank": 1 / relevant_ranks[0] if relevant_ranks else 0.0,
        "ndcg_at_3": dcg / ideal if ideal else 0.0,
    }


def gold_pages(question: dict[str, Any]) -> set[tuple[str, int]]:
    return {(ref["source"], int(ref["page"])) for ref in question["groundTruth"]}


def gold_text(question: dict[str, Any]) -> str:
    return " | ".join(
        f"{ref['source']} — trang {ref['page']} — {ref['section']}"
        for ref in question["groundTruth"]
    )


def search_with(
    engine: RagEngine, question: str, strategy: str, method: str, top_k: int
) -> dict[str, Any]:
    if method == "bm25":
        return engine.keyword_search(question, strategy, top_k)
    return engine.search(question, strategy, method, top_k)


# --------------------------------------------------------------------------- #
# Đánh giá
# --------------------------------------------------------------------------- #
def evaluate_all(engine: RagEngine) -> list[dict[str, Any]]:
    """Một dòng cho mỗi (câu hỏi, chunking, phương pháp)."""
    rows: list[dict[str, Any]] = []
    for strategy in STRATEGIES:
        for method in METHODS:
            for question in engine.questions:
                retrieval = search_with(
                    engine, question["question"], strategy, method, TOP_K
                )
                hits = retrieval["results"]
                ranked = [page_key(hit) for hit in hits]
                gold = gold_pages(question)
                rows.append(
                    {
                        "id": question["id"],
                        "query_type": question["queryType"],
                        "question": question["question"],
                        "ground_truth": gold_text(question),
                        "strategy": strategy,
                        "method": method,
                        "top3_pages": "; ".join(
                            f"{h['source']} tr.{h['page']}" for h in hits
                        ),
                        "gold_found": len(set(ranked) & gold),
                        "gold_total": len(gold),
                        **retrieval_metrics(ranked, gold),
                        "query_time_ms": retrieval["elapsedMs"],
                    }
                )
    return rows


def summarize(rows: list[dict[str, Any]], by_type: bool = False) -> list[dict[str, Any]]:
    metric_keys = (
        "precision_at_3",
        "recall_at_3",
        "hit_at_3",
        "reciprocal_rank",
        "ndcg_at_3",
        "query_time_ms",
    )
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["strategy"], row["method"]) + (
            (row["query_type"],) if by_type else ()
        )
        groups.setdefault(key, []).append(row)
    summary = []
    for key, members in groups.items():
        item: dict[str, Any] = {"strategy": key[0], "method": key[1]}
        if by_type:
            item["query_type"] = key[2]
        item["questions"] = len(members)
        for metric in metric_keys:
            item["mrr" if metric == "reciprocal_rank" else metric] = round(
                float(np.mean([m[metric] for m in members])), 4
            )
        summary.append(item)
    return summary


def build_analysis(engine: RagEngine, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Các số liệu phục vụ phần phân tích trong báo cáo."""
    index = {(r["id"], r["strategy"], r["method"]): r for r in rows}
    questions = {q["id"]: q for q in engine.questions}

    # 1) Hybrid so với từng phương pháp đơn (theo Reciprocal Rank, mỗi chunking)
    comparisons = []
    for strategy in STRATEGIES:
        for other in ("bm25", "semantic"):
            better = worse = tie = 0
            for qid in questions:
                hybrid_rr = index[(qid, strategy, "hybrid")]["reciprocal_rank"]
                other_rr = index[(qid, strategy, other)]["reciprocal_rank"]
                if hybrid_rr > other_rr:
                    better += 1
                elif hybrid_rr < other_rr:
                    worse += 1
                else:
                    tie += 1
            comparisons.append(
                {
                    "strategy": strategy,
                    "versus": other,
                    "hybrid_better": better,
                    "hybrid_worse": worse,
                    "tie": tie,
                }
            )

    # 2) Trường hợp thất bại: Hybrid + Recursive không tìm thấy trang đúng trong Top-3
    failures = []
    for qid, question in questions.items():
        row = index[(qid, "recursive", "hybrid")]
        if row["hit_at_3"] == 0.0:
            deeper = engine.search(question["question"], "recursive", "hybrid", 8)
            gold = gold_pages(question)
            rank_in_top8 = next(
                (
                    rank
                    for rank, hit in enumerate(deeper["results"], start=1)
                    if page_key(hit) in gold
                ),
                None,
            )
            failures.append(
                {
                    "id": qid,
                    "query_type": question["queryType"],
                    "question": question["question"],
                    "ground_truth": gold_text(question),
                    "top3_pages": row["top3_pages"],
                    "gold_rank_in_top8": rank_in_top8,
                    "bm25_hit": index[(qid, "recursive", "bm25")]["hit_at_3"],
                    "semantic_hit": index[(qid, "recursive", "semantic")]["hit_at_3"],
                }
            )

    # 3) Khác biệt giữa hai chiến lược chunking (Hybrid): số trang Top-3 khác nhau
    chunking_differences = []
    for qid, question in questions.items():
        fixed = set(index[(qid, "fixed", "hybrid")]["top3_pages"].split("; "))
        recursive = set(index[(qid, "recursive", "hybrid")]["top3_pages"].split("; "))
        chunking_differences.append(
            {
                "id": qid,
                "question": question["question"],
                "different_pages": len(fixed.symmetric_difference(recursive)),
                "fixed_hit": index[(qid, "fixed", "hybrid")]["hit_at_3"],
                "recursive_hit": index[(qid, "recursive", "hybrid")]["hit_at_3"],
                "fixed_top3": index[(qid, "fixed", "hybrid")]["top3_pages"],
                "recursive_top3": index[(qid, "recursive", "hybrid")]["top3_pages"],
            }
        )
    chunking_differences.sort(key=lambda item: -item["different_pages"])

    # 4) Ví dụ minh họa RRF: câu mà Hybrid đúng nhưng ít nhất một phương pháp đơn sai
    #    (nếu không có thì lấy câu đầu tiên).
    chosen = next(
        (
            qid
            for qid in questions
            if index[(qid, "recursive", "hybrid")]["hit_at_3"] == 1.0
            and min(
                index[(qid, "recursive", "bm25")]["hit_at_3"],
                index[(qid, "recursive", "semantic")]["hit_at_3"],
            )
            == 0.0
        ),
        next(iter(questions)),
    )
    fused = engine.search(questions[chosen]["question"], "recursive", "hybrid", 5)
    rrf_example = {
        "id": chosen,
        "question": questions[chosen]["question"],
        "ground_truth": gold_text(questions[chosen]),
        "rrf_k": RRF_K,
        "candidates": [
            {
                "page": f"{hit['source']} tr.{hit['page']}",
                "section": hit["section"],
                "bm25_rank": hit["keywordRank"],
                "semantic_rank": hit["semanticRank"],
                "rrf_score": round(hit["score"], 5),
                "is_gold": page_key(hit) in gold_pages(questions[chosen]),
            }
            for hit in fused["results"]
        ],
    }
    return {
        "hybrid_vs_single": comparisons,
        "failures_recursive_hybrid": failures,
        "chunking_differences": chunking_differences[:5],
        "rrf_example": rrf_example,
    }


# --------------------------------------------------------------------------- #
# Ghi kết quả
# --------------------------------------------------------------------------- #
def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
            )


def wide_question_table(
    engine: RagEngine, rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Mỗi câu hỏi một dòng: query, loại, ground truth + metric của từng cấu hình."""
    index = {(r["id"], r["strategy"], r["method"]): r for r in rows}
    table = []
    for question in engine.questions:
        item: dict[str, Any] = {
            "id": question["id"],
            "query_type": question["queryType"],
            "question": question["question"],
            "ground_truth_source_page_section": gold_text(question),
        }
        for strategy in STRATEGIES:
            for method in METHODS:
                row = index[(question["id"], strategy, method)]
                prefix = f"{strategy}/{method}"
                item[f"{prefix} Hit@3"] = row["hit_at_3"]
                item[f"{prefix} RR"] = round(row["reciprocal_rank"], 4)
                item[f"{prefix} Top-3"] = row["top3_pages"]
        table.append(item)
    return table


def write_xlsx(
    path: Path,
    wide: list[dict[str, Any]],
    summary: list[dict[str, Any]],
    by_type: list[dict[str, Any]],
) -> bool:
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
    except ImportError:
        return False

    workbook = Workbook()
    sheets = (
        ("Cau_hoi_va_ket_qua", wide),
        ("Tong_hop", summary),
        ("Theo_loai_cau_hoi", by_type),
    )
    for position, (title, data) in enumerate(sheets):
        sheet = workbook.active if position == 0 else workbook.create_sheet()
        sheet.title = title
        headers = list(data[0].keys())
        sheet.append(headers)
        for row in data:
            sheet.append([row[h] for h in headers])
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E79")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        for column in sheet.columns:
            longest = max(len(str(cell.value or "")) for cell in column)
            sheet.column_dimensions[column[0].column_letter].width = min(
                max(12, longest + 2), 60
            )
        sheet.freeze_panes = "A2"
    workbook.save(path)
    return True


# --------------------------------------------------------------------------- #
# Chương trình chính
# --------------------------------------------------------------------------- #
def force_utf8_output() -> None:
    """Tránh UnicodeEncodeError khi in tiếng Việt trên Windows (output chuyển hướng/locale cũ)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def step(message: str) -> None:
    print(f"\n[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def vector_dimension(engine: RagEngine) -> int:
    index = engine.indices[STRATEGIES[0]]["faiss"]
    return int(getattr(index, "d", None) or index.vectors.shape[1])


def main(argv: list[str] | None = None) -> int:
    force_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--reingest",
        action="store_true",
        help="Đọc lại PDF trong --raw-dir và tạo lại chunk (cần pymupdf + 2 file PDF).",
    )
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args(argv)

    log: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "embedding_model": rag_engine.MODEL_NAME,
        "rrf_k": RRF_K,
        "bm25_candidates": rag_engine.BM25_CANDIDATES,
        "faiss_candidates": rag_engine.FAISS_CANDIDATES,
        "vector_backend": rag_engine.VECTOR_BACKEND,
        "reingested": False,
        "timings_seconds": {},
    }

    if args.reingest:
        step("Bước 1-3: đọc PDF -> làm sạch -> chunking")
        import ingest

        started = time.perf_counter()
        summary = ingest.run_ingest(raw_dir=args.raw_dir or ingest.RAW_DIR)
        log["timings_seconds"]["ingest"] = round(time.perf_counter() - started, 2)
        log["reingested"] = True
        print(
            f"  {summary['totalPages']} trang | fixed: {summary['fixedChunks']} chunk | "
            f"recursive: {summary['recursiveChunks']} chunk | "
            f"làm sạch: {summary['cleaningStats']}"
        )
    else:
        step("Bước 1-3: dùng chunk có sẵn trong data/ (thêm --reingest để đọc lại PDF)")

    step("Bước 4-6: embedding + dựng chỉ mục BM25 / FAISS (lần đầu tải model ~220 MB)")
    engine = RagEngine()
    started = time.perf_counter()
    engine.initialize()
    if engine.status != "ready":
        print(f"LỖI khi khởi tạo engine: {engine.error}", file=sys.stderr)
        return 1
    log["timings_seconds"]["embed_and_index"] = round(time.perf_counter() - started, 2)
    log["embedding_dimension"] = vector_dimension(engine)
    log["corpus"] = engine.stats
    log["chunks"] = {s: len(engine.indices[s]["chunks"]) for s in STRATEGIES}
    print(
        f"  chunk: {log['chunks']} | chiều vector: {log['embedding_dimension']} | "
        f"backend vector: {log['vector_backend']} | "
        f"{log['timings_seconds']['embed_and_index']}s"
    )

    step(f"Bước 7: đánh giá {len(engine.questions)} câu hỏi x 2 chunking x 3 phương pháp")
    started = time.perf_counter()
    rows = evaluate_all(engine)
    summary_rows = summarize(rows)
    type_rows = summarize(rows, by_type=True)
    analysis = build_analysis(engine, rows)
    log["timings_seconds"]["evaluate"] = round(time.perf_counter() - started, 2)
    wide = wide_question_table(engine, rows)

    results_dir: Path = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    write_csv(results_dir / "per_question_results.csv", rows)
    write_csv(results_dir / "summary_metrics.csv", summary_rows)
    write_csv(results_dir / "summary_by_query_type.csv", type_rows)
    write_csv(results_dir / "evaluation_questions_with_metrics.csv", wide)
    xlsx_ok = write_xlsx(
        results_dir / "evaluation_questions_with_metrics.xlsx", wide, summary_rows, type_rows
    )
    (results_dir / "analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (results_dir / "pipeline_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nKết quả tổng hợp (trung bình trên các câu hỏi):")
    header = f"{'Chunking':<10} {'Phương pháp':<28} {'P@3':>6} {'R@3':>6} {'Hit@3':>6} {'MRR':>6} {'nDCG@3':>7} {'ms':>7}"
    print(header)
    print("-" * len(header))
    for item in summary_rows:
        print(
            f"{STRATEGY_LABELS[item['strategy']]:<10} {METHOD_LABELS[item['method']]:<28} "
            f"{item['precision_at_3']:>6.3f} {item['recall_at_3']:>6.3f} "
            f"{item['hit_at_3']:>6.3f} {item['mrr']:>6.3f} "
            f"{item['ndcg_at_3']:>7.3f} {item['query_time_ms']:>7.2f}"
        )
    print(f"\nĐã ghi kết quả vào: {results_dir}")
    if not xlsx_ok:
        print("  (bỏ qua file .xlsx vì chưa cài openpyxl: pip install openpyxl)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
