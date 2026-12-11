#!/usr/bin/env python3
"""Read each PDF page, clean its text, and build page-cited chunk datasets."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import shutil
import statistics
from pathlib import Path
from typing import Any

import pymupdf


APP_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = APP_DIR / "data"
RAW_DIR = DATA_DIR / "raw"  # đặt 2 file PDF gốc vào đây (không đưa lên Git)
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

DOCUMENTS = [
    {
        "document_id": "ai-for-everyone",
        "filename": "AI_for_everyone_1796024393188.pdf",
        "title": "Trí tuệ nhân tạo cho mọi người (AI for Everyone)",
        "course": "Trí tuệ nhân tạo",
        "author": "Prof Happy + AI",
        "year": "2025",
        "hints": ("ai_for_everyone", "ai-for-everyone", "ai for everyone"),
        "input": None,
    },
    {
        "document_id": "machine-learning-co-ban",
        "filename": "Machine_Learning_co_ban_1796024393188.pdf",
        "title": "Machine Learning cơ bản",
        "course": "Machine Learning",
        "author": "Vũ Hữu Tiệp",
        "year": "2016–2020",
        "hints": ("machine_learning", "machine-learning", "machine learning", "ml_co_ban"),
        "input": None,
    },
]

CHAPTER_RE = re.compile(
    r"^\s*(?:CHƯƠNG|Chương)\s+\d+\s*[:.]?\s*.+$", re.IGNORECASE
)
SECTION_RE = re.compile(r"^\s*\d+(?:\.\d+){1,3}\.?\s+\S.{1,140}$")
WORD_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)


# Bộ đếm phục vụ báo cáo: bao nhiêu ký tự/lỗi được làm sạch.
CLEAN_STATS: dict[str, int] = {
    "pages": 0,
    "empty_pages": 0,
    "raw_chars": 0,
    "clean_chars": 0,
    "dehyphenated_words": 0,
    "blank_line_runs_collapsed": 0,
}


def reset_clean_stats() -> None:
    for key in CLEAN_STATS:
        CLEAN_STATS[key] = 0


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower())


def find_pdf(raw_dir: Path, hints: tuple[str, ...]) -> Path | None:
    """Tìm PDF trong raw_dir có tên chứa một trong các gợi ý (không phân biệt hoa/thường)."""
    if not raw_dir.exists():
        return None
    for pdf in sorted(raw_dir.glob("*.pdf")):
        name = normalize_name(pdf.stem)
        if any(normalize_name(hint) in name for hint in hints):
            return pdf
    return None


def clean_page_text(raw: str) -> str:
    """Normalize extraction whitespace and rejoin words split at line endings."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n")
    text, joined = re.subn(
        r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)", "", text, flags=re.UNICODE
    )
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text, collapsed = re.subn(r"\n{3,}", "\n\n", text)
    text = text.strip()
    CLEAN_STATS["pages"] += 1
    CLEAN_STATS["raw_chars"] += len(raw)
    CLEAN_STATS["clean_chars"] += len(text)
    CLEAN_STATS["dehyphenated_words"] += joined
    CLEAN_STATS["blank_line_runs_collapsed"] += collapsed
    if not text:
        CLEAN_STATS["empty_pages"] += 1
    return text


def split_recursive(text: str, max_chars: int) -> list[str]:
    """Split long text using paragraph, line, sentence, then word boundaries."""
    if len(text) <= max_chars:
        return [text]

    for separator in ("\n\n", "\n", ". ", " "):
        parts = [part.strip() for part in text.split(separator) if part.strip()]
        if len(parts) <= 1:
            continue
        output: list[str] = []
        for part in parts:
            if len(part) > max_chars:
                output.extend(split_recursive(part, max_chars))
            else:
                output.append(part)
        return output

    return [text[start : start + max_chars] for start in range(0, len(text), max_chars)]


def pack_segments(segments: list[str], target_chars: int, overlap_chars: int) -> list[str]:
    chunks: list[str] = []
    current = ""

    for segment in segments:
        segment = segment.strip()
        if not segment:
            continue
        candidate = f"{current}\n{segment}".strip() if current else segment
        if len(candidate) <= target_chars:
            current = candidate
            continue

        if current:
            chunks.append(current)
        overlap = current[-overlap_chars:].lstrip() if current else ""
        current = f"{overlap} {segment}".strip()
        if len(current) > target_chars:
            pieces = split_recursive(current, target_chars)
            chunks.extend(pieces[:-1])
            current = pieces[-1]

    if current:
        chunks.append(current)
    return chunks


def fixed_chunks(text: str, target_chars: int = 680, overlap_chars: int = 110) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + target_chars, len(text))
        if end < len(text):
            boundary = text.rfind(" ", max(start + target_chars - 90, start), end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap_chars, start + 1)
        while start < len(text) and text[start].isspace():
            start += 1
    return chunks


def recursive_chunks(
    text: str, target_chars: int = 720, overlap_chars: int = 110
) -> list[str]:
    return pack_segments(split_recursive(text, target_chars), target_chars, overlap_chars)


def extract_documents() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    page_records: list[dict[str, Any]] = []
    document_records: list[dict[str, Any]] = []

    for metadata in DOCUMENTS:
        pdf_path = metadata["input"]
        if pdf_path is None or not Path(pdf_path).exists():
            raise FileNotFoundError(
                f"Không tìm thấy PDF nguồn ({metadata['filename']}). Đặt 2 file PDF vào {RAW_DIR} "
                "hoặc truyền --ai-pdf và --ml-pdf."
            )

        pdf = pymupdf.open(pdf_path)
        current_section = "Mở đầu"
        for page_index, page in enumerate(pdf):
            text = clean_page_text(page.get_text("text", sort=True))
            for line in text.splitlines():
                candidate = line.strip()
                if CHAPTER_RE.match(candidate) or SECTION_RE.match(candidate):
                    current_section = candidate
            page_records.append(
                {
                    **{key: metadata[key] for key in (
                        "document_id",
                        "filename",
                        "title",
                        "course",
                        "author",
                        "year",
                    )},
                    "page": page_index + 1,
                    "section": current_section,
                    "text": text,
                }
            )

        document_records.append(
            {
                "documentId": metadata["document_id"],
                "title": metadata["title"],
                "source": metadata["filename"],
                "course": metadata["course"],
                "author": metadata["author"],
                "year": metadata["year"],
                "pageCount": len(pdf),
            }
        )
        pdf.close()

    return page_records, document_records


def make_chunks(
    pages: list[dict[str, Any]], strategy: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    chunk_id = 1
    char_lengths: list[int] = []
    word_lengths: list[int] = []

    for page in pages:
        page_text = page["text"]
        page_chunks = (
            fixed_chunks(page_text)
            if strategy == "fixed"
            else recursive_chunks(page_text)
        )
        for text in page_chunks:
            if len(text) < 45:
                continue
            word_count = len(WORD_RE.findall(text))
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "source": page["filename"],
                    "page": page["page"],
                    "section": page["section"],
                    "strategy": strategy,
                    "document_id": page["document_id"],
                    "document_title": page["title"],
                    "course": page["course"],
                    "author": page["author"],
                    "year": page["year"],
                    "word_count": word_count,
                }
            )
            chunk_id += 1
            char_lengths.append(len(text))
            word_lengths.append(word_count)

    stats = {
        "strategy": strategy,
        "chunkCount": len(chunks),
        "averageWords": round(statistics.mean(word_lengths), 1) if word_lengths else 0,
        "averageCharacters": round(statistics.mean(char_lengths), 1) if char_lengths else 0,
        "overlapWords": 19,
        "targetCharacters": 680 if strategy == "fixed" else 720,
        "overlapCharacters": 110,
    }
    return chunks, stats


def write_gzip_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, separators=(",", ":"))


def write_question_csv(data_dir: Path) -> None:
    question_path = data_dir / "evaluation_questions.json"
    if not question_path.exists():
        return
    questions = json.loads(question_path.read_text(encoding="utf-8"))
    columns = [
        "id",
        "query_type",
        "question",
        "ground_truth_source_page_section",
        "ground_truth_json",
    ]
    with (data_dir / "evaluation_questions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        for question in questions:
            references = question["groundTruth"]
            summary = " | ".join(
                f"{item['source']} — trang {item['page']} — {item['section']}"
                for item in references
            )
            writer.writerow(
                {
                    "id": question["id"],
                    "query_type": question["queryType"],
                    "question": question["question"],
                    "ground_truth_source_page_section": summary,
                    "ground_truth_json": json.dumps(references, ensure_ascii=False),
                }
            )
    public_dir = APP_DIR / "public"
    public_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(data_dir / "evaluation_questions.csv", public_dir / "evaluation_questions.csv")


def run_ingest(
    ai_pdf: Path | None = None,
    ml_pdf: Path | None = None,
    output_dir: Path = DATA_DIR,
    raw_dir: Path = RAW_DIR,
) -> dict[str, Any]:
    """Đọc PDF -> làm sạch -> chunking (fixed + recursive) -> ghi data/. Trả về thống kê."""
    DOCUMENTS[0]["input"] = ai_pdf or find_pdf(raw_dir, DOCUMENTS[0]["hints"])
    DOCUMENTS[1]["input"] = ml_pdf or find_pdf(raw_dir, DOCUMENTS[1]["hints"])
    reset_clean_stats()
    pages, documents = extract_documents()
    fixed, fixed_stats = make_chunks(pages, "fixed")
    recursive, recursive_stats = make_chunks(pages, "recursive")

    write_gzip_json(output_dir / "chunks_fixed.json.gz", fixed)
    write_gzip_json(output_dir / "chunks_recursive.json.gz", recursive)
    stats = {
        "embeddingModel": MODEL_NAME,
        "documents": documents,
        "totalPages": len(pages),
        "strategies": [fixed_stats, recursive_stats],
        "cleaning": [
            "dehyphenate words split at line endings",
            "collapse excess spaces and blank lines",
            "retain one record per physical PDF page",
        ],
        "cleaningStats": dict(CLEAN_STATS),
        "createdBy": "backend/ingest.py",
    }
    (output_dir / "corpus_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_question_csv(output_dir)
    return {
        "documents": documents,
        "totalPages": len(pages),
        "fixedChunks": len(fixed),
        "recursiveChunks": len(recursive),
        "cleaningStats": dict(CLEAN_STATS),
        "outputDir": str(output_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ai-pdf", type=Path, default=None)
    parser.add_argument("--ml-pdf", type=Path, default=None)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    summary = run_ingest(args.ai_pdf, args.ml_pdf, args.output_dir, args.raw_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
