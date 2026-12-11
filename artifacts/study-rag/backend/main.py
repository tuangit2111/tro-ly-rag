"""Small HTTP service for semantic and hybrid search."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_engine import MODEL_NAME, RagEngine


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("study-rag-engine")
engine = RagEngine()
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class SearchRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    strategy: str = Field(pattern="^(fixed|recursive)$")
    retrievalMode: str = Field(pattern="^(hybrid|semantic)$")
    topK: int = Field(default=3, ge=1, le=5)


def corpus_stats() -> dict:
    stats_file = DATA_DIR / "corpus_stats.json"
    if not stats_file.exists():
        raise HTTPException(
            status_code=503,
            detail="Corpus data is missing. Run backend/ingest.py to process the PDFs.",
        )
    stats = json.loads(stats_file.read_text(encoding="utf-8"))
    if engine.status == "error":
        raise HTTPException(status_code=503, detail=engine.error or "Engine failed.")
    return {
        "status": engine.status,
        "embeddingModel": MODEL_NAME,
        "documents": stats["documents"],
        "totalPages": stats["totalPages"],
        "strategies": [
            {
                "strategy": item["strategy"],
                "chunkCount": item["chunkCount"],
                "averageWords": item["averageWords"],
                "overlapWords": item["overlapWords"],
            }
            for item in stats["strategies"]
        ],
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(asyncio.to_thread(engine.initialize))
    logger.info("Loading page-cited corpus and multilingual embedding model")
    yield
    if not task.done():
        task.cancel()


app = FastAPI(
    title="Study RAG Retrieval Engine",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/healthz")
async def health() -> dict:
    return {"status": engine.status, "error": engine.error}


@app.get("/stats")
async def stats() -> dict:
    return corpus_stats()


@app.post("/search")
async def search(request: SearchRequest) -> dict:
    if engine.status != "ready":
        raise HTTPException(
            status_code=503,
            detail=engine.error or "Search model is still loading; retry shortly.",
        )
    try:
        result = await asyncio.to_thread(
            engine.search,
            request.question,
            request.strategy,
            request.retrievalMode,
            request.topK,
        )
        return result
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/evaluation")
async def evaluation() -> dict:
    if engine.status != "ready":
        raise HTTPException(
            status_code=503,
            detail=engine.error or "Evaluation is unavailable while the model loads.",
        )
    try:
        return await asyncio.to_thread(engine.evaluate)
    except Exception as error:
        logger.exception("Evaluation failed")
        raise HTTPException(status_code=500, detail="Evaluation failed.") from error


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(__import__("os").environ.get("PORT", "8082")),
        reload=False,
    )
