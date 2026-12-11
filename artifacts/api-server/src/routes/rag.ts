import { GoogleGenAI } from "@google/genai";
import { Router, type IRouter } from "express";
import {
  GetRagEvaluationResponse,
  GetRagStatsResponse,
  QueryRagBody,
  QueryRagResponse,
} from "@workspace/api-zod";

const router: IRouter = Router();
const engineUrl = process.env.RAG_ENGINE_URL ?? "http://127.0.0.1:8082";
const modelName = process.env.GEMINI_MODEL?.trim() || "gemini-3.8-flash";
const engineTimeoutMs = 15_000;

let geminiClient: GoogleGenAI | undefined;

function getGeminiClient(): GoogleGenAI | undefined {
  if (!process.env.GEMINI_API_KEY) return undefined;
  geminiClient ??= new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
  return geminiClient;
}

async function callEngine(path: string, init?: RequestInit): Promise<Response> {
  return fetch(`${engineUrl}${path}`, {
    ...init,
    signal: AbortSignal.timeout(engineTimeoutMs),
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
}

router.get("/rag/stats", async (req, res): Promise<void> => {
  try {
    const response = await callEngine("/stats");
    if (!response.ok) {
      req.log.warn(
        { statusCode: response.status },
        "RAG stats service unavailable",
      );
      res
        .status(503)
        .json({ error: "The study corpus is still initializing." });
      return;
    }
    const data = GetRagStatsResponse.parse(await response.json());
    res.json(data);
  } catch (error) {
    req.log.warn(
      { name: error instanceof Error ? error.name : "unknown" },
      "RAG stats service unavailable",
    );
    res.status(503).json({ error: "The study corpus is not available yet." });
  }
});

router.get("/rag/evaluation", async (req, res): Promise<void> => {
  try {
    const response = await callEngine("/evaluation");
    if (!response.ok) {
      req.log.warn(
        { statusCode: response.status },
        "RAG evaluation service unavailable",
      );
      res
        .status(503)
        .json({ error: "The retrieval engine is still initializing." });
      return;
    }
    const data = GetRagEvaluationResponse.parse(await response.json());
    res.json(data);
  } catch (error) {
    req.log.warn(
      { name: error instanceof Error ? error.name : "unknown" },
      "RAG evaluation service unavailable",
    );
    res
      .status(503)
      .json({ error: "The retrieval engine is not available yet." });
  }
});

router.post("/rag/query", async (req, res): Promise<void> => {
  const parsed = QueryRagBody.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: parsed.error.message });
    return;
  }

  const client = getGeminiClient();
  if (!client) {
    res
      .status(503)
      .json({ error: "Máy chủ chưa cấu hình GEMINI_API_KEY (biến môi trường)." });
    return;
  }

  const started = performance.now();
  try {
    const retrievalResponse = await callEngine("/search", {
      method: "POST",
      body: JSON.stringify(parsed.data),
    });
    if (!retrievalResponse.ok) {
      const detail = (await retrievalResponse.json().catch(() => ({}))) as {
        detail?: string;
      };
      req.log.warn(
        { statusCode: retrievalResponse.status },
        "RAG retrieval did not complete",
      );
      res.status(503).json({
        error: detail.detail ?? "The retrieval model is still initializing.",
      });
      return;
    }

    const retrieval = (await retrievalResponse.json()) as {
      results: Array<{
        chunkId: number;
        text: string;
        source: string;
        documentTitle: string;
        course: string;
        page: number;
        section: string;
        score: number;
        semanticRank: number | null;
        keywordRank: number | null;
      }>;
      elapsedMs: number;
    };
    const passages = retrieval.results;
    if (passages.length === 0) {
      res.status(200).json(
        QueryRagResponse.parse({
          answer:
            "Tài liệu hiện có không cung cấp đủ thông tin để trả lời câu hỏi này.",
          citations: [],
          retrievedChunks: [],
          retrievalMode: parsed.data.retrievalMode,
          strategy: parsed.data.strategy,
          queryTimeMs: Math.round(performance.now() - started),
          contextWords: 0,
          refused: true,
          model: modelName,
        }),
      );
      return;
    }

    const labeledPassages = passages
      .map(
        (passage, index) =>
          `[S${index + 1}] ${passage.documentTitle} — ${passage.course}; ${passage.section}; trang ${passage.page}.\n${passage.text}`,
      )
      .join("\n\n");
    const completion = await client.models.generateContent({
      model: modelName,
      contents: `Câu hỏi:\n${parsed.data.question}\n\nCác đoạn nguồn được phép sử dụng:\n${labeledPassages}`,
      config: {
        systemInstruction:
          "Bạn là trợ lý học tập cho đồ án RAG. Chỉ dùng thông tin trong các đoạn nguồn được cung cấp; không dùng kiến thức bên ngoài, không bịa định nghĩa, số liệu, tác giả, trang hoặc kết luận. Nếu đoạn nguồn không đủ để trả lời, nói rõ: “Tài liệu hiện có không cung cấp đủ thông tin để trả lời câu hỏi này.” Trả lời bằng tiếng Việt, dễ hiểu và có cấu trúc. Gắn citation [S1], [S2] ngay sau từng ý được hỗ trợ; không trích nguồn không liên quan. Nếu câu hỏi cần tổng hợp nhiều đoạn, phân biệt ý nào đến từ nguồn nào.",
        maxOutputTokens: 8192,
      },
    });
    const answer =
      completion.text?.trim() ||
      "Tài liệu hiện có không cung cấp đủ thông tin để trả lời câu hỏi này.";
    const citations = passages.map((passage) => ({
      source: passage.source,
      documentTitle: passage.documentTitle,
      course: passage.course,
      page: passage.page,
      section: passage.section,
      chunkId: passage.chunkId,
    }));
    const contextWords = passages.reduce(
      (total, passage) => total + passage.text.trim().split(/\s+/u).length,
      0,
    );
    const response = QueryRagResponse.parse({
      answer,
      citations,
      retrievedChunks: passages,
      retrievalMode: parsed.data.retrievalMode,
      strategy: parsed.data.strategy,
      queryTimeMs: Math.round(performance.now() - started),
      contextWords,
      refused: answer
        .toLocaleLowerCase("vi")
        .includes("không cung cấp đủ thông tin"),
      model: modelName,
    });
    req.log.info(
      {
        strategy: parsed.data.strategy,
        retrievalMode: parsed.data.retrievalMode,
        retrieved: passages.length,
        retrievalMs: retrieval.elapsedMs,
      },
      "RAG answer generated",
    );
    res.json(response);
  } catch (error) {
    const providerError =
      typeof error === "object" && error !== null
        ? (error as { status?: unknown; message?: unknown })
        : {};
    const status =
      typeof providerError.status === "number"
        ? providerError.status
        : undefined;
    const providerMessage =
      typeof providerError.message === "string" ? providerError.message : "";
    if (
      status === 429 ||
      /RESOURCE_EXHAUSTED|quota|rate limit/i.test(providerMessage)
    ) {
      req.log.warn({ status }, "Gemini API quota or rate limit reached");
      res.status(429).json({
        error:
          "Gemini API đã hết hạn mức hoặc giới hạn tốc độ. Kiểm tra quota/billing và cấu hình GEMINI_API_KEY.",
      });
      return;
    }
    if (status === 400 && /API key|API_KEY_INVALID/i.test(providerMessage)) {
      req.log.error({ status }, "Gemini API key rejected");
      res.status(502).json({
        error:
          "GEMINI_API_KEY không hợp lệ. Kiểm tra lại key trong biến môi trường của máy chủ.",
      });
      return;
    }
    if (status === 401 || status === 403) {
      req.log.error({ status }, "Gemini API permission denied");
      res.status(502).json({
        error:
          "Gemini từ chối truy cập (401/403). Kiểm tra GEMINI_API_KEY và việc bật Generative Language API.",
      });
      return;
    }
    if (status === 404) {
      req.log.error({ status, modelName }, "Gemini model not found");
      res.status(502).json({
        error: `Không tìm thấy model "${modelName}". Đặt biến GEMINI_MODEL sang model còn hoạt động.`,
      });
      return;
    }
    if (status === 503) {
      req.log.warn({ status }, "Gemini temporarily overloaded");
      res.status(503).json({
        error: "Gemini đang quá tải tạm thời. Vui lòng thử lại sau vài giây.",
      });
      return;
    }
    req.log.error(
      {
        name: error instanceof Error ? error.name : "unknown",
        status,
      },
      "RAG query failed",
    );
    res.status(502).json({
      error:
        "Unable to complete the RAG request. Check the model connection and retry.",
    });
  }
});

export default router;
