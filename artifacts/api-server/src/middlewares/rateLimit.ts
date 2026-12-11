import type { NextFunction, Request, Response } from "express";

// Giới hạn đơn giản trong bộ nhớ: bảo vệ GEMINI_API_KEY khỏi bị lạm dụng.
// Cấu hình: RATE_LIMIT_PER_MIN (mặc định 10 yêu cầu/phút/IP), 0 = tắt.
const limit = Number(process.env.RATE_LIMIT_PER_MIN ?? "10");
const windowMs = 60_000;
const hits = new Map<string, number[]>();

export function rateLimit(req: Request, res: Response, next: NextFunction): void {
  if (!Number.isFinite(limit) || limit <= 0) return next();
  const ip = String(req.ip ?? "unknown");
  const now = Date.now();
  const recent = (hits.get(ip) ?? []).filter((t) => now - t < windowMs);
  if (recent.length >= limit) {
    res.setHeader("Retry-After", "30");
    res
      .status(429)
      .json({ error: "Bạn gửi quá nhiều yêu cầu. Vui lòng thử lại sau ít phút." });
    return;
  }
  recent.push(now);
  hits.set(ip, recent);
  if (hits.size > 5000) {
    for (const [key, times] of hits) {
      if (times.every((t) => now - t >= windowMs)) hits.delete(key);
    }
  }
  next();
}
