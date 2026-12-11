# Study RAG — Trợ lý hỏi đáp tài liệu học tập (Hybrid RAG)

Ứng dụng web trả lời câu hỏi tiếng Việt về giáo trình PDF, **chỉ dựa trên nội dung tài liệu** và luôn kèm
trích dẫn (tên tài liệu, số trang, mục). Truy xuất kết hợp **BM25 + FAISS + Reciprocal Rank Fusion (RRF)**,
phần sinh câu trả lời dùng **Gemini** qua API key của bạn.

- Corpus: *Machine Learning cơ bản* (Vũ Hữu Tiệp, 422 trang) và *Trí tuệ nhân tạo cho mọi người* (Prof Happy + AI, 33 trang).
- So sánh 2 chiến lược chunking (fixed-size, recursive) × 3 phương pháp truy xuất (BM25, FAISS, Hybrid-RRF).
- Từ chối trả lời khi tài liệu không đủ căn cứ; không bịa nguồn.
- Chạy hoàn toàn bằng **Python + Node.js** (không cần Docker hay công cụ nào khác).

## Mục lục

1. [Đối chiếu với yêu cầu sản phẩm](#1-đối-chiếu-với-yêu-cầu-sản-phẩm)
2. [Kiến trúc](#2-kiến-trúc)
3. [Cấu trúc thư mục](#3-cấu-trúc-thư-mục)
4. [Yêu cầu hệ thống](#4-yêu-cầu-hệ-thống)
5. [Cấu hình API key](#5-cấu-hình-api-key)
6. [Cài đặt và chạy](#6-cài-đặt-và-chạy)
7. [Sử dụng ứng dụng](#7-sử-dụng-ứng-dụng)
8. [Pipeline xử lý dữ liệu và đánh giá](#8-pipeline-xử-lý-dữ-liệu-và-đánh-giá)
9. [Dùng kết quả để viết báo cáo](#9-dùng-kết-quả-để-viết-báo-cáo)
10. [Kiểm thử](#10-kiểm-thử)
11. [API](#11-api)
12. [Tham số thí nghiệm](#12-tham-số-thí-nghiệm)
13. [Xử lý sự cố](#13-xử-lý-sự-cố)
14. [Hạn chế, bản quyền và nguồn](#14-hạn-chế-bản-quyền-và-nguồn)

## 1. Đối chiếu với yêu cầu sản phẩm

| STT | Sản phẩm | Ở đâu |
|---|---|---|
| 1 | Mã nguồn ứng dụng (không chứa API key) | Toàn bộ kho mã này; khóa chỉ nằm trong file `.env` (đã nằm trong `.gitignore`) |
| 3 | Script xử lý dữ liệu | `artifacts/study-rag/backend/ingest.py` (đọc, làm sạch, chunking) và `artifacts/study-rag/backend/pipeline.py` (chạy trọn: embedding, BM25/FAISS, RRF, đánh giá) |
| 4 | Báo cáo PDF | Tự viết (Word) rồi xuất PDF; số liệu lấy từ `results/` ([mục 9](#9-dùng-kết-quả-để-viết-báo-cáo)) |
| 5 | Tập câu hỏi đánh giá | `artifacts/study-rag/data/evaluation_questions.csv` (câu hỏi + ground truth) và `results/evaluation_questions_with_metrics.xlsx/.csv` (kèm metrics, tạo khi chạy `pipeline.py`) |
| 6 | Slide | Tự làm |
| 7 | README | Tệp này |

## 2. Kiến trúc

```
Trình duyệt ──► Web (React) ──► API (Express, Node.js) ──► Engine truy xuất (FastAPI, Python)
                                    │                           │  BM25 (rank-bm25)
                                    │                           │  Embedding (FastEmbed/ONNX) + FAISS
                                    │                           │  RRF (k = 60), loại trùng trang
                                    ▼
                               Gemini API  ◄── chỉ nhận các đoạn nguồn đã truy xuất
```

Khi chạy bằng script, Express phục vụ luôn giao diện web đã build, nên chỉ có **một địa chỉ**
(`http://localhost:8080`); engine Python chạy nội bộ ở cổng 8082.

## 3. Cấu trúc thư mục

```
.
├── README.md                     Tệp này
├── .env.example                  Mẫu cấu hình (sao chép thành .env)
├── run-local.bat / run-local.sh  Cài đặt + build + chạy bằng một lệnh (Windows / macOS-Linux)
├── artifacts/
│   ├── study-rag/
│   │   ├── backend/              Python
│   │   │   ├── ingest.py         Đọc PDF → làm sạch → chunking
│   │   │   ├── rag_engine.py     Embedding, BM25, FAISS, RRF, metrics
│   │   │   ├── main.py           API FastAPI (/search, /stats, /evaluation)
│   │   │   ├── pipeline.py       Chạy toàn bộ quy trình + xuất kết quả đánh giá
│   │   │   ├── tests/            Kiểm thử tự động (tùy chọn)
│   │   │   └── requirements.txt  Thư viện Python
│   │   ├── data/                 chunks_*.json.gz, corpus_stats.json, câu hỏi đánh giá
│   │   └── src/                  Giao diện React
│   └── api-server/               API Express: ghép truy xuất với Gemini
├── lib/                          Schema API (openapi.yaml) và client/validator đã sinh sẵn
└── results/                      (tự tạo khi chạy pipeline.py) kết quả đánh giá
```

## 4. Yêu cầu hệ thống

| Thành phần | Phiên bản |
|---|---|
| Node.js | **22 LTS** khuyên dùng (tối thiểu 20.19 hoặc 22.12) |
| Python | **3.12 – 3.14** (3.11 không dùng được vì thiếu bản numpy phù hợp) |
| RAM | Khoảng 2 GB trống |
| Mạng | Lần chạy đầu cần Internet để tải thư viện và model embedding (~220 MB); Gemini cần Internet mỗi lần hỏi |
| API key | Khóa Gemini (miễn phí tại Google AI Studio, xem [mục 5](#5-cấu-hình-api-key)) |

Không cần cài pnpm thủ công: script dùng `npx pnpm@10.34.9`.

## 5. Cấu hình API key

1. Lấy khóa tại <https://aistudio.google.com/apikey>.
2. Sao chép `.env.example` thành `.env` (script tự làm bước này ở lần chạy đầu) và dán khóa:

   ```
   GEMINI_API_KEY=khóa_của_bạn
   ```

3. Các biến tùy chọn trong `.env`:

   | Biến | Mặc định | Ý nghĩa |
   |---|---|---|
   | `GEMINI_MODEL` | `gemini-3.8-flash` | Tên model Gemini. Đổi khi Google ngừng model cũ |
   | `WEB_PORT` | `8080` | Cổng truy cập web |
   | `RATE_LIMIT_PER_MIN` | `10` | Số yêu cầu hỏi đáp tối đa mỗi phút cho mỗi IP (0 = tắt) |
   | `RAG_DISABLE_FAISS` | (không đặt) | Đặt `1` để ép dùng tìm kiếm NumPy thay cho FAISS |

**Bảo mật:** `.env` đã nằm trong `.gitignore`; không dán khóa vào mã nguồn, ảnh chụp hay tin nhắn.
Nếu lỡ lộ khóa, hãy xóa và tạo khóa mới ở Google AI Studio. Mỗi lần hỏi, câu hỏi và các đoạn trích
được gửi tới Google để sinh câu trả lời (khóa miễn phí có thể bị Google dùng dữ liệu để cải thiện sản phẩm).
Phần tìm kiếm, chunking và đánh giá truy xuất chạy cục bộ và **không cần** khóa.

## 6. Cài đặt và chạy

### Cách nhanh (khuyên dùng)

- **Windows:** mở `cmd` trong thư mục dự án và chạy `run-local.bat`.
- **macOS / Linux / WSL:** `./run-local.sh`.

Lần đầu script tạo `.env` rồi dừng; mở `.env`, dán khóa rồi chạy lại. Script sẽ tạo môi trường ảo `.venv`,
cài thư viện Python và Node, build, khởi động engine (cổng 8082) và web+API (cổng 8080), rồi mở trình duyệt.
Lần đầu engine tải model nên cần 1–3 phút; trong lúc đó trang có thể báo "đang khởi tạo", hãy tải lại sau.

### Chạy thủ công từng bước

```bash
# 1) Python (từ thư mục gốc dự án)
python -m venv .venv
.venv/bin/pip install -r artifacts/study-rag/backend/requirements.txt        # Windows: .venv\Scripts\pip ...

# 2) Node
npx pnpm@10.34.9 install --frozen-lockfile
NODE_ENV=production npx pnpm@10.34.9 --filter @workspace/api-server run build
NODE_ENV=production npx pnpm@10.34.9 --filter @workspace/study-rag run build

# 3) Hai tiến trình (hai terminal)
PORT=8082 .venv/bin/python artifacts/study-rag/backend/main.py               # engine
GEMINI_API_KEY=... PORT=8080 STATIC_DIR=$PWD/artifacts/study-rag/dist/public \
  node artifacts/api-server/dist/index.mjs                                   # web + API
```

Trên Windows (cmd) đặt biến bằng `set TÊN=giá_trị` ở dòng riêng trước lệnh `node`/`python`.

### Chế độ phát triển giao diện

Chạy engine và API như trên, rồi `npx pnpm@10.34.9 --filter @workspace/study-rag run dev`
và mở <http://localhost:3000> (đã proxy `/api` sang cổng 8080).

## 7. Sử dụng ứng dụng

1. Chọn **chunking** (Fixed / Recursive), **truy xuất** (Hybrid / Semantic) và **Top-K** (1–5), nhập câu hỏi.
2. Câu trả lời hiển thị kèm citation `[S1]`, `[S2]`… và danh sách đoạn nguồn (tài liệu, trang, mục, điểm, hạng BM25/FAISS).
3. Trang **Đánh giá** tính metrics trên 15 câu hỏi cho các cấu hình, kèm các ghi chú phân tích.

Gợi ý kịch bản video demo (5–8 phút): (a) một câu hỏi từ khóa, chỉ citation và mở đoạn nguồn; (b) một câu diễn đạt
đời thường (semantic) và so sánh Hybrid với Semantic-only; (c) một câu tổng hợp nhiều trang; (d) **một trường hợp
thất bại** — câu hỏi ngoài tài liệu để thấy hệ thống từ chối, và/hoặc một câu trong bảng thất bại của báo cáo;
(e) trang Đánh giá.

## 8. Pipeline xử lý dữ liệu và đánh giá

`pipeline.py` chạy trọn các bước: **đọc → làm sạch → chunking → embedding → BM25 + FAISS → RRF → đánh giá**.

```bash
# Dùng chunk có sẵn trong data/ (không cần PDF); lần đầu tải model ~220 MB
python artifacts/study-rag/backend/pipeline.py

# Đọc lại từ PDF gốc: tạo thư mục artifacts/study-rag/data/raw/, đặt 2 PDF vào rồi
python artifacts/study-rag/backend/pipeline.py --reingest
```

(Windows: dùng `.venv\Scripts\python` thay cho `python`.) Kết quả ghi vào `results/` (xem `results/README.md`):
metrics tổng hợp, theo loại câu hỏi, theo từng câu, và **tập câu hỏi kèm metrics** (`.xlsx` và `.csv`).

Chạy lại bước ingest riêng: `python artifacts/study-rag/backend/ingest.py` (tùy chọn `--ai-pdf`, `--ml-pdf`, `--raw-dir`).
Các nhãn nguồn trong chunk được giữ cố định nên không làm lệch ground truth khi đổi tên file PDF.

Phương pháp đánh giá: metric mức **trang** (đúng khi trùng tài liệu và số trang trong ground truth), K = 3;
Hit@3, MRR, Precision@3, Recall@3, nDCG@3 và thời gian truy xuất. Metrics này đo **truy xuất**, không tự động
chứng minh câu trả lời của LLM là đúng; phần đó bạn nên tự hỏi vài câu trong ứng dụng và chấm thủ công.

## 9. Dùng kết quả để viết báo cáo

Báo cáo tự viết bằng Word. Sau khi chạy `pipeline.py`, số liệu nằm trong `results/`
(mở `.xlsx` trong Excel rồi sao chép bảng sang Word):

| Phần báo cáo | Lấy ở đâu |
|---|---|
| Dữ liệu (số trang, số chunk, độ dài chunk, thống kê làm sạch) | `results/pipeline_log.json` (mục `corpus`, `chunks`) và `artifacts/study-rag/data/corpus_stats.json` |
| Thiết kế (tham số embedding, BM25, FAISS, RRF) | [Mục 12](#12-tham-số-thí-nghiệm) và `results/pipeline_log.json` |
| Kết quả tổng hợp 6 cấu hình | `results/summary_metrics.csv` (sheet `Tong_hop` trong `.xlsx`) |
| Kết quả theo loại câu hỏi | `results/summary_by_query_type.csv` (sheet `Theo_loai_cau_hoi`) |
| Tập câu hỏi đánh giá kèm ground truth và metrics | `results/evaluation_questions_with_metrics.xlsx` |
| Ví dụ minh họa RRF, trường hợp thất bại, so sánh Hybrid với phương pháp đơn, khác biệt giữa hai chunking | `results/analysis.json` |
| Chi tiết từng câu × từng cấu hình (Top-3 trang trả về) | `results/per_question_results.csv` |
| Hạn chế | [Mục 14](#14-hạn-chế-bản-quyền-và-nguồn) |

Lưu ý khi viết: nêu rõ metric tính ở **mức trang** và chỉ có 15 câu (mỗi câu chênh 0,067 Hit@3), nên các khác biệt nhỏ
chỉ là xu hướng; metrics đo truy xuất chứ không đo chất lượng câu trả lời của LLM; số liệu trong báo cáo phải lấy từ lần
chạy thật của bạn. Phần đánh giá câu trả lời của LLM (đúng, đủ, bám nguồn, citation) bạn tự hỏi vài câu trong ứng dụng
và chấm thủ công.

## 10. Kiểm thử

```bash
python -m unittest discover -s artifacts/study-rag/backend/tests -v    # Python (dùng embedding giả, chạy nhanh)
npx pnpm@10.34.9 run typecheck                                          # TypeScript
```

Bộ test Python (tùy chọn, có thể xóa thư mục `tests/` nếu không cần) kiểm tra: công thức metrics, tính **khớp chính xác** giữa `pipeline.py` và trang Đánh giá của ứng dụng,
tính điểm RRF, BM25 đứng riêng, các file kết quả xuất ra và bộ đếm làm sạch dữ liệu.
Các test dùng embedding giả (băm từ) nên **số liệu in ra khi test không phải kết quả thực nghiệm**.

## 11. API

Tiền tố `/api`. Schema đầy đủ: `lib/api-spec/openapi.yaml`.

| Phương thức | Đường dẫn | Mô tả |
|---|---|---|
| GET | `/api/healthz` | Kiểm tra API còn sống |
| GET | `/api/rag/stats` | Thống kê corpus và chunking (503 khi engine còn khởi tạo) |
| GET | `/api/rag/evaluation` | Metrics 15 câu hỏi cho các cấu hình |
| POST | `/api/rag/query` | Body: `question` (3–2000 ký tự), `strategy` (`fixed`/`recursive`), `retrievalMode` (`hybrid`/`semantic`), `topK` (1–5). Trả về câu trả lời, citation, đoạn truy xuất |

## 12. Tham số thí nghiệm

| Thành phần | Cấu hình |
|---|---|
| Fixed-size chunking | 680 ký tự, overlap 110, cắt tại khoảng trắng |
| Recursive chunking | Mục tiêu 720 ký tự, overlap 110; ưu tiên ranh giới đoạn, dòng, câu |
| Chunk | Không vượt ranh giới trang; bỏ chunk < 45 ký tự |
| Embedding | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 chiều) qua FastEmbed/ONNX |
| Chỉ mục vector | FAISS `IndexFlatIP` trên vector chuẩn hóa L2 (cosine); tự chuyển sang NumPy nếu không nạp được FAISS |
| BM25 | `rank-bm25` (BM25Okapi) trên cùng danh sách chunk |
| Hybrid | BM25 Top-8 + FAISS Top-8 → RRF (k = 60) → loại trùng trang → Top-K |
| LLM | Gemini (biến `GEMINI_MODEL`); chỉ dùng đoạn nguồn, trả lời tiếng Việt, gắn `[S#]`, từ chối khi thiếu căn cứ |

## 13. Xử lý sự cố

| Triệu chứng | Cách xử lý |
|---|---|
| Windows: *"Smart App Control blocked a file"* khi bấm đúp `.bat` | Mở `cmd` trong thư mục dự án rồi gõ `run-local.bat`; nếu vẫn bị chặn: `Get-ChildItem -Recurse \| Unblock-File` trong PowerShell |
| Windows: `DLL load failed ... Application Control policy has blocked this file` (faiss) | Đã xử lý: engine tự chuyển sang NumPy. Cập nhật mã nguồn mới nhất; nếu thư viện khác bị chặn, dùng WSL |
| `Python was not found` | Máy chỉ có lối tắt Microsoft Store: script tự dùng `py -3.14/3.13/3.12`; nếu vẫn lỗi hãy cài Python 3.12+ từ python.org, tick *Add python.exe to PATH* |
| `Node.js quá cũ` | Cài Node 22 LTS (cần ≥ 20.19 hoặc ≥ 22.12) |
| Hỏi → "đang khởi tạo" / `/api/rag/stats` 503 | Engine còn tải model/dựng chỉ mục; đợi 1–3 phút rồi thử lại |
| "GEMINI_API_KEY không hợp lệ" | Kiểm tra `.env`: không có dấu cách thừa hay ngoặc kép; khởi động lại |
| "Gemini API đã hết hạn mức" | Khóa miễn phí giới hạn số yêu cầu mỗi phút/ngày; đợi hoặc bật billing |
| "Không tìm thấy model …" | Đặt `GEMINI_MODEL` sang model còn hoạt động trong Google AI Studio |
| Cổng 8080/8082 đã dùng | Đặt `WEB_PORT` khác trong `.env`; kiểm tra bằng `netstat -ano \| findstr :8080` |
| `pipeline.py --reingest` báo thiếu PDF | Tạo thư mục `artifacts/study-rag/data/raw/` và đặt 2 file PDF vào (tên chứa `AI_for_everyone`, `Machine_Learning`) |

## 14. Hạn chế, bản quyền và nguồn

- Bộ đánh giá chỉ có 15 câu, ground truth mức trang: kết quả mang tính minh họa, không khái quát hóa.
- Metrics không đo trực tiếp chất lượng câu trả lời của LLM.
- Chunk không vượt ranh giới trang; bảng, công thức và hình trong PDF không được xử lý riêng.
- Câu hỏi và đoạn trích được gửi tới Google khi sinh câu trả lời.
- File PDF gốc **không** nằm trong kho mã. Kiểm tra quyền sử dụng trước khi phân phối lại tài liệu hoặc văn bản
  đã trích xuất; luôn giữ thông tin tác giả và nguồn.
- *Machine Learning cơ bản*: Vũ Hữu Tiệp, <https://github.com/tiepvupsu/ebookMLCB>.
  *Trí tuệ nhân tạo cho mọi người*: Prof Happy + AI (2025).
