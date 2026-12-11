#!/usr/bin/env bash
# Chạy local trên macOS / Linux / WSL:  ./run-local.sh
set -e
cd "$(dirname "$0")"
PNPM="npx -y pnpm@10.34.9"

[ -f .env ] || { cp .env.example .env; echo ">> Đã tạo file .env. Mở .env, dán GEMINI_API_KEY rồi chạy lại."; exit 1; }
set -a; . ./.env; set +a
[ -n "$GEMINI_API_KEY" ] && [ "$GEMINI_API_KEY" != "your_gemini_api_key_here" ] || { echo "!! Chưa điền GEMINI_API_KEY trong .env"; exit 1; }

command -v node >/dev/null || { echo "!! Cần cài Node.js 22 LTS (nodejs.org)"; exit 1; }
node -e "const v=process.versions.node.split('.').map(Number);process.exit((v[0]>22||(v[0]===22&&v[1]>=12)||(v[0]===20&&v[1]>=19))?0:1)" || { echo "!! Node.js quá cũ ($(node -v)). Cần >= 20.19 hoặc >= 22.12 (khuyên dùng 22 LTS)"; exit 1; }
PY=${PYTHON:-python3}
$PY -c "import sys; sys.exit(0 if (3,12)<=sys.version_info[:2]<=(3,14) else 1)" || { echo "!! Cần Python 3.12 đến 3.14 (đặt PYTHON=python3.12 nếu có nhiều bản)"; exit 1; }

if [ ! -d .venv ]; then echo ">> Tạo môi trường Python..."; $PY -m venv .venv; fi
echo ">> Cài thư viện Python..."; .venv/bin/pip install -q -r artifacts/study-rag/backend/requirements.txt
echo ">> Cài thư viện Node..."; $PNPM install --frozen-lockfile
echo ">> Build API và giao diện..."
NODE_ENV=production $PNPM --filter @workspace/api-server run build
NODE_ENV=production $PNPM --filter @workspace/study-rag run build

echo ">> Khởi động engine (lần đầu tải model ~220MB, đợi 1-3 phút)..."
PORT=8082 .venv/bin/python artifacts/study-rag/backend/main.py & ENGINE=$!
trap 'kill $ENGINE 2>/dev/null' EXIT INT TERM
WEB_PORT=${WEB_PORT:-8080}
echo ">> Mở http://localhost:$WEB_PORT"
PORT=$WEB_PORT NODE_ENV=production RAG_ENGINE_URL=http://127.0.0.1:8082 \
  STATIC_DIR="$PWD/artifacts/study-rag/dist/public" \
  node --enable-source-maps artifacts/api-server/dist/index.mjs
