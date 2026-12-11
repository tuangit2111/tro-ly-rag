@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PNPM=npx -y pnpm@10.34.9"

if not exist .env (
  copy .env.example .env >nul
  echo [*] Da tao file .env. Mo .env, dan GEMINI_API_KEY roi chay lai.
  notepad .env
  exit /b 1
)
for /f "usebackq eol=# tokens=1,* delims==" %%a in (".env") do set "%%a=%%b"
if not defined WEB_PORT set "WEB_PORT=8080"
if "%GEMINI_API_KEY%"=="" ( echo !! Chua dien GEMINI_API_KEY trong .env & exit /b 1 )
echo %GEMINI_API_KEY% | findstr /c:"your_gemini_api_key_here" >nul && ( echo !! Chua dien GEMINI_API_KEY trong .env & exit /b 1 )

where node >nul 2>&1 || ( echo !! Can cai Node.js 22 LTS tai nodejs.org & exit /b 1 )
node -e "const v=process.versions.node.split('.').map(Number);process.exit((v[0]>22||(v[0]===22&&v[1]>=12)||(v[0]===20&&v[1]>=19))?0:1)" || ( echo !! Node.js qua cu. Can ^>= 20.19 hoac ^>= 22.12 ^(khuyen dung 22 LTS^) & exit /b 1 )
set "PY="
for %%v in (3.14 3.13 3.12) do if not defined PY (
  py -%%v -c "import sys" >nul 2>&1 && set "PY=py -%%v"
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,12)<=sys.version_info[:2]<=(3,14) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo !! Khong tim thay Python 3.12 den 3.14. Cai tu python.org, tick "Add python.exe to PATH".
  echo    Neu 'python' mo Microsoft Store: Settings ^> Apps ^> Advanced app settings ^> App execution aliases, tat python.exe
  exit /b 1
)
echo [*] Dung Python: %PY%

if not exist .venv ( echo [*] Tao moi truong Python... & %PY% -m venv .venv || exit /b 1 )
echo [*] Cai thu vien Python...
.venv\Scripts\python.exe -m pip install -q -r artifacts\study-rag\backend\requirements.txt || exit /b 1
echo [*] Cai thu vien Node...
call %PNPM% install --frozen-lockfile || exit /b 1
echo [*] Build API va giao dien...
set NODE_ENV=production
call %PNPM% --filter @workspace/api-server run build || exit /b 1
call %PNPM% --filter @workspace/study-rag run build || exit /b 1

echo [*] Khoi dong engine trong cua so moi ^(lan dau tai model ~220MB, doi 1-3 phut^)...
start "RAG engine" cmd /k "set PORT=8082&& .venv\Scripts\python.exe artifacts\study-rag\backend\main.py"

set PORT=%WEB_PORT%
set RAG_ENGINE_URL=http://127.0.0.1:8082
set STATIC_DIR=%CD%\artifacts\study-rag\dist\public
echo [*] Mo http://localhost:%WEB_PORT%
start "" http://localhost:%WEB_PORT%
node --enable-source-maps artifacts\api-server\dist\index.mjs
