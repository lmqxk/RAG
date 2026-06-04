@echo off
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
if not exist ".venv\" (
    echo [ERROR] No virtual environment found. Run setup.bat first.
    pause
    exit /b 1
)
call .venv\Scripts\activate.bat
echo Starting Engineering RAG Assistant Web UI...
echo.

:: Auto-open browser when port is ready
start /b "" powershell -Command "$url='http://127.0.0.1:8000'; $t=0; do { try { $r=invoke-webrequest $url -UseBasicParsing -TimeoutSec 2; if($r.StatusCode -eq 200){start $url; break} }catch{}; start-sleep 2; $t+=2 } while($t -lt 120)"

python -m uvicorn app:app --host 127.0.0.1 --port 8000
if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Program exited with code %ERRORLEVEL%
    pause
)
