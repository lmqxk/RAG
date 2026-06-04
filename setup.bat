@echo off
cd /d "%~dp0"
setlocal enabledelayedexpansion

echo(
echo   ============================================
echo    RAG Engineering QA - Environment Setup
echo   ============================================
echo(

rem ========================
rem Step 1: Check uv
rem ========================
echo   [1/5] Checking uv ...
where uv >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo   [!!] uv not found. Installing via pip ...
    pip install uv
    if %ERRORLEVEL% neq 0 (
        echo   [XX] Failed to install uv. Install it manually: pip install uv
        pause
        exit /b 1
    )
    echo   [OK] uv installed.
) else (
    echo   [OK] uv found.
)

rem ========================
rem Step 2: Recreate venv (Python 3.10)
rem ========================
echo   [2/5] Creating virtual environment with uv (Python 3.10) ...
if exist ".venv\" (
    echo   [..] .venv exists, checking Python version ...
    .venv\Scripts\python -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,10) else 1)"
    if !ERRORLEVEL! equ 0 (
        echo   [OK] .venv already has Python 3.10. Skipping.
    ) else (
        echo   [!!] Wrong Python version, recreating ...
        rmdir /s /q ".venv"
        uv venv .venv --python 3.10
        if !ERRORLEVEL! neq 0 (
            echo   [XX] Failed to create virtual environment.
            pause
            exit /b 1
        )
        echo   [OK] Virtual environment recreated.
    )
) else (
    uv venv .venv --python 3.10
    if !ERRORLEVEL! neq 0 (
        echo   [XX] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo   [OK] Virtual environment created.
)

rem ========================
rem Step 3: Activate .venv and install PyTorch
rem ========================
echo   [3/5] Activating .venv and installing PyTorch 2.4.0 with CUDA 12.1 ...
call .venv\Scripts\activate.bat
uv pip install "torch==2.4.0+cu121" --index-url https://download.pytorch.org/whl/cu121
if !ERRORLEVEL! neq 0 (
    echo   [!!] torch install failed. Retrying from default PyPI ...
    uv pip install torch>=2.4.0
)

rem ========================
rem Step 4: Install remaining deps
rem ========================
echo   [4/5] Installing remaining dependencies from requirements.txt ...
uv pip install -r requirements.txt
if !ERRORLEVEL! neq 0 (
    echo   [!!] Some dependencies may have issues (see above).
)

rem ========================
rem Step 4b: Install local markitdown
rem ========================
if exist "markitdown\setup.py" (
    echo   [....] Installing markitdown (local) ...
    uv pip install ./markitdown
    if !ERRORLEVEL! neq 0 (
        echo   [!!] markitdown install had issues.
    ) else (
        echo   [OK] markitdown installed.
    )
) else (
    echo   [--] markitdown/ not found, skipping.
)

rem ========================
rem Step 5: Run deploy check
rem ========================
echo   [5/5] Running environment check ...
echo(
python scripts/deploy_check.py

echo(
echo   ============================================
echo   Setup complete!
echo(
echo   To start the application:
echo       run.bat
echo       run.bat --eval
echo   ============================================
echo(
pause
