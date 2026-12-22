@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
set "VENV_DIR=%SCRIPT_DIR%.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

echo ============================================
echo   ToraSpeech Setup (Python 3.12 / CPU)
echo ============================================

where uv >nul 2>&1
if not errorlevel 1 (
    echo [INFO] uv detected. Creating Python 3.12 virtual environment...
    if not exist "%VENV_PY%" (
        uv venv "%VENV_DIR%" --python 3.12
        if errorlevel 1 goto :error_exit
    )
    echo [INFO] Installing dependencies (PyTorch CPU + chibi-tts / chibi-yomi / chibi-asr)...
    uv pip install --python "%VENV_PY%" --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -r "%SCRIPT_DIR%requirements.txt"
    if errorlevel 1 goto :error_exit
    goto :download_models
)

echo [INFO] uv not found. Falling back to system Python 3.11+...
if not exist "%VENV_PY%" (
    py -3.12 -m venv "%VENV_DIR%" >nul 2>&1
    if errorlevel 1 (
        python -m venv "%VENV_DIR%"
        if errorlevel 1 (
            echo [ERROR] Failed to create virtual environment. Please install Python 3.11 or 3.12.
            goto :error_exit
        )
    )
)

echo [INFO] Upgrading pip...
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 goto :error_exit

echo [INFO] Installing PyTorch (CPU)...
"%VENV_PY%" -m pip install "torch>=2.4.0,<3" --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :error_exit

echo [INFO] Installing ToraSpeech dependencies...
"%VENV_PY%" -m pip install -r "%SCRIPT_DIR%requirements.txt"
if errorlevel 1 goto :error_exit

:download_models
echo.
echo [INFO] Checking and downloading required models...
"%VENV_PY%" "%SCRIPT_DIR%tools\download_models.py"
if errorlevel 1 goto :error_exit

echo.
echo [INFO] Setup complete! Run launch_toraspeech.bat to start ToraSpeech.
pause
exit /b 0

:error_exit
echo.
echo [ERROR] Setup failed.
pause
exit /b 1
