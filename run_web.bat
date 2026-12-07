@echo off
setlocal
cd /d "%~dp0"

set "PATH=%LOCALAPPDATA%\Programs\Ollama;%USERPROFILE%\AppData\Local\Programs\Ollama;C:\Users\does\.config\multigravity-profiles\does\AppData\Local\Programs\Ollama;%PATH%"
if not defined OLLAMA_MODELS (
    if exist "C:\Users\does\.config\multigravity-profiles\does\.ollama\models\manifests" (
        set "OLLAMA_MODELS=C:\Users\does\.config\multigravity-profiles\does\.ollama\models"
    )
)
if not defined HF_HOME set "HF_HOME=C:\Users\does\.cache\huggingface"

echo ============================================================
echo   AL-MIZAN: Islamic Knowledge ^& Scripture RAG Web Server
echo ============================================================
echo.

where ollama >nul 2>&1
if errorlevel 1 (
    echo [PERINGATAN] Perintah 'ollama' tidak ditemukan di PATH.
    echo Pastikan Ollama sudah terpasang di "%LOCALAPPDATA%\Programs\Ollama".
) else (
    powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }" >nul 2>&1
    if errorlevel 1 (
        echo [1/3] Menyalakan layanan Ollama di latar belakang...
        start "Ollama Serve" /min cmd /c "ollama serve"
        timeout /t 3 /nobreak >nul
    ) else (
        echo [1/3] Layanan Ollama sudah aktif.
    )
)

echo [2/3] Membuka http://127.0.0.1:8000 di browser...
start "" /b cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:8000"

echo [3/3] Menjalankan server FastAPI (uvicorn)...
echo Tekan Ctrl+C untuk menghentikan server.
echo.
"C:\Users\does\AppData\Local\Programs\Python\Python311\python.exe" -m uvicorn web.server:app --host 127.0.0.1 --port 8000

endlocal
