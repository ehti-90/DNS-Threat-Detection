@echo off
title DNS Threat Detector - demo
rem Double-click to start the demo and open it in your browser.
rem First run only: creates the Python environment and installs the packages.
cd /d "%~dp0"
set "URL=http://localhost:8501"
set "TF_CPP_MIN_LOG_LEVEL=3"
set "PYTHONWARNINGS=ignore"

rem If the demo is already running, just open it.
powershell -NoProfile -Command "try { Invoke-WebRequest '%URL%/_stcore/health' -UseBasicParsing -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
if %errorlevel%==0 (
    echo The demo is already running. Opening %URL% ...
    start "" "%URL%"
    exit /b 0
)

if not exist ".venv\Scripts\python.exe" (
    echo First run: setting up the Python environment. This can take a while...
    py -3.11 -m venv .venv
    if errorlevel 1 (
        echo.
        echo Python 3.11 was not found. Install it from https://www.python.org/downloads/ and run this file again.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo Installing the packages failed. Check your internet connection and run this file again.
        pause
        exit /b 1
    )
)

if not exist "artifacts_v2\config.json" (
    echo The trained detector is missing from artifacts_v2. See README.md to train it.
    pause
    exit /b 1
)

rem Open the browser as soon as the server answers (waits up to 2 minutes).
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 120; $i++) { try { Invoke-WebRequest '%URL%/_stcore/health' -UseBasicParsing -TimeoutSec 2 | Out-Null; Start-Process '%URL%'; break } catch { Start-Sleep -Seconds 1 } }"

echo Starting the DNS Threat Detector at %URL%
echo The browser opens by itself once the models have loaded.
echo Keep this window open while you use the demo. Close it to stop the demo.
echo.
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false
pause
