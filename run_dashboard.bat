@echo off
setlocal
cd /d "%~dp0"

echo ========================================================
echo        VANTA COASTAL DEFENSE COMMAND CENTRE
echo        Detect Early. Protect the Sea.
echo ========================================================
echo.

echo Launching Streamlit Dashboard on http://localhost:8501 ...
echo.

python -m streamlit run src/app.py --server.port 8501

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Dashboard failed to start with python.
    echo Trying fallback launcher with py...
    py -m streamlit run src/app.py --server.port 8501
)

pause
