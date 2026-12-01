@echo off
REM Math Recognition - AI Solver (Windows one-click setup + run)
REM The heavy offline OCR model is OPTIONAL: run install-ocr.bat for it.
cd /d %~dp0
if not exist .venv (
    python -m venv .venv
    call .venv\Scripts\activate.bat
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate.bat
)
if not exist .streamlit\secrets.toml (
    echo.
    echo [!] No .streamlit\secrets.toml found - handwriting recognition
    echo     will use the offline model if installed, otherwise typed input only.
    echo     Copy secrets.example.toml to .streamlit\secrets.toml and add your key.
    echo.
)
streamlit run app.py
pause
