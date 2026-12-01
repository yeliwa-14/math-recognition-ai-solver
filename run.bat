@echo off
REM Math Recognition - AI Solver (Windows one-click setup + run)
cd /d %~dp0
if not exist .venv (
    python -m venv .venv
    call .venv\Scripts\activate.bat
    pip install -r requirements.txt
    pip install -r requirements-ocr.txt
) else (
    call .venv\Scripts\activate.bat
)
streamlit run app.py
pause
