@echo off
REM Optional: install the offline pix2tex fallback (~2 GB). Run the night before.
cd /d %~dp0
if not exist .venv (
    python -m venv .venv
)
call .venv\Scripts\activate.bat
pip install -r requirements.txt -r requirements-ocr.txt
pause
