#!/usr/bin/env bash
# start.sh — one-command startup for Math Recognition & Step-by-Step Solver.
#
# Works in GitHub Codespaces and on any Linux/macOS machine with Python 3:
#   ./start.sh
#
# It installs everything that is missing — the light dependencies AND the
# offline OCR model (pix2tex, ~2 GB, downloaded once on the first run) —
# warns if no handwriting API key is configured, frees port 8501, and
# launches the Streamlit app.
set -e
cd "$(dirname "$0")"

echo "==> Math Recognition — starting up"

# 1) Python must exist
if ! command -v python3 >/dev/null 2>&1; then
  echo "ERROR: python3 not found. Install Python 3.10 or newer first." >&2
  exit 1
fi

# 2) Light dependencies — skipped when Streamlit is already importable
if ! python3 -c "import streamlit" >/dev/null 2>&1; then
  echo "==> Installing dependencies (first run only, a few minutes)..."
  python3 -m pip install -r requirements.txt
else
  echo "==> Dependencies already installed"
fi

# 3) Offline OCR model (pix2tex) — the last-resort engine. ~2 GB download
#    on the first run; skipped when already installed. A failure here is
#    NOT fatal: the cloud engines (Groq/Gemini) still read handwriting.
if ! python3 -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('pix2tex') else 1)" >/dev/null 2>&1; then
  echo "==> Installing the offline OCR model (pix2tex, ~2 GB, one-time download)..."
  if ! python3 -m pip install -r requirements-ocr.txt; then
    echo "WARNING: the offline OCR model could not be installed — continuing"
    echo "         without it. Cloud recognition (Groq/Gemini) still works."
  fi
else
  echo "==> Offline OCR model already installed"
fi

# 4) Handwriting keys — the app still runs without them (typed input and
#    the offline model keep working), but cloud recognition needs a key.
if [ -z "$GROQ_API_KEY" ] && [ -z "$GEMINI_API_KEY" ] \
   && [ ! -f .streamlit/secrets.toml ]; then
  echo "WARNING: no GROQ_API_KEY / GEMINI_API_KEY in the environment and no"
  echo "         .streamlit/secrets.toml found — cloud handwriting recognition"
  echo "         is OFF. Set a key or copy secrets.example.toml to"
  echo "         .streamlit/secrets.toml and fill in your keys."
fi

# 5) Free the port if an old instance is still running
if command -v pkill >/dev/null 2>&1; then
  pkill -f "streamlit run app.py" 2>/dev/null || true
fi

# 6) Launch
echo "==> Launching the app: http://localhost:8501"
exec python3 -m streamlit run app.py --server.port 8501
