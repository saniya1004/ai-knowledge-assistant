#!/bin/bash
# Quick setup script — run once after clone
set -e

echo "Setting up AI Knowledge Assistant..."
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
mkdir -p data/uploads data/vector_store
cp .env.example .env
echo ""
echo "Done! Next steps:"
echo "  1. Edit .env and set ANTHROPIC_API_KEY"
echo "  2. Run: source .venv/bin/activate"
echo "  3. Run: uvicorn app.main:app --reload"
