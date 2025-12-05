#!/bin/bash
# Hint from Snorkel
# Expert-authored step-by-step solution contained with a shell script that reliably and accurately completes the task.

# It must leave behind any artifacts that the tests expect (e.g., /app/results.json).
 
set -euo pipefail
 
cd /app
 
echo "[oracle] Generating synthetic dataset (if missing)..."
if [ ! -f "/app/data.csv" ]; then
  python make_data.py --output-path /app/data.csv --random-seed 42
fi
 
echo "[oracle] Running model comparison CLI..."
python cli.py \
  --data-path /app/data.csv \
  --output-path /app/results.json \
  --model-a logreg \
  --model-b random_forest \
  --random-seed 42
 
echo "[oracle] Completed oracle run. Report written to /app/results.json."