#!/bin/bash
# Re-plan every v11m series in geometry-only mode with the OLD leg behaviour (NOCTA_LEGFIX=0) and log the leg QA numbers per frame
# (NOCTA_LEGQA=log). Same chunk plans and seeds as scripts/run_overnight_v11m.sh. Output: out/v11m_legaudit/chunk_XX/dry_seq_*.json
cd "$(dirname "$0")/../.."
PY=.venv/bin/python; mkdir -p out/v11m_legaudit
run() { f=$1; c=$(basename $f .json); n=${c#chunk_}; seed=$((3000 + 10#$n))
  NOCTA_LEGFIX=0 NOCTA_LEGQA=log $PY src/gen.py out/v11m_legaudit/$c 1 $seed --features all,stalls --stall-share 1 --lighting 1 --cctv 1 --mild 1 --dry 1 --motion $f > out/v11m_legaudit/$c.log 2>&1; }
worker() { i=0; for f in out/v11m_plans/chunks/chunk_*.json; do if [ $((i % 2)) -eq $1 ]; then run $f; fi; i=$((i+1)); done; }
worker 0 & worker 1 & wait; echo AUDIT DONE
