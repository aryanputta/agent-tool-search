#!/usr/bin/env bash
# Download BFCL Live + ToolRet and evaluate tool-search vs dump / grep / BM25.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}"

python3 bench/fetch_real_datasets.py

echo
echo "  compiling tool-search --release"
cargo build --release --quiet --bin tool-search

BIN=./target/release/tool-search
DATA=bench/data

if [[ -f "$DATA/bfcl_live.tools.jsonl" && -f "$DATA/bfcl_live.queries.jsonl" ]]; then
  echo
  echo "========== BFCL Live =========="
  "$BIN" eval-dataset \
    --corpus "$DATA/bfcl_live.tools.jsonl" \
    --queries "$DATA/bfcl_live.queries.jsonl" \
    --threads 4 --iters 3 --warmup 1 --examples 6
else
  echo "BFCL Live jsonl missing — see fetch errors above"
fi

if [[ -f "$DATA/toolret.tools.jsonl" && -f "$DATA/toolret.queries.jsonl" ]]; then
  echo
  echo "========== ToolRet (pooled corpus) =========="
  "$BIN" eval-dataset \
    --corpus "$DATA/toolret.tools.jsonl" \
    --queries "$DATA/toolret.queries.jsonl" \
    --threads 4 --iters 1 --warmup 0 --examples 6 \
    --grep-max-queries 400
else
  echo "ToolRet jsonl missing — see fetch errors above"
fi
