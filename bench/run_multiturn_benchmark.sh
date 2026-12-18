#!/usr/bin/env bash
# Download real BFCL multi-turn trajectories and compare dump / naive / top-header / tail-injected.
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
TRAJ="$DATA/bfcl_multiturn.trajectories.jsonl"
TOOLS="$DATA/bfcl_multiturn.tools.jsonl"

if [[ ! -f "$TOOLS" || ! -f "$TRAJ" ]]; then
  echo "BFCL multi-turn jsonl missing — see fetch errors above"
  exit 1
fi

echo
echo "========== BFCL v3 multi-turn base (native toolset) =========="
"$BIN" eval-multiturn --corpus "$TOOLS" --trajectories "$TRAJ" --k 5

if [[ -f "$DATA/bfcl_live.tools.jsonl" ]]; then
  echo
  echo "========== BFCL multi-turn + BFCL Live pooled corpus =========="
  "$BIN" eval-multiturn \
    --corpus "$TOOLS" \
    --trajectories "$TRAJ" \
    --extra-corpus "$DATA/bfcl_live.tools.jsonl" \
    --k 5
fi

if [[ -f "$DATA/toolret.tools.jsonl" ]]; then
  echo
  echo "========== BFCL multi-turn + ToolRet subset (3,000 real tools) =========="
  "$BIN" eval-multiturn \
    --corpus "$TOOLS" \
    --trajectories "$TRAJ" \
    --extra-corpus "$DATA/toolret.tools.jsonl" \
    --extra-limit 3000 \
    --k 5
fi
