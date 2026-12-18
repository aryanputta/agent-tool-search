#!/usr/bin/env bash
# Production-realism multi-turn: long tool-output dialogue, extra tool_search hop,
# domain-partitioned subagent, and k=5/10/15 recall-vs-cost on real BFCL v3.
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

run_one() {
  local title="$1"
  shift
  echo
  echo "========== ${title} =========="
  "$BIN" eval-multiturn "$@"
}

# Dialogue-size sweep (k=5) + extra tool_search hop.
for TOK in 0 2000 8000; do
  run_one "Native 129 tools  ·  k=5  ·  tool-output-tokens=${TOK}  ·  search-hop=on" \
    --corpus "$TOOLS" --trajectories "$TRAJ" --k 5 \
    --tool-output-tokens "$TOK" --include-search-hop

  if [[ -f "$DATA/toolret.tools.jsonl" ]]; then
    run_one "+ ToolRet 3,000 (3,129 tools)  ·  k=5  ·  tool-output-tokens=${TOK}  ·  search-hop=on" \
      --corpus "$TOOLS" --trajectories "$TRAJ" \
      --extra-corpus "$DATA/toolret.tools.jsonl" --extra-limit 3000 \
      --k 5 --tool-output-tokens "$TOK" --include-search-hop
  fi
done

# Recall-vs-cost sweep at typical production tool output (2,000 tok/turn).
# k=5 @ 2000 tok also appears in the dialogue sweep; the extra print is cheap and
# keeps this sweep a single self-contained table set.
for K in 5 10 15; do
  run_one "Native 129 tools  ·  k=${K}  ·  tool-output-tokens=2000  ·  search-hop=on" \
    --corpus "$TOOLS" --trajectories "$TRAJ" --k "$K" \
    --tool-output-tokens 2000 --include-search-hop

  if [[ -f "$DATA/toolret.tools.jsonl" ]]; then
    run_one "+ ToolRet 3,000 (3,129 tools)  ·  k=${K}  ·  tool-output-tokens=2000  ·  search-hop=on" \
      --corpus "$TOOLS" --trajectories "$TRAJ" \
      --extra-corpus "$DATA/toolret.tools.jsonl" --extra-limit 3000 \
      --k "$K" --tool-output-tokens 2000 --include-search-hop
  fi
done
