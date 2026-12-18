#!/usr/bin/env bash
# Reproduce every number in the README on this machine.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo
echo "  compiling tool-search --release (target-cpu=native)"
echo
export RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}"
cargo build --release --quiet

exec ./target/release/tool-search bench --threads 4 "$@"
