#!/usr/bin/env bash
# One-command install of the agent-tool-search CLI (and optionally the C11 library).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

if ! command -v cargo >/dev/null 2>&1; then
  echo "install.sh: cargo is required (https://rustup.rs)" >&2
  exit 1
fi

cargo install --path . --force
echo "installed: $(command -v agent-tool-search || echo "$HOME/.cargo/bin/agent-tool-search")"
echo "try:  agent-tool-search query \"refund a duplicate card charge\""
echo "      agent-tool-search bench --quick"

if [[ "${WITH_C:-0}" == "1" ]]; then
  make -C c CC=gcc install PREFIX="${PREFIX:-/usr/local}"
fi
