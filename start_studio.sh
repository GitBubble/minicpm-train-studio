#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8765}"
HOST="${HOST:-0.0.0.0}"

LAN_IP="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || hostname -I 2>/dev/null | awk '{print $1}' || echo '127.0.0.1')"
LOCAL_HOST="$(scutil --get LocalHostName 2>/dev/null || hostname -s 2>/dev/null || echo 'localhost')"
echo "================================================================"
echo "  MiniCPM-1B Weight Geometry Studio (FastAPI + ECharts + Manim)"
echo "  Bonjour   : http://${LOCAL_HOST}.local:${PORT}  (bypasses *.local proxy!)"
echo "  Local URL : http://127.0.0.1:${PORT}"
echo "  LAN URL   : http://${LAN_IP}:${PORT}"
echo "================================================================"

cd "${DIR}"
exec "${DIR}/.venv/bin/uvicorn" studio.server:app --host "${HOST}" --port "${PORT}"
