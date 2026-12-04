#!/usr/bin/env bash
# Start the local helper (speech-to-text, scoring, storage) for the Meet panel and dashboard.
#
#   scripts/start-helper.sh <chrome-extension-id>
#
# The ID is shown on the Interview Integrity card in chrome://extensions. It can also be
# set once with:  export II_EXTENSION_ID=<id>
set -euo pipefail
cd "$(dirname "$0")/.."

EXT_ID="${1:-${II_EXTENSION_ID:-}}"
if [ -z "$EXT_ID" ]; then
  echo "Usage: scripts/start-helper.sh <chrome-extension-id>  (see chrome://extensions)" >&2
  exit 1
fi
if [ ! -x .venv/bin/python ]; then
  echo "No .venv found. Run the one-time setup in README.md first." >&2
  exit 1
fi

# Allowed callers: the Meet extension and the local dashboard (npm run dev, port 5173).
export INTERVIEW_INTEGRITY_API_ALLOWED_ORIGINS="chrome-extension://${EXT_ID},http://127.0.0.1:5173"
exec .venv/bin/python -m interview_integrity.api
