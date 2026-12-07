#!/usr/bin/env bash
# Publish src/tadvc as the Kaggle dataset trncaotrngqu/tadvc-code (create or new version).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
USER=${KAGGLE_USER:-trncaotrngqu}
PKG="$REPO/runs/kaggle_pkg/tadvc-code"
rm -rf "$PKG"; mkdir -p "$PKG"
rsync -a --exclude '__pycache__' "$REPO/src/tadvc/" "$PKG/tadvc/"
cat > "$PKG/dataset-metadata.json" <<EOF
{"title": "tadvc code", "id": "${USER}/tadvc-code", "licenses": [{"name": "MIT"}]}
EOF
if kaggle datasets list -m --csv 2>/dev/null | grep -q "${USER}/tadvc-code"; then
  kaggle datasets version -p "$PKG" -m "sync $(date +%H%M%S)" --dir-mode tar 2>&1 | tail -2
else
  kaggle datasets create -p "$PKG" --dir-mode tar 2>&1 | tail -2
fi
