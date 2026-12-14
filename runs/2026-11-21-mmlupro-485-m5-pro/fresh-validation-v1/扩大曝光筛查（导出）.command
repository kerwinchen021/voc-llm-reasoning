#!/bin/zsh
cd "$(dirname "$0")/.." || exit 1
RUNTIME="$HOME/Library/Application Support/VoC Runtime/project"
PY="$RUNTIME/.audit-env/bin/python"; [ -x "$PY" ] || PY=python3
"$PY" fresh-validation-v1/export_extra.py "$PWD" 2>&1 | tee fresh-validation-v1/export_extra.log
