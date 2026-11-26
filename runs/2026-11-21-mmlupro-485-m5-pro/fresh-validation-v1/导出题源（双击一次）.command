#!/bin/zsh
# One-time: copy pinned TabMWP/SVAMP/ASDiv sources and the used-prompt registry into the VoC project.
cd "$(dirname "$0")/.." || exit 1
RUNTIME="$HOME/Library/Application Support/VoC Runtime/project"
PY="$RUNTIME/.audit-env/bin/python"; [ -x "$PY" ] || PY="$RUNTIME/.venv/bin/python"; [ -x "$PY" ] || PY=python3
"$PY" fresh-validation-v1/export_sources.py "$PWD" 2>&1 | tee fresh-validation-v1/export.log
S=fresh-validation-v1/sources
ls "$S" | grep -qi svamp || { mkdir -p $S/download-svamp && curl -fsSL https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json -o $S/download-svamp/SVAMP.json && echo "SVAMP downloaded"; }
ls "$S" | grep -qi asdiv || { mkdir -p $S/download-asdiv && curl -fsSL https://raw.githubusercontent.com/chaochun/nlu-asdiv-dataset/master/dataset/ASDiv.xml -o $S/download-asdiv/ASDiv.xml && echo "ASDiv downloaded"; }
shasum -a 256 $S/download-*/* 2>/dev/null | tee -a fresh-validation-v1/export.log
read "?完成，按回车关闭"
