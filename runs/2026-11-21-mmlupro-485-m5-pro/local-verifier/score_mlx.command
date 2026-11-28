#!/bin/zsh
cd "$(dirname "$0")"
"$HOME/Library/Application Support/VoC Runtime/project/.audit-env/bin/python" score_mlx.py > score_mlx.log 2>&1

