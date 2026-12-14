#!/bin/zsh
cd "$(dirname "$0")"
"$HOME/Library/Application Support/VoC Runtime/project/.audit-env/bin/python" cross_score_mlx.py > cross_score_mlx.log 2>&1

