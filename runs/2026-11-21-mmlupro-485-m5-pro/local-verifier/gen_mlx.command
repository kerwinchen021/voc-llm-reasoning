#!/bin/zsh
cd "$(dirname "$0")"
"$HOME/Library/Application Support/VoC Runtime/project/.audit-env/bin/python" gen_mlx.py 160 > gen_mlx.log 2>&1
