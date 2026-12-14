#!/bin/zsh
# Read-only: report the local VoC runtime (python, mlx, mlx_lm, transformers, torch, cached Qwen3 weights).
cd "$(dirname "$0")"
R="$HOME/Library/Application Support/VoC Runtime/project"
{
for PY in "$R/.audit-env/bin/python" "$R/.venv/bin/python"; do
  [ -x "$PY" ] || continue
  echo "== $PY"; "$PY" -c "import sys;print(sys.version)"
  for m in mlx mlx_lm transformers torch numpy; do "$PY" -c "import $m;print('$m',getattr($m,'__version__','?'))" 2>&1 | tail -1; done
done
ls "$R" | head -40
find "$R" "$HOME/.cache/huggingface/hub" -maxdepth 4 -iname "*qwen3*" 2>/dev/null | head -20
find "$R" -maxdepth 4 -name "model.safetensors" 2>/dev/null | head
sysctl -n machdep.cpu.brand_string; sysctl -n hw.memsize
} > env_probe.log 2>&1

