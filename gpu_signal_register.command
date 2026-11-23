#!/bin/zsh
# Add the VoC signal-acquisition row to the shared Panfeng queue (status 排队中). Approval is set separately.
Q=~/Documents/ChatGPT/New\ project/research-station/gpu_queue.py
python3 "$Q" add --project voc --run-id signal-acquisition \
  --task "Original70 置信信号采集：MMLU-Pro 477 开发 + TabMWP 623 作者训练，2 种子，逐 token 对数概率/熵 + 终答检查点选项读出" \
  --gpus 1 --eta "单卡 GPU1 约 2–3 小时（烟测后按实测更新）；可在 477 题完成后中止" \
  --inputs "runs/2026-11-21-mmlupro-485-m5-pro/signal-acquisition/panfeng-signal-acquisition.zip sha256 317c3524…097f" \
  --code-version "signal_backend.py（生成循环与 torch_voc_backend 逐行一致，仅加记录）" \
  --prerequisites "实例开机；GPU1 空闲；无他项目租约；/workspace 余量 >900 MB；先烟测 1 批" \
  --artifacts "runs/2026-11-21-mmlupro-485-m5-pro/signal-acquisition/" --approved ${1:-no} && python3 "$Q" list | head -40
read "?回车关闭"
