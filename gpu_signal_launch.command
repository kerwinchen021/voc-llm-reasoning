#!/bin/zsh
# VoC signal acquisition on Panfeng (instance 62009981), GPU1 only. Run only after the instance is started
# in the Vast console and the queue row voc-signal-acquisition is approved.
cd "$(dirname "$0")" || exit 1
LOG="runs/2026-11-21-mmlupro-485-m5-pro/signal-acquisition/launch.log"; exec > >(tee -a "$LOG") 2>&1
echo "== $(date '+%F %T %Z') launch"
KEY=~/.ssh/panfeng_ra3_ed25519; ZIP="runs/2026-11-21-mmlupro-485-m5-pro/signal-acquisition/panfeng-signal-acquisition.zip"
ZIPSHA=317c3524c162cec16746f767d056f816866ba6b58f553ba9a7807746f964097f
HOSTS=("${PANFENG_SSH:--p 42093 root@74.82.223.25}" "-p 31083 root@ssh4.vast.ai")
QUEUE=~/Documents/ChatGPT/New\ project/research-station/gpu_queue.py
ROW=$(python3 -c "import json,os;d=json.load(open(os.path.expanduser('~/Documents/ChatGPT/New project/research-station/gpu-queue.json')));print(next((r['id'] for r in d['rows'] if r.get('runId')=='signal-acquisition' and r.get('status') in ('排队中','运行中')),''))")
[ -n "$ROW" ] || { echo "排表里没有待运行的 signal-acquisition 行，请先双击 gpu_signal_register.command"; read "?回车关闭"; exit 1; }
python3 -c "import json,os,sys;d=json.load(open(os.path.expanduser('~/Documents/ChatGPT/New project/research-station/gpu-queue.json')));r=[x for x in d['rows'] if x['id']=='$ROW'][0];sys.exit(0 if r.get('approved') else 1)" || { echo "排表行 $ROW 尚未批准（approved=no）"; read "?回车关闭"; exit 1; }
busy_queue() { python3 - "$ROW" <<'QQ'
import json, os, sys
from datetime import datetime
paths = [os.path.expanduser("~/Library/Application Support/Panfeng Research Station/gpu-queue.json"),
         os.path.expanduser("~/Documents/ChatGPT/New project/research-station/gpu-queue.json")]
best = None
for p in paths:
    try:
        d = json.load(open(p)); t = datetime.fromisoformat(d.get("updatedAt", "1970-01-01T00:00:00+00:00")).timestamp()
        if best is None or t > best[0]: best = (t, d)
    except Exception:
        pass
rows = best[1]["rows"] if best else []
print(" ".join(r["id"] for r in rows if r.get("status") == "运行中" and r["id"] != sys.argv[1]))
QQ
}
[ "$(shasum -a 256 "$ZIP" | cut -d' ' -f1)" = "$ZIPSHA" ] || { echo "运行包哈希不符"; read "?回车关闭"; exit 1; }
OVERRIDE=$([ -f runs/2026-11-21-mmlupro-485-m5-pro/signal-acquisition/GPU1_OVERRIDE ] && echo 1 || echo 0)
DEADLINE=$(( $(date +%s) + 12*3600 ))
while :; do
[ $(date +%s) -lt $DEADLINE ] || { echo "== 等待超过 12 小时，放弃"; exit 1; }
RUNNING=$(busy_queue)
if [ -n "$RUNNING" ]; then echo "== $(date +%T) 排表显示其他任务运行中：$RUNNING，5 分钟后再看"; sleep 300; continue; fi
SSH=""; for h in "${HOSTS[@]}"; do
  if ssh -i $KEY -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15 ${=h} true 2>/dev/null; then SSH="ssh -i $KEY -o IdentitiesOnly=yes -o BatchMode=yes ${h}"; break; fi; done
[ -n "$SSH" ] || { echo "== $(date +%T) 连不上实例，5 分钟后重试"; sleep 300; continue; }
echo "== ssh: $SSH"
# read-only preflight: GPU1 idle, no foreign lease, disk, python, model
${=SSH} "OVERRIDE=$OVERRIDE bash -s" <<'PRE'
set -e
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,pstate --format=csv,noheader
U=$(nvidia-smi -i 1 --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d " ")
case "$U" in 0,*) ;; *)
  if [ "$OVERRIDE" = 1 ]; then
    echo "GPU1 reads $U; GPU1_OVERRIDE present, running compute health check"
    CUDA_VISIBLE_DEVICES=1 /venv/main/bin/python - <<'HC' || exit 3
import time, torch
assert torch.cuda.device_count() == 1, "expected one visible GPU"
a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16); b = torch.randn_like(a)
ref = (a[:256].float() @ b.float()[:, :256]).cpu()
got = (a @ b)[:256, :256].float().cpu()
err = ((got - ref).abs().max() / ref.abs().max()).item()
for _ in range(5): a @ b
torch.cuda.synchronize(); t = time.time(); n = 50
for _ in range(n): a @ b
torch.cuda.synchronize(); dt = time.time() - t
tflops = n * 2 * 4096**3 / dt / 1e12
print(f"health: {tflops:.1f} TFLOPS fp16, rel_err {err:.2e}")
raise SystemExit(0 if tflops >= 15 and err < 2e-2 else 1)
HC
  else echo "GPU1 not idle: $U"; exit 3; fi;;
esac
if [ -f /workspace/.panfeng-lease ] && ! grep -q "^voc " /workspace/.panfeng-lease; then echo "foreign lease: $(cat /workspace/.panfeng-lease)"; exit 4; fi
G=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d " "); [ "$G" -lt 500 ] || { echo "GPU1 memory in use: ${G} MiB"; exit 4; }
df -BM --output=avail /workspace | tail -1
A=$(df -BM --output=avail /workspace | tail -1 | tr -dc 0-9); [ "$A" -gt 900 ] || { echo "disk too small: ${A}M"; exit 5; }
/venv/main/bin/python -c "import torch,transformers;print(torch.__version__,transformers.__version__)"
M=""
for f in $(find -L /workspace/shared-models /workspace -maxdepth 8 -name model.safetensors 2>/dev/null | sort -u); do
  [ "$(sha256sum "$f" | cut -c1-64)" = f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b ] && { M=$(dirname "$f"); break; }
done
if [ -z "$M" ] && [ "$A" -gt 1900 ]; then
  echo "pinned weights not on disk; downloading Qwen/Qwen3-0.6B@c1899de2 to /workspace/voc/qwen3-0.6b (≈1.5 GB)"
  /venv/main/bin/python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-0.6B', revision='c1899de289a04d12100db370d81485cdf75e47ca', local_dir='/workspace/voc/qwen3-0.6b')" >/dev/null 2>&1 || true
  f=/workspace/voc/qwen3-0.6b/model.safetensors
  [ -f "$f" ] && [ "$(sha256sum "$f" | cut -c1-64)" = f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b ] && M=/workspace/voc/qwen3-0.6b
fi
if [ -z "$M" ]; then echo "Qwen3-0.6B pinned weights not found; candidates:"; find -L /workspace -maxdepth 8 -name model.safetensors -exec ls -laL {} \; 2>/dev/null | head; ls /workspace/shared-models; exit 6; fi
echo "MODEL=$M" | tee /tmp/voc_model_path
PRE
rc=$?
if [ $rc -eq 0 ]; then break; fi
if [ $rc -eq 4 ]; then echo "== $(date +%T) 实例被其他项目占用，5 分钟后再看"; sleep 300; continue; fi
echo "== 预检未通过（代码 $rc），未占用 GPU"; read "?回车关闭"; exit 1
done
MODEL=$(${=SSH} 'cut -d= -f2 /tmp/voc_model_path')
RUN=/workspace/voc/signal-acquisition; OUT=$RUN/out
${=SSH} "mkdir -p $RUN && echo \"voc signal-acquisition \$(date -Is) $ROW\" > /workspace/.panfeng-lease && cat /workspace/.panfeng-lease"
${=SSH} "cat > $RUN/pkg.zip" < "$ZIP"
${=SSH} "cd $RUN && rm -rf pkg && mkdir pkg && cd pkg && python3 -m zipfile -e ../pkg.zip . && chmod +x run.sh && echo unpacked"
python3 "$QUEUE" update "$ROW" --status 运行中 --instance-id 62009981 --started-at "$(date -Iseconds)" --note "烟测中（GPU1）" 2>/dev/null || true
echo "== smoke (1 batch, 1 seed)"
${=SSH} "cd $RUN/pkg && timeout 1200 ./run.sh $MODEL $RUN/smoke --smoke" || { echo "== 烟测失败，已保留租约以便查看；请把以上输出发给 Claude"; read "?回车关闭"; exit 1; }
${=SSH} "cd $RUN/pkg && nohup ./run.sh $MODEL $OUT > $RUN/full.log 2>&1 & echo started pid \$!"
python3 "$QUEUE" update "$ROW" --note "烟测通过，全量运行中（GPU1）" 2>/dev/null || true
echo "== 已在后台启动全量。进度：双击 gpu_signal_status.command"
read "?回车关闭"
