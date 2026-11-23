# VoC v60-signal · Panfeng 调度作业目录（待批准）

由 research-station/panfeng_scheduler.py 调用。start.sh、status.sh、fetch.sh、progress.sh 由 signal-acquisition 的作业目录改出，只替换了运行包名、哈希、远端目录和入口；沿用 setsid、nohup、< /dev/null、导入检查和缺包自动安装。权重优先使用 /workspace/voc/qwen3-0.6b，缺失时下载固定版本（需要磁盘 >1.9 GB）。

状态：排表里未设 jobDir，也未批准，调度程序不会运行。用户批准后执行：
python3 gpu_queue.py update <v60-signal 行 ID> --job-dir "<本目录的绝对路径>" --approved yes --note "用户批准：…"
