# VoC 信号采集 · Panfeng 调度作业目录

由共享调度程序 `research-station/panfeng_scheduler.py` 调用，接口见该文件开头的说明。

- `start.sh`：核对运行包哈希；在实例上查找固定版本的 Qwen3-0.6B 权重（缺失且磁盘余量足够时下载 c1899de2 版本）；上传、解包；烟测 1 批；然后在后台跑全量，PID 写入 `pid` 文件。
- `status.sh`：manifest 显示完成时输出 complete；进程仍在时输出 running；其余情况输出 failed。
- `fetch.sh`：把 out、smoke 目录和日志取回到 `../results/`，并逐批核对回执哈希。
