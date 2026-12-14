# o70-5090 · 在 RTX 5090 上重跑 Original70（同硬件对照）

v60-signal 跑在 RTX 5090 上，而它要对比的 Original70 数据是之前在 RTX 5070 Ti 上采集的（signal-acquisition）。这个作业用同一个运行包，在 5090 上把 Original70 重跑一遍：队列、种子、打分器、信号和读出都不变，用于消除跨硬件的 fp16 数值差异。

和 signal-acquisition 运行包相比只改了两处：run.sh 的 GPU 序号改为从环境变量读取（默认 0）；入口脚本里的一句报错文字。两个文件的 SHA256SUMS 已更新。job/ 目录由 v60-signal/job 改出（含清理步骤、transformers 安装、启动后脱离并确认进程）。

批准：用户 2026-11-23 15:29 在对话中说“你可以跑了”。
