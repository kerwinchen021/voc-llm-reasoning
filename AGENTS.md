# VoC 项目维护

- 开始工作先读根目录 [HANDOFF.md](HANDOFF.md)，然后打开涉及的原始登记、结果和哈希回执。以实际数据与当前共享队列核对上次状态。
- 每次实质性更新，在同一次交付中刷新 HANDOFF 的当前结论、运行中任务、限制和下一步。在 [现有实验日志](runs/2026-11-21-mmlupro-485-m5-pro/LOCAL_REPRODUCTION.md) 记下纽约日期、改了什么、原因、实际验证结果、局限和后续入口。入口移动时同步更新 [README](README.md)，使下一位接手者能从根目录找到证据。
- 结果明确标出数据角色、题数、两个种子、对照、计费范围，以及回放或整策略实跑。保留失败结果、原始批次和旧版论文／图像。冻结策略和验收登记后再使用未参与调优的独立题。
- 更新站内展示时沿用 [VoC 内容交付](research-site-handoff/voc/README.md)，中央站使用本机回环与所有者登录。用于论文的图按图 ID、PNG/PDF 哈希和作者批准的确切版本处理。研究凭据与认证链接留在原有授权环境。
- 共享 GPU 使用 [原 Notion 队列](http://127.0.0.1:8187/gpu-queue)。只使用已授权的 Panfeng 单卡，落实占用与租约核验，实际开始、进度、耗时与交接回写原作业；完成后确认 Inactive，保留实例与磁盘。
- 更换运行时、数据来源或模型版本时，在 HANDOFF 写明获取权限、固定版本、已有哈希及最短复审命令。接手者应能凭本目录定位原件，凭据留在原授权环境。

每次模型更新时按 [模型更新记录](MODEL_UPDATES.md) 补齐 Notion、研究站网页、模型和代码的版本与验证，同时维护当前交接。

共享 GPU 排表自 2026-11-23 起改用本机研究站 http://127.0.0.1:8187/gpu-queue（`research-station/gpu_queue.py` 更新），不再使用 Notion 队列。

使用显卡或上传 GitHub 前，先读 HANDOFF.md 顶部「GPU 与 GitHub 调度说明」：Panfeng 只用 GPU1（CUDA_VISIBLE_DEVICES=1），开机、SSH、运行和停机按根目录 VAST_CONNECT.md 自行完成（只跑用户批准的作业，遵守排表与租约）；GitHub 只用本机已登录的 gh，单文件 ≤50 MB，不推权重与凭据。

涉及代码编写或优化时，直接调用 Claude Code（`claude -p`）完成，无需用户操作；审阅 diff、跑验收、记入 HANDOFF，并在 `/Users/gavin0576/Documents/ChatGPT/New project/research-station/coordination/inbox/` 写回报给总调度（格式见 ../README.md）。不得把凭据或私有映射放进提示词；GPU、GitHub、外测与发布仍需各自授权。
