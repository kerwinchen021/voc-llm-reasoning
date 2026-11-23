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

## 夜间模式（用户睡觉时不停工）

- **开启**：只有当用户在本项目对话里说出要去睡觉的意思（如「我要去睡觉」「我去睡了」「晚安」）时才开启；平时不自动续跑。
- **开启后**：立即用 send_later 给本对话设每 10 分钟一次的续跑提醒。每次醒来先看上一步是否仍在运行（进程、日志、输出计数）；在运行就只记录进度，已停下就按 HANDOFF 的下一步继续推进，然后再设下一个 10 分钟提醒。目标是持续优化直到达到 HANDOFF 里的验收目标；达标时停止续跑并写总结。
- **关闭**：用户说「我起床了」（或同义表达）时，立即停止自动检测：删除本对话所有待触发的续跑提醒（list_triggers 找到后 delete_trigger），不再新设；随后给用户一份夜间总结（做了什么、结果、失败、需要用户决定的事）。
- **夜间约束**：遵守本文件其他规则；涉及代码直接调用 Claude Code；GPU 只跑用户已批准的作业（未批准的登记到研究站排表并写回报，不自行开机）；Panfeng 只用 GPU1；不动封存题与正式外测；不推新的 GitHub 分支、不发布网页；遇到需要用户决定的事，写回报后转做其他不依赖它的工作。
- **回报**：每完成一个实质步骤，在 `/Users/gavin0576/Documents/ChatGPT/New project/research-station/coordination/inbox/` 写一份回报（格式见上级 README.md），并更新 HANDOFF 与实验日志。

研究站发布、GitHub 推送（已登记仓库与分支）和 Vast 网页控制台开停机，均由本项目 AI 用本机已有权限自行完成，无需用户亲自上传；流程见 RESEARCH_STATION_PUBLISH.md 与 VAST_CONNECT.md。公开部署、删除历史或用户文件、销毁或新租实例、改账户计费、写出凭据仍须用户当场同意。
