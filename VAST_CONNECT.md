# Panfeng（Vast.ai）连接与使用说明

## ⚠️ GPU 租用新规（2026-12-02 14:50 纽约，用户指令，优先于本文件及各项目旧文档中的冲突内容）

1. **用完马上 Destroy**：作业结束、结果下载并在本地核验哈希后，立即在 Vast 控制台**销毁（Destroy，垃圾桶图标）**实例，并核实「Instances」列表里已经没有这台。不再「停机保留磁盘」（停机仍收存储费）。销毁前务必确认结果已完整拉回本机，实例上的东西会全部消失。
2. **新任务重新租**：有新的获准任务时，在 Vast 控制台重新租一台（按任务需要选显卡和磁盘，优先 1 × RTX 5090 或更便宜且够用的卡，先看 $/小时）。租到后把 Panfeng 公钥加到实例、更新研究站 GPU 排表里的实例 ID。权重和环境每次需重新下载/安装，把这部分时间算进预算；尽量把多个小任务合成一个包，一次租用跑完再销毁。
3. **同一时间最多 1 台**：整个账户名下最多只能有 1 个实例（不分项目）。租之前先打开控制台确认当前实例数为 0；已有实例（无论哪个项目的）就不能再租，在排表排队等它销毁。不得同时租两台。
4. **每天总预算 8 美元**：三个项目合计，按纽约日期算，包含租用小时费、存储费和流量费。租之前先查账本 `research-station/coordination/vast_ledger.md`：今日已花 + 本次预计花费 ≤ $8 才能租；预计超出就不租，在排表写「等预算」，第二天再跑或告诉用户。运行中预计会超出时，先保存进度、拉回结果、销毁实例。
5. **记账**：每次租用和销毁都在账本追加一行（纽约日期、项目、实例 ID、显卡、$/小时、租用时间、销毁时间、实际花费），实际花费以控制台 Billing 显示为准。
6. 租用和销毁由各项目 AI 按本规则自行完成，用户已授权；不得修改账户、充值、改付款方式或调整预算上限，这些仍需用户本人操作。


更新：2026-11-23 01:55 纽约时间（总调度）。三个项目（Lie Detector、VoC、LLM Steering）共用这份说明，各项目的 AI 按此自行开机、连接、运行和停机，不再需要用户逐步代为操作。凭据（SSH 私钥、GitHub 令牌、Vast 登录）只留在本机安全位置，不写入任何文件、提交、网页或消息。

## 1. 实例

> **2026-11-23 12:54 起换为新实例 62213873**（1 × RTX 5090，32 GB 显存，磁盘 16 GB，主机 180.189.55.38，直连 SSH 端口 41551，代理 `ssh9.vast.ai:34707`）。**只有 GPU0**，作业一律用 `CUDA_VISIBLE_DEVICES=0` 或调度程序传入的值。旧实例 62009981 已退租，下文涉及它的内容（GPU0 异常、只用 GPU1、shared-models）只作历史记录。Panfeng 公钥已在 13:03 加到新实例。

- 名称 Panfeng，实例 ID `62009981`，2 × RTX 5070 Ti（每卡 16 GB），镜像 `vastai/pytorch_cuda-13.0.3`，主机 `74.82.223.25`。
- **只用 GPU1**：GPU0 卡级异常（空载显示 SM 100%、无进程）。所有作业固定 `CUDA_VISIBLE_DEVICES=1`，双卡作业暂不可用。
- 磁盘 16 GB，仅约 2 GB 可用；`/workspace/shared-models` 占 14 GB（开机后先 `du -sh /workspace/shared-models/*` 看有无所需权重）。不要在实例上下载放不下的权重；需要清理缓存、扩容或新租实例时，停下来请用户决定。
- 停机时收存储费，开机按小时计费（约 $0.42/小时）。

## 2. 开机与停机（只用网页控制台）

按用户决定（2026-11-23 01:52），开停机只通过 Vast 网页控制台完成，不配置 API key，不使用 vastai 命令行。用浏览器打开 https://cloud.vast.ai/instances/ （用户已登录），切到「Panfeng」标签，找到实例 62009981：

- **开机**：点 ▶。状态先显示 Starting，等到按钮变成 Open（running）再连接。
- ~~停机保留~~ → 已改为：用完后点垃圾桶图标 **Destroy** 销毁实例（见顶部新规）。
- **核实**：刷新页面，确认按钮显示 Inactive。
- **已授权**：按顶部新规销毁和重新租用（同时最多 1 台、每天合计 ≤ $8）；仍禁止修改账户、充值或改付款方式。
- 若浏览器未登录 Vast，或开机失败（例如主机 GPU 被占用），停下并告诉用户，排表写明原因。

## 3. SSH 连接

端口每次开机都可能变化，先从控制台取当次地址：实例行的 `>_` 图标 → Terminal Connections → Direct SSH Connect。2026-11-23 实测：

```sh
ssh -i ~/.ssh/panfeng_ra3_ed25519 -o IdentitiesOnly=yes -p 42093 root@74.82.223.25   # 直连
ssh -i ~/.ssh/panfeng_ra3_ed25519 -o IdentitiesOnly=yes -p 31083 root@ssh4.vast.ai   # 代理备用
```

密钥指纹 `SHA256:tUr6ldxeArR1mXlQD5h4IFcqpYkp99Pe9jqybki7ViE`（与实例登记一致）。传文件用同样参数的 `rsync -e "ssh -i ~/.ssh/panfeng_ra3_ed25519 -o IdentitiesOnly=yes -p <端口>"` 或 `scp -P <端口>`。远端工作目录：`/workspace/<lie-detector|voc|llm-steering>/<run-id>/`。

## 4. 一次作业的完整流程（独占使用）

1. **登记**：在 `/Users/gavin0576/Documents/ChatGPT/New project/research-station` 运行 `python3 gpu_queue.py list` 看排表（网页 http://127.0.0.1:8187/gpu-queue ）。没有自己的行就 `python3 gpu_queue.py add --project <slug> --task "…" --run-id … --gpus 1 --eta … --inputs … --code-version … --prerequisites … --artifacts …`。只有用户在本项目对话里明确批准的作业才能跑，批准后 `update <行ID> --approved yes --note "用户批准：<时间与原话要点>"`。
2. **确认空闲**：排表里不能有别的项目「运行中」；同时有其他获准排队项时，按优先级降序、登记时间升序轮到自己才开工。
3. **开机 → SSH → 预检**：`nvidia-smi`（确认 GPU1 空闲、GPU0 异常与已知一致）、`df -h /`、`cat /workspace/.panfeng-lease`。租约文件存在且不是自己的，立即停手并报告。
4. **领租约**：`echo "<项目> <run-id> $(date -Is)" > /workspace/.panfeng-lease`，然后 `gpu_queue.py update <行ID> --status 运行中 --instance-id 62009981 --started-at <纽约时间>`。
5. **上传与校验**：只传本次所需的最小运行包和 SHA-256 清单，远端逐项核验；先小规模预检，再开正式任务，均带 `CUDA_VISIBLE_DEVICES=1`，日志写入运行目录（长任务用 `nohup … &` 或 `tmux`，防止 SSH 断开中断）。
6. **进度**：按真实完成计数 `gpu_queue.py update <行ID> --done N --total M`。SSH 断开只说明连不上，以控制台或日志为准。
7. **收尾**：下载结果、日志、参数、token 与耗时账单，本地核验哈希与数量；确认远端计算进程清空，`rm /workspace/.panfeng-lease`；**在控制台 Destroy 实例并核实已从列表消失，记账**；`gpu_queue.py update <行ID> --status 已完成 --ended-at … --results "<本地结果路径>"`（失败或中止用「已撤回」并写 `--reason`）。下一个获准项目可以接着开工。
8. 更新本项目 HANDOFF、实验日志，模型更新同步 MODEL_UPDATES。

## 5. 遇到问题

- 开机失败、GPU1 也出现异常、磁盘不够、租约冲突、费用异常：保持未开工或停机，排表写明原因，告诉用户。
- 不要绕开以上规则，不要在实例上存放凭据，不要把私有数据传到实例以外的地方。
