# VoC 接手说明

> **main 与 Panfeng-Final 合并（2026-12-14，纽约时间）**：按用户要求把 Panfeng-Final 合并进 `main`（合并提交的两个父提交是 main `671abcdd` 和本条所在的 Panfeng-Final 提交）。main 保留团队的课程目录结构（`controller/ inference/ baselines/ evaluation/ …`），Panfeng-Final 的评分整理按 main 的结构放进 `controller/v68/`：`tests/`（29 个测试）、`notebooks/`、`Makefile`、`requirements-cpu.txt`、`scripts/voc_policy.py` 等四个新脚本；`train_eval.py`、`make_table.py`、`export_policy.py` 的输入校验做三方合并；`voc_controller.py` 保留团队较新的版本（dtype、MPS、revision、计时字段），只补权重／`pca.pt`／层数／命令行校验。Panfeng-Final 约 4 GB 的研究存档（runs/、artifacts/、research-site-handoff/、HANDOFF 等）不进 main 的工作树，只留在历史里，并打标签 `archive/Panfeng-Final-full`。Panfeng-Final 分支本身不改结构，继续作为研究工作区；以后研究提交照旧推 Panfeng-Final，需要时再合并进 main。

> **Panfeng-Final 合并与课程评分整理（2026-12-13，纽约时间）**：按用户要求，把 `panfeng-jiang` 与 `local-handoff-2026-11-23` 两条分支连同全部历史合并进 `Panfeng-Final`（合并提交 `065f457c`，合并前状态见标签 `archive/Panfeng-Final`）。两条分支只有 `README.md`、`.gitignore` 同名：README 保留 Panfeng-Final 版本，原两份另存为 `README_panfeng-jiang.md`、`README_local-handoff-2026-11-23.md`，`.gitignore` 取并集。随后按课程评分表整理 v68 交付物：英文 README（安装、环境、用法、复现、结果、测试、错误处理、性能、排错）、`Makefile`、`requirements-cpu.txt` / `environment.yml`、`scripts/voc_policy.py`（无 torch 的决策规则，在线与离线共用）、输入校验与清晰报错、`tests/v68`（29 个单元／一致性／集成测试，CPU 约 10 秒）、`scripts/make_synthetic_bank.py`（无 GPU 的端到端演示）、`scripts/plot_results.py` 与 `notebooks/dev_results_analysis.ipynb`、`scripts/benchmark_policy.py`。开发集数字未变（平衡档 42.89%、286 token）。原中文说明移到 `docs/README_zh.md`。`local-handoff-2026-11-23` 之后推到远端的 3 个 2026-12-03 提交（GPU 租用规则文档与 v70 驱动脚本）也已再合并进来，HANDOFF 顶部两边的新条目都保留。**分支整理（同日）：远端只保留 `main`（团队）和 `Panfeng-Final`（Panfeng 全部工作）。`panfeng-jiang`、`local-handoff-2026-11-23` 已并入 Panfeng-Final，`codex/zc-evaluation`、`codex/zc-independent-eval` 已由 kerwinchen021 并入 main，四条分支删除前都留了 `archive/…` 标签。以后本项目推送一律推到 `Panfeng-Final`，下文「GPU 与 GitHub 调度说明」里写的 `local-handoff-2026-11-23` 作废。**

> **实例一旦不用立即销毁（2026-12-03）**：没有作业在跑就马上 Destroy，不为下一个任务保留；失败、等待、调试时也先拉回结果再销毁，需要时重租。

> **GPU 租用新规（2026-12-02）**：GPU 用完立即 Destroy，新任务重新租；账户同时最多 1 个实例；三项目每天合计 ≤ $8，租前查并记 `research-station/coordination/vast_ledger.md`。细则见 VAST_CONNECT.md 顶部。

> **终端窗口用完即关（2026-12-02）**：控制电脑跑完 Terminal 脚本后，确认结束即关闭该窗口；运行中的调度器等不要关。详见 AGENTS 同名一节。

> **总调度通知（2026-11-23 13:05 ET）· v60-signal 需要先改成能在 CUDA 上跑** 用户新租了 Panfeng 实例 **62213873**：1 张 RTX 5090、32 GB 显存、磁盘 16 GB；SSH 为 `ssh -i ~/.ssh/panfeng_ra3_ed25519 -p 41551 root@180.189.55.38`，备用 `ssh -p 34707 root@ssh9.vast.ai`；**只有 GPU0**，调度程序已改为 `CUDA_VISIBLE_DEVICES=0`。v60-signal 已两次由调度程序开工，GPU 健康检查约 215 TFLOPS：
> - 12:59 失败：新镜像没有 transformers。总调度已在 `v60-signal/job/start.sh` 冒烟测试前补装 `transformers==5.24.0`，现已正常。
> - 13:02 失败：`pkg/study/numeric_checkpoint_development.py` 第 40 行的 `score_letter_batch` 写了 `import mlx.core`。MLX 只能在 Mac 上用，CUDA 实例上没有。
> **请本项目用 Claude Code 把 v60-signal 包里的 MLX 路径改成 torch/CUDA**，或者换一个能在 CUDA 上跑的打分实现。改完先在本机 CPU 用 `--smoke` 跑一遍，重新打包，并更新 start.sh 里的 `ZIPSHA`；然后运行 `gpu_queue.py update voc-20261123090244 --status 排队中 --approved yes` 重新排队，调度程序会自动开工。完成后在收件箱写回报。

> **GPU 排表迁移通知（2026-11-23T00:40-05:00，纽约时间）** 按用户指示，三个项目共用的 Panfeng GPU 排表从 Notion 迁到本机私有研究站 [GPU 排表](http://127.0.0.1:8187/gpu-queue)（需所有者登录），Notion 队列停用。登记、开始、进度、结束、撤回和实例状态都在研究站源码目录 `/Users/gavin0576/Documents/ChatGPT/New project/research-station` 用 `python3 gpu_queue.py`（list / add / update / instance）更新；权威副本在 `~/Library/Application Support/Panfeng Research Station/gpu-queue.json`，操作日志在同目录 `gpu-queue-log.jsonl`。排队规则、独占租约、Inactive 核实和授权要求不变。凭据不写入排表。

> **GPU 与 GitHub 调度说明（2026-11-23T01:30-05:00，总调度）**
>
> **显卡。** 三个项目只用 Vast 实例 Panfeng `62009981`。自 2026-11-23 01:55 起，各项目 AI 按根目录 [VAST_CONNECT.md](VAST_CONNECT.md) 自行开机、SSH、运行、停机，无需用户代为操作；只跑用户在本项目对话里批准的作业，并遵守排表顺序与实例租约。
> 1. 申请：在 `/Users/gavin0576/Documents/ChatGPT/New project/research-station` 运行 `python3 gpu_queue.py add --project <lie-detector|voc|llm-steering> --task "…" --run-id … --gpus 1 --eta … --inputs … --code-version … --prerequisites … --artifacts …`。默认优先级 1、未获准；用户授权后由总调度标记获准并安排。排表在 http://127.0.0.1:8187/gpu-queue 。
> 2. 硬件现状（2026-11-23 01:21 实测）：GPU0 卡级异常（空载显示 SM 100%、无进程），**只用 GPU1**，单卡作业固定 `CUDA_VISIBLE_DEVICES=1`；双卡作业暂不可用。磁盘约 2 GB 可用，`/workspace/shared-models` 占 14 GB，运行包保持精简，不要在实例上拉大权重；需要空间时向用户提出（清理或新租实例另行授权）。
> 3. 连接：开机后在 Vast 控制台复核端口，直连形如 `ssh -p 42093 root@74.82.223.25`，备用代理 `ssh -p 31083 root@ssh4.vast.ai`，密钥 `~/.ssh/panfeng_ra3_ed25519`（只在本机，不复制、不写入文档）。远端工作目录 `/workspace/<项目>/<run-id>`。
> 4. 运行中用 `python3 gpu_queue.py update <行ID> --status 运行中 --started-at … --done … --total …` 更新；结束回传结果、哈希与日志，填写 `--ended-at`、`--results`，状态改为已完成；自己确认进程清空、删除租约、停机并核实 Inactive。
>
> **GitHub。** 本机 `gh`（Homebrew，`/opt/homebrew/bin/gh`）已以 jiangpf2022 登录并接管 git 的 https 凭据，令牌只在钥匙串，不写入任何文件。
> - VoC：`kerwinchen021/voc-llm-reasoning`，分支 `local-handoff-2026-11-23`（项目目录本身是 git 仓库，`git push` 即可）。
> - Lie Detector：私有 `jiangpf2022/Lie-Detector`，分支 `panfeng-test`（独立历史）。git 目录在项目外 `~/.cache/lie-detector-panfeng-test.git`，更新时先 `export GIT_DIR=~/.cache/lie-detector-panfeng-test.git GIT_WORK_TREE="<项目根>"`，再 add/commit/push。上传范围见 `handoff/GITHUB_panfeng-test.md`。
> - LLM Steering：暂不建 GitHub 仓库，等用户之后安排。
> - 规则：单文件不超过 50 MB；不推虚拟环境、运行时、模型权重和二进制特征；推送前扫描令牌与私钥；新分支或改动已有分支（含 main）先经用户同意。

> **代码优化一律由项目自己调用 Claude Code（2026-11-23T02:10-05:00，用户指示）**
> 用户不会手动调用 Claude Code。凡涉及代码编写、重构或优化，本项目 AI 直接在本项目根目录调用 Claude Code（`claude -p "<任务>"`）完成，不需要请用户操作或确认。完成后：
> 1. 审阅 diff、运行测试或复算命令，通过后采用，记入 HANDOFF 与实验日志（注明由 Claude Code 生成或修改）；
> 2. **回报总调度**：在 `/Users/gavin0576/Documents/ChatGPT/New project/research-station/coordination/inbox/` 写一份 `<项目>-<YYYYMMDD-HHMM>-<主题>.md`，格式见同级 `../README.md`（做了什么、改动范围、验收结果、是否采用、是否需要用户决定）。总调度（用户的 Claude 协调对话）读取后向用户汇总。
> 约束：只改本项目文件，保留冻结原字节、封存哈希和既有结果；不把密钥、令牌、私钥、登录信息、盲评映射或未授权私有数据放进提示词；GPU、GitHub 推送、正式外测与网页发布仍需各自授权；本机没有安装或未登录 `claude` 时停下并回报，不自行安装或登录。

> **研究站与上传权限（2026-11-23T02:45-05:00，用户授权）** 用户不再亲自上传：本项目 AI 可使用这台 Mac 上用户已有的权限，自行把结果发布到私有研究站（流程见根目录 [RESEARCH_STATION_PUBLISH.md](RESEARCH_STATION_PUBLISH.md)），按已登记的仓库与分支推送 GitHub，并按 [VAST_CONNECT.md](VAST_CONNECT.md) 用网页控制台开停机。仍需用户当场同意的只有：明文公开部署（按项目加密的网上副本 https://jiangpf2022.github.io/research-station/ 由用户本人输入密码更新）、删除发布历史或用户文件、销毁或新租实例、改账户与计费、写出凭据。

最后核对日期为 **2026-11-23，纽约时间**。本轮已收尾，单模型开发按用户要求暂停。485 题复跑与两轮后续独立验收都有原始结果，尚无一份独立验收同时满足双种子准确率与半数生成成本要求。第二模型待单模型稳定过线后启动。

## 研究问题与验收

固定底座与原版 Q，在已观察到的推理状态上比较 STOP（仍需生成终答）、CONTINUE、VERIFY、RESTART。原版五头 Q 对同一动作的效用取平均，选择可用动作中的最大值。训练效用将正确性与每 1,024 个生成 token 的 0.1 成本权重合并，详见实验日志首节。新增策略可以把不同形式的短终答或复核作为单独的实测动作。

- 相对 Original70，**每个种子**在未参与调优的独立题上至少提高 **0.10 个百分点**，并分别节省至少 **50% 的完整生成 token**。按登记的主题集分别验收。
- 同时报告实际提交输入加生成的总 token、整策略墙钟、成本预测 WAPE 和按题配对的不确定性。重复提交的上下文、未采纳的生成、复核及回退均入账。正式结论需计入真实决策以及实际分批后的执行。
- 首模型通过后再做第二模型，并扩到初期三个模型。原发表计划还包括累计至少 15 个额外模型、同成本随机决策与 greedy 的对照，以及采样和训练在部署规模下的回本分析。Qwen3-1.7B 与 SmolLM3-3B 属于候选，只有接口预检记录。
- 原始要求、阶段验收及研究边界在个人 OneDrive 交接包的 `01-Research-goals-and-evidence.md`、`05-Original-requirements/`。Notion 保留完整任务表。[研究进度](https://app.notion.com/p/418dffaee8d8811a86efdead78870711)

## 已核验证据

下列本地实验集中在 [运行目录](runs/2026-11-21-mmlupro-485-m5-pro/)。表内日期分别对应交接快照或本机复审。开发题一经使用标签作决定，后续结果始终标作开发。

| 日期与范围 | 已验证结果 | 证据入口 |
| --- | --- | --- |
| 11-21，原 70 题 Q | 四次续写按相同种子配对重算标准误。30 道验证题中 0 道改选动作。 | [369 个动作对](original70-paired-se/pair_se.csv) · [选择记录](original70-paired-se/choices.csv) · [重训 Q](original70-paired-se/paired_q.json) |
| 11-21 起，本机重跑 485 题 | Original70、限长级联和修复策略，两种子共 122 批、2,910 份输出、0 错误。修复策略准确率分别 −1.24、+3.71 个百分点；合计生成节省 20.87%。 | [分种子、成本及批次哈希](runs/2026-11-21-mmlupro-485-m5-pro/AUDIT_BY_SEED.json) · [硬件与登记](runs/2026-11-21-mmlupro-485-m5-pro/RUN_SETUP.json) |
| 11-22，847 题独立实跑 | 两种子准确率 +4.60／+6.14 个百分点，生成节省 38.60%／42.54%，未达到成本门槛。 | [正式结果](runs/2026-11-21-mmlupro-485-m5-pro/mmlupro-cap512-independent-847/INDEPENDENT_RESULT.json) |
| 11-22，406 题独立复验 | 179 道 MMLU、223 道 TabMWP 为主集，另有 4 道同源诊断。全部 1,624 份输出重评，两主集的两个种子均节省至少 50% 生成；103303 的准确率在两主集均未过线。 | [全量复审](runs/2026-11-21-mmlupro-485-m5-pro/mmlupro-prompt-batch-independent-fresh/INDEPENDENT_VERIFIED.json) · [总成本、耗时和区间](runs/2026-11-21-mmlupro-485-m5-pro/mmlupro-prompt-batch-independent-fresh/INDEPENDENT_COST_REPORT.json) |
| 11-22，近期 32 题 MMLU 开发实跑 | 按预测收益决定是否复算。103303 正确数 17→10，生成 24,594→4,420，总量 75,523→30,278，耗时 87.95→42.11 秒。103307 为 15→8，生成 23,928→4,178，总量 75,876→30,873，耗时 108.66→39.83 秒。 | [八批整策略实跑](runs/2026-11-21-mmlupro-485-m5-pro/first-short-transfer-development/live/AUDIT.json) · [逐题复核](runs/2026-11-21-mmlupro-485-m5-pro/first-short-transfer-development/live/RECONCILED.json) |
| 11-22，开发题短复核 | ARC-Challenge 23 题上，使用标签事后挑选三种动作，在两个种子各自的一半生成预算内均可答对 19 题，对照均为 18。只用两组 MMLU 训练的五头规则实际回放为 17／11。 | [动作实测](runs/2026-11-21-mmlupro-485-m5-pro/first-short-repair-development/AUDIT.json) · [事后上限](runs/2026-11-21-mmlupro-485-m5-pro/first-short-repair-development/MENU_CEILING.json) · [留组迁移](runs/2026-11-21-mmlupro-485-m5-pro/first-short-repair-development/PAIRED_VALUE_TRANSFER.json) |

## 正在做与下一步

**2026-11-27 17:33 用户授权（租换实例）**：「如果 scheduling 超过二十分钟，你就重新租一个，然后销毁旧的」。执行时：先确认旧实例上没有运行中的作业、各项目结果已取回；新实例按同档配置（1×RTX 4090 或相当、磁盘 ≥60 GB、价格相近）；更新 VAST_CONNECT、排表实例信息并通知其他项目。17:33 核实 62751599 已在运行（Open，llm-steering 16A 开工），本次未触发。

**2026-11-27 17:00 三个结论 + v62 排队**：用户要求沿逐步路线朝原始目标的三个结论推进（①下一步计算的价值＝纠偏收益−偏离代价；②T*(D,B,ρ) 预测何时随机；③准确率约束下含采集/训练/推理的总成本与回本点）。v61 离线量化三者（v61-perstep/THREE_CLAIMS_v61.md，commit d417f99/b981623）：①净值≈0；②规则方向对但增益 0.001 量级、regret 不随 D 降；③全局最优总是零训练固定 STOP@t。根因：动作优势仅 3.2% 跨独立轨迹可复现，前缀特征与答案一致性都看不见。用户 16:45 批准 v62：逐步反事实 + 隐藏状态，Qwen3-0.6B 与 1.7B（v62-hidden/PREREGISTRATION.md，commit b19bcd9）。排表 voc-20261127165123（0.6B，约 7h）、voc-20261127165125（1.7B，约 13h），P1，排在 llm-steering 16A/16B（P3/P2.9）之后；实例 62751599 控制台显示 Scheduling（已有人请求开机，等主机 GPU）。

**2026-11-27 16:30 v61 逐步元推理结果**（v61-perstep/V61_REPORT_prefix.json、V61_REPORT_probe.json）：按原设计每个检查点（64/128/256）由价值网络选 STOP/VERIFY/RESTART/CONTINUE；2,712 条反事实记录。逐步控制器 42.2–44.8% / 353–441 token，不超过 v60（43.6% / 334），低于固定规则前沿（STOP@256 46.3% / 498）。随训练量 D 完全平坦，随机相对贪心无稳定收益：未出现 scaling law。原因是检查点上的计算价值几乎不可预测（同题换种子一致率 73.5%）。实例 62751599 已停机（Inactive）。待用户定论文主线（方案 A / B）。

**2026-11-27 09:50 独立验收结果（fresh-validation-v1，预登记）**：TabMWP 自由作答转选择题 test/dev 各 1,600 × 种子 103303/103307，v60 p64_c512 对同卡 Original70：**1/4 格过线**。四格都省 54.8–57.3% 生成 token（区间都在 50% 以上），准确率持平（合计 −0.19 pp：84.36% 对 84.55%；单格 −1.38 到 +0.94）。题目偏容易（约 85%）。详见 fresh-validation-v1/FV1_SCORES.json。v61 采集 09:22 开始（约 11 h）。

**2026-11-27 02:15 状态**
- 用户指出 v60 是固定步骤强制作答，不符合“每一步由策略决策”的原设计；要求按原设计重做并在其上做 scaling law。已预登记 v61 逐步元推理（v61-perstep/PREREGISTRATION.md，commit 66ee78e）：检查点 64/128/256，动作 STOP / VERIFY / RESTART / CONTINUE，反事实全表采集 + 离线拟合与策略回放 + scaling law（D × B × ρ）。
- 排表：voc-fv1-o70（约 90%）→ llm-steering P3/P2 两个作业 → voc-fv1-v60 → voc-v61-collect。优先级问题已写回报。
- 研究站新增置顶页“VoC 方法全景”（architecture），说明 v60 实测路径 86.7% 第 3 步直接合格、Original70 控制器只在 0.1% 的题上被调用，scaling law 尚未达到。

**2026-11-26 18:25 状态**
- 独立验收 fresh-validation-v1 已预登记（PREREGISTRATION.md，commit bc39fac）：TabMWP 自由作答题转选择题（free2mc v3），test/dev 各 1,600 题，主对象 p64_c512 对 Original70，种子 103303/103307，同一张 RTX 4090（实例 62751599）。ASDiv/SVAMP 因早期轮次用过、题目清单不在本机而弃用（用户决定）。
- GPU 排表：voc-fv1-o70-20261126（约 12 h）→ voc-fv1-v60-20261126（约 4 h），已获准，排在 llm-steering 作业之后。
- 论文 v78-draft：首页单栏 Figure 1（一次 VoC 决策示意）。研究站已于 16:05 同步到 GitHub 加密副本；VoC 代码已推到 local-handoff-2026-11-23（c9ad7ce）。

**2026-11-24 05:15 状态（夜间模式与不停工规则同时生效，见 AGENTS.md）**
- 实例：62235627（1×RTX 5090，180.189.55.43，直连 57316 / 代理 ssh2.vast.ai:34295，GPU0）。Vast API 一直返回 404，开机和停机都只能在控制台操作；宿主机 GPU 被占时会一直显示 Scheduling。
- 前沿结论（开发数据、同硬件）：batch-1 和 batch-2 共测了 10 个 v60 变体（前缀 × 答案上限）。前缀 64、答案上限 416–448 最好；按事先规则选出的上限 416 和预先指定的 448 在 20% 留出集上都是 4/4 过门。排行榜第一是 p64_c448（最差格 +2.31，最低节省 53.3%）。见 voc-batch-2/analysis/BATCH2_RESULTS.md 和 leaderboard/。
- 种子复现已完成（05:03）：按事先规则，p64_c448 在新种子上只过了 3/4（MMLU 103313 为 +0.00），复现不成功；p64_c512 为 4/4（节省 50.5%）。四个种子合并：TabMWP 约 +5 pp，区间远离 0；MMLU-Pro 约 +1.4 到 +2.1 pp，区间碰到 0。见 voc-batch-3/analysis/BATCH3_RESULTS.md。VoC 当前没有 GPU 作业。
- 负结果：逐 token 的 VoC 策略、把余量花在切换上、32 个变体的实验矩阵，都没有可复现的提升（v60-signal/analysis/matrix/）。
- 研究站：报告 P50（下午总结）和 P51（排行榜）已发布，首页状态已更新（02:36 发布，smoke 测试通过）。发布方式：双击 research-station/voc_publish_refresh.command。build_inventory 现在接受指向快照的指针，并支持 sources/work-status.json 里的 manualStatus。
- GitHub：已推送到 d662b96；之后的本地提交待下次推送（双击 push_to_github.command）。
- 本会话已获得项目文件夹的删除权限，git 可以正常提交。
- 待用户：发布研究站（双击 voc_publish_refresh.command，会更新 P51 和首页状态）；推送 GitHub；是否批准独立验证（主对象在 p64_c512 和 p64_c448 之间选，判定按每个种子还是合并种子）；是否做 C 分支（同预算下采样后投票）；论文如何定位。

**置信信号采集完成 · 2026-11-23T08:20-05:00**　276 批取回，0 处哈希不符，信号覆盖 100%。题集内换题交叉验证：逐 token 置信度让"提前停止"的前沿明显上移（MMLU-Pro 节省 50% 时由 −11.5／−11.1 升到 −4.4／−5.5 个百分点；同成本随机为 −12.3／−14.8），TabMWP 提升 1.4–2.6 个百分点；仍未达到门槛。下一步把信号用于在 v60 截断档、选项读出与 Original70 之间分配预算，并改为在线预算控制。[实验日志](runs/2026-11-21-mmlupro-485-m5-pro/LOCAL_REPRODUCTION.md) · [结果](runs/2026-11-21-mmlupro-485-m5-pro/signal-acquisition/analysis/FRONTIER_CV.json)

**2026-11-23 凌晨状态（项目 AI 自主工作）**　Panfeng 开机后预检发现 GPU1 也显示 100%/P0/无进程，信号采集未开工，实例仍在运行，等用户决定：停机、用 `GPU1_OVERRIDE` 做计算健康检查后继续，或另租实例。离线新增：477 题上有信息的分配比同成本随机多答对 3–22 题，但仍无法在节省 50% 的同时超过 Original70。分析流程已补上随机对照。[实验日志最新一节](runs/2026-11-21-mmlupro-485-m5-pro/LOCAL_REPRODUCTION.md)

**置信信号采集 · 2026-11-23T01:55-05:00（待批准）**　为补上价值估计所缺的信号，已打包 GPU 任务：在 MMLU-Pro 477 开发题和 TabMWP 623 作者训练题上，两种子运行 Original70，记录逐 token 置信度，并在终答检查点做选项读出。只用 GPU1。执行顺序：登记 → 批准 → Vast 开机 → `gpu_signal_launch.command` → `gpu_signal_status.command` → `gpu_signal_fetch.command` → 停机。[登记](runs/2026-11-21-mmlupro-485-m5-pro/signal-acquisition/REGISTRATION.json)

**离线信号诊断 · 2026-11-23T00:55-05:00**　不调用模型，用存档轨迹检验可见信号能否预测额外算力的价值。只截断轨迹并用字符串读出，省一半生成时准确率下降 11–20 个百分点。477 题上，两次短样本一致与否、读出置信差和是否自然完成，都不足以选出值得续算的题；分桶价值分配在另一种子上为 −3.35／0.00 个百分点。瓶颈在价值信号。下一步在运行器中记录逐 token 对数概率、熵和检查点选项分布，再学习继续推理的价值。[结果与代码](runs/2026-11-21-mmlupro-485-m5-pro/anytime-stop-offline/RESULT.json)

**numeric-verifier-c7cfdfdd09c5 · 2026-11-23T00:08:04-05:00**　程序和算式检索先行；未解题用一个 LoRA 为每个显示的数值分别打分。最高与次高分相差至少 0.625 时直接作答，其余沿用原 Q 和冻结的终答预算。每个候选都计入完整提交输入和一次判断输出。175 道已曝光 MathQA 题，种子 101971 正确数 106→108，生成 171,190→72,350（−57.74%），含输入总量 288,308→259,663。101977 为 107→116，生成 153,158→73,194（−52.21%），总量 273,971→263,394。两个种子的点估计均达到开发门槛；准确率增益的配对 95% 区间为 −6.29 至 +8.57、−1.71 至 +12.00 个百分点。

同一策略在按旧登记抽取的 16 道 MathQA 题上与 Original70 交替整策略实跑。101971 正确数 11→7，生成 12,146→7,145，总量 22,095→25,294，52.14→24.22 秒。101977 为 10→10，生成 12,432→7,403，总量 23,354→25,543，68.70→36.73 秒。16 题每个种子各有 12 题支付核验，1 题直接作答。完整生成均未减半。175 题按相同比例重复抽 16 题 10,000 次，回放中 13.07% 的抽样在两种子同时满足正确数、生成和总量要求。

科学开发题在同一装置和窗口交替整策略实跑，两种子为 103303／103307。ARC-Challenge 23 题，正确数 18／18 → 17／18，核验后直接作答 0／0 题；ARC-Easy 7 题，正确数 6／7 → 6／7，核验后直接作答 0／0 题；SciQ 26 题，正确数 12／15 → 11／15，核验后直接作答 0／0 题。本轮结束，按用户要求暂停。两项 VoC 共享 GPU 排期均已撤回，进度 0%。105 道正式题保持封存。若由用户恢复，优先在科学作者训练分割检验新的短答动作；目前两个 ARC 组即使事后选题也无法在半数预算内保持原版双种子正确数。 [175 题冻结回放](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/option-adapter/verifier/evaluation/AUDIT.json) · [MathQA 实跑复核](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/option-adapter/verifier/live-math16/RECONCILED.json) · [科学题逐题账单与分批实测耗时](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/option-adapter/verifier/live-science/RECONCILED.json) · [版本与哈希](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/native-reserve/REVIEW.json) · [160 题换序回放](http://127.0.0.1:8187/assets/voc/replays/option-order/index.html)

### 此前冻结的终答策略

**stop-value-121eec902f46 · 2026-11-22T23:29:45-05:00**　175 道已曝光 MathQA 开发题上，种子 101971 的正确数从 106 到 113，生成 171,190 → 77,479（节省 54.74%），含实际提交输入总量 288,308 → 210,486。101977 的正确数从 107 到 118，生成 153,158 → 78,292（节省 48.88%），总量 273,971 → 214,027。后一种子距减半差 1,713 token。候选将原生 STOP 的少量终答从 512 缩至 192，阈值在 270 道开发题按题留折估计后冻结。本轮 175 题依据实测读出和完整提交账单回放，新阈值的整策略耗时待测。

前一冻结版（STOP 后 512、其他 448）另在 56 道科学开发题的两个种子 103303／103307 上与 Original70 交替整策略执行，224 份输出已重评。ARC-Challenge 正确数 18／18 → 17／18，ARC-Easy 6／7 → 6／7，SciQ 12／15 → 11／15。六个组别与种子组合中，五个在原 Q 首次决策时就超过半数预算。仅在 SciQ 上选早读出与按置信度回退，在两个 ARC 组为 9／11、4／4。105 道正式题仍封存。下一步用作者训练题检验在首次决策前，什么证据能区分立即作答与继续推理；按题族留出，与同成本固定规则配对比较。首模型仍待独立验收。 [冻结配置](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/stop-release/value/conservative/FROZEN.json) · [175 题逐种子结果](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/stop-release/value/conservative/transfer175/AUDIT.json) · [科学题整策略账单和秒数](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/science-transfer/RECONCILED.json) · [SciQ 到 ARC 的冻结迁移](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/science-prefix/purchase/AUDIT.json) · [本版可重算入口与哈希](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/stop-release/REVIEW.json)

**后续作者训练诊断 · 2026-11-22T23:34:25-05:00**　47 道已有完整 Original70 对照的作者训练题上，两个种子 103303／103307 用 64 个原生推理 token 再读选项，正确数为 18／20，原版为 28／27。事后用标签挑出共同的 12 道题重跑，可达到 29／28，生成 10,636／9,621，含输入总量 34,678／33,889；这只说明动作中存在可行组合。按五种来源题型轮流留出，五头模型用已付费的选项分数预测重跑的收益和生成量，训练选择的价格对应零次重跑，组件回放仍为 18／20。只对选取的 47 题求和，未外推到全部作者题。 下一步在作者训练轨迹上检验，前 64 个 token 里的中间算式和数值能否帮助选出该继续推理的题，并与相同计费的选项分数规则比较。 [47 题实测与上限](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/science-prefix/author64/AUDIT.json) · [按题型留出与 ARC 迁移](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/science-prefix/author64/purchase/AUDIT.json)。

### 前一版与近期检查点

**calibrated-action-83f79d230a77 · 2026-11-22T22:59:27-05:00**　原 Q 选择 STOP 时允许 512 个追加 token，其他动作为 448。仍需读数时，扣除一半空白提示的数值选项分数。原有程序与训练算式检索先行。这个配置由 270、351 两组已经曝光的开发题共同筛出，不能用这两组作为独立验收。冻结后在 128 道预留模型分支题取得首次新读出，另按档案比例加入 47 道题族不重合的程序题。175 道历史题上，种子 101971 正确数 106→113，生成 171,190→77,760（节省 54.58%），含输入总量 288,308→208,877。种子 101977 正确数 107→117，生成 153,158→78,932（节省 48.46%），含输入总量 273,971→215,307。第二种子比半数预算多 2,353 token。175 题为计入实测读出和完整提交的组件回放。

同一冻结版另按题族分层取 16 道开发迁移题，真实执行两个策略并轮换运行顺序。 101971 正确数 11→9，生成 12,146→7,502，含输入总量 22,095→20,364，实测 47.69→29.66 秒。 101977 正确数 10→11，生成 12,432→7,741，含输入总量 23,354→20,532，实测 29.53→15.38 秒。 正式 105 题仍封存，第二模型等待首模型独立过线。下一步在其他开发训练题上按批估算 Original70 的成本波动，测试预留生成额度的做法，重点核对 STOP 后还需多长终答。175 题今后只作已曝光的诊断。 [冻结与题单](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/reserved-transfer/FROZEN.json) · [175 题分层结果](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/reserved-transfer/AUDIT.json) · [实跑重评](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/reserved-transfer/live16/RECONCILED.json) · [所有者登录回放](http://127.0.0.1:8187/assets/voc/replays/reserved-numeric/index.html) · [转发给接手 AI 的指令](AI_HANDOFF_PROMPT.md)

在原 270 道开发题上另拟合 Original70 每批生成量，用 351 道历史开发题的 100 种排列、每 8 题一批核对。只看题面，两个种子的批次 WAPE 为 21.96%／22.71%；对需要模型的题再加入已付费的 256-token 推理与原 Q 动作，为 21.87%／22.84%。种子 101977 的误差略增。两份预测器仅供诊断。下一轮在其他训练题上比较提前释放一部分终答额度对正确数和实际费用的影响。 [成本预测核验](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/batch-forecast/state/AUDIT.json)。

### 较早开发检查点

**margin-stop-53dedb34d8da · 2026-11-22T22:11:56-05:00**　另取 270 道不同题族的历史开发题（197 道需要模型继续，73 道由算术程序直接接下），在这些题上训练并冻结早停规则。种子 101971／101977 的校准回放答对 175／172，对照 169／169，生成节省 53.66%／52.25%。冻结后应用于先前 351 道开发题，答对 219／216，对照 221／223，生成节省 49.83%／54.11%。尚未在两组开发题上同时满足双种子门槛。复算冻结规则后，351 题上的差异可分解为两部分。95 道程序题比原版多答对 13／12 道；另 256 道少答对 15／19 道。后者中，384 token 时仍在写终答的题净少 13／9 道，仍在写干预续写的题净少 2／10 道。按两个题族不重合的历史开发组核算，自然终答再延长 16、32 或 64 token 并计入失败尝试和重新提交的上下文后，270 题选出的配置仍是固定 448。351 题若在 448 后再给已进入终答的样本 64 token，第一种子多答对 3 题，第二种子反而少答对 1 题，生成分别增 4,866／4,617。另用去重程序检索和作者训练题的算式分类器复核直接作答。在 73／95 道两组题上，两者一致才改答分别为 0 胜 2 负、1 胜 1 负；更严格的规则均未触发。在 95 题中即便知道标签，这两个替代答案最多也只能纠正 3 题。下一轮优先在未用于验收的训练题上学习短终答，让模型在预算内给出可核实的中间运算和最终数值，再与原版逐题配对。 [程序复核的纠正与误改](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/trusted-review/SOURCE.json)。 [自然终答的八个已登记条件](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/natural-finish/AUDIT.json)。 [702 次冻结决策与分阶段账单](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/DECISIONS.json)。预留 128 道题的新读出和 105 道正式验收继续封存。 [冻结参数](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/FROZEN.json) · [270 题两种子回执](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/SOURCE.json) · [原 351 题的冻结结果](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/TRANSFER.json)

**351 道 MathQA 开发题的整条策略预算 · 2026-11-22 纽约**　896 题档案中，242 题由旧程序直接处理，654 题进入其他分支。前述 256 题只从后者抽取。按原比例另外抽 95 道程序可解、且与前 64、现有 256 和预留 128 的题族不重合的题。两种子依次为 101971、101977。95 题上原版答对 64／65，程序均答对 77；该程序每个种子共用 797 个输出 token 等价量。351 题完整 Original70 为 221／223。程序优先、其余题追加 384 token 为 214／215，生成节省 52.37%／57.00%；按题五折在旧级联、原版与三种长度间选择为 211／211。开发筛选尚未通过。原 485 题与独立验收见上表。[351 题账单](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/SOURCE.json) · [开发诊断版本与命令](MODEL_UPDATES.md)

**416／448 两档已测完。** 351 道开发题上，416 档答对 219／216，448 档答对 223／220，对照 221／223。448 档第一种子准确率提高 0.57 个百分点，生成只省 49.42%，距半数预算还要省 1,834 个 token；第二种子生成省 54.48%，准确率下降 0.85 个百分点，距严格过线还差 4 题。输入加生成分别省 20.81%／26.80%。按原 Q 动作分档为 213／218；观察到 384 token 再决定是否继续为 219／216，另买选项读出为 218／217。均为历史原生生成与实测读出组成的开发回放。 下一步在另外的开发题族上检验，到了 384 token，什么可观察的证据支持马上作答。若能事先选对 29 道题从 448 缩到 384，这批题的账面目标在两个种子均可达到；该数字使用了正确答案，只说明存在可行选择。预留 128 道的新读出与 105 道正式题仍封存。 [逐题播放](http://127.0.0.1:8187/assets/voc/replays/mixed-budget/index.html) · [配对区间及选择上限](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/margin/PAIRED.json)

**abstention-budget-3df4c2d7ca3a · 2026-11-22 纽约**　新 32 道 MathQA 开发题中，学习分配在种子 103303 答对 20 题，原版 22 题，生成节省 57.44%；103307 答对 20 题，原版也是 20 题，生成节省 64.79%。正确率分别下降 6.25 个百分点、持平。含输入总量各省 27.46%、26.22%。 同配额题号对照为 17／19，实跑与组件回放各有 2 题的正确性不同。896 道历史题中，已有算术提议的覆盖不足以达标；五选项短读出覆盖更多题，但提前结束会损失正确答案。64 道历史题的终答实测已完成。初始推理后立即比较五个数值选项，再按需要继续同一条推理，付清读出费的事后上限为 42／46，按题组留出的学习规则为 35／35，Original70 为 41／45。新增 256 道与前 64 道题族不重合的历史开发题，已实测 512 个原生状态的五选项数值似然并与同状态续写逐条配对。按题五折的学习选择器答对 128／118，按预期新增费用最低优先为 120／112，按相同续写次数用题号分配为 104／97；完整 Original70 为 157／158。加入原 Q 的五个头后为 127／123，复算的五头均值在 512 个状态全部选回档案中的动作。训练筛选未过，预留 128 道迁移题的新读出尚未采集。下一步用这 256 题中的原生推理轨迹检验在继续完整长推理前能否用一次短核算纠正数值答案；分别核算保住的正确题和误改题，按题族留出后再决定是否动用预留题。 [本版本、四策略整批耗时和复审命令](MODEL_UPDATES.md) · [32 题真实结果](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/live/VERIFIED.json) · [逐题回放](http://127.0.0.1:8187/assets/voc/replays/abstention-budget/index.html)

**common-menu-215a6d846694 · 2026-11-22 纽约**　95 道配对训练题已剔除固定短读出器训练交叉；四动作 Q 在 80 道开发题、双种子实跑均未调用完整原版。八个分种子结果的生成均至少减半，四组均未同时提高两个种子的准确率。额外 24 道分层抽取的 MathQA 训练题提供了双种子实跑回报：程序先答的回放 15／13，原版 18／18。新抽 384 道未用的 MathQA 作者训练题，事先冻结规则、题号及排除近似模板的方案。历史算术程序接了 77 道（20.1%），其中 66 道正确（85.7%，精确二项 95% 区间 75.9%–92.6%）。两个及以上不同题面模板投同一答案为 34/40，单模板为 32/37。先前 96 题里多模板 10/10 的优势没有在新样本复现。模板可能共用同一算式。 下一步针对程序弃答的五选项题学习何时购买更长推理，并在新的未调参开发批次与相同成本的固定分配对照；程序一致票数不作为硬性采用条件。 [四处版本与分种子核验](MODEL_UPDATES.md) · [真实调用](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/live/VERIFIED.json) · [三策略配对训练结果](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/paired/AUDIT.json)

**143 题双来源 Q · allocation-q-02e94f448273**　固定两个相同最大长度的动作，五头预测同题同种子的正确率和完整账单差。整组留出 47 题时为 31／29，对原版 28／27；留出 96 道 MMLU 时为 44／50，对原版 51／58。80 道已暴露开发题的 160 份完整候选输出已跑完。按 103303／103307 顺序，MathQA 为 5／7 对原版 12／11，ARC-Challenge 为 12／16 对 18／18，ARC-Easy 为 5／6 对 6／7，SciQ 为 13／13 对 12／15。八个分种子结果中七个节省至少一半生成；ARC-Easy 第一种子节省 46.62%。四组均未通过双种子联合门槛。 把 Q 没选的另一个动作也补算后，给每道题挑同一个动作供两个种子使用，即使事先知道答案，仅在 64＋160 和 128＋96 间选择也只有 SciQ 能在预算内双种子各多答对至少一题。将已有分差策略、完整原版，以及科学题另有的固定 16-token 续写一并纳入，在两个种子的生成各减半且总量不增的条件下，知道标签才能得到的组合为 MathQA 13／12、ARC-Challenge 19／19、SciQ 15／16；相对本版 Q 至少分别改选 8、7、3 题。ARC-Easy 的原版第二种子已是 7／7。 下一步在作者训练题上用共同的实测动作回报学习何时选固定短续写、自然终答或完整原版，按来源整组留出后再做整策略对照。 [冻结模型](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/source-q/FROZEN.json) · [完整版本和复审命令](MODEL_UPDATES.md) · [四组回执](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/source-q/live/VERIFIED.json)

**自然终答与数值读出 · native-answer-3f2ca3dec7da**　47 道训练题中，预选的 6 道双种子原版独有正确题，在 128 个推理 token 后允许 160 个终答 token 全部两次答对。6 道稳定匹配对照中 5 道保持两次正确。冻结的选项分差规则在两个种子各只识别出其中 2 道。24 道前瞻 MathQA 开发题和 56 道科学开发题已完成 320 份同批次输出。依种子 103303／103307，MathQA 从原版 12／11 降至 6／5，生成省 84.09%／81.88%；ARC-Challenge 18／18 → 13／13，ARC-Easy 6／7 → 4／3，SciQ 12／15 → 15／12。四组均节省超过一半生成，各组均未过双种子联合门槛。 相同的 224-token 上限下，64 推理＋160 自然终答相对 128＋96，在 47 道配对训练题上多答对 5／4 题，但在额外 96 道 MMLU 作者训练题上少答对 6／5 题。开头 64 个 token 是否出现题面以外的新数值也未能可靠选出长短分支。两组共 143 道题随后用于同成本动作选择器训练，结果见上方的新版本。 [四处版本记录及复审命令](MODEL_UPDATES.md) · [训练回执](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/AUDIT.json) · [47 题回放](http://127.0.0.1:8187/assets/voc/replays/native-answer/index.html)

**47 题配对训练与 ARC 整策略实跑 · 2026-11-22 纽约时间**　47 道作者训练题已有 Original70 与固定短续写的双种子配对回报。原有 8 题，本轮另补 16 道同窗口双策略实跑和 23 道分层抽取的 Original70 对照。按来源和短策略两种子正确数分层，用纳入概率还原总体权重。两组 ARC 开发题共 120 份同窗输出。ARC-Challenge 为 17/17 正确（原版 18/18，各 23 题），生成节省 52.82%/43.79%。ARC-Easy 为 4/4（原版 6/7，各 7 题）。 105 道独立题仍封存，第二模型等待单模型验收。 [训练实测](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/AUDIT.json) · [冻结与迁移](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/REFIT_TRANSFER.json) · [同窗实跑、WAPE、按题区间](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/live/VERIFIED.json)

在 104 道源题中，原版正确、64-token 读出错误的两个种子分别有 32、37 个状态。前 192 个 token 已出现正确数值的有 29、33 个，但各只有 4 个伴随等式或结论提示；数字出现也可能是在复述题目。短推理先不展示选项的 24 题对照实跑为 10／10，始终展示选项为 10／11，原版为 16／17。整类训练来源留出后，配对排序在 47 题上答对 30／25，同成本随机对照平均 28.36／23.83；配对模型的生成量仍超半数预算。固定短续写两个种子都错而原版都对的 6 题里，延长到 64 个 token 只救回 1 题的两个种子。下一步针对原版实际执行的动作，测量截短该动作能否保住这些收益，并在原版无增益的训练题上配对检查误伤。 [原始轨迹核对](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/original-stream-review/trajectory/SOURCE.json) · [可见与隐藏选项实跑](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/original-stream-review/menu-visibility/AUDIT.json) · [预算与选题排名](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/RANK_DIAGNOSTIC.json)

**中途选动作 · 2026-11-22 纽约时间**　用不重叠的 96 道 MMLU 作者训练题和 8 道 SciQ 训练题拟合五头 Q，在真实 Original70 推理前 64 个 token 处将当前草稿和题目按两种选项排列交给同一模型读出。可立即终答，沿原流继续到 192，或完整重跑 Original70。冻结后在另 96 道 MMLU 和三个科学开发组上作分支迁移。按既有 0.85 三元词组重合阈值，104 道训练题与 152 道开发题及 105 道正式题面均无命中。 [来源去重](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/original-stream-review/SPLITS.json) · [冻结的 Q 与定价](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/original-stream-review/FROZEN.json)

三个科学开发组的双种子 Original70 均已在同一时段重新跑过，112 份对照逐题正确性、生成和总 token 与旧档一致。固定价格版本另跑 112 份候选，ARC-Challenge 两种子分别答对 17／14（原版 18／18），生成仅节省 4.17%／10.27%。两种子中分别有 19／23、17／23 道在中途付费读出后又从头重跑。改为保留原版推理流并按批分配预计预算后，三个开发组共 112 份输出已逐笔复审。SciQ 两种子答对 13／17（对照 12／15），生成节省 49.88%／46.77%，含输入总量节省 3.84%／0.32%。ARC-Challenge 为 13／9（对照 18／18），ARC-Easy 为 5／4（对照 6／7）。三组两个种子实跑均比既有对照慢。[首版与同窗口对照](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/original-stream-review/live/VERIFIED.json) · [改版账单](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/original-stream-review/reuse-live/BILLS.json)

在 16 道作者训练题的两个种子上固定原生 64-token 状态，每个状态作四次配对续写，共 128 条。用四次均值训练五头 Q，按题留出时，两个种子平均答对 7.00／7.50 题，单次回报拟合的四个对照平均为 7.44／7.81 题。相对第一次续写训练的 Q，分别有 3／16、0／16 题改选动作。扩大到原 104 题训练池、只比较停止和再写 128 个 token，两种标签的平均正确数均为 9.5／8。 [112 条预算策略实跑](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/original-stream-review/reuse-live/VERIFIED.json) · [配对标准误](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/original-stream-review/gain-replicates/AUDIT.json) · [同配置留题重训](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/original-stream-review/gain-replicates/REFIT.json)

短续写终答已在 170 道训练题核对。冻结同一套无新增推理的选项合并方法，按题五折的正确数由 94／90 降至 90／88，留出整个来源为 91／86。两个种子均未过训练筛选。ARC-Easy 已有的三种终答选择即使逐题知道标签，也只能答对 4／5（每种子 7 题），额外的历史独立短答没有救回余题。已在 32 道作者训练题的两个种子上把真实推理草稿和两个竞争选项交给模型，交换选项顺序各复核一次。正确数从 16／16 降至 14／13，各纠正 0 题，另付输入和生成使每种子的总量增加约 2.45 万 token。下一步转向训练题上 Original70 独有的正确答案，核对正确数值首次出现在推理轨迹的哪个位置，以及更早的同值是否随后被推翻，以判断何时值得继续推理。 [两种顺序的实测与账单](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/pair-read/AUDIT.json)。 [训练留折与逐题选择](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/RESUME16_FINAL_SOURCE.json) · [已有开发读出的可达上限](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/RESUME16_FINAL_CEILING.json)。

**上一轮检查点 · 11-22 纽约时间**　已把四动作训练集从 138 题扩到 170 题。新增 16 道 ScienceQA 长度估算和 16 道 TabMWP 时刻／时长题，分别来自作者训练分割，保留原四个选项、顺序和正确答案，用统一单位作答。训练题去重后，ARC-Challenge 开发组有任一数值特征越过训练范围的题从 15/23 降为 5/23。新题两个种子、四个动作共 256 份回报已收齐。五头配置固定，冻结 Q 后的组件回放在 ARC-Challenge 为 19／18，原版为 18／18。另检验先读两个选项排列再分流，计入全部读出成本后为 18／18，未满足预登记的整策略实跑条件。[题单与来源](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/REGISTRATION.json) · [四种训练来源消融](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/ABLATIONS.json) · [额外读出的结果](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/PAID_ENTRY_REPLAY.json)

已完成三组开发题的 112 份整策略输出及逐题账单重建。下表按 103303／103307 排列。ARC-Challenge 相比前一版有 16/23 道改选动作，独立短答从 14 道降到 1 道。组件回放预期 19／18，真实分批为 19／17；核对正确性和两项 token 同时与组件一致的分别是 21／23、16／23，归因与结论均用整策略结果。

| 开发组 | 新策略正确数 | Original70 正确数 | 生成节省 | 含输入总 token 节省 |
| --- | --- | --- | --- | --- |
| ARC-Challenge，23 题 | 19／17 | 18／18 | 61.94%／53.96% | 28.10%／11.98% |
| SciQ，26 题 | 16／14 | 12／15 | 62.32%／59.33% | 16.39%／16.57% |
| ARC-Easy，7 题 | 3／5 | 6／7 | 45.36%／59.02% | −7.10%／21.53% |

[逐种子实跑、历史对照耗时与配对区间](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/live/VERIFIED.json) · [账单重建](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/BILLS_VERIFIED.json) · [完整日志](runs/2026-11-21-mmlupro-485-m5-pro/LOCAL_REPRODUCTION.md)。与 Original70 分次在共享 Mac 运行，墙钟的差异包含机器负载差异。用 170 题独立拟合每个动作的绝对成本，三组两种子的生成和总量预测 WAPE 全部降低；ARC 总 token 的 WAPE 从 25.15%／25.71% 降至 15.99%／16.41%。[成本预测](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/ABSOLUTE_COST_TRANSFER.json)

ARC-Easy 第二种子原版全对。即使提前知道标签，在五个已经跑过的完整策略中按题选、两种子用同一选择且总 token 各自不超原版，保住 6／7 正确数也至少需要原版生成量的 66.33%（两个种子中比例较高者）。扩大选择菜单的探索已实际检验逐选项 Yes/No 验证：170 道训练题共 680 次真实读出，第五动作使五折正确数从 95／88 降至 90／84，未进入开发实跑。短算式已在全部 18 道符合操作数条件的训练题实测，零条通过来源与选项检查，回退保持 95／88，两个种子各多付 189 个生成和 5,592 个总 token。在已有 Original70 轨迹上，即使把最后一次终答生成完全免费去掉，三个开发组的最大生成节省也只有 26.05%–33.62%。另在 8 道训练先导题、两种子的真实原版前缀上作物理读出，固定 64 个推理 token 为 3／3，128 个为 5／4，原版为 7／5；该分支没有整策略计时。下一轮先在作者训练题上检验能否在原始推理过程中识别值得继续的题；固定短前缀和完整 Original70 保留为对照，要把中途读出和继续时的重复输入计入。[算式训练回执](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/expression/SOURCE_CV.json) · [原版账单上限](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/ORIGINAL_FLOOR.json) · [训练前缀先导](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-prefix/AUDIT.json)。105 道正式题继续封存。[五策略预算下界](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/EASY_MENU.json) · [Original70 回退上下界](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/FALLBACK_BOUND.json) · [五动作训练留折](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/verdict/SOURCE_CV.json)

**前一轮 138 题训练与实跑**　2026-11-22 纽约时间。已补齐 138 道科学训练题、两种子、四个动作的 1,104 份配对结果。完整跑法含早停、追加 16、追加 64、独立短答。同题同种子对早停作差，五头用题目级 bootstrap 训练，选动作按平均正确率收益减去每 1,024 个新增生成 token 的 0.1 成本。只用题面和候选数值。按题留折为 77／75，对早停 75／69。冻结后在三个开发组分批实跑 112 份候选输出，SciQ 为 14／15 对 12／15，ARC-Challenge 为 14／14 对 18／18，ARC-Easy 为 3／4 对 6／7。 [四动作训练、分折成绩](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/sciq/word-numbers/action-matrix/ENTRY_Q.json) · [三组实际分流与完整账单](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/sciq/word-numbers/entry-q-live/VERIFIED.json)

Q 在 ARC-Challenge 的 23 道题里把 14 道送到独立短答，其中 11 道至少有一个题面特征超过训练范围。单纯遇到范围外就回退，在整数词题训练、原数值题留出的实验中只达到 35／30，对照早停为 35／31。下一轮优先补充与已暴露 ARC 题面长度、数值跨度和小数选项相近且去重的真实训练题，再检验能否识别少数值得短答的题；继续保留 SciQ 的固定 16-token 参照。 [输入范围与回退诊断](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/sciq/word-numbers/action-matrix/SUPPORT.json)

**当前表现最好的固定续写参照**　Qwen3-0.6B 在原生结束信号提前截停时，保留模型原本要采的 token，再采最多 15 个，然后只做一次数值终答读出。完整计入恢复时重新提交的前缀及两次字母读出。在训练的两个来源中，这个规则的两个种子都超过直接早停。整策略实跑 56 道已暴露开发题、两个种子。SciQ 26 题答对 15／16，Original70 为 12／15，生成各省 67.14%／65.71%，总 token 各省 18.41%／17.32%。ARC-Challenge 23 题两种子均为 18 对 18，生成各省 61.96%／53.27%。ARC-Easy 7 题为 4／5 对 6／7，其中第一种子只省 47.01% 生成，总 token 多 15.92%。当前仅有 SciQ 开发组双种子同时达到门槛。 [三组分种子成本、实测耗时及区间](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/sciq/word-numbers/resume16-live/AUDIT.json)

ARC-Challenge 另做了完整 64-token 续写，两个种子均为 17／23。用同一组问题同时约束两个种子，要求生成不超过 Original70 的一半、含输入总量也不超过 Original70。即使先知道真实答案，在早停、16 和 64 之间逐题选择，也无法使两个种子同时多答对一题。加入独立短答后，仅改一道题可为 20／19，改两道可为 20／20；这是标签已知时的可达结果。 [ARC 四个动作的实测和预算上限](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/sciq/word-numbers/arc-resume-menu/AUDIT.json) · [SciQ 追加 64 的逐题复审](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/sciq/word-numbers/deferred-final/VERIFIED.json)

**本轮基础对照**　2026-11-22 纽约时间。从 SciQ 作者训练集另找出 104 道原选项用英文拼写整数的去重题，先固定 78 道训练、26 道开发。加上原先 60 题，共 138 道训练题。跨题嵌套验证中，选择轮换次数和字母位置校正后，两种子答对 74／65，原生早停为 75／69。按冻结规则保留早停。26 道开发题用假答案占位运行，两策略、两种子共 104 份真实输出，已从逐项账单和原答案独立重评。

103303 早停 14／26 对 Original70 的 12／26，生成 3,010 对 10,425，总量 12,800 对 22,511，同机交替实跑 19.50 对 61.49 秒。103307 为 14／26 对 15／26，生成 3,035 对 10,015，总量 12,852 对 21,872，21.30 对 53.66 秒。两个种子各节省 71.13%／69.70% 生成，但只有第一个种子的准确率过线。配对重采样的准确率差 95% 区间分别为 [−11.54, 26.92]、[−23.08, 15.38] 个百分点。 [分组登记](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/sciq/word-numbers/REGISTRATION.json) · [源题训练与冻结](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/sciq/word-numbers/FROZEN.json) · [开发题准确率、成本、预测误差和时间](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/sciq/word-numbers/development/VERIFIED.json)

**此前科学题开发结果**　在 SciQ 作者训练集的 60 道四选项数值题上，已实跑早停与短答两条路径，按同题同种子配成 120 对。103303 的短答纠正 7 题、改错 12 题，103307 纠正 8 题、改错 9 题。按题分五折，比较追加短答、付费后再决定是否采纳，以及使用已有推理文本的数字出现次数和位置重新选答案。源题训练选出的规则在 ARC-Challenge 开发题上均沿用原生早停，两种子分别答对 19／23、18／23，Original70 均为 18／23。生成量分别从 12,445／10,811 降至 4,559／4,908，含输入总量从 28,135／23,531 降至 18,519／19,222。早停与对照的原实跑耗时分别为 27.89／29.76 秒、39.88／37.79 秒。新增选择逻辑只有回放结果，尚无整策略计时。又对科学训练题实跑了带推理草稿的四次选项复核，仅在原生数值与题面字母读出有分歧时触发。每个种子各复核 26／60 题，追加 104 个生成 token；含输入总量分别多 19,240／20,056。按题留折后答对 35／34，对照 35／31。第一种子纠正 2 题、改错 2 题，第二种子纠正 5 题、改错 2 题。预先要求两个种子均提高才迁移，本轮止于源题。轮换次数和位置偏差的分折诊断已完成。独立 105 题持续封存。 [配对分支实跑](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/sciq/paired/AUDIT.json) · [短答购买与采纳回放](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/SCIENCE_SHORT_TRANSFER.json) · [零追加生成的文本读出对照](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/SCIENCE_TRACE_READOUT.json)

[分歧复核的冻结规则、账单及折外结果](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/sciq/disputed-trace/AUDIT.json)

**此前 MMLU 开发结果**　已按原批次复现 138 个 112-token 短答状态，逐题核对独立短答、选项读出以及实际回退费用。融合短答、题面与摘录的四次字母读出后，按短答是否直接给出数值，使用两组各 48 道 MMLU 训练题校准权重；其中实际走短答的训练题只有 33 道。另两组各 48 道开发题按种子 103303／103307，旧组 24／27 对 Original70 的 23／25，新组 30／29 对 28／29。去掉零权重请求，按逐题账单回放的生成分别为 7,686／8,034 和 7,175／7,585，总量 57,297／57,767 和 60,807／61,309。新组第二种子打平。四个八题批次共 32 个真实答案与原实现一致，紧凑版本耗时 13.48–15.26 秒，对照 8.72–10.20 秒；全 96 题暂无整策略实跑时长。[按种子、范围与真实耗时](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/compact-live/VERIFIED.json) · [逐题重评、配对区间与预测误差](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/SHORT_TEXT_VERIFIED.json)

已用固定的同一个模型与权重，整策略实跑已有 ARC 开发题的全部 60 个题种子组合。MMLU 入口分流在 ARC-Challenge 为 16／16 对 18／18，ARC-Easy 为 5／5 对 6／7。绕开分流，使每题都走这条短答路径，Challenge 为 12／12，Easy 为 3／3。原来在 Challenge 实跑为 19／18 的原生早停策略仍是参照候选。用源题训练的规则在其后购买新短答的次数为零；在相同完整成本下，用标签事后选有两个单题替换可使两个种子都提高。同题配对的科学训练和后续检验结果见本节首段。已有 128 道辅助题的长生成按原 GPU 队列处理。没有新独立验收，第二模型仍待首模型过线。[ARC 全短答成本与耗时](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/arc-all-short/AUDIT.json) · [追加动作的训练决策与事后上限](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/SHORT_AFTER_NATIVE.json)


1. 开发侧正在比较哪些首答信息能够识别值得重新计算或短复核的问题。94 道开发题、两个种子已有可配对的首答、复核和原版回退账本；只有从首答已经付费可见的特征可用于决策。[数据装配与五头拟合](runs/2026-11-21-mmlupro-485-m5-pro/fit_short_repair_value.py) · [首答隐藏表示采集](runs/2026-11-21-mmlupro-485-m5-pro/short-draft-hidden-value-development/CAPTURE.json)
   11-22 已完成 188 个开发状态的隐藏表示采集与动作价值拟合。只用两组 MMLU 拟合、留出 ARC-Challenge 时，隐藏表示规则答对 15／11，按实际到达批次分配预计预算为 16／13，对照 18／18。在全部 94 题上按题做嵌套留折，五头规则的两种子分别为 48／94、37／94，对照 58／94、64／94，生成量预测 WAPE 分别为 15.53%、12.51%。这些是开发分支回放。下一步优先增加真实的配对动作结果，再检验选择能否迁移。[隐藏表示审计](runs/2026-11-21-mmlupro-485-m5-pro/short-draft-hidden-value-development/AUDIT.json) · [批次预算审计](runs/2026-11-21-mmlupro-485-m5-pro/first-short-repair-development/BATCH_BUDGET_TRANSFER.json) · [训练和成本预测](runs/2026-11-21-mmlupro-485-m5-pro/first-short-repair-development/NESTED_PAIRED_Q.json)
   将“付费复核”和“看到第二份答案后再采纳或重算”分开，ARC-Challenge 开发回放答对 18／13，生成 9,665／7,607，均超出当种子的一半生成预算。该候选保留为负结果。[两步选择](runs/2026-11-21-mmlupro-485-m5-pro/first-short-repair-development/ADOPTION_TRANSFER.json)
   固定 ARC 开发题首答后，51 个可复核状态额外采样 153 次。15 个状态的四次复核有对有错。按题留折，用三次均值代替单次训练标签，每轮平均少答对 0.25／0.50 题（各 30 题）。旧 485 题的 970 个状态用于辅助预测，ARC-Challenge 留组回放仍为 17／11，对照为 18／18。下一批优先采不同题的配对动作。[训练标签复核](runs/2026-11-21-mmlupro-485-m5-pro/same-draft-repair-repeats-development/SIGNAL_AND_TRANSFER.json) · [多次复核的收益与成本](runs/2026-11-21-mmlupro-485-m5-pro/same-draft-repair-repeats-development/CONSENSUS_REPLAY.json) · [历史数据迁移](runs/2026-11-21-mmlupro-485-m5-pro/first-short-repair-development/LEGACY_RISK_TRANSFER.json)
   按四次续写均值、分种子限制半数生成预算，ARC-Challenge 上事后知道分支结果、同题共用一个动作可达 19.25／19.25，对照为 18／18（各 23 道）。按不同状态选动作可达 20.25／20.25。三次定动作、另一次核验时，共用动作仅 2／4 轮同时过线。两组 MMLU 训练的题面入口分流，留出 ARC-Challenge 实际回放为 16／14，生成 7,884／7,280，两个种子均超出半数预算。保留候选为开发负结果；128 题作业继续按原队列采集。[重复续写的预算上限](runs/2026-11-21-mmlupro-485-m5-pro/same-draft-repair-repeats-development/REPLICATED_MENU_BOUND.json) · [入口分流回放](runs/2026-11-21-mmlupro-485-m5-pro/first-short-repair-development/ENTRY_SHORT_ROUTING.json)
   已在两个有 Original70 完整回执的 MMLU 开发组各补 16 道不同题。双种子 64 份首答、35 次复核均已重评，新增生成 7,334、含输入 71,776 token，本机采样批次合计 94.59 秒。固定五头模型和价格，将训练从 64 道扩大到 96 道，ARC-Challenge 两种子仍为 17／11，对照均为 18。两个新增 16 题组分别只用另组补训检验，四个组与种子组合中只有一个净增 1 题。按可执行状态单独训练复核头也未提高 ARC 正确数。后续应区分动作收益的跨题迁移和单纯增加同来源样本。[批次、训练与选动作](runs/2026-11-21-mmlupro-485-m5-pro/additional-short-repair-development/AUDIT.json) · [逐题复核与配对区间](runs/2026-11-21-mmlupro-485-m5-pro/additional-short-repair-development/VERIFIED.json) · [复核头适用状态消融](runs/2026-11-21-mmlupro-485-m5-pro/additional-short-repair-development/ELIGIBILITY_TRANSFER.json)
   已在 46 道开发题的双种子上检查「短答到上限后沿原 token 续写」。新增 47 个第二段、21 个第三段。23 道 ARC-Challenge 上，允许五头规则购买第二段后为 18／12，旧规则为 17／11，Original70 为 18／18。第二种子实际选用 3,575 个生成 token；按已知分支结果，四个动作里达到 19 道的最低成本为 4,536，半数预算为 5,405。下一步针对动作排序与预算分配，第三段在 Challenge 的两个种子均无净增益。105 正式题继续封存。[续写实测](runs/2026-11-21-mmlupro-485-m5-pro/short-draft-continuation-development/AUDIT.json) · [错误归因和最低预算](runs/2026-11-21-mmlupro-485-m5-pro/short-draft-continuation-development/ACTION_VALUE.json) · [第三段实测](runs/2026-11-21-mmlupro-485-m5-pro/short-draft-continuation-development/third-segment/AUDIT.json)
   已实查按批分预算及跨批结余。沿用真实批序、让两个种子分别结转剩余额度时，若准确预知动作收益但沿用预测成本，Challenge 可答对 21／19，生成 4,602／4,742；部署可用的收益与成本预测只答对 17／14，生成 6,808／6,873，超出半数预算。这个差距支持优先检验收益排序的迁移与成本校准。[分开替换收益和成本的对照](runs/2026-11-21-mmlupro-485-m5-pro/short-draft-continuation-development/FORECAST_ATTRIBUTION.json)
   固定价格 0.5，配对排序使 ARC-Challenge 从收益回归的 18／12 降到 17／11。混合相似题收益为 17／12。第四动作只有 6 道不同 MMLU 训练题、8 个有效状态；用等量、等种子构成的折外 ARC 标签替换，24 次选样平均 17.04／11.38。[五头配对排序](runs/2026-11-21-mmlupro-485-m5-pro/short-draft-continuation-development/PAIRED_RANKING.json) · [相似题收益](runs/2026-11-21-mmlupro-485-m5-pro/short-draft-continuation-development/RETRIEVED_ACTION_GAINS.json) · [训练来源对照](runs/2026-11-21-mmlupro-485-m5-pro/short-draft-continuation-development/MATCHED_EXTENSION_SOURCES.json)
2. 已冻结另 128 道辅助训练题。第一阶段计划 2 个种子、3 个动作、32 批、768 份输出。Notion 状态为排队、0%、预计单卡 35 分钟、尚无实际开始时间。只有一道旧题的 CPU 冒烟回执。第二阶段短复核已备好附加包，依赖第一阶段完整回执；在知道实际需复核多少题后再估时排期。[题集及来源去重](runs/2026-11-21-mmlupro-485-m5-pro/mmlu-next-action-training/AUDIT.json) · [第一阶段运行包摘要](runs/2026-11-21-mmlupro-485-m5-pro/mmlu-next-action-training/TRANSPORT.json) · [第二阶段运行说明和 CPU 核验](runs/2026-11-21-mmlupro-485-m5-pro/mmlu-next-action-training/PHASE2_TRANSPORT.json) · [共享作业](https://app.notion.com/p/420dffaee8d881ea9a98ebbf82f635be)
   续写附加包已在独立目录用 Torch CPU 核验。阶段一完成后先用 `sh capped_action.sh VERIFIED_PHASE1_OUTPUT` 统计达到截断上限的状态，不需要加载模型。按实际数量估时后另排单卡窗口。[附加包哈希、运行方式及旧题回执](runs/2026-11-21-mmlupro-485-m5-pro/mmlu-next-action-training/CAPPED_ACTION_TRANSPORT.json)
   [四动作训练数据读取器](runs/2026-11-21-mmlupro-485-m5-pro/fit_collected_extension_gain.py) 可在真实阶段一和截断续写完成后单独重训续写收益头。传入运行根目录、阶段一目录、截断续写目录及独立报告文件路径。它不依赖短复核阶段的结果；先用[旧题计费回执](runs/2026-11-21-mmlupro-485-m5-pro/mmlu-next-action-training/CAPPED_TRAINING_JOIN_SMOKE.json)核对输入、种子和读出费用。
3. 正式留出的 105 题由 SAT Math 53、ARC-Challenge 36、ARC-Easy 16 组成。按协议封存。先用开发数据冻结候选和计费规则，再按登记种子 103303／103307 运行；采集完成后按题集重评、配对报告。旧 485 题的种子是 102529／102533。[留出协议](runs/2026-11-21-mmlupro-485-m5-pro/mmlu-blind-fusion-holdout-protocol/PROTOCOL.json)
4. 最新授权 Panfeng 实例为 `62009981`，配有两张 RTX 5070 Ti，本项目仅使用一张。11-22 13:08:49 ET 总调度核实 Inactive。旧窗口两卡 SM 持续 99–100%，各仅占 1 MiB 且无可见计算进程。VoC 没有提交 CUDA 推理，已释放租约。等待可核实的新空闲证据与共享队列交接，先完成停止及计费预检，再领第一阶段作业。本机只读记录不能证明当前卡空闲。[停机回执](runs/2026-11-21-mmlupro-485-m5-pro/cuda-numeric-readout-preflight/panfeng-62009981/STATUS.json) · [共享队列](http://127.0.0.1:8187/gpu-queue)

## 环境、数据与恢复

本仓库保存增量代码、登记、结果、论文与站内交付。完整基础代码、部分历史输入、冻结 Q 和环境安装说明在需要所有者 OneDrive 权限的交接目录。本机路径为 `~/Library/CloudStorage/OneDrive-个人/Compute-Optimal Stochastic Metareasoning - Handoff 2026-11-21/`。先看 `00-START-HERE.md` 与 `02-Run-on-another-computer.md`，按 `11-SHA256SUMS.txt` 核验。主包 `07-Reproducible-project.zip` 的 SHA-256 为 `998b6282e3c990ff82354683da1d1009bb8820abc00860ec187e6ab929774385`。其中的原电脑 808／970 是历史快照，本机 970／970 的证据在上表。

当前 Mac 的基础运行时在 `~/Library/Application Support/VoC Runtime/project`，使用 Python 3.13、`.audit-env` 和 Apple Metal／MLX。基础包内 `requirements-handoff.txt` 用于审计，`requirements-apple-metal.txt` 用于 Metal。增量脚本保存在本仓库运行目录；[增量代码归档](runs/2026-11-21-mmlupro-485-m5-pro/runtime-overlay-477.zip) 中的 `RUNTIME_OVERLAY_MANIFEST.json` 记录文件哈希。CUDA 运行包使用独立 Torch 后端；CPU/Metal/CUDA 的时长分别报告。

| 基础运行时的相对路径 | 内容 |
| --- | --- |
| `voc_controller/pipeline.py`、`voc_controller/model.py`、`stochastic_voc/adapter.py` | 原 Q 打分、五头聚合与选动作 |
| `research/stochastic_voc/budget-online-v1/checkpoints/original70.json` | 冻结 Q，SHA-256 为 `5497fb1bdf98d9e0ddae4dce72768b56462b6892344aab084ec60e2d6e672baa` |
| `research/stochastic_voc/mmlupro-numeric-cross-subject-v1/` | 485 题队列、控制器参数和冻结登记 |
| `work/p12-qwen-fp16/model.safetensors` | Qwen3-0.6B，通过基础包的 `python portable_voc.py fetch-model` 获取并校验。权重 SHA-256 为 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`。[固定 revision](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) |

新电脑上的本机路径、依赖或用户权限需按实际安装调整。OneDrive 与 Notion 使用原账户权限，Vast 和 SSH 由共享调度授权。认证材料留在系统原凭据存储中。

SciQ 数据由 AI2 提供，许可为 CC BY-NC 3.0。本机缓存为 `~/Library/Application Support/VoC Runtime/source-cache/SciQ.zip`。脚本按固定 SHA-256 核验并只读取作者训练分割和许可证。源文件、哈希、去重范围与本地 60 道题的版本见 [来源登记](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/sciq/REGISTRATION.json)。[作者数据集](https://huggingface.co/datasets/allenai/sciq)

## 最短复审

从本项目根目录运行以下命令，会用原评分器重评 485 题所有批次，将报告写到新的临时目录，并与归档逐字段比较。需要上面的基础运行时和审计环境。

```sh
R="$PWD/runs/2026-11-21-mmlupro-485-m5-pro"
D="$HOME/Library/Application Support/VoC Runtime/project"
V=$(mktemp -d)
cd "$D"
PYTHONPATH="$D" .audit-env/bin/python "$R/audit_cross_by_seed.py" "$R" --audit-output "$V/485.json" > "$V/audit.log"
.audit-env/bin/python - "$R/AUDIT_BY_SEED.json" "$V/485.json" <<'PY'
import json, sys
from pathlib import Path
saved, actual = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
assert saved == actual
print(actual["regraded_outputs"], len(actual["batch_sha256"]))
PY
```

预期为 `2910 122`。用相同的 R、D 和工作目录运行下列命令，可重建最近两轮的 112 条候选账单，并从配对回执重训 Q。

```sh
export PYTHONPATH="$D:$R" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.audit-env/bin/python "$R/check_stream_evidence.py" "$R" live
.audit-env/bin/python "$R/check_stream_evidence.py" "$R" reuse-live
.audit-env/bin/python "$R/retrain_stream_replicates.py" "$R"
```

要复核此前 170 题 Q 的 112 条实际输出，从同一运行时执行 `PYTHONPATH="$D:$R" OPENBLAS_NUM_THREADS=1 .audit-env/bin/python "$R/check_range_bills.py" "$R"`。它从保存的真实分支重建账单、选项和正确性。完整复现顺序在实验日志的「增补长度估算和时刻表训练题」。前一轮 138 题 Q 可用 run_science_entry_q.py 复核。以下两行复核较早的科学题路径选择实验。预期选出的配置分别是 `direct, 0.5` 和 `early`。

```sh
PYTHONPATH="$D:$R" OPENBLAS_NUM_THREADS=1 .audit-env/bin/python "$R/fit_sciq_short_purchase.py" "$R"
PYTHONPATH="$D:$R" OPENBLAS_NUM_THREADS=1 .audit-env/bin/python "$R/fit_science_trace_readout.py" "$R"
```

只需核对近期策略时，从相同环境执行 `PYTHONPATH="$D" .audit-env/bin/python "$R/audit_live_first_short.py" "$R"`。它重建开发复核摘要而不会启动模型。取得两阶段 GPU 回执后，用本机审计运行时执行 `PYTHONPATH="$D" .audit-env/bin/python "$R/fit_phase2_repair_policy.py" "$R" --phase1 "$PHASE1_OUTPUT" --phase2 "$PHASE2_OUTPUT"`。两个输出路径须指向同一冻结运行的已完成批次目录；脚本会检查来源哈希、验证两个种子并留出既有开发组复核。完整阶段一运行命令在运行包内的 `run.sh`；阶段二在同一离线包目录解开附加包后，按 `PHASE2_TRANSPORT.json` 执行，输入为已核验的第一阶段输出目录。

## 论文、图审和研究站

- 当前匿名阅读稿为 v75，20 页；正文与源文件见 [PDF](output/pdf/compute-optimal-stochastic-metareasoning-20p.pdf) 和 [源码 ZIP](output/pdf/compute-optimal-stochastic-metareasoning-20p-source.zip)。论文版本历史和对应实验口径在 [站内目录](research-site-handoff/voc/manifest.json)。
- [首页配置](research-site-handoff/voc/homepage.json) 的 `navigation` 给出原有私有图片审核入口，`visualizations` 和 `publishedHistory` 连接图表、回放与完整历史。按批次、图 ID 和图像哈希读取反馈，作者批准确切版本后入稿。
- 站点在本机 [所有者登录入口](http://127.0.0.1:8187/)。在项目根目录运行 `python3 research-site-handoff/voc/build_inventory.py` 重建本项目清单。中央站刷新与私有缓存说明见 [站点交接](research-site-handoff/voc/README.md)。缺失历史资产及其可查来源列在 [缺项清单](research-site-handoff/voc/gaps.json)。
- 更新本页保留当前决策，详细按日期追加至 [实验日志](runs/2026-11-21-mmlupro-485-m5-pro/LOCAL_REPRODUCTION.md)。每份结论都应能回到对应的登记、批次或审计文件。

## 2026-11-29 17:10 ET — 论文 v79（Overleaf 已更新）+ 研究站首页
- 论文改名为 Compute-Optimal Stochastic Reasoning；新增第 7 节 “Scaling Laws of Stochastic Reasoning”（三条定律拟合 + Table 2 + Figure 4 pgfplots + 加权停止），摘要与贡献各加一句；Overleaf 编译无错，21 页。本地存档 output/pdf/v79-draft/。
- 定时任务「VoC 论文每日更新 + Overleaf 评论处理」（每天 21:37 ET）现在也负责每天用最新结果更新论文。
- 研究站 VoC 首页加大号展示区（最佳结果 / 最佳可视化 / 排行榜 / 图片审核），每条定律带拟合数字；已发布 GitHub（16:58）。
- 学习型加权投票/停止：v63c/analysis/WEIGHTED_VOTE_20261129.md。v64 隐状态作业已排队（priority 0.9，在 v63c 之后）。

## 2026-11-29 21:00 ET — v64 隐状态置信探针完成
- v64（只前向）20:34 完成：0.6B 三段 + 1.7B L256 的每个样本答案末尾隐状态。分析见 runs/.../v64-hidden/analysis/HIDDEN_PROBE_20261129.md。
- 隐状态探针 AUC 0.79–0.90（便宜特征 0.65–0.84）；8 样本加权投票比多数投票 1.7B +4.4~+4.8 pp、0.6B +2.2~+5.3 pp（12 个设定全部提升）。1.7B L256 T0.6 隐状态停止 55.8% @2,564 token vs 8 票多数 51.8% @~4,155。开发数据，τ 事后选。
- 下一步：v63c 的 1.7B L512/L128 完成后补跑 v64 对应段；检验探针跨设定/留出题迁移；写进论文第 7 节（每日论文任务会读这个报告）。

## 2026-11-30 00:35 ET — 论文 v80（每日任务：评论 + 结果更新）
- Overleaf 评论：Review 面板（Overview）与 threads 接口均为空，未解决评论 0 条，本次无需回复。
- 新结果（自 v79 起）：v64 隐状态探针报告 runs/.../v64-hidden/analysis/HIDDEN_PROBE_20261129.md + HPROBE_ALL.json；v63c 的 1.7B L512（含 T1.0）与 L128 已采样完成（results/out/ALL_DONE，03:49 UTC）。但尚无新的 LAWS*/FRONTIER*/WSTOP* 拟合文件（最新仍为 20261129_1330），laws.py 依赖 GPU 机上的 ~/w 评分器，本机未重拟合。
- 第 7 节改动：完成度改为“18 个设定已全部采样完成，拟合仍基于 14 个，1.7B L512 T1.0 与 L128 在下次重拟合时加入”；新增段落 “Selection by hidden state”（AUC 0.79–0.90 vs 便宜特征 0.65–0.84；8 票加权投票比多数投票 0.6B +2.2~+5.3、1.7B +4.4~+4.8 pp，12 个设定全部提升；1.7B L256 T0.6 τ=0.8 停止 55.8% @2,564 token vs 该分析 8 票多数 51.8% @~4,155；注明开发数据、τ 事后选、探针按设定训练、未测迁移）；Figure 4b 加红色三角标记 (2564, 55.8)，ymax 55→57，图注同步；摘要与贡献各加一句。Table tab:laws 与三条定律拟合数字未改（无新拟合）。
- 注意：探针分析的 8 票多数投票基线（51.8%）与前沿分析（52.5%）差 0.7 pp，原因未查；正文已写明两者各自对照自身基线。建议下次重拟合时统一投票平票规则。
- 编译：Overleaf 无错误（3 个既有警告），21 页。
- 存档 output/pdf/v80-draft/：compute-optimal-stochastic-reasoning-v80-draft.pdf + v80-draft-source.zip + src/。由于无法访问 ~/Downloads（权限被拒），没有直接用 Overleaf 菜单下载；改为用 v79 源码加 Overleaf 上的确切改动重建 src/（38 个文件逐一与 Overleaf zip 核对 SHA-256，main.tex = bfbc80d0d02f…，35,766 字节），再在 Claude 云端工作区用 TeX Live 编译（21 页，无错误）。PDF 内容与 Overleaf 同源，但排版引擎不同，字节不完全一致。
- 待清理：output/pdf/v80-draft/_to_delete/（重建时的中间文件，本次无删除权限，请手动删除）。
- 下一步：在 GPU 机上用 laws.py / wstop.py 对全部 18 个设定重拟合，并补跑 v64 的 1.7B L512/L128 隐状态；有新 LAWS*.json 后更新 Table 2、Figure 4 和完成度说明。

## 2026-11-30 00:45 ET — v63c 全部完成；三定律按 18 个设定重拟合；隐状态探针跨温度迁移
- v63c 00:17 完成（1.7B L512 T1.0 + L128）。三定律重拟合见 v63c/analysis/LAWS_18settings_20261130.json：定律③ 1.7B 前沿改为 0.088+0.0539·ln B（R² 0.96）；定律② T=1.0 仅在 1.7B L512、k≥3 小幅最优（0.1–0.5 pp）。
- 研究站最佳可视化页与首页按 18 设定 + 隐状态结果更新，已发布 GitHub（00:28）。
- 隐状态探针换温度训练/测试几乎无损（AUC ±0.002，8 票加权 ±0.5 pp）。v64b（1.7B L512/L128 隐状态）已排队。
- 21:37 的每日论文任务未在 HANDOFF 留记录（电脑当时离线）；论文第 7 节仍是 14 设定数字，待更新。

## 2026-11-30 01:00 ET — 论文 v81（Overleaf 已更新）
- 在 v80（每日任务 00:36 版）基础上把第 7 节换成 18 个设定的重拟合：完成度改为全部完成；定律① 1.7B α 0.29–0.34；定律② 改写（T* 随 k 上升，k=1 时 5/6 为 0.3、k=8 时全部 ≥0.6；T=1.0 仅 1.7B L512、k≥3 小幅最优）；定律③ 1.7B 改为 0.088+0.0539·ln B，token 翻倍 +3.7 pp；Table 2 加 1.7B L128 行、补 1.7B L512 T1.0；Figure 4(b) 前沿与拟合线更新，星号改为隐状态停止点。
- 删去便宜特征加权停止的旧段（52.6%@2,109），隐状态段并入并加跨温度迁移（≤0.5 pp）。v80 提到的 0.7 pp 基线差异已消失：18 设定重拟合的 1.7B L256 T0.6 多数投票 = 51.8%，与探针分析一致。
- Overleaf 编译无错，21 页；存档 output/pdf/v81-draft/。

## 2026-11-30 02:05 ET — 隐状态探针泛化测试（夜间）
- 跨思考上限（0.6B，换 L 训练/测试）：18 组全部胜过多数投票 +2.0~+5.5 pp，几乎不损失。
- 跨数据集：MMLU-Pro 训练 → TabMWP 测试有效（+1.7~+7.1 pp，接近同域）；TabMWP 训练 → MMLU-Pro 无效（AUC 0.70–0.78，±1.8 pp）。结论：探针跨温度、跨思考上限稳，但训练数据要覆盖目标领域（或更难的超集）。论文里应写明这个不对称。
- 详见 v64-hidden/analysis/HIDDEN_PROBE_20261129.md 与 HGENERAL_*.json。

## 2026-11-30 02:55 ET — v64b 完成；隐状态探针覆盖全部 18 个设定；论文 v82
- v64b（1.7B L512/L128 隐状态）02:14 完成。18 个设定隐状态加权投票全部胜过多数投票：0.6B +2.2~+5.3 pp，1.7B +4.2~+7.7 pp；最高 1.7B L512 T0.6 59.4%（多数投票 51.7%）。1.7B L128 T0.6 隐状态停止 52.7% @ 2,021 token，超过 1.7B 任何多数投票配置（最高 52.1%）。
- 论文 v82（Overleaf 编译无错 21 页；存 output/pdf/v82-draft/）：第 7 节隐状态段改为 18 设定，加入跨思考上限与跨数据集不对称结果；摘要 2.2–7.7 pp；图 4(b) 加 1.7B 新星号。
- 研究站最佳可视化页与首页数字已更新（待发布）。

## 2026-11-30 14:05 ET — 每个模型一个合并探针；定律③在学习型选择器下斜率变陡；论文 v83
- 每个模型一个探针（9 个 L×T 设定合并训练，按题目两折交叉拟合）≥ 逐设定探针。选择器前沿（所有设定×K×τ 的上包络，与多数投票前沿同一构造，不挑单一 τ）：0.6B A=−0.073+0.0745·ln B（R² 0.98），1.7B A=−0.018+0.0736·ln B（R² 0.96），token 翻倍 +5.1–5.2 pp（多数投票前沿 +3.4–3.7）。1.7B 约 1,040 token 51.1%、1,740 token 54.4%，超过任何 1.7B 多数投票配置（最高 52.1% @3,718）。见 v64-hidden/analysis/HPOOL_*.json。
- 论文 v83（Overleaf 编译无错 21 页；存 output/pdf/v83-draft/）：第 7 节加选择器前沿公式 (eq:law3sel) 与图 4(b) 点状阶梯线；摘要加“steepens the compute-optimal frontier”。
- 研究站最佳可视化页与首页已改好（加选择器前沿线与新拟合）；另一个 Claude 会话占用电脑，尚未发布。

## 2026-11-30 21:40 ET — 每日论文任务：无新评论、无新结果，论文未改
- 评论：Overleaf 项目全部评论线程为 0（Review 面板“No comments or suggestions”，/threads 接口返回空），本次处理 0 条。
- 结果：自 v84（18:45 ET，已写入 VoC-S 控制器：摘要、引言、贡献、第 7 节段落；数字来自 v64-hidden/analysis/VOC_S_CONTROLLER_20261130.md 与 GATED_*.json）以来无新结果文件。v65-anytime 仍在运行（status.sh 21:37 ET 为 running），尚无 results/analysis 输出；v63c/analysis 最新仍为 LAWS_18settings_20261130.json。
- 核对：Overleaf main.tex 与 output/pdf/v84-draft/main.tex 完全一致（39,284 字节，SHA-256 894b1085ca38…）。Overleaf 当前编译状态：无错误（3 个既有警告）。
- 未改正文、未生成新版本，最新仍为 v84-draft。注：HANDOFF 里此前没有 v84 的条目（v84 由另一会话生成），特此补记。
- 下一步：v65-anytime 出结果后再更新第 7 节。

## 2026-12-01 21:40 ET — 论文 v85（每日任务：评论 + 结果更新）
- 评论：Overleaf /threads 接口返回空，Review 面板显示“No comments or suggestions”，未解决评论 0 条，本次处理 0 条。
- 新结果（自 v84 起）：v65-anytime/analysis/V65_V67_REPORT.md（同轨迹续写 VoC-S、v67 何时停止思考）、v66-token/analysis/V66_REPORT.md、v66c-token/analysis/V66C_REPORT.md（每 token 决策，1.7B + 0.6B 新 300 题，配对 bootstrap）、v67-writeup/analysis/V67B_REPORT.md（严格记账两级/三级）、v64-hidden/analysis/GATED_NESTED_EXT_*.json（VoC-S 扩展阶梯，负面，未入稿）。三条定律与 Table 2 / Figure 4 无新拟合，未改。v68-answer 仍在运行（只有 V68_P20/PERROW.json，无报告），未入稿。
- 第 7 节在 VoC-S 控制器段后新增两段（均注明开发数据）：
  · “Continuing the same trajectory”：1.7B 52.5% @994 vs 置信度过滤投票 52.1% @2,807（少 65% token）；0.6B 48.9% @1,467 vs 47.6% @2,597（少 44%）；与独立采样版对比注明不同批、仅供参考；每 32 token 短答案检查无效（短答案 27/34% vs 完整 38/42%，AUC 0.70–0.71 vs 0.82–0.90）。
  · “When to stop thinking”：每 32 token 停对上限 77.5%/76.3%（想到底 45.8%/43.0%）；试写免费的理想记账 1.7B 53.0% @548 vs 固定 44.7% @646，严格记账需 2,707 token；两级规则 1.7B 不如 VoC-S、0.6B 两轨迹 +2.0–3.5（接近噪声）；每 token 小 Q 网络在 300–400 token 预算比最好规则高 1.7B +7.0 [3.0, 11.1]、0.6B +3.9–4.4（CI 不含 0），400–500 token 持平但少 16–31% token；贪心过早停在新题上不稳定复现。
- 摘要加一句（同轨迹续写少 44–65% token；每 token 停止 +3.9–7.0 pp @300–400 token），贡献“Scaling laws”条加一句；第 4 节加 \label{sec:rand}（未引用，无副作用）。
- 编译：Overleaf 无错误（3 个既有警告），22 页（原 21 页）。
- 存档 output/pdf/v85-draft/：compute-optimal-stochastic-reasoning-v85-draft.pdf、v85-draft-source.zip、src/。~/Downloads 访问再次被拒，没有走 Overleaf 菜单下载；改为按 Overleaf zip 的 CRC32 逐一核对 38 个文件（v83 源码 + v84 main.tex 加本次改动 + 从 Overleaf 读取的 framework-figure.tex，全部一致，main.tex 43,160 字节 CRC adb23f56），在 Claude 云端工作区 TeX Live 编译（22 页，无错误）。PDF 与 Overleaf 同源但排版引擎不同，字节不完全一致。
- 待清理：output/pdf/v85-draft/_to_delete/（v83 遗留 main.bbl 与 zip 临时文件，无删除权限，请手动删除）。
- 下一步：v68-answer 出报告后评估是否入稿；若要让每日任务直接从 Overleaf 菜单下载，需要在桌面应用里给本任务授予“下载”文件夹权限。

## 2026-12-02 21:40 ET — 每日论文任务：无新评论；新结果均为进行中/诊断，论文未改
- 评论：Overleaf /threads 接口返回空，未解决评论 0 条，本次处理 0 条。
- 核对：Overleaf main.tex 与 output/pdf/v85-draft/src/main.tex 完全一致（43,160 字节，SHA-256 03d119d5b113…）。
- 自 v85 起的新文件：v68-answer/analysis/V68_FULL_SUMMARY.json、V68B_4ACT_SUMMARY.json、V68C_SUMMARY.json、NETWORK_DIAG_20261202.md；v69-verify/analysis/V69_4ACT_SUMMARY.json（ALL_DONE）；v68r-bf16/analysis/PRECISION_CHECK.md；v69b-control、v70-sampled-verify 仍在运行（v70 status 到第 15/4400 行）。v63c/analysis 无新 LAWS*/FRONTIER*/WSTOP*。
- 未入稿理由：这些是 v60 轨迹上的四动作策略（STOP/VERIFY/RESTART）负面/诊断结果——四动作不胜两动作（两动作 v68 42.89% @286 / 43.18% @320；四动作 42.2–42.9% @406–520），网络诊断显示瓶颈在信息（隐状态 AUC≈0.62，加 4 个独立采样一致性 0.70），精度检查确认 v60 为 float16、强制收尾约 6 pp 损失来自打断正在写的数字。没有成文 V68 报告，修正实验 v70 仍在跑；不改变第 7 节三条定律、Table 2、Figure 4 或现有结论。建议 v70 出报告后再评估是否在 “When to stop thinking” 段补一句负面结果。
- 未改正文、未编译新版、未生成新版本，最新仍为 v85-draft。
