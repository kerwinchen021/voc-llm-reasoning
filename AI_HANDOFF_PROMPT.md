# 可直接转发给接手 AI 的指令

> **实例一旦不用立即销毁（2026-12-03）**：没有作业在跑就马上 Destroy，不为下一个任务保留；失败、等待、调试时也先拉回结果再销毁，需要时重租。

> **GPU 租用新规（2026-12-02，优先于下文）**：GPU 用完立即 Destroy 实例，新任务重新租（项目 AI 可自行销毁和租用，已获用户授权）；账户同时最多 1 个实例；三项目每天合计 ≤ $8，租前查并记 `research-station/coordination/vast_ledger.md`。下文「停机、保留实例和磁盘」「固定用 62009981」「销毁或新租需当场同意」均已作废；改账户、充值、调预算仍需用户本人。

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

> **研究站与上传权限（2026-11-23T02:45-05:00，用户授权）** 用户不再亲自上传：本项目 AI 可使用这台 Mac 上用户已有的权限，自行把结果发布到私有研究站（流程见根目录 [RESEARCH_STATION_PUBLISH.md](RESEARCH_STATION_PUBLISH.md)），按已登记的仓库与分支推送 GitHub，并按 [VAST_CONNECT.md](VAST_CONNECT.md) 用网页控制台开停机。仍需用户当场同意的只有：明文公开部署（按项目加密的网上副本 https://jiangpf2022.github.io/research-station/ 由用户本人输入密码更新）、删除发布历史或用户文件、改账户与计费（销毁和租用实例按 2026-12-02 新规自行处理）、写出凭据。

请接手 VoC（Compute-Optimal Stochastic Metareasoning）。项目根目录为 `/Users/gavin0576/Documents/ChatGPT/LLM Generative AI`。在另一台机器先定位同一份项目和个人 OneDrive 交接包，按运行说明恢复已固定版本。以下进展核对至 2026-11-23 纽约时间。用户要求本轮结束后暂停研究，等待用户明确恢复再安排新实验。后续进展从固定入口 [HANDOFF.md](HANDOFF.md) 读取。

1. 先读根目录 [HANDOFF.md](HANDOFF.md)、[AGENTS.md](AGENTS.md) 和 [MODEL_UPDATES.md](MODEL_UPDATES.md) 最新版本，再读 [本机实验日志](runs/2026-11-21-mmlupro-485-m5-pro/LOCAL_REPRODUCTION.md) 和所涉批次的登记、冻结文件、原始账单与 SHA-256。论文、图像和历史实验导航在 [本机站交付](research-site-handoff/voc/README.md)。项目计划、当前优先级见 [Notion 研究进度](https://app.notion.com/p/418dffaee8d8811a86efdead78870711)。
2. 研究目标是在同一底座上按当前推理状态决定停止、继续、验证或重启。与完整 Original70 配对，在没有参与调优的独立题上，每个登记种子准确率至少提高 0.10 个百分点，同时至少节省 50% 生成 token。另核对实际提交输入加生成的完整账单、整策略墙钟、配对区间与成本预测误差。按登记的主题集分别验收。首模型稳定通过再启动第二模型，然后扩至三个；发表目标和长期对照见 HANDOFF。
3. 原 70 题四次续写按同种子重算配对标准误，重训后 30 道验证题中 0 道改选。485 题双种子三策略在本机重跑并重评了 2,910 份输出。两轮后续独立实跑中，847 题在准确率上通过，生成节省 38.60%／42.54%；406 题主集的生成节省通过，种子 103303 的准确率未通过（MMLU −1.68、TabMWP −3.14 个百分点）。当前仍处于首模型开发。
4. 当前冻结开发候选为 `numeric-verifier-c7cfdfdd09c5`。程序和算式检索先行；未解题用一个 LoRA 为每个显示的数值分别打分。最高与次高分相差至少 0.625 时直接作答，其余沿用原 Q 和冻结的终答预算。每个候选都计入完整提交输入和一次判断输出。175 道已曝光 MathQA 题，种子 101971 正确数 106→108，生成 171,190→72,350（−57.74%），含输入总量 288,308→259,663。101977 为 107→116，生成 153,158→73,194（−52.21%），总量 273,971→263,394。两个种子的点估计均达到开发门槛；准确率增益的配对 95% 区间为 −6.29 至 +8.57、−1.71 至 +12.00 个百分点。 真实分批的 16 题正确数为 7／10，对照 11／10，两个种子生成节省 41.17%／40.45%。科学题 56 道也已逐种子核验。本轮结束，按用户要求暂停。两项 VoC 共享 GPU 排期均已撤回，进度 0%。105 道正式题保持封存。若由用户恢复，优先在科学作者训练分割检验新的短答动作；目前两个 ARC 组即使事后选题也无法在半数预算内保持原版双种子正确数。 阅读稿 v75 为 20 页，确切图像须有作者批准。
5. 本目录保存增量程序、结果与稿件。运行目录是 `runs/2026-11-21-mmlupro-485-m5-pro/`，冻结的原版 Q 和完整运行时在 `~/Library/Application Support/VoC Runtime/project`。模型为 Qwen3-0.6B FP16，revision `c1899de289a04d12100db370d81485cdf75e47ca`。OneDrive 所有者授权的 `Compute-Optimal Stochastic Metareasoning - Handoff 2026-11-21` 目录内有 `00-START-HERE.md`、固定哈希清单及可复现基础包。新机器按 `02-Run-on-another-computer.md` 校验基础包、恢复环境和权重，再叠加 MODEL_UPDATES 中列出的版本。
6. 查源码从基础运行时的 `voc_controller/model.py`（五个头、配对排序损失）、`voc_controller/pipeline.py`（训练数据）和 `stochastic_voc/adapter.py`（上线动作选择）开始。原冻结 Q 在 `research/stochastic_voc/budget-online-v1/checkpoints/original70.json`。运行目录中的 `measure_stop_release.py` 采集三个实测位置，`fit_conservative_stop_budget.py` 拟合冻结的五头规则，`check_conservative_stop_transfer.py` 复审 175 题，`test_calibrated_science_transfer.py` 执行两个完整策略，`reconcile_calibrated_science.py` 重评科学题原始批次。当前模型的训练、实际选项打分、整策略执行和复审入口分别为运行目录中的 `train_numeric_candidate_verifier.py`、`evaluate_numeric_candidate_verifier.py`、`run_candidate_verifier_live.py`、`reconcile_verifier_live.py`。先运行下面的只读检查。它会核对 485 题全部批次、此次版本清单列出的代码与回执，以及原冻结 Q。485 题完整重评分命令见 HANDOFF 的“最短复审”。

```sh
cd '/Users/gavin0576/Documents/ChatGPT/LLM Generative AI'
python3 - <<'CHECK'
from pathlib import Path
import hashlib, json
r = Path('runs/2026-11-21-mmlupro-485-m5-pro')
def load(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
a = load(r/'AUDIT_BY_SEED.json')
for name, expected in a['batch_sha256'].items():
    assert sha(r/name) == expected, name
assert (a['regraded_outputs'], len(a['batch_sha256'])) == (2910, 122)
manifest, = r.rglob('expression-adapter/stop-release/REVIEW.json')
v = load(manifest)
for name, expected in v['hashes'].items():
    assert sha(Path(name)) == expected, name
q = Path.home()/'Library/Application Support/VoC Runtime/project/research/stochastic_voc/budget-online-v1/checkpoints/original70.json'
assert sha(q) == '5497fb1bdf98d9e0ddae4dce72768b56462b6892344aab084ec60e2d6e672baa'
supplement = load(manifest.parent.parent/'science-prefix/author64/purchase/REVIEW.json')
for name, expected in supplement['hashes'].items():
    assert sha(Path(name)) == expected, name
audit = load(manifest.parent/'value/conservative/transfer175/AUDIT.json')
current = load(manifest.parent.parent/'native-reserve/REVIEW.json')
for name, expected in current['hashes'].items():
    assert sha(Path(name)) == expected, name
new = load(manifest.parent.parent/'option-adapter/verifier/evaluation/AUDIT.json')
print(current['version'], a['regraded_outputs'], len(a['batch_sha256']), new['panels']['transfer175']['result']['totals'])
CHECK
```

7. 大批 CUDA 作业须用三个项目共同维护的 [Panfeng 队列](http://127.0.0.1:8187/gpu-queue)。核实名为 Panfeng 的授权实例、实际占用及独占租约，只用一张卡。登记项目、状态、实际开始时间、预计时长、进度和释放回执，结束后立即 Destroy 实例并记账（2026-12-02 新规）。此前 62009981 的 GPU 读数异常，上次空闲回执不能代表当前可用。
8. 每次实质进展同步更新交接与实验日志。模型、阈值或推理行为更新，在 MODEL_UPDATES 统一记录 Notion、所有者登录的本机研究站、模型和代码的位置、版本、哈希、指标、限制及回退方法。保留历史实验、失败、旧图及审批。研究站只在本机回环提供服务，所有私有页面、接口、静态资产都需要本人登录。
