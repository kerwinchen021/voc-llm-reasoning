# Panfeng Jiang 工作记录与算力交接

更新：2026-11-08。分支：`panfeng-jiang`。

## 范围与当前结论

负责配对 rollouts、动作价值标签和轻量 VoC Controller。已实现可运行的
“checkpoint → 配对动作采样 → 离线标签 → CPU 训练 → 在线单次决策评估”流程。
当前验证全部使用 fixture/合成数据，**尚无真实模型效果结论，也没有完成正式实验**。

原有仓库只有固定预算 CoT baseline；原有 15 个测试通过。本次新增 11 个测试，
初版共 26 个测试通过；本轮改进后为 28 个，详见文末。没有修改队友已有 baseline 的推理/评分逻辑。

## 已完成的内容

| 模块 | 位置 | 内容 |
|---|---|---|
| 状态与特征 | `voc_controller/state.py` | 保存精确 prompt/reasoning token IDs、文本、预算、种子、成本；稳定 state ID；只提取决策时可见特征 |
| 动作 | `voc_controller/actions.py` | STOP、CONTINUE、VERIFY、RESTART；资格 mask；同状态共享答案采样种子；异常和未完成成本保留 |
| 采样与标签 | `voc_controller/pipeline.py` | JSONL 流式写入；重复 rollout；按原题划分 train/validation；成本敏感 Q 均值与样本均值标准误 |
| 控制器 | `voc_controller/model.py` | 标准化线性 Q 回归；同状态动作 logistic 排序损失；按题 bootstrap 的模型集成；验证残差校准和保守 STOP 回退 |
| 评估 | `voc_controller/evaluate.py` | 独立题目的在线单次决策；准确率、完整生成成本、控制器耗时、动作频率；验证集采样 oracle regret 和价值误差 |
| 命令与预算 | `voc_controller/__main__.py`, `budget.py` | collect / train / evaluate / plan；运行配置和来源记录 |
| 配置 | `configs/controller_*.json` | 20 题 pilot、200 题采样、100 题 GSM8K test 评估 |
| 测试 | `tests/test_controller.py` | 精确前缀、成本、动作资格、受限算术、无 gold 泄漏、训练、序列化、消融及 CLI 端到端 |

全部实现复用 `voc_baseline` 的数据、模型适配器和评分器。安装包已包含新模块。
产物默认放 `outputs/`，模型、数据和实验输出不提交到 GitHub。

## 方法定义与边界

- 当前 Q 是执行一个动作、然后强制输出最终答案这一固定后续策略的价值。
  在线每道题只选择一次动作；尚不是多轮循环控制器。
- STOP 也需要生成答案，必须计算答案阶段成本。
- CONTINUE 从完全相同的 token 前缀继续；RESTART 明确重新构造题目提示并要求换策略，
  重启前已消耗的 checkpoint 成本仍计入在线总成本。
- VERIFY 只检查最后一个可解析的独立算术等式，例如 `2 + 2 = 5`。
  使用受限 AST 和有界有理数运算，不运行模型产生的 Python，不支持任意 SymPy 表达式。
  因而资格覆盖率可能很低；需要先检查真实模型的推理文本。
- 标签为 `mean(correct - penalty * (new_generated_tokens/1024 + seconds_weight*tool_s))`。
  新生成成本是从决策点开始的增量。`penalty` 默认 0.1，`seconds_weight` 默认 0。
  训练前无法测量拟合后控制器的实际开销；在线评估另外记录并计入选定的时间成本。
  tokens 不是 FLOPs；prefill、重启和输入长度另行记录，耗时包含 prefill。
- 回归目标和排序目标同时训练。使用决策时可见的长度、数字/等号/换行计数、
  少量不确定性词计数、终止标记、预算和验证资格；没有 gold、未来正确性或未来耗时输入。
- 校准使用验证集绝对残差分位数，结合 bootstrap 模型分歧形成区间。
  这是经验校准，不是严格覆盖率保证；验证报告不是独立测试报告。
  验证集没有对应动作样本的动作会被屏蔽。
- 保存题目规范化文本，在线评估拒绝与训练/校准题目重叠；fixture 控制器不能用于真实模型。
  模型 revision、chat template、采样温度和动作预算必须一致。
- 不完整或评分错误的采样不能用于训练。无效答案、提前 EOS 保留为失败样本。
  提前 EOS 的 checkpoint 单独记为错误，不悄悄从报告中删除。
- 收集的几个 checkpoint 是从同一题目 prompt、同一 seed 分别生成的，不宣称共享 KV cache
  或复用一条长轨迹。每个 state 内的配对动作则严格使用同一份已保存 token 前缀。

## 消融支持

训练 CLI 提供：

- `--exclude-action VERIFY`：屏蔽验证动作。
- `--no-budget`：屏蔽 remaining_tokens 输入。
- `--unpaired`：每个训练状态只保留随机一个动作的标签，移除该状态内的反事实比较与排序。
  这个消融同时减少标签数量，存在数据量混杂，正式报告必须注明。
- `--ranking-weight 0`：只移除排序损失，不能把它称作“移除反事实训练”。

默认配置中 remaining_tokens 固定，因此 `--no-budget` 在该配置下不能证明预算感知的收益。
需要后续增加多预算采样与跨预算训练，才能完成有意义的预算消融。

## 复现命令

Linux GPU 机器上使用 Python 3.11。CUDA 版 PyTorch 应与机器驱动匹配。

```bash
git clone --branch panfeng-jiang git@github.com:kerwinchen021/voc-llm-reasoning.git
cd voc-llm-reasoning
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[hf]'
python -m unittest discover -s tests -v
python -m voc_controller plan --config configs/controller_pilot.json
python -m voc_controller collect --config configs/controller_pilot.json --output outputs/pilot-001
python -m voc_controller train --input outputs/pilot-001 --output outputs/controller-pilot-001
```

先看 pilot 的 `manifest.json`、`errors.jsonl`、`states.jsonl` 和 `rollouts.jsonl`：
检查真实模型格式、动作资格比例、评分、运行耗时，以及训练/验证两边是否都有足够题目。
少量题目可能没有足够资格/动作/验证题，训练会拒绝不满足条件的数据；应扩大开发样本。

pilot 正常后，再运行：

```bash
python -m voc_controller collect --config configs/controller_collect.json --output outputs/collect-001
python -m voc_controller train --input outputs/collect-001 --output outputs/controller-001 --penalty 0.1
```

正式测试之前先在开发数据上确定成本权重、checkpoint、是否使用保守回退和其他超参数。
评估配置现在是 100 道 GSM8K test，只有在开发方案确定后才运行：

```bash
python -m voc_controller evaluate --config configs/controller_eval.json --model outputs/controller-001/model.json --output outputs/eval-001
```

输出目录必须为空。失败运行保留原始文件，重跑请选择新目录；当前没有自动断点恢复。
训练和评估应使用收集 manifest 记录的 resolved revision，避免可变 `main` 导致版本变化。
若模型 revision 不一致，评估会拒绝。

## 需要安排的算力

底座冻结，**不做全参数微调、LoRA 或 LLM 训练**。GPU 用于 rollout 推理；
线性控制器可在普通 CPU 上训练，默认 5 个集成成员，无额外训练库依赖。

建议首轮安排：**单张 NVIDIA RTX 4090 24GB（或同档 GPU），主机 RAM 32GB，
可用磁盘 50GB，先预留 4 GPU 小时运行 pilot**。这是工程资源请求，尚未实测吞吐。
不需要多卡或 A100/H100。

模型沿用已有适配器支持的 [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)，
先验证实验链路。0.6B 能否提供有意义的动作收益，必须由 pilot 判断，不能预先保证。

| 阶段 | 配置 | 最大状态 | 最大 rollouts | 生成 token 上限 |
|---|---|---:|---:|---:|
| pilot | 20题 × 3 checkpoints × 2 repeats × 最多4动作 | 60 | 480 | 263,680 |
| 开发采样 | 200题 × 3 checkpoints × 4 repeats × 最多4动作 | 600 | 9,600 | 5,094,400 |

上限包含 checkpoint 和答案生成，不包含下载、重试和输入 prefill 的时间。
VERIFY 不总可用，模型也可能提前结束，因此通常实际生成量低于上限。

仅作算术情景：若生成阶段实测为 50–200 tokens/s，则 pilot 生成约 0.37–1.47 小时；
开发采样约 7.1–28.3 小时，另加大量逐次 prefill 和调度开销。
这不是本实现的测速。先用 pilot 的 collection_wall_s 再预算完整阶段。

费用 = 实际租用小时 × 平台单价 + 存储费用。可先给 pilot 预留 **10 美元的资源预算**，
完整首轮开发暂预留 **50 美元**，再按实测调整；这不是完成论文全部实验的费用保证。
定价参考 [Runpod 官方价格页](https://www.runpod.io/pricing)，查询日期 2026-11-08；
实际机型、区域、库存和控制台价格为准。本次没有租 GPU 或产生云端费用。

## 到算力阶段后仍需完成的工作

1. 真实模型 pilot、性能/显存测量、抽查评分；必要时调整模型和预算。
2. 采样真实训练数据，拟合并检验动作价值分布与校准。
3. 检查轻量模型是否学到比固定预算更好的策略；记录失败结论也属于实验结果。
4. 与队友的 confidence early stopping、budget-matched metacognitive baseline 集成比较。
5. 补多预算数据与严格消融、独立 test 的统计区间、MATH-500 配置及正式评估。
6. 如确有收益，再决定是否扩展多轮控制和更广的 SymPy 验证。

以上是科学验证和后续扩展边界，不应在报告中标成“已完成实验”。

## 版本保存

所有本次源码、配置、测试与本文档提交到 `panfeng-jiang`，推送 GitHub 保存。
后续每次完成可验证的一批改动继续在该分支提交/推送；实验数据默认保存在运行机器，
需另行安排持久磁盘或备份，GitHub 代码 push 不等于实验产物备份。

## GCP 20 题试跑准备 — 2026-11-08

用户授权用课程 Google Cloud 教育额度运行 20 题 pilot，本次总费用上限为 **USD 5**。

- 已创建专用项目：`voc-llm-panfeng-pilot`（ID `dark-autumn-514107-a2`）。
- 已启用 Compute Engine API；Cloud Shell 可用。
- 只读配额检查：`GPUS_ALL_REGIONS = 0`；`us-central1` 的 T4 和 L4 区域配额各为 1。
  全球总配额会阻止 GPU 启动，不能把区域配额误认为已具备完整权限。
- 用户已授权并提交全球 GPU 配额从 0 调整至 1 的申请。Google 显示正在处理，
  Case ID：`bef28bb7-03f5-4e0d-8b64-c65fac112b62`；尚未获批。
- 尚未创建收费 VM 或磁盘；尚未开始真实模型采样，没有新增实验结果。
- 已打包当前代码版本，供上传试跑环境；不把 SSH 私钥或 GitHub 凭证拷入云端。

启动收费资源前必须核对整机（GPU、CPU、RAM）、磁盘和网络的报价。
账单和预算提醒存在延迟，应使用云端 VM 最大运行时限与系统内停机计时双重保护，
按低于 USD 5 的保守成本设置时限并预留存储/网络余量。试跑完成或出错都应及时停止 VM。
停止后磁盘仍可能收费；实验输出先备份，再处理云端残留资源。

### 暂停交接

- Google 已批准全球 GPU 配额从 0 增加到 1；Cloud Shell 只读检查确认已生效。
- 用户随后明确要求暂停，明天再继续。不得在用户恢复前启动试跑。
- 暂停前再次查询项目的 VM 清单和磁盘清单，均返回 `[]`：没有虚拟机或持久磁盘。
- 20 题尚未开始运行，没有真实模型实验结果。
- 下次恢复：核对整机报价，设置低于 USD 5 的运行时限保护，上传代码并进行 pilot。
  原有本次 USD 5 总费用上限继续适用，除非用户另行调整。

## 试跑前代码改进（云端继续暂停）— 2026-11-08

用户当前需要使用电脑，要求先改代码，等其再次明确允许运行后才能恢复云端试跑。
本轮只修改本地仓库和执行无模型的离线回归测试；没有操作浏览器或启动 GPU 实验。

### 已改进

1. **按动作相对 STOP 的收益校准决策。** 原来比较两个绝对 Q 区间，
   共同预测误差可能使区间过度重叠。现在用每个集成成员的 `Q(a)-Q(STOP)`，
   在验证集上校准该差值的残差；只有收益下界为正才离开 STOP。
   保留旧模型文件的原有决策兼容路径。这仍是经验区间，没有严格覆盖保证。
2. **减弱噪声标签的排序权重。** 排序损失结合动作价值差和采样标准误缩放，
   避免很小且不确定的差值与明显优势的动作对产生相同的排序梯度。
3. **多剩余预算采样。** 支持 `remaining_budgets`；每个 checkpoint 生成一次，
   复用准确的前缀 token IDs，再对不同预算分别采样，避免重复支付 checkpoint 推理成本。
   低预算自动屏蔽无法容纳推理步骤的动作。
4. **训练数据完整性检查。** 拒绝未知状态、不符合资格的动作、越界 repeat、
   配对 seed 不一致、异常成本、非布尔正确性和 fixture 来源不一致的记录。
   同时校验 state ID、决策特征和按题划分，保存配对收益均值与标准误。
5. **在加载大模型前检查评估条件。** 先拒绝训练/验证题重叠、未采样的预算或 checkpoint、
   不匹配的采样参数和 fixture/真实后端混用。实际模型 revision 和 chat template
   仍在加载后核对。
6. **更清晰的进展和诊断。** 采样中途更新 manifest，输出每道题完成情况；
   训练报告增加动作覆盖数、剩余预算分布、采样收益差和数据不足的提示。
   bootstrap 按规范化题目文本分组，防止相同题目因不同导入 ID 被视为独立样本。

### 验证与范围

共 **28 个离线测试通过**。新增回归覆盖共同 Q 偏差下的收益决策、预算间共享 checkpoint，
并扩展端到端测试，检查错误标签拒绝和大模型加载前的题目泄漏拒绝。
这些测试验证方法与流程的行为，没有证明真实模型准确率提升。

原有 `controller_pilot.json` 保持不变：20 题，生成上限 263,680 tokens。
新增可选 `controller_multibudget_pilot.json`：同样 20 题，剩余预算 384/768，
最多 120 个状态、600 个 rollouts、279,040 个生成 tokens（约比原配置上限高 5.8%）。
此配置尚未执行。运行前仍须按实际机器时长把本次总费用控制在 USD 5 内。

当前后续策略固定为一个动作再终结；在动作资格相同的两个剩余预算下，
额外未使用预算本身不会改变真实动作价值。因此多预算支持主要检验资格约束与数据覆盖，
不能把它直接当成“已证明预算感知有收益”。更强的预算策略需要后续多步实验。

下次先在原 20 题配置上检查真实输出格式、VERIFY 资格覆盖、有效答案率及采样收益分布，
再决定是否扩大模型/数据或换多预算配置。当前不预先宣称优于固定预算 baseline。


## 2026-11-08：首次云端部署与容量阻塞

- 使用学校教育抵扣绑定的项目部署单张 L4 / g2-standard-4，100GB pd-standard。
- 学校策略禁止 VM 公网 IP；采用私有 IP、IAP SSH 和临时 Cloud NAT，没有修改组织策略。
- 首次 VM 成功启动并检查 3 小时云端自动 STOP，但在建立 Python venv 时因系统缺少 ensurepip 退出。未加载模型，未采集任何真实题目。
- 修复运行器：优先查找镜像自带 PyTorch Python；venv 缺失时安装 Ubuntu 官方 python3-venv。此修复已上传，尚未在 GPU 上完成验证。
- us-central1-a 多次重启、us-central1-b 创建均返回 ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS。备用区创建没有留下第二台实例。
- 最终通过实例列表确认 voc-pilot-001 为 TERMINATED，临时 router/NAT 已删除。100GB 启动盘仍保留，存在小额持续存储费。
- 20 题 pilot、controller 真实训练和独立评估均尚未完成；没有准确率或算法改进结论。

### 可复用脚本

- scripts/gcp_pilot_vm.sh：环境准备、CUDA 强制检查、离线测试、20 题采样、轻量 controller 训练和开发集摘要。
- scripts/gcp_cloudshell_pilot_private.sh：首次部署；仅允许空项目实例列表。
- scripts/gcp_cloudshell_resume.sh：只允许恢复已停止的 voc-pilot-001；保护已有实验目录，每次使用新结果目录。
- 两个 Cloud Shell 入口均在退出时停止本次启动的 VM、删除临时 router/NAT，并通过 IAP 复制结果。

这些入口固定为本课程项目；运行前应核对实时价格、抵扣和累计费用。3 小时自动停止是机器时长保护，不是实时账单硬上限；此前实际运行分钟数、网络流量、磁盘费用也应计入用户授权的 5 美元总预算。账单可能延迟，当前未核实最终扣款，不能称费用为零。按已知机器费率，3 小时计算约 2.12 美元，另加磁盘和网络。下一步需要可用的单张 L4 容量，无需扩大模型或申请更多 GPU 配额。

本地重新运行 28 项离线测试，全部通过；shell 脚本通过 bash -n。环境修复尚待真实 VM 验证。


## 2026-11-08：替代 GPU / 跨区域尝试

按用户要求，继续尝试其他能运行的 GPU。通过区域配额 JSON 确认 us-central1、us-east1、us-west1 均有单张 T4/L4 区域配额；配额不代表实时库存。

| GPU / 主机 | 已尝试可用区 | 结果 |
| --- | --- | --- |
| T4 / n1-standard-4 | us-central1-a,c,f,b | 全部资源池不足 |
| T4 / n1-standard-4 | us-east1-b,c,d | 全部资源池不足 |
| L4 / g2-standard-4 | us-west1-a,b,c | 全部资源池不足 |
| T4 / n1-standard-2 | us-central1-a,c,f,b | 全部资源池不足 |

以上 14 次创建均未成功启动新 GPU，20 题实验尚未执行。每一批结束后均删除临时 Cloud Router / NAT。原已停止的 voc-pilot-001 和启动盘保留；不能把创建失败等同于整个项目零费用，磁盘和短时 NAT 仍可能收费，最终账单未核实。

新增 scripts/gcp_cloudshell_t4.sh，支持 VOC_REGION=us-central1/us-east1/us-west1、VOC_GPU=t4/l4，依次尝试受支持的可用区，仅启动一台，云端 2 小时自动 STOP。入口先拒绝意外存在的实例，创建失败后检查是否留下实例，再尝试下一位置。名称沿用 t4 前缀，不代表实际硬件；硬件以 instance_before.json 为准。实际跨区域试跑脚本通过同等配置替换生成，未使用新增参数版本执行成功实验。

VM 运行器把 OS 备用关机缩短为 110 分钟，采样超时缩短为 90 分钟。28 项离线测试仍全部通过，shell 语法检查通过。GPU 环境修复仍待库存恢复后验证。

当前阻塞是 Google 返回 ZONE_RESOURCE_POOL_EXHAUSTED / WITH_DETAILS，而非缺少更多 GPU 配额。后续可在其他支持区域重试或待库存恢复；尚未购买其他服务、扩大 GPU 数量或改动组织安全策略。


## 2026-11-08：成功获得 T4 Spot 并开始真实采样（运行中）

扩大自动分配范围，按 Compute Engine accelerator-types 实际位置尝试多区域普通/Spot 库存。第 8 次在 **us-east4-a / NVIDIA Tesla T4 / Spot / n1-standard-4** 成功，实例 voc-pilot-search-001，仍使用私有 IP + IAP + 临时 NAT。单张 GPU；分配成功即停止搜索。

随后修复三个实际环境问题：

1. 系统 Python 缺 venv，安装 Ubuntu 官方 python3-venv。
2. 镜像旧 pip 的 editable 构建报错，先升级 pip/setuptools/wheel，改为普通 wheel 安装。Cloud Shell 对重复上传同名文件自动加 _(1)、_(2) 后缀，曾导致旧运行器重复执行；之后核对实际文件内容并用唯一命名修复包部署。
3. Transformers chat template 要求 Jinja2>=3.1，而镜像仅有 3.0.3。将 jinja2>=3.1,<4 加入 hf 依赖，云端安装 3.1.6。此前 60 个 checkpoint 均失败、零有效 rollout 的目录另行保存，未混入新数据。

已验证 torch 2.9.1+cu129 / CUDA=True，Tesla T4 15,360MiB 显存，云端 28 个离线测试通过。当前真实采样已有多条 rollout 写入，checkpoint 错误数为零。采用原 20 题/三 checkpoint/重复两次配置，无扩大数据集。此处记录为**运行中**，尚未宣称采样、训练或评估完成。

新增 gcp_cloudshell_find_gpu.sh（多区域普通/Spot 自动选择，成功后再建 NAT）和 gcp_cloudshell_resume_t4.sh（恢复已停止的实验 T4）。云端 2 小时自动 STOP，OS 110 分钟备用关机，采样 90 分钟超时；失败/成功退出均复制结果并停止 VM、删除临时网络。Spot 可能被抢占，结果需实际校验完整性。累计预算仍为 5 美元，最终账单尚未核实。


### 首次实测时长后的试跑配置调整（运行中）

三 checkpoint 配置在 T4 上首题约 7 分钟，得到 18 条真实 rollout，第二题部分采样后主动中断，累计保存 23 条、4 个状态，零 checkpoint 错误。此数据标记 interrupted，不能用于完整训练或宣称 20 题完成。已通过原部署脚本复制到 Cloud Shell。

为了先完成用户要求的 20 题小试跑，新增 controller_smoke20.json：仍是同一随机选择的 20 道 GSM8K train 题、同一冻结 Qwen3-0.6B、同一动作参数和两次重复，仅保留 256-token checkpoint。上限 20 states / 160 rollouts / 87,040 生成 tokens，VERIFY 仅在有可执行等式时开放。这个选择依据运行时长，尚未根据答案准确率选择配置。

新增 gcp_cloudshell_smoke20.sh，恢复同一 T4 并将结果写入 outputs/smoke20-001、controller 写入 outputs/controller-smoke20-001。原始三检查点数据保留，单检查点实验单独记录，不能作为完整多检查点实验结果。运行器支持 VOC_PILOT_CONFIG / VOC_PILOT_OUTPUT，拒绝覆盖已有真实样本。


## 2026-11-08 最终状态：20 题真实 GPU 试跑完成

20 题 / 20 状态 / 120 配对 rollout 全部完成，运行错误为 0；采样 42.28 分钟、生成 56,950 tokens。轻量 controller 已在云端训练，并在 macOS CPU 上复现；基础 LLM 权重没有训练。原始数据、模型和完整诊断已保存到 artifacts/smoke20-20261108，详见 [20 题结果报告](PILOT_20_RESULTS.md)。

开发集 STOP 30%、CONTINUE 22.5%、RESTART 20%。88/120 无法评分、89/120 答案达到 128-token 上限；VERIFY 无 eligible 状态。这轮只说明流程跑通，尚未证明算法提升；下一步先解决短答案输出和 VERIFY 覆盖，不直接扩大此数据。

试跑后修复 T4 自动选择仿真 BF16 的问题，以及跨 Linux/macOS 特征最末位浮点差造成的导入失败。30 项测试通过。保存的实验仍标为实际 bfloat16，未混入修复后结果或声称实测加速。

最终核实两台 VM 均 TERMINATED、Router 列表为空、临时导出服务关闭。两个 100GB 启动盘仍保留。累计费用保守估计低于 2 美元；账单仍无用量记录，最终扣款未核实，不代表免费。

## 第二轮：完整长答案与增强 Verify（准备重跑）

按用户要求保留完整解释，移除 concise 指令；答案预算从 128 提高到 **4096 tokens**，剩余预算为 4608，动作推理步长仍为 512，checkpoint 仍为 256，每动作两次重复。模型与数据 revision 固定为上一轮的快照，使用同样的 20 道题；本轮显式使用 FP16。新配置为 configs/controller_long20_v2.json。

Verify v2 支持行内等式、货币符号、Unicode/LaTeX 乘除、百分数、简单嵌套 LaTeX 分数与连等式；仍只执行有界有理数 AST 运算，不执行模型输出代码或未知函数，也不把含变量/单位的残缺表达式当成完整等式。在旧的 20 个保存前缀上，eligible 状态从 0 增加到 6。此数仅为旧前缀的离线检查，新一轮前缀因提示/精度变化可能不同。

将 verification_protocol 写入新 manifest，保留旧特征协议的数据导入与离线控制器行为，拒绝旧协议控制器直接用于新协议在线评估。旧实验数据不修改、不混合。32 项测试通过。

本轮仅恢复一台 T4 Spot，拟设置云端 3 小时自动 STOP、采样 150 分钟超时、OS 170 分钟备用关机，累计 5 美元预算仍有效。长答案预算是上限，允许正常 EOS 提前结束，不强制简短回答。本轮同时改变答案长度、提示、Verify 和精度，属于整体配置比较，不是单因素消融。尚未记录第二轮结果。


## 第二轮最终状态：完整答案与 Verify 实验完成

同样 20 题完成 130 条配对 rollout，checkpoint/rollout 运行错误均为 0，退出码 0。4096-token 答案上限、完整解释提示、FP16、Verify protocol v2。130 条均可评分且 EOS 正常结束；答案平均 212.54、最长 406 tokens，没有触顶。Stop 75%、Continue 85%、Restart 70%。

Verify 覆盖 5/20 状态，真实执行 10 次，9/10 正确。相同 5 题上 Continue 也为 9/10，不能用 Verify 90% 对比全体 Continue 85% 并宣称收益；5 条中间算式均成立，本轮未验证纠错能力。相同新前缀上旧 parser 覆盖 0，新 parser 覆盖 5，覆盖提升已确认。

生成 74,578 tokens、采样 56.30 分钟。控制器 13 题训练、7 题校准，校准选择为 6 STOP / 1 CONTINUE；本地 CPU 复现通过。按题目聚类的 Continue−Stop 95% 探索性 bootstrap 区间为 −2.5 至 +25 个百分点，样本不足以证明稳定优胜。32 项测试通过，源码与 b593857 指纹相符。

数据/模型见 artifacts/long20-v2-20261109，详细含义和改进顺序见 [第二轮对比报告](PILOT_20_V2_RESULTS.md)。两台 VM 均 TERMINATED、临时 Router/NAT 和导出服务关闭；两块启动盘保留。累计成本保守估计低于 3 美元，最终账单未核实。没有启动额外收费实验。

## 2026-11-08：围绕论文目标准备准确率—成本与训练摊销分析

用户明确最终目标为准确率提升与推理/训练计算的取舍。新增 `voc_controller tradeoff` 本地分析命令，不增加 GPU 用量：严格复用并验证现有 20 题配对数据，完整计入共享 checkpoint、提供固定动作规则与随机混合上包络、题目级配对 bootstrap、九个 λ 的控制器训练，以及一次性标签成本的 token 摊销情景。

20 题固定规则的准确率/每题全生成 tokens 分别为 Stop 75%/452，Verify-else-Stop 77.5%/555.8，Continue 85%/917.75，Restart 70%/977.15。Continue−Stop 的准确率差探索性 95% 区间仍为 −2.5 至 +25 个百分点。Verify 的全体规则成绩与仅 eligible 题的成绩明确区分。

在七个已试 λ（0.025、0.05、0.1、0.15、0.2、0.25、0.4）上，保守控制器对相同 7 道校准题均选 6 Stop / 1 Continue，准确率与始终 Continue 同为 85.7%，全生成 tokens 为 536.43 对比 863.64，描述性少 37.9%。这些题被复用于校准且进行过成本权重扫描，不是独立测试证据。λ=0.1 的模型权重和校准数值在 1e-12 内复现原云端模型。

仅计 74,578 标签 tokens 且假设新题质量/节省能够复现，算术回本情景为 228 次部署；未含历史试跑、CPU 拟合、初始化和计费成本，不作为已证实的经济收益。新结果保存为 artifacts/tradeoff-dev20-20261108，含 report、CSV、9 个模型、PNG/PDF 和 SHA-256。所有输入/源代码指纹核验，37 项测试通过，图表已视觉检查。CSV 导出统一 LF 行尾以通过版本库格式检查。

新增 [面向论文的研究计划](TRADEOFF_RESEARCH_PLAN.md)，明确动作质量、标签规模/噪声、真正的预算语义、独立曲线、消融与泛化阶段，以及基于官方 arXiv 摘要核查的相关工作差异。尤其 CaRT、Learning What to Skip、Value-Conditioned Proposal Acquisition 已涉及反事实终止/组件干预/多动作成本价值，不能用笼统的“首次反事实多动作控制”宣称创新。

下一阶段需要在新题验证收益。基础模型继续冻结 Qwen3-0.6B；以当前速度经验外推，100 题、4 次重复、单 checkpoint 的标签采样约需单张 T4 9–10 小时，200 题约 18–20 小时；不是时间上限或价格承诺，额外 checkpoint 与重试会增加需求。累计 5 美元限制未放宽，账单未核实，本阶段未恢复云端实例。

用户要求每阶段及时保存，并倾向每天约五次有实质内容的提交。本次按功能/测试、结果与绘图、导出格式修正、研究文档分别提交并 push 至 `panfeng-jiang`。后续按真实、连贯的改动持续记录到该分支。

## 新增 5 美元轮次：30 道未见题的冻结策略比较（运行中）

用户新增授权本轮 5 美元，持续推进准确率—成本研究。优先验证独立收益，未直接启动 100–200 题的长时间训练采样。预先提交 [30 题协议](COMPARE30_PROTOCOL.md) 与比较代码，commit `56b307b`；模型固定为已有 λ=0、0.1、0.8 的保守控制器，配置、数据快照、test split 与 seed 在看到本轮答案/分数前固定。

新增 `compare` / `summarize-comparison`：每题先保存所有冻结策略的选择，再生成共享的配对动作结果；对训练/校准重叠在模型加载前拒绝，比较目录不能通过训练入口。成本包含共享前缀、eligibility 和同 VM 的控制器耗时，重复结果按题目聚合。缺失/错误运行不能静默产生最终曲线。

源代码包 SHA-256 `089504a1ca6d46712774901c1e9ccc8559be95ada0ae9f40f5a9db1e3158a94d` 在 Cloud Shell 校验通过。教育账单账户连接正确，两台旧 VM 初始均 TERMINATED。账单与 live-cost 报告尚未完整反映 Compute Engine，未将 $0 解释成免费。恢复同一台 us-east4-a T4 Spot；云端和本地均通过 38 项测试，已开始真实采样。此记录时完成 3 题/18 rollout，运行错误为 0，不记录中途准确率或声称最终提升。

新增 `scripts/plot_comparison.py`，双面板展示 token 成本和含控制器的实测延迟，导出 PNG/PDF/SVG 与带配对区间的统计 JSON/CSV。布局已用明确标记为非实验的 fixture 视觉检查；图表与评估准确率区间自动核对，最终图等待完整真实结果。

运行保护为采样 150 分钟、OS 170 分钟备用关机、云端 180 分钟 STOP，退出复制结果并清理临时 Router/NAT。保守规划本轮最多 3 小时 × 1 美元/小时，另预留 2 美元覆盖网络/存储；这是时间限制与规划，不是实时账单硬封顶。尚未记录本轮完成或最终费用。

用户进一步说明提交以持续的实质进展为主，工作日平均约五条，无需刻意拆分；所有阶段仍保存到自己的 `panfeng-jiang` 分支。

### 运行期间的成本统计复核

新增“配对平均耗时差应等于两策略均值之差”的回归检查，发现并修正 summarize 中的统计顺序问题：Stop 相对 Continue 的耗时差在 Continue 尚未计入共同 eligibility 开销前计算，出现微小偏差。现在先对全部策略计入开销，再计算任何配对差。38 项测试通过。增加后处理源文件 SHA-256；模型权重、选择过程与运行中的生成代码不变。下载后保留原云端 summary，使用修正版从原始记录重算最终报告并标记后处理版本。

### 首轮结束与训练投入对照准备（仍未解封测试分数）

已核验首轮 manifest 为 complete，30 states / 196 rollouts，checkpoint/rollout 错误均为 0，两个实例均 TERMINATED。原始结果在 Cloud Shell `outputs/gcp-compare30-20261109T024659Z/results.tar.gz`。只查看完成状态、计数与代码指纹，尚未读取准确率。

原始总体 source 指纹 `ac6185b614cffab2030428a499f438dc522280726bd263039e28f078c6472892` 与 Git 代码指纹不同，审计确认来自 Mac tar 携带的 `._*.py` AppleDouble 元数据文件。排除这些非执行文件后，实际 Python 文件的规范化指纹为 `82001cd512e561e3ca2f076bc2c8fa4391b6aa4248846e733fafc6ca9b45a208`，与冻结 commit `56b307b` 完全一致。后续 source tar 排除元数据，部署前将旧包目录重命名保留，再展开干净代码，避免残留元数据继续影响指纹。

在查看任何测试答案/分数前已登记 [训练投入对照](REPEAT_INVESTMENT_PROTOCOL.md)，同一新增 5 美元内按真实剩余时间选择增加到 4 或 3 次训练重复，不改变 20 个训练前缀、基础模型、特征或算法。两次 GPU 累计最多 3 小时，第二次最多 90 分钟。控制器训练完成后先封存对 30 个测试状态的选择，再读取动作结果；该补充为离线动作表重放，不冒充原始三模型的在线选择协议。

本地带绘图依赖环境中 40 项测试通过，包括前缀/原始文件不变、重复次数扩展、禁止读取不存在的测试结果文件仍能封存选择、封存指纹篡改检测与同预算混合上包络检查。重复采样尚未开始，不能宣称其带来收益。

## 2026-11-09：独立比较、训练投入对照和云端收尾完成

30 道新 GSM8K test 问题完成 196 条真实配对 rollout；同一批 20 道训练/校准题额外采样 130 条，扩为 260 条 / 每动作 4 次，原始 token 前缀和旧结果完整保留。两轮退出码 0、运行错误 0。补充控制器使用固定 λ=.1；模型和 30 题选择封存后，仅读取其 metadata，将指纹先以 `fc4d026` push，再解封分数。

原评分下，Continue 71.67% / 939.55 tokens；旧 λ=.1 为 61.67% / 661.17；四次训练重复模型 63.33% / 664.10。新模型省 29.32% tokens，但低 8.33 个百分点；原评分同预算固定混合差为 −.38 个百分点，区间跨零，未证实前沿优势。全部三个旧 λ、补充模型及四种固定规则均归档，没有只展示较好的点。

人工检查 invalid_answer 后发现严格 numeric 评分拒绝货币符号与完整算式。新增独立、明确标为解封后敏感性分析的审计程序，用固定版本官方 gold 核对并复现原 196 条评分，统一复核全部输出：五条解析状态变化，其中四条正确答案恢复；错误的 $3 仍错，单位问题和触顶不自动修正。原 grader、标签与所有动作不变。复核后 Continue 73.33%、旧 λ=.1 66.67%、新模型 68.33%；新模型同预算差 +1.60 个百分点，探索性区间 −2.95 至 +4.48，仍未证明收益。

新增 69,764 训练 tokens、50.31 分钟 T4 采样、.572 秒 CPU 拟合。两个 λ=.1 模型仅在一题从 Verify 改为 Continue，带来 1.67 个百分点均值变化，区间 0–5；没有证实训练成本回本。只计 token 效用的 416 次摊销情景明确为条件算术，不能当作美元 ROI。Verify 可用于 8 个测试状态，16 次算式检查均为真，同状态 Continue 16/16、Verify 15/16，仍未展示纠错价值。

本地 CPU 重拟合新模型的整个 artifact 数值最大差 `6.66e-16`；全部 120 个记录的控制器选择复现。42 项测试通过。新增只读完整性审计、评分格式审计、保存预测的价值/排序/oracle 诊断，以及正式 PNG/PDF/SVG 的部署成本与训练投入双图。图上注明原严格评分，后验格式复核单列。详见 [完整结果及下一步](TRADEOFF_TEST30_RESULTS.md)。

两轮 GPU 活跃时间共 8,947.474 秒（约 2 小时 29 分钟），低于同一新增 5 美元轮次的累计 3 小时保护；两台实例最终均 TERMINATED，临时 Router/NAT 删除，下载 HTTP 服务关闭，临时浏览器页关闭。两块 100GB 启动盘保留，仍有存储费；最终账单滞后，没有声称实际费用为零或账单已严格封顶。脱敏运行来源与停止状态在 artifacts/compare30-20261109/cloud；金融/完整实例私有记录未上传为研究结果。

成果在 artifacts/compare30-20261109、artifacts/repeat4-investment-20261109，继续保存到自己的 panfeng-jiang 分支。下一轮应先固定评分协议、增加不同训练题、改善可见状态特征、补齐 confidence/meta 基线，并另取未见题验证；当前 30 题已解封，不能用于修改后继续宣称盲测。建议下一批 50 训练/校准 + 50 新测试仍用冻结 .6B 和单张 T4，按当前顺序流程约需 7–8 GPU 小时；10 美元仅是保守规划额度，不是新授权或价格承诺。本轮没有启动第三次 GPU 任务。

## 当晚继续：新控制器与明确的推理成本取舍（准备运行）

用户明确授权继续训练评测，先给10美元，后将项目累计上限扩为20美元，并强调主图必须体现同成本更准/同正确率更省。先把此前两轮按最高10美元预留，本轮仍按10美元、单T4累计8小时＋网络/磁盘缓冲规划，不以抵扣后的零账单作免费依据。

已提交 `076ee60` 的版本化 numeric_v2 评分与50个新训练/校准、50个新测试问题；旧260条训练标签在新规则下逐条一致。`cef35f4` 新增配对正确率增益/成本ridge头、仅训练集学习的前缀文本特征、校准选择的固定规则回退及confidence/同数据Legacy对照。旧20题上的原型CPU拟合已完成，只是实现检查，不是新独立收益。

`b5ddde5` 新增隔离vLLM兼容性探测、训练标签批处理、单请求评测与额外调用完整记账的SelfAssess基线。当前50项本地测试通过。后又在未采样前准备100个新训练/校准和200个新测试的较大题库；只按后端兼容性、实测速率及剩余时间决定实际规模，不按答案表现决定。

详细预设方法、数据、统计与成本保护见 [GAIN_STUDY_PROTOCOL.md](GAIN_STUDY_PROTOCOL.md)。目前尚未启动本轮GPU，也没有新的准确率或前沿改善结论。主可视化将包括原成本—正确率前沿、同预算优势零线图和同正确率成本节省图；训练成本单列。

### 运行中：环境修复、采集与绘图实现

首次尝试因引擎子进程找不到 ninja 失败，回退HF采样在4个状态、22条rollout后中断。该不完整集合完整保留，不用于正式拟合/报告。正常复制结果、停止GPU、删除NAT后，以 `52048ba` 修复venv PATH及ninja依赖，再在新的隔离目录运行。重试ledger扣除先前真实GPU时间1161秒，再留120秒安全余量，本次云端自动STOP最多27519秒；没有重置累计8小时限额。

2026-11-09 08:10:40 UTC，隔离vLLM兼容性检查成功（210.54秒，玩具题，仅兼容性而非准确率）。随后云端50项离线测试通过，08:10:42 UTC开始100个新训练/校准题、每合法动作4次的批处理标签采集。基础模型与完整4096-token答案协议不变。尚未生成新测试成绩，不能声称前沿改善。

新增 `scripts/plot_gain_study.py`：保留全部策略点，比较所有非GainCost基线的混合上包络；同预算正确率差、60/70/80%同质量最小成本、token与单请求秒数双口径；20,000次共同题目bootstrap、问题排序与官方配对区间核对、完整self-assessment额外成本。不可行重采样不被丢弃，任何不可行使区间缺失并记录可行比例。混合权重是测试样本估计的探索性诊断，不冒称预先选择的在线部署策略。实现已用明确标记的fixture进行视觉检查；52项本地测试通过。

用户确认：今天（2026-11-09，America/New_York）完成后照常commit/push，历史9条不改写；从明天2026-11-10起每天恰好5次有实质内容的提交，均在自己的 `panfeng-jiang` 分支。不得以空提交、改写时间或虚构成果补数量。

### 采集期间：论文方法与独立审计

新增只读 `audit_gain_study.py`，用于完整下载后核对官方pinned parquet评分、token账本、配对seed、训练/测试去重、冻结模型/config指纹，以及保存动作和预测的CPU复现。新增 `diagnose_gain_study.py`，报告保存价值/排序误差、正确口径的相对风险宽度残差、同rollout乐观oracle与留一重复评分诊断；后者不是可部署oracle或必然上界。两项针对评分篡改、token账本和跨重复选择的测试通过。它们不改变运行中的推理或模型选择。

新增 [PAPER_DRAFT.md](PAPER_DRAFT.md) 英文方法初稿，核对三篇原论文并说明各自已涉及效率/预算；将当前方法定位为冻结solver下的单决策、同前缀动作增益/成本学习，明确Stop仍然回答、单次SelfAssess不冒称CoT2-Meta复现，以及尚缺的多预算、多步、MATH-500和消融证据。结果段等待真实审计，不预填优势或发表结论。

前次工程尝试的原始包已下载并核对 SHA-256 `0390a96806e8453e427b6193435a13b3067406969bd38c7a8586a186d43a601b`；4 states / 22 rollouts / interrupted 状态与原始日志完整保存在 `artifacts/gain-study-20261109/interrupted-first-attempt`，带独立文件指纹清单，不进入正式拟合/统计。临时导出HTTP服务已按自己的PID停止，并核实8080无监听。新运行的实际pip依赖版本另存入云端结果目录以供复现。

### 训练完成与预解封封存

100个新题完成1292条配对采样，运行/检查点错误均0；70个拟合题、30个校准题，采集707278生成tokens。采集进程总时长3326.99秒（manifest实际采集段3307.69秒）；CPU拟合25.98秒。18个新模型本地重拟合完成，整个artifact非数值字段相同，最大数值差1.21e-14；官方pinned训练gold逐条复现1292条评分和token账本。19个冻结模型（含旧20题迁移模型）、config、SelfAssess与题目成员SHA已封存。

主测试按预设规则冻结为50题、24策略点：实测prefix44.15 tokens/s、保守规划26.49 tokens/s，09:06:36 UTC开始。训练/模型包下载SHA `dd8469f1141ee0fed15010b773ff9173ac8a059a187e4879bd2fd8151dedb101` 校验通过，当前没有下载/查看任何测试成绩。

在保持50题主终点和全部冻结策略不变的前提下，登记上述预解封补充增样计划；仅按主测试wall_s和剩余同一8小时预算选额外150/100/50题，无可行规模则不启动。成员来自原bank未用150题，ID预先封存；原50题必须另报，合并仅为补充，不以更好分数替换主结果。计划与代码继续先push，再运行/解封。

训练与封存已以 `0c140fa` 上传；默认models忽略规则随后改为只允许该研究的轻量JSON归档，以 `2efd43d` 保存19个模型和registry，基础LLM权重仍忽略。补充运行器使用原模型字节，不安装新模型、不拟合；预算规划器只读取主实验压缩包中4个指定metadata JSON成员，禁止读取states/rollouts/summary的测试验证了这一点。补充新VM仍先验证旧VM已停止/NAT为空，扣除所有已用机时，并设置剩余时限的云端STOP和客体截止；不足完整规模则在创建收费资源前退出。

补充工程实现后56项本地测试通过，Bash语法和Python编译检查通过。新Cloud Shell源码使用独立目录，通过 `VOC_CLOUD_WORKSPACE` 指定，避免覆盖尚在运行的主实验launcher文件；新VM侧也使用独立时间戳目录。训练与推理核心包未修改，规范化SHA仍为6942cb5a…dfe7。补充实际规模与能否运行仍等待主评测结束后的时间/状态核对，不预报其完成或收益。

补充部署源码9a68186已上传，包SHA7523eb36e7111e3765d56acd172c52378ee901d45578548cc1586dfbc3432036，两侧一致；仅展开到独立Cloud Shell目录，没有启动第二台GPU或补充任务。另新增后处理合并工具，要求两份结果完整、同模型/评分/推理协议且题目不重叠；逐字节拼接原始JSONL，原文件保持不变，衍生manifest标为补充，写完之前状态为building。图中加入Primary/Supplementary/Pooled角色和每动作重复数，不能把合并分析重标为主终点。fixture图经视觉检查、SVG XML检查通过，不作为实验图上传。

主评测仍未解封时，新增CPU-only CountsOnly/NoVerify两个λ=.1变体，仍只用原70/30题与相同calibration网格；模型与来源指纹在 ablation-models 下。100个训练/校准状态检查通过，NoVerify无法选择Verify，CountsOnly确为counts encoder。后续须在缺少rollouts/summary的states-only目录先封存动作并提交SHA，再做补充离线token对比；不改变24个在线模型，不把本地CPU时间画成VM部署延迟，不宣称补齐多预算或反事实监督量消融。拟合没有增加GPU采样。

补充消融分析脚本按每个原始cohort校验states/choices/model指纹，汇总时要求相同冻结协议和题目去重；输出只含准确率、全生成tokens、λ=.1效用和本地CPUdispatch单列。新增验证用99秒本地dispatch的fixture确认它不会被混进VM延迟，并检查前缀tokens与效用/1024单位。实际消融重放仍等待各cohort的states-only封存提交，尚无测试收益结论。

### 主评测生成完成，盲态补充100题已运行

原50题完整完成336条rollout，checkpoint/runtime错误均0，comparison wall 4785.26秒、外层阶段4814.39秒。原始压缩包已下载并验证SHA `7ac40e3891a4e80a71fa03b5c8c78f77a36a60f182766b737fbb294d53a3254e`；只提取manifest和causal states及结束metadata，**没有提取/读取rollouts或summary**。950个已保存的模型动作及50次SelfAssess解析全部复现，预测数值最大差3.41e-13。两个消融各50题选择已在缺少动作结果文件的目录中封存，SHA见 PRIMARY_ABLATION_CHOICE_SEAL.json；仍未计算测试成绩。

主VM正常停止、临时NAT删除后，按预登记规则只读取4个metadata成员。主会话实际8489.355秒；连同之前中断尝试，向上取整累计9651秒。剩余云端guard为19029秒，按公式13763秒可容纳额外100题，而150不满足保守条件。新隔离目录的补充100题于10:31:06 UTC开始，不重新拟合，19个模型原字节及SelfAssess配置均未变。云端STOP仍是同一累计8小时剩余额度，客体截止约15:37 UTC。旧50题单列，最终150题合并只作补充。原始完整实例记录保留在本地ignored outputs，Git只保存脱敏资源/时间元数据。

新增 [CPU复现指南](GAIN_STUDY_REPRODUCIBILITY.md)，给出固定版本官方gold、只读审计、原始数据与分析副本分离、主/补充/合并曲线及两项封存消融的具体命令。指南明确20,000次题目bootstrap、不可达目标N/A、混合权重的探索性性质、训练费用和部署费用分开，以及局部CPU dispatch不能冒充VM延迟。该文档不启动收费资源；实际结果仍待补充评测结束后统一解封。

补充采样等待期间核对新的原始论文，新增 [相关工作定位审计](RELATED_WORK_AUDIT.md)。SURE-Act 与同状态反事实分支、冻结agent、结果回归/排序十分接近；MetaCtrl 已训练冻结reasoner的多步控制器；Conformal Thinking 的风险保证不能与本项目经验残差宽度混同。英文方法稿补入这些来源，不再把“冻结模型＋控制器”或成本—正确率目标本身作为创新。下一轮还需 question-only / 同题多前缀控制，区分难度路由与推理状态信息。该文献更新未查看测试结果、未修改运行协议、未增加付费实验。

新增只读训练标签噪声诊断，仅分析完整100题/1292条训练采样，程序在读取结果前拒绝compare manifest。按题内4次重复计算动作差均值的样本方差，并与同边际方差的假设独立采样公式对比；没有额外生成unpaired实验。λ=.1效用方差比为Continue1.047、Restart.931、Verify约1.000（23个合法状态），因此不宣称“同seed一定降方差”。结果分别列70/30划分，原始JSON和 [诊断说明](GAIN_TRAINING_DIAGNOSTICS.md) 已保存；两个测试覆盖正/负协方差和盲测文件拒读。没有改变控制器或读取任何测试成绩。

解封前绘图复核修正一个边界情况：探索性bootstrap百分位区间不一定包含点估计，原先非负error长度裁剪可能把端点画到点估计上。现在将真实区间以其中点绘制、点估计另画，保留实际上下界，不修改统计值。区间低于/包含/高于点估计的独立fixture经视觉检查；三种完整fixture图重新渲染，SVG XML通过。fixture仍明确水印、留在ignored outputs，不当作实验结果上传。

### 补充100题完成，最后一次预解封选择封存

补充100题完成642条配对rollout，checkpoint/runtime错误均0，comparison wall 8474.93秒，外层含加载阶段8625.81秒。原始包SHA `42ad6e70e2402eb4bdf2939c935790889c26305e4f5304860b5d282714eef7df` 与云端一致，私有来源包单独保留。仍只提取manifest和causal states，主/补充两组rollouts与summary文件均不存在于本地正式归档目录。两个补充消融各100个动作已封存，指纹见 SUPPLEMENTARY_ABLATION_CHOICE_SEAL.json；这些文件须先commit/push，再解封全部测试动作结果。模型与部署源码未变。

已在Cloud Shell重新查询确认两台VM均TERMINATED、Router列表为空、HTTP下载端口8080无监听；临时预览和账单标签页关闭。基础启动盘保留，仍有存储费。账单会滞后，先前约0.59美元的页面金额不是最终完整费用；最后账单页面会话已过期，没有以其作为预算重置或免费依据。之后的审计与绘图仅在本地CPU上进行。

### 解封、完整审计与实际曲线完成

补充选择封存 `fc313e800cb2b2198dd18323e497cd82c70a2cc4` 已push并核对远端SHA，13:00:51 UTC才开始完整解压。主评测39个已暂存文件、补充2个暂存文件逐字节保持一致。只读审计全部通过：1292条训练、336条主测试、642条补充测试的官方gold/评分及token账本复现，2850个保存的轻量控制器选择复现，模型/config/成员/seeds指纹一致。原始summary保留，20,000次题目bootstrap在分析副本上运行。

主50题λ=.1为61% /1008.09 tokens /23.02秒，Continue66% /977.93 /22.30秒；同预算全基线差−6.00个百分点，探索性区间−15.00至−.89。主要同数据Legacy的配对效用差−.09091，区间−.17879至−.01184。没有改善主前沿。

补充100题λ=.1为70% /1004.27 tokens；合并150题为67% /1005.54，Continue为68.33% /933.42。合并λ=0为69% /962.80，其同预算全基线差+.67个百分点、区间−4.67至+3.59，未证实可靠优势，不能替换预设主要λ。60%同质量目标成本节省0%；合并70/80%不可达。补充100题单独70%目标的样本混合节省7.31%，但重采样联合可行率只有62.005%，未提供区间，也不能作为稳健赢家结论。

三组各24点的tokens/solo latency/同质量PNG、PDF、SVG共九幅正式图已保存并视觉检查，SVG XML通过。修正近邻λ文字位置只影响版式，不抖动实际点、不改变统计值。CountsOnly/NoVerify按事前封存选择完成三组离线token重放，本地CPU dispatch单列。共39个Verify合法测试状态，仅一个错误算式状态，Continue与Verify在该状态均正确；尚无可靠纠错收益。978条测试中21条invalid、3条答案触顶均保留，没有解封后改评分。

补充会话真实GPU分配8739.843秒；累计向上取整18391秒（5.11小时）包含失败尝试。按此前10美元预留＋1美元/小时＋2美元缓冲，保守规划总额17.11美元，低于20美元规划限额；不是最终账单保证，保留盘费用继续。完成数据已归档到本分支，报告、英文稿和主README继续同步。
