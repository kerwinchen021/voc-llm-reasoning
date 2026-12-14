# VoC 逐 token 停止控制器（Panfeng-Final）

冻结的 LLM 先短暂思考，然后逐 token 写推理（CoT）。在每个 token 处，控制器读取前向计算已经算出的内部信号，决定“现在停下交卷”还是“继续写”。目标是准确率不低于原方法，同时 token 少很多。

![方法流程图](figures/voc_pipeline_figure1.png)

本分支只放**一个版本**：两动作（STOP / CONTINUE）的 v68 控制器，Qwen3-0.6B，fp16。下面依次是**运行**、**评测**、**训练**和**如何优化**。

---

## 0. 环境

```bash
pip install -r requirements.txt          # torch、transformers==5.24.0、numpy、scikit-learn
```
- 运行和数据采集要用 NVIDIA GPU（0.6B 需 ≥16 GB 显存；8B 需 ≥40 GB）。
- 训练和评测只用 CPU，内存约 8 GB。

---

## 1. 运行（直接用训练好的控制器）

```bash
cd scripts
# 单题
python voc_controller.py --model Qwen/Qwen3-0.6B --weights ../model --mode balanced \
    --question "A store sells 3 pens for $2. How much do 12 pens cost?"

# 批量：每行 {"id": ..., "question": ...}
python voc_controller.py --model Qwen/Qwen3-0.6B --weights ../model --mode balanced \
    --jsonl questions.jsonl --out preds.jsonl
```

| `--mode` | λ | 含义 | 开发集（4,400 行，样本外） |
|---|---|---|---|
| `accuracy_first` | 0.05 | 准确率优先 | 43.11%，318 token |
| `balanced` | 0.2 | 平衡（主结果） | 42.89%，286 token |
| `token_first` | 0.4 | 省 token 优先 | 40.82%，232 token |

同一批题、同一张卡上，原方法 Original70 是 39.25%、725 token。

每题输出的字段：
- `answer`：方框里的答案；
- `action`：`stop`（控制器主动停下）或 `natural_end`（模型自己写完）；
- `stop_at`：在第几个推理 token 停下；
- `tokens`：思考 + 推理 + 交卷的总 token 数；
- `seconds`：耗时。

生成设置固定如下（换模型时也照此执行）：
- 提示：`Solve the following mathematics problem. ... End with the final answer in \boxed{}.\n\nProblem:\n{question}`，聊天模板，`enable_thinking=True`，以 `<think>\n` 开头；
- 思考：≤64 个 token，采样（temperature 0.6，top-p 0.95，top-k 20）；
- 推理：贪心，≤512 个 token；
- 交卷：追加 `\n\nFinal numerical answer: \boxed{`，再贪心写 ≤16 个 token。

首次在新机器上运行，先用 `--jsonl` 跑 5 道题，确认答案能正常解析。

---

## 2. 评测

### 2.1 一条命令得到评测表
```bash
cd scripts
PCADIM=64 python train_eval.py RES_DIR ../data/original70_5090.json OUT.json   # 交叉拟合训练 + 评测（CPU，约 1 小时）
python make_table.py OUT.json --model "Qwen3-0.6B"                              # 输出 Markdown 表
```
- `RES_DIR` 是第 3 节 `collect_exits.py` 的输出。
- 当前 0.6B 的结果已经放在 `results/dev_qwen3_0.6b.json`，表格见 `results/dev_qwen3_0.6b_table.md`。

### 2.2 评测协议（所有方法都必须遵守）
1. **同一批行**：所有方法用同一个模型、同一批题、同一批种子、同一张卡、同一精度。参照方法（Original70）的逐行结果格式和 `data/original70_5090.json` 相同，即 `"panel|id|seed": [是否答对, token 数]`。
2. **token 计数**：思考 + 推理 + 交卷，以及任何检查、重来用掉的 token 都要算进去。
3. **判分**：一律用 `grader/voc_baseline/grading.py` 的 `grade_answer("\\boxed{答案}", 标准答案, grader)`。
4. **按题目交叉拟合**：题目按 sha256(`v68-fold/` + 题目 id) 分成两半，同一题的所有种子都在同一边。一半训练和选参，另一半打分，两个方向各做一次，最后合并。**不能在打分的那一半上挑参数。**
5. **三档报告**（都只在训练那一半上选）：
   - 省 token 优先：准确率 ≥ 参照时 token 最少的配置；
   - 平衡：准确率 ≥ 参照 + 0.5 个百分点时 token 最少的配置；
   - 准确率优先：token ≤ 参照时准确率最高的配置。

   `train_eval.py` 已经内置“平衡”档（表中的 `selected` 行）和固定 λ 的三档。
6. **表中的指标**：
   - 准确率（%）、平均 token；
   - 相对参照的准确率差（百分点）、节省比例；
   - 胜出格数：在“数据集 × 种子”的每一格里，准确率高 ≥ 0.1 个百分点且 token 少 ≥ 50% 的格数。
   - 正式报告时，准确率差再用按题目配对的 bootstrap 给 95% 置信区间。

### 2.3 最终论文表格的格式
- **主表**：行是各方法 × 三档；列是每个模型的准确率、token、Δ准确率、节省比例。方法包括：不早停、Original70、固定预算、s1、Dynasor、DEER、EAT、BELT、TERMINATOR、我们。
- **曲线图**：每个模型一张。横轴平均 token（对数刻度），纵轴准确率。每个方法扫自己的参数（我们扫 λ），画成一条线，三档用不同形状的点标出。
- **消融表**：特征、头、策略、交卷位置各改一项，报平衡档的结果。
- 主表用正式测试集，开发集结果放附录。正式测试集只在所有配置冻结后跑一次。

---

## 3. 训练（新模型或新数据，从零开始）

| 步骤 | 命令 | 设备 | 输出 |
|---|---|---|---|
| ① 生成基础轨迹 | `python generate_rows.py --model MODEL --cohort ../data/cohort477.jsonl:mmlupro477 --cohort ../data/cohort623.jsonl:tabmwp623 --out rows.jsonl` | GPU | `rows.jsonl`：每个题目 × 种子一行 |
| ② 每 token 强制交卷 + 采状态 | `python collect_exits.py MODEL rows.jsonl RES_DIR --sub 128` | GPU | `RES_DIR/shard_*.jsonl`、`shard_*.npy`、`pca.pt` |
| ③ 交叉拟合训练 + 评测 | `PCADIM=64 python train_eval.py RES_DIR REF.json OUT.json` | CPU | `OUT.json`（全部配置的样本外结果） |
| ④ 导出部署权重 | `PCADIM=64 python export_policy.py RES_DIR OUT.json ../model/voc_v68_controller.npz`，再把 `RES_DIR/pca.pt` 拷到 `../model/` | CPU | `model/` |
| ⑤ 运行 | 见第 1 节 | GPU | |

说明：
- **Qwen3-0.6B 不用跑 ①**：`data/rows.jsonl` 就是论文用的 4,400 行（4 个种子），直接从 ② 开始。
- **换模型**：① 和 ② 的 `--dtype` 必须一致。没有思考模式的模型，① 加 `--think 0`。② 会自动读第 L/2 和 3L/4 层。
- **REF.json**：新模型上 Original70 的逐行结果。还没有的话，先写 `-`，这时以基础轨迹本身作参照。
- **先冒烟测试**：① 加 `--limit 5`，② 加 `--smoke`。
- **大约耗时（0.6B）**：① 约 3 小时，② 约 5 小时（4090）。8B 大约是 10 倍。
- **数据**：`data/cohort*.jsonl` 是开发题（含标准答案和判分方式）。正式测试题不在本仓库里，也不能用于训练或选参。

---

## 4. 如何优化（改哪里）

控制器只有三部分，都在 `scripts/train_eval.py`：

| 想改什么 | 位置 | 说明 |
|---|---|---|
| 状态特征 | `load()` 里的 `X = np.hstack([...])` | 现在是两层 PCA 各 64 维 + 位置 + 对数概率和熵的滑动平均 + 思考长度，共 134 维。改层数在 `collect_exits.py` 的 `layers`，改维数用环境变量 `PCADIM`。 |
| 停止头 | `class Model` | 逻辑回归，估计 p(现在停下会答对)；在最近 16 个位置上取滑动平均。 |
| 策略 | `policies()` 里的 PG 段 | 逐 token 退出概率 σ(θ·[z, p̄, 1])，用精确梯度训练（Adam，300 步）；部署时取 > 0.5。 |
| 效用和 λ | 环境变量 `LAMS`（默认 `0 0.05 0.1 0.2 0.4 0.8`） | 效用 = 𝟙[答对] − λ·token/1024，λ 越大越省 token。 |
| 选配置规则 | `MARGIN`（默认 0.5 个百分点） | 平衡档要求高出参照的幅度。 |
| 交卷位置和提示 | `collect_exits.py` 的 `NUDGE`、退出点 | 例如只在行末交卷、写完当前数字再交卷。 |

改完后重跑 ③，再用 `make_table.py` 看新表。期望准确率和 token 是在每个 token 的交卷结果上**精确算出**的（`Batch.evaluate`），不需要重新生成，所以每次修改几分钟到一小时就能看到结果。

## 4.5 v70：采样式 VERIFY 实验（可选，检验“检查”动作有没有用）

问题：在某个位置让模型“检查一下”（从同一个前缀随机写几个短答案，看它们是否一致），能不能帮控制器更准地判断“现在交卷对不对”？

做法：对 `data/rows.jsonl` 的每一行 v60 轨迹，在答案里每 8 个 token 和每个行末，从同一前缀采样 K=4 个短答案（温度 0.7，≤16 token），记录答案、长度和对数概率。为了快，一行只做一次前向，所有决策点共享 KV 缓存（二维注意力掩码把后面的位置遮掉），比逐点重算快约 100 倍。

```bash
# GPU：约 40 分钟（RTX 5090，4,400 行）。先用 20 行贪心解码和 v68 的强制交卷结果核对（应 ≥99% 一致），再跑全量
cd v70 && ./run_v70.sh /path/to/Qwen3-0.6B /path/to/v70_out

# CPU：分析（需要第 ② 步 collect_exits.py 的输出 RES_DIR）
cd v70 && python analyze_v70.py RES_DIR /path/to/v70_out/v70 v70_result.json
```

分析对每个决策点构造两组特征：控制器同样的 134 维隐藏状态，以及采样信号（多数答案占比、不同答案个数、有效答案比例、样本平均对数概率、多数答案是否等于贪心交卷答案）。按题目交叉拟合逻辑回归，报告 AUC。我们的结果（`v70/v70_result_qwen3_0.6b.json`，201,467 个决策点）：

| 预测目标 | 只用隐藏状态 | 只用采样信号 | 两者合并 |
|---|---|---|---|
| 现在贪心交卷会答对 | 0.615 | 0.623 | 0.638 |
| 4 个样本的多数答案会答对 | 0.617 | 0.627 | 0.644 |

- 多数投票准确率 22.06%，贪心交卷 22.24%，几乎一样；每个点的 4 个样本平均多花 19.9 token。
- 结论：从同一前缀采样带来的新信息很少，所以四动作版本里的 VERIFY 只能用更多 token 换准确率，省不了 token。要让“检查”有用，样本需要来自不同的推理路径（独立重新求解），离线诊断里那样能把 AUC 提到约 0.70。

---

## 5. 文件

```
README.md
requirements.txt
figures/                    Figure 1（PNG / PDF）
model/                      部署权重：voc_v68_controller.npz + .json（三档 θ、标准化、停止头），pca.pt
data/rows.jsonl             Qwen3-0.6B 的 4,400 行基础轨迹（token id）
data/cohort477.jsonl        开发题：MMLU-Pro 477
data/cohort623.jsonl        开发题：TabMWP 623
data/original70_5090.json   参照方法在同一批行上的逐行结果
grader/voc_baseline/        判分
scripts/generate_rows.py    ① 基础轨迹
scripts/collect_exits.py    ② 每 token 强制交卷 + 状态 + PCA
scripts/train_eval.py       ③ 交叉拟合训练与评测
scripts/export_policy.py    ④ 导出部署权重
scripts/make_table.py       评测表
scripts/voc_controller.py   ⑤ 在线运行
results/                    Qwen3-0.6B 开发集结果和表格
v70/run_v70.sh              v70 采样式 VERIFY 数据（GPU）
v70/verify_sample_fast.py   共享前缀的快速采样实现
v70/analyze_v70.py          v70 分析：AUC 与多数投票准确率
v70/v68_check.jsonl         贪心核对用的 v68 交卷结果（20 行）
v70/v70_result_qwen3_0.6b.json  我们的 v70 分析结果
```

## 合并进来的分支（2026-12-13）

本分支在上面的 v68 交付物之外，合并了与 Panfeng 相关的两条分支的全部历史和文件：

- `panfeng-jiang`：课程项目早期开发记录（Value of Computation，Counterfactual Action-Value Learning）。原 README 见 [README_panfeng-jiang.md](README_panfeng-jiang.md)。
- `local-handoff-2026-11-23`：VoC 研究交接分支（HANDOFF、AGENTS、实验运行记录、研究站材料）。原 README 见 [README_local-handoff-2026-11-23.md](README_local-handoff-2026-11-23.md)。

两条分支除 `README.md` 和 `.gitignore` 外没有同名文件：本文件保留 Panfeng-Final 的说明，两份 `.gitignore` 取并集。
