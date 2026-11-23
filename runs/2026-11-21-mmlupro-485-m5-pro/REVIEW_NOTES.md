# 代码审查问题清单（2026-11-23，项目 AI）

审查范围：本运行目录里当前候选和独立验收用到的脚本，以及运行包 `panfeng-action-training-phase1.zip` 里的基础代码。策略本体中只在本机运行时里的部分（`~/Library/Application Support/VoC Runtime/project`）无法接入，未审。冻结脚本不改原字节；下列问题在新版本里修正，旧结果照原样保留。

| # | 位置 | 问题 | 影响 | 建议 |
|---|---|---|---|---|
| 1 | `fit_conservative_stop_budget.py:33,41` | 阈值是在 5 折留出预测的分数分布上取的分位数，但迁移时用的是全量重训模型打分，`apply(ds,pred,c)`。两个模型的分数尺度不同，冻结的 cut 在全量模型上不一定还是"最低 2%"。 | stop-value-121eec902f46 的 175 题回放中，实际触发的比例可能偏离设计。 | 冻结时记录分位数而不是绝对分数，迁移时在全量模型的训练分数上换算阈值；或者对留出模型集成打分。 |
| 2 | `check_conservative_stop_transfer.py:60` | "前两次查询"的输入按 `2×len(题面 token)` 近似，不含提示模板和对话格式。 | 含输入总量会少算，量级约为每题几十个 token。 | 用实际提交的 token 序列长度计费，与 `at_cap` 的计法一致。 |
| 3 | `mmlupro_fresh_confirmation.py:52` | 开发门槛设在恰好 +0.10 个百分点、50% 节省时就放行，没有余量。 | 按 independent-power/POWER.txt，开发上刚好擦线的候选在 179–223 题主集上两种子同时过线的概率约为 50%。 | 开发筛选要求节省 ≥55%，并以准确率提升的配对下界或期望提升 ≥2 个百分点为准；独立主集按功效定题量。 |
| 4 | `mmlu-next-action-training/panfeng-action-training-phase1.zip:run.sh:7` | 写死 `CUDA_VISIBLE_DEVICES=0`；01:21 排表诊断判定 GPU0 卡级异常。 | 若直接重启 128 题动作训练，会跑在坏卡上。 | 改为 1。新任务 signal-acquisition 已固定为 GPU1。 |
| 5 | 运行目录结构 | 单个目录下有 565 个一次性脚本，实验目录最深嵌套 20 层；策略核心在仓库外的运行时里，运行时代码只靠哈希登记。 | 审查和复现成本高；路径过长，接近部分工具的限制。 | 把计费、读出、门槛判定抽成一个带测试的公共模块；新实验目录用平铺加登记文件，不再继续嵌套。 |
| 6 | 全部脚本 | 普遍用单字母变量、一行多条语句。 | 不利于审查。 | 新代码按常规风格书写，旧脚本不动。 |
| 7 | `gpu_queue.py`（research-station） | VoC 项目名写成 "KKM Generative AI"。 | 排表显示错误。 | 已改为 "LLM Generative AI（VoC）"；研究站服务副本需运行 `install_local.py` 才会更新。 |
| 8 | 成本预测（`INDEPENDENT_COST_REPORT.json`） | 406 题主集的批次生成量预测偏高 27%–51%，策略因此多省了生成、少答对了题。 | 种子 103303 的准确率未过门槛，部分可能源于此。 | 用已曝光的 406／847 数据重新校准预测器，或者改为按已花费的实际 token 做在线预算控制，不依赖事前预测。 |

已核对、无问题的部分：`log_scores` 与 `token_scores` 只做一次预填充再分叉 KV 缓存，"上下文只计一次"与实际算力一致；`mmlupro_fresh_confirmation.py` 会拒绝在已失败的同一权重和运行时组合上重跑独立验收；signal-acquisition 的生成循环去掉记录代码后与 `torch_voc_backend.py` 逐行一致。
