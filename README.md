# VoC · Compute-Optimal Stochastic Metareasoning

本项目研究推理模型在什么状态下值得停止、续写、复核或重算，并用同题同种子的实测正确率、token 和墙钟时间检验选择。当前模型为 Qwen3-0.6B。

**接手先读 [HANDOFF.md](HANDOFF.md)**。其中有验收标准、证据分级、数据与环境、可直接执行的复审命令、GPU 排期和下一步。项目维护规则见 [AGENTS.md](AGENTS.md)。 新 AI 可直接复制[可转发的接手指令](AI_HANDOFF_PROMPT.md)。

- [逐数值核验的 175 题开发结果](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/option-adapter/verifier/evaluation/AUDIT.json) · [完整分批与双种子耗时](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/option-adapter/verifier/live-math16/RECONCILED.json) · [本版模型、代码、回放与环境](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/native-reserve/REVIEW.json)
- [270 道不同题族训练后的冻结结果](MODEL_UPDATES.md) · [351 题迁移回执](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/TRANSFER.json)
- [351 道开发题的程序分流、双种子准确率与费用](MODEL_UPDATES.md) · [按题审计](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/SOURCE.json)
- [32 道新开发题的双种子预算实跑](MODEL_UPDATES.md) · [逐题对照四种策略](http://127.0.0.1:8187/assets/voc/replays/abstention-budget/index.html)
- [四动作 Q、训练去重与分种子实测](MODEL_UPDATES.md)
- [143 题训练的新 Q、四组双种子实跑与复审](MODEL_UPDATES.md)
- [自然终答与数值读出 · 模型、代码与实测记录](MODEL_UPDATES.md) · [47 道题逐题回放](http://127.0.0.1:8187/assets/voc/replays/native-answer/index.html)
- [47 题配对训练与 ARC 双种子同期整策略验证](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/live/VERIFIED.json) · [运行与费用的逐题记录](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/AUDIT.json)
- [112 条预算策略实跑](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/original-stream-review/reuse-live/VERIFIED.json) · [配对标准误](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/original-stream-review/gain-replicates/AUDIT.json) · [同配置留题重训](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/original-stream-review/gain-replicates/REFIT.json)
- [短续写终答的 170 题留折与改选记录](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/RESUME16_FINAL_SOURCE.json)
- [170 题 Q 的训练消融](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/ABLATIONS.json) · [三组开发题的整策略回执](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/live)
- [实验与决策日志](runs/2026-11-21-mmlupro-485-m5-pro/LOCAL_REPRODUCTION.md)
- [20 页论文阅读稿](output/pdf/compute-optimal-stochastic-metareasoning-20p.pdf) · [对应源码](output/pdf/compute-optimal-stochastic-metareasoning-20p-source.zip)
- [本人登录的本机研究站](http://127.0.0.1:8187/) · [VoC 内容索引与更新说明](research-site-handoff/voc/README.md)
- [Notion 研究工作台](https://app.notion.com/p/418dffaee8d881169c97e138ff6f741e) · [三个项目共用的 GPU 排期](https://app.notion.com/p/41fdffaee8d8810283eff4c634da9e06)

每次模型更新的 Notion、网页、模型和代码记录见 [模型更新记录](MODEL_UPDATES.md)。
