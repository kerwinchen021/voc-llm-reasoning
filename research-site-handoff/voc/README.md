# VoC 本地研究站交接

[项目首页预览](index.html) 可以直接用本机浏览器打开。历史列表可按关键词和类别筛选，按最后编辑或首次发布／发现排序。置顶内容包括最新独立复验、当期论文和项目流程图。首页保留 Notion 的研究、实验、代码、数据和协调用途导航。

| 文件 | 用途 |
| --- | --- |
| [manifest.json](manifest.json) | 全量记录和版本、结果、时间、归档路径、原始来源 |
| [homepage.json](homepage.json) | 首页进度、最新独立结果、图表、论文版本及导航 |
| [integration.json](integration.json) | 中央研究站的导入入口和访问要求 |
| [gaps.json](gaps.json) | 缺少本地原件、时间或运行环境的记录 |
| `assets/` | 已取回的 PDF、图表、报告、实验审计及可编辑论文源码 |
| `sources/` | 重建目录使用的来源记录和归档核验回执 |

## 时间和结果口径

纽约时间是默认展示时区。带时刻的记录保留 ISO 8601 时区偏移，只核实到某一天时使用日期字段。首次发布未知时可按首次发现排序，页面会明确标出该日期口径。历史实验保留原始比较基线和选择说明。完整生成 token、总 token 与实测耗时是不同字段，使用时按各实验原口径判断。

## 可播放结果

数值选项换序回放为 `assets/replays/option-order/index.html`。在已授权的基础运行时将 R 加入 PYTHONPATH，运行 `build_option_order_replay.py "$R"`，可从两个真实模型的哈希回执重建 160 道作者留出题。网址沿用受所有者登录保护的站内资产路由。

流程型或随时间展开的结果在认证后的项目首页提供回放或视频。将原文本、读数、图中位置和实际对照同步到同一个记录位置。播放可暂停、可拖动，回放速度与实验实测时间分别标明。原始批次、模型输出和统计口径保留在源审计中，不填造未观测的帧。投影形式、指标读出和插值方法随图说明；三维流形保留可拖动旋转、缩放的交互原件。静态论文用图及历史版本独立保留。

首个入口是 477 道 MMLU-Pro 中 Original70 与固定 v60 的同题实测回放，覆盖 120 批和 954 个题目与种子配对。使用 `build_477_replay.py` 复核源哈希、按批对齐两个策略、输出自包含网页；脚本可在 477 题交接运行环境中执行，依次给出运行目录、模板文件和目标网页路径。累积图使用真实批次阶梯，两条策略的实测耗时在各自运行窗口记录。

## 导入与更新

中央站从 `manifest.json` 导入，项目 ID 为 `voc`。应在校验本人会话后提供首页、数据和全部本地资产。资产路由只接受清单列出的路径，并验证实际文件路径位于 `assets/` 内。源回执、模板和构建脚本供本机维护。

将新增证据保存到本目录的 `sources/` 或来源约定路径，执行 `python3 build_inventory.py`。若新交接包有补充图表或报告，可提供 `--extracted`、`--manuscript` 和 `--handoff` 目录。本机预览会随 JSON 重新生成。原始 Notion、OneDrive 和私有评审站继续作为各自来源，由原有权限管理。

`sources/work-status.json` 用于更新首页的当前工作和任务安排。修改对应任务的状态、摘要及带时区更新时间后，加 `--station-handoff` 指向中央站现有的 `research-site-handoff/` 目录执行构建，即可同步导入计数和任务状态。

自然终答训练回放条目为 `voc-replay-native-answer`。构建器使用 47 道题的两种子原始回执、固定 tokenizer、购买规则哈希以及四个截断位置，离线输出到 `assets/replays/native-answer/index.html`。使用项目根目录 [模型版本记录](../../MODEL_UPDATES.md) 中的 R、D 与 PYTHONPATH，在审计环境运行 `build_native_answer_replay.py`，三个参数依次为运行目录、此目录的 `native-answer-replay.template.html`、该索引 HTML 的绝对路径。回放沿用中央站所有者登录。实验首页和清单通过本目录已有的 build_inventory.py 刷新。

预算分配回放条目为 `voc-replay-abstention-budget`，包含 32 道前瞻开发题、两个种子与四种真实策略。用相同审计环境执行 `build_budget_replay.py`，参数依次是运行根目录、本目录的 `budget-replay.template.html`、`assets/replays/abstention-budget/index.html`。构建器核实 32 份回执的 SHA-256，并将 256 份输出逐一与分种子汇总核对。本人登录后可在首页播放或逐题查看原文、决策、费用及整批耗时。

351 题预算回放 `voc-replay-mixed-budget` 在同题同种子同步显示三个预算位置的原生原文、作答、费用和完整原版。用相同审计环境运行 `build_mixed_budget_replay.py`，三个参数分别为运行根目录、本目录的 `mixed-budget-replay.template.html` 与 `assets/replays/mixed-budget/index.html` 的绝对路径。构建器核对两个种子、四个条件的全部汇总及输入回执哈希。

冻结策略的 175 道迁移诊断回放为 `voc-replay-calibrated`。在运行时执行 `build_reserved_numeric_replay.py "$R"` 可核对原始回执并重建候选、Original70、校正分数和两项账单。另有 351 道开发题的短算式对照 `voc-replay-expression`，由 `audit_expression_routes.py "$R"` 重建，展示早期固定 448 策略的历史账单。程序分支重复加框的折算修正见同条实验的 `EMISSION_AUDIT.json`。两份回放均从本机站登录后访问。
