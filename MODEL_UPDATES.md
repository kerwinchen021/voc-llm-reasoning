# 模型更新记录

从最近的版本条目开始。模型升级、替换、量化、训练、阈值或推理行为变更都要记录。每个版本用同一标识关联 Notion、研究站网页、模型和代码。保留旧记录，最新条目放在上面。

每条记录填齐下面的内容。

| 字段 | 记录内容 |
| --- | --- |
| 版本与时间 | 发布标识、纽约日期与时间、开发或正式状态、上一版本、更新原因 |
| Notion | 对应项目页或具体记录链接，以及同步的指标、结论与状态 |
| 研究站网页 | 页面、结果、可视化和可复查例子的入口，对应的版本与验证结果 |
| 模型 | 底模、权重或读出文件路径、固定 revision 和校验摘要，量化、阈值、配置及运行环境 |
| 代码 | 入口、变更文件、提交或源代码摘要、依赖锁及可执行的复现命令 |
| 验证与接手 | 同口径的前后指标、数据版本与评估范围、实际运行的命令及结果、已知限制、下一步及回退方式 |

优先使用相对路径定位本地材料，并说明命令从哪里运行。四处逐项写明已同步、待同步或无变更，附对应位置。发布状态只按已验证的事实填写。私有资源仅记录位置及所需访问权限，凭证留在原安全存储。

## 版本记录


### numeric-verifier-c7cfdfdd09c5 · 逐候选数值核验与真实分批

纽约时间 `2026-11-23T00:08:04-05:00`，开发版本。程序和算式检索先行；未解题用一个 LoRA 为每个显示的数值分别打分。最高与次高分相差至少 0.625 时直接作答，其余沿用原 Q 和冻结的终答预算。每个候选都计入完整提交输入和一次判断输出。175 道已曝光 MathQA 题，种子 101971 正确数 106→108，生成 171,190→72,350（−57.74%），含输入总量 288,308→259,663。101977 为 107→116，生成 153,158→73,194（−52.21%），总量 273,971→263,394。两个种子的点估计均达到开发门槛；准确率增益的配对 95% 区间为 −6.29 至 +8.57、−1.71 至 +12.00 个百分点。

同一策略在按旧登记抽取的 16 道 MathQA 题上与 Original70 交替整策略实跑。101971 正确数 11→7，生成 12,146→7,145，总量 22,095→25,294，52.14→24.22 秒。101977 为 10→10，生成 12,432→7,403，总量 23,354→25,543，68.70→36.73 秒。16 题每个种子各有 12 题支付核验，1 题直接作答。完整生成均未减半。175 题按相同比例重复抽 16 题 10,000 次，回放中 13.07% 的抽样在两种子同时满足正确数、生成和总量要求。 175 题有 10 道经核验直接作答。前面的程序策略、核验调用及采纳次数固定，30,000 次随机分配中有 29,720 次在两种子均与实测的生成及总 token 相差不超过 2.5%。两种子平均正确数 109.81／114.39，28.26% 的合格分配同时追平或超过实测的 108／116。只比较最后的采纳选择。

ARC-Challenge 23 题，正确数 18／18 → 17／18，核验后直接作答 0／0 题；ARC-Easy 7 题，正确数 6／7 → 6／7，核验后直接作答 0／0 题；SciQ 26 题，正确数 12／15 → 11／15，核验后直接作答 0／0 题。原换序字母 LoRA 用 2,390 道作者题训练，598 道题按题族隔开。预先抽取的 160 道留出题中原模型答对 28 道、字母 LoRA 答对 21 道；在带填充的单标签例子上，训练器的默认损失还包含第一个填充 token。逐候选核验器改为只对最后的真实输入位置取 Yes 与 No 的分差。每步两题、240 步共采到 432 道不同训练题，97.64 秒。16 题反向排序检查通过；并列时按最小数值决胜。相同 160 题两种模型均答对 37 道，按预先指定的第二指标交叉熵选择 LoRA。剩余 438 题答对 89 道。后续用全部 598 题的教师信号拟合独立预筛选，已将这些题记为该预筛选的开发数据。五折中的一折用于阈值校准；在 175 题上从 122 次核验降至 117 次，10 次采纳均保留，分别少 25 个生成和 2,470 个总 token。预筛选是组件回放诊断。

另测两种 Q 的改动。加入前 64 token 的数值特征，47 道作者题按题型留出正确数从 18／20 升到 21／22，Original70 为 28／27；在完整成本相差 5% 以内且购买次数相同的随机分配中，平均为 21.33／22.31。94 条源前缀没有完整的简单二元等式。将终答缩至 224 的额度规则，用 270 道源题训练，在 351 道历史题答对 227／220，原版 221／223，按协议没有对 175 题执行。 四个无标签输入的 Torch CPU 核对，选项一致 4/4、接受决定一致 3/4。在本机显式共用前缀后，四题核验总提交由 1,925 降至 741，选项一致 4/4、接受决定一致 3/4。两次重复累计耗时 0.209→0.412 秒。这两个预检没有计入 175 题或科学题的账单。CUDA 待实机核对。

| 位置 | 版本与核验 |
| --- | --- |
| Notion | [研究进度](https://app.notion.com/p/418dffaee8d8811a86efdead78870711) 按此版本登记。 |
| 私有研究站 | [VoC 首页](http://127.0.0.1:8187/projects/voc) · [换序和逐候选打分的真实读出](http://127.0.0.1:8187/assets/voc/replays/option-order/index.html)，SHA-256 `c7016a55e0ebb106109cb126725809a40f7a144748a274f48999bc38c016317d`。160 题，已检查 18 个题目／步骤／模型组合和自动播放。 |
| 模型 | Qwen3-0.6B，固定 revision `c1899de289a04d12100db370d81485cdf75e47ca`。原生推理 FP16，核验器 BF16。[核验器 LoRA](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/option-adapter/verifier/adapter/adapters.safetensors) `c08bbb1edac6ff9d1ef99fee568fd603d82bd2e4b1efc5b46a91b398f0b1ae6a`，[冻结接受规则](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/option-adapter/verifier/evaluation/FROZEN.json) `c7cfdfdd09c52b3c5764719e3f91bb61c608fba141db7ec2b1e08e1df8b57a04`。换序字母 LoRA、额度、预筛选、早期证据模型的各自配置／哈希逐项见 [版本清单](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/native-reserve/REVIEW.json)。 |
| 代码与环境 | [源码、登记与摘要归档](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/native-reserve/REVIEW_CODE.zip) `61c3a866e8508ec5756476aa968df73d672a41077967edc74114aa4d14107893`，另需前版基础运行时与清单中的权重。小型 Torch 预检用本机 `VoC Runtime/cuda-preflight-env` 已有 Torch 2.9.1，依赖和无标签张量列在 [迁移登记](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/option-adapter/verifier/transport/FIXTURES.json)。 |
| 命令 | 在基础运行时目录，按 HANDOFF 设置 R、D 和 PYTHONPATH，执行 `.audit-env/bin/python "$R/reconcile_verifier_live.py" "$R" math16` 与同一命令末参 `science` 重建两次实跑复审；`audit_verifier_matched_random.py` 的唯一参数为 R。根目录 AI_HANDOFF_PROMPT 的只读命令逐项核对哈希。 |
| 限制与回退 | 首次同设备 FP16 核验器训练出现非有限损失，已保存失败回执；稳定训练改用 BF16、降低学习率并裁剪梯度。原字母评估的历史路由字段、初版并列取值问题都保留在各自 attempt 目录。回退可关闭可选核验，恢复 [上一冻结策略](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/stop-release/value/conservative/FROZEN.json)。本轮结束，按用户要求暂停。两项 VoC 共享 GPU 排期均已撤回，进度 0%。105 道正式题保持封存。若由用户恢复，优先在科学作者训练分割检验新的短答动作；目前两个 ARC 组即使事后选题也无法在半数预算内保持原版双种子正确数。 |


### author64-00e95b098f42 · 64-token 科学训练读出的后续购买诊断

纽约时间 `2026-11-22T23:34:25-05:00`。47 道已有完整 Original70 对照的作者训练题上，两个种子 103303／103307 用 64 个原生推理 token 再读选项，正确数为 18／20，原版为 28／27。事后用标签挑出共同的 12 道题重跑，可达到 29／28，生成 10,636／9,621，含输入总量 34,678／33,889；这只说明动作中存在可行组合。按五种来源题型轮流留出，五头模型用已付费的选项分数预测重跑的收益和生成量，训练选择的价格对应零次重跑，组件回放仍为 18／20。只对选取的 47 题求和，未外推到全部作者题。 训练阶段同时记录继续的正确收益和从头重跑的全部增量生成，推理采用相同价格；完整成本包含被放弃的早答、选项读出、再次提交的上下文和后续生成。两次推理成本取实测配对组件，本版整策略时长待测。已曝光 ARC-Challenge 两种子正确数为 13／11，ARC-Easy 为 3／3。下一步在作者训练轨迹上检验，前 64 个 token 里的中间算式和数值能否帮助选出该继续推理的题，并与相同计费的选项分数规则比较。

| 位置 | 版本与复现 |
| --- | --- |
| Notion 与研究站 | [研究进度](https://app.notion.com/p/418dffaee8d8811a86efdead78870711) 登记同名试验。[本机站](http://127.0.0.1:8187/projects/voc) 的科学题开发条目收录 [47 题测量](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/science-prefix/author64/AUDIT.json) 与 [留出结果](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/science-prefix/author64/purchase/AUDIT.json)。 |
| 模型 | [冻结五头系数、特征标准化和价格](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/science-prefix/author64/purchase/FROZEN.json) SHA-256 `00e95b098f42dd9da8589d0cb84475314c780655809d7e3297e09494b7444dd0`。Qwen3-0.6B FP16、固定 revision 及原 Q 沿用下条记录。 |
| 代码与验证 | [实验两份源码与回执补包](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/science-prefix/author64/purchase/REVIEW_CODE.zip) SHA-256 `17ed67e1fc84fddc96898105299b69bb77a39380b152086da22883b5f4cfe272` · [逐文件校验清单](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/science-prefix/author64/purchase/REVIEW.json)。在基础环境和同一 R、D、PYTHONPATH 下，运行 `.audit-env/bin/python "$R/audit_author_prefix_purchase.py" "$R"` 后运行 `.audit-env/bin/python "$R/fit_author_prefix_purchase.py" "$R"`。 |
| 回退 | 此项只作开发诊断。当前 MathQA 候选为 [stop-value 冻结规则](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/stop-release/value/conservative/FROZEN.json)，正式 105 题仍封存。 |



### stop-value-121eec902f46 · 在 192 个终答 token 后估计继续生成的收益

纽约时间 `2026-11-22T23:29:45-05:00`。出发点是上一版在 175 道开发题的第二种子超出半数预算 2,353 token。用真实 STOP 状态核对 96、192、320 三个位置；在 270 题上学习五头继续收益，仅在训练预测值的最低 2% 提前结束。冻结后在此前 351 道开发题上正确 232／226（原版 221／223）。175 道已曝光 MathQA 开发题上，种子 101971 的正确数从 106 到 113，生成 171,190 → 77,479（节省 54.74%），含实际提交输入总量 288,308 → 210,486。101977 的正确数从 107 到 118，生成 153,158 → 78,292（节省 48.88%），总量 273,971 → 214,027。后一种子距减半差 1,713 token。候选将原生 STOP 的少量终答从 512 缩至 192，阈值在 270 道开发题按题留折估计后冻结。本轮 175 题依据实测读出和完整提交账单回放，新阈值的整策略耗时待测。

前一冻结版（STOP 后 512、其他 448）另在 56 道科学开发题的两个种子 103303／103307 上与 Original70 交替整策略执行，224 份输出已重评。ARC-Challenge 正确数 18／18 → 17／18，ARC-Easy 6／7 → 6／7，SciQ 12／15 → 11／15。六个组别与种子组合中，五个在原 Q 首次决策时就超过半数预算。仅在 SciQ 上选早读出与按置信度回退，在两个 ARC 组为 9／11、4／4。105 道正式题仍封存。 延长简短计算提示到 384 的另一组 24 道 STOP 开发题正确数由 14／13 变为 9／14。在 1,600 道 MathQA 作者训练题上给额外算式出口估计可信度，351 题上正确数为 228／221，按预登记终止该分支。四选项实验首版在正式执行前触发了五选项断言；保留原登记、代码，修正后对 896 道原五选项题检查相同解析，再跑四选项实验。下一步用作者训练题检验在首次决策前，什么证据能区分立即作答与继续推理；按题族留出，与同成本固定规则配对比较。首模型仍待独立验收。

| 位置 | 版本、入口与复核 |
| --- | --- |
| Notion | [研究进度](https://app.notion.com/p/418dffaee8d8811a86efdead78870711) 的同名版本记录。 |
| 研究站 | [所有者首页](http://127.0.0.1:8187/projects/voc) · [689 个真实 STOP 状态的三个终答位置](http://127.0.0.1:8187/assets/voc/replays/stop-release/index.html)。回放 SHA-256 `2f4e0cd1773488daaf69e16c61fd6591eb4f9a7398e0373d01ca53b978cf6aa1`。 |
| 模型 | Qwen3-0.6B FP16，revision `c1899de289a04d12100db370d81485cdf75e47ca`。[五头系数和阈值](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/stop-release/value/conservative/FROZEN.json) SHA-256 `121eec902f46e6a09aacac9b1992043e4452b3780f12e413b1524547c70e2f6b`。原 Q 与底座见 [基础登记](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/RELEASE.json)。 |
| 代码 | [源码与登记补包](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/stop-release/REVIEW_CODE.zip) SHA-256 `9ada5a79f3baed80e8169d9d8872935b9d7a61842ef3606efe77208eef08bd93` · [逐文件哈希、基线和依赖](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/stop-release/REVIEW.json)。在基础运行时目录设置 `PYTHONPATH="$D:$R"`，执行 `.audit-env/bin/python "$R/fit_conservative_stop_budget.py" "$R"` 可从已测读出重训，执行 `.audit-env/bin/python "$R/reconcile_calibrated_science.py" "$R"` 可独立重评科学题实跑。R、D 定义见 [最短复审](HANDOFF.md#最短复审)。 |
| 回退 | 使用 [512／448 原配置](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/reserved-transfer/FROZEN.json)，SHA-256 `83f79d230a770f56a0029dff78826291d1d219e5a652ab478ee9c8d91cfc6ad4`。科学题四选项沿用本轮适配后的执行器。 |


### cost-diagnostic-761ad4a2e679 · 批次成本预测诊断

纽约时间 `2026-11-22T23:02:09-05:00`。在原 270 道开发题上另拟合 Original70 每批生成量，用 351 道历史开发题的 100 种排列、每 8 题一批核对。只看题面，两个种子的批次 WAPE 为 21.96%／22.71%；对需要模型的题再加入已付费的 256-token 推理与原 Q 动作，为 21.87%／22.84%。种子 101977 的误差略增。两份预测器仅供诊断。下一轮在其他训练题上比较提前释放一部分终答额度对正确数和实际费用的影响。 [Notion 研究进度](https://app.notion.com/p/418dffaee8d8811a86efdead78870711)和[本机研究站](http://127.0.0.1:8187/projects/voc)沿用上次项目入口。对应系数、环境、两个脚本、实跑回执和 SHA-256 见[诊断清单](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/batch-forecast/REVIEW.json)。底模、冻结策略和整策略实跑版本沿用下一条的 `calibrated-action-83f79d230a77`，回退按该条执行。沿用同一 R、D 和 PYTHONPATH，分别运行 `.audit-env/bin/python "$R/audit_mathqa_batch_budget.py" "$R"` 与 `.audit-env/bin/python "$R/audit_mathqa_paid_state_budget.py" "$R"` 可重建。

### calibrated-action-83f79d230a77 · 按原 Q 动作分配预算与数值选项校正

纽约时间 `2026-11-22T22:59:27-05:00`。开发版本，从 `margin-stop-53dedb34d8da` 延伸。伴随训练版本 `expression-7e52b09b5e4b` 在 2,764 道作者训练题上做 LoRA 更新，另有 224 道验证题，固定 240 步用时 54.25 秒。相同 64 题、相同批次和种子下，裸底模命中有效选项 2／1 次（正确 1／1），LoRA 为 7／7（正确 4／4）。在另 197 道需要模型作答的开发题上直接采用算式相对原生 448 均为 0 胜 3 负。最终运行时只用底模、冻结 Q 与程序索引。

原 Q 选择 STOP 时允许 512 个追加 token，其他动作为 448。仍需读数时，扣除一半空白提示的数值选项分数。原有程序与训练算式检索先行。这个配置由 270、351 两组已经曝光的开发题共同筛出，不能用这两组作为独立验收。冻结后在 128 道预留模型分支题取得首次新读出，另按档案比例加入 47 道题族不重合的程序题。175 道历史题上，种子 101971 正确数 106→113，生成 171,190→77,760（节省 54.58%），含输入总量 288,308→208,877。种子 101977 正确数 107→117，生成 153,158→78,932（节省 48.46%），含输入总量 273,971→215,307。第二种子比半数预算多 2,353 token。175 题为计入实测读出和完整提交的组件回放。 来源组正确数 176／174（对照 169／169），另一组 232／225（对照 221／223）。175 题中，128 道原模型分支为 74／78（对照 74／74），47 道原程序题为 39／39（对照 32／33）。两种子索引与所有分层都可从回执复核。

同一冻结版另按题族分层取 16 道开发迁移题，真实执行两个策略并轮换运行顺序。 101971 正确数 11→9，生成 12,146→7,502，含输入总量 22,095→20,364，实测 47.69→29.66 秒。 101977 正确数 10→11，生成 12,432→7,741，含输入总量 23,354→20,532，实测 29.53→15.38 秒。 这是与 175 题同配置的实际分批，小样本及机器负载限制外推。核账发现旧开发账单在计算程序答案的输出等价量时给已经加框的答案再次加框。270／351 题每个种子分别多计 146／190 token。新 175 题按一次真实输出计费。原冻结策略及旧账单保留，正确数与过线判定均未改变。

| 位置 | 版本与核验 |
| --- | --- |
| Notion | [研究进度](https://app.notion.com/p/418dffaee8d8811a86efdead78870711)，按本发布标识登记两种子结果和实跑口径。 |
| 本机研究站 | [VoC 首页](http://127.0.0.1:8187/projects/voc) · [175 题校正回放](http://127.0.0.1:8187/assets/voc/replays/reserved-numeric/index.html) SHA-256 `25fa70c2460be1cfa213a567ac82155f76a632a1d8874c0f052fda8d46d562e4` · [351 题短算式对照](http://127.0.0.1:8187/assets/voc/replays/expression/index.html)。 |
| 模型与数据 | Qwen3-0.6B FP16，revision `c1899de289a04d12100db370d81485cdf75e47ca`。原 Q 沿用上一版。[LoRA 权重](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/adapter/adapters.safetensors) `7e52b09b5e4b51d6f0aceed51fb83101c492dc5f97fb79de695ad032b169d5c2` · [训练源记录](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/DATA.json) · [策略及新读出前冻结凭据](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/reserved-transfer/FROZEN.json) `83f79d230a770f56a0029dff78826291d1d219e5a652ab478ee9c8d91cfc6ad4`。 |
| 代码和来源 | [包含源码、登记和结果的补包](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/REVIEW_CODE.zip) `3acae752683aab703829b3fbec1310b1d5196e0c494c9a32b278710bafb6a0de` · [代码与依赖逐文件 SHA-256](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/RELEASE.json) · [真实双策略执行](runs/2026-11-21-mmlupro-485-m5-pro/run_calibrated_transfer_pilot.py) · [程序计费修正](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/EMISSION_AUDIT.json)。 |
| 复审与回退 | 使用下列命令核验本版。恢复旧候选可按 [原冻结配置](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/FROZEN.json) 和旧版本条目执行。初次训练因 tokenizer 接口返回类型错误在权重更新前结束，原登记保存在同级 `expression-adapter-attempt1-tokenizer`。迁移评估首版在读取已加框的历史程序输出时触发断言，原源码与冻结哈希保存在 [原冻结执行器](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/expression-adapter/reserved-transfer/registered_evaluator.py)，修正后复用已有未受影响回执并完成。 |

从项目根目录进入已授权的本机运行时，保留原批次复评。

```sh
R="$PWD/runs/2026-11-21-mmlupro-485-m5-pro"
D="$HOME/Library/Application Support/VoC Runtime/project"
cd "$D"
export PYTHONPATH="$D:$R" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.audit-env/bin/python "$R/audit_symbolic_emission_cost.py" "$R"
.audit-env/bin/python "$R/build_reserved_numeric_replay.py" "$R"
.audit-env/bin/python "$R/reconcile_calibrated_pilot.py" "$R"
```

正式 105 题仍封存，第二模型等待首模型独立过线。下一步在其他开发训练题上按批估算 Original70 的成本波动，测试预留生成额度的做法，重点核对 STOP 后还需多长终答。175 题今后只作已曝光的诊断。


### margin-stop-53dedb34d8da · 在另一组开发题训练早停条件

纽约时间 `2026-11-22T22:11:56-05:00`。试验版本，以 `abstention-budget-3df4c2d7ca3a` 的同一底模、Original70 和原生轨迹为基础。训练原因是 448 档在原 351 题上出现两个种子分别受费用和准确率限制的情况。另取 270 道不同题族的历史开发题（197 道需要模型继续，73 道由算术程序直接接下），在这些题上训练并冻结早停规则。种子 101971／101977 的校准回放答对 175／172，对照 169／169，生成节省 53.66%／52.25%。冻结后应用于先前 351 道开发题，答对 219／216，对照 221／223，生成节省 49.83%／54.11%。尚未在两组开发题上同时满足双种子门槛。

| 位置 | 版本和状态 |
| --- | --- |
| Notion | [研究进度](https://app.notion.com/p/418dffaee8d8811a86efdead78870711) 的同名开发条目。 |
| 私有研究站 | [VoC 首页](http://127.0.0.1:8187/projects/voc) 的任务和版本历史给出冻结版指标与结果文件。[351 题原文和三个固定预算的回放](http://127.0.0.1:8187/assets/voc/replays/mixed-budget/index.html) 可逐题对照。 |
| 模型 | [五头岭回归、缩放及成本价格](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/FROZEN.json) SHA-256 `53dedb34d8da51f44ebb4dbafa2594b749078562286872a163f04660c7e6e751`。采用额外选项读出为 `False`，价格为 `0.8`。底模用 Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`，权重与 Original70 哈希沿用前版。 |
| 代码 | [数据采集](runs/2026-11-21-mmlupro-485-m5-pro/measure_disjoint_margin_source.py) `aaa5792a4618c2926698c3d3cb88044ecb2ac3af96584c85c51a6c1c612f85d9` · [训练、冻结与迁移](runs/2026-11-21-mmlupro-485-m5-pro/freeze_margin_stop.py) `1788fc831a5a823da674816f4b03de42e8ded7625adc28cfda63810fb10e0f74` · [脚本、冻结参数和核验索引](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/REVIEW_CODE.zip) `28896d8bb3cab9cc3228a7f1bf76966feb75066dcfaa2de8f240f3259c43b3b5`。 |
| 数据与回退 | [冻结参数](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/FROZEN.json) · [270 题两种子回执](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/SOURCE.json) · [原 351 题的冻结结果](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/TRANSFER.json)。额外 270 题为同一作者 dev 档案中的不同题族。此前的发布策略和 448 固定档账单用于回退。开发版本不改变论文中的已核实结论。 |

| 题组 | 种子 | 正确数，原版 → 策略 | 生成 token，原版 → 策略 | 含输入总 token，原版 → 策略 |
| --- | --- | --- | --- | --- |
| 270 | 101971 | 169 → 175 | 260,578 → 120,758 | 434,522 → 311,454 |
| 270 | 101977 | 169 → 172 | 249,453 → 119,119 | 427,185 → 312,216 |
| 351 | 101971 | 221 → 219 | 317,030 → 159,066 | 544,814 → 426,911 |
| 351 | 101977 | 223 → 216 | 348,093 → 159,739 | 583,647 → 419,794 |

按下方前版条目设置绝对运行目录 R、审计环境 D 和 PYTHONPATH，然后依次执行：

```sh
.audit-env/bin/python "$R/measure_disjoint_margin_source.py" "$R"
.audit-env/bin/python "$R/freeze_margin_stop.py" "$R"
```

[逐题复算脚本](runs/2026-11-21-mmlupro-485-m5-pro/audit_frozen_margin_rows.py) 和 [复算结果](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/DECISIONS.json) SHA-256 `7c05f82637a5d52bfc969a5617d9b8c0ecad15b8a99923d2d845c15473dcf0d2` 可复核 702 次决策（生成、总量、阶段和正确性）。早期训练脚本遇到小数分子如 `0.20/2` 时解析失败，首版已归档；冻结版先做精确分数约分并完成全量核验。[自然终答补测代码](runs/2026-11-21-mmlupro-485-m5-pro/audit_bounded_answer_finish.py) 和[预先登记的配置](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/natural-finish/REGISTRATION.json)可重建结果 `9d17b771b187e1a576c4856c4ee4b66fb4130a03a9db48965d16a39bede5ab40`。已校验 68 份组件回执和冻结文件 SHA-256。种子顺序下，另 270 题的数据采集组件实测 106.25／132.65 秒。整策略时间需另行实际运行。复算冻结规则后，351 题上的差异可分解为两部分。95 道程序题比原版多答对 13／12 道；另 256 道少答对 15／19 道。后者中，384 token 时仍在写终答的题净少 13／9 道，仍在写干预续写的题净少 2／10 道。按两个题族不重合的历史开发组核算，自然终答再延长 16、32 或 64 token 并计入失败尝试和重新提交的上下文后，270 题选出的配置仍是固定 448。351 题若在 448 后再给已进入终答的样本 64 token，第一种子多答对 3 题，第二种子反而少答对 1 题，生成分别增 4,866／4,617。另用去重程序检索和作者训练题的算式分类器复核直接作答。在 73／95 道两组题上，两者一致才改答分别为 0 胜 2 负、1 胜 1 负；更严格的规则均未触发。在 95 题中即便知道标签，这两个替代答案最多也只能纠正 3 题。下一轮优先在未用于验收的训练题上学习短终答，让模型在预算内给出可核实的中间运算和最终数值，再与原版逐题配对。 [程序复核的纠正与误改](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/trusted-review/SOURCE.json)。 [自然终答的八个已登记条件](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/natural-finish/AUDIT.json)。 [702 次冻结决策与分阶段账单](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/extra-source/DECISIONS.json)。预留 128 道题的新读出和 105 道正式验收继续封存。


### abstention-budget-3df4c2d7ca3a · 原生续写与完整程序分流的开发复核

纽约时间 `2026-11-22T21:58:29-05:00`。本轮使用既有 Qwen3-0.6B FP16、Original70 与发布策略。研究范围是训练分支和开发题上的成本分配。部署模型与回退版本均为下方原条目的冻结版本。独立验收及论文版本未更新。

| 位置 | 版本、证据与复查 |
| --- | --- |
| Notion | [当前进展与下一步](https://app.notion.com/p/418dffaee8d8811a86efdead78870711)，同日 256 题与整条策略复审。 |
| 本机研究站 | [VoC 研究工作台](http://127.0.0.1:8187/projects/voc)，在短答分流实验的版本历史可打开各次结果。私有站以逐文件 SHA-256 收录。 |
| 模型 | 冻结策略 `3df4c2d7ca3a7ee0fc478c5d812936478b00e9f7aedacccf69988f11e84b040c`；完整底模 revision、哈希与 Original70 见下方原条目。数值和算式分类器用于开发，系数在执行脚本中重新拟合。算式模型拟合摘要 `daae0674841ebe918c8c5c12580cee981d511cad66d763f5f46a96aba6417bbd`。 |
| 代码 | [11 项开发试验的源码、登记、结果哈希索引](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/native-tail/REVIEW.json) · [源码补包](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/native-tail/REVIEW_CODE.zip) SHA-256 `4ae0756215eb07e79e1aee2f3987917dc8bc142c87f41e7e5f1bee0f04ad588d`。配合原发布归档使用。混合题组另见[完整来源与策略](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/REGISTRATION.json)及[边际预算登记](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/margin/REGISTRATION.json)，登记均绑定各自源码。 |

896 题档案中，242 题由旧程序直接处理，654 题进入其他分支。前述 256 题只从后者抽取。按原比例另外抽 95 道程序可解、且与前 64、现有 256 和预留 128 的题族不重合的题。两种子依次为 101971、101977。95 题上原版答对 64／65，程序均答对 77；该程序每个种子共用 797 个输出 token 等价量。351 题完整 Original70 为 221／223。程序优先、其余题追加 384 token 为 214／215，生成节省 52.37%／57.00%；按题五折在旧级联、原版与三种长度间选择为 211／211。开发筛选尚未通过。

| 分支与配置 | 101971 正确 / 生成 / 总量 | 101977 正确 / 生成 / 总量 |
| --- | --- | --- |
| 原版，256 道程序未直接接下的题 | 157 / 246589 / 418609 | 158 / 269438 / 441748 |
| 同一原生状态，校准隐藏表示后选择早停或继续 | 117 / 118391 / 375510 | 116 / 122475 / 381291 |
| 原版，全 351 道 | 221 / 317030 / 544814 | 223 / 348093 / 583647 |
| 程序优先，其余追加 384 | 214 / 151006 / 428826 | 215 / 149686 / 417883 |
| 程序优先，其余按题五折选动作 | 211 / 145026 / 394129 | 211 / 141217 / 384095 |

508 个开放状态在 MLX 的共享缓存重算全部选回档案答案，数值分数最大绝对误差 0，采集 188.47 秒。成本包含中途实测读出、放弃的读出与模型输入，程序查询和答案按 tokenizer 折算，计作总量与相应生成。表中原生续写沿用实测轨迹，尚无这些组合的整策略墙钟。64 题短算式在去示例后相对已有短答净增 3／0 题；未经运算直接报数不算受核实的算式。3,063 道作者训练题的算术选项模型回退原版为 107／105。历史开发题曾暴露，所有独立结论仍取自既有正式验收。

从项目根目录复核已保存的代码与结果，随后在已授权本机运行时重新执行按题分折和混合账单：

```sh
R="$PWD/runs/2026-11-21-mmlupro-485-m5-pro"
D="$HOME/Library/Application Support/VoC Runtime/project"
cd "$D" || exit 1
export PYTHONPATH="$D:$R" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.audit-env/bin/python "$R/audit_tail_representation.py" "$R"
.audit-env/bin/python "$R/audit_mixed_source_budget.py" "$R"
.audit-env/bin/python "$R/measure_mixed_budget_margin.py" "$R"
```

**416／448 两档已测完。** 351 道开发题上，416 档答对 219／216，448 档答对 223／220，对照 221／223。448 档第一种子准确率提高 0.57 个百分点，生成只省 49.42%，距半数预算还要省 1,834 个 token；第二种子生成省 54.48%，准确率下降 0.85 个百分点，距严格过线还差 4 题。输入加生成分别省 20.81%／26.80%。按原 Q 动作分档为 213／218；观察到 384 token 再决定是否继续为 219／216，另买选项读出为 218／217。均为历史原生生成与实测读出组成的开发回放。 下一步在另外的开发题族上检验，到了 384 token，什么可观察的证据支持马上作答。若能事先选对 29 道题从 448 缩到 384，这批题的账面目标在两个种子均可达到；该数字使用了正确答案，只说明存在可行选择。预留 128 道的新读出与 105 道正式题仍封存。

[混合队列逐项回放](http://127.0.0.1:8187/assets/voc/replays/mixed-budget/index.html) SHA-256 `121581591125b046a1841526c377a8bebb5ac42dd7710e5a54c3d3459e503ee9`。五份脚本、登记、结果和回放生成器保存在[开发复审补包](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/margin/REVIEW_CODE.zip)，SHA-256 `4c142e1c4b7ca85d9081966006513e6aa9480e95a6253bd91bf550f158c0d65f`。在上方审计环境执行 `.audit-env/bin/python "$R/calibrate_mixed_action_caps.py" "$R"` 和 `.audit-env/bin/python "$R/audit_mixed_paired_cost.py" "$R"` 可重建分档结论与配对区间。[训练折价格与核对费用](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/mixed-budget/margin/CHECKPOINT.json)。

回退使用原冻结策略及 `runtime-overlay-477.zip`。新的开发策略尚未用于论文或对外版本。


### abstention-budget-3df4c2d7ca3a · 五选项预算分配

纽约冻结时间 `2026-11-22T19:44:34-05:00`。上一版 `common-menu-215a6d846694` 在 80 题中从未购买原版，本版改为显式分配每批预算。冻结前把两组各 24 道已暴露的五选项 MathQA 题用于训练。先采集两次换序读出的 logits，再以五头题目自举岭回归预测正确率收益和两种子的费用；每 8 题在预测的 45% 原版生成预算及 100% 总量上限下最大化预期正确数。4,392 个已验证源程序可提议答案，学习规则可以覆盖。只有明确作答时另收 CPU 查询和输出的模型 token 等价量。题单由哈希确定，按数值遮蔽签名和三元组重合排除旧题；新 32 道题对登记的既往题面最大重合为 0.80，阈值 0.85。作者 train 分割用于前瞻开发。

| 位置 | 版本与复查入口 |
| --- | --- |
| Notion | [研究进度](https://app.notion.com/p/418dffaee8d8811a86efdead78870711) 同名版本小节。 |
| 本机网页 | [VoC 首页](http://127.0.0.1:8187/projects/voc) · [逐题播放四策略](http://127.0.0.1:8187/assets/voc/replays/abstention-budget/index.html)。本地回放 SHA-256 `afe11252dee85f867323a546bba58c8061eb0505e0b2cf072a476ea38800acc1`，可核对题目、真实原文、两次读出、累计成绩和分批耗时。 |
| 模型 | [五头回归、预算与算术索引](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/FROZEN.json) SHA-256 `3df4c2d7ca3a7ee0fc478c5d812936478b00e9f7aedacccf69988f11e84b040c`。Qwen3-0.6B FP16 revision `c1899de289a04d12100db370d81485cdf75e47ca`，权重 SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`，Original70 SHA-256 `5497fb1bdf98d9e0ddae4dce72768b56462b6892344aab084ec60e2d6e672baa`。沿用本机审计环境的 Python 3.13、MLX 0.32.4 和锁定依赖。 |
| 代码 | [训练与题单冻结](runs/2026-11-21-mmlupro-485-m5-pro/freeze_abstention_budget.py) `c54a3542dbf0d124e5517d28231594da0aedfd8a4183114085ee5e65d440ad5f` · [四策略调度](runs/2026-11-21-mmlupro-485-m5-pro/run_abstention_budget.py) `f047b96637b9e63479d2ee15bab9c6ec0bd8fa91430f993ee0d9b82be46a95cb` · [重评和相同费用对照](runs/2026-11-21-mmlupro-485-m5-pro/audit_abstention_budget.py) `a47c7886ae58224ab236200ccecb791802e2ff44740d7bda2e667eed63aecbdc`。[运行源码归档](runs/2026-11-21-mmlupro-485-m5-pro/runtime-overlay-477.zip) SHA-256 `69f06bd2c0a555adef3ab043451f6a53c1b6b946527470aa06a31fecba349e7f`，505 项逐文件哈希复核。 |
| 来源 | [数据版本、种子和排除项](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/REGISTRATION.json) · [四策略实跑登记](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/live/REGISTRATION.json)。作者原包在运行时 `outputs/pinned-mathqa/author-release.zip`，SHA-256 `7344f30456a7aef3176d4866cc953b35b41bec44eda6b00cdbcfde2876b2f07a`。源程序只使用作者 train，去除与当轮评估、历史训练组和正式题面近似的条目。 |

新 32 道 MathQA 开发题中，学习分配在种子 103303 答对 20 题，原版 22 题，生成节省 57.44%；103307 答对 20 题，原版也是 20 题，生成节省 64.79%。正确率分别下降 6.25 个百分点、持平。含输入总量各省 27.46%、26.22%。 四个策略轮换运行顺序，所有结论以实际组批为准。计时包括在线特征、算术查询、决策、分组调用、读出与生成，排除模型与索引加载及写盘。机器上同时有 CPU 审计工作，耗时适用于该次环境。

| 种子 | 策略 | 正确 / 32 | 生成 token | 含输入总 token | 整策略秒 |
| --- | --- | ---: | ---: | ---: | ---: |
| 103303 | Original70 | 22 | 29,843 | 50,202 | 237.61 |
| 103303 | 学习分配 | 20 | 12,701 | 36,417 | 162.56 |
| 103303 | 题号分配 | 17 | 13,568 | 36,693 | 114.18 |
| 103303 | 固定短答 | 13 | 7,112 | 27,282 | 28.49 |
| 103307 | Original70 | 20 | 24,661 | 43,094 | 165.40 |
| 103307 | 学习分配 | 20 | 8,684 | 31,793 | 75.76 |
| 103307 | 题号分配 | 19 | 13,380 | 38,297 | 100.59 |
| 103307 | 固定短答 | 13 | 7,239 | 28,161 | 30.82 |

每种子的学习分配均为 18 次短答、8 次原版、6 次算术。同动作次数的固定分配答对 17／19，学习分配为 20／20。实际正确率差（候选减原版）按题配对的 95% 区间为 [−21.88, 9.38] 和 [−21.88, 21.88] 个百分点。生成节省区间为 [19.78, 78.89]% 和 [53.56, 73.16]%，含输入总量节省区间为 [1.18, 46.26]% 和 [11.42, 38.89]%。生成／总量预测 WAPE 各为 68.69%／28.76%、28.44%／10.81%。各自含 39 个输出、445 个总 token 的 CPU 等价量。单算模型实耗，候选为 12,662／35,972、8,645／31,348。[逐批 SHA、全量结果和区间](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/live/VERIFIED.json)

组件回放时对照采用八题组批，真实策略只对选中子批生成，每个种子各有 2 题正确性发生变化。学习规则的回放为 20／18。10 万次相同动作次数的随机分配中，61 次在两个种子的生成及总量四项均与**回放**相差不超过 2.5%，平均答对 19.67／18.23。按真实标签事后改变至少 3 题可在回放预算内得到 23／21。这个组合不支持部署结论。

896 道历史已暴露题另做诊断，种子为 101971／101977。共核对 3,584 条原始结果。接受较可靠的算术路线、其余保留实测原生路线后为 593／589，对照 563／572；生成仍高于半数预算。只允许另有算术提议的 117 道题在原生草稿后终答，即使事后选题也没有双种子可行组合。放宽到五个选项后，654 道可选，事后改 78 题能到 581／575；按 880 个相似题组做五折留出，以源内连续成本阈值加原 Q 的已选动作，实际**回放**为 558／552，生成 397,814／410,382。等价的高预期费用优先对照答对 556／556。[算术提议与草稿](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/AUDIT.json) · [受限动作上限](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/ALLOCATION.json) · [五选项回放](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/OPTION_EXIT.json) · [连续阈值与原 Q 对照](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/QACTION.json)

另按题号哈希抽 64 道未走可靠算术路线的历史题，两个种子各做双顺序读出。无草稿为 16／16，真实草稿 20／20、别题近似等长草稿 13／10；同题原版 41／45。实测真草稿较无草稿每个种子都纠正 14、改错 10。无草稿与真草稿差的配对区间均含零。额外读出耗时在组件账档，原生前缀使用留存的已实测记录。[64 题三种草稿条件的原始读出及账单](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/draft64/AUDIT.json)

在同一批 64 道题上，真实生成最多 96 个 token 的数值终答，其单独正确数为 6／9，各有 52／51 条达到长度上限。非法或非选项答案再付费使用之前实测的字母读出，变为 22／26，仍低于原版 41／45。另一项实测比较直接给五个完整的数值选项算条件似然：在原生初始草稿后立即读为 23／22，在额外 32 或 96 个算式 token 后读为 20／17、24／25。每个位置都结算候选后缀及相应上下文。只有立即读的菜单能在这批题上以标签做出双种子过线的分配。若决定续写时也支付已做的读出，并只复用同一个推理状态，事后分配 25 次续写可到 42／46；按题组五折训练选择器实际回放为 35／35，对照 41／45。下一步扩大原生前缀到完整续写的配对收益训练数据，保留按题族留出的评估；现有版本不进入独立验收。[数值终答原文与账单](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/draft64/numeric/AUDIT.json) · [三个位置的实测似然](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/draft64/literal/AUDIT.json) · [已付读出和同状态续写复核](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/draft64/literal/PAID.json)

复审上述 896 题及 64 题诊断时，按顺序调用 `audit_archived_math_concordance.py`、`audit_archived_prefix_allocation.py`、`audit_archived_option_exit.py`、`audit_archive_qaction_price.py`、`measure_archive_draft_read.py`、`measure_archive_numeric_finish.py`、`measure_archive_choice_likelihood.py`、`audit_archive_paid_literal.py`；各自使用同一 Python 环境并传入下方的 R。历史题使用运行时的 `research/stochastic_voc/mathqa-official-validation-extension-v1/` 与 `outputs/stochastic-mathqa-official-validation-extension-v1-metal/`，运行器先验证批次哈希。两次中断的旧诊断程序和登记保存在 `archive896/attempt*`，成功复核使用各分支自己的实际草稿，处理小数除法形式的数字。

新增 256 道与前 64 道题族不重合的历史开发题，已实测 512 个原生状态的五选项数值似然并与同状态续写逐条配对。按题五折的学习选择器答对 128／118，按预期新增费用最低优先为 120／112，按相同续写次数用题号分配为 104／97；完整 Original70 为 157／158。加入原 Q 的五个头后为 127／123，复算的五头均值在 512 个状态全部选回档案中的动作。训练筛选未过，预留 128 道迁移题的新读出尚未采集。 学习选择器的生成量为 122,038／122,139，总量 332,506／329,071；原版分别为 246,589／269,438 和 418,609／441,748。增量生成量的 WAPE 为 30.27%／31.93%。若事先知道结果，选 115 次继续可达到 158／159。把五个原 Q 头各自相对 STOP 的效用、配对离散度、投票和动作可用性加入同一配置后，共同过线要求仍未通过。五头一致的状态中，完整续写相对数值早停也有 53／48 个状态改对、6／5 个改错。下一步用这 256 题中的原生推理轨迹检验在继续完整长推理前能否用一次短核算纠正数值答案；分别核算保住的正确题和误改题，按题族留出后再决定是否动用预留题。 [256 题登记与 128 题留出](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/REGISTRATION.json) · [实测配对数据](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/AUDIT.json) · [来源留出与贪心对照](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/SOURCE_GATE.json) · [五头动作复算与消融](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/HEADS.json)。依次用下述环境调用 `collect_archive_prefix_pairs.py`、`audit_prefix_training_gate.py`、`audit_native_q_heads.py` 并传 R 可复审。此处耗时仅计新增数值读出；整个策略使用已缓存的分支回放。

在项目根目录执行下列命令。第一个脚本重建并核对冻结结果，运行器遇到已存在的正确登记会复用回执。已在固定散列种子下再拟合，得到了相同冻结哈希，所有模型数值有限。回退时恢复上一版冻结文件并使用 `run_common_menu_q.py`，上一版不可变源码见其版本记录。独立 105 题继续封存。

```sh
R="$PWD/runs/2026-11-21-mmlupro-485-m5-pro"
D="$HOME/Library/Application Support/VoC Runtime/project"
cd "$D" || exit 1
export PYTHONPATH="$D:$R" PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.audit-env/bin/python "$R/freeze_abstention_budget.py" "$R"
.audit-env/bin/python "$R/run_abstention_budget.py" "$R"
.audit-env/bin/python "$R/audit_abstention_budget.py" "$R"
```


### common-menu-215a6d846694 · 四动作开发 Q

纽约时间 `2026-11-22T19:26:31-05:00` 冻结。上一版为 `allocation-q-02e94f448273`。此前两种预算分配在多数组别的事后上限也未通过验收，本版加入固定 16-token 短续写和完整 Original70。固定 16 的末端字母读出器只支持四选项。原 96 道 MMLU 中 48 道在该读出器的训练 ID 中，已从本轮路由训练和来源留出剔除。其余 48 道补跑双种子短续写，加上原 47 道共 95 道、760 个题目×种子×动作回报。每一头回归同题同种子相对 64＋160 的配对收益与费用差；五个头按题自举，来源总权重均等。只在源内五折选择部署价格，最后为每 1,024 个新增生成 token 计 0.25。执行时对五头预测求均值。

| 位置 | 版本与证据 |
| --- | --- |
| Notion | [研究进度](https://app.notion.com/p/418dffaee8d8811a86efdead78870711) 以本版本号记录核验结果。 |
| 本机研究站 | [VoC 首页](http://127.0.0.1:8187/projects/voc) 显示本版，实验条目 `voc-local-run-short-option-rotation-development` 保存冻结、实跑和诊断记录。 |
| 模型 | [冻结头与价格](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/FROZEN.json) SHA-256 `215a6d846694e7fc802954ac5d4c34b922d0bfca1b165fd976b391be7afdb8de`。Original70 和 Qwen3-0.6B FP16 沿用原版固定 revision 与校验（见下方版本）。四选项短续写另使用 `short-option-rotation-development/live-smoke/MODEL.json`，其 SHA-256 为 `b3482a9e65d2bca6129ef2261f9003749f7e3ca682bffe973fd34151bd4feb41`。 |
| 代码 | [训练](runs/2026-11-21-mmlupro-485-m5-pro/fit_common_menu_q.py) SHA-256 `69727b0836bfc47ab950e71356712f403bb993498b6b4ad247fd26eb74429672`；[完整调度](runs/2026-11-21-mmlupro-485-m5-pro/run_common_menu_q.py) SHA-256 `8d1389946c0abd524044e4ea9280b1e2066b5a2bd6695ab01a4962bff745e4ee`。MLX、Python 和依赖锁沿用原审计环境。[运行时源码归档](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/source-overlay-before-abstention-budget.zip) SHA-256 `7122bd91456c5582af50933363c617b4323dbc622db95a4350ab27597d8c0ad6`，逐文件复核 491 项。 |

仅用另一来源拟合与选价，留出 47 题为 30／27（原版 28／27），留出 48 题为 22／25（原版 23／25）。以下为 80 道已暴露开发题、两个种子的真实调度，共 160 份候选输出。每列为 Original70 → 新 Q。耗时在同一台 Mac 的分开窗口测量，实际决策、分组调用、全部读出、输入与生成计费在内。八行均节省至少一半生成，四组均未双种子提高准确率。重分批后有 2 条输出的判分与逐题回放有差异。[来源留出](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/HELD_SOURCE.json) · [按种子实跑、WAPE 与配对区间](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/live/VERIFIED.json)

| 开发题组 | 种子 | 正确数 | 生成 token | 含输入总 token | 实测秒 |
| --- | --- | --- | --- | --- | --- |
| MathQA 24 题 | 103303 | 12 → 5 | 27,045 → 5,460 | 41,008 → 21,851 | 292.01 → 27.11 |
| MathQA 24 题 | 103307 | 11 → 7 | 21,035 → 5,462 | 34,789 → 21,853 | 177.41 → 28.62 |
| ARC-Challenge 23 题 | 103303 | 18 → 13 | 12,445 → 4,723 | 28,135 → 15,076 | 89.22 → 28.71 |
| ARC-Challenge 23 题 | 103307 | 18 → 17 | 10,811 → 4,781 | 23,531 → 15,270 | 73.32 → 27.85 |
| ARC-Easy 7 题 | 103303 | 6 → 3 | 2,542 → 1,263 | 5,721 → 4,768 | 15.24 → 12.06 |
| ARC-Easy 7 题 | 103307 | 7 → 3 | 3,275 → 1,221 | 7,630 → 4,371 | 20.22 → 11.77 |
| SciQ 26 题 | 103303 | 12 → 13 | 10,425 → 4,250 | 22,511 → 10,229 | 74.43 → 18.42 |
| SciQ 26 题 | 103307 | 15 → 13 | 10,015 → 4,420 | 21,872 → 11,627 | 54.55 → 16.86 |

80 道题中实际调用完整原版 0 次。相对候选自己优先选择的短动作，双种子均能从转原版中获益的题共有 12 道（MathQA 6、ARC-Challenge 3、ARC-Easy 2、SciQ 1）。允许事后调高原版购买次数、但必须按当前 Q 的排序，MathQA 在半数生成预算内最佳为 7／9，原版 12／11。仅扫价格或购买次数未弥合差额。[同费用随机对照、排序与预算上限](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/PURCHASE_AUDIT.json)

另查验历史 MathQA 算术程序，剔除目标题、近似模板以及与封存题面近似的来源后，4,813 个验证过的训练程序进入索引。96 道新作者训练题接受 20 道，答对 16 道。原 24 道 MathQA 开发题接受 5 道，答对 4 道。56 道科学开发题全部弃答。按是否接题分层另抽 8＋16 道真实作者训练题，Original70 在两个种子都答对 18／24；冻结 Q 按实测动作回放为 11／9，先采用程序再回退 Q 为 15／13。程序分支保守计入查询与规范答案的 token；组合路径未实测墙钟。科学检索另用去重 SciQ 段落作确定性双顺序读出，SciQ 相关／等长无关／无段落分别为 13／9／11，ARC-Challenge 为 11／10／14。两项都作为开发诊断。[24 题三策略真实账单](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/paired/AUDIT.json) · [分层总体估计与开发回放](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/paired/TRANSFER.json) · [段落对照](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/passage/AUDIT.json)

再用 119 道配对作者训练题和 80 道开发题检验决策时点。若先付完 64＋160 自然终答再重跑原版，即使事先知道标签，ARC-Challenge 第一种子、SciQ 第二种子也无法在预算内多答对一题。生成前实测 199 道题的双顺序字母读出，4／5 个选项均完整计入，两次共 398 个评分 token。若算术程序一旦接受就必须终答，新 24 道分层训练题即使不收探测费、知道所有正确答案也无法满足双种子目标。允许覆盖程序答案后，即使每道题都付这两次读出，事后改选 6 题可到 19／19（原版 18／18）。这属于可达上限。两次字母读出作均值后，在新 96 题中程序接的 20 题仅答对 1 题。[沉没成本上限](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/PAID_RESTART_BOUND.json) · [付费排序](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/early-probe/RANKS.json) · [两因素检查](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/OPTIONAL_CEILING.json) · [同意与分歧](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/agreement/AUDIT.json)

新抽 384 道未用的 MathQA 作者训练题，事先冻结规则、题号及排除近似模板的方案。历史算术程序接了 77 道（20.1%），其中 66 道正确（85.7%，精确二项 95% 区间 75.9%–92.6%）。两个及以上不同题面模板投同一答案为 34/40，单模板为 32/37。先前 96 题里多模板 10/10 的优势没有在新样本复现。模板可能共用同一算式。 这次只复核程序动作的覆盖率和条件正确率，未比较完整策略与 Original70。下一步针对程序弃答的五选项题学习何时购买更长推理，并在新的未调参开发批次与相同成本的固定分配对照；程序一致票数不作为硬性采用条件。 [384 题冻结与结果](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/replication384/AUDIT.json)

从根目录设置 R、D 如下，使用已校验的本机运行时。复审历史程序还需缓存中固定 SHA 的 MathQA 作者 ZIP，科学段落需要原 SciQ.zip；其路径、成员及校验都在相应的登记和运行器中。恢复上版使用其 FROZEN.json 和 run_allocation_source_q.py。正式 105 题仍封存。

```sh
R="$PWD/runs/2026-11-21-mmlupro-485-m5-pro"
D="$HOME/Library/Application Support/VoC Runtime/project"
cd "$D"
export PYTHONPATH="$D:$R" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.audit-env/bin/python "$R/collect_menu_training_returns.py" "$R"
.audit-env/bin/python "$R/fit_common_menu_q.py" "$R"
.audit-env/bin/python "$R/run_common_menu_q.py" "$R"
.audit-env/bin/python "$R/audit_common_menu_choices.py" "$R"
.audit-env/bin/python "$R/audit_program_strata_policy.py" "$R"
```

### allocation-q-02e94f448273 · 开发 Q

纽约时间 `2026-11-22T19:15:23-05:00` 冻结。上版为 `native-answer-3f2ca3dec7da`。同样给 224 个 token，47 道科学／数值训练题与 96 道 MMLU 训练题偏好的分配相反。本次直接用两种分配的实测配对回报训练 Q，在生成前选 64 推理＋160 终答或 128＋96。每个自举单位包含同一题的两个种子，两来源总权重相等。五个岭回归头分别预测正确性差、生成成本差和总成本差。在部署时，对五头预测取均值，较长初始推理的预期正确率增益超过每 1,024 个新增生成 token 的 0.1 成本时才选它。总 token 另行报告。

| 位置 | 版本与证据 |
| --- | --- |
| Notion | [研究进度](https://app.notion.com/p/418dffaee8d8811a86efdead78870711)，按本版本号登记源留出、开发评估与结论。 |
| 研究站 | [VoC 项目页](http://127.0.0.1:8187/projects/voc) 的当前工作显示相同版本号。[站内实跑报告](http://127.0.0.1:8187/assets/voc/audits/short-option-rotation-development-mmlu-transfer-science-training-range-training-mixed-original-pairs-stratified-capped-tail-budget-split-source-q-live-verified.json) 列入开发实验 `voc-local-run-short-option-rotation-development` 的版本列表。 |
| 模型 | [Q 参数](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/source-q/FROZEN.json) 的 SHA-256 为 `02e94f4482731a1e5d55d8892f53a73461972b4844d7c073542e1504149d9188`。[训练登记](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/source-q/REGISTRATION.json) 固定特征、0.1 价格、两个动作和训练来源。底座仍为 Qwen3-0.6B FP16，固定 revision、底模 SHA-256、Original70 权重与运行依赖均沿用下方上一版本的实际位置。 |
| 代码 | [训练器](runs/2026-11-21-mmlupro-485-m5-pro/fit_allocation_source_q.py) SHA-256 `fb32d5ce74befbe2670d8fd56024f813a1256a9ef7a2998f53494b068c53d75b` · [实际执行器](runs/2026-11-21-mmlupro-485-m5-pro/run_allocation_source_q.py) SHA-256 `54b1a4db49df5f9ff192cb5a231015186b2e1ab53113bcd59d1e62815323453d` · [成本复审](runs/2026-11-21-mmlupro-485-m5-pro/audit_allocation_cost.py)。本版 [代码归档](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/source-overlay-before-common-menu.zip) SHA-256 `4b764b1a86473156f4ba74a78e676dabb130e30d5957409b14b62cb9ba998d51`，已逐文件复核 477 项。 |

只用另一来源训练，整组留出 47 题时，两种子分别答对 31／29 题，原版 28／27，生成 9,165／9,437 对 25,045／22,396，总量 30,118／31,651 对 57,337／52,798。整组留出 96 道 MMLU 时，答对 44／50，原版 51／58，生成 18,711／18,892 对 65,140／64,982，总量 114,026／114,230 对 200,220／200,373。这两项是来源留出的分支回放。所有 143 道题共同拟合的 Q 随后冻结。[两组留出预测与成本](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/source-q/HELD_SOURCE.json)

80 道已暴露开发题的 160 份完整候选输出已跑完。按 103303／103307 顺序，MathQA 为 5／7 对原版 12／11，ARC-Challenge 为 12／16 对 18／18，ARC-Easy 为 5／6 对 6／7，SciQ 为 13／13 对 12／15。八个分种子结果中七个节省至少一半生成；ARC-Easy 第一种子节省 46.62%。四组均未通过双种子联合门槛。 158／160 个候选初始前缀与存档原版完全相同。ARC-Easy 的 103307 种子有两道题在零起始索引 87 和 118 处分歧。两道都走 128-token 分支，模型实跑输出和账单完整保留；对照分支共同的前 64 个 token 相同。 下表为 Original70 → 本版 Q。原版和候选在同一台 Mac 的相邻窗口分别计时，差异包含机器负载变化。[逐题实跑、配对区间](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/source-q/live/VERIFIED.json) · [生成与完整成本的 WAPE](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/source-q/live/COST.json)

| 开发题组 | 种子 | 正确数 | 生成 token | 含输入总 token | 实测秒 |
| --- | --- | --- | --- | --- | --- |
| MathQA 24 题 | 103303 | 12 → 5 | 27,045 → 5,460 | 41,008 → 21,787 | 292.01 → 14.50 |
| MathQA 24 题 | 103307 | 11 → 7 | 21,035 → 5,462 | 34,789 → 21,789 | 177.41 → 15.58 |
| ARC-Challenge 23 题 | 103303 | 18 → 12 | 12,445 → 4,775 | 28,135 → 15,498 | 89.22 → 24.61 |
| ARC-Challenge 23 题 | 103307 | 18 → 16 | 10,811 → 4,757 | 23,531 → 15,809 | 73.32 → 27.96 |
| ARC-Easy 7 题 | 103303 | 6 → 5 | 2,542 → 1,357 | 5,721 → 4,873 | 15.24 → 10.85 |
| ARC-Easy 7 题 | 103307 | 7 → 6 | 3,275 → 1,320 | 7,630 → 4,836 | 20.22 → 9.08 |
| SciQ 26 题 | 103303 | 12 → 13 | 10,425 → 4,250 | 22,511 → 10,229 | 74.43 → 25.36 |
| SciQ 26 题 | 103307 | 15 → 13 | 10,015 → 4,420 | 21,872 → 11,627 | 54.55 → 27.68 |

把 Q 没选的另一个动作也补算后，给每道题挑同一个动作供两个种子使用，即使事先知道答案，仅在 64＋160 和 128＋96 间选择也只有 SciQ 能在预算内双种子各多答对至少一题。将已有分差策略、完整原版，以及科学题另有的固定 16-token 续写一并纳入，在两个种子的生成各减半且总量不增的条件下，知道标签才能得到的组合为 MathQA 13／12、ARC-Challenge 19／19、SciQ 15／16；相对本版 Q 至少分别改选 8、7、3 题。ARC-Easy 的原版第二种子已是 7／7。 下一步在作者训练题上用共同的实测动作回报学习何时选固定短续写、自然终答或完整原版，按来源整组留出后再做整策略对照。 [两动作实测矩阵](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/source-q/alternatives/AUDIT.json) · [较大动作集合的可达上限](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/source-q/alternatives/EXTENDED_MENU.json)

在下方上一版相同的 R、D 与 PYTHONPATH 环境，依次运行以下命令。回退时使用上一版本冻结的 PURCHASE_FROZEN.json 和 run_native_answer_purchase.py；旧版代码包保留了独立指针。

```sh
.audit-env/bin/python "$R/fit_allocation_source_q.py" "$R"
.audit-env/bin/python "$R/run_allocation_source_q.py" "$R"
.audit-env/bin/python "$R/audit_allocation_cost.py" "$R"
.audit-env/bin/python "$R/measure_allocation_alternatives.py" "$R"
.audit-env/bin/python "$R/audit_allocation_extended_menu.py" "$R"
```

### native-answer-3f2ca3dec7da · 开发候选

冻结于 `2026-11-22T18:51:38-05:00`（纽约）。上一轮 47 题配对 Q 在 ARC-Challenge 两种子各少答对一题。新版本将初始推理限为 128 个 token，先对数值选项打分。第一与第二选项的分差小于 0.15 时，允许同一模型再生成最多 160 个终答 token。计入已付的数值读出、重复输入、续写和必要的第二次数值读出。

| 位置 | 对应版本和证据 |
| --- | --- |
| Notion | [研究进度](https://app.notion.com/p/418dffaee8d8811a86efdead78870711)，同步当前开发版本与配对评估。 |
| 本机研究站 | [VoC 首页](http://127.0.0.1:8187/projects/voc) · [逐题播放](http://127.0.0.1:8187/assets/voc/replays/native-answer/index.html)。条目 `voc-replay-native-answer` 显示同一版本号。回放取自 47 道作者训练题、两个种子和四个截断位置；已用 Chrome 验证切换题组、种子、播放、文本与图表同步。匿名请求 401，本人登录后 200，收到的 HTML 与本地 SHA-256 一致（`584085722c42edd5b68d816ddbc8410b4f32cd40035fc6d1f8774b4dac75d488`）。 |
| 模型 | [冻结购买规则](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/PURCHASE_FROZEN.json)，SHA-256 `3f2ca3dec7daba95771c60d1ce9489b3d0c1821145145ad399d48ddcd2fcd607`。冻结文件也保存了未获选的五头回归对照。底座与原版 Q 本轮沿用，均已重算哈希。Qwen3-0.6B FP16 revision `c1899de289a04d12100db370d81485cdf75e47ca`，运行时 `work/p12-qwen-fp16/model.safetensors` SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`。原版 `research/stochastic_voc/budget-online-v1/checkpoints/original70.json` SHA-256 `5497fb1bdf98d9e0ddae4dce72768b56462b6892344aab084ec60e2d6e672baa`。 |
| 代码 | [训练与阈值选择](runs/2026-11-21-mmlupro-485-m5-pro/buy_native_answer.py) · [整策略执行入口](runs/2026-11-21-mmlupro-485-m5-pro/run_native_answer_purchase.py)，后者 SHA-256 `edffb40db2604bdef2ef8f0835cff96765594ca713e5d30fa283a31e82d11f05`。按文件校验的 [版本代码包](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/source-q/source-overlay-before-allocation.zip) 在此次归档的 SHA-256 为 `6ac78f9eb7eaf887dc84ec052b3ef4aacb883354a3960c72c27a07d7b226ed23`，校验通过 471 项。MLX 0.32.4、mlx-lm 0.32.2；运行时内 `requirements-apple-metal.txt` 与 `requirements-handoff.txt` 的 SHA-256 分别为 `2a4b142a6c5311cf03366286a644ce9a7951837b85153b1488f01bd645a858e1` 与 `24d3366d624ca64eb76cb0e71bf2e95696c48a2b4b63ae383acfde9197b34882`。 |

47 道配对训练题按实测样本直接计数，种子 103303、103307 的 Original70 正确数为 28／27，冻结新规则回放为 27／23，生成 25,045／22,396 → 7,900／8,190，含输入总量 57,337／52,798 → 31,805／33,902。四类题面逐类留出后重新选规则为 26／23。不同来源和原短策略正确数的采样率不同，样本计数与总体估计分别保存在冻结文件中。[匹配对照](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/FROZEN.json) · [购买动作的净收益与遗漏](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/MARGIN_DIAGNOSTIC.json)

24 道前瞻 MathQA 开发题选自作者训练集，五个数值选项，抽题前已冻结阈值。作者原包 SHA-256 `7344f30456a7aef3176d4866cc953b35b41bec44eda6b00cdbcfde2876b2f07a`，本批题面清单 SHA-256 `dfee23f3675bf8b35c003f3da246acde5267f236e4c9dc09a3472523aa8ebe32`。[抽题与去重登记](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/prospective-math/REGISTRATION.json)

**整策略结果。** 以下各列均为 Original70 → 冻结候选。MathQA 为前瞻开发，ARC 与 SciQ 为已暴露开发。80 题、两个种子和两个策略共 320 份输出，全部 160 个题目种子的初始前缀逐 token 对齐。四组八行的生成均至少减半，没有一组同时通过两个种子的准确率和成本门槛。两份报告给出每个种子的按题配对置信区间与 WAPE。[24 题结果](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/prospective-math/live/VERIFIED.json) · [56 题结果](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/science-live/VERIFIED.json)

| 数据角色与题数 | 种子 | 正确数 | 生成 token | 输入加生成 token | 实测秒 |
| --- | --- | --- | --- | --- | --- |
| MathQA 24 题 | 103303 | 12 → 6 | 27,045 → 4,302 | 41,008 → 18,577 | 292.01 → 29.84 |
| MathQA 24 题 | 103307 | 11 → 5 | 21,035 → 3,811 | 34,789 → 15,987 | 177.41 → 25.02 |
| ARC-Challenge 23 题 | 103303 | 18 → 13 | 12,445 → 3,646 | 28,135 → 13,893 | 89.22 → 26.08 |
| ARC-Challenge 23 题 | 103307 | 18 → 13 | 10,811 → 3,777 | 23,531 → 14,305 | 73.32 → 25.27 |
| ARC-Easy 7 题 | 103303 | 6 → 4 | 2,542 → 1,147 | 5,721 → 4,518 | 15.24 → 8.40 |
| ARC-Easy 7 题 | 103307 | 7 → 3 | 3,275 → 1,085 | 7,630 → 4,248 | 20.22 → 8.50 |
| SciQ 26 题 | 103303 | 12 → 15 | 10,425 → 3,721 | 22,511 → 11,656 | 74.43 → 18.29 |
| SciQ 26 题 | 103307 | 15 → 12 | 10,015 → 3,866 | 21,872 → 12,378 | 54.55 → 22.72 |

**同预算分支。** 在原 47 道训练题上，最大 224 个 token 从 128 推理＋96 终答改为 64＋160，两个种子正确数从 25／23 提高到 30／27，原版为 28／27。两种子准确率差的配对 95% 区间分别为 [−4.26,25.53] 和 [−6.38,23.40] 个百分点。在另一来源的 96 道 MMLU 作者训练题中，同样改变却从 49／52 降到 43／47，原版为 51／58。均为在真实原版前缀上重采终答的分支测量。用前 64 个 token 是否出现题面之外的新数值决定是否提前终答，两组分别为 25／23 和 50／52。[配对结果](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/PAIRED.json) · [MMLU 24 批回执与逐题评分](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/mmlu-author-training/AUDIT.json) · [条件选择与可达上限](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/ALLOCATION_TRANSFER.json)

**复审命令。** 从项目根目录运行，依赖和基础包获取见 [接手说明](HANDOFF.md)。实跑入口校验已有批次并重建统计；缺失批次才生成，两个入口依次运行。生成任务共用单工锁。

```sh
R="$PWD/runs/2026-11-21-mmlupro-485-m5-pro"
D="$HOME/Library/Application Support/VoC Runtime/project"
cd "$D"
export PYTHONPATH="$D:$R" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.audit-env/bin/python "$R/audit_native_purchase_margin.py" "$R"
.audit-env/bin/python "$R/run_native_answer_purchase.py" "$R" math
.audit-env/bin/python "$R/run_native_answer_purchase.py" "$R" science
.audit-env/bin/python "$R/measure_mmlu_native_allocation.py" "$R"
.audit-env/bin/python "$R/audit_allocation_transfer.py" "$R"
```

**回退。** 需要重现上一版本时，使用 [上一冻结文件](runs/2026-11-21-mmlupro-485-m5-pro/short-option-rotation-development/mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/REFIT_FROZEN.json)（SHA-256 `92e6b8f2cbbc4ec0c8cdf40ae6c8b1f3ffc6e938dc8175102aeb8653738bb464`）和 [原整策略入口](runs/2026-11-21-mmlupro-485-m5-pro/run_stratified_original_transfer.py)。正式独立 105 题仍封存，本版本处于开发阶段。原始批次、原版 Q 和既有论文均可从交接入口取回。

历史证据见 [当前交接](HANDOFF.md)，具体运行由项目研究日志追溯。
