# B150 / C50 / D次级回放复现

选择、模型、完整前缀及分析方法在`c723f53987ba23151c71780e9a95a3fb784251b3`推送后解封。
原B来源4ef05a9，恢复执行器92f8717，C执行器b7c6b52，D模型/回放源码161c8e8。
原始中断文件和所有派生/恢复记录分别保存；不能把原始中断run改成成功。

## 环境和完整性

安装`controller`和`analysis`依赖，使用固定的官方GSM8K train/test parquet。
其SHA256必须与`examples/cohorts/budget-large-20261109/manifest.json`完全一致。
结果由Mac Python3.13/NumPy环境复算；推理来自VM Python3.10.12/vLLM0.11.2/CUDA FP16。
模型版本、chat template、seed、paired prefix和完整token/call账本由审计器另外检查。

```bash
python -m pip install -e '.[controller,analysis]'
python -m unittest discover -s tests -v
mkdir -p outputs/reproduce-budget-20261110
```

先复算不读取B/C答案的D选择；原150题与补充50题分别运行：

```bash
python -m scripts.audit_full_budget_choices \
  --study artifacts/budget-large-recovered-20261110/run \
  --models artifacts/full-budget-selection-20261109 \
  --model-commit 161c8e8145ac70f55a13d8843adc8b7da10f23b3 \
  --choice-commit c723f53987ba23151c71780e9a95a3fb784251b3 \
  --reproduce-training --output outputs/reproduce-budget-20261110/B-secondary.json

python -m scripts.audit_full_budget_choices \
  --study artifacts/budget-supplement-20261110/run \
  --models artifacts/full-budget-selection-20261109 \
  --model-commit 161c8e8145ac70f55a13d8843adc8b7da10f23b3 \
  --choice-commit c723f53987ba23151c71780e9a95a3fb784251b3 \
  --output outputs/reproduce-budget-20261110/C-secondary.json
```

正式raw/CPU/评分审计：

```bash
python -m scripts.audit_budget_trial \
  --study artifacts/budget-large-recovered-20261110/run \
  --trainer artifacts/budget-large-recovered-20261110/training_source.py \
  --seal-commit c723f53987ba23151c71780e9a95a3fb784251b3 \
  --official-train outputs/pinned-gsm8k/train.parquet \
  --official-test outputs/pinned-gsm8k/test.parquet \
  --additional-collection artifacts/budget-sweep-20261109/run/training20 \
  --recovery-origin artifacts/budget-large-20261109/run \
  --recovery-segment artifacts/budget-large-recovered-20261110/segments/segment-001 \
  --recovery-segment artifacts/budget-large-recovered-20261110/segments/segment-002 \
  --output outputs/reproduce-budget-20261110/B-integrity.json

python -m scripts.audit_budget_trial \
  --study artifacts/budget-supplement-20261110/run \
  --trainer artifacts/budget-supplement-20261110/training_source.py \
  --seal-commit c723f53987ba23151c71780e9a95a3fb784251b3 \
  --official-train outputs/pinned-gsm8k/train.parquet \
  --official-test outputs/pinned-gsm8k/test.parquet \
  --additional-collection artifacts/budget-sweep-20261109/run/training20 \
  --output outputs/reproduce-budget-20261110/C-integrity.json
```

## 分析和两种直接效率比较

以下复算原150题主分析；输出必须为新目录，不覆盖保存的原始结果。

```bash
python -m scripts.analyze_budget_trial \
  --study artifacts/budget-large-recovered-20261110/run \
  --audit outputs/reproduce-budget-20261110/B-integrity.json \
  --output outputs/reproduce-budget-20261110/primary

python -m scripts.plot_budget_trial \
  --analysis outputs/reproduce-budget-20261110/primary/analysis.json \
  --output outputs/reproduce-budget-20261110/primary/figures

python -m scripts.compare_budget_efficiency \
  --analysis outputs/reproduce-budget-20261110/primary/analysis.json \
  --question-means outputs/reproduce-budget-20261110/primary/question-policy-means.csv \
  --output outputs/reproduce-budget-20261110/primary/efficiency-comparison.json

python -m scripts.plot_budget_efficiency \
  --comparison outputs/reproduce-budget-20261110/primary/efficiency-comparison.json \
  --output outputs/reproduce-budget-20261110/primary/efficiency-figures
```

对D108点加`--secondary-choice-audit outputs/reproduce-budget-20261110/B-secondary.json`，
并用新输出目录；原始56点和其区间不变。D专图调用`plot_full_budget_secondary`。
C50题替换study及audit路径。合并200题再加：

```bash
--supplement-study artifacts/budget-supplement-20261110/run \
--supplement-audit outputs/reproduce-budget-20261110/C-integrity.json
```

合并D分析还须同时提供`--supplement-secondary-choice-audit outputs/reproduce-budget-20261110/C-secondary.json`。
原始150主终点仍单独保留。所有策略、硬预算、价格、不可行bootstrap和原始负结果不删除。
诊断用`diagnose_budget_values`，可选传同一D选择审计；不重训、不进行测试集选型。

美元/延迟资源网格属于另外的训练split开发题集，不能从B/C的token或solo秒数硬造二维费用面。
其独立原始批计时、价格核验和绘图方法见[资源协议](MEASURED_COST_LATENCY_PROTOCOL.md)。
