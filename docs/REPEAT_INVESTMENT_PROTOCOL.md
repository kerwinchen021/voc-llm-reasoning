# 训练投入对照：同前缀每动作 2 次与 4 次采样

2026-11-08（America/New_York）。补充计划在首轮 30 题仍在采样、尚未查看测试答案或分数时登记；它不追溯成为最初三模型比较的预注册内容。

## 问题与唯一变化

检验额外标签采集成本是否改善控制器的准确率—推理成本位置。基础模型、已有 20 道训练/校准题、推理前缀 token IDs、特征、动作、预算和训练算法保持一致，只增加 repeat=2、3：每动作由 2 次变为 4 次。原始 repeat=0、1 的结果及 states 文件完整保留，增加约 130 条真实 rollout，不重新生成 checkpoint。

保护 `inference.py`、评分、动作、特征、模型拟合及标签代码的 SHA-256，确认与生成旧训练数据的 `b593857` 版本逐字节一致。模型与数据 revision、dtype、依赖版本及题目顺序均核对，训练标签不得来自 test split。已有数据目录绝不覆盖。

新控制器仅训练 **λ=0.1**，epochs=300、ensemble=5、learning_rate=.01、ranking_weight=.2、seed=42，保守决策，与原 λ=0.1 使用相同设置。不增加调参或测试后选择模型。

## 测试隔离及补充评估的范围

首轮三组冻结控制器的比较继续按原协议完成，保留所有原始结果。新控制器拟合结束后，独立的 `seal-choices` 程序只打开测试状态及元数据，不打开 `rollouts.jsonl` 或 `summary.json`；先保存全部 30 题的动作、控制器时间、模型与状态指纹，再允许读取测试结果。测试专门验证结果文件不存在时仍能封存选择。

随后利用首轮完整动作结果表评价新控制器。它是**不使用测试标签训练、选择先封存的离线动作表重放**，不是声称新模型也在首轮物理生成之前在线选择了动作。基础动作前缀、预算、随机种子与可用动作相同；每题每动作的两次测试结果由策略共享。新控制器耗时在恢复后的同型 T4 VM CPU 上测量，动作耗时来自首轮；两部分计时来源明确区分。

执行补充：模型和选择封存后，只读取封存 manifest 中的模型、选择文件、测试状态及测试 manifest 的 SHA-256，写入 `sealed_registry.json` 并提交、push 到自己的分支，之后再解封测试结果。登记文件不包含测试分数。下载后用只读审计入口核对登记指纹、配对种子、完整动作表、原始前缀/结果保留、训练与测试题不重叠以及 token 台账；原始云端文件不重写。

报告新旧 λ=0.1 的题目级配对准确率差、token 差与耗时差，以及新增标签 tokens、GPU 采样时间、CPU 拟合时间。图中保留旧三个 λ 与新增四次重复模型，不只展示较好的点。若收益没有出现，报告负结果；不能用这 30 题反复改方法并继续宣称独立测试。

按同一固定 λ=0.1 还计算 `ΔU=Δaccuracy−0.1×Δinference_tokens/1024` 及配对区间。新增标签的代价为 `0.1×additional_training_tokens/1024` 个 reward 单位；仅在观察到 `ΔU>0` 时给出条件性的回本查询数。若其区间包含零，不宣称已证明回本。此为 token 代理下的效用摊销，CPU 拟合等费用单列，不能当作美元节省或相同准确率保证。

## 同一新增 5 美元内的累计资源限制

此补充取代最初“只安排一次 GPU 运行”的安排，但**不增加授权金额，也不把每次运行都放宽到三小时**。两次 GPU 活跃时间累计最多 10,800 秒，按保守 1 美元/小时规划，另留 2 美元覆盖网络/存储。仍不是实时账单硬上限，费用可能滞后。

只在首轮 VM 停止且 Router/NAT 清理后执行。脚本核对首轮实际 start/stop 时间，第二次云端时限为 `min(90分钟, 10800秒−首轮活跃秒数−120秒安全余量)`；不并行开启 GPU，不增加第三次运行。

**预算驱动的预设回退（仍未查看分数）**：首轮后段题目生成变慢，因此在解封成绩前固定回退规则：剩余至少 80 分钟时目标为 4 次重复；50–80 分钟时仅新增 repeat=2，目标为 3 次重复；不足 50 分钟则不开机。选择完全依赖已用时间，不依赖测试分数。采样上限分别不超过 70/40 分钟，且再预留 15 分钟启动与收尾；OS 关机安排在云端时限前 5 分钟。实际训练次数由数据和模型 metadata 标明，图例也读取真实次数，不能将 3 次写成 4 次。

预计新增约 69k tokens、单张 T4 约 52–60 分钟；实际以输出为准，不缩短 4096-token 完整答案上限。新训练数据、控制器、封存选择与日志单独归档。若采样失败或超时，不发布不完整模型的收益。

## 执行与复现

```bash
# Local fixture/provenance tests, no GPU:
python3 -m unittest discover -s tests -q
# Cloud Shell, ONLY after first run has stopped and budget gate passes:
bash scripts/gcp_cloudshell_extend20.sh
# Both archives downloaded; make a WORKING COPY of the primary raw comparison:
python3 -m scripts.plot_comparison \
  --input outputs/compare30-working \
  --secondary artifacts/REPEAT4/secondary_choices \
  --training-manifest artifacts/REPEAT4/collection/manifest.json \
  --output outputs/compare30-final-figures
# Read-only provenance/completeness audit after unblinding:
python3 -m scripts.audit_compare_study \
  --primary artifacts/TEST30/raw \
  --extension artifacts/REPEAT4 \
  --parent artifacts/long20-v2-20261109/collection \
  --registry artifacts/TEST30/sealed_registry.json \
  --output artifacts/TEST30/analysis/integrity_audit.json
```

绘图会调用修正版 summarize 并写入输入目录的 summary，因此使用工作副本，保留云端原始 summary 不变。除部署成本曲线外，另导出 `training_investment.{png,pdf,svg}`，在两个真实标签投入点分别展示测试正确率和每题推理 tokens，不插值成训练规模规律。图表与模型文件只在实际校验后标记完成。
