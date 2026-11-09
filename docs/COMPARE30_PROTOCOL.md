# 冻结控制器的 30 题独立比较协议

2026-11-08（America/New_York）；在查看本轮答案及分数之前固定。

用户新增授权 5 美元。历史轮次与本轮分别记录，本轮不以教育 credits 或未出账的 $0 当作免费。本协议和代码先提交到 `panfeng-jiang`，再启动计算。

## 固定设置

- 冻结基础模型 Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`，FP16。
- GSM8K **test** revision `740312add88f781978c0658806c59bc2815b9866`，selection seed=20261108，30 题；不得与已有 13 训练/7 校准题重叠，重叠在加载 GPU 模型前拒绝。
- prefix seed=42，checkpoint=256，动作 allowance=512，完整答案上限=4096，remaining=4608；temperature=.6/top_p=.95/top_k=20，Verify protocol v2。
- 每个 eligible 动作采样两次。固定策略 Stop、Continue、Verify-else-Stop、Restart-else-Stop；冻结保守控制器 λ=0、0.1、0.8，共三个，不在测试后重训或挑选新 λ。报告全部预先选择的点。
- 控制器文件为 `artifacts/tradeoff-dev20-20261108/model-penalty-{0,0.1,0.8}.json`；执行前记录 SHA-256，执行 manifest 再记录实际加载的文件哈希。

## 独立性与成本

每道题先生成 checkpoint，然后让所有冻结控制器选择动作，并将选择写入磁盘，之后才生成该题的动作结果。控制器只读取状态和合法动作；不读取最终金标准或同题其他动作结果。多个策略共享相同动作的配对结果，避免重复付费生成；这是冻结单步策略的配对评估，不是对测试结果重新选动作。该目录 purpose=`compare`，训练入口拒绝读取它为标签。

按题目平均重复结果，再统计准确率、全生成 tokens、全部输入 tokens、工具调用与耗时、前缀/动作/eligibility/控制器总延迟。共享前缀对每个部署策略计入一次；实际实验生成全部 fork 的费用另行累计，不把整个测试实验的花费当作一次部署开销。控制器计时在同一真实 GPU VM 上测量。

配对题目 bootstrap 20,000 次，固定 seed=42，报告各策略相对 Continue 的差和区间；这不是跨多个比较点的同时置信带。画固定规则及随机混合上包络，不能只挑一个容易击败的对照。错误、无效答案保留；任何采样不完整/运行错误都会禁止生成可报告的最终曲线。

30 题仍是小规模独立检验，不足以保证检出小幅准确率差异。完整 proposal 的置信早停、预算匹配 metacognitive baseline、MATH-500 和消融仍需后续完成；本轮不能证明优于所有模型。测试后若修改方法，这些题视为已使用的评估/开发资料，最终确认另取未看过的新题。

## 算力和停机

优先恢复已有 us-east4-a / n1-standard-4 + 1 T4 Spot；不并行开启第二台机器，不重训基础 LLM，不升级全部包。预计约 1.5 小时，实际以完整输出为准。

150 分钟采样超时、170 分钟 OS 备用关机、180 分钟云端最大运行时间 STOP，完成或失败后停止实例并删除临时 Router/NAT。新轮按每小时 1 美元的保守运行预算预留最多 3 美元，另留 2 美元覆盖存储/网络等；这是基于时间的保守规划，**不是实时账单硬上限**。账单仍滞后，若实际价格或配置超出此规划则不启动。

价格依据为官方 [GPU pricing](https://cloud.google.com/products/compute/gpus-pricing)、[VM pricing](https://cloud.google.com/products/compute/pricing)、[NAT pricing](https://cloud.google.com/nat/pricing)。GPU 与 CPU/内存、磁盘分别收费；Public NAT 还收取每实例/小时、IP/小时与处理流量费用。当前准备复用已安装环境及模型缓存，避免大规模重新下载。初始版本仅安排一次运行；在尚未查看测试分数时另行登记了 [训练投入对照](REPEAT_INVESTMENT_PROTOCOL.md)，它仍受同一新增 5 美元、两次累计 3 小时的限制，具体门槛见补充协议。

## 本地验证与执行

```bash
python3 -m unittest discover -s tests -q
bash -n scripts/gcp_cloudshell_compare30.sh scripts/gcp_compare_vm.sh
# Cloud Shell, after unpacking the source archive:
bash scripts/gcp_cloudshell_compare30.sh
# Local CPU summary from downloaded results; no new inference:
python3 -m voc_controller summarize-comparison --input PATH/outputs/compare30-001
# After a completed, error-free real comparison; local CPU only:
python3 -m pip install -e '.[analysis]'
python3 -m scripts.plot_comparison \
  --input PATH/outputs/compare30-001 --output outputs/compare30-figures
```

Cloud Shell/VM 日志、模型哈希、源文件指纹、原始输出、最终停止状态和费用限制一并归档；每阶段及时提交并 push 到自己的分支。

正式图导出 PNG、PDF、SVG，展示全生成 tokens 与含控制器的实测延迟两种横轴，全部固定策略及三个冻结 VoC 点均保留。误差线按题目配对重采样；图表脚本与评估报告的准确率差区间自动核对。不平滑或虚构中间预算点。布局检查使用带有醒目标识的本地 fixture，不能当作研究结果。

### 运行期间的分析实现补充（未查看答案或分数）

随机混合对照已在开跑前的研究计划中提出；此处记录运行期间补齐的实现细节，不追溯声称这些细节都已事先注册。另报告控制器相对“相同预算下最优固定策略随机混合”的准确率差：混合权重不依赖题目，最多需要两个固定规则。对每个共同的题目重采样样本重新计算其上包络，区间仅作探索性诊断；若任何重采样预算没有可行固定规则，则区间记为缺失并报告可行比例，不静默丢弃样本。VoC 实线与固定规则虚线均表示对应策略集合的可达混合，不宣称未测 λ 自动落在连线上。全部原始点继续显示。
