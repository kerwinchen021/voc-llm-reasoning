# Batch-aware VoC：本轮代码、实验与算力进展

更新：2026-11-11（America/New_York）。保存分支：`panfeng-jiang`。

**当前：64道独立题×59配置完成；全部3776评分/决策/资源账审计通过，三实验表格和6组PNG/PDF/SVG图已上传。GPU全部停机，本轮临时VM/磁盘/镜像已删除，累计保守规划USD41.66<45。**
1,408条训练动作评分与384题特征通过审计，174项本地CPU测试通过。
独立主结果为VoC43/64、Fixed512基线45/64，GPU费用少33.53%、平均时间少27.44%，
观察准确率低3.13pp；未证明全面优于强baseline前沿。16道训练题的更有利预览保留作历史证据，
不能代替当前独立结论。详见[完整结果](BATCH_VOC_INDEPENDENT_RESULTS.md)与README；下面早期记录按当时状态保留。

最初美国区域共有14次GPU容量拒绝，覆盖4个区域、9个可用区，包括一次直接被拒的Flex-start请求。
全局GPU配额为1张。后续全球搜索在9次失败后于Singapore成功，不能把早期美国拒绝记录当作当前状态。
早期[容量与清理证据](../artifacts/batch-voc-20261110/CAPACITY_CLOSEOUT.json)保留供追溯。

## 初始实现阶段的记录

1. **定位batch8费用问题。** 旧E数据中控制器CPU约11ms，明显额外等待出现在整批生成返回之前。
   旧worker等待整个`LLM.generate`，快请求无法及时进入最终回答阶段。
   这是结构诊断，还不能当作新系统已经省钱的证明。
2. **实现逐请求完成的调度。** 使用冻结vLLM的`add_request/step`，逐条完成即返回，
   检查精确prefix、seed、采样与停止token；所有新baseline也使用相同改进。
3. **实现新控制器。** 分开预测Stop成功率、各预算的配对正确率/长度增益；
   训练内选择counts或冻结语义特征，再拟合批GPU时间和平均等待时间头，8题联合选择预算。
4. **补充成本对齐。** counts-only资源回归目标去掉线上不会执行的embedding forward，
   采集时真实付出的特征成本仍留在实验账中。语义策略继续完整计入该开销。
5. **登记更密的59配置。** 包括9档固定预算、10档旧VoC、1个旧完整预算控制器、
   9档相同新预测头的token-only、25档联合资源价格，以及5个batch1/4锚点。
6. **实现三组实验的分析和图表。** 因果选择Git封存、官方gold复算、精确引擎请求检查、
   费用/时间独立核算、共同8题block bootstrap、不可达目标保留，以及受控切片拟合。
7. **160项本地测试通过。** 另检查shell语法与Python编译。
   本地测试使用fixture；CUDA兼容性和真实性能仍需GPU smoke。

旧推理包保持原哈希，历史A/B/C/E数据和负结果没有改写。
启动脚本遗漏`--no-scopes`、Mac旧版Bash空数组问题已纠正；
无真实RUNNING记录、结束记录或归档产物时不报告成功。
本地输入错误与provider拒绝分开保存，未算作成功实验。

## 开机前的训练与评测计划

- 冻结`Qwen/Qwen3-0.6B`，revision `c1899de289a04d12100db370d81485cdf75e47ca`。
  不微调基座；GPU采集counterfactual rollouts和冻结特征，轻量控制器用CPU拟合。
- 旧320题只作拟合，新增64训练题：4预算×4重复准确率采集，另加混合预算资源监督，
  计划共1,408条动作记录、176个批次。
- 预留128道未使用问题，来自固定官方GSM8K train快照，与所有训练和历史cohort隔离。
  这是本项目的question-held-out bank，不是官方test split成绩。
- 全59配置先测训练bank前16题的耗时，再在任何新测试生成前选64/96/128中能安全完成的最大题量。
- checkpoint256、追加推理最多1536、最终回答上限4096，没有要求简短回答。
- 模型、配置和全部因果特征/决策先push，再解封答案。
  本轮尚未生成这些新标签、控制器权重或测试成绩。

详细方案见[实验协议](BATCH_VOC_PROTOCOL.md)。论文固定为
[相同准确率、相同资源预算、费用与时间联合变化](THREE_RESOURCE_EXPERIMENTS.md)三组主实验。
新图依赖真实数据；旧E24/B150图保留原标签。

## 算力与预算

需要一台**实际能启动**的CUDA机器：单张T4 16GB或L4 24GB，
推荐4vCPU、至少15GiB宿主内存、100GB磁盘，预留最多10小时。
缓存环境为vLLM0.11.2、PyTorch2.9.0、Transformers4.57.6。
2vCPU/13GiB T4只是尚待真实smoke的备选。

| 当前核实的目录配置 | 整机美元/小时 | 10小时目录估算 |
| --- | ---: | ---: |
| Iowa/Oregon N1-standard-4 + T4 | 0.539999 | 5.40 |
| Virginia N1-standard-4 + T4 | 0.583985 | 5.84 |
| Americas G2-standard-4 + L4 | 0.706832255 | 7.07 |

以上未抵扣优惠券，不是账单，磁盘/网络另计。计时保护仍按更保守的USD1/h，
累计授权保持USD45，不能重置成新一轮45。

8个已分配session累计66,981个向上取整秒；保守规划为
`USD10 + USD3 + 66981/3600 = USD31.605833`。
普通模式再运行最多10小时为USD41.605833；Flex额外预留30分钟为USD42.105833，均低于45。
真实账单和优惠余额未核实。见[累计账本](../artifacts/batch-voc-20261110/ALLOCATION_AFTER_CAPACITY_ATTEMPTS.json)。

## 清理与下一步

两台原VM均`TERMINATED`；无运行中或待分配VM，无临时router、保留IP、恢复盘或快照。
原磁盘保留缓存和历史数据，仍有存储费；未留下稍后可能启动的Flex请求。

获得可用库存或同等机器后，依次完成：真实GPU兼容性与旧/新调度对照；
64题采集、训练内选型、拟合并冻结；全59配置独立评测；
push完整choices后解封审计；生成带baseline的三组图和拟合诊断，更新README并push；
最后归档、停机、清理并复核预算。

目前还不能量化新VoC比baseline好多少；需要这一阶段的真实运行结果。

## 后续全球搜索：登录中断，状态待核实

用户要求继续搜索其他型号/区域，累计授权仍USD45。新增完整全球官方价格快照、
74个有配额的T4/L4/V100候选，以及按整机价格加20%余量向上取整的运行保护；
昂贵V100会缩短运行上限，不把剩余预算重置。164项本地测试通过，源码已推送。
全局私有环境镜像已READY，避免逐区域重装或克隆快照的跨区网络费。

第一项Europe-west4/L4区域bulk请求已被Google接受；随后命令行返回
“Reauthentication failed”，未能完成实例和原operation状态核对。
**目前不能确认是否分配成功或是否正在计费；不能把它归类为库存失败，也不能宣称全部机器已停。**
请求包含36000秒STOP硬保护，恢复登录后先核对原请求，不盲目重复创建。
已实现这一中断点的只核对原operation恢复路径；尚未运行新的训练或评测。
实际新分配时间须在恢复登录后接续旧账本，USD31.605833只是此请求之前的保守规划。
临时全局镜像目前保留供恢复，原盘保留；待结果归档后再清理。

需要用户在Mac终端重新运行既有登录脚本完成Google授权；浏览器工具当前明确返回
“Local browser use is disabled in Work settings”，无法由代理完成交互登录。
登录后继续全部真实GPU流程及三组图，不把fixture或旧实验当作新结果。

## 已找到并启动：Singapore L4

Google重新登录已完成；原Europe-west4 bulk操作最终DONE，返回库存不足，没有分配机器。
随后继续实际申请，九个全球profile失败后，第十个Singapore G2-standard-4/L4成功。
`asia-southeast1-c`实机nvidia-smi为NVIDIA L4、23034MiB、driver580.178.04。
实际profile和累计预算先在e5dbb21推送，再构建SHA封存源码并在隔离工作区执行。
首个legacy-wave smoke已于2026-11-10 20:15:41 UTC启动；此后按注册顺序执行continuous
smoke、64新训练题、训练内选择/拟合、training-bank timing16和64–128题全59配置评测。
测试结果仍未查看；新性能和图必须等choices推送封存与原始数据审计之后报告。

失败的未开机bulk临时对象有时卡STOPPING；增加严格限定本轮名字/标签、无lastStart、
provider insert明确库存错误三项同时满足才删除的清理器，避免重复或并行分配。
全球请求前后保护规划接续为USD32.001642；实际L4整机普通目录USD0.872018928/h，
保护按USD1.10/h且provider36000秒STOP，最坏累计USD43.001642，仍低于45。
USD32.00不是发票或优惠券余额，实际新session在停机后按provider完整起止时间接续。

另外只读检查到Vertex AI Spot A100在3个区域有独立配额，并启用了免费API以备普通VM无库存时使用；
当前普通L4已成功，因此**没有创建Vertex训练任务或第二张GPU**。Vertex价格快照与配额仅作备用，
不混入L4评测或费用估计。两台原VM/原盘保留；当前临时NAT和镜像待运行结束后清理。

## GPU兼容性阶段完成，训练采集进行中

legacy和continuous两种调度各48请求/6批次均完成、运行错误0；已下载并保存原始
manifest、states、batches与engine trace原始字节及SHA。8道开发题上的服务wall分别
239.565118秒和230.904597秒，continuous少3.6151%。这是一次小规模调度检查，
不能用它量化学习控制器优势、总体加速或显著性；独立测试尚未开始/解封。
正式64题/1408 action训练采集于20:24:22 UTC启动；后续拟合、冻结及全部评测按注册顺序继续。

## 训练与冻结阶段完成，1408条真实评分通过复核

64道新题的1408个动作结果、176个资源上下文均采集完成，训练阶段完整墙钟
5280.398秒（约88分钟）；拟合23.783秒。训练输入共384题=旧320+新64，
训练内选semantic、ridge alpha100。嵌套外层新64题的probability MSE为
0.152488，不是最终测试准确率。控制器已冻结，SHA
`8000022e866e84d557e62791936a14bbc40afbd437b3ad86f69f05c0e2a1c44a`。全部1408评分、输入哈希、特征采集和嵌套分组复现通过。

训练内batch-wall/mean-latency预测RMSE分别约9.71秒和
3.04秒；资源预测仍存在误差，
最终三组图必须使用实测开销，不能使用预测值代替。选semantic后，每次新请求的GPU特征
forward也在端到端实测窗口内，不从费用或延迟中扣除。

按已核实整机目录价格，采集阶段约USD1.279、
拟合阶段约USD0.0058；这些是完整session费用的组成，
不能再重复加总。不是发票或抵扣优惠券后的账单。全59配置的training-bank timing16已开始，
随后仅根据耗时选择64/96/128评测题；新保留题的结果尚未读取。

## 准备冻结续评测，171项本地检查通过

完整计时阶段持续运行，暂未开始新保留题。补充了一个独立的冻结续评测入口和云端启动器：
若timing16结束后原session只能记录N=0，可在该session关闭、原始数据归档、累计账本复核
后继续相同模型与注册题库，无须重新支付训练采集开销。新入口不会修改当前正在执行的
E5源码或当前GPU任务；它要求原模型/source SHA一致、无既有test尝试、完整旧费用接续，
并先把旧workflow原文和新runtime-only决定一起封存。新provider/guest截止按累计45计算。

7项新保护测试均通过，全套171项CPU检查通过；另修正审计对JSON整数键序列化的比较方式，
不改变实际测试选量公式。目前续跑功能尚未执行，最终仍需完成真实保留题评测、choices
封存、全量审计和三组图。

## 计时期间再次核实普通L4价格

22:32 UTC重新读取完整官方目录并保存7页原始SHA；Singapore G2-standard-4/L4价格未变：
GPU USD0.6909216/h，GPU+4CPU+16GiB合计USD0.872018928/h。保存新的价格快照及逐SKU
复核报告。若触发冻结续跑，新计费请求之前必须把这份快照推送；新编排记录快照路径/SHA，
最终审计逐字节对照Git并验证报价相对新开机不超过2小时，且与冻结价格一致。
当前仍在原session的training-bank计时阶段，尚未生成新保留题结果。

## 用户询问时的开发侧8题预览（不能当独立结果）

22:42 UTC，训练侧timing16已完成496/944请求；保留题尚未开始。预登记主配置
BatchVoC cost.1/latency.05与Fixed512/batch8的第一个共同8题block均6/8正确（75%）：
基线batch wall29.684815秒、新VoC19.066475秒，GPU费折算每千题USD.712149对.457411，
观察节省35.7703%；平均响应24.195194秒对12.766615秒，观察减少47.2349%。

这8题参与过控制器训练，只有一个开发block，不能估计泛化优势或宣称论文结论。原始两条
完整batch记录按字节保存在development-preview，并记录原行SHA；最终完整timing数据和
独立评测必须保留，之后即使结果不支持优势也不能隐藏这个早期预览。未根据它改模型或配置。

## 完整16题开发预览：仍须独立保留题确认

预登记主配置与Fixed512/batch8的两组训练侧复测均已完成：VoC13/16（81.25%），
基线12/16（75%）。GPU费折算每千题USD.578481对.750873，观察节省22.9589%；
平均响应17.216513秒对24.048736秒，观察减少28.4099%。这些题参与过训练，
只有两组block/一次服务重复；不能当独立优势或统计显著性。此前8题预览原样保留，
新16题两份完整原始batch文件与SHA另存development-preview16。模型和预登记主配置
未因这些结果改动，保留题仍未生成/查看。
## Conditional optimal paths for the joint-resource figure

The joint-resource plot now adds a red VoC path and a dashed baseline path to the
blue empirical isoaccuracy contours. Both dollar and mean-latency caps scale
together relative to the predeclared Fixed512/batch8 reference. At each cap pair,
a linear program first maximizes sample accuracy over expected mixtures of the
measured policies; a second program minimizes normalized resources among
accuracy-optimal solutions. These paths are conditional empirical references,
not additional measured controllers or an assertion that VoC wins everywhere.
Actual configuration markers remain visible. No preference-loss function or
required U-shape determines the contours.

An analytic three-policy case checks infeasible caps, exact optimum accuracies,
mixture weights, and resource feasibility. All 173 local CPU tests passed. This
plot-only change does not modify the frozen generator or controller currently
running on the L4. Independent-test figures remain pending actual measurements.

## 全59配置计时审计通过，64题独立续评测开始

训练侧timing16完整运行5478.923秒，944请求、152批次、错误0。所有944评分、
因果选择、GPU特征、精确引擎prefix/seed/token和资源账复核通过；最大预测复算差
4.55e-13，最长完成后返回间隔0.000911秒。19MB原始计时记录按字节保存，
不会用这16道训练题的表现替代独立结论，也没有据此重选模型或主配置。

首段原始归档成功并停机，完整provider分配11484秒。累计保护规划USD35.510642，
不是发票或抵扣后余额；本段按已核目录估计整机约USD2.782，已包含在累计session中，
不能再加一遍。旧10小时窗口不足以覆盖带25%安全余量的注册保留题，因此先完整关闭，
再封存续评测预算。新普通L4实际恢复成功，仍是相同机器、GPU、冻结E5生成源码和控制器，
不重复采集训练或拟合。仅根据完整计时和剩余累计额度选择64题，未查看保留题结果。

新provider最长30237秒STOP；按USD1.10/h，最坏累计规划USD44.749725<45，
旧费用及USD13历史/存储网络预留全部保留。独立题评测已开始，预期3776请求/608批次，
预计仍需数小时。最终必须等完整归档、choices推送封存和真实数据审计后生成三组图。

## 本机CPU完整重拟合复现通过

从384题的原始特征、标签与资源监督重新执行全部嵌套选择和最终拟合，无新增GPU推理。
本机NumPy2.5.4/SciPy1.18.1与云端2.2.6/1.15.3不同，但整个controller字段最大数值差
仅7.46e-14，训练诊断最大差7.11e-15，均远低于1e-7容差。仍选semantic/alpha100。
重建产物单独保存在私有outputs，不替换原冻结模型；保留题结果未读取。
`CPU_FIT_REPRODUCTION.json`和复现命令文档保存全部检查与环境版本。

## 独立评测期间封存联合预算比较的误差分析

在保留题结果未解封时，补充第三实验的两组命名预算：Fixed512/batch8与预登记主VoC的
费用及平均响应时间。每次共同8题block重采样同时移动同一参考策略的两个预算，
对双方求联合约束准确率并保留不可达样本，共10000次；不把条件区间当作无条件95%区间。
表格与等高线共用同一精确LP优化器。解析三策略案例验证两个约束、美元单位缩放和
不可达区域，全部174项CPU测试通过。未修改云端冻结模型、生成源码或59配置。
这些点位区间不代表整张等高线的同时置信保证，全部前沿比较仍为探索性分析。

## 独立评测、三实验表格与六组图全部完成

64题/59配置/3776请求/608批次生成完成，错误0。独立全部评分、模型选择与精确因果决策、
prefix/seed/token/特征和物理资源账审计通过，最大预测复算差9.10e-13。
完整选择先在ef7e2d1推送封存，再解封答案；raw与审计在120ad78保存。

主配置GPU费少33.53%（配对95%区间6.88%至55.50%），平均响应少27.44%
（11.05%至42.70%）；准确率从45/64降到43/64，差-3.125pp（-10.94至+3.13pp）。
这显示真实取舍，不能证明提高或保持总体准确率。训练侧16题的正向效果没有普遍复现。

三个资源实验全部按预定定义计算：75%样本准确率处费用少44.22%，时间却多12.16%，
且目标重采样可达仅57.82%；80%双方不可达。同Fixed512费用/时间预算，VoC家族前沿
分别低1.76/1.88pp；联合预算低1.76pp，区间均含零。所有有利、不利和不可达目标完整保留。
分析、三行汇总、四份完整比较CSV和报告在d8aad97保存；图和README在cdac790保存。

三张主图（同准确率、同预算、联合等高线）之外，保留59点散点、受控切片拟合/误差带、
预登记主比较区间图。每组有300dpi PNG/PDF/SVG，全部图片和CSV有输入/源码/文件SHA。
图形检查修正了拟合图标题重叠、蓝色标签对比度与上限舍入产生的白色伪影，没有改数据。

## 清理与最终复现检查完成（本提交）

第二Singapore session完整provider分配20126秒，保护费用USD6.149611，接续为
累计USD41.660253，仍低于45。两段Singapore的GPU+CPU+RAM普通目录估计合计
USD7.656811，仅为累计账组成，不能重复加总；不是发票或优惠券余额。

原始归档完整下载、raw与结果已推送验证后，删除本轮临时SG VM、auto-delete boot disk及
全局环境镜像。实际复核运行GPU为0、router0、保留地址0、pending operation0、snapshot0。
原有us-central1-a及us-east4-a两台VM均TERMINATED，两个100GB原盘保留并可能继续收存储费。
`CLEANUP_VERIFIED.json`保留provider原始记录SHA；最终174项CPU测试通过，361个导入原始
文件逐字节复核，六组图、四份表格和文档链接通过检查。没有安排后续自动启动或新GPU任务。

下一阶段优先诊断动作价值/停机选择的校准和训练内权重选择，然后用新问题验证；
不能在这64题上调参再称独立成功。当前三个主实验完成，但未忠实复现proposal论文、
未证明普适优势，仍需更大独立官方测试、多模型/任务和关键消融支持投稿。

