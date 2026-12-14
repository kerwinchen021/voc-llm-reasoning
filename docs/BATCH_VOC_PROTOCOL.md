# Batch=8 VoC改进：训练与独立物理评测登记

2026-11-10，旧E结果已解封。本轮设计受其启发，旧B/C/E主结果不改写。
用户明确继续训练和评测、增加真实测量点，按三组受控实验组织论文；累计USD45不变。
用户另明确允许本轮今天超过5次真实阶段commit并上传原分支。

## 可验证的问题与干预

旧Python batching worker要等`LLM.generate`整批返回才resolve各请求，较早结束的请求无法及时开始下一阶段。
E中完整预算VoC的batch8控制CPU平均约11ms；solver额外等待相比各请求自己的engine time，
按0/512/1536预算组约11.15/22.31/8.22秒，固定1536约.031秒。
这是已保存数据的等待诊断，不能单独证明每一项费用差距的因果来源。

先做旧/新调度的同期对照；新实现逐请求完成就返回结果，复用同一个冻结vLLM引擎。
使用固定0.11.2文档的[add_request/step接口](https://docs.vllm.ai/en/v0.11.2/api/vllm/v1/engine/llm_engine/)
及[逐请求完成处理](https://docs.vllm.ai/en/v0.11.2/api/vllm/v1/engine/output_processor/)。
固定规则、旧VoC和新VoC都接受同样的调度改进，系统修复收益不能冒充学习策略优势。
新代码隔离在scripts目录，旧推理包和所有历史数据保持字节不变。

## 训练

新增64个从未使用的问题，所有旧cohort和320训练问题都排除；另冻结最多128题全新测试bank。
旧320题只参与拟合。64新训练题以同一个精确prefix分别执行0/128/512/1536，4次paired rollout。
另测预定混合预算上下文，2次重复；这些混合记录只训练物理费用模型，不重复计入准确率标签。
所有最终回答仍保留4096上限；不增加简短回答指令。

额外候选特征为冻结Qwen3-0.6B最后一个prefix token的隐藏表示，逐状态真实GPU forward。
它不生成新文本，不接收gold。训练内在counts与semantic两个特征家族、ridge1/10/100中选型：
64个新问题4外折，内层3折；旧320题在每个折内都只作拟合，不进入新外折验证。
最终训练选型用4折；开发数字不作为独立确认或正式置信保证。
测试时若使用semantic，必须重新执行并记录全部feature forward时间/次数，不使用预先缓存的测试向量。

分别拟合Stop成功率/成本与各预算相对Stop的配对增益。用训练外折预测的token长度、
预算异质性、继续比例及prefix长度等，拟合非负的批GPU分配时间和平均响应时间头。
训练等价完整成本由该组实际prefix、feature、动作计时构成；不冒充额外在线部署测量点。
新batch控制器联合选择8题预算，优化预测准确率−价格×预测GPU美元−时间价格×预测等待，
从统一预算和token-greedy多个初值做两轮坐标搜索。搜索CPU时间同样计费/计时。

## 更密的真实配置

主要比较固定batch8，预计54配置：

- 固定推理额度0/64/128/256/384/512/768/1024/1536，共9档。
- 原BVoC价格0/.025/.05/.075/.1/.15/.2/.3/.5/.8，共10档；旧D价格.1另保留。
- 相同新预测头的token-only正价格9档，检查真实资源目标而非仅特征变动的贡献。
- 新batch-aware美元价格与时间价格各0/.025/.05/.1/.2，完整5×5网格。
  其中0/0是相同新预测头的accuracy-only对照，不重复生成另一个同名模型。

另保留batch1固定0/1536、batch4固定0/512/1536，共5个跨batch锚点。
总59配置，全部保留，不因表现或拟合外观删点。模型基座始终相同0.6B；
本轮不能直接把旧E不同服务实现的1.7B/4B点并入新的公平比较。

## 样本量与盲法

训练后完整59配置先在训练bank的前16题作纯运行时间测量，不以其正确率选择测试题数。
**在任何新测试生成前**，选128/96/64中满足
`1.25 × timing16_wall × N/16 +1200 ≤ remaining_seconds`的最大N。
若64也放不下，则不启动测试，保存已完成训练和诊断。
模型、配置及全部因果特征/决策先冻结并保留哈希；完整测试choices推送后才解封结果。
测试期间不依据准确率修改模型、档位、题集或提前停止。

## 论文的三个实验

1. 相同准确率：达到60/70/75/80%所需GPU美元与完整响应时间，报告相对强baseline的节省及不可达目标。
2. 相同费用或时间：比较准确率百分点差；预设新VoC(.1美元价格,.05时间价格)为单点主比较，
   固定512/batch8和包含所有固定、旧VoC、新token-only的baseline集合均保留。
3. 同时变化费用与时间：分别画已测方法集合的双约束可行域、准确率等高线和优势图；
   蓝色预算包络、红色参考最优、实际学习策略严格区分。

主要数值根据真实点和经验混合前沿计算，不依赖拟合曲线。
另对固定预算和单价格切片提供有界的平滑拟合/拟合检验，标明估计、范围和不确定性；
不把多变量配置硬拟合成唯一规律，不强制U形、不外推、不添加伪实测点。
配对bootstrap按共同8题批块进行，保留费用、时间、正确率的相关性；
不可行重采样完整保留，不扫描挑显著点。联合面为描述性估计，不作同时置信保证。

## 预算与保存

之前7个session累计66792秒；USD10旧支出与USD3网络/磁盘预留保持，USD1/h保守守护不放宽。
本轮provider最多36000秒，累计最多102792秒，对应保守USD41.55333，低于45。
guest与每phase提前终止并预留归档时间；启动、失败、空闲、特征抽取、CPU拟合和复制都算在session中。
单GPU，禁止连接重试导致重复任务；归档后停机、删除临时NAT/router，再核对实际状态。
每批特征在动作开始前原子落盘，因果选择与已完成批记录逐批flush。
若Spot中断，只能按缺失的结构键恢复：已完成批字节保留，未完成批重新执行完整端到端测量，
保留原失败尝试且不按正确率选重试；模型/题集/价格冻结，全部失败与恢复分配仍计入累计预算。
真实账单/优惠余额仍与这个守护账本分开，磁盘保留仍有存储费用。

原始数据、所有失败、完整choices、模型、三个实验的CSV/JSON及PNG/PDF/SVG均上传panfeng-jiang。
最终README保留全部baseline及负结果；没有预设一定优于所有方法或保证发表。

## 启动中断与常规实例修订

首次527a4c5运行在旧/新调度的首个兼容性阶段被provider明确记录为Spot回收，
实际188.144秒、向上取整189，完整加入历史第8个session；没有伪造guest成功退出。
保守累计变为USD31.60583。旧监督进程已终止，临时router清理，原始workspace将在恢复后先归档。

常规T4区域配额为1，官方SKU核实GPU USD.37/h，4CPU/15GiB内存USD.213985/h，
合计USD.583985/h，仍低于不变的USD1/h守护。接下来在同VM/同GPU/同算法上改用STANDARD，
保留36000秒provider上限、guest/phase保护与完整旧账本；即使用满也仅约USD41.60583。
[常规与Spot调度说明](https://docs.cloud.google.com/compute/docs/instances/provisioning-models)及
[VM运行期限](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime)支持这项运行配置。
这不是更改45美元上限，也不将旧Spot费用点混入新常规实例的公平测量。
新模型和全部baseline统一使用新核实费率；训练bank、测试bank、方法和选样规则保持。

### 可用区容量故障与保留磁盘迁移

常规T4首次启动返回`ZONE_RESOURCE_POOL_EXHAUSTED`，provider记录未产生新的lastStart。
失败操作仍可能推进lastStop，历史已停机session记录保持原始字节，预算重新运行全部8个已保全session的审计，
而非用这个新的lastStop重算之前的运行时间。失败尝试单独保留，不冒充成功实验。
按[官方迁移方法](https://docs.cloud.google.com/compute/docs/instances/moving-instance-across-zones)从已停机磁盘创建快照，
在同一区域其他T4可用区恢复临时磁盘；保留原盘。新建实例同样直接带36000秒STOP上限、无外部IP、无服务账号，
只允许一个运行GPU，并继续USD1/h和累计USD45保护。临时磁盘/快照清理后原盘继续保留。
[容量不足说明](https://docs.cloud.google.com/compute/docs/troubleshooting/troubleshooting-resource-availability)支持改换可用区重试。
所有训练/测试仍统一在同一个成功启动的新实例完成，不混合不同服务费率。

### 同区域T4均无容量后的L4修订（任何新训练/测试之前）

us-east4-a/b/c的常规T4均返回provider容量不足。累计仍为8个已分配session/66981秒。
使用同一份冻结磁盘环境在us-central1-a恢复临时G2-standard-4：4CPU、16GiB RAM、单张24GB L4。
官方目录严格匹配OnDemand G2 Core/RAM及普通L4 SKU，排除Spot、DWS时长和commitment；
核实GPU USD.560040239/h，CPU/RAM USD.146792016/h，合计USD.706832255/h，
仍低于USD1/h守护，运行满10小时的保守累计仍为USD41.605833。
[官方G2创建说明](https://docs.cloud.google.com/compute/docs/gpus/create-gpu-vm-g-series)与
[G2规格](https://docs.cloud.google.com/compute/docs/gpus)；不创建预留或购买承诺。

所有新训练、旧/新调度对照、59个baseline/新策略均在同一台成功分配的L4完成；旧T4点不混入新前沿。
基座权重、包版本、采样、bank、训练折、主比较、测试选量规则均保持，不根据新测试答案修改。
实例创建即设置36000秒STOP，归档后清理临时网络、实例、恢复盘和快照，原盘保留。
NVIDIA-SMI实际硬件记录与官方机器规格/价格分别核对。

### 继续以容量为依据的同价L4区域回退

Iowa a/b也返回库存不足；硬件目录明确L4仅支持central1-a/b/c，下一次试central1-c，
并准备us-east1-d。us-east1/us-west1与central1共享同组Americas普通G2/L4 SKU，
仍逐区域保存实际规格、完整目录快照和核实价格；不把目录的同价误当成运行测量。
全部目标4CPU/16GiB/单L4，合计仍USD.706832255/h，累计USD45和10h硬上限保持。
跨VM账本审计额外检查全局不重叠、单GPU、预登记硬件/区域、每个session完整旧账本接续。
原始配置不因测试答案改变；测试尚未开始。

### 更换GPU家族的同环境回退

所有已试L4位置均库存不足、原T4再次启动也失败，接下来复用已恢复且未启动过的Iowa磁盘尝试N1/T4。
仍为n1-standard-4、15GiB、单T4；普通Americas SKU核实GPU USD.35/h、CPU/RAM USD.189999/h，
合计USD.539999/h。没有混用G2的16GiB内存计价，也不使用DWS或Spot折扣。
成功分配后所有新训练/59配置必须在同一个硬件/profile完成，源代码、题库、测试选量和主比较不变。
尝试依据只有供应状态和费用上限。

### 更小宿主CPU配置的兼容性回退

常规N1-standard-4/T4也无容量，增加明确允许的n1-highmem-2/T4候选：2CPU、13GiB、单16GB T4。
官方规格与SKU核实整机USD.468303/h，继续USD1/h保护。尚未开始训练或测试；
新模型/全部baseline只在同一个最终成功、兼容性通过的实例运行，不跨不同CPU配置拼接新比较。
GPU内存与模型设置不变，宿主RAM是否足够必须由真实兼容性阶段验证，不能用CPU测试代替。

### Oregon区域盘与有界Flex-start请求

继续准备同价T4/4CPU/15GiB的Oregon候选，官方目录核实USD.539999/h。
使用[官方区域启动盘流程](https://docs.cloud.google.com/compute/docs/disks/regional-persistent-disk)，
临时pd-standard区域盘200GiB、a/b双副本，在两个可用区复用同一份环境，原盘保留；
复制盘不会变成新增推理测量点，真实挂载后的服务I/O仍全部计时。

另提供一次有界[Flex-start请求](https://docs.cloud.google.com/compute/docs/instances/create-flex-start-vm)：
N1-standard-4/单T4，等待资源有效期900秒，额外30分钟保守规划预留；
provider运行上限仍36000秒且STOP，最坏规划累计13+(66981+36000+1800)/3600=USD42.105833<45。
单GPU，只有实际RUNNING且带lastStart的官方记录才能启动guest；
失败/超时的pending请求必须删除并保留磁盘，以免parent结束后再分配GPU。
若取消时已RUNNING，先保留真实官方before再停机；不能把PENDING伪写为RUNNING。

GPU匹配独立的DWS Defined Duration OnDemand SKU，CPU/RAM仍用普通N1 SKU；
官方目录当前合计同为USD.539999/h。普通与Flex价格记录不互相冒用。
若请求尚未开始RUNNING就结束，只记失败证据和保守预留，不伪造成功训练或guest退出0。

### 封存前的资源标签修正

若训练内最终选counts-only，则资源头的等价服务标签减去embedding forward墙钟时间，
与该家族部署时不执行GPU特征调用对齐；semantic标签保留该时间。
实际训练采集费用保持完整，原始资源批记录不重写。160项本地测试通过；
最后一次容量申请的f7b12a3源码bundle仍单独保留，此后修正尚未在GPU执行。
新结果须等待可用算力，不从本地fixture推导性能优势。

### 全球单GPU容量搜索与按价格缩短运行上限（测试前修订）

用户授权其他GPU型号和区域，累计预算仍为USD45。保存全球官方目录、实际加速器目录与区域配额，
预先登记74个T4/L4/V100候选；先尝试未试过的欧洲/亚洲区域，再回退其他位置。
A100配额为0，不申请收费资源。区域bulk create的count=min-count=1由供应方选择可用区，
不同时申请多张GPU。所有新训练和59个评测配置在同一个最终通过兼容性验证的实例完成。

从原始已停止的T4盘建立私有全局启动镜像voc-batch-env-20261110，避免每区域重装。
[官方磁盘/镜像计价](https://cloud.google.com/compute/disks-image-pricing)说明创建及从自定义镜像恢复
不收网络传输费；镜像与临时盘的存储计入已有USD3预留，完成后清理，原盘保留。
[区域bulk create](https://cloud.google.com/compute/docs/instances/multiple/create-in-bulk)支持单个区域自动选区。
V100兼容性依据固定版本[vLLM 0.11.2官方要求](https://docs.vllm.ai/en/v0.11.2/getting_started/installation/gpu/)
并须再通过真实driver/model smoke验证，CPU测试不替代GPU验证。

每个候选按普通OnDemand GPU+精确CPU/RAM SKU计价，不混入Spot、DWS或承诺折扣。
运行保护费率=max(USD1/h, 向上取整到0.1的1.2倍整机费率)。初始规划累计USD31.605833，
不是发票金额；历史原始分配时间账本不重置。每次失败申请的整段墙钟时间也作保守规划预留，
实际分配按官方lastStart/lastStop向上取秒、乘对应保护费率接续。
provider运行秒数=min(36000, floor((45-当前累计-0.25)/保护费率*3600))，设置STOP；
guest提前600秒截止。V100等较贵机器因此有更短硬上限。实际实例规格、价格、预算先Git推送，
再打包同一源码启动。题库、模型选择、测试量规则、主比较及封存前不得读取测试结果的规则均保持。
164项本地测试通过；本条修订不声称有新的GPU实测结果。

### 冻结模型的无重复采集续评测（保留题生成前准备）

10小时是单次session保护上限，不是新的预算额度。若完整timing16结束后因为本次剩余时间
不足而记录N=0，允许关闭并归档该session后，在累计USD45剩余额度内继续同一个冻结控制器
和注册题库。此流程只能从成功关闭的training-only状态开始，已有任何test目录或test-phase
记录就拒绝重放。原N=0选择、completed、exit、finished和current-phase原始文本完整保留在
FROZEN_RESUME.json，并先于新测试生成封存；原archive也保留SHA。

续跑不重新采集、不重新拟合、不得更改模型SHA、基座、sampling、4096答案上限、59个配置
或注册cohort。仍调用同一个test_size函数，只根据完整训练侧计时和新保护剩余时间选择
128/96/64；不检查保留题结果。每个原冻结文件与新续跑入口分别按Git版本逐字节校验。
执行清单中的generator revision保持原E5，新编排入口另记commit和SHA，并一同在choices中
推送。审计同时核对初始N=0、时间顺序、续跑source、模型、价格、累计预算和新deadline。

新provider时限从原session官方lastStart/lastStop向上取秒、实际保护费率和失败申请预留
完整接续；预先算不出能完成的注册cohort就不启动收费机器。需先核实新的完整官方普通SKU
快照在2小时内且与冻结L4价格一致。保护默认仍USD1.10/h；可明确登记更紧的费率，至少
USD1/h且高于已核实整机报价10%，保留旧USD3磁盘/网络预留、USD10历史预留和新USD.25停机
余量。不能回删旧session的已登记保护费用或把45当作新额度。每次独立分配都设置provider
STOP和更早guest退出，归档后自动停止。当前只准备代码，尚未触发续跑。

新增7项CPU保护检查；全171项通过。实际读写TEST_SIZE_LOCK的JSON round-trip也暴露并
修复了审计字典键类型问题：序列化后的cohort键是字符串，复核时对预期值做同样JSON
规范化，问题数/计时/估算公式的数值检查保持。GPU上的原执行源码不改动。
