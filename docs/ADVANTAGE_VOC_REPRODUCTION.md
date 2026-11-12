# Advantage VoC：数据、三个实验与复现

本轮拟合新增的停止相对收益头，回答模型Qwen3-0.6B和上轮LoRA编码器均冻结。正式拟合候选为8种，费用权重为9档，其中8个正权重为资源优化方法，零权重是accuracy-only消融。全部22个配置均保留：14个对照包括固定推理预算、验证、旧置信度停止、共享新训练数据的置信度停止、上轮RiskVoC和零费用权重消融。

代码与登记集合在独立测试前固定。新增256道官方train问题，每个相同prefix对5个动作各采样两次，并加入两个mixed batch上下文。旧640道拟合题的权重为0.25，新题为1；新增题按共同8题组做4-fold OOF。冻结编码器未训练过新增题，PCA仅在各fold拟合部分估计。头选型使用OOF token前沿，正费用权重优先达到训练侧Fixed512准确率，再最小化预测费用与时间；若均未达到则选准确率最高者。完整物理费用校准并非整个流水线的嵌套OOF，独立官方test才是最后验证。

## 三个实验的定义

1. **同准确率的资源**：在相同样本准确率目标下，分别比较完整生成tokens、GPU美元和平均响应秒数。分别优化三种资源，不能把三个独立最优配置说成同一个部署配置。固定百分比目标、Fixed预算准确率目标和全部实际相同准确率的配置对均保留。
2. **同资源的准确率**：给定完整tokens、GPU美元或平均响应预算，比较可达到的准确率差，单位为百分点。命名策略的预算在每个bootstrap draw里随该策略一起变化，避免把有噪声的实测预算当作精确常数。
3. **资源与准确率的关系**：展示22个实测配置与固定预算/VoC费用权重控制变量切片。单模型内拟合有界log-token二次曲线并报告留一配置预测误差，不预设U形或单调性。蓝色GPU费用等高线只在观测token–accuracy凸包内插值；红色效率前沿包含全部方法，不能把baseline位于前沿的部分归功于VoC。另附同时约束美元和响应时间的精确线性规划前沿与差值图。

前沿内点是**输入无关的预期随机混合策略**，不是新的真实运行配置。全部优势数字来自原始均值或前沿优化，不用平滑拟合值计算。共同8题块在所有方法间配对重采样10,000次；不删除不可达draw，只有所有draw可达才报告无条件95%区间。一次serving重复和有限题量不支持普遍优越或总体准确率相等的结论。未忠实复现的论文方法不能列作已经击败的baseline。

## 计量与预算

完整生成tokens包含checkpoint、动作续推/重启和最终答案。GPU美元来自实际batch占用秒数乘当地固定公开L4小时价并除以8；请求响应时间包含共享checkpoint、特征前向、CPU规划和实际动作等待，**不除以8**。CPU/RAM费用和GPU单项费用分列。训练采样、模型加载和空闲计入全会话费用，不能混作单题serving费用，也不因使用免费额度而视为零成本。

累计70美元授权继承上轮关闭账目61.131697美元。独立provider/guest运行时限、完成后五分钟停机和0.80美元储存/网络/关机预留均保留；保守规划上限69.668364美元，不是账单或优惠券余额。本轮只使用新临时L4；原两台已停止VM和100GB磁盘保留。

## 分阶段源码

- 采集与外层驱动：`e2dd4da80420625afcb6d7ad04d416c5befc094a`，原始manifest不改写。
- 第一次测试前修订：`0bb57d583efa76c38348c4af8bac053ad0bb81a1`，同训练数据置信度对照与语义PCA候选，保存manifest-v2。
- 最终拟合/评测：`97b89fa3d23b6000462aba28e3900e3a9f573460`，增加完整冻结向量ridge候选及中间费用档位，保存manifest-v3。

两次修订均在采集阶段核验并部署，早于正式收益头拟合与独立测试。训练侧前128题诊断保存全部候选和负面操作点；它不算独立测试成绩。SOURCE_BUNDLE、两份SOURCE_AMENDMENT与对应SOURCE_DEPLOYED共同限定实际执行代码，不能声称整轮只有一个源码版本。后续分析/导出代码版本与GPU代码另行记录。

## 结束后的复现顺序

先核实provider停止和不透明归档SHA，运行`close_advantage_allocation`关闭累计账目。使用`import_advantage_archive --stage choices`先导入所有模型、测试前状态/特征和来源证明并commit/push，再用该commit的`--seal-commit`导入完整结果。原始字节不得覆盖或重评分后替换。

以下分析命令在仓库根目录执行；`SEALED_COMMIT`替换为已经推送的选择封存commit。本机Python需要project-local的PyArrow时，设置`PYTHONPATH=outputs/analysis-deps-x86:.`；Matplotlib缓存设为`outputs/matplotlib-cache`。

```sh
python -m scripts.audit_advantage_voc --root artifacts/advantage-voc-20261112/run --choice-seal SEALED_COMMIT --train outputs/pinned-gsm8k/train.parquet --test outputs/pinned-gsm8k/test.parquet --output artifacts/advantage-voc-20261112/AUDIT.json
python -m scripts.analyze_advantage_voc --audit artifacts/advantage-voc-20261112/AUDIT.json --root artifacts/advantage-voc-20261112/run --output artifacts/advantage-voc-20261112/analysis.json
python -m scripts.export_joint_v2_tables --analysis artifacts/advantage-voc-20261112/analysis.json --audit artifacts/advantage-voc-20261112/AUDIT.json --output artifacts/advantage-voc-20261112/tables
python -m scripts.plot_joint_v2 --analysis artifacts/advantage-voc-20261112/analysis.json --output artifacts/advantage-voc-20261112/figures
python -m scripts.analyze_advantage_tokens --analysis artifacts/advantage-voc-20261112/analysis.json --root artifacts/advantage-voc-20261112/run --output artifacts/advantage-voc-20261112/TOKEN_EXPERIMENTS.json --tables artifacts/advantage-voc-20261112/token-tables
python -m scripts.plot_advantage_tokens --analysis artifacts/advantage-voc-20261112/analysis.json --tokens artifacts/advantage-voc-20261112/TOKEN_EXPERIMENTS.json --output artifacts/advantage-voc-20261112/token-figures
python -m scripts.diagnose_advantage --root artifacts/advantage-voc-20261112/run --audit artifacts/advantage-voc-20261112/AUDIT.json --output artifacts/advantage-voc-20261112/DEPLOYMENT_DIAGNOSTICS.json --figures artifacts/advantage-voc-20261112/figures
python -m scripts.compare_advantage_operating_points --analysis artifacts/advantage-voc-20261112/analysis.json --root artifacts/advantage-voc-20261112/run --output artifacts/advantage-voc-20261112/OPERATING_POINT_CONTRASTS.json --tables artifacts/advantage-voc-20261112/operating-tables
python -m scripts.build_advantage_training_history
```

审计重新核对官方问题与评分、相同prefix和动作rollout账、物理GPU事件、所有fold/最终头、OOF选择、成本校准、因果决策重放、计时决定的测试题数与预算。若失败则调查实际原因，不通过修改实验记录来通过审计。

实际查看全部10张PNG后，执行`python -m scripts.validate_advantage_exports --visual-qa-confirmed`核验原始SHA、数值CSV和30个PNG/PDF/SVG。由于后续B64复用环境镜像，A64临时资源保留至两轮均完成；当前应使用下述联合清理程序，不能在B64仍需镜像时运行旧的单阶段清理程序。

## B64冻结复核与两批对比的离线复现

B64实际执行源码为`6f37fe8e339e7a3dc833d4dffbd4d79ed5e1c2e5`，模型/因果选择封存commit为`afc396f6cae961c6462f5a8fdf8c53b22a9593aa`。B64仅复用A64模型，不训练；原始75文件、全部1408请求已审计。A64封存commit为`b4044b199353efba3d657eb8c0514af56a6b2e61`。两批不合并显著性结论，保留46个目标/上限对比。

以下只复算已保存数据，不创建GPU。与A64相同，需要原固定官方parquet快照；哈希不符会停止。为了保留原出版图与来源SHA，建议在单独checkout运行分析，不将重新生成的文件当作新增实验。

```sh
python -m scripts.audit_advantage_replication --root artifacts/advantage-replication-20261112/run --choice-seal afc396f6cae961c6462f5a8fdf8c53b22a9593aa --train outputs/pinned-gsm8k/train.parquet --test outputs/pinned-gsm8k/test.parquet --output artifacts/advantage-replication-20261112/AUDIT.json
python -m scripts.analyze_advantage_voc --audit artifacts/advantage-replication-20261112/AUDIT.json --root artifacts/advantage-replication-20261112/run --output artifacts/advantage-replication-20261112/analysis.json
python -m scripts.export_joint_v2_tables --analysis artifacts/advantage-replication-20261112/analysis.json --audit artifacts/advantage-replication-20261112/AUDIT.json --output artifacts/advantage-replication-20261112/tables
python -m scripts.plot_joint_v2 --analysis artifacts/advantage-replication-20261112/analysis.json --output artifacts/advantage-replication-20261112/figures
python -m scripts.analyze_advantage_tokens --analysis artifacts/advantage-replication-20261112/analysis.json --root artifacts/advantage-replication-20261112/run --output artifacts/advantage-replication-20261112/TOKEN_EXPERIMENTS.json --tables artifacts/advantage-replication-20261112/token-tables
python -m scripts.plot_advantage_tokens --analysis artifacts/advantage-replication-20261112/analysis.json --tokens artifacts/advantage-replication-20261112/TOKEN_EXPERIMENTS.json --output artifacts/advantage-replication-20261112/token-figures
python -m scripts.diagnose_advantage --root artifacts/advantage-replication-20261112/run --audit artifacts/advantage-replication-20261112/AUDIT.json --output artifacts/advantage-replication-20261112/DEPLOYMENT_DIAGNOSTICS.json --figures artifacts/advantage-replication-20261112/figures --training-root artifacts/advantage-voc-20261112/run
python -m scripts.compare_advantage_operating_points --analysis artifacts/advantage-replication-20261112/analysis.json --root artifacts/advantage-replication-20261112/run --output artifacts/advantage-replication-20261112/OPERATING_POINT_CONTRASTS.json --tables artifacts/advantage-replication-20261112/operating-tables
```

B64的TRAINING_HISTORY复制的是A64已审计的五个正式训练阶段，不得把B64复核写成第六次训练。全部10图实际查看后，运行`python -m scripts.validate_advantage_exports --public artifacts/advantage-replication-20261112 --visual-qa-confirmed`。两轮都通过后，运行`python -m scripts.compare_advantage_cohorts`，实际查看并排PNG，再运行`python -m scripts.compare_advantage_cohorts --validate-only --visual-qa-confirmed`。

最后，全部原始数据/验证结果/README推送到panfeng-jiang，再使用`scripts.cleanup_advantage_studies`提供两份私有cloud配置与已推送的results commit，才可删除两轮已停止临时VM、自动启动盘和共享镜像。程序校验归档SHA、逐文件已推送字节、provider身份和停止时间，保存原两台VM/盘并检查残留operations/网络资源。私有登录、SSH密钥和配置不上传仓库。实际关闭累计保守账为68.91084美元，当前没有下一轮收费任务。
