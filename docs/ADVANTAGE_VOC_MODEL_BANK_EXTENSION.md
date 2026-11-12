# 正式拟合前的训练诊断扩充

在前128道新增**训练题**上，本地4折回放比较了预测摘要、PCA压缩向量和完整冻结语义向量。完整向量的正则线性头在中等token预算区间表现更好：例如完整向量alpha100在约742 tokens处为81.64% MC正确率，而摘要alpha100在约797 tokens处为79.69%。这些是两个rollout均值的训练侧交叉验证，不是独立测试效果、实际GPU费用或延迟改善；全部八个原型与操作点保存在[训练诊断](../artifacts/advantage-voc-20261112/TRAINING_ONLY_FEATURE_DIAGNOSTIC.json)。

据此，在正式收益头拟合和官方测试开始前，增加`full_ridge100`、`full_ridge1000`两个候选，保留原六个候选。完整向量版本复用同一次付费的冻结1024维编码器前向，采用带权ridge；当特征维数大于拟合样本数时用数学等价的dual解降低CPU开销。独立单元检查验证dual/primal一致、完整坐标保留及序列化复现。训练耗时仍计入已分配VM费用。

同时增加0.075、0.15、0.3三个中间price，保留原有全部19配置。最终注册为**22个真实配置、8个正price候选与14个对照**，拟合候选头为8个。新增中间档位用于更细地测量取舍，而非用插值点冒充实测。模型选择仍使用完整新增拟合bank的OOF目标，测试题不参与选择。

原manifest与manifest-v2均保留，新增[manifest-v3](../examples/cohorts/advantage-voc-20261112/manifest-v3.json)。全部问题与底层采样配置SHA不变；actor与上游LoRA仍冻结；官方测试题数仍按全22配置的timing8耗时决定。累计70美元、provider/guest及完成停机时限不重置，没有新增GPU。

第二份源码修订与远端部署证明使用`SOURCE_AMENDMENT_2.json`、`SOURCE_DEPLOYED_2.json`，链接第一份修订。采集继续使用原`e2dd4da`，正式拟合/评测使用最终部署commit。所有版本及失败/成功原型均保存；本扩充不承诺官方测试一定改善。
