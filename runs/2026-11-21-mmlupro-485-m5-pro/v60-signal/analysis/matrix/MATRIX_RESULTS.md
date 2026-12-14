# VoC 实验矩阵结果（开发数据，2026-11-23）

规则见 MATRIX_PLAN.md（看结果之前写定）。选择集有 1726 行（题目×种子），留出集有 474 行。下表的数字均为选择集上 4 折交叉拟合的折外结果；4 格指面板×种子。

| 变体 | 最差格 Δpp | 平均 Δpp | 最低节省 % | 是否合格（节省 ≥ 50%） |
|---|---|---|---|---|
| `D.cont+switch.signals.gbm.t53` | +1.59 | +4.29 | 51.5 | 是 |
| `D.cont+switch.archived.logreg.t53` | +1.59 | +4.28 | 50.7 | 是 |
| `D.cont+switch.archived.gbm.t51` | +1.59 | +4.53 | 50.5 | 是 |
| `B.fixed_a448` | +1.32 | +3.51 | 54.5 | 是 |
| `C.gated_a384` | +1.32 | +4.27 | 53.5 | 是 |
| `C.gated_a320` | +1.32 | +4.32 | 53.5 | 是 |
| `C.gated_a448` | +1.32 | +4.37 | 53.4 | 是 |
| `v60_full` | +1.32 | +4.37 | 53.4 | 是 |
| `D.cont+switch.archived.gbm.t53` | +1.32 | +4.32 | 52.2 | 是 |
| `D.cont+switch.signals.logreg.t53` | +1.32 | +4.20 | 51.7 | 是 |
| `D.cont+switch.signals.logreg.t51` | +1.06 | +4.13 | 50.2 | 是 |
| `D.stop+cont.archived.logreg.t51` | +0.53 | +3.87 | 53.8 | 是 |
| `D.stop+cont.archived.logreg.t53` | +0.53 | +3.87 | 53.8 | 是 |
| `D.stop+cont+switch.archived.logreg.t51` | +0.53 | +3.35 | 50.1 | 是 |
| `B.fixed_a384` | +0.26 | +3.63 | 56.0 | 是 |
| `D.stop+cont.signals.logreg.t51` | -0.26 | +3.37 | 55.7 | 是 |
| `D.stop+cont.signals.logreg.t53` | -0.26 | +3.37 | 55.7 | 是 |
| `D.stop+cont+switch.archived.logreg.t53` | -0.26 | +3.33 | 50.6 | 是 |
| `D.stop+cont.archived.gbm.t51` | -0.53 | +2.70 | 59.2 | 是 |
| `D.stop+cont.archived.gbm.t53` | -0.53 | +2.70 | 59.2 | 是 |
| `D.stop+cont+switch.signals.logreg.t51` | -0.79 | +2.58 | 51.7 | 是 |
| `D.stop+cont.signals.gbm.t51` | -1.03 | +1.67 | 60.9 | 是 |
| `D.stop+cont.signals.gbm.t53` | -1.03 | +1.67 | 60.9 | 是 |
| `D.stop+cont+switch.signals.logreg.t53` | -1.06 | +2.50 | 52.5 | 是 |
| `B.fixed_a320` | -2.65 | +1.39 | 57.9 | 是 |
| `D.stop+cont+switch.signals.gbm.t53` | -2.68 | -0.56 | 52.8 | 是 |
| `D.stop+cont+switch.signals.gbm.t51` | -3.30 | -0.89 | 50.1 | 是 |
| `B.fixed_a224` | -4.23 | -0.54 | 62.6 | 是 |
| `D.stop+cont+switch.archived.gbm.t53` | -4.33 | -0.43 | 50.9 | 是 |
| `D.cont+switch.signals.gbm.t51` | +2.38 | +4.56 | 49.3 | 否 |
| `D.cont+switch.archived.logreg.t51` | +1.59 | +3.86 | 49.1 | 否 |
| `D.stop+cont+switch.archived.gbm.t51` | -3.30 | -0.04 | 48.6 | 否 |

**按规则选出的赢家**：`D.cont+switch.signals.gbm.t53`（最差格并列 +1.59 的三个变体中，平均节省最高）。

## 留出集（各评一次）

- `D.cont+switch.signals.gbm.t53`：过门 2/4；mmlupro477/103303 +3.03 [-7.1, +13.1]，节省 50.2%；mmlupro477/103307 -2.02 [-11.1, +7.1]，节省 52.7%；tabmwp623/103303 -2.90 [-10.9, +5.1]，节省 50.6%；tabmwp623/103307 +2.17 [-7.2, +11.6]，节省 53.5%
- `v60_full`：过门 2/4；mmlupro477/103303 +3.03 [-7.1, +13.1]，节省 51.2%；mmlupro477/103307 -2.02 [-11.1, +7.1]，节省 53.3%；tabmwp623/103303 -1.45 [-9.4, +7.2]，节省 54.1%；tabmwp623/103307 +1.45 [-8.7, +10.9]，节省 55.4%

**结论**：赢家在留出集上没有复现（2/4，最差 −2.90），也没有好过 v60_full（同为 2/4，最差 −2.02）。每格只有约 100–140 题，95% 区间约为 ±10 pp。v60_full 不需要拟合任何参数，它在不同题目子集上从 +1.32 变到 −2.02，说明单个面板的过门结论受抽样噪声的影响很大。独立验证需要更多的题（按此前的功效分析，每个面板约 700–1,600 题）。
