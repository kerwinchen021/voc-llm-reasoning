# VoC controller

> **Status 2026-12-02 / 当前状态：** The implemented controller is **v68** (token-level STOP/CONTINUE, Qwen3-0.6B) by
> Panfeng, in [`v68/`](v68/) ([its README](v68/README.md), Chinese). How to run it on MATH-500: see the
> [root README](../README.md) §6. The plan below is the original course design. VERIFY/RESTART are not in v68.
>
> 已实现的控制器是攀峰的 **v68**（逐 token STOP/CONTINUE，Qwen3-0.6B），在 [`v68/`](v68/)，说明见[它的 README](v68/README.md)。在 MATH-500 上怎么运行，见[根目录 README](../README.md) §6。下面是课程最初的设计；v68 里没有 VERIFY / RESTART。

## Original plan / 原始设计

Train a lightweight, uncertainty-calibrated controller on state features
available at the decision point and remaining budget. Use repeated paired
rollout outcomes as offline labels.

Estimate cost-sensitive action values and combine value regression with
within-prefix action ranking. Specify calibration and uncertainty handling
before interpreting value predictions.

The planned action set is STOP / CONTINUE / VERIFY / RESTART. Implement
STOP/CONTINUE first, then the other two actions; VERIFY requires an
eligibility mask for meaningful executable checks.

Ground truth and future rollout outcomes must never be controller inputs
at deployment. Keep prefixes from the same original problem in one split.
No model implementation, fitted parameters, or results are provided.
