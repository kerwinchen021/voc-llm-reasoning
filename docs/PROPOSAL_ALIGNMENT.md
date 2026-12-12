# From the proposal to the evaluated system

The proposal asked whether alternative outcomes at a shared prefix could guide an LLM's use of computation. During training, we record the answer the model would give at each prefix and compare its correctness and cost with later answers on that trace. During deployment, the policy chooses **STOP or CONTINUE** using the current state.

## Why the deployed policy has two actions

The [five four-action experiments in Table 13](PAPER_RESULTS.md#four-action-experiments) tested VERIFY and RESTART on 4,400 development attempts. The accuracy-first variant scored 44.36% at 389 tokens versus 43.11% at 318 tokens for the two-action policy. The extra accuracy was consistent with the larger budget. We kept the simpler rule for live inference.

## From training to evaluation

| Research question | Implementation and evidence | Interpretation |
|---|---|---|
| How do we represent the current reasoning state? | [Deployment parameters](../controller/v68/model/voc_v68_controller.json) and [inference code](../controller/v68/scripts/voc_controller.py) | Projected hidden states from layers 14 and 21, normalized position, rolling log probabilities and entropy, and thinking length are available at decision time. |
| How can the controller learn from alternative outcomes? | [Exit collection](../controller/v68/scripts/collect_exits.py) and [training](../controller/v68/scripts/train_eval.py) | Training uses candidate exits on saved traces. The deployed policy makes one online decision at each answer token without generating a tree of continuations. |
| How does the importance of cost affect behavior? | [Three operating points and controller-off comparison](../results/v68-math500-20261203/holdout/RESULTS.md) | Accuracy-first, balanced and token-first use different cost weights. Turning the controller off isolates early exit within the same generation pipeline. |
| Can a fixed or state-blind rule do as well? | [Development-selected fixed cap](../results/v68-fixed-budget-transfer/test/RESULTS.md), [random schedule](../results/v68-randomized-stopping/test/RESULTS.md) and [replication](../results/v68-random-stop-replication/test/RESULTS.md) | The learned policy saved tokens against full generation. Both accuracy intervals against the randomized rule included zero. |
| Does the policy transfer? | [Development tasks](../controller/v68/results/dev_qwen3_0.6b_table.md) and [MATH-500 cohorts](../results/README.md) | MMLU-Pro and TabMWP supplied development traces. MATH-500 includes longer and symbolic answers. A numerical answer prompt and the 512-token cap may limit transfer. |

## Scope of the evidence

- The [historical MATH-500 study](../evaluation/zhuowei/archive/README.md) evaluated a separate GSM8K-trained controller on two sets of 50 questions. Its calibration, oracle regret and budgeted SelfAssess results belong to that earlier system. The [supervision ablation](https://github.com/kerwinchen021/voc-llm-reasoning/blob/3bbf8461524b305e2704b491bb47c8bce9502bcd/docs/ZHUOWEI_COUNTERFACTUAL_ABLATION.md) is exploratory GSM8K evidence.
- The [additional verification analysis](https://github.com/kerwinchen021/voc-llm-reasoning/tree/3a27eb4e45b75e0211af7fd7fe5bd2ecda593353/v70) is a separate offline study. The deployed controller does not invoke a symbolic verifier, execute tools or restart generation.
- The [confidence rule](../results/v68-math500-20261203/README.md) and the [17-configuration comparison](../results/v68-remaining-baselines/RESULTS.md) document actual settings. The randomized rule tests whether state information helps at similar mean cost. It makes no self-assessment.
- Reported wall time includes controller overhead. The [development comparisons](PAPER_RESULTS.md#development-results) quantify both the effect of early exit within the short-thinking protocol and the total change relative to Original70.

[Original development plan](PLAN.md) · [Final evidence](../results/README.md) · [Demo](DEMO.md)
