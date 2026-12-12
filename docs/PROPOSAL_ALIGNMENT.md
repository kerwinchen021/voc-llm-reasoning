# From the proposal to the evaluated system

The proposal asked whether counterfactual outcomes could guide an LLM's use of computation. We narrowed the final online decision to **stop now or continue**. A prefix can be evaluated by asking for a final answer at that point and comparing it with later outcomes on the same trace. That makes both the benefit and the cost of waiting observable offline.

| Research question | Implementation and evidence | Interpretation |
|---|---|---|
| How do we represent the current reasoning state? | [Deployment parameters](../controller/v68/model/voc_v68_controller.json) and [inference code](../controller/v68/scripts/voc_controller.py) | Projected hidden states from layers 14 and 21, normalized position, rolling log probabilities and entropy, and thinking length are available at decision time. |
| How can the controller learn from alternative outcomes? | [Exit collection](../controller/v68/scripts/collect_exits.py) and [training](../controller/v68/scripts/train_eval.py) | Training uses candidate exits on saved traces. The deployed policy makes one online decision at each answer token without generating a tree of continuations. |
| How does the importance of cost affect behavior? | [Three operating points and controller-off comparison](../results/v68-math500-20261203/holdout/RESULTS.md) | Accuracy-first, balanced and token-first use different cost weights. Turning the controller off isolates early exit within the same generation pipeline. |
| Can a fixed or state-blind rule do as well? | [Development-selected fixed cap](../results/v68-fixed-budget-transfer/test/RESULTS.md), [random schedule](../results/v68-randomized-stopping/test/RESULTS.md) and [replication](../results/v68-random-stop-replication/test/RESULTS.md) | The learned policy saved tokens against full generation. Both accuracy intervals against the randomized rule included zero. |
| Does the policy transfer? | [Development tasks](../controller/v68/results/dev_qwen3_0.6b_table.md) and [MATH-500 cohorts](../results/README.md) | MMLU-Pro and TabMWP supplied development traces. MATH-500 includes longer and symbolic answers. A numerical answer prompt and the 512-token cap may limit transfer. |

## Scope of the evidence

- The online v68 runner supports STOP and CONTINUE. The earlier [four-action study](../evaluation/zhuowei/archive/README.md) included VERIFY and RESTART. Its calibration, oracle regret and budgeted SelfAssess results concern a different controller. The [supervision ablation](https://github.com/kerwinchen021/voc-llm-reasoning/blob/3bbf8461524b305e2704b491bb47c8bce9502bcd/docs/ZHUOWEI_COUNTERFACTUAL_ABLATION.md) is exploratory GSM8K evidence.
- The [additional verification analysis](https://github.com/kerwinchen021/voc-llm-reasoning/tree/3a27eb4e45b75e0211af7fd7fe5bd2ecda593353/v70) is a separate offline study. The deployed controller does not invoke a symbolic verifier, execute tools or restart generation.
- The [confidence rule](../results/v68-math500-20261203/README.md) and the [17-configuration comparison](../results/v68-remaining-baselines/RESULTS.md) document actual settings. The randomized rule tests whether state information helps at similar mean cost. It makes no self-assessment.
- Reported wall time includes controller overhead. The comparison with no early exit answers a different question from the comparison with Original70. All deployment claims should specify the policy, task, baseline and cost denominator.

[Original development plan](PLAN.md) · [Final evidence](../results/README.md) · [Demo](DEMO.md)
