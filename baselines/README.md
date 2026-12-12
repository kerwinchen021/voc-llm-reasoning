# Comparison policies

Use the baseline that answers the research question. Compare rows within the same cohort and report accuracy together with cost.

| Policy | What it controls for | Settings and evidence |
|---|---|---|
| `no_early_exit` | Value of activating the controller | Same reasoning pipeline, greedy answer limit of 512. [Replication](../results/v68-random-stop-replication/test/RESULTS.md) |
| `fixed_cap_256` | A short, predetermined answer budget | [Original six-policy comparison](../results/v68-math500-20261203/holdout/RESULTS.md) |
| `fixed_cap_384` | Average cost of token-first | Cap chosen on 24 development questions from seven candidates. [Fresh 100-question study](../results/v68-fixed-budget-transfer/test/RESULTS.md) |
| `confidence_w16_p90` | A simple confidence heuristic | Stops when the trailing 16-token geometric mean probability reaches 0.90. [Patch and protocol](../results/v68-math500-20261203/README.md) |
| `random_stop` | Stopping at a similar cost without observing the reasoning state | Uses a development-calibrated probability and depths. [Frozen schedule](../results/v68-random-stop-replication/PROTOCOL.md) |

The [online demo](../docs/DEMO.md) runs v68, controller-off and fixed caps. The [evaluation environment](../evaluation/zhuowei/paper_baselines/REPRODUCE.md) restores the exact study code, including the confidence patch. Study-specific schedules and analysis live with the [results](../results/README.md).

The [17-configuration table](../results/v68-remaining-baselines/RESULTS.md) describes each local adaptation and links to its source. Some policies take several samples and have substantially larger budgets. The [legacy archive](../evaluation/zhuowei/archive/README.md) covers budgeted SelfAssess and other four-action experiments. The older [fixed-budget harness](../voc_baseline/) has its own [configuration guide](../configs/README.md).
