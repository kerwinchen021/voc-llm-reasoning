# Outcomes at reasoning prefixes

The final controller learns from alternative stopping points along the same answer trace. The implementation is in [controller/v68/scripts](../controller/v68/scripts/).

1. [generate_rows.py](../controller/v68/scripts/generate_rows.py) samples a thinking prefix and records a baseline answer trajectory.
2. [collect_exits.py](../controller/v68/scripts/collect_exits.py) requests an answer at candidate stopping points and collects the corresponding hidden-state features. This step uses CUDA.
3. [train_eval.py](../controller/v68/scripts/train_eval.py) estimates stopping and continuation outcomes, trains policies with different cost weights and evaluates them out of fold.
4. [export_policy.py](../controller/v68/scripts/export_policy.py) prepares the parameters consumed by [voc_controller.py](../controller/v68/scripts/voc_controller.py).

The exported [weights and projection](../controller/v68/model/) are included for inference. See the [training guide](../controller/v68/README.md) for the development traces and hardware requirements. The [scope notes](../docs/PROPOSAL_ALIGNMENT.md) explain the distinction between this two-action policy and earlier four-action rollouts.
