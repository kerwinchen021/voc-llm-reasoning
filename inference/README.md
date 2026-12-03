# Inference

> **v68 + MATH-500 pipeline (2026-12-02) / v68 + MATH-500 流程：**
> - [`run_math500.py`](run_math500.py) runs the v68 controller and matched baselines (`no_early_exit`,
>   `fixed_cap_<N>`) on the same questions and seeds, and writes rows for
>   [`evaluation/zhuowei/score_runs.py`](../evaluation/zhuowei/score_runs.py).
> - [`make_questions.py`](make_questions.py) builds question files and refuses holdout IDs.
> - Commands, fields and cost definitions: [root README](../README.md) §5–§6.
>
> - [`run_math500.py`](run_math500.py) 在同一批题和种子上运行 v68 控制器和对照基线（`no_early_exit`、`fixed_cap_<N>`），输出 [`evaluation/zhuowei/score_runs.py`](../evaluation/zhuowei/score_runs.py) 能读的行。
> - [`make_questions.py`](make_questions.py) 生成题目文件，拒绝测试集题号。
> - 命令、字段和成本定义见[根目录 README](../README.md) §5–§6。
>
> The section below describes the older fixed-budget harness in `voc_baseline/`.
> 下面一节说明的是 `voc_baseline/` 里较早的固定预算框架。

## Fixed-budget harness (`voc_baseline`) / 固定预算框架

`voc_baseline/inference.py` implements a frozen, single-device dense Qwen3
adapter. `runner.py` runs a reasoning phase followed by answer finalization
from the exact token prefix. Model and tokenizer use the same resolved Hub
snapshot. The effective revision, prompt template, token IDs, sampling
settings, device, dtype, and package versions are saved in each run.

Natural `</think>` ends reasoning before the cap. At the cap the solver
inserts a closing marker and starts the answer phase with a separate fixed
allowance. Premature model EOS before the thinking marker is retained as
an invalid answer. Both phases and repeated input processing are accounted
for. Runtime failures retain partial counts flagged as incomplete.

Real generation has not been executed here. The offline fixture validates
the harness using characters instead of model tokens; it is not an inference
backend for benchmarks. A local checkpoint without a Hub revision must be
archived separately to reproduce its weights.

The following action/checkpoint requirements remain future work:

Freeze one open-weight reasoning LLM. Record the model revision, prompt,
tokenized prefix, checkpoint position, decoding settings, and remaining
budget so continuations can be reproduced.

STOP finalizes an answer rather than merely truncating text. CONTINUE
resumes the saved prefix. VERIFY checks an eligible intermediate step using
Python/SymPy. RESTART changes strategy with explicitly documented state
retention and cost accounting.

The four actions must share consistent final-answer and cost conventions.
Verification execution should be isolated, with time/resource limits and
no access to credentials or arbitrary local files; this is an engineering
safety requirement, not an implemented feature.

Record incremental action costs as well as the complete solution cost,
including prefix generation, retries, restarts, and finalization.
