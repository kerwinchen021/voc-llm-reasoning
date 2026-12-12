# Inference and scoring

[Step-by-step example](../docs/DEMO.md) · [Controller](../controller/README.md) · [Grading contract](../evaluation/zhuowei/README.md)

[make_questions.py](make_questions.py) builds a question file from the pinned MATH-500 revision and excludes the original holdout and historical IDs. The [three smoke IDs](smoke3_ids.txt) are for testing the integration. A smoke test does not establish benchmark accuracy.

[run_math500.py](run_math500.py) evaluates each question and seed under every requested method. The following options are available in the demo runner.

| `--methods` value | Behavior |
|---|---|
| `voc_accuracy_first`, `voc_balanced`, `voc_token_first` | Use the corresponding v68 parameter set with a 512-token answer limit. |
| `no_early_exit` | Disable controller decisions and use the same maximum of 512 answer tokens. |
| `fixed_cap_256` | Disable controller decisions and limit answer generation to 256 tokens. Replace 256 with the desired positive cap. |
| `confidence_w16_p90` | Disable controller decisions. Stop once the last 16 answer tokens have a geometric-mean probability of at least 0.90, then read out the boxed answer. |

## Generation and measurement

The [model configuration](../controller/v68/model/voc_v68_controller.json) pins Qwen3-0.6B. The [controller source](../controller/v68/scripts/voc_controller.py) contains the exact prompt. The user message is shown below with the question placeholder.

```text
Solve the following mathematics problem. Reason carefully and explain your complete solution. End with the final answer in \boxed{}.

Problem:
{question}
```

Thinking uses at most 64 sampled tokens with temperature 0.6, top-p 0.95 and top-k 20. The answer stage uses greedy decoding. When a final readout is needed the model receives the numerical-answer prompt and has up to 16 tokens to complete the box. The generation count combines all three stages. Time spent by the controller is included in total solve time. Both the runner and the standalone controller use FP16 for `--dtype auto` on CPU, MPS and CUDA.

### Resume a partial comparison

The output key is `(method, problem_id, seed)`. Reuse the same output file only when resuming the same configuration. Use a new directory after changing the weights, model, prompt, device or precision. Send the matching JSONL file to [score_runs.py](../evaluation/zhuowei/score_runs.py).

### Other experiments

The [six-method holdout](../results/v68-math500-20261203/README.md) used commit `585a68e` and the [confidence patch](../results/v68-math500-20261203/confidence-v68.patch). Use the [frozen study environment](../evaluation/zhuowei/paper_baselines/REPRODUCE.md) for the archived experiments. The current runner supports new comparisons and records the thinking-prefix hash for each attempt. The earlier [fixed-budget harness](../voc_baseline/) has a separate [configuration guide](../configs/README.md) and dependency set.
