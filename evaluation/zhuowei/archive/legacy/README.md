# Four-action evaluation archive

This directory contains the evaluation code and inputs for the earlier GSM8K-trained controller. It makes a single decision per question. For the current token-level policy, use the [v68 demo](../../../../docs/DEMO.md).

| Study | Evidence | Repeat the analysis |
|---|---|---|
| First 50 MATH-500 questions | [Results and grading audit](docs/ZHUOWEI_MATH50_RESULTS.md) | [Saved decisions and scores](artifacts/zc-math50/REPRODUCE.md) |
| 50 additional hard questions | [Protocol](docs/ZHUOWEI_HARD50_PROTOCOL.md) and [results](artifacts/zc-math-hard50/README.md) | [Sharded inputs and scoring](artifacts/zc-math-hard50/REPRODUCE.md) |
| Paired vs. single-action supervision on GSM8K | [Ablation results](artifacts/zc-counterfactual-ablation/report.json) | [CPU replay](docs/ZHUOWEI_COUNTERFACTUAL_ABLATION.md#reproduce-on-cpu) |

## Run the archived tests

Use Python 3.11 and a separate virtual environment. The legacy code has its own versions of `voc_baseline` and `voc_controller`. Start in the repository root and keep the same shell open.

```bash
python3.11 -m venv .venv/zc-legacy
source .venv/zc-legacy/bin/activate
cd evaluation/zhuowei/archive/legacy
python -m pip install -e '.[controller,analysis]' 'math-verify[antlr4_13_2]==0.9.0'
python -m unittest discover -s tests -v
```

Run the linked study instructions from **this directory** wherever they refer to the project root. The MATH-500 grading audits need the [pinned test split](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl). Set `official` to its absolute path and `release=artifacts/zc-math-hard50` for the hard cohort. Use a fresh output directory for each replay.

The [original evaluation guide](docs/ZHUOWEI_EVALUATION.md) also covers new model runs. The archived reports and CPU replays use saved outputs. They do not require downloading model weights.

## MATH-500 fixed-budget pilot

The first ten questions are part of the initial 50. With 256 reasoning tokens the model answered 8 of 10 correctly, averaging 1,004.1 generated tokens. At 768 reasoning tokens it answered 6 of 10 correctly, averaging 1,618. Generated tokens include the final answer. [Pilot and follow-up results](artifacts/zc-math50/cohorts.csv)

[Original source at 3bbf846](https://github.com/kerwinchen021/voc-llm-reasoning/tree/3bbf8461524b305e2704b491bb47c8bce9502bcd) · [Current evaluation package](../../README.md)
