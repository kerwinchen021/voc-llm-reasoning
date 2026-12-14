# External baseline readiness: BOSS

Checked 2026-11-18. **Source execution works; model performance is not reproduced.**

The [BOSS paper](https://arxiv.org/html/2610.26383v1) links the [author's anonymous repository](https://anonymous.4open.science/r/boss-BF00/). Seventeen publicly readable files were downloaded, inspected before execution, and pinned individually by SHA256. No upstream source was changed. BOSS is training-free, so a trained BOSS controller checkpoint is not required. The paper's Llama experiments are separate from our Qwen3-0.6B study.

## Checks completed without a model

The official `configs/smoke_fake.jsonl` command completed its two toy examples. Those examples use the supplied deterministic fake backend, whose token counter counts whitespace-separated words. Its 2/2 and 85 mean units are software smoke results, **not LLM accuracy or transformer token savings**.

Our independent recording wrapper checked 252 synthetic configurations across four author policies, seven budgets, three seeds and three synthetic backend modes. Each ran again with poisoned gold labels, for 504 executions. All reported costs equaled the sum of recorded input and completion counts and respected the cap. Eighteen configurations exercised judging, including nine with invalid judge responses; these also completed without an accounting discrepancy. Prediction and call records were invariant to changing the gold label.

These checks cover software paths; they do not validate the HF backend, benchmark parsing, GPU latency or any published quality claim. Evidence: `artifacts/external-baseline-boss-source-audit/{AUDIT,CASES}.json`. Cases SHA256: `666b52e5efd48eb71f9e68a02c466fdde80a73fa9d7e57b3b433ad372a814f60`.

## Comparison conditions that must be explicit

| Inspected implementation | Consequence for a real comparison |
|---|---|
| Every generation and judge call shares a prompt-plus-completion ledger. Feasibility reserves the entire completion cap. | Equal numerical B is not equal cost to VoC's remaining-output budget. Report realized input/output separately and compare at matched measured resource use. A request can be skipped even if a shorter completion might fit. |
| The HF backend passes plain prompt text to the tokenizer/model; it does not apply a chat template. | A Qwen chat adapter is a disclosed adaptation. Preserve a native-prompt smoke reference; do not silently claim exact author-model reproduction. |
| `count_tokens` disables special tokens, while generation uses the tokenizer's default. | Verify actual prefill IDs against the ledger for the selected tokenizer; models that add special tokens by default may differ. This is a code-level risk, not an observed Qwen mismatch. |
| Judge output is parsed by its first stripped character, with a default four-token completion cap. | Inspect valid A/B output rate on training-only smoke questions before evaluation. Thinking prefixes or explanatory text may not parse. Any nonthinking or constrained-decoding adapter must be declared. |
| Math parsing requires a final-answer marker and applies string normalization. | Preserve the author's internal candidate grouping, but also score final predictions using the shared project grader. Report parsing failures and grader disagreements. |
| Representative length is limited with whitespace splitting, then charged through the backend token counter. | Do not describe the representative setting as an exact transformer-token bound. The actual ledger remains the budget authority. |

Next GPU baseline work should first run a small, fixed training-only interface check, then freeze all adaptations and evaluate the four author policies on one common development partition. Save each actual prompt/output token count, call, seed and elapsed time. Do not use reserved confirmation questions for adapter selection. This external comparison does not modify the already running v6 collection or its frozen selection rule.

## Other requested baselines

The [MetaCtrl author tree](https://github.com/binbin2xs/MetaCtrl) was checked again: main tree `9a0b6fc75506f735fa69089adf06ff8fcde77e3c` contains only `README.md`, with `truncated=false` in the saved GitHub API response. No runnable code or trained checkpoint was found in that inspected tree. This does not establish absence of a release elsewhere. SelfBudgeter author weights remain unverified in the earlier documented search; neither method is a completed numerical reproduction.

The inspected BOSS root listing did not expose a license file. This private inspection snapshot is not included in our redistributed code archives. Our audit script, checksums and observations can be retained independently.

Reproduce the synthetic checks from the project root:

```bash
python -m stochastic_voc.external_baseline_smoke \
  --source work/external-baselines/boss-BF00-20261118 \
  --output artifacts/external-baseline-boss-source-audit
```
