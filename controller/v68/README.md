# v68 token-level stopping controller

A frozen Qwen3-0.6B model samples a short thinking prefix and writes a solution one token at a time. Before generating each answer token, the controller reads signals from the current forward pass and chooses **STOP** or **CONTINUE**. The goal is to save tokens while preserving accuracy. The [MATH-500 study](../../results/README.md) measures the trade-off on held-out problems.

![From reasoning traces to a trained stopping policy and online inference](figures/voc_pipeline_figure1.png)

*The figure includes VERIFY and RESTART, which we evaluated in [separate four-action experiments](../../docs/PAPER_RESULTS.md#four-action-experiments). The online v68 controller uses STOP and CONTINUE.*

[Run the demo](../../docs/DEMO.md) · [Development table](results/dev_qwen3_0.6b_table.md) · [Model configuration](model/voc_v68_controller.json) · [Pipeline figure (PDF)](figures/voc_pipeline_figure1.pdf)

## Setup

From the repository root, activate a Python 3.11 environment and run the following commands. All subsequent commands assume the working directory is `controller/v68/`.

```bash
cd controller/v68
python -m pip install -r requirements.txt
```

The [requirements](requirements.txt) include PyTorch, Transformers 5.24.0, NumPy, scikit-learn and Safetensors. Training, evaluation, the tests, the figure and the notebook need no PyTorch: `python -m pip install -r requirements-cpu.txt` (or `make install-cpu`) is enough for them. `make help` lists shortcuts for every command in this guide. Inference supports CPU, Apple MPS and CUDA. The [precision selector](scripts/voc_controller.py) defaults to FP16 on all three devices. Use `--dtype float32` to request FP32 explicitly.

Generating trajectories and collecting hidden states require an NVIDIA GPU. The team's estimates are at least 16 GB of GPU memory for 0.6B and 40 GB for 8B. Controller fitting and evaluation use the CPU and about 8 GB of RAM.

## 1. Run the exported controller

For a single question, the command prints a JSON object. The arithmetic answer in this example is 8.

```bash
python scripts/voc_controller.py --model Qwen/Qwen3-0.6B --weights model --mode balanced \
  --question 'A store sells 3 pens for $2. How much do 12 pens cost?'
```

For a batch, supply a JSONL file with one object per line, such as `{"id":"item-1","question":"What is 2 + 3?"}`. Try five questions on a new machine and check that the answers parse correctly before running a larger batch. Choose a fresh output path for each run.

```bash
python scripts/voc_controller.py --model Qwen/Qwen3-0.6B --weights model --mode balanced \
  --jsonl questions.jsonl --out preds.jsonl
```

### Operating modes

The cost weight λ determines how strongly the training objective penalizes long answers. These out-of-fold development numbers cover **4,400 attempts** on 477 MMLU-Pro and 623 TabMWP questions, each with four seeds.

| `--mode` | λ | Accuracy | Mean generated tokens |
|---|---:|---:|---:|
| `accuracy_first` | 0.05 | 43.11% | 318 |
| `balanced` | 0.20 | 42.89% | 286 |
| `token_first` | 0.40 | 40.82% | 232 |

On the same questions and GPU, Original70 achieved 39.25% accuracy at 725 tokens per attempt. Disabling early exit in the v68 pipeline gave 43.32% at 334 tokens. The [full development table](results/dev_qwen3_0.6b_table.md) compares these baselines with the three modes and fixed caps.

### Reading a prediction

| Field | Meaning |
|---|---|
| `answer` | Content of the final box, or `null` if extraction failed. |
| `action` | `stop` for a controller decision, `natural_end` for a model-generated ending, or `cap` for the answer limit. |
| `stop_at` | Number of answer tokens already written when generation ended or the controller stopped it. |
| `tokens` and `generated_tokens` | Sum of thinking, answer and final-readout tokens. |
| `seconds` and `controller_seconds` | Total solve time and the portion spent on controller features and decisions. |

### Generation settings

The [online runner](scripts/voc_controller.py) applies the model's chat template with thinking enabled and appends `<think>\n`. It uses the following prompt.

```text
Solve the following mathematics problem. Reason carefully and explain your complete solution. End with the final answer in \boxed{}.

Problem:
{question}
```

- **Thinking.** Sample up to 64 tokens at temperature 0.6, top-p 0.95 and top-k 20.
- **Answer.** Decode greedily for up to 512 tokens, checking the stop rule before each token.
- **Final readout.** On an active stop, append `\n\nFinal numerical answer: \boxed{` and decode up to 16 more tokens greedily. On a natural finish or a cap, first try to extract the last boxed answer. Use the readout if extraction fails.

## 2. Evaluate development results

### Re-create the table

To print the [development table](results/dev_qwen3_0.6b_table.md) from the [saved summary](results/dev_qwen3_0.6b.json), run the following command.

```bash
python scripts/make_table.py results/dev_qwen3_0.6b.json --model Qwen3-0.6B
```

To fit and evaluate again after collecting the shards in section 3, run the following commands. Cross-fitting took about one hour on CPU in the original setup.

```bash
PCADIM=64 python scripts/train_eval.py work/exits data/original70_5090.json work/eval.json
python scripts/make_table.py work/eval.json --model Qwen3-0.6B
```

### Evaluation protocol

1. **Match attempts.** Compare methods on the same checkpoint, questions, seeds, device and precision. In `data/original70_5090.json`, the reference results are stored under `base_o70_5090.res`. Each key has the form `panel|id|seed` and maps to `[correct, token_count]`.
2. **Account for all tokens.** Count thinking, solution and final readout. Include any additional verification or restart generations in methods that use them.
3. **Grade each candidate.** For these development tasks, [the grader](grader/voc_baseline/grading.py) evaluates `grade_answer("\\boxed{" + answer + "}", gold, grader)`. The [MATH-500 evaluation](../../evaluation/README.md) uses its own scoring procedure.
4. **Split by question.** Compute the integer SHA-256 digest of `"v68-fold/" + question_id` modulo two. Keep every seed of a question in one fold. Fit on one half and score the other, reverse the roles, then combine the out-of-fold predictions. Inner folds within the training half determine the configuration.
5. **Separate fixed modes from selection.** The three exported modes use the fixed λ values above. The `selected` row chooses the lowest-cost configuration meeting the reference accuracy plus 0.5 percentage points on the training half. If no candidate qualifies, it uses the most accurate candidate, breaking ties by cost. Two other possible selection criteria are minimizing tokens at reference accuracy and maximizing accuracy within the reference token budget.
6. **Report paired differences.** Show accuracy, mean tokens, change in accuracy in percentage points and percentage token savings against the reference. A dataset–seed cell counts as a win when accuracy improves by at least 0.1 percentage points and tokens fall by at least 50%. For formal comparisons, use a paired bootstrap over questions for 95% intervals.

### Reporting experiments

The original reporting plan proposed a table for each model with accuracy, tokens, accuracy difference and token savings for each method and mode. Candidate comparisons included no early exit, Original70, fixed budgets, s1, Dynasor, DEER, EAT, BELT and TERMINATOR. The [17-configuration report](../../results/v68-remaining-baselines/RESULTS.md) identifies which variants were actually measured on MATH-500.

For a parameter sweep, plot accuracy against mean tokens on a logarithmic horizontal axis for each model. Vary λ for v68 and mark each operating point. For ablations, change one feature group, prediction head, policy or readout position at a time and report the balanced setting. Freeze the settings before the formal test, keep development results separate and identify retrospective analyses explicitly.

## 3. Train from saved trajectories or new data

### Step 1. Obtain trajectories

For the original Qwen3-0.6B experiment, follow the [trajectory download instructions](../README.md) from the repository root, then return to `controller/v68/`. The file `data/rows.jsonl` contains one record per question and seed for seeds 103303, 103307, 103311 and 103313. Replace the checkpoint placeholder below with the local path to the model that produced the trajectories.

```bash
mkdir -p work
MODEL=/path/to/local/checkpoint
ROWS=data/rows.jsonl
```

To generate a new cohort, set `MODEL` to a local Hugging Face checkpoint directory. The original generator expects the tokenizer's chat template to return a list of token IDs. If it returns a mapping, extract its `input_ids` before converting to a list, as the [online runner](scripts/voc_controller.py) does. The saved trajectories bypass that generation step.

```bash
ROWS=work/rows.jsonl
python scripts/generate_rows.py --model "$MODEL" \
  --cohort data/cohort477.jsonl:mmlupro477 \
  --cohort data/cohort623.jsonl:tabmwp623 \
  --dtype float16 --out "$ROWS"
```

Use `--think 0` for a model without a thinking stage. For a short check, add `--limit 5` to the generator and `--smoke` to the collector, with separate output paths for the check. Keep the MATH-500 test questions out of training and parameter selection.

### Step 2. Collect candidate exits and hidden states

Set `MODEL` to the local checkpoint that produced the selected trajectories. The collector must use the same precision as the generator. For the original model use revision `c1899de289a04d12100db370d81485cdf75e47ca`.

```bash
python scripts/collect_exits.py "$MODEL" "$ROWS" work/exits --sub 128 --dtype float16
```

The collector reads layers at half and three quarters of the model depth, layers 14 and 21 for Qwen3-0.6B. It writes `shard_*.jsonl`, `shard_*.npy` and `pca.pt` into `work/exits/`. On an RTX 4090, generation and collection for 0.6B took roughly three and five hours respectively. The team estimated about ten times as long for 8B.

### Step 3. Fit and score

Use the cross-fitting commands in section 2. For a different model, supply its own Original70 results. If those are unavailable, pass `-` as the second positional argument to `train_eval.py` to use that model's unmodified base trajectory as the reference.

### Step 4. Export a deployment copy

The exporter fits on all development trajectories and saves the three sets of policy weights, standardization parameters, stop predictor and metadata. Its metadata assumes the original Qwen3-0.6B architecture and settings. For another model, update those assumptions before deployment. Save the candidate export separately from the published weights.

```bash
mkdir -p work/model
PCADIM=64 python scripts/export_policy.py work/exits work/eval.json work/model/voc_v68_controller.npz
cp work/exits/pca.pt work/model/
```

### Step 5. Run the new controller

Repeat section 1 with `--weights work/model` and the corresponding checkpoint. Use the out-of-fold estimates from section 2 when reporting performance. The exporter's in-sample estimates describe fitting on all available development data.

## 4. Change the controller

| Component | Implementation | Current setting |
|---|---|---|
| State features | `load()` in [train_eval.py](scripts/train_eval.py) | Two 64-dimensional PCA projections plus position, four rolling log-probability and entropy features, and thinking length give 134 features. Set `PCADIM` to change the number of retained components. |
| Stop predictor | `Model` | Logistic regression estimates the probability of a correct answer if the model exits now. The policy uses the 16-position rolling mean of those probabilities. |
| Policy | `policies()` | A sigmoid maps the weighted sum of standardized features, rolling stop probability and bias to a stop probability. Training uses the exact expected-utility gradient with Adam for 300 steps. At deployment, stop when the probability exceeds 0.5. |
| Utility | `LAMS` | Utility equals the correctness indicator minus λ times tokens divided by 1,024. The default sweep is `0 0.05 0.1 0.2 0.4 0.8`. Larger λ penalizes longer runs more heavily. |
| Selection | `MARGIN` | The default margin over reference accuracy is 0.5 percentage points. |
| Layers, readout and exit locations | [collect_exits.py](scripts/collect_exits.py) | Change `layers`, `NUDGE` or the candidate positions to test alternatives such as exiting at line boundaries or after a complete number. |

For policy changes that use the saved features and exits, `Batch.evaluate` computes expected accuracy and token cost directly from the recorded outcomes. Repeat step 3 and regenerate the table. This takes minutes to roughly one hour. Changes to the recorded layers, readout or candidate exits require a new collection run.

## 5. Tests, error handling and troubleshooting

### Tests

```bash
python -m pytest tests -q        # or: make test
```

The 29 tests run on CPU in about 10 seconds and need no model download. They cover the torch-free decision rule in [voc_policy.py](scripts/voc_policy.py), the exact gradient in `Batch`, the grader, input validation, and an end-to-end run of `train_eval.py`, `make_table.py` and `export_policy.py` on a small synthetic bank built by [make_synthetic_bank.py](scripts/make_synthetic_bank.py). One test checks that the committed [results](results/dev_qwen3_0.6b.json), the development table and the exported weights still agree. The [online runner tests](../../tests/test_voc_controller.py) use a fake model and run with `python -m unittest discover -s tests` from the repository root when PyTorch is installed.

`make demo` runs the whole training pipeline on the synthetic bank in under a minute. `make figure` redraws [the accuracy–token plot](figures/dev_tradeoff.png), and the [analysis notebook](notebooks/dev_results_analysis.ipynb) reads the committed results from the repository root, `controller/v68/` or `controller/v68/notebooks/`. `make bench` reports the cost of the decision rule, about 20 µs per answer token on one CPU core.

### Error handling

Each script checks its inputs before doing heavy work and exits with a one-line message and status 2 instead of a traceback.

| Script | Checks |
|---|---|
| `voc_controller.py` | Weight files present with consistent shapes and all three modes; `pca.pt` present; the model has the layers the weights read; exactly one of `--question` or `--jsonl`; `--cap` positive. In a batch, a malformed JSONL line is reported on stderr and in the output as `{"line": n, "error": ...}`, the rest of the batch continues, and the exit status is 1. |
| `train_eval.py` | Argument count, the exit folder and its shards, required row fields, at least eight questions, the reference file and its keys, and numeric `LAMS` or `MARGIN` values. |
| `make_table.py` · `export_policy.py` | Missing or malformed result files and empty summaries. |

### Troubleshooting

| Symptom | Fix |
|---|---|
| `missing controller weight file(s)` | Pass `--weights model` from `controller/v68/`, or the folder written by `export_policy.py`. |
| `missing .../pca.pt` | Copy `pca.pt` from the `collect_exits.py` output folder next to the exported `.npz`. |
| `the weights read layers ... but ... has only N layers` | The weights belong to another model. Collect exits and export again for this checkpoint. |
| `ModuleNotFoundError: torch` | Online inference needs `requirements.txt`. Training, tests and tables only need `requirements-cpu.txt`. |
| `features in the weights but the metadata implies ...` | `PCADIM` at export time differs from `pca_dim` in the JSON. Export again with the same value. |
| Slow on CPU | Expected for online inference. Use `--device mps` on Apple silicon or CUDA. Training and evaluation are CPU-only by design. |

## 6. File guide

| Path | Contents |
|---|---|
| `figures/` | Pipeline diagram in PNG and PDF, and the development trade-off plot |
| `model/` | Exported `voc_v68_controller.npz`, `voc_v68_controller.json` and `pca.pt` |
| `data/` | Development cohorts, reference scores and optional downloaded trajectories |
| `grader/voc_baseline/` | Development scoring code |
| [generate_rows.py](scripts/generate_rows.py) · [collect_exits.py](scripts/collect_exits.py) | Base trajectories, exit outcomes and state projections |
| [train_eval.py](scripts/train_eval.py) · [make_table.py](scripts/make_table.py) | Cross-fitting and development tables |
| [export_policy.py](scripts/export_policy.py) · [voc_controller.py](scripts/voc_controller.py) | Deployment export and online inference |
| [voc_policy.py](scripts/voc_policy.py) | Torch-free weight loading, validation and the per-token stop rule |
| [make_synthetic_bank.py](scripts/make_synthetic_bank.py) · [plot_results.py](scripts/plot_results.py) · [benchmark_policy.py](scripts/benchmark_policy.py) | Synthetic test data, the trade-off figure and the speed benchmark |
| `tests/` · `notebooks/` | Unit and integration tests, and the results notebook |
| `Makefile` · `requirements-cpu.txt` | Command shortcuts and the torch-free environment |
| `results/` | Qwen3-0.6B development results and table |
