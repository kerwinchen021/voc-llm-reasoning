# VoC: a token-level stop controller for reasoning LLMs (Panfeng-Final)

A frozen reasoning model (Qwen3-0.6B) thinks briefly, then writes its solution one token at a time. Before every token, a
small controller reads signals the forward pass has already computed (two hidden layers, token confidence, position)
and decides **STOP** (write the final answer now) or **CONTINUE**. The decision costs no extra tokens. The controller
has 136 policy weights per operating mode and is trained on CPU with an exact gradient over "banked" exits: answers the
model would give if forced to stop at every token.

![Pipeline](figures/voc_pipeline_figure1.png)

**Headline (development set, out-of-fold):** on 4,400 runs (1,100 questions × 4 seeds), the balanced controller reaches
**42.89 % accuracy with 286 tokens per question**. The reference method (Original70) gets 39.25 % with 725 tokens on the
same runs: **+3.6 points with 61 % fewer tokens**.

中文说明见 [docs/README_zh.md](docs/README_zh.md)（本分支原来的说明）。

---

## Contents
1. [Results](#1-results)
2. [Repository layout](#2-repository-layout)
3. [Installation](#3-installation)
4. [Environment setup](#4-environment-setup)
5. [Usage examples](#5-usage-examples)
6. [Reproducing the experiments](#6-reproducing-the-experiments)
7. [Analysis scripts and notebook](#7-analysis-scripts-and-notebook)
8. [Testing](#8-testing)
9. [Error handling](#9-error-handling)
10. [Performance](#10-performance)
11. [Improving the controller](#11-improving-the-controller)
12. [Troubleshooting](#12-troubleshooting)
13. [Branches of this repository](#13-branches-of-this-repository)

---

## 1. Results

Qwen3-0.6B, fp16, MMLU-Pro (477 numeric questions) + TabMWP (623 questions), seeds 103303/103307/103311/103313.
Every number is out-of-fold: questions are split in two halves, every configuration is fitted on one half and scored on
the other, in both directions. Source: [`results/dev_qwen3_0.6b.json`](results/dev_qwen3_0.6b.json) (`make table`).

| Method | Accuracy (%) | Avg tokens | Δ acc vs reference (points) | Token saving | Cells won |
|---|---:|---:|---:|---:|---:|
| Reference (Original70) | 39.25 | 725 | 0.00 | 0.0 % | — |
| No early exit (base chain of thought) | 43.32 | 334 | +4.07 | 54.0 % | 8/8 |
| Fixed answer cap 256 | 37.91 | 273 | −1.34 | 62.4 % | 4/8 |
| Fixed answer cap 320 | 39.14 | 297 | −0.11 | 59.1 % | 4/8 |
| **VoC · accuracy-first (λ = 0.05)** | 43.11 | 318 | +3.86 | 56.2 % | 7/8 |
| **VoC · balanced (λ = 0.2)** | **42.89** | **286** | **+3.64** | **60.6 %** | 6/8 |
| **VoC · token-first (λ = 0.4)** | 40.82 | 232 | +1.57 | 68.0 % | 4/8 |

*Cells won:* dataset × seed cells where accuracy is ≥ 0.1 points above the reference **and** tokens are ≥ 50 % lower.

![Accuracy–token trade-off](figures/dev_tradeoff.png)

At equal tokens the three controller settings sit 2–7 points above the fixed-cap line (`notebooks/dev_results_analysis.ipynb`, §3).
These are development-set numbers; the sealed test questions are not in this repository.

## 2. Repository layout

The v68 deliverable is self-contained in the folders below. Everything else at the top level comes from the two merged
branches (see [§13](#13-branches-of-this-repository)) and is kept for provenance.

```
README.md                  this file            docs/README_zh.md   the original Chinese README of this branch
Makefile                   one-line entry points (make help)
requirements.txt           full stack (GPU)     requirements-cpu.txt  CPU-only stack     environment.yml  conda env
pytest.ini                 default test suite = tests/v68

model/                     deployable controller: voc_v68_controller.{npz,json} (3 modes), pca.pt
data/                      rows.jsonl (4,400 base trajectories, token ids), cohort477/623.jsonl (dev questions + answers),
                           original70_5090.json (reference method, per run)
grader/voc_baseline/       answer grader used by every method
scripts/
  generate_rows.py         ① base trajectories (GPU)
  collect_exits.py         ② forced exit at every token + hidden states + PCA (GPU)
  train_eval.py            ③ cross-fitted training and evaluation of all controllers (CPU)
  export_policy.py         ④ export deployable weights (CPU)
  voc_controller.py        ⑤ online inference with the controller (GPU, CPU works for smoke tests)
  voc_policy.py            torch-free decision rule shared by ⑤ and the tests
  make_table.py            Markdown table of a ③ output
  plot_results.py          accuracy-token figure of a ③ output
  make_synthetic_bank.py   tiny synthetic ② output for demos and integration tests
  benchmark_policy.py      CPU cost of the decision rule
results/                   committed development results (see results/README.md)
figures/                   Figure 1 and the trade-off plot
notebooks/                 dev_results_analysis.ipynb
tests/v68/                 unit + integration tests of the deliverable
v70/                       optional sampled-VERIFY experiment (see docs/README_zh.md §4.5)
```

## 3. Installation

```bash
git clone -b Panfeng-Final https://github.com/kerwinchen021/voc-llm-reasoning.git
cd voc-llm-reasoning
python -m venv .venv && source .venv/bin/activate      # Python 3.10–3.12

pip install -r requirements-cpu.txt   # CPU only: train/evaluate the controller, tests, figures, notebook
pip install -r requirements.txt       # + torch and transformers==5.24.0 for online inference and data collection
# or: conda env create -f environment.yml && conda activate voc
```

Check the install: `make test` (29 tests, about 10 s on CPU) and `make demo` (full CPU pipeline on synthetic data).

The repository is large (merged history and archived runs). To fetch only the deliverable:
```bash
git clone --filter=blob:none --no-checkout -b Panfeng-Final https://github.com/kerwinchen021/voc-llm-reasoning.git
cd voc-llm-reasoning && git sparse-checkout set README.md Makefile requirements.txt requirements-cpu.txt environment.yml \
    pytest.ini model data grader scripts results figures notebooks tests/v68 docs/README_zh.md && git checkout
```

## 4. Environment setup

| Step | Hardware | Software |
|---|---|---|
| ① ② data collection, ⑤ online runs | NVIDIA GPU: ≥ 16 GB for 0.6B (RTX 4090 / 5090 used), ≥ 40 GB for 8B | CUDA build of torch ≥ 2.4, `transformers==5.24.0` |
| ③ ④ training and evaluation, tests, figures | CPU, ~8 GB RAM | numpy, scikit-learn ≥ 1.5, matplotlib |

- **Model:** `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`, fp16. Download once with
  `huggingface-cli download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir models/qwen3-0.6b`
  and pass the folder to `--model`. Set `HF_HUB_OFFLINE=1` afterwards to make runs independent of the network.
- **Generation settings (fixed):** chat template with `enable_thinking=True`, prompt starts with `<think>\n`; thinking
  ≤ 64 sampled tokens (temperature 0.6, top-p 0.95, top-k 20); reasoning greedy, ≤ 512 tokens; final answer: append
  `\n\nFinal numerical answer: \boxed{` and greedily write ≤ 16 tokens.
- **Environment variables** read by `train_eval.py` / `export_policy.py`:

  | Variable | Default | Meaning |
  |---|---|---|
  | `PCADIM` | 64 | hidden-state dimensions kept per layer |
  | `LAMS` | `0 0.05 0.1 0.2 0.4 0.8` | token prices λ swept |
  | `MARGIN` | 0.5 | points above the reference required by the "selected" configuration |
  | `VOC_DATA`, `VOC_COHORTS` | `data/`, `cohort477.jsonl cohort623.jsonl` | where the questions and answers are |
  | `VOC_REF` | `base_o70_5090` | entry of the reference JSON to compare against |

## 5. Usage examples

**Run the controller on a question (GPU):**
```bash
cd scripts
python voc_controller.py --model Qwen/Qwen3-0.6B --weights ../model --mode balanced \
    --question "A store sells 3 pens for \$2. How much do 12 pens cost?"
```
It prints one JSON object with the fields `answer`, `action`, `stop_at`, `tokens` and `seconds`. `action` is `stop` (the controller exited) or `natural_end` (the model finished by itself); `stop_at` is the reasoning
token where it stopped; `tokens` counts thinking + reasoning + final answer.

**A batch:** one `{"id": ..., "question": ...}` per line.
```bash
python voc_controller.py --model models/qwen3-0.6b --mode token_first --jsonl questions.jsonl --out preds.jsonl
```
A line that fails (bad JSON, missing `question`) is written with an `error` field and the batch continues; the exit
status is 1 if any line failed.

**Modes:** `accuracy_first` (λ = 0.05), `balanced` (λ = 0.2, main result), `token_first` (λ = 0.4).

**The decision rule from Python, without a GPU** (e.g. to plug the controller into another runtime):
```python
import sys; sys.path.insert(0, "scripts")
import voc_policy as vp
w = vp.load_weights("model")              # validates files and shapes
rule = vp.StopRule(w, "balanced")
for x_t in features:                      # 134 features per token, order in model/voc_v68_controller.json
    if rule.step(x_t):                    # True -> write the final answer now
        break
```

**CPU-only demo of the whole training pipeline (seconds):** `make demo` builds a synthetic bank, trains and scores all
controllers with cross-fitting, prints the table and exports weights.

## 6. Reproducing the experiments

| Step | Command (from `scripts/`) | Device | Time (0.6B) | Output |
|---|---|---|---|---|
| ① base trajectories | `python generate_rows.py --model MODEL --cohort ../data/cohort477.jsonl:mmlupro477 --cohort ../data/cohort623.jsonl:tabmwp623 --seeds 103303 103307 103311 103313 --out rows.jsonl` | GPU | ~3 h | `rows.jsonl` (**skip for Qwen3-0.6B: use `data/rows.jsonl`**) |
| ② exit at every token | `python collect_exits.py MODEL ../data/rows.jsonl RES_DIR --sub 128` | GPU | ~5 h on an RTX 4090 | `RES_DIR/shard_*.{jsonl,npy}`, `pca.pt` |
| ③ train + evaluate | `PCADIM=64 python train_eval.py RES_DIR ../data/original70_5090.json OUT.json` (or `make reproduce RES_DIR=...`) | CPU | ~1 h | out-of-fold results of every configuration |
| ④ export weights | `PCADIM=64 python export_policy.py RES_DIR OUT.json ../model/voc_v68_controller.npz`, then copy `RES_DIR/pca.pt` to `../model/` | CPU | minutes | `model/` |
| ⑤ run | see [§5](#5-usage-examples) | GPU | — | predictions |

Smoke-test ① with `--limit 5` and ② with `--smoke` before a full run. Expected output of ③ on the committed data:
the table in [§1](#1-results) (the numbers are deterministic given `data/rows.jsonl` and the bank; fold assignment,
subsampling and optimiser seeds are fixed in code).

**Evaluation protocol** (every method must follow it):
1. Same rows: same model, questions, seeds, GPU type and precision for all methods. A reference method's per-run
   results use the format of `data/original70_5090.json`: `"panel|id|seed": [correct, tokens]`.
2. Tokens count thinking + reasoning + final answer + any checking or restarting.
3. Grading: `grade_answer("\\boxed{answer}", gold, grader)` from `grader/voc_baseline/grading.py`.
4. Cross-fitting by question: `sha256("v68-fold/" + id) mod 2`; all seeds of a question stay on the same side.
   Never choose a configuration on the half it is scored on.
5. For a new model without an Original70 run, pass `-` as the reference: the base trajectory becomes the reference.

## 7. Analysis scripts and notebook

| Tool | What it does |
|---|---|
| `scripts/make_table.py OUT.json` | Markdown results table (`make table` for the committed results) |
| `scripts/plot_results.py [OUT.json]` | accuracy–token figure, log-token axis (`make figure`) |
| `notebooks/dev_results_analysis.ipynb` | main table, trade-off plot, accuracy gained per doubling of tokens along the fixed caps and each controller's distance above that line, inspection of the deployed weights |
| `scripts/benchmark_policy.py` | CPU cost of the decision rule (`make bench`) |
| `v70/analyze_v70.py` | AUC of hidden-state vs. sampled-answer signals for the optional VERIFY experiment |

## 8. Testing

```bash
make test          # = pytest tests/v68 (CPU, ~10 s, no model download)
make test-legacy   # the earlier course-project suite under tests/ (needs the full checkout; 3 files need torch)
```

`tests/v68` contains:
- **Unit tests:** the exact objective equals brute-force enumeration of stopping times; the value-to-go recursion; the
  analytic policy gradient against finite differences; fold assignment; the grader (last box counts, truncated boxes
  rejected); the rolling mean and feature order; weight loading and its error messages.
- **Consistency tests:** the token-by-token online rule and the vectorised offline rule pick the same exit token on
  random trajectories in all three modes; the rolling average used in training equals the one used online; the
  committed results JSON, Markdown table and weight metadata agree.
- **Integration tests:** synthetic bank → `train_eval.py` → `make_table.py` → `export_policy.py` → deployed rule, run
  as subprocesses exactly as a user would; bad inputs exit with status 2 and a one-line message.

## 9. Error handling

- `train_eval.py` checks its arguments, the bank (folder exists, every `shard_*.jsonl` has its `.npy`, required fields,
  per-token list lengths, hidden-state ranges), the cohort files, the reference file and its `VOC_REF` entry, and that
  at least 8 questions overlap. Each problem exits with status 2 and a message naming the file and line.
- `voc_policy.load_weights` refuses missing files, missing arrays, inconsistent shapes and unknown modes with a
  `WeightsError` explaining what to re-run. `StopRule.step` rejects wrong-sized or non-finite features.
- `voc_controller.py` requires exactly one of `--question` / `--jsonl`, checks that the model has the layers the weights
  read, falls back to CPU with a warning when CUDA is absent, and keeps going past bad lines in a batch.
- `make_table.py`, `plot_results.py` and `export_policy.py` report a missing or malformed input in one line.

## 10. Performance

- **Decision cost:** about 20 µs per answer token on one CPU core (`make bench`), negligible next to a forward pass,
  and it reuses hidden states the model already computed, so stopping decisions generate no tokens.
- **Training:** the expected accuracy, cost and the policy gradient are computed exactly over all 1.17 M banked exit
  points with vectorised segment sums (`Batch` in `train_eval.py`), with no sampling. The full cross-fitted grid takes
  about an hour on CPU; the vectorised offline rule scores 4,400 trajectories in about 2 s.
- **Data collection:** `collect_exits.py` takes one teacher-forced forward pass per trajectory for all hidden states and
  log-probabilities, and decodes the short forced answers in batches of `--sub` (halved automatically on out-of-memory); grading results are cached per (question, answer).
- **Online runner:** greedy decoding with a KV cache; the controller adds one small dot product per token.

## 11. Improving the controller

| To change | Where |
|---|---|
| State features | `load()` in `train_eval.py` (`X = np.hstack([...])`); layers in `collect_exits.py`; dimensions with `PCADIM` |
| Stop head | `class Model` (logistic regression, rolling mean over 16 positions) |
| Policy | the PG block in `policies()`: exit probability σ(θ·[z, p̄, 1]), exact gradient, Adam, 300 steps |
| Price of a token | `LAMS`; utility = 1[correct] − λ·tokens/1024 |
| Selection rule | `MARGIN` |
| Where and how to exit | `NUDGE` and exit points in `collect_exits.py` |

Re-run ③ and `make_table.py`: expected accuracy and tokens are computed from the banked exits, so a change is scored in
minutes to an hour without generating anything.

## 12. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `train_eval.py: error: no shard_*.jsonl in …` | `RES_DIR` must be the output folder of `collect_exits.py` (step ②), not `data/`. Try `make demo` to see the expected layout. |
| `question '…' is not in the cohort files` | The bank was collected on other questions: set `VOC_DATA` and `VOC_COHORTS` to the cohort files used in ①. |
| `… has no entry 'base_o70_5090'` | Your reference JSON uses another key: set `VOC_REF`, or pass `-` to compare with the base trajectory. |
| `only N distinct questions: cross-fitting needs at least 8` | Use more questions; with a smoke-sized bank use `make demo` instead. |
| `missing controller weight file(s)` / `missing …/pca.pt` | Point `--weights` at the repository's `model/` folder, or run ④ and copy `RES_DIR/pca.pt`. |
| `the weights read layers (14, 21) but … has only N layers` | The weights belong to Qwen3-0.6B. For another model run ② ③ ④ for that model. |
| `CUDA is not available: running on CPU` | Install a CUDA build of torch; CPU is fine for a one-question smoke test only. |
| `CUDA out of memory` in ② | `collect_exits.py` already halves its batch on OOM (down to 8); if it still fails, start lower with `--sub 64`, close other GPU jobs, or use a larger card for 8B models. |
| Answers do not parse (`answer: null`) | Check the prompt and chat template match §4; run 5 questions with `--jsonl` first. A different `transformers` version can change the template: pin `transformers==5.24.0`. |
| Online accuracy differs slightly from the table | The table is computed offline on banked trajectories; the online runner omits the archived repair cascade of the base trajectories (see the note at the top of `voc_controller.py`). |
| `ModuleNotFoundError: torch` | Only steps ①, ② and ⑤ need torch: `pip install -r requirements.txt`. |
| `make test-legacy` fails with `FileNotFoundError` | The legacy suite reads `artifacts/`, `configs/` and `examples/`; use a full checkout, not the sparse one. |
| `git clone` is slow or large | Use the sparse clone in [§3](#3-installation). |

## 13. Branches of this repository

Each branch is either one person's line of work or has one clear purpose:

| Branch | Who / what | Contents |
|---|---|---|
| `main` (default) | Team integration branch, maintained by kerwinchen021 with wenhema and Kendall Ma | Final course-project code and demo, MATH-500 results and paired analysis, runner and controller fixes used for the final runs, and Zhuowei's independent MATH-500 evaluation (merged from `codex/zc-evaluation` and `codex/zc-independent-eval` on 2026-12-13). |
| `Panfeng-Final` (this branch) | Panfeng Jiang (jiangpf2022 / Gavin-mac) | The v68 token-level stop controller deliverable described in this README, plus the full history of Panfeng's two earlier branches. |

Earlier branches are kept as tags, so nothing is lost and any of them can be restored with
`git checkout -b <name> archive/<name>`:

| Tag | Former branch | Now contained in |
|---|---|---|
| `archive/panfeng-jiang` | `panfeng-jiang`: early course-project code (Value of Computation, counterfactual action-value learning), package `voc_baseline/` + `voc_controller/`, tests under `tests/`, archived artifacts. Original README: [README_panfeng-jiang.md](README_panfeng-jiang.md) | `Panfeng-Final` |
| `archive/local-handoff-2026-11-23` | `local-handoff-2026-11-23`: research hand-off (HANDOFF, AGENTS, run records under `runs/`, research-site material). Original README: [README_local-handoff-2026-11-23.md](README_local-handoff-2026-11-23.md) | `Panfeng-Final` |
| `archive/codex-zc-evaluation` | `codex/zc-evaluation`: Zhuowei's first MATH-500 evaluation (50 + 50 hard questions) | `main` |
| `archive/codex-zc-independent-eval` | `codex/zc-independent-eval`: Zhuowei's independent MATH-500 evaluation and pilot logs | `main` |
| `archive/integrate-v68-math500` | `integrate-v68-math500`: runner and controller fixes for the final runs | `main` |
| `archive/Panfeng-Final` | this branch before the 2026-12-13 merge (v68 deliverable only) | `Panfeng-Final` |

How the two Panfeng branches were merged (merge commit `065f457c`, 2026-12-13): they shared no files except
`README.md` and `.gitignore`; this README replaces both READMEs (kept under the names above) and `.gitignore` is their
union, with the deliverable's folders explicitly tracked.
