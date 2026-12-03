# Value of Computation

**Counterfactual Action-Value Learning for Efficient LLM Reasoning**

COMSE6998-007 | Fall 2026 | Course project ·
Private repository: [kerwinchen021/voc-llm-reasoning](https://github.com/kerwinchen021/voc-llm-reasoning)

[English](#english) · [中文](#中文)

---

<a id="english"></a>

## English

### 1. Project goal

A frozen LLM reasons step by step. A lightweight **Value-of-Computation (VoC) controller** reads the model's current
state and decides what to do next (STOP and answer now, CONTINUE reasoning, and in the full proposal also VERIFY or
RESTART). The question is whether such a controller gives a better accuracy-vs-cost trade-off than fixed rules.

The proposal compares against three baselines: fixed-budget CoT, confidence-based early stopping and budget-matched
metacognitive control.

### 2. Status (2026-12-02)

| Part | Where | Owner | Status |
| --- | --- | --- | --- |
| Fixed-budget CoT harness (GSM8K / MATH-500 configs) | [`voc_baseline/`](voc_baseline/) | Wenhe | Offline tests pass. Not run on a real model. |
| **v68 token-level STOP/CONTINUE controller**, Qwen3-0.6B | [`controller/v68/`](controller/v68/) | Panfeng | Trained. Dev results on MMLU-Pro + TabMWP only. |
| Frozen MATH-500 holdout (50 questions) + paired scorer | [`evaluation/zhuowei/`](evaluation/zhuowei/) | Zhuowei | Ready. Was waiting for an online runner. |
| **Runner that connects the two**: controller + matched baselines → scorer format | [`inference/run_math500.py`](inference/run_math500.py) | Wenhe | Done. 100% test coverage. Smoke-tested on 3 non-holdout questions (§7). |
| Confidence-based early stopping, metacognitive baseline | — | Zhuowei | Not implemented. |
| VERIFY / RESTART actions | branch `local-handoff-2026-11-23` (v68b, v69) | Panfeng | Explored offline. Not in this branch. |
| **Final holdout run** (50 questions × 2 seeds) | — | Wenhe | **Not run yet.** Needs a GPU and a team decision: the frozen controller never stops on MATH (§7, §8). |

### 3. What each teammate delivered

| Branch | What it contains |
| --- | --- |
| `main` | Course scaffold and the fixed-budget CoT harness (`voc_baseline/`). |
| `Panfeng-Final` | Final, cleaned **v68 controller**: weights for three modes, online runner, training and evaluation scripts, dev data and results. Copied here as `controller/v68/`. |
| `local-handoff-2026-11-23` | Panfeng's full research log (v60–v69, ~18,800 files: experiments, paper drafts, site). Reference only. Not merged: very large, and its handoff notes contain machine-specific SSH/GPU details. |
| `codex/zc-evaluation` | Zhuowei's earlier MATH-500 study of the **older** four-action controller (≈ the same accuracy as the fixed baseline). |
| `codex/zc-independent-eval` | Zhuowei's evaluation package: frozen 50-question MATH-500 holdout, `score_runs.py`, protocol. Copied here as `evaluation/zhuowei/`. |

**How v68 works.** The model first thinks briefly: at most 64 sampled tokens. Then it writes its answer greedily, one
token at a time, up to 512 tokens. Before each answer token the controller reads 134 features that the forward pass
has already computed:
- a 64-dimensional PCA of the hidden states at layer 14, and the same for layer 21;
- position in the answer;
- rolling log-probability and entropy;
- thinking length.

A logistic head estimates "would stopping now be correct". A policy trained with utility `1[correct] − λ·tokens/1024`
then decides STOP or CONTINUE. On STOP the runner appends `Final numerical answer: \boxed{` and lets the model write the
answer. There are three λ settings: `accuracy_first` (0.05), `balanced` (0.2) and `token_first` (0.4). Details:
[controller/v68/README.md](controller/v68/README.md) (Chinese).

Dev results (4,400 rows, MMLU-Pro 477 + TabMWP 623 questions, 4 seeds, out-of-fold, from
[results](controller/v68/results/dev_qwen3_0.6b_table.md)):

| Method | Accuracy | Avg tokens |
| --- | ---: | ---: |
| Original70 (Panfeng's earlier reference method) | 39.25% | 725 |
| No early exit (same pipeline, controller off) | 43.32% | 334 |
| Fixed cap 256 | 37.91% | 273 |
| v68 balanced (λ=0.2) | 42.89% | 286 |
| v68 token_first (λ=0.4) | 40.82% | 232 |

Against the expensive Original70 reference, v68 saves ~60% of tokens. Against **no early exit on the same pipeline**,
it is 0.4 pp less accurate and saves ~14% of tokens. That second comparison is the fair one for the report.

### 4. Repository layout

```
README.md                    this file
voc_baseline/                fixed-budget CoT harness (python -m voc_baseline), see docs/BASELINE_ZH.md
configs/                     configs for voc_baseline (GSM8K smoke, MATH-500)
controller/v68/              v68 controller from Panfeng-Final (unchanged except scripts/voc_controller.py)
  model/                       deployment weights: voc_v68_controller.npz/.json, pca.pt
  scripts/voc_controller.py    online runner (this branch adds a controller-off switch and cost fields)
  scripts/*.py                 training pipeline: generate_rows → collect_exits → train_eval → export_policy
  data/                        dev questions (MMLU-Pro 477, TabMWP 623) and Original70 per-row results
  results/                     dev results on Qwen3-0.6B
evaluation/zhuowei/          MATH-500 holdout, scorer and protocol from Zhuowei (unchanged)
inference/
  run_math500.py               runs controller + baselines and writes scorer-format JSONL
  make_questions.py            question-only JSONL for chosen MATH-500 IDs (refuses holdout IDs)
  smoke3_ids.txt               3 MATH-500 questions used for the smoke test (not holdout, not archived)
  requirements.txt             environment for this pipeline
tests/                       offline tests (no model needed)
docs/                        plan, proposal checklist, baseline guide (Chinese)
outputs/                     local run outputs (git-ignored)
```

### 5. Setup

The v68 pipeline needs `transformers==5.24.0`, but `voc_baseline` pins `transformers<5`. Keep two virtual
environments, or use only the one below for the controller work.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r inference/requirements.txt
python -m unittest discover -s tests                                   # offline tests
(cd evaluation/zhuowei && python -m unittest discover -s tests)       # scorer tests
```

Hardware:
- The runner picks `cuda`, then Apple `mps`, then `cpu` (override with `--device`). `--dtype auto` means fp16,
  the training setting, on every device. On CPU, fp16 gave the same policy scores as fp32 (to 0.01) and ran about 2×
  faster.
- The controller was trained in **fp16 on an NVIDIA GPU**, so official numbers should come from CUDA fp16.
- On the Mac used for the smoke test (M3 Pro, macOS 14.1, torch 2.15), `mps` crashed inside PyTorch with
  `MPSNDArray initWithBuffer … unrecognized selector`, which points to an OS / PyTorch version mismatch. Use
  `--device cpu` there (about 12 s per run in fp16).
- 0.6B needs about 2 GB of GPU memory for inference.
- The first run downloads Qwen3-0.6B (1.2 GB) at the pinned revision `c1899de2…`.

### 5b. Tests

```bash
python -m unittest discover -s tests                     # 71 tests, < 1 s, no model or download needed
VOC_E2E=1 python -m unittest tests.test_e2e              # + real Qwen3-0.6B end-to-end on one question (~1-2 min, CPU)
pip install coverage && python -m coverage run --branch \
    --include='inference/*.py,controller/v68/scripts/voc_controller.py' -m unittest discover -s tests && python -m coverage report -m
```

- `tests/fakes.py` provides a fake tokenizer and a scripted fake model. With them, the tests reach every line and
  branch of `voc_controller.py`, `run_math500.py` and `make_questions.py` (100% line and branch coverage): STOP,
  natural end with and without `\boxed{}`, the cap, an exit answer that never closes its brace, token accounting,
  resume after a crash, and refusal of holdout IDs.
- `tests/test_e2e.py` has two end-to-end tests. The first feeds runner output into Zhuowei's real `score()` and
  always runs. The second (opt-in) runs the real model and the real Math-Verify grader.
- Panfeng's training scripts (`controller/v68/scripts/` other than `voc_controller.py`) are imported unchanged and
  have no tests here. Zhuowei's scorer keeps its own tests in `evaluation/zhuowei/tests`.

### 6. Running the evaluation pipeline

**Methods.** All methods share the same model, prompt, thinking stage, seeds and hardware. Only the exit rule differs.

| `--methods` name | What it does |
| --- | --- |
| `voc_balanced`, `voc_accuracy_first`, `voc_token_first` | v68 controller with the given λ, answer cap 512 |
| `no_early_exit` | controller off, answer cap 512 (the natural "no controller" baseline) |
| `fixed_cap_<N>` | controller off, forced exit after N answer tokens (fixed-budget baseline, e.g. `fixed_cap_256`) |

**Step 1 – smoke test (2–3 questions that are not in the holdout).**

```bash
python inference/make_questions.py --ids inference/smoke3_ids.txt --out outputs/smoke3_questions.jsonl
python inference/run_math500.py --questions outputs/smoke3_questions.jsonl \
    --methods voc_balanced voc_token_first no_early_exit fixed_cap_256 --out outputs/smoke3_runs.jsonl
python evaluation/zhuowei/score_runs.py --selected-ids inference/smoke3_ids.txt \
    --runs outputs/smoke3_runs.jsonl --baseline no_early_exit --out-dir outputs/smoke3_report
```

`score_runs.py` and `make_questions.py` download the pinned MATH-500 revision automatically. Pass
`--dataset-jsonl FILE` to use a local copy instead.

**Step 2 – development runs (optional, for choosing settings).** Use `make_questions.py --pick N` to take the first N
unreserved questions, or pass your own ID list. The script refuses the 50 holdout IDs and the 100 archived IDs.

**Step 3 – final holdout run (once, after everything is frozen).**

```bash
python evaluation/zhuowei/select_math500.py --questions-out outputs/holdout50_questions.jsonl   # verifies the frozen IDs
python inference/run_math500.py --holdout --questions outputs/holdout50_questions.jsonl \
    --methods voc_accuracy_first voc_balanced voc_token_first no_early_exit fixed_cap_256 \
    --out outputs/holdout50_runs.jsonl
python evaluation/zhuowei/score_runs.py --selected-ids evaluation/zhuowei/holdout50/selected_ids.txt \
    --runs outputs/holdout50_runs.jsonl --baseline no_early_exit --out-dir outputs/holdout50_report
```

That is 50 questions × 2 seeds (103303, 103307) × 5 methods = 500 runs. If the run is interrupted, rerun the same
command and finished rows are skipped.

**Safety rails built into the runner:**
- **Holdout.** Without `--holdout`, the runner refuses holdout questions. It always refuses the 100 archived
  questions. With `--holdout`, answers are hidden in the progress log.
- **Resume.** Resume refuses to append if the existing rows came from another model, weights, code version,
  device or dtype. Start a new `--out` instead of mixing.
- **One runner per file.** A lock file next to `--out` keeps a second runner from writing the same file.
- **Fair timing.** A short warm-up run happens before timing, so the first method isn't charged for kernel
  start-up.
- **Shared thinking.** All methods of a (question, seed) should share the same thinking sample. Each row stores
  `think_sha`, and the runner warns if methods differ (possible on nondeterministic GPUs). Results: `per_attempt.csv` and `summary.json`, with paired 95% bootstrap
intervals for each method against the baseline.

**Output row (one per method × question × seed).**

| Field | Meaning |
| --- | --- |
| `final_answer` | `\boxed{…}`. Empty if no answer could be parsed (graded as wrong). |
| `generated_tokens` | thinking + answer + exit-answer tokens |
| `input_tokens` | tokens fed that the model did not generate in this solve: the prompt (thinking stage), prompt + thinking + `</think>` suffix re-fed once for the answer stage, and the 8-token exit nudge when a forced exit is used. The exit reuses the KV cache, so nothing is re-fed there. |
| `wall_seconds`, `controller_seconds` | full solve time; time spent on controller features and policy (a subset) |
| `actions` | e.g. `["CONTINUE x120", "STOP"]`, `["CONTINUE x300", "NATURAL_END"]`, `["CONTINUE x256", "CAP", "FORCED_EXIT"]` (`FORCED_EXIT`: no `\boxed{}` in the text, so the nudge produced the answer) |
| `model_revision`, `policy_version` | `Qwen/Qwen3-0.6B@<revision>`, or `local:<hash>` for a local model folder; method + hash of all weight files + dtype + git commit (`+dirty-<diff hash>` if runner code has uncommitted changes) |
| `action`, `stop_at`, `forced_exit`, `think_tokens`, `answer_tokens`, `exit_tokens`, `think_sha`, `device` (device/dtype), `env` (torch/transformers versions), `p_stop`, `policy_score` (per answer token, controller runs only), `text` | audit fields, ignored by the scorer |

### 7. Smoke test result

Run on 2026-12-02 on a MacBook (M3 Pro, CPU, fp16), code `1fa7234`. Questions: the 3 MATH-500 questions in
[`inference/smoke3_ids.txt`](inference/smoke3_ids.txt) (levels 2, 5, 3), none in the holdout. Seeds 103303 and 103307,
4 methods, 24 runs, about 9 minutes. Scored with Zhuowei's `score_runs.py`. **Three questions are a plumbing check,
not a result.**

| Method | Accuracy | Generated tokens | Input tokens | Wall s | Controller s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `no_early_exit` | 3/3 | 464.7 | 279.7 | 24.7 | 0 |
| `voc_balanced` | 3/3 | 464.7 | 279.7 | 24.5 | 0.08 |
| `voc_token_first` | 3/3 | 464.7 | 279.7 | 25.3 | 0.08 |
| `fixed_cap_256` | 1/3 | 328.2 | 283.7 | 16.6 | 0 |

What it shows:
1. **The pipeline works end to end.** The prompt, thinking, answer, exit, row format, Math-Verify grading and
   paired comparison all ran. Answers like `\left(3, \frac{\pi}{2}\right)` were graded correct. All methods of
   each (question, seed) shared the same thinking sample (6/6 `think_sha` pairs).
2. **The controller never stopped on MATH.** Both modes behaved exactly like `no_early_exit`. The per-token policy
   score never crossed 0. The highest values were −0.04 for `token_first` and −2.2 for `balanced`, and the stop
   head's p(correct if stop now) stayed at or below 0.49.
3. **The integration is not the cause.** We replayed 100 random rows of Panfeng's own training trajectories
   (`data/rows.jsonl` on `Panfeng-Final`) through the same feature and policy code:

   | Check | Result |
   | --- | --- |
   | prompt token IDs identical to the stored ones | 100/100 |
   | `token_first` stops, answer tokens saved per row | 41/100 rows, 101.8 saved (Panfeng's dev table: 334 → 232 = 102 ✓) |
   | `balanced` stops, tokens saved | 9/100 rows, 21.8 saved (dev table: 48; few stops in this sample) |
   | `accuracy_first` stops, tokens saved | 9/100 rows, 26.2 saved (dev table: 16) |
   | fp16 vs fp32 policy scores on the same trajectory | equal to within 0.01 |

   So the controller behaves as trained on MMLU-Pro/TabMWP, and on MATH it chooses to keep reasoning (§8.1).
4. **Bugs found while building this:**
   - Panfeng's online runner could not run under its own pinned `transformers==5.24.0`:
     `apply_chat_template` returns a dict there, and `list()` turned the prompt into the key names. Fixed here.
   - On this Mac, PyTorch's `mps` backend crashed, so we used the CPU.

The earlier version of this smoke run (before the review fixes, fp32) is in `outputs/smoke3_runs_v1.jsonl`
(not committed). It gave the same accuracies and also had no STOPs.

### 8. Known issues and open decisions

1. **Domain shift (confirmed on the smoke questions).** The controller never stopped on MATH (§7). v68 was trained
   on MMLU-Pro (multiple choice) and TabMWP (table word problems). Its exit prompt
   says "Final numerical answer", and the answer cap is 512 tokens. MATH-500 needs longer reasoning and symbolic
   answers, so accuracy may drop for **all** methods in this pipeline, not just the controller. Decide with Panfeng:
   evaluate the frozen weights as-is (honest transfer test), or retrain on MATH training data first with steps ①–④ in
   [controller/v68/README.md](controller/v68/README.md) (about 8 GPU hours for 0.6B). The second option must not touch
   the holdout.
2. **Which baseline is primary.** Use `no_early_exit` as the main comparison. Also report `fixed_cap_<N>`, with N chosen
   on dev data only.
3. **Missing baselines.** Confidence-based early stopping and the metacognitive baseline are not implemented.
   Confidence stopping can reuse this pipeline: replace the policy with a threshold on the rolling log-probability or
   entropy features.
4. **Online vs. offline numbers.** Panfeng's dev numbers are computed offline on banked trajectories. The online runner
   omits v60's late multiple-choice step and repair cascade, so the numbers can differ (see the runner's docstring).
5. **Hardware.** Official numbers should use CUDA fp16, the training setting. Record the GPU model in the report.

### 9. Next steps

| # | Task | Owner |
| --- | --- | --- |
| 1 | Decide issue 8.1 (transfer as-is vs. retrain on MATH) | all |
| 2 | Run a 20–30 question **dev** cohort on a GPU; pick `fixed_cap_<N>` and check answer parsing | Wenhe |
| 3 | Implement confidence-based early stopping on the same pipeline | Zhuowei |
| 4 | Freeze code + weights (git tag), run the 50-question holdout once, score | Wenhe + Zhuowei |
| 5 | Report: main table, accuracy-vs-tokens curve, ablations | all |

### 10. Fixed-budget CoT harness (original `voc_baseline`)

```bash
python3.11 -m venv .venv-baseline && source .venv-baseline/bin/activate
python -m pip install -e '.[hf]'
python -m voc_baseline --config configs/gsm8k_smoke.json --output outputs/gsm8k-dev-001   # add --limit 1 to try one problem
```

This runs Qwen3-0.6B on 20 GSM8K training problems with reasoning budgets of 512 / 1024 / 2048 tokens and up to 128
answer tokens. Results go to `summary.csv` and `records.jsonl`. See [docs/BASELINE_ZH.md](docs/BASELINE_ZH.md).

### 11. Team and conventions

| Member | Area |
| --- | --- |
| Wenhe Ma (wm2544) | Model, data and inference: runs the model, the baselines and the final evaluation runs |
| Panfeng Jiang (pj2479) | Rollouts and controller: v68 controller, training pipeline |
| Zhuowei Chen (zc2858) | Baselines and evaluation: holdout, scorer, other baselines, curves and ablations |

- Use the same frozen model, questions, seeds, hardware and grading rule for every method.
- Count every token, including thinking, answer and exit answer (plus retries, verification and restarts when added).
  Report wall time and controller overhead.
- Tune only on training/dev data. The holdout is run once, after everything is frozen. Invalid answers stay in the
  denominator.

---

<a id="中文"></a>

## 中文

### 1. 项目目标

冻结的大模型一步步推理。一个轻量的 **VoC（计算价值）控制器**读取模型当前的状态，决定下一步怎么做：停下交卷（STOP）、继续推理（CONTINUE）；完整方案里还有复核（VERIFY）和重来（RESTART）。我们要回答的问题是：这样的控制器能不能比固定规则取得更好的"准确率—成本"权衡。

proposal 里有三个对照基线：固定预算 CoT、基于置信度的早停、预算匹配的元认知控制。

### 2. 当前进度（2026-12-02）

| 部分 | 位置 | 负责人 | 状态 |
| --- | --- | --- | --- |
| 固定预算 CoT 框架（GSM8K / MATH-500 配置） | [`voc_baseline/`](voc_baseline/) | 文赫 | 离线测试通过，还没在真模型上跑过 |
| **v68 逐 token STOP/CONTINUE 控制器**，Qwen3-0.6B | [`controller/v68/`](controller/v68/) | 攀峰 | 已训练好；只有 MMLU-Pro + TabMWP 开发集结果 |
| 冻结的 MATH-500 测试集（50 题）+ 配对打分器 | [`evaluation/zhuowei/`](evaluation/zhuowei/) | 卓炜 | 已就绪，原本在等在线 runner |
| **把两者接起来的 runner**：控制器 + 对照基线 → 打分器格式 | [`inference/run_math500.py`](inference/run_math500.py) | 文赫 | 已完成，测试覆盖率 100%，在 3 道非测试集题上冒烟通过（见 §7） |
| 置信度早停、元认知基线 | — | 卓炜 | 未实现 |
| VERIFY / RESTART 动作 | 分支 `local-handoff-2026-11-23`（v68b、v69） | 攀峰 | 做过离线探索，不在本分支 |
| **最终测试集运行**（50 题 × 2 个种子） | — | 文赫 | **尚未运行**，需要 GPU 和团队决定：冻结的控制器在 MATH 上从不停（见 §7、§8） |

### 3. 各分支交付了什么

| 分支 | 内容 |
| --- | --- |
| `main` | 课程项目骨架和固定预算 CoT 框架（`voc_baseline/`） |
| `Panfeng-Final` | 整理好的最终 **v68 控制器**：三档权重、在线 runner、训练和评测脚本、开发数据与结果。本分支复制到 `controller/v68/` |
| `local-handoff-2026-11-23` | 攀峰的完整研究记录（v60–v69，约 18,800 个文件：实验、论文草稿、网站）。只作参考，没有合并：体积太大，交接文档里还有特定机器的 SSH / GPU 信息 |
| `codex/zc-evaluation` | 卓炜早先在 MATH-500 上评测**旧版**四动作控制器的结果（准确率与固定基线基本持平） |
| `codex/zc-independent-eval` | 卓炜的评测包：冻结的 50 题 MATH-500 测试集、`score_runs.py`、评测协议。本分支复制到 `evaluation/zhuowei/` |

**v68 怎么工作。** 模型先简短思考，最多采样 64 个 token；然后贪心地逐 token 写答案，最多 512 个 token。写每个答案 token 之前，控制器读取前向计算已经算出的 134 维特征：
- 第 14 层隐状态的 64 维 PCA，第 21 层同样各 64 维；
- 当前在答案里的位置；
- 对数概率和熵的滑动平均；
- 思考长度。

一个逻辑回归头估计"现在停下会不会答对"，再由按效用 `1[答对] − λ·token/1024` 训练的策略决定 STOP 还是 CONTINUE。停下时，runner 追加 `Final numerical answer: \boxed{`，让模型写出答案。λ 有三档：`accuracy_first`（0.05）、`balanced`（0.2）、`token_first`（0.4）。详见 [controller/v68/README.md](controller/v68/README.md)。

开发集结果（4,400 行；MMLU-Pro 477 题 + TabMWP 623 题；4 个种子；样本外；来自 [results](controller/v68/results/dev_qwen3_0.6b_table.md)）：

| 方法 | 准确率 | 平均 token |
| --- | ---: | ---: |
| Original70（攀峰早先的参照方法） | 39.25% | 725 |
| 不早停（同一流程，关掉控制器） | 43.32% | 334 |
| 固定上限 256 | 37.91% | 273 |
| v68 balanced（λ=0.2） | 42.89% | 286 |
| v68 token_first（λ=0.4） | 40.82% | 232 |

和昂贵的 Original70 相比，v68 省了约 60% 的 token；但和**同一流程下的不早停**相比，v68 准确率低 0.4 个百分点，只省了约 14% 的 token。报告里应该以后者作为公平对照。

### 4. 目录结构

```
README.md                    本文件
voc_baseline/                固定预算 CoT 框架（python -m voc_baseline），见 docs/BASELINE_ZH.md
configs/                     voc_baseline 的配置（GSM8K 冒烟、MATH-500）
controller/v68/              来自 Panfeng-Final 的 v68 控制器（除 scripts/voc_controller.py 外均未改动）
  model/                       部署权重：voc_v68_controller.npz/.json、pca.pt
  scripts/voc_controller.py    在线 runner（本分支加了关闭控制器的开关和成本字段）
  scripts/*.py                 训练流程：generate_rows → collect_exits → train_eval → export_policy
  data/                        开发题（MMLU-Pro 477、TabMWP 623）和 Original70 逐行结果
  results/                     Qwen3-0.6B 开发集结果
evaluation/zhuowei/          卓炜的 MATH-500 测试集、打分器和协议（未改动）
inference/
  run_math500.py               运行控制器和各基线，输出打分器格式的 JSONL
  make_questions.py            为指定的 MATH-500 题号生成只含题目的 JSONL（拒绝测试集题号）
  smoke3_ids.txt               冒烟测试用的 3 道 MATH-500 题（不在测试集、也不在归档题里）
  requirements.txt             这条流程的依赖
tests/                       离线测试（不需要模型）
docs/                        计划、proposal 对照清单、基线指南
outputs/                     本地运行输出（不进 git）
```

### 5. 环境

v68 流程需要 `transformers==5.24.0`，而 `voc_baseline` 限定 `transformers<5`。请分开建两个虚拟环境；只做控制器相关工作的话，用下面这个就够了。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r inference/requirements.txt
python -m unittest discover -s tests                                   # 离线测试
(cd evaluation/zhuowei && python -m unittest discover -s tests)       # 打分器测试
```

硬件：
- runner 按 `cuda`、Apple `mps`、`cpu` 的顺序自动选设备，可以用 `--device` 指定。`--dtype auto` 在所有设备上都用 fp16，和训练时一致。在 CPU 上，fp16 和 fp32 算出的策略分数相差不到 0.01，而 fp16 快约 2 倍。
- 控制器是在 **NVIDIA GPU 上用 fp16** 训练的，正式结果应该在 CUDA fp16 上跑。
- 在做冒烟测试的 Mac 上（M3 Pro、macOS 14.1、torch 2.15），`mps` 在 PyTorch 内部崩溃，报 `MPSNDArray initWithBuffer … unrecognized selector`，看起来是系统和 PyTorch 版本不匹配。这台机器上请用 `--device cpu`（fp16 下每次运行约 12 秒）。
- 0.6B 推理大约需要 2 GB 显存。
- 首次运行会按固定版本 `c1899de2…` 下载 Qwen3-0.6B（1.2 GB）。

### 5b. 测试

```bash
python -m unittest discover -s tests                     # 71 个测试，不到 1 秒，不需要模型，也不下载
VOC_E2E=1 python -m unittest tests.test_e2e              # 另加：在一道题上用真 Qwen3-0.6B 端到端跑一遍（CPU 约 1–2 分钟）
pip install coverage && python -m coverage run --branch \
    --include='inference/*.py,controller/v68/scripts/voc_controller.py' -m unittest discover -s tests && python -m coverage report -m
```

- `tests/fakes.py` 提供假的 tokenizer 和按脚本输出的假模型。借助它们，测试覆盖了 `voc_controller.py`、`run_math500.py`、`make_questions.py` 的每一行和每个分支（行覆盖、分支覆盖均为 100%）：STOP、带或不带 `\boxed{}` 的自然结束、写到上限、交卷时括号一直不闭合、token 计数、崩溃后续跑、拒绝测试集题号。
- `tests/test_e2e.py` 有两个端到端测试。第一个把 runner 的输出直接交给卓炜真正的 `score()`，每次都运行；第二个需要手动开启，用真模型和真 Math-Verify 判分。
- 攀峰的训练脚本（`controller/v68/scripts/` 下除 `voc_controller.py` 以外的文件）原样导入，这里没有为它们写测试；卓炜的打分器在 `evaluation/zhuowei/tests` 里有自己的测试。

### 6. 运行评测流程

**方法。** 所有方法用同一个模型、同一个提示、同样的思考阶段、种子和硬件，只有"什么时候交卷"的规则不同。

| `--methods` 名称 | 含义 |
| --- | --- |
| `voc_balanced`、`voc_accuracy_first`、`voc_token_first` | 对应 λ 的 v68 控制器，答案上限 512 |
| `no_early_exit` | 关掉控制器，答案上限 512（最自然的"无控制器"基线） |
| `fixed_cap_<N>` | 关掉控制器，写到第 N 个答案 token 强制交卷（固定预算基线，例如 `fixed_cap_256`） |

**第 1 步：冒烟测试（2–3 道不在测试集里的题）。**

```bash
python inference/make_questions.py --ids inference/smoke3_ids.txt --out outputs/smoke3_questions.jsonl
python inference/run_math500.py --questions outputs/smoke3_questions.jsonl \
    --methods voc_balanced voc_token_first no_early_exit fixed_cap_256 --out outputs/smoke3_runs.jsonl
python evaluation/zhuowei/score_runs.py --selected-ids inference/smoke3_ids.txt \
    --runs outputs/smoke3_runs.jsonl --baseline no_early_exit --out-dir outputs/smoke3_report
```

`score_runs.py` 和 `make_questions.py` 会自动下载固定版本的 MATH-500；想用本地副本时加 `--dataset-jsonl 文件`。

**第 2 步：开发集运行（可选，用来选参数）。** 用 `make_questions.py --pick N` 取前 N 道未保留的题，或者自己给题号列表。脚本会拒绝 50 道测试集题和 100 道归档题。

**第 3 步：最终测试集运行（全部冻结后只跑一次）。**

```bash
python evaluation/zhuowei/select_math500.py --questions-out outputs/holdout50_questions.jsonl   # 会校验冻结的题号
python inference/run_math500.py --holdout --questions outputs/holdout50_questions.jsonl \
    --methods voc_accuracy_first voc_balanced voc_token_first no_early_exit fixed_cap_256 \
    --out outputs/holdout50_runs.jsonl
python evaluation/zhuowei/score_runs.py --selected-ids evaluation/zhuowei/holdout50/selected_ids.txt \
    --runs outputs/holdout50_runs.jsonl --baseline no_early_exit --out-dir outputs/holdout50_report
```

总共 50 题 × 2 个种子（103303、103307）× 5 个方法 = 500 次运行。中途断了，重跑同一条命令即可，已完成的行会自动跳过。

**runner 自带的保护：**
- **测试集。** 不加 `--holdout` 时拒绝测试集题；100 道归档题任何时候都拒绝。加了 `--holdout` 时，进度日志里不显示答案。
- **续跑。** 如果已有的行来自别的模型、权重、代码版本、设备或精度，就拒绝续跑。这种情况请换一个新的 `--out`，不要混在一起。
- **一个文件只能一个 runner。** `--out` 旁边有锁文件，防止两个 runner 同时写同一个文件。
- **公平计时。** 正式计时前先做一次很短的预热，避免第一个方法替所有方法承担启动开销。
- **共享思考。** 同一个（题目，种子）下的所有方法应该共享同一段思考。每行记录 `think_sha`，方法之间不一致时（在不确定性的 GPU 上可能发生）runner 会报警。结果写在 `per_attempt.csv` 和 `summary.json` 里，包含每个方法相对基线的配对 95% bootstrap 置信区间。

**输出的每一行（方法 × 题目 × 种子）。**

| 字段 | 含义 |
| --- | --- |
| `final_answer` | `\boxed{…}`；解析不出答案时为空，按答错计 |
| `generated_tokens` | 思考 + 答案 + 交卷 token |
| `input_tokens` | 这次求解中送入模型、但不是模型生成的 token：思考阶段的提示；答案阶段重新送入一次的"提示 + 思考 + `</think>` 后缀"；用到强制交卷时的 8 个 token 交卷提示。交卷复用 KV 缓存，不会重新送入整段序列。 |
| `wall_seconds`、`controller_seconds` | 整题耗时；控制器算特征和策略的耗时（包含在整题耗时内） |
| `actions` | 例如 `["CONTINUE x120", "STOP"]`、`["CONTINUE x300", "NATURAL_END"]`、`["CONTINUE x256", "CAP", "FORCED_EXIT"]`（`FORCED_EXIT` 表示正文里没有 `\boxed{}`，答案是靠交卷提示写出来的） |
| `model_revision`、`policy_version` | `Qwen/Qwen3-0.6B@<版本>`，本地模型目录则为 `local:<哈希>`；方法 + 全部权重文件哈希 + 精度 + git 提交（runner 代码有未提交改动时带 `+dirty-<改动哈希>`） |
| `action`、`stop_at`、`forced_exit`、`think_tokens`、`answer_tokens`、`exit_tokens`、`think_sha`、`device`（设备/精度）、`env`（torch/transformers 版本）、`p_stop`、`policy_score`（逐答案 token，仅控制器方法有）、`text` | 审计字段，打分器不读 |

### 7. 冒烟测试结果

2026-12-02 在一台 MacBook（M3 Pro，CPU，fp16）上运行，代码版本 `1fa7234`。题目是 [`inference/smoke3_ids.txt`](inference/smoke3_ids.txt) 里的 3 道 MATH-500 题（难度 2、5、3），都不在测试集里。种子 103303 和 103307，4 个方法，共 24 次运行，约 9 分钟。用卓炜的 `score_runs.py` 打分。**3 道题只用来检查流程能否跑通，不能当结果。**

| 方法 | 准确率 | 生成 token | 输入 token | 墙钟秒 | 控制器秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `no_early_exit` | 3/3 | 464.7 | 279.7 | 24.7 | 0 |
| `voc_balanced` | 3/3 | 464.7 | 279.7 | 24.5 | 0.08 |
| `voc_token_first` | 3/3 | 464.7 | 279.7 | 25.3 | 0.08 |
| `fixed_cap_256` | 1/3 | 328.2 | 283.7 | 16.6 | 0 |

说明了什么：
1. **整条流程能端到端跑通。** 提示、思考、答案、交卷、行格式、Math-Verify 判分、配对比较都正常。像 `\left(3, \frac{\pi}{2}\right)` 这样的写法也判为正确。同一个（题目，种子）下所有方法共享同一段思考（6/6 组 `think_sha` 一致）。
2. **在 MATH 上控制器一次都没有停。** 两档的行为都和 `no_early_exit` 完全一样。逐 token 的策略分数从没超过 0：`token_first` 最高 −0.04，`balanced` 最高 −2.2；停止头给出的"现在停下会答对"的概率始终不超过 0.49。
3. **问题不在接入代码。** 我们用同一套特征和策略代码，回放了攀峰自己的 100 条随机训练轨迹（`Panfeng-Final` 分支上的 `data/rows.jsonl`）：

   | 检查项 | 结果 |
   | --- | --- |
   | 提示 token 与存档完全一致 | 100/100 |
   | `token_first` 停下的行数、每行省的答案 token | 41/100 行，省 101.8（攀峰开发表：334 → 232 = 102 ✓） |
   | `balanced` 停下的行数、省的 token | 9/100 行，省 21.8（开发表：48；这批样本里停得少） |
   | `accuracy_first` 停下的行数、省的 token | 9/100 行，省 26.2（开发表：16） |
   | 同一条轨迹上 fp16 和 fp32 的策略分数 | 相差不到 0.01 |

   所以控制器在 MMLU-Pro / TabMWP 上的表现和训练时一致；到了 MATH 上，它自己选择继续推理（见 §8.1）。
4. **接入过程中发现的 bug：**
   - 攀峰的在线 runner 在它自己指定的 `transformers==5.24.0` 下根本跑不起来：那个版本的 `apply_chat_template` 返回 dict，`list()` 把提示变成了字段名。本分支已修复。
   - 这台 Mac 上 PyTorch 的 `mps` 后端会崩溃，所以改用 CPU。

修复评审意见之前（fp32）跑的那版冒烟结果在 `outputs/smoke3_runs_v1.jsonl`（未提交），准确率相同，也同样没有一次 STOP。

### 8. 已知问题和待定事项

1. **领域不匹配（冒烟题上已经确认）。** 控制器在 MATH 上一次都没有停（见 §7）。v68 是在 MMLU-Pro（选择题）和 TabMWP（表格应用题）上训练的，交卷提示写的是 "Final numerical answer"，答案上限是 512 token。MATH-500 需要更长的推理，答案也常常是符号表达式，所以这条流程里**所有**方法的准确率都可能偏低，不只是控制器。需要和攀峰商量：是直接评测冻结的权重（诚实的迁移测试），还是先按 [controller/v68/README.md](controller/v68/README.md) 的 ①–④ 在 MATH 训练集上重训（0.6B 大约 8 个 GPU 小时）。如果重训，绝不能碰测试集。
2. **主对照用哪个。** 主对照用 `no_early_exit`；同时报告 `fixed_cap_<N>`，N 只能在开发题上选。
3. **缺少的基线。** 置信度早停和元认知基线还没实现。置信度早停可以复用这条流程：把策略换成对滑动对数概率或熵设阈值。
4. **在线和离线结果的差别。** 攀峰的开发集数字是在存下来的轨迹上离线算的。在线 runner 省掉了 v60 后期的选择题步骤和修复级联，所以数字可能不同（见 runner 开头的说明）。
5. **硬件。** 正式结果应该和训练时一样用 CUDA fp16，并在报告里写明 GPU 型号。

### 9. 下一步

| # | 任务 | 负责人 |
| --- | --- | --- |
| 1 | 决定 8.1：直接迁移，还是在 MATH 上重训 | 全组 |
| 2 | 在 GPU 上跑 20–30 道**开发**题，选定 `fixed_cap_<N>`，检查答案解析 | 文赫 |
| 3 | 在同一流程上实现置信度早停 | 卓炜 |
| 4 | 冻结代码和权重（打 git tag），在 50 道测试集题上只跑一次并打分 | 文赫 + 卓炜 |
| 5 | 报告：主表、准确率—token 曲线、消融 | 全组 |

### 10. 固定预算 CoT 框架（原 `voc_baseline`）

```bash
python3.11 -m venv .venv-baseline && source .venv-baseline/bin/activate
python -m pip install -e '.[hf]'
python -m voc_baseline --config configs/gsm8k_smoke.json --output outputs/gsm8k-dev-001   # 加 --limit 1 先试一题
```

默认在 20 道 GSM8K 训练题上运行 Qwen3-0.6B，推理预算 512 / 1024 / 2048 token，另加最多 128 个答案 token。结果写在 `summary.csv` 和 `records.jsonl` 里，详见 [docs/BASELINE_ZH.md](docs/BASELINE_ZH.md)。

### 11. 分工与约定

| 成员 | 负责 |
| --- | --- |
| 马文赫 Wenhe Ma (wm2544) | 模型、数据与推理：运行模型、各基线和最终评测 |
| 蒋攀峰 Panfeng Jiang (pj2479) | Rollout 与控制器：v68 控制器、训练流程 |
| 陈卓炜 Zhuowei Chen (zc2858) | 基线与评测：测试集、打分器、其他基线、曲线和消融 |

- 所有方法用同一个冻结模型、同一批题、同样的种子、硬件和判分规则。
- 每个 token 都要计入：思考、答案、交卷（以后加了重试、复核、重来也要计入）。同时报告墙钟时间和控制器开销。
- 只在训练 / 开发数据上调参。测试集在全部冻结后只跑一次。无效答案也要算进分母。
