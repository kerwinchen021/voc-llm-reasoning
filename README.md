# Value of Computation

**Counterfactual Action-Value Learning for Efficient LLM Reasoning**

COMSE6998-007 | Fall 2026 | Course project

Private repository: [kerwinchen021/voc-llm-reasoning](https://github.com/kerwinchen021/voc-llm-reasoning).

## Project Goal

Train a lightweight Value-of-Computation (VoC) Controller that chooses STOP,
CONTINUE, VERIFY, or RESTART based on the current reasoning state and remaining
budget of a frozen LLM. Study whether it improves the accuracy-cost tradeoff.

The proposal includes three baselines: fixed-budget CoT, confidence-based early
stopping, and budget-matched metacognitive control.

## ICML research workspace

**November 14, 2026:** A complete initial ICML 2027 manuscript and a research plan now organize the next stage around matched accuracy, matched tokens, and measured budget--performance surfaces. The draft reports the current positive and negative results, and distinguishes completed experiments from proposed ones.

[Notion project](https://app.notion.com/p/418dffaee8d881169c97e138ff6f741e) · [Professor-facing Idea](https://app.notion.com/p/418dffaee8d8817ca45efb0cfa7f88d7) · [Full experiment checklist](docs/icml2027/EXPERIMENT_PLAN.md) · [Latest Notion result page](https://app.notion.com/p/418dffaee8d88187b016c93854b4fe94) · [Paper source](paper/icml2027/main.tex) · [Compiled draft](output/pdf/VoC_ICML2027_working_draft.pdf) · [Overleaf upload package](output/paper/VoC_ICML2027_Overleaf.zip).

The official 2027 style is included unchanged. The local draft compiles in anonymous review mode. **The continuation chat can now read both authenticated browser tabs; Overleaf upload and the next Vast.ai experiment remain pending.** The existing `panfeng` instance was observed Inactive and must be inactivated after use and preserved. It has not been activated during the connection check or task transfer. [Task continuation](docs/icml2027/CONTINUATION_20261114.md) · [Maintenance workflow](docs/icml2027/RESEARCH_WORKFLOW.md) · [Vast.ai runbook](docs/icml2027/VAST_RUNBOOK.md).

The last chat also completed a [CPU prefix-feature diagnosis](artifacts/prefix-signal-cpu-20261114/README.md) on existing training and validation data. Its locked threshold stopped on all 192 validation questions (125 correct versus 138 for always-continue), so this candidate is not promoted. The next scientific step remains repeated paired training outcomes and better recoverability features.

![Implemented paired stopping architecture](paper/icml2027/figures/architecture.png)

## Current Status

**Paired rescue/spoil controller, completed November 14, 2026.** The previous 320-question archive supplied training labels, 192 fresh validation questions selected thresholds, and 512 separate new questions evaluated the locked policies. All methods used the same Qwen3-0.6B and shared reasoning prefixes with CUDA Graph disabled. The controller estimates both wrong-to-correct and correct-to-wrong outcomes from a common prefix, then chooses STOP or one more 128-token chunk.

| Comparison on the new 512 questions | Result |
| --- | --- |
| Early stopping at the 128-token checkpoint, cap 384 | Old VoC stopped **455/512**. The validation-selected paired controller stopped **27/512**. |
| Paired controller vs old VoC | **391 vs 367 correct**, **+4.69 pp**, with **40.47% more tokens**. |
| Paired controller vs Fixed384 | **391 vs 389 correct**, using **558.94 vs 569.68 tokens**, a **1.89% saving**. Paired accuracy interval **[−0.20, +1.17] pp**. |
| Frozen recipes targeting 600 tokens on validation | On new questions, VoC used **574.69 vs 594.29 tokens**, saving **3.30%**, at **76.48% vs 76.24%** accuracy. Accuracy interval **[−1.19, +1.80] pp**. |
| Same 600-token test ceiling, validation-selected menus | VoC **76.89%**, baseline **76.29%**, difference **+0.60 pp**. |
| Same 600-token ceiling, full baseline grid as a post-hoc comparator | VoC **76.89%**, baseline **77.15%**, difference **−0.26 pp**. |
| Same 75% accuracy, full baseline grid | VoC **518.00**, baseline **503.09** mean tokens. VoC used **2.96% more**. |

The first-checkpoint rescue predictor had **AUC 0.501** and the spoil predictor **AUC 0.679**. Continuing more often recovers accuracy. Better prediction of recoverable errors remains necessary for a larger token-efficiency advantage. The next development direction is repeated paired training outcomes and richer prefix representations, followed by separate validation and new evaluation questions.

![Paired stopping on 512 held-out questions](artifacts/paired-flip-stopping-20261113/01-token-frontiers.png)

![First-checkpoint decisions and paired correctness changes](artifacts/paired-flip-stopping-20261113/03-first-checkpoint.png)

Main policy menus and deployment mixture weights were locked on validation. The full-grid comparator chooses its best mixture after scoring the test branches. Matched frontiers use question-independent mixtures and remain within measured support. Full output tokens include reasoning plus the complete final answer. The experiment contains one shared stochastic path per question, and its counterfactual collection timings include all forks.

[Complete results](artifacts/paired-flip-stopping-20261113/RESULTS.md) · [Quality-matched figure](artifacts/paired-flip-stopping-20261113/02-matched-quality.png) · [Frozen validation choices](artifacts/paired-flip-stopping-20261113/validation-lock.json) · [Raw measurements](artifacts/paired-flip-stopping-20261113/measurements.csv) · [All baseline matches](artifacts/paired-flip-stopping-20261113/all-baseline-matches.csv) · [Audit](artifacts/paired-flip-stopping-20261113/flip/AUDIT.json)

The stage's conservative planning cost was **$3.17**, bringing the cumulative planning ledger to **$87.22**. The completed archive was recovered after a local connection loss. Temporary compute, disk and image resources were removed, and the verified fleet has **zero running instances**. [Cleanup record](artifacts/paired-flip-stopping-20261113/CLEANUP.json)

### Previous 192-question stopping study

**Sequential stopping on 192 fresh GSM8K questions, November 13, 2026.** Every method used the same Qwen3-0.6B, eager decoding with CUDA Graph disabled, and identical sampled reasoning prefixes. A separate 128-question bank trained the accuracy and remaining-token estimates. Each rule chose STOP or one more 128-token chunk, up to six checkpoints. The experiment scored 1,043 real stopping branches and 150 registered configurations on the 192-question holdout. Here, cap 384 includes the initial chunk.

| Controlled comparison | Observed accuracy–token result |
| --- | --- |
| Direct sample accuracy tie at cap 384 | VoC λ=0.04 and confidence threshold 0.75 both scored **135/192**. VoC used **390.12 vs 456.79 full tokens**, saving **14.59%**. Each rule answered nine questions correctly that the other missed. |
| Same target of 75% accuracy | With individual configurations, VoC used **617.42 vs 625.36** tokens (**1.27% fewer**). Allowing both families input-independent mixtures, the strongest baseline reached 75% in **484.51** tokens and VoC needed **27.43% more**. |
| Same 600-token average ceiling | VoC's mixture frontier reached **74.78%** vs **76.37%** for the pooled fixed, confidence and gain-only baseline frontier. The gap was **−1.59 pp**, pointwise 95% interval **[−4.60, +0.05]**. |
| Does forecasting cost help the primary? | Learned and nominal costs selected identical stops on all 192 questions at cap 384, λ=0.04. Incremental-cost forecast MAE was **114.23 tokens** vs **99.32** for training-stage mean costs. |

![Six reasoning budgets, all measured operating points, and expected accuracy at matched token budgets](artifacts/sequential-stopping-20261113/01-token-accuracy.png)

[Chinese report and all three figures](artifacts/sequential-stopping-20261113/RESULTS.md) · [Equal-accuracy and equal-token comparisons](artifacts/sequential-stopping-20261113/02-matched-comparisons.png) · [Forecast validation](artifacts/sequential-stopping-20261113/03-token-cost-forecast.png) · [Decision-by-decision predictions and outcomes](artifacts/sequential-stopping-20261113/planner-explain.csv) · [All 150 configurations](artifacts/sequential-stopping-20261113/measurements.csv).

**CoT stopping under identical inference conditions.** A retrospective comparison uses two real, paired responses for each of 150 earlier GSM8K questions. Every rule receives exactly the same 256-token checkpoint and chooses between answering now and continuing for up to 512 tokens. GPU engine, sampling, final-answer allowance and grading are shared. All runs used eager decoding with CUDA Graph disabled. The training question set and weights are identical for the gain-only and token-priced rules. [Method, raw-source provenance and reproduction](artifacts/quality-speed-20261113/STOPPING_COMPARISON.md).

| Decision rule | Questions stopped early / 150 | Accuracy over two repeats | Full generated tokens per question |
| --- | ---: | ---: | ---: |
| Always finalize | 150 | 63.00% | 494.94 |
| Always continue up to 512 | 0 | 71.00% | 918.48 |
| Confidence threshold | 44 | 68.67% | 798.39 |
| Predicted accuracy gain alone | 0 | 71.00% | 918.48 |
| Predicted accuracy gain with a token price | 11 | 70.33% | 887.30 |

Adding the token price changed 11 decisions, saved **3.40%** of generated tokens and lowered sample accuracy by **0.67 percentage points**. The two repeats on a question share a checkpoint and are resampled together. This is a single-decision replay on previously analyzed data. [Paired intervals and all policy results](artifacts/quality-speed-20261113/binary-stopping-replay.json).

### Serving-engine measurements

**Keeping previously correct answers while speeding up batch 8, November 13, 2026.** On the same 128 fresh GSM8K development questions, enabling CUDA Graph decoding for Fixed384 cut mean response time from **20.78 to 8.20 seconds** and mean batch time from **25.18 to 9.91 seconds**. It answered **96/128** compared with **97/128** under the original execution setup. Two previously correct answers became wrong and one previously wrong answer became correct. The trained QualityVoC risk head chose the full 384-token continuation on every question. With the same fast engine as Fixed384, QualityVoC answered **95/128** and its mean batch-time saving was **1.58%** (paired 95% interval **−0.33% to +4.75%**). [Chinese results](artifacts/quality-speed-20261113/RESULTS.md) · [Four measured settings](artifacts/quality-speed-20261113/measurements.csv) · [Every changed grade](artifacts/quality-speed-20261113/discordant.json).

![Matched physical batch times, paired speed differences and previously correct answers lost on 128 questions](artifacts/quality-speed-20261113/01-accuracy-and-speed.png)

**Fixed-order diagnostic on the first 64 of those questions.** Submitting each generation stage in question order made QualityVoC and Fixed384 on the same CUDA Graph engine produce **identical token sequences on 64/64**. Both scored **47/64** and finished a batch in **10.47 seconds** on average. Against the original asynchronous Fixed384 (**49/64**, **26.18 seconds per batch**), the ordered QualityVoC saved **60.00% batch time**, lost three previously correct answers and gained one. The original-service quality gate remains open. Both GPU runs are stopped, with 704 audited measurements over 128 distinct questions and an incremental planning estimate of **USD 1.65**. [Paired outcomes](artifacts/quality-speed-20261113/stable-speed/RESULTS.json) · [Regraded raw records](artifacts/quality-speed-20261113/stable-speed/AUDIT.json).

![Fixed-order diagnostic with eight paired batch times and gained and lost questions for every reference](artifacts/quality-speed-20261113/stable-speed/03-ordered-execution.png)

### Earlier controller studies

**Fixed384 and batch-eight tail study, November 13, 2026.** On 64 fresh GSM8K development questions, the new token 0.04 policy answered **50/64**, the previous 0.04 answered **49/64**, and Fixed384 answered **52/64**. Against the previous controller, the new policy used **6.38% fewer tokens**, lowered mean batch time **5.81%**, and lowered P95 batch time **3.57%**. Against Fixed384 it used **9.43% fewer tokens** and lowered mean response time **8.56%**, while mean batch time increased **9.78%**. The project retained the 512-question official-test bank after the registered development gate failed. [Chinese report and all seven configurations](artifacts/token004-tail-fixed384-20261113/RESULTS.md) · [Audited raw results](artifacts/token004-tail-fixed384-20261113/development/results.tar.gz).

| Controlled comparison | New 64-question development result |
| --- | --- |
| Same accuracy | Fixed384 reached **81.25%**. The three new VoC settings peaked at **78.13%**, leaving the equal-accuracy token saving unestimable on this cohort. |
| Same token ceiling | At **788.91 full tokens per question**, VoC reached **78.13%** and the fixed-budget frontier **81.25%**. The difference was **−3.13 percentage points**, paired block interval **[−7.81, 0.00]**. The primary used 714.55 tokens per question. |
| Token and batch-time ceilings | At **788.91 tokens and 23.80 seconds per batch**, the fixed-budget frontier reached **81.25%**. The fastest new VoC setting averaged **24.45 seconds**, so the tested VoC mixtures could not meet both ceilings. |

![Seven policies, the measured token–accuracy frontier, and GPU-cost contours inside their support](artifacts/token004-tail-fixed384-20261113/development/dev64/01-tradeoff-and-measured-cost.png)

![Attainable accuracy at joint token and batch-time caps, with the Fixed384 operating point marked](artifacts/token004-tail-fixed384-20261113/development/dev64/03-joint-resource-caps.png)

The same experiment includes all eight matched batches and uncertainty intervals for response time and batch completion. [Batch-tail figure](artifacts/token004-tail-fixed384-20261113/development/dev64/02-batch-tail.png) · [Measurements CSV](artifacts/token004-tail-fixed384-20261113/development/dev64/measurements.csv) · [Paired comparisons](artifacts/token004-tail-fixed384-20261113/development/dev64/RESULTS.json).

**Chinese research history updated November 13, 2026.** Fourteen new pages cover controller training, failed development gates, all three experiments, eight figure sets and the verified resource cleanup. The original 24 pages form a dated appendix. [Full Chinese report (38 pages)](output/pdf/VoC_全阶段方法与结果总结_2026-11-13.pdf) · [Locked sources and hashes](output/pdf/VoC_全阶段方法与结果总结_2026-11-13.sources.json) · [Rendering and visual QA](output/pdf/VoC_全阶段方法与结果总结_2026-11-13.qa.json).

**Latest frozen confirmation, 2026-11-13:64 fresh official-test questions ×19 configurations, all1,216 requests completed and independently audited.** The registered joint0.12 primary answers**51/64 versus52/64** for Fixed512. It uses15.77% fewer full generated tokens and15.70% less mean response time, but**33.35% more GPU dollars**. Its accuracy-difference interval is[-9.38,+6.25]pp. The earlier selected equal-quality saving did not fully replicate.

The prespecified token0.04 secondary answers**54/64 (84.38%) versus52/64 (81.25%)**, with**8.49% fewer tokens and7.66% less mean response time**, but6.81% more GPU dollars. Its unadjusted accuracy interval is[-4.69,+9.38]pp. This is a fixed secondary result, not a replacement primary or proof of population superiority.

| Requested experiment: four candidates vs all15 controls | New64-question result |
| --- | --- |
| ① Same sample accuracy | At80%, VoC needs**18.43% more tokens,20.75% more response time and9.95% more GPU dollars**. Only85.13% of resamples jointly reach the target; no unconditional95% saving interval. |
| ② Same resources | At Fixed512's926.45-token cap:**+0.54pp**, interval[-9.38,+3.13]; at its mean-time cap:+0.50pp; at its GPU-dollar cap:**−4.56pp**. |
| ③ Joint constraints and relationship | At Fixed512's token/time caps:+0.54pp; at its dollar/time caps:−4.56pp. A curve frozen on the earlier cohort predicts7/9 in-support fixed settings with7.60pp RMSE versus9.30pp for a constant. No universal or cross-model law is established. |

![New64: all measured points, primary/reference labels and supported GPU-cost contours](artifacts/frozen-dense-confirm-20261113/figures/03-measured-cost-support.png)

![New64: jointly constrained token/time frontiers and signed baseline difference](artifacts/frozen-dense-confirm-20261113/joint-surfaces/06-joint-token-time.png)

**Batch8 failure is visible in the retained traces:** the primary has two approximately100-second batches with4,480/4,366-token slow requests. Full-batch time averages41.74s versus31.30s for Fixed512, despite faster average response. The clock forecast underestimates batch time41.08%. Every slow/wrong output remains charged; this is a descriptive trace, not a causal scheduler ablation. [Every block](artifacts/frozen-dense-confirm-20261113/tail-trace/08-per-block-tail.png).

The four allocations closed at a cumulative conservative estimate of **USD 79.53672** against the **USD 80** cap. On November 13 at 19:32 UTC, Google Cloud confirmed deletion of the Singapore study VM, its 100 GB boot disk and the environment image. The project had zero running instances and zero pending operations. The two original VMs are stopped. Their two retained 100 GB disks still incur storage charges. [Verified cloud inventory](artifacts/frozen-dense-confirm-20261113/CLEANUP_VERIFIED.json) · [Three experiments and all eight figure sets](docs/FROZEN_DENSE_CONFIRMATION_RESULTS.md) · [All 19 measurements](artifacts/frozen-dense-confirm-20261113/analysis/measurements.csv) · [All four direct contrasts](artifacts/frozen-dense-confirm-20261113/analysis/EXPLORATORY_CONTRASTS.csv) · [Audit](artifacts/frozen-dense-confirm-20261113/AUDIT.json) · [Frozen-curve check](artifacts/dense-curve-transfer-20261113/TRANSFER.json) · [Closed allocation](artifacts/frozen-dense-confirm-20261113/FINAL_ALLOCATION.json) · [Next compute estimate](docs/NEXT_OPTIMIZATION_COMPUTE.md).


**Earlier Dense64 study, retained separately:** the cumulative planning cap is **USD80**. The first protected L4 study is complete and audited:128 new fitting questions and **64 fresh test questions ×35 measured configurations**, with zero runtime errors. Its preselected token-price0.04 primary answers46/64 versus Fixed512's48/64:14.76% fewer tokens and13.73% less time, with two fewer correct answers. It does not meet the equal-quality goal.

An **exploratory joint-price0.12** point answers48/64, like Fixed512, while using **21.08% fewer tokens,20.16% less response time and4.62% fewer GPU dollars**. Its accuracy difference interval is[−7.81,+7.81]pp; the cost-saving interval includes zero. This is a post-selection sample tie, not proof of population equivalence. All20 candidate contrasts and all15 controls are retained.

| Requested experiment: complete20-candidate vs15-control frontiers | New64-question observation |
| --- | --- |
| ① Same sample accuracy | At75%: **17.77% fewer tokens,16.62% less time,4.62% fewer GPU dollars**. Only64.09% of resamples reach this accuracy in both families; no unconditional95% savings interval. At70%, VoC uses2.11% more tokens. |
| ② Same resource budget | At the primary's762.62-token cap: **+0.86pp**[−5.05,+4.20]; at Fixed512's894.64-token cap: **−0.32pp**[−6.25,+3.22]. No established same-budget advantage. |
| ③ Joint constraints and relation | At762.62 tokens and19.35 seconds: **+0.86pp**[−5.05,+4.21]. All35 measured points, cost contours inside observed support and descriptive curve fits are provided; they do not establish universal dominance or a cross-model scaling law. |

![35 measured configurations: token–accuracy frontier and measured GPU-cost contours](artifacts/dense-stop-20261113/figures/03-measured-cost-support.png)

![Equal-resource accuracy and all baselines](artifacts/dense-stop-20261113/figures/02-equal-resources.png)

[Full three-experiment results](docs/DENSE_STOP_RESULTS.md) · [All35 measured points](artifacts/dense-stop-20261113/analysis/measurements.csv) · [All20 candidate contrasts](artifacts/dense-stop-20261113/analysis/EXPLORATORY_CONTRASTS.csv) · [Audit](artifacts/dense-stop-20261113/AUDIT.json) · [Descriptive fits](artifacts/dense-stop-20261113/curve-fits/04-descriptive-token-curves.png) · [Protocol](docs/DENSE_STOP_STUDY_PROTOCOL.md).

**Repair/harm follow-up is complete and rejected on development data.** Ten models (five3-action and five4-action) finish4epochs, with all768 long-action records officially re-graded and full token/engine ledgers verified. Same-token gaps are−1.76pp in both rounds. The4-action primary gains0.39pp training-MC accuracy over Fixed512 but uses27.00% more tokens; both fixed STOP-anchor probes fail, and the matched-quality15% saving qualification also fails. No new formal test was run for these rejected candidates. Closed cumulative conservative planning is**USD77.42589**, GPU stopped. [Complete negative results and plots](docs/PAIRED_REPAIR_LONG_RESULTS.md) · [Models](artifacts/repair-long-rescue-20261113/TRAINING_AUDIT.json) · [All768 label audit](artifacts/repair-long-rescue-20261113/LONG_LABEL_AUDIT.json).

Training-only diagnosis finds68/128 prefixes with no STOP-error opportunity among four repeats, and only0.12–0.17 held-out gain correlations for the4-action model. Its long-action mean success forecast is90.65% versus80.47% observed rollout success. All14 fit/held-out forecast rows and the inspected support/calibration plot are retained. This post-hoc diagnosis does not read the new confirmation outputs or change any gate. [Diagnosis and next steps](docs/PAIRED_REPAIR_DIAGNOSIS.md).


The batch8 clock audit explains why mean response and allocated GPU time differ: joint0.12 reduces mean response20.16% but full-batch elapsed time4.62%. All35 clock decompositions are exported. The service-agreement audit observes one discordant result even under the same prefix/action/declared seed; paired question differences are not all action-caused corrections. [Clock figure](artifacts/dense-stop-20261113/batch-clocks/05-batch-clock-breakdown.png) · [All35 clock rows](artifacts/dense-stop-20261113/batch-clocks/batch-clocks.csv) · [All34 service-agreement comparisons](artifacts/dense-stop-20261113/SERVING_AGREEMENT.json) · [Five-figure export validation](artifacts/dense-stop-20261113/EXPORT_VALIDATION.json).

**Complete Chinese research history (2026-11-12):** [24-page PDF: all methods and results](output/pdf/VoC_全阶段方法与结果总结_2026-11-12.pdf). It covers every completed method family, the three requested tradeoff experiments, all 32 CPU development settings, all 22 A64 and 22 B64 configurations, training locations and the closed planning budget. Favorable pilots, failed replication and development-only findings are kept separate. [Locked sources and hashes](output/pdf/VoC_全阶段方法与结果总结_2026-11-12.sources.json). The report uses existing data and adds no GPU work.

**Previous optimization (2026-11-12): a new STOP-relative LoRA controller was trained, audited and rejected on development data.** One L4 trained four832-question fit/64-question held-out models plus the final896-question model,4epochs each. All640 earlier and256 A64-stage fitting questions were reused from cache; no new answers were generated. The answering Qwen3-0.6B stayed frozen. Training took17.2 minutes.

The new controller's development action ranking is**57.35%**, compared with60.53% for the old gain head and68.67% for a mean-gain diagnostic. At Fixed512's token cap, its MC accuracy is**3.00pp below the complete312-point development control frontier**. Fitting ranking reaches93.63% on seen questions, exposing a large fitting/generalization gap. These are development diagnostics; they do not replace the separate A64/B64 results. All five adapters, all nine price points and negative outcomes are retained. The candidate is not deployed.

![STOP-relative LoRA development tradeoff and complete control frontier](artifacts/stop-gain-lora-20261112/development-tradeoff.png)

That stage's GPU is confirmed stopped. It adds**USD0.68103 conservative planning**, bringing its closed carried total to**USD69.59186**, below the thenUSD70 cap; this is not an invoice or coupon balance. The subsequent data/calibration/confirmation stage is now authorized underUSD80 and running as described above. [Results and all nine rows](docs/STOP_GAIN_LORA_RESULTS.md) · [Weights/head audit](artifacts/stop-gain-lora-20261112/TRAINING_AUDIT.json) · [Policy/gate audit](artifacts/stop-gain-lora-20261112/DEVELOPMENT_VALIDATION.json) · [CSV](artifacts/stop-gain-lora-20261112/operating-points.csv) · [Closed allocation](artifacts/stop-gain-lora-20261112/FINAL_ALLOCATION.json).

All five compact LoRA adapters and the complete24-file run are verified against pushed commit117fc6e. After specific user approval and Google login refresh, this stage's temporary VM,100GB boot disk and copied image are verified deleted. At that cleanup, the project had zero running instances. The two original VMs remain stopped and their disk identities are preserved; those retained original disks can still incur storage charges. [Verified model backup](artifacts/stop-gain-lora-20261112/MODEL_BACKUP_VERIFIED.json) · [Specific user authorization](artifacts/stop-gain-lora-20261112/CLEANUP_AUTHORIZATION.json) · [Verified cleanup](artifacts/stop-gain-lora-20261112/CLEANUP_VERIFIED.json).

**Frozen B64 replication is complete and audited: the A64 advantage did not repeat.**
The same Qwen3-0.6B, LoRA, gain/cost weights and all22 configurations were evaluated on64 different unused official-test questions. All1,408 requests/176 batches completed without runtime errors. Models/choices were pushed before unblinding; B64 has no retraining or test-based retuning.

| Requested experiment:8 candidates vs all14 controls | New B64 result |
| --- | --- |
| ① Same accuracy | At75% sample accuracy, VoC needs**32.37% more tokens,43.14% more GPU dollars,33.15% more time** than the complete baseline envelope.80% is unreachable for both families on this sample. |
| ② Same resources | At Fixed512's886.58-token cap:**−3.84pp**; at its$0.67932/1,000 GPU cap:−7.68pp; at its22.351-second cap:−4.04pp. |
| ③ Joint budgets and relation | At the primary's$0.99049/1,000 and24.563-second caps:**−3.03pp**; at Fixed512's joint caps:−7.68pp. All22 observations, descriptive fits and measured-cost contours remain visible. |

The prespecified price0.05 primary and Fixed512 both answer48/64, but primary GPU cost rises**45.80%**; tokens/time rise9.17%/9.89%. Price0.2 saves24.71% tokens and23.72% time but answers**five fewer questions**; GPU saving is1.90%, with a95% interval including zero. This is a measured quality–resource tradeoff, not an equal-quality gain. Same-token and broader-joint accuracy intervals also include zero; unreachable bootstrap draws are preserved. These pilots do not establish universal dominance, a cross-model scaling law or superiority to the proposal papers.

![Same sample accuracy: required tokens, GPU dollars and time](artifacts/advantage-replication-20261112/token-figures/experiment-1-equal-accuracy-tokens.png)

![Same resources: attainable accuracy and every baseline](artifacts/advantage-replication-20261112/token-figures/experiment-2-equal-token-budget.png)

![Token–accuracy relation and measured-dollar contours; red frontier includes baselines](artifacts/advantage-replication-20261112/token-figures/experiment-3-token-accuracy-contours.png)

![Separate A64 and B64 three-experiment comparison](artifacts/advantage-comparison-20261112/three-experiment-replication.png)

All10 B64 figure sets/30 PNG–PDF–SVG files,75 raw-file hashes and numerical exports pass validation; all46 separate-cohort comparisons are retained. A64 remains separate below. Thirty-two additional CPU settings failed their registered gates and were not deployed. The latest nested shrinkage study independently refits12 inner parent models and10 shrink models, exactly reproduces30,720 prediction scalars and4,608 decisions, and preserves all18 operating points. The mean-only control's best qualifying-quality saving is about3.0%, below the5% gate. These are training diagnostics, not new held-out results. All285 local checks pass. [Correction/harm analysis](docs/TRANSITION_GAIN_DEVELOPMENT_PROTOCOL.md), [mean-only control](docs/MEAN_GAIN_CONTROL_RESULTS.md) and [nested shrinkage](docs/SHRUNK_GAIN_DEVELOPMENT_RESULTS.md) retain every setting and validation.

B64's historical closed conservative planning is**USD2.06947 incremental / USD68.91084 cumulative**; the later STOP-gain training total is reported above. Complete B64 results/README are pushed. After explicit user authorization, both B64/A64 temporary study VMs, their100GB boot disks and the shared image are verified deleted. The two original VMs remain stopped with their disks preserved; those retained original disks can still incur storage charges. The new STOP-gain stage passed289 preflight checks, then completed its protected allocation and stopped; it adds no independent serving result.

[Full B64 report and all22 measurements](docs/ADVANTAGE_REPLICATION_RESULTS.md) · [Three-experiment tables](artifacts/advantage-replication-20261112/tables/) · [Token tables](artifacts/advantage-replication-20261112/token-tables/) · [All46 A64/B64 comparisons](artifacts/advantage-comparison-20261112/three-experiment-comparison.md) · [Joint money/time contours](artifacts/advantage-replication-20261112/figures/experiment-3-joint-resources.png) · [Cost breakdown](artifacts/advantage-replication-20261112/figures/batch8-resource-breakdown.png) · [Passed audit](artifacts/advantage-replication-20261112/AUDIT.json) · [Ten-figure validation](artifacts/advantage-replication-20261112/RESULTS_VALIDATION.json) · [Comparison validation](artifacts/advantage-comparison-20261112/VALIDATION.json) · [Verified cleanup](artifacts/advantage-replication-20261112/CLEANUP_VERIFIED.json) · [Training diagnosis](docs/ADVANTAGE_TRAINING_DIAGNOSIS.md) · [Nonlinear development](docs/NONLINEAR_GAIN_DEVELOPMENT_RESULTS.md) · [Training locations](docs/TRAINING_HISTORY.md) · [Current manuscript](docs/PAPER_DRAFT.md).

**Earlier A64 endpoint, retained separately.**

**Advantage VoC A64 is complete and audited: 256 new training questions, 22 measured configurations, 64 unused official-test questions.**
The frozen Qwen3-0.6B and previous LoRA encoder feed a stop-relative gain head selected on new-question OOF data. Eight positive computation prices are compared with all fourteen controls, including matched-data confidence stopping.

| Requested experiment | A64 measured-policy frontier estimate |
| --- | --- |
| ① Same accuracy | At80% sample accuracy: **17.08% fewer tokens,17.37% lower GPU dollars,16.63% less time**. Both families reach the target in60.93% of paired resamples; an unconditional95% savings interval is unavailable. |
| ② Same resource | At Fixed512's936.78-token cap: **+3.17pp**; at its24.168-second cap:+3.24pp. At the broader$1.10381/1,000 cap:+3.06pp; at its lower$0.65947 cap:−0.54pp. |
| ③ Joint constraints and relation | At$1.10381/1,000 and24.279 seconds:+3.29pp; at the lower Fixed512 joint caps:−0.52pp. All22 points, descriptive token fits and measured-cost contours remain visible. |

These are exploratory sample mixture frontiers; intervals include zero where available. The prespecified price0.05 primary improves47/64 to50/64 (**+4.69pp**) but costs **67.38% more GPU dollars**, with essentially unchanged tokens/time. It does not establish a cheaper primary controller. Price0.2 is a separately retained operating point:49/64,653.30 tokens,$0.59324/1,000,17.106 seconds; compared with Fixed512 it saves30.26% tokens,10.04% GPU dollars,29.22% time and answers two more correctly. Stronger baseline frontiers, unfavorable points and all uncertainty remain included.

![Same accuracy: tokens, GPU dollars and time](artifacts/advantage-voc-20261112/token-figures/experiment-1-equal-accuracy-tokens.png)

![Same resource budget: accuracy](artifacts/advantage-voc-20261112/token-figures/experiment-2-equal-token-budget.png)

![Token–accuracy relation and measured GPU-cost contours](artifacts/advantage-voc-20261112/token-figures/experiment-3-token-accuracy-contours.png)

The A64 GPU is stopped. Closed conservative planning is **USD5.70967 incremental / USD66.84136 cumulative**, leavingUSD3.15864 below the cumulativeUSD70 cap; these are planning figures, not an invoice or credit balance. Thirteen additional CPU-only gain/cost variants failed their registered development gates and were not deployed. The fixed B64 replication is now complete and reported above; its unfavorable result is retained separately from A64.

[Full A64 results and all22 configurations](docs/ADVANTAGE_VOC_RESULTS.md) · [Three-experiment tables](artifacts/advantage-voc-20261112/tables/) · [Token tables](artifacts/advantage-voc-20261112/token-tables/) · [Joint cost/time contours](artifacts/advantage-voc-20261112/figures/experiment-3-joint-resources.png) · [Passed audit](artifacts/advantage-voc-20261112/AUDIT.json) · [Ten-figure validation](artifacts/advantage-voc-20261112/RESULTS_VALIDATION.json) · [Training locations](artifacts/advantage-voc-20261112/TRAINING_HISTORY.json) · [Progress and source chain](docs/ADVANTAGE_VOC_PROGRESS.md).

**Restart-risk follow-up is complete:64 fresh questions ×16 configurations.**
The answering Qwen3-0.6B stayed frozen; the controller was trained on640 cached
fitting questions. All1,024 requests completed and the training/serving audits
passed. Models and choices were pushed in`ced1f4f` before importing fresh outcomes;
actual GPU source was`edd4a36`. This is a new GSM8K train-held-out cohort, separate
from every older study below. It does not establish a paper-baseline or universal
frontier win.

| Same fresh64 questions | Correct / accuracy | Full generated tokens | GPU USD/1,000 | Mean response seconds |
| --- | ---: | ---: | ---: | ---: |
| Fixed512, registered reference | 53/64 ·82.81% | 874.53 | 0.66084 | 22.04 |
| Confidence stop0.8, control | 53/64 ·82.81% | 605.56 | 0.62803 | 15.46 |
| RiskVoC0.2, secondary exploratory point | 52/64 ·81.25% | 548.27 | 0.48508 | 14.05 |
| **RiskVoC0.05, registered primary** | **51/64 ·79.69%** | **785.41** | **0.81390** | **19.91** |
| Fixed1024 | 54/64 ·84.38% | 1092.81 | 0.98049 | 27.38 |

RiskVoC0.2 saves**37.31% tokens,26.60% GPU dollars and36.25% time** versus
Fixed512, while answering**one fewer question**. This is a measured tradeoff,
not equal accuracy. The confidence control has the same observed53/64 and saves
30.76% tokens,4.97% dollars and29.85% time; its dollar-saving interval includes
zero, and it remains a baseline. The registered primary is negative:two fewer
correct,23.16% more GPU dollars. All16 measurements and uncertainty are retained.

| Requested controlled experiment: six RiskVoC policies vs all ten controls | Current finding |
| --- | --- |
| ① Same accuracy: tokens, dollars, time | At80%, savings are0.18%,2.20% and−1.68% respectively.82.81% is unreachable for the new family. |
| ② Same tokens or cost | At Fixed512's874.53-token cap:81.25% vs83.68%,−2.43pp. At its dollar cap:81.25% vs82.96%,−1.71pp. |
| ③ Token–accuracy relation and measured-cost contours | One backbone,16 actual configurations. Descriptive fixed-budget saturation; no stable RiskVoC or cross-model scaling law. The red frontier includes baselines. |

![Same accuracy: full tokens, GPU dollars and response time](artifacts/restart-risk-20261111/token-figures/experiment-1-equal-accuracy-tokens.png)

![Same resource budgets: attainable accuracy](artifacts/restart-risk-20261111/token-figures/experiment-2-equal-token-budget.png)

![Token–accuracy relationship and measured GPU-cost contours](artifacts/restart-risk-20261111/token-figures/experiment-3-token-accuracy-contours.png)

Blue contours interpolate measured GPU dollars inside the observed token/accuracy
hull; gray has no support. They are not an identified cost law or a forced
U-shaped preference loss. Red segments are expected mixtures of measured policies,
including controls. Frontier comparisons are exploratory with eight paired blocks,
10,000 draws and one serving repeat; infeasibility is retained. Tokens include
checkpoint, action and final-answer generation; GPU cost and latency also account
for controller/tool occupancy. Equal tokens does not imply equal dollars.

Both primary and0.2 actually change actions, with0/8 all-reference batches. The
primary's selected restart upper bounds cover6/6 observations, but this small,
selected sample is not a general tail guarantee. It still costs more than
Fixed512; the action execution and batch tails remain the main issue.

[Full results, all16 measurements and next steps](docs/RESTART_RISK_RESULTS.md) ·
[Training locations/history](docs/TRAINING_HISTORY.md) ·
[Equal-accuracy tokens/dollars/time CSV](artifacts/restart-risk-20261111/token-tables/equal-accuracy.csv) ·
[Equal-token CSV](artifacts/restart-risk-20261111/token-tables/equal-token-budget.csv) ·
[All exploratory operating-point contrasts](artifacts/restart-risk-20261111/OPERATING_POINT_CONTRASTS.json) ·
[Batch8 cost breakdown](artifacts/restart-risk-20261111/figures/batch8-resource-breakdown.png) ·
[Joint money/time contours](artifacts/restart-risk-20261111/figures/experiment-3-joint-resources.png) ·
[Passed audit](artifacts/restart-risk-20261111/AUDIT.json) ·
[Ten-figure export validation](artifacts/restart-risk-20261111/RESULTS_VALIDATION.json).

GPU is stopped. Closed conservative planning is**USD3.77717 new / USD61.13170
cumulative**, below the incrementalUSD4 authorization, including idle time and
oneUSD0.60 reserve. This is not an invoice or verified coupon balance. Full results
were pushed before this stage's temporary VM,100GB disk and copied image were
deleted and verified. Original stopped VMs/disks remain preserved and can still
incur storage charges. No further GPU stage has started.
[Cleanup verification](artifacts/restart-risk-20261111/CLEANUP_VERIFIED.json) ·
[Closed allocation](artifacts/restart-risk-20261111/FINAL_ALLOCATION.json) ·
[Transport recovery without modifying results](artifacts/restart-risk-20261111/TRANSPORT_RECOVERY.json) ·
[Frozen protocol](docs/RESTART_RISK_PROTOCOL.md).

**StageA is complete and audited; this batch8 pilot did not improve the frontier.**
Collected128 new training questions/2,560 action outcomes, then trained four
question-held-out adapters and one final controller on640 fitting questions.
The Qwen3-0.6B answering solver stayed frozen. All10 strategies completed the
same32 fresh pilot questions,320 requests/40 batches, without runtime errors.
These are exploratory GSM8K train-split-held-out results, separate from every
older cohort below. Models and causal choices were pushed in`f8e5abf` before
opening fresh outcomes; actual GPU source is`1aa43af`.

| Same fresh32 questions | Accuracy | GPU USD/1,000 | Mean response seconds |
| --- | ---: | ---: | ---: |
| Fixed128 | 62.50% (20/32) | 0.544 | 15.36 |
| Fixed512, registered reference | 68.75% (22/32) | 0.728 | 22.45 |
| **TailVoC1/1, registered primary** | **65.63% (21/32)** | **0.730** | **22.56** |
| TailVoC risk floor1/1 | 68.75% (22/32) | 0.723 | 22.36 |
| TailVoC point floor1.1/1 | 68.75% (22/32) | 0.905 | 20.80 |
| Prior LoRA, shared batched encoder | 71.88% (23/32) | 0.910 | 21.14 |
| Fixed1536 | 78.13% (25/32) | 1.287 | 30.12 |

Primary versus Fixed512: observed accuracy difference **-3.125pp**, GPU cost
**0.34% higher**, time **0.47% higher**. All four primary batches fell back to
CONTINUE512; the only discordant answer also had a regenerated checkpoint
mismatch. This is neither an adaptive-policy gain nor proof that training
reduced solver quality. Risk-floor and0.9-cap policies also fell back on all
batches; their sub1% timing/cost variations are not established policy savings.
The1.1-cap policy actively changed actions and saved7.37% mean time, but cost
24.40% more than Fixed512 at the same observed22/32 correctness.

| 实验 | 新32题探索性结果：4个新版配置对全部6个对照的前沿 |
| --- | --- |
| **① 相同准确率** | 新版最高68.75%，75%目标不可达；baseline前沿可达75%。没有证实同准确率资源节省。 |
| **② 相同费用/时间** | Fixed512的$0.728/千题费用预算下：68.75%对68.75%，差0pp；22.45秒预算下：68.75%对72.79%，差-4.04pp。 |
| **③ 两个预算共同约束** | 同时限制$0.728/千题与22.45秒：样本混合前沿均为68.75%，差0pp；重采样可达率86.09%，不能据此证明总体持平。 |

Four common question blocks and one serving repeat yield descriptive uncertainty,
not paper-level confirmation. Frontiers/contours describe expected mixtures of
measured policies, not additional observations or an imposed U-shaped loss.
All10 points, infeasible regions and baseline-favored regions remain visible.
The prior LoRA is our internal earlier controller; the proposal papers have not
yet been faithfully reproduced in this comparison.

![Same accuracy, resources required](artifacts/batch-tail-stage-a-20261111/figures/experiment-1-equal-accuracy.png)

![Same budget, attainable accuracy](artifacts/batch-tail-stage-a-20261111/figures/experiment-2-equal-budget.png)

![Joint money/time constraints and actual baseline comparison](artifacts/batch-tail-stage-a-20261111/figures/experiment-3-joint-resources.png)

[Full StageA results and next fixes](docs/BATCH_TAIL_STAGE_A_RESULTS.md) ·
[Three-experiment table/CSVs](artifacts/batch-tail-stage-a-20261111/tables/three-experiment-summary.md) ·
[Batch8 cost breakdown](artifacts/batch-tail-stage-a-20261111/figures/batch8-resource-breakdown.png) ·
[Primary uncertainty](artifacts/batch-tail-stage-a-20261111/figures/primary-contrast-intervals.png) ·
[Passed audit](artifacts/batch-tail-stage-a-20261111/AUDIT.json) ·
[Export validation](artifacts/batch-tail-stage-a-20261111/RESULTS_VALIDATION.json).

The temporary VM,100GB boot disk and copied image are confirmed deleted; the two
original VMs remain stopped with their disks preserved. Closed conservative planning is
**USD3.949806 new / USD57.354530 cumulative**, including the singleUSD0.60 reserve,
below the authorizedUSD5/60 limits. These are planning estimates, not a billing
export or coupon balance. StageB is not authorized or started.
[Closed allocation](artifacts/batch-tail-stage-a-20261111/FINAL_ALLOCATION.json) ·
[Cleanup verification](artifacts/batch-tail-stage-a-20261111/CLEANUP_VERIFIED.json) ·
[Fixed protocol](docs/BATCH_TAIL_STAGE_A_PROTOCOL.md) ·
[Progress record](docs/BATCH_TAIL_STAGE_A_PROGRESS.md).

**Previous CPU preparation, before the StageA GPU experiment.**
A separate19-feature paired cost model lowers grouped training batch-wall
difference prediction RMSE from11.745s to10.085s (14.13%). This is a prediction
diagnostic, not measured inference savings. A new bounded planner adds a quality
floor and includes paid overhead; its risk-adjusted variant still falls back on
all16 training blocks. Better action-gain learning is needed before claiming an
equal-accuracy efficiency improvement. Published studies below are unchanged.
[Optimization and staged compute plan](docs/BATCH_TAIL_OPTIMIZATION_PLAN.md) ·
[What Fixed512 means and paper-baseline status](docs/BASELINE_COMPARISON_STATUS.md) ·
[CPU development evidence](artifacts/batch-tail-voc-20261111/development/DEVELOPMENT_REPORT.json).
All232 local unit checks pass, including model-pair compatibility, exact small
search, batch8 beam/reference retention and predicted-quality fallback behavior.
At that CPU-stage checkpoint no GPU had been requested and the cap wasUSD55.
The user subsequently authorized only theUSD5 StageA pilot described above;
the proposed additionalUSD15 confirmation remains unapproved.

**LoRA confirmation is complete and audited:128 fresh questions ×12 configurations.**
All1,536 requests/192 batches finished without runtime errors. Actual controller
training updated1,216,850 LoRA/head parameters; the answering Qwen3-0.6B stayed
frozen. Training and complete serving audits passed. Source/model/causal choices
were pushed in`6e7f720` before opening outcomes. These are new GSM8K train-held-out
questions; scores are not pooled with the earlier128-question study below.

| Same fresh128 questions | Accuracy | GPU USD/1,000 | Mean response seconds |
| --- | ---: | ---: | ---: |
| Fixed512, registered reference | 71.88% (92/128) | 0.651 | 22.22 |
| **LoRA VoC budgeted1/1, primary** | **74.22% (95/128)** | **0.633** | **19.06** |
| Frozen v2 guarded1/1 | 75.78% (97/128) | 0.660 | 22.62 |
| LoRA VoC budgeted1.25/1.25 | 75.78% (97/128) | 0.889 | 23.11 |
| Fixed1536 | 78.91% (101/128) | 1.258 | 31.93 |

Against Fixed512, the primary gains **2.34pp accuracy**, saves **2.75% GPU dollars**
and **14.23% mean time**. Paired-block95% intervals are[-3.91,+8.59]pp,
[-0.20,+5.90]% and[+10.35,+17.68]% respectively: accuracy and dollar gains remain
uncertain. Against the remeasured old v2 primary, it saves4.06% GPU dollars and
15.73% time while answering two fewer questions correctly. It is not a general
frontier win. All12 measurements, including unfavorable controls, are retained.
Fixed512 uses the same solver with up to512 additional reasoning tokens after
the256-token checkpoint, plus the common final-answer cap. It is not a separate
pretrained model or a faithful implementation of either proposal paper.

| Three controlled experiments | Final fresh128-question finding |
| --- | --- |
| **1. Equal accuracy** | At75% sample accuracy, LoRA needs20.39% more GPU dollars; separately minimizing mean time gives2.40% less time. Bootstrap reachability is73.78%, so no unconditional95% interval.80% is unreachable. |
| **2. Equal money or time** | At the primary'sUSD0.633/1,000 cap:74.22% versus baseline frontier75.04% (-0.82pp). At its19.06s mean-time cap:74.22% versus73.05% (+1.17pp). Both95% intervals include zero. |
| **3. Both caps** | AtUSD0.633/1,000 and19.06s jointly:74.22% versus73.05%,+1.17pp (95%[-5.27,+5.24]). At Fixed512's more permissive caps, the difference is-1.15pp. |

![Fresh128 equal accuracy](artifacts/lora-voc-20261111/figures/experiment-1-equal-accuracy.png)

![Fresh128 equal resources](artifacts/lora-voc-20261111/figures/experiment-2-equal-budget.png)

![Fresh128 joint resource contours](artifacts/lora-voc-20261111/figures/experiment-3-joint-resources.png)

Blue contours and red conditional paths use expected mixtures of the actual
measurements, not a preference-loss function or a forced U-shape. Mixture points
are estimates, not new experimental observations. Eight controls, including old
v2, define the baseline frontier. The strict3-vs9 comparison additionally treats
accuracy-only LoRA as a control. The0.75 setting remains more GPU-expensive than
1/1 despite lower mean tokens/time: batch physical-cost prediction still needs
improvement. Single-checkpoint results do not establish repeated stopping control
or wins over faithfully reproduced paper baselines.

All GPUs are stopped. Final cumulative conservative planning is **USD53.404725<55**,
carrying every prior session and reserves; this is not an invoice or a verified
coupon balance. This round's temporary VM,100GB boot disk and copied image have
been deleted and verified. The two original VMs remain stopped and their disks
are preserved; those retained disks can still incur storage charges.
[Cleanup verification](artifacts/lora-voc-20261111/CLEANUP_VERIFIED.json).

[Full LoRA report](docs/LORA_VOC_CONFIRMATION_RESULTS.md) ·
[Three-experiment table](artifacts/lora-voc-20261111/tables/three-experiment-summary.md) ·
[All12 measurements](artifacts/lora-voc-20261111/figures/measurements.csv) ·
[Primary uncertainty figure](artifacts/lora-voc-20261111/figures/primary-contrast-intervals.png) ·
[Full audit](artifacts/lora-voc-20261111/AUDIT.json) ·
[10,000-draw analysis](artifacts/lora-voc-20261111/analysis.json) ·
[Allocation closeout](artifacts/lora-voc-20261111/FINAL_ALLOCATION.json).
All six figure sets have PNG/PDF/SVG exports. All94 imported raw files retain
their archive hashes; all six PNGs were visually inspected.

### Previous independent128-question v2 study

**Independent128 /24 configurations is complete and audited.**
All3,072 test requests and384 batches finished with zero runtime errors. Source/model/
causal choices were pushed in`7a53f00` before opening outcomes. All official grades,
exact requests, features, token and physical-resource ledgers reproduce.

The predeclared guarded1/1 primary choseContinue512 on all128 questions and fell
back on all16 batches. It matched Fixed512 at77.34% but cost1.32% more GPU dollars
and took1.67% longer. Its observed paired grades were identical; this does not
establish population equivalence. The controller has not demonstrated a robust
frontier improvement.

**Best observed v2 setting: Utility80.47% (103/128).** This is exploratory selection
among the registered settings, not the predeclared primary result.

| Same128 questions | Accuracy | GPU USD/1,000 | Mean response seconds |
| --- | ---: | ---: | ---: |
| Fixed512 | 77.34% | 0.715 | 23.43 |
| **VoC Utility** | **80.47%** | **0.807** | **23.12** |
| Fixed1536 | 81.25% | 1.291 | 32.69 |
| Fixed Verify512 | 80.47% | 0.727 | 23.62 |

Utility answers one fewer question correctly than Fixed1536 while saving37.45%
GPU dollars and29.28% mean time. Fixed Verify reaches the same observed accuracy
for fewer GPU dollars than Utility. All these points remain in the figures.

| Three controlled experiments | Independent128 finding |
| --- | --- |
| **1. Equal accuracy** | At least75% sample accuracy: the v2 family needs28.67% more GPU dollars and28.00% more mean time than the full baseline expected-mixture frontier. |
| **2. Equal money or time** | No v2 setting fits Fixed512'sUSD0.715/1,000 cost cap. At its23.43s time cap, v2 is80.47% versus baseline80.29% (+0.18pp), with only63.65% bootstrap feasibility; no unconditional95% interval. |
| **3. Both caps** | The v2 family is infeasible under both Fixed512 caps; the baseline expected-mixture frontier reaches80.12%. |

![Independent128 equal accuracy](artifacts/joint-voc-20261111/figures/experiment-1-equal-accuracy.png)

![Independent128 equal resources](artifacts/joint-voc-20261111/figures/experiment-2-equal-budget.png)

![Independent128 joint resource contours](artifacts/joint-voc-20261111/figures/experiment-3-joint-resources.png)

Blue contours and red conditional paths use empirical expected mixtures of
measured policies. Dense grids and descriptive fits add no observations. All24
points and unfavorable regions remain; infeasible bootstrap draws are retained.

[Full128 report](docs/JOINT_VOC_V2_RESULTS.md) ·
[Three-experiment table](artifacts/joint-voc-20261111/tables/three-experiment-summary.md) ·
[Best observed comparison CSV](artifacts/joint-voc-20261111/tables/best-observed-policy-comparison.csv) ·
[Audit](artifacts/joint-voc-20261111/AUDIT.json) ·
[10,000-draw analysis](artifacts/joint-voc-20261111/analysis.json) ·
[All24 points](artifacts/joint-voc-20261111/figures/measurements.csv).
All six figure sets have PNG/PDF/SVG exports. The stricter6-vs18 objective
comparison is also preserved; accuracy-only/token-only controls do not count
as evidence for joint optimization.

The original allocation closed at conservative cumulative planningUSD51.077836;
all three VMs were stopped at that closeout. This is not a final invoice or
verified coupon balance.[Original closeout](artifacts/joint-voc-20261111/FINAL_ALLOCATION.json).

**Separate LoRA follow-up:** the same temporary L4 was restarted under a fresh
at-most-three-hour guard after the original closeout. Training and128×12
confirmation are now complete, with final results at the top of this README.
The frozen answering model and separate trained encoder are preserved; distinct
question cohorts remain separate. Closed cumulative planning isUSD53.404725.

[LoRA protocol](docs/LORA_VOC_CONFIRMATION_PROTOCOL.md) ·
[LoRA training audit](artifacts/lora-voc-20261111/TRAINING_PHASE_AUDIT.json) ·
[New budget guard](artifacts/lora-voc-20261111/BUDGET_GUARD.json) ·
[Methods](docs/JOINT_VOC_V2_METHODS.md) ·[Progress](docs/JOINT_VOC_V2_PROGRESS.md) ·
[Earlier training diagnostics](docs/JOINT_VOC_TRAINING_DIAGNOSTICS.md).
All223 local unit checks pass; CPU architecture, serialization and source-package
checks pass. Frozen original execution source70fe454; optional LoRA source90f7a09.

**Independent64-question batch-aware study complete: a measured tradeoff, without a reliable general frontier improvement.**
All59 configurations completed on the same frozen Qwen3-0.6B and Singapore L4:
3,776 requests,608 batches,zero runtime errors. Complete causal choices were
pushed in`ef7e2d1` before opening outcomes; all official grades, decisions,
exact requests, features, tokens and physical-resource ledgers pass the audit.
Training-only selection and the frozen CPU fit also reproduce. All174 local tests pass.

| Predeclared primary comparison | Accuracy | Full tokens/question | GPU USD/1,000 questions | Mean response seconds |
| --- | ---: | ---: | ---: | ---: |
| Fixed512 / batch8 | 45/64 =70.31% | 968.66 | 0.83938 | 25.4020 |
| BatchVoC cost.1 / latency.05 / batch8 | 43/64 =67.19% | 690.08 | 0.55796 | 18.4313 |

VoC saves **33.53% GPU dollars** and **27.44% mean response time**, with
**3.13pp lower observed accuracy**. The paired accuracy95% interval is
[-10.94,+3.13]pp: this does not establish an accuracy gain, equality or noninferiority.

The three controlled experiments compare all35 measured baseline configurations
against24 resource-aware VoC settings. Frontiers permit expected mixtures;
interior points are not newly measured controllers. These comparisons are exploratory.

| Experiment | Independent64-question finding |
| --- | --- |
| **1. Equal accuracy** | At75% sample accuracy, GPU cost is44.22% lower but mean response time is12.16% higher. Both families reach this boundary in only57.82% of bootstrap draws; no unconditional95% savings interval is claimed.80% is unreachable. |
| **2. Equal money or time** | At Fixed512's dollar cap, VoC71.87% versus baseline73.62%: **-1.76pp**. At its25.40s time cap: **-1.88pp**. Both intervals include zero. |
| **3. Both resources constrained** | At GPU USD0.839/1,000 and mean25.40s jointly, VoC71.87% versus baseline73.62%: **-1.76pp**,95% interval[-6.50,+1.56]pp. |

**01 / Equal accuracy: money and time needed**

![Independent64: equal accuracy resource requirements](artifacts/global-gpu-study-20261110/figures/experiment-1-equal-accuracy.png)

**02 / Equal money or time: attainable accuracy**

![Independent64: equal resource accuracy](artifacts/global-gpu-study-20261110/figures/experiment-2-equal-budget.png)

**03 / Joint money and waiting time: blue isoaccuracy contours and conditional optimal paths**

![Independent64: joint resources with all baselines](artifacts/global-gpu-study-20261110/figures/experiment-3-joint-resources.png)

Blue contours come from measured-policy expected-mixture envelopes, without a
preference-loss function or forced U-shape. Red stars are actual VoC measurements;
red/dashed paths maximize sample accuracy as both caps scale relative to
Fixed512/batch8. Infeasible regions and baseline-favored regions are retained.
The75% cost advantage is a fragile high-accuracy endpoint, not a universal win.

[Full three-experiment report](docs/BATCH_VOC_INDEPENDENT_RESULTS.md) ·
[Same-format result table](artifacts/global-gpu-study-20261110/tables/three-experiment-summary.md) ·
[All59 measured points / CSV](artifacts/global-gpu-study-20261110/figures/measurements.csv) ·
[Primary contrast with intervals](artifacts/global-gpu-study-20261110/figures/primary-contrast-intervals.png) ·
[Controlled-slice fits](artifacts/global-gpu-study-20261110/figures/controlled-slice-fits.png).
All six figure sets have300dpi PNG and editable PDF/SVG exports.

[Audit](artifacts/global-gpu-study-20261110/AUDIT.json) ·
[Analysis /10,000 paired draws](artifacts/global-gpu-study-20261110/analysis.json) ·
[CPU reconstruction](artifacts/global-gpu-study-20261110/CPU_FIT_REPRODUCTION.json) ·
[Reproduction commands](docs/BATCH_VOC_REPRODUCIBILITY.md) ·
[Registered protocol](docs/BATCH_VOC_PROTOCOL.md) ·
[Complete work log](docs/BATCH_VOC_PROGRESS_20261110.md).

GPU cost includes observed shared feature/controller work; model loading,
training, idle and other billed resources are separately accounted session expenses.
Cumulative conservative planning closed at **USD41.660253<45**, including reserves;
this is not an invoice or verified coupon balance. All GPUs are stopped.
[Allocation closeout](artifacts/global-gpu-study-20261110/FINAL_ALLOCATION.json) ·
[Verified cleanup](artifacts/global-gpu-study-20261110/CLEANUP_VERIFIED.json) ·
[Final validation](artifacts/global-gpu-study-20261110/FINAL_LOCAL_VALIDATION.json).
The temporary VM, its boot disk and global environment image are deleted.
No routers, reserved addresses or pending operations remain. The two original
stopped VMs and their100GB disks are retained; storage fees can continue.

The[16-question training-side preview](docs/BATCH_VOC_DEVELOPMENT_PREVIEW.md)
is preserved, including its earlier favorable observations; it was not independent
confirmation and did not generally reproduce here. This study uses a question-held-out
bank from GSM8K train,one0.6B solver and one-checkpoint budget control. It does not
faithfully reproduce the proposal papers or establish superiority over all models.
Earlier studies below remain separately labeled.

**Earlier E24 GPU-dollar/time study is complete; a reliable learned-VoC advantage remains unconfirmed.**
The fresh resource study covers **24 shared development questions, 3 backbones,
42 configurations, 1,008 real requests and 462 batches**. Complete choices were
pushed in `f7bc358` before opening outcomes; official grading, frozen decisions,
tokens and physical timing all pass the audit.

![Measured GPU-budget envelopes and sample-optimal reference](artifacts/resource-study-20261110/envelopes/resource-envelopes.png)

Blue lines are sample-estimated budget envelopes from actual configurations;
red peaks are expected-mixture optima, and teal markers are trained VoC.
They use no fitted preference loss or forced U shape. Warm model pools and
zero model-switch overhead are assumptions of the mixture interiors.

A real money/time exchange: Qwen3-4B Fixed128 at batch4 versus batch8 has the
same **24/24 observed answers**, while GPU cost falls **42.60%** and mean waiting
time rises **14.81%**. This is a small development sample, not 100% population accuracy.
Full-budget VoC on0.6B batch1 matches Fixed1536 at19/24 and saves16.04% GPU
cost/time; at batch8 it instead costs25.48% more and loses4.17pp. Local savings
do not establish superiority over the strong fixed-budget/backbone baselines.

![Joint money and response-time constraints, with measured baselines](artifacts/resource-study-20261110/controlled-comparisons/joint-resources-all-backbones.png)

[Full resource findings](docs/MEASURED_COST_LATENCY_RESULTS.md) ·
[Equal accuracy](artifacts/resource-study-20261110/controlled-comparisons/equal-accuracy.png) ·
[Equal money or time](artifacts/resource-study-20261110/controlled-comparisons/equal-resources.png) ·
[Same-backbone joint view](artifacts/resource-study-20261110/controlled-comparisons/joint-resources.png) ·
[Pure measured configurations](artifacts/resource-study-20261110/envelopes/measured-cost-accuracy.png) ·
[All42 points / intervals](artifacts/resource-study-20261110/envelopes/measurements.csv) ·
[CPU reproduction](docs/MEASURED_COST_LATENCY_REPRODUCIBILITY.md).
All figures also have PDF/SVG exports. The resource study does not replace the
independent primary results below or reproduce the two proposal papers.

**B150 primary and C50 supplementary results are audited; no reliable VoC frontier improvement yet.**
Complete choices were pushed in`c723f53` before outcomes were opened. All1,600
paired budget interventions, official grading, frozen CPU fits and21,600 saved
original/secondary decisions reproduce. Recovered/interrupted sources remain
separate. [Complete results](docs/BUDGET_LARGE_RESULTS.md) ·
[Reproduction](docs/BUDGET_LARGE_REPRODUCIBILITY.md).

| Original150-question primary | Accuracy | Full tokens/query | Solo seconds/query |
| --- | ---: | ---: | ---: |
| Fixed512 | 71.00% | 918.48 | 20.139 |
| Fixed1536 | 72.67% | 1341.02 | 29.365 |
| Original VoC λ=.1 | 71.33% | 1155.07 | 25.312 |
| Full-budget selection VoC λ=.1, secondary | 69.00% | 1048.18 | 22.970 |

OriginalVoC saves13.87% tokens versus long reasoning with1.33pp lower accuracy.
Against Fixed512 it uses25.76% more tokens for an observed+.33pp
(95% paired interval−2.33 to+3.00). The prespecified utility contrast does not
establish an improvement. Tail50 and pooled200 remain supplementary.

**Same resource budget: accuracy differences against measured baselines**

![150-question primary: matched-cost accuracy comparisons](artifacts/budget-large-recovered-20261110/analysis-original/efficiency-figures/equal-resources.png)

**Same accuracy: resource requirements and savings**

![150-question primary: equal-accuracy costs](artifacts/budget-large-recovered-20261110/analysis-original/efficiency-figures/equal-accuracy.png)

Markers are actual frozen policies. Curves are sample-estimated expected
mixtures; pointwise intervals and infeasible targets are retained. The
accuracy-only ablation includes all four hard caps, and the cost-aware family
retains all positive-price/cap combinations. These controls are not reproductions
of Knowing When to Quit or CoT2-Meta.
[All56 original points](artifacts/budget-large-recovered-20261110/analysis-original/all-policies.csv) ·
[All108 secondary points](artifacts/budget-large-recovered-20261110/analysis-secondary/all-policies.csv) ·
[Secondary equal-quality view](artifacts/budget-large-recovered-20261110/analysis-secondary/efficiency-figures/equal-accuracy.png) ·
[Paired contrasts](artifacts/budget-large-recovered-20261110/analysis-original/paired-contrasts.csv).

Two training-only Fixed512-anchor refinements, including separate action heads,
completed nested question CV and exactCPU reproduction. Both spending gates
failed; neither received a new independent GPU test.
[Development findings](docs/ANCHOR_REFINEMENT_RESULTS.md).

Earlier E24 allocation closeout (superseded by the current study above): the authorization was **USD45**. Its seven audited sessions
end at **66,792 rounded allocated seconds**; the conservative planning amount
is **USD31.55333**, including earlier/network/storage reserves. This is not an
invoice or verified coupon balance. E alone is approximatelyUSD1.36 of GPU,
CPU and RAM at the common public reference rates, before credits/taxes and
excluding disks/network. Both GPU VMs are stopped, with no routers or reserved
addresses; retained disks can still incur storage charges.
[Allocation audit](artifacts/allocation-audit-20261110-final.json) ·
[Cleanup](artifacts/resource-study-20261110/CLEANUP_VERIFIED.json) ·
[Prices](artifacts/resource-prices-20261110/).

**20-question pilotA: measured loss contours (separate from the audited150-question primary).**
The220-questionVoC atλ=.1 matches fixed1536:77.5% /1329.85 tokens. Its low-cost
mode saves65.5% tokens and observes70% accuracy; paired accuracy uncertainty is
wide and no adaptive advantage is established. Background contours show the
fixed evaluation loss `Jα=(1−accuracy)+α*tokens/1024`, α=.1; markers are experiments.
[Full pilot results](docs/BUDGET_PILOT_RESULTS.md) ·
[How to read the loss landscape](docs/LOSS_LANDSCAPE.md) ·
[Preference sensitivity](artifacts/budget-sweep-20261109/contours/loss-contours-preference-sensitivity.png) ·
[Vector PDF](artifacts/budget-sweep-20261109/contours/loss-contours.pdf)

![Measured pilotA accuracy/cost with analytic equal-loss contours](artifacts/budget-sweep-20261109/contours/loss-contours.png)


**Refinement complete — training-side CV, no new independent test:**
100 fresh training questions produced 1,312 additional paired action rollouts.
The 200-question nested-CV controller shows a visible cost/accuracy exchange:
λ=.2/.4/.8 save 11.69%/23.60%/31.66% full generated tokens, with 2/2.75/4.5 pp
lower accuracy than Continue. All six prices share the same model heads.
These costs are generated-token proxies; this stage has no new solo-latency test.

The prespecified λ=.1 point saves only 4.19% and loses 1 pp accuracy; its same-budget
gap against four fixed-rule mixtures is −.476 pp. The predeclared gate failed,
so **no new independent test ran at that stage**. Its50 reserved questions
were unused then; the separately registered pilotA now uses their first20.
[Full results](docs/CROSSFIT_REFINEMENT_RESULTS.md) ·
[Raw data / models / CSV](artifacts/crossfit-refinement-20261109/) ·
[CPU reproduction](docs/CROSSFIT_REFINEMENT_REPRODUCIBILITY.md)

![200-question training-side nested-CV trade-off, not independent testing](artifacts/crossfit-refinement-20261109/development-analysis/crossfit-development-zh.png)

**独立实验数据：原50题主评测的综合损失**

`J = (1 − 准确率) + 0.1 × 完整生成tokens / 1024`。下图从实际保存的rollout重新计算，
全部24策略使用同一个原预设主权重。最低样本均值是固定Verify；虚线只连接固定规则，
不拟合U形，也不代表同一策略增加预算的实验。新Crossfit的200题训练CV与本图分开报告。

![原50题独立主评测：全部实测策略的综合损失](artifacts/gain-study-20261109/measured-loss-views/primary/measured-heldout-loss-zh.png)

[补充100题实测图](artifacts/gain-study-20261109/measured-loss-views/supplementary/measured-heldout-loss-zh.png) ·
[150题补充合并实测图](artifacts/gain-study-20261109/measured-loss-views/pooled/measured-heldout-loss-zh.png) ·
[数据来源、公式与复现](docs/TOTAL_LOSS_VISUALIZATION.md)




The [gain/cost study](docs/GAIN_STUDY_RESULTS.md) is complete: **100 training/calibration
questions / 1,292 rollouts**, **50 primary test questions / 336 rollouts**, plus
**100 supplementary questions / 642 rollouts**. Frozen Qwen3-0.6B uses complete
4096-token final answers. All 2,850 saved lightweight-controller decisions,
official grading and token/seed/model seals reproduce. There are **24 policy
points on one backbone**, rather than 24 different LLMs.

**The prespecified λ=0.1 controller did not improve the primary frontier.**

| Evaluation | VoC λ=0.1 accuracy / tokens | Continue accuracy / tokens |
| --- | ---: | ---: |
| Primary, 50 questions | 61.00% / 1008.09 | 66.00% / 977.93 |
| Supplementary, 100 | 70.00% / 1004.27 | 69.50% / 911.17 |
| Pooled supplementary, 150 | 67.00% / 1005.54 | 68.33% / 933.42 |

The primary same-budget gap against **all baseline mixtures** is −6.00 percentage
points (exploratory 95% interval −15.00 to −0.89). The pooled λ=0 point reaches
69% / 962.80 tokens, but its same-budget +0.67 pp interval is −4.67 to +3.59.
It is not a replacement primary result or reliable superiority evidence.

**直观看 trade-off：省多少计算，牺牲多少准确率**

下图相对固定 Continue：低成本 λ=.8 **省47.7% tokens、少4.33个百分点准确率**；
准确率优先 λ=0 **多花3.1% tokens、观察到高.67个百分点**，后者尚无可靠优势。
该低成本点在150题上全部选择 Stop，与固定 Stop 的准确率和 token 均值相同；
它说明现有取舍，尚未体现自适应选择的优势。横轴越右越省，纵轴越上越准；
右上才是同时改善。原始主终点与完整前沿保留在下面。

![成本节省与准确率变化：150题补充解释图](artifacts/gain-study-20261109/decision-views/pooled/tradeoff-decisions-zh.png)

[主50题解释图](artifacts/gain-study-20261109/decision-views/primary/tradeoff-decisions-zh.png) ·
[补充100题解释图](artifacts/gain-study-20261109/decision-views/supplementary/tradeoff-decisions-zh.png) ·
[继续改进控制器的预设方案](docs/CROSSFIT_REFINEMENT_PROTOCOL.md)

**Primary endpoint: accuracy–cost frontier and accuracy gap at the same budget**

![Primary 50-question inference trade-off](artifacts/gain-study-20261109/analysis-primary/inference-tradeoff-tokens.png)

**Supplementary pooled analysis: original primary endpoint retained separately**

![Supplementary pooled 150-question inference trade-off](artifacts/gain-study-20261109/analysis-pooled/inference-tradeoff-tokens.png)

**Same-quality costs at predeclared targets**

![Supplementary pooled equal-quality inference costs](artifacts/gain-study-20261109/analysis-pooled/same-quality-cost.png)

At 60% target accuracy the pooled token saving is 0%; 70% and 80% are unreachable
and remain N/A. All λ points, negative results and infeasible resamples are
retained. Lines are exploratory test-estimated policy mixtures. Deployment
cost includes the shared prefix and full control overhead; **training costs
are separate**. [Measured-latency view](artifacts/gain-study-20261109/analysis-pooled/inference-tradeoff-latency.png),
[all raw data / PNG / PDF / SVG / CSV](artifacts/gain-study-20261109/),
[CPU reproduction](docs/GAIN_STUDY_REPRODUCIBILITY.md), and the
[English manuscript](docs/PAPER_DRAFT.md) are available.

The report includes pre-unblinding CountsOnly/NoVerify replays, saved-value
ranking/oracle diagnostics, truncation/format failures and research next steps.
No reliable verification correction benefit or universal model superiority is
claimed. [Recent related work](docs/RELATED_WORK_AUDIT.md) already studies
cost-aware and counterfactual control.

Both project VMs are **TERMINATED**; temporary NAT/router and the download
service are removed. Refinement used 3345.214 allocated T4 seconds, including
startup, idle, archiving and shutdown. Combined with earlier current-round work,
the rounded cumulative allocation is 21737 seconds (6.0381 hours), below 28800.
The unchanged USD10 earlier-work reserve plus USD1/hour and USD2 network/storage
reserve gives a **USD18.04 planning envelope**, not an invoice or billing guarantee.
Retained boot disks continue to incur storage costs. No further GPU run is active.

### Completed 30-question study

The [30-question independent study and training-investment comparison](docs/TRADEOFF_TEST30_RESULTS.md)
is complete: **196 held-out action rollouts**, plus **130 additional training
rollouts** extending the same 20 training/calibration prefixes from two to four
repeats. All runs completed without runtime errors. Models and test choices were
sealed before inspecting scores, with a pre-unblinding registry pushed to this branch.

The new λ=0.1 controller uses **29.3% fewer generated tokens than Continue**, but
its original-score accuracy is **63.3% versus 71.7%**. A separately labeled post-hoc
numeric-format audit gives **68.3% versus 73.3%**; its same-budget advantage over
fixed-rule mixtures is +1.60 percentage points with a −2.95 to +4.48 exploratory
95% interval. **A reliable frontier improvement has not been established.** All
policies, negative results, original labels and sensitivity results are retained.

![Frozen strict-scoring accuracy–cost comparison](artifacts/compare30-20261109/analysis/tradeoff.png)

The report includes standalone PNG/PDF/SVG figures, training-label investment,
source/seed/completeness audits, reproducible CPU fits, and the next research steps.
Both cloud VMs were stopped and temporary NAT/export services removed at that
study's completion. The completed gain/cost run above also used and stopped the T4 Spot VM; retained boot disks
still incur storage charges and final billing is pending. Confidence and a
single-call self-assessment baseline were evaluated in the gain/cost study;
MATH-500, full metacognitive-search reproduction, genuine multi-budget/multi-step
control and proposal-wide ablations remain outstanding.

### Earlier development evidence

Two real T4 Spot development pilots have completed on the same 20 GSM8K
training questions. The [full-answer + Verify v2 rerun](docs/PILOT_20_V2_RESULTS.md)
produced **130 paired rollouts, all gradable and EOS-terminated**, and a retrained
CPU controller. Action accuracies were STOP 75%, CONTINUE 85%, RESTART 70%;
VERIFY was 90% on only five eligible questions, matching CONTINUE on that subset.

Raw data, controller artifacts and [the first pilot report](docs/PILOT_20_RESULTS.md)
are checked in. These results do **not** establish independent learned-policy or
accuracy–cost improvements. The independent follow-up above did not confirm the
promising calibration replay. See [Panfeng's progress log](docs/PANFENG_PROGRESS.md).

An [offline trade-off analysis](docs/TRADEOFF_RESEARCH_PLAN.md) now includes full
checkpoint costs, fixed-policy randomized-mixture frontiers, question-bootstrap
intervals, nine cost-weight controller fits, and training-cost amortization
scenarios. The promising 7-question calibration replay is **not independent test
evidence**. Results and standalone plots are in
[the analysis archive](artifacts/tradeoff-dev20-20261108/). No extra GPU inference
was run for this analysis.

```bash
python3 -m voc_controller tradeoff \
  --input artifacts/long20-v2-20261109/collection \
  --output outputs/tradeoff-local-001 --fit-controllers
```

## Quick Start

Use Python 3.10+; Python 3.11 is recommended. From the project root, run:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[hf]'
python -m voc_baseline --config configs/gsm8k_smoke.json --output outputs/gsm8k-dev-001
```

The first run downloads the model and dataset. To check one problem first,
add `--limit 1` to the last command.

The default configuration uses Qwen3-0.6B on 20 GSM8K training problems with
reasoning budgets of 512 / 1024 / 2048 tokens and up to 128 additional answer
tokens. This is a legacy smoke configuration: the pilots found the 128-token
answer cap inadequate. Use the full-answer 4096-token protocol in
`configs/controller_long20_v2_data.json` when preparing the next experiments.

Outputs are saved in `outputs/gsm8k-dev-001/`: use `summary.csv` for aggregate
results and `records.jsonl` for individual outputs. Choose a new output directory
for each run. More commands are available in the [run guide (Chinese)](docs/BASELINE_ZH.md).

## Suggested Team Responsibilities

| Member | Area | Main Tasks |
| --- | --- | --- |
| Wenhe Ma (wm2544) | Model, data, and inference | Run the model and fixed-budget baseline; later support checkpoints and execution of all four actions. |
| Panfeng Jiang (pj2479) | Rollouts and Controller | Sample different actions from the same prefix, construct action-value targets, and train the lightweight Controller. |
| Zhuowei Chen (zc2858) | Baselines and evaluation | Implement the other two baselines, check grading, and produce accuracy-cost curves and ablation results. |

Each member owns their module's code and experiments. All three work together on
integration, result analysis, the report, and the presentation. Responsibilities
can be adjusted to match individual strengths.

## Development Plan

1. **Run the baseline:** Use a small set of GSM8K training problems to produce an initial accuracy-cost results table.
2. **Build the Controller:** Start with paired STOP / CONTINUE sampling and action-value learning, then run an end-to-end comparison.
3. **Complete the experiments:** Add VERIFY / RESTART and the other two baselines, evaluate on GSM8K and MATH-500, and write the report.

Implement these stages incrementally. Calibration, oracle regret, and the three
ablations from the proposal remain in the [alignment checklist](docs/PROPOSAL_ALIGNMENT.md).
Document any implementation simplifications in the report.
See the [development plan (Chinese)](docs/PLAN.md) for stage details.

## Experiment Conventions

- Use the same frozen model, problem set, and consistent grading rules across methods.
- Include reasoning and final-answer generation in cost accounting; also count tools, restarts, and Controller overhead when added.
- Adjust settings on training/validation data before evaluating on the test set. Keep failed and invalid answers in the reported statistics.
