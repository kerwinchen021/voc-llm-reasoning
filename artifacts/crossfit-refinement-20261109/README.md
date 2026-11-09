# Crossfit refinement — completed training development stage

**No new independent test was run.** The registered λ=.1 gate failed after
collecting 100 fresh training questions and fitting the 200-question pool.
Original 50-question primary and 150-question supplementary test results remain
unchanged; the last 50 questions of the sealed bank remain unused.

| Price λ | Training outer-CV accuracy | Full tokens/query | Saving vsContinue | Accuracy change |
| --- | ---: | ---: | ---: | ---: |
| .1 (prespecified) | 80.125% | 843.42 | 4.19% | −1pp |
| .2 | 79.125% | 777.47 | 11.69% | −2pp |
| .4 | 78.375% | 672.55 | 23.60% | −2.75pp |
| .8 | 76.625% | 601.65 | 31.66% | −4.5pp |

Continue is 81.125% / 880.34 tokens on this development pool. These are 200
question groups with repeated outcomes averaged first, not 800 independent
questions. The CSV/JSON retain all six prices and four fixed references.
The small positive fixed-mixture gaps at λ=.05/.4 are development means, not
independent confirmation or reliable superiority evidence.

![Training-side cost/accuracy exchange](development-analysis/crossfit-development-zh.png)

- `run/`: exact 27 archived output files, including fresh100 training states,
  1,312 rollouts / 701,563 generated tokens, six frozen200-question models, nested
  fold membership,1,200 outer choices, selection grid, gate and phase logs.
- `training-audit.json`: official 2,604 training labels and six models / 1,200
  outer choices reproduced onCPU; maximum numerical difference 5.071e-11.
- `development-analysis/`: PNG/PDF/SVG, complete plot inputs, source hashes and CSV;
  four fixed-rule mixtures are the reference, with no new test claim.
- `cloud-runtime.json`: sanitized actual 3345.214-second allocation and cumulative
  USD18.04 planning envelope. Both VMs stopped, router and download port cleared.
- `DOWNLOAD_INTEGRITY.json` and `SHA256SUMS`: exact original archive/file hashes.
- `prototype100/`: earlier training-only prototype retained separately below.

**Training-CV total loss:** [ten measured development candidates](total-loss-view/observed-total-loss-zh.png).
This is development data, distinct from the [original independent test views](../gain-study-20261109/measured-loss-views/).
The fixed evaluation weight remains .1; no endpoint or outcome changes.
Historical concept assets are excluded from experimental presentation.
[Chinese explanation](../../docs/TOTAL_LOSS_VISUALIZATION.md).

[Protocol](../../docs/CROSSFIT_REFINEMENT_PROTOCOL.md) ·
[Full Chinese report](../../docs/CROSSFIT_REFINEMENT_RESULTS.md) ·
[Reproduction](../../docs/CROSSFIT_REFINEMENT_REPRODUCIBILITY.md)

The GPU executed source commit 4fe3c34526644bf90ad31c78c39f01c040b436ed;
package source 6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7
is unchanged. Only the lightweight CPU controller is fitted; the LLM is frozen.
Private complete cloud records stay in ignored local outputs, not this archive.

## Earlier 100-question prototype (historical)

The original150 test outcomes informed this follow-up design. They are not loaded for fitting or selection. The100-question pool is original training/calibration data; nested CV results below are development evidence, not independent test accuracy.

Five outer folds, four inner folds, shared heads across six prices and a fixed Continue fallback follow the pushed protocol. The primaryλ=.1 engineering spending gate fails: token saving2.344% is below10%. No reserved test questions have been run for this prototype.

| λ | Outer-CV accuracy | Full tokens/query | Saving vsContinue |
| --- | ---: | ---: | ---: |
| 0 | 77.00% | 888.02 | +0.03% |
| 0.05 | 77.25% | 876.14 | +1.37% |
| 0.1 | 77.25% | 867.50 | +2.34% |
| 0.2 | 77.00% | 854.55 | +3.80% |
| 0.4 | 75.25% | 677.79 | +23.70% |
| 0.8 | 71.00% | 478.45 | +46.14% |

`prototype100/training_source.py` preserves the exact CPU-prototype source matching the registry hash. The production trainer uses the existing core mixture helper to avoid installing plotting dependencies on the GPU; replay confirms the same prototype spending gate.

The100-question prototype above preceded the completed200-question stage. Its independent pilot gate also failed. The new collection/refit outcomes are reported at the top.

The original registration used the same USD20 allowance, with18391 rounded seconds already used and10289 guarded cloud seconds then available. Final allocation is reported above. The larger USD14 future estimate was not new authorization.

[Protocol](../../docs/CROSSFIT_REFINEMENT_PROTOCOL.md) · [Progress](../../docs/PANFENG_PROGRESS.md)
