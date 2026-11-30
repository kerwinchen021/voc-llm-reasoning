# VoC code index (2026-11-30)

Paper: *Compute-Optimal Stochastic Reasoning*. Reasoner models are frozen (Qwen3-0.6B / 1.7B); everything below is the
decision layer, data collection, and analysis. Large raw outputs (samples, hidden states) are **not** in git — they stay on
the Mac under the listed `results/` folders and on the GPU instance under `/workspace/voc/`.

| stage | what | code | key outputs (in git) |
|---|---|---|---|
| v60 | bounded VoC cascade (prefix 64 → forced answer ≤512 → validity / verify → repair → restart via Original70 Q̂ → fallback; option late-choice) | `runs/.../voc-batch-*/`, `fresh-validation-v1/` | leaderboard (`research-site-handoff/voc/assets/replays/leaderboard`), P51 report |
| v61 | per-step counterfactual collection (64/128/256 checkpoints, STOP/VERIFY/RESTART/CONTINUE) + fitted-Q controller | `v61-perstep/src`, `v61-perstep/analysis/three_claims.py` | `THREE_CLAIMS_v61.md/json` |
| v62 | hidden-state per-step controller (preregistered) | `v62-hidden/src/run_v62_collect.py`, `analysis/v62_analyze.py` | `V62_06b_REPORT.md`, `V62_17b_REPORT.md` |
| v63 / v63c | stochastic sampling grid: 1,100 dev q × {0.6B,1.7B} × L{128,256,512} × T{0.3,0.6,1.0} × 8 samples, forced short answer | `v63c/src/sample_job.py`, `run_sampling.sh`, `finalize.py` | — (raw samples local only) |
| laws | Law 1 (1−pass@k ∝ k^−α), Law 2 (T*), Law 3 (frontier a+b ln B) | `v63c/analysis/laws.py`, `analyze_v63.py` | `LAWS_18settings_20261130.json`, `FRONTIER_18settings_20261130.json` |
| cheap selector | cross-fitted logistic on length/agreement/forced features; weighted vote & stop | `v63c/analysis/wvote.py`, `wstop.py` | `WEIGHTED_VOTE_20261129.md`, `WSTOP_20261129.json` |
| v64 / v64b | end-of-answer residual stream (layers L/2, 3L/4) for every sample, prefill only | `v64-hidden/src/hidden_job.py`, `v64b-hidden/src/run_hidden.sh` | — (hidden states local only) |
| hidden selector | per-setting probe, transfer tests, pooled per-model probe + selector frontier | `v64-hidden/analysis/hprobe.py`, `hprobe_b.py`, `htransfer.py`, `hgeneral.py`, `hpool.py` | `HIDDEN_PROBE_20261129.md`, `HPROBE_ALL.json`, `HTRANSFER_*.json`, `HGENERAL_*.json`, `HPOOL_*.json` |
| figures / site | research-station pages and presentation figures | `research-site-handoff/voc-homepage-20261129/scripts/` (`laws_en.py`, `ur.py`, `figs.py`, `prev.py`), `voc_showcase.py`, `repatch*.py` | `method/`, `laws-viz.html` |
| paper | LaTeX drafts (Overleaf live: project 6b0b78d9…) | `output/pdf/v7x-v8x-draft/*-source.tgz`, `output/overleaf/` | PDFs v76–v83 |
