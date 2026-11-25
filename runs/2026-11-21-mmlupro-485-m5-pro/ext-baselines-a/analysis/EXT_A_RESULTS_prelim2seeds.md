# External training-free baselines (ext-baselines-A, dev cohorts)

Pairs (question, seed): 2200; selection 1726, hold-out 474. Δ = accuracy minus Original70 on the same pairs (pp), 95% paired bootstrap CI over questions. Save = 1 − generated tokens / Original70 generated tokens.

| method | config | role | acc (all) | Δ vs O70 [CI] | save | hold-out Δ | hold-out save | gate cells |
|---|---|---|---|---|---|---|---|---|
| native_short | - | only | 48.09 | +7.27 [+4.82, +9.64] | -30.2% | +5.70 | -32.5% | 0/4 |
| deer | lam=0.99 | tuned_no_saving | 47.77 | +6.95 [+4.50, +9.32] | -22.3% | +5.70 | -24.4% | 0/4 |
| native_full | - | only | 47.27 | +6.45 [+4.18, +8.55] | -66.7% | +4.85 | -69.8% | 0/4 |
| codestop | thr=0.99,rmin=0.9,steps=1,delta=0.7,tau=6.0 | tuned_no_saving | 46.36 | +5.55 [+3.00, +7.91] | -5.4% | +4.43 | -6.6% | 0/4 |
| halt_entropy | theta=0.02 | tuned_no_saving | 45.45 | +4.64 [+2.14, +6.91] | -15.6% | +4.01 | -18.9% | 0/4 |
| deer | lam=0.95 | paper_default | 44.95 | +4.14 [+1.68, +6.45] | -10.1% | +2.32 | -10.9% | 0/4 |
| codestop | thr=0.95,rmin=0.9,steps=1,delta=0.55,tau=9.5 | paper_default | 44.64 | +3.82 [+1.27, +6.27] | -1.1% | +1.90 | -1.8% | 0/4 |
| es_conv | k=10 | paper_default | 44.55 | +3.73 [+1.23, +6.27] | -18.8% | +2.74 | -23.2% | 0/4 |
| nothinking | - | only | 30.91 | -9.91 [-12.18, -7.64] | 73.5% | -11.60 | 72.1% | 0/4 |
| es_conv | k=3 | tuned | 28.68 | -12.14 [-15.09, -9.09] | 55.4% | -13.71 | 50.8% | 0/4 |
| s1_budget | B=320 | tuned | 27.77 | -13.05 [-16.05, -10.09] | 55.3% | -14.77 | 53.4% | 0/4 |
| dynasor | I=128,k=2 | tuned | 27.36 | -13.45 [-16.45, -10.45] | 56.7% | -14.56 | 52.9% | 0/4 |
| dynasor | I=64,k=3 | paper_default | 25.59 | -15.23 [-18.32, -12.18] | 63.4% | -17.93 | 60.5% | 0/4 |
