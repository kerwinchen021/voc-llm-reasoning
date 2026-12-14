# External training-free baselines (ext-baselines-A, dev cohorts)

Pairs (question, seed): 4400; selection 3452, hold-out 948. Δ = accuracy minus Original70 on the same pairs (pp), 95% paired bootstrap CI over questions. Save = 1 − generated tokens / Original70 generated tokens.

| method | config | role | acc (all) | Δ vs O70 [CI] | save | hold-out Δ | hold-out save | gate cells |
|---|---|---|---|---|---|---|---|---|
| native_sc4 | - | only | 53.18 | +12.89 [+10.48, +15.05] | -556.1% | +10.97 | -555.6% | 0/8 |
| esc_w2 | - | only | 53.18 | +12.89 [+10.48, +15.05] | -431.8% | +10.97 | -422.5% | 0/8 |
| native_short | - | only | 48.05 | +7.75 [+5.82, +9.68] | -28.1% | +5.91 | -27.9% | 0/8 |
| deer | lam=0.99 | tuned_no_saving | 47.68 | +7.39 [+5.48, +9.25] | -20.5% | +5.70 | -20.1% | 0/8 |
| native_full | - | only | 46.80 | +6.50 [+4.82, +8.09] | -64.0% | +4.96 | -63.9% | 0/8 |
| codestop | thr=0.99,rmin=0.9,steps=1,delta=0.7,tau=6.0 | tuned_no_saving | 46.43 | +6.14 [+4.23, +8.00] | -3.8% | +4.32 | -3.1% | 0/8 |
| original70_sc4 | - | only | 45.45 | +5.16 [+3.57, +6.75] | -300.0% | +5.49 | -300.0% | 0/8 |
| halt_entropy | theta=0.02 | tuned_no_saving | 45.27 | +4.98 [+2.98, +6.91] | -14.1% | +3.80 | -16.1% | 0/8 |
| deer | lam=0.95 | paper_default | 45.14 | +4.84 [+2.95, +6.75] | -8.6% | +2.74 | -7.1% | 0/8 |
| codestop | thr=0.95,rmin=0.9,steps=1,delta=0.55,tau=9.5 | paper_default | 44.82 | +4.52 [+2.55, +6.39] | 0.5% | +2.22 | 1.4% | 0/8 |
| es_conv | k=10 | paper_default | 44.50 | +4.20 [+2.25, +6.20] | -16.8% | +1.37 | -17.1% | 0/8 |
| nothinking_vote4 | - | only | 36.55 | -3.75 [-6.16, -1.32] | -5.1% | -7.59 | -6.4% | 0/8 |
| nothinking | - | only | 30.86 | -9.43 [-11.27, -7.66] | 73.7% | -11.50 | 73.4% | 0/8 |
| es_conv | k=3 | tuned | 27.98 | -12.32 [-14.89, -9.57] | 56.2% | -14.45 | 54.3% | 0/8 |
| s1_budget | B=320 | tuned | 27.89 | -12.41 [-14.91, -9.82] | 56.0% | -14.87 | 55.2% | 0/8 |
| dynasor | I=128,k=2 | tuned | 27.16 | -13.14 [-15.82, -10.43] | 57.2% | -15.08 | 55.7% | 0/8 |
| dynasor | I=64,k=3 | paper_default | 25.34 | -14.95 [-17.70, -12.18] | 64.2% | -17.83 | 62.3% | 0/8 |
