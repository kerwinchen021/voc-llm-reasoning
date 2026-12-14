# Separate A64/B64 resource comparisons

Same frozen models, disjoint official-test questions. Positive values favor VoC; retain negative and infeasible results. These are exploratory expected batch-policy frontiers against all 14 controls, not a replacement for the registered primary. Reference-policy caps have cohort-specific measured values.

| Experiment | Target/cap | Metric | A64 benefit | B64 benefit |
| --- | --- | --- | ---: | ---: |
| 1 | 60% | full_generated_tokens | -18.958% | -10.781% |
| 1 | 60% | gpu_usd_per_query | -22.746% | -20.929% |
| 1 | 60% | request_latency_mean_seconds | -22.119% | -14.577% |
| 1 | 70% | full_generated_tokens | -3.568% | -36.018% |
| 1 | 70% | gpu_usd_per_query | -9.188% | -68.033% |
| 1 | 70% | request_latency_mean_seconds | -6.176% | -36.196% |
| 1 | 75% | full_generated_tokens | +1.552% | -32.375% |
| 1 | 75% | gpu_usd_per_query | -5.429% | -43.139% |
| 1 | 75% | request_latency_mean_seconds | +0.369% | -33.149% |
| 1 | 80% | full_generated_tokens | +17.079% | Infeasible |
| 1 | 80% | gpu_usd_per_query | +17.368% | Infeasible |
| 1 | 80% | request_latency_mean_seconds | +16.627% | Infeasible |
| 2 | Fixed_0_batch_8 | full_generated_tokens | Infeasible | Infeasible |
| 2 | Fixed_128_batch_8 | full_generated_tokens | -0.038pp | -6.066pp |
| 2 | Fixed_512_batch_8 | full_generated_tokens | +3.174pp | -3.839pp |
| 2 | Fixed_1024_batch_8 | full_generated_tokens | +3.125pp | -4.688pp |
| 2 | Fixed_1536_batch_8 | full_generated_tokens | +3.125pp | -4.688pp |
| 2 | AdvantageVoC_price_0.05_batch_8 | gpu_usd_per_query | +3.058pp | -4.688pp |
| 2 | Fixed_512_batch_8 | gpu_usd_per_query | -0.538pp | -7.677pp |
| 2 | AdvantageVoC_price_0.05_batch_8 | request_latency_mean_seconds | +3.290pp | -3.032pp |
| 2 | Fixed_512_batch_8 | request_latency_mean_seconds | +3.242pp | -4.042pp |
| 3 | AdvantageVoC_price_0.05_batch_8 | joint_gpu_dollars_mean_time | +3.290pp | -3.032pp |
| 3 | Fixed_512_batch_8 | joint_gpu_dollars_mean_time | -0.520pp | -7.677pp |

Numerical caps, original comparison records, both 95% intervals/reachability and every direct operating-point contrast are retained in COMPARISON.json/CSV. No pooled significance is computed.
