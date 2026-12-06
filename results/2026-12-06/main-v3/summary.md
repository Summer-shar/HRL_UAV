# Paper-2 results

Seeds: 4101, 4102, 4103; test scenarios 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40 (split "test"); deterministic execution; values = mean over seeds of scenario means (± std over seeds).
Fine-tuning recipe (M3, HoverSAC): v3 (alpha 0.002, actor lr 1e-05, 15 critic-only episodes).

| Method | Avg. delay (s) | High-priority delay (s) | Low-priority delay (s) | High p95 (s) | Low p95 (s) | Completed-task delay (s) | Compute+comm. energy (W) | Total energy (W) | Weighted cost (/s) | Unfinished rate | Offloaded fraction | UAV path (m) | Upload stage (s) | U2U stage (s) | CPU stage (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DH-TPCO | 0.5911 ± 0.022 | 0.437 ± 0.012 | 1.156 ± 0.059 | 0.8668 ± 0.029 | 3.135 ± 0.25 | 0.5902 ± 0.022 | 233.9 ± 0.18 | 344.5 ± 1.3 | 5.868 ± 0.15 | 0.001291 ± 8.4e-05 | 0.2844 ± 0.097 | 507.8 ± 63 | 0.303 ± 0.016 | 0.02066 ± 0.0053 | 0.2173 ± 0.0014 |
| TFOO (PPO+CVX) | 0.6278 ± 0.021 | 0.5053 ± 0.018 | 1.077 ± 0.028 | 0.83 ± 0.051 | 2.683 ± 0.074 | 0.6274 ± 0.021 | 224.9 ± 0.027 | 334.8 ± 1.5 | 6.064 ± 0.14 | 0.001138 ± 7.7e-05 | 0.3385 ± 0.0033 | 534.6 ± 71 | 0.2957 ± 0.021 | 0.09026 ± 0.00011 | 0.1916 ± 0.0016 |
| TOO (PPO+Equal) | 0.6686 ± 0.032 | 0.5125 ± 0.012 | 1.241 ± 0.13 | 0.8883 ± 0.029 | 3.255 ± 0.55 | 0.6678 ± 0.032 | 221.1 ± 0.41 | 331 ± 0.94 | 6.327 ± 0.23 | 0.001446 ± 0.0003 | 0.6667 ± 0 | 531.7 ± 34 | 0.2996 ± 0.015 | 0.1651 ± 0.033 | 0.1542 ± 0.0044 |
| NC (no cooperation) | 5.27 ± 0.13 | 0.6427 ± 0.21 | 22.22 ± 0.19 | 1.187 ± 0.26 | 74.04 ± 0.83 | 4.883 ± 0.11 | 225.8 ± 0.16 | 337.4 ± 1.6 | 39.12 ± 0.9 | 0.03448 ± 0.00042 | 0 ± 0 | 446 ± 95 | 0.61 ± 0.3 | 0 ± 0 | 4.609 ± 0.17 |
| Hover-SAC | 1.184 ± 0.0071 | 0.8973 ± 0.011 | 2.238 ± 0.015 | 1.66 ± 0.017 | 8.5 ± 0.058 | 1.14 ± 0.0069 | 229.3 ± 0.93 | 346.2 ± 0.93 | 10.05 ± 0.053 | 0.005859 ± 2.1e-05 | 0.3303 ± 0.057 | 0 ± 0 | 0.9027 ± 0 | 0.04519 ± 0.0076 | 0.1866 ± 0.0074 |
| CA (hover+equal) | 1.307 ± 0 | 0.9495 ± 1.4e-16 | 2.617 ± 0 | 1.7 ± 0 | 9.627 ± 0 | 1.263 ± 0 | 216.3 ± 0 | 333.1 ± 0 | 10.83 ± 0 | 0.006009 ± 1.1e-18 | 0.6667 ± 0 | 0 ± 0 | 0.9027 ± 0 | 0.2232 ± 0 | 0.131 ± 0 |

## Proposed vs others: truncated_delay_s

| Other | Proposed | Other | Change | Better scenarios | Wilcoxon p | Better seeds |
|---|---:|---:|---:|---:|---:|---:|
| TFOO (PPO+CVX) | 0.5911 | 0.6278 | -5.8% | 18/20 | 0.00199 | 3/3 |
| TOO (PPO+Equal) | 0.5911 | 0.6686 | -11.6% | 19/20 | 0.00021 | 3/3 |
| NC (no cooperation) | 0.5911 | 5.27 | -88.8% | 20/20 | 1.91e-06 | 3/3 |
| Hover-SAC | 0.5911 | 1.184 | -50.1% | 20/20 | 1.91e-06 | 3/3 |
| CA (hover+equal) | 0.5911 | 1.307 | -54.8% | 20/20 | 1.91e-06 | 3/3 |

## Proposed vs others: energy_w_compute_comm

| Other | Proposed | Other | Change | Better scenarios | Wilcoxon p | Better seeds |
|---|---:|---:|---:|---:|---:|---:|
| TFOO (PPO+CVX) | 233.9 | 224.9 | +4.0% | 0/20 | 1.91e-06 | 0/3 |
| TOO (PPO+Equal) | 233.9 | 221.1 | +5.8% | 0/20 | 1.91e-06 | 0/3 |
| NC (no cooperation) | 233.9 | 225.8 | +3.6% | 4/20 | 0.000322 | 0/3 |
| Hover-SAC | 233.9 | 229.3 | +2.0% | 0/20 | 1.91e-06 | 0/3 |
| CA (hover+equal) | 233.9 | 216.3 | +8.1% | 0/20 | 1.91e-06 | 0/3 |

## Proposed vs others: cost_per_s

| Other | Proposed | Other | Change | Better scenarios | Wilcoxon p | Better seeds |
|---|---:|---:|---:|---:|---:|---:|
| TFOO (PPO+CVX) | 5.868 | 6.064 | -3.2% | 16/20 | 0.00639 | 3/3 |
| TOO (PPO+Equal) | 5.868 | 6.327 | -7.3% | 19/20 | 0.000395 | 3/3 |
| NC (no cooperation) | 5.868 | 39.12 | -85.0% | 20/20 | 1.91e-06 | 3/3 |
| Hover-SAC | 5.868 | 10.05 | -41.6% | 20/20 | 1.91e-06 | 3/3 |
| CA (hover+equal) | 5.868 | 10.83 | -45.8% | 20/20 | 1.91e-06 | 3/3 |

## Proposed vs others: high_truncated_delay_s

| Other | Proposed | Other | Change | Better scenarios | Wilcoxon p | Better seeds |
|---|---:|---:|---:|---:|---:|---:|
| TFOO (PPO+CVX) | 0.437 | 0.5053 | -13.5% | 19/20 | 5.72e-06 | 3/3 |
| TOO (PPO+Equal) | 0.437 | 0.5125 | -14.7% | 19/20 | 3.81e-06 | 3/3 |
| NC (no cooperation) | 0.437 | 0.6427 | -32.0% | 20/20 | 1.91e-06 | 3/3 |
| Hover-SAC | 0.437 | 0.8973 | -51.3% | 20/20 | 1.91e-06 | 3/3 |
| CA (hover+equal) | 0.437 | 0.9495 | -54.0% | 20/20 | 1.91e-06 | 3/3 |

## Sweep: cpu_ghz (demand/capacity < 0.95; cells: delay / compute+comm power / joint cost)

| cpu_ghz | demand/capacity | DH-TPCO | TFOO (PPO+CVX) | TOO (PPO+Equal) | NC (no cooperation) | Hover-SAC | CA (hover+equal) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 0.92 | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — |
| 10 | 0.82 | 0.5859 s / 232 W / 5.8 | 0.6217 s / 222.7 W / 5.99 | 0.652 s / 218.8 W / 6.178 | 4.804 s / 225.2 W / 35.67 | 1.16 s / 227.5 W / 9.849 | 1.274 s / 214.3 W / 10.56 |
| 11 | 0.75 | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — |
| 12 | 0.69 | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — |
| 13 | 0.63 | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — |
| 14 | 0.59 | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — |

## Sweep: load (demand/capacity < 0.95; cells: delay / compute+comm power / joint cost)

| load | demand/capacity | DH-TPCO | TFOO (PPO+CVX) | TOO (PPO+Equal) | NC (no cooperation) | Hover-SAC | CA (hover+equal) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.6 | 0.49 | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — |
| 0.7 | 0.58 | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — |
| 0.8 | 0.66 | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — |
| 0.9 | 0.74 | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — |
| 1 | 0.82 | 0.5859 s / 232 W / 5.8 | 0.6217 s / 222.7 W / 5.99 | 0.652 s / 218.8 W / 6.178 | 4.804 s / 225.2 W / 35.67 | 1.16 s / 227.5 W / 9.849 | 1.274 s / 214.3 W / 10.56 |
| 1.1 | 0.91 | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — |

## Sweep: u2u_mhz (demand/capacity < 0.95; cells: delay / compute+comm power / joint cost)

| u2u_mhz | demand/capacity | DH-TPCO | TFOO (PPO+CVX) | TOO (PPO+Equal) | NC (no cooperation) | Hover-SAC | CA (hover+equal) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5 | 0.82 | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — |
| 2 | 0.82 | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — |
| 3 | 0.82 | 0.5859 s / 232 W / 5.8 | 0.6217 s / 222.7 W / 5.99 | 0.652 s / 218.8 W / 6.178 | 4.804 s / 225.2 W / 35.67 | 1.16 s / 227.5 W / 9.849 | 1.274 s / 214.3 W / 10.56 |
| 4.5 | 0.82 | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — |
| 6 | 0.82 | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — | — s / — W / — |

## Controlled burst: heaviest region fully busy in [300, 400) s (delay by task arrival time; pooled over seeds and sweep scenarios)

| Method | before: weighted / high (s) | burst: weighted / high (s) | after: weighted / high (s) |
|---|---:|---:|---:|
| DH-TPCO | 0.5175 / 0.4038 | 2.623 / 0.5461 | 2.487 / 0.5723 |
| TFOO (PPO+CVX) | 0.5756 / 0.484 | 2.025 / 0.5568 | 1.765 / 0.5976 |
| TOO (PPO+Equal) | 0.5911 / 0.4832 | 2.723 / 0.5337 | 2.061 / 0.5857 |
| NC (no cooperation) | 2.975 / 0.4281 | 11.19 / 0.534 | 14.12 / 0.5777 |
| Hover-SAC | 0.6154 / 0.4944 | 2.371 / 0.7715 | 2.096 / 0.8258 |
| CA (hover+equal) | 0.7107 / 0.5494 | 4.971 / 0.7718 | 5.453 / 0.858 |
