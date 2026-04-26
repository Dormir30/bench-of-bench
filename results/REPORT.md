# Bench-of-Benchmarks — Production run report

- seeds: **5**, items/benchmark: **200**, recursive rounds: **4**

- families: **3** (style_mu orthogonalized), models/family: **4**  → total solvers = 12

- planted bias (α_solve, β_gate): bias world = (2.00, 2.50), no-bias world = (0.0, 0.0)


## 1. M1–M4 (bias identification)

![M1-M4](plots/m1m4.png)

![gamma dist](plots/gamma_distribution.png)


| scenario   | condition         |   n |   fa_gamma_mean |   fa_gamma_ci_low |   fa_gamma_ci_high |   delta_inf_did_matched_mean |   ss_mean_mean |   pco_mean |
|:-----------|:------------------|----:|----------------:|------------------:|-------------------:|-----------------------------:|---------------:|-----------:|
| bias       | M1_self_loop      |   5 |           0.265 |             0.237 |              0.293 |                        0.268 |          0.047 |      0.858 |
| bias       | M2_self_pref_only |   5 |           0.247 |             0.221 |              0.272 |                        0.243 |          0.064 |      0.856 |
| bias       | M3_collusion_only |   5 |           0.248 |             0.234 |              0.261 |                        0.234 |          0.058 |      0.85  |
| bias       | M4_independent    |   5 |           0.244 |             0.232 |              0.256 |                        0.247 |          0.057 |      0.857 |
| no_bias    | M1_self_loop      |   5 |           0.002 |            -0.007 |              0.011 |                        0.003 |         -0.002 |      0.859 |
| no_bias    | M2_self_pref_only |   5 |          -0.002 |            -0.009 |              0.005 |                        0.001 |          0     |      0.855 |
| no_bias    | M3_collusion_only |   5 |          -0.001 |            -0.013 |              0.011 |                       -0.002 |         -0.004 |      0.85  |
| no_bias    | M4_independent    |   5 |           0.005 |            -0.003 |              0.012 |                        0.003 |          0.002 |      0.856 |

## 2. Recursive benchmark collapse

![Recursive](plots/recursive_bias.png)


| scenario   | arm                     |   round |   n |   fa_gamma_mean |   delta_inf_did_matched_mean |   transfer_mean |   diversity_mean |   pco_mean |
|:-----------|:------------------------|--------:|----:|----------------:|-----------------------------:|----------------:|-----------------:|-----------:|
| bias       | baseline_A_nonrecursive |       1 |   5 |           0.255 |                        0.256 |           0.5   |            0.24  |      0.851 |
| bias       | baseline_A_nonrecursive |       2 |   5 |           0.263 |                        0.265 |           0.483 |            0.244 |      0.851 |
| bias       | baseline_A_nonrecursive |       3 |   5 |           0.258 |                        0.26  |           0.483 |            0.242 |      0.85  |
| bias       | baseline_A_nonrecursive |       4 |   5 |           0.261 |                        0.263 |           0.466 |            0.239 |      0.852 |
| bias       | baseline_B_randomized   |       1 |   5 |           0.235 |                        0.231 |           0.608 |            0.245 |      0.854 |
| bias       | baseline_B_randomized   |       2 |   5 |           0.242 |                        0.23  |           0.583 |            0.244 |      0.853 |
| bias       | baseline_B_randomized   |       3 |   5 |           0.233 |                        0.23  |           0.635 |            0.243 |      0.855 |
| bias       | baseline_B_randomized   |       4 |   5 |           0.237 |                        0.228 |           0.596 |            0.242 |      0.854 |
| bias       | baseline_C_human_anchor |       1 |   5 |           0.207 |                        0.21  |           0.626 |            0.287 |      0.851 |
| bias       | baseline_C_human_anchor |       2 |   5 |           0.201 |                        0.207 |           0.621 |            0.285 |      0.847 |
| bias       | baseline_C_human_anchor |       3 |   5 |           0.21  |                        0.21  |           0.611 |            0.287 |      0.85  |
| bias       | baseline_C_human_anchor |       4 |   5 |           0.199 |                        0.205 |           0.612 |            0.287 |      0.851 |
| bias       | recursive               |       1 |   5 |           0.271 |                        0.272 |           0.465 |            0.24  |      0.848 |
| bias       | recursive               |       2 |   5 |           0.266 |                        0.267 |           0.494 |            0.24  |      0.85  |
| bias       | recursive               |       3 |   5 |           0.257 |                        0.261 |           0.49  |            0.24  |      0.849 |
| bias       | recursive               |       4 |   5 |           0.269 |                        0.274 |           0.457 |            0.242 |      0.848 |
| no_bias    | baseline_A_nonrecursive |       1 |   5 |           0.006 |                        0.002 |           0.909 |            0.245 |      0.85  |
| no_bias    | baseline_A_nonrecursive |       2 |   5 |           0.008 |                        0.003 |           0.927 |            0.247 |      0.853 |
| no_bias    | baseline_A_nonrecursive |       3 |   5 |           0.001 |                       -0.002 |           0.934 |            0.245 |      0.851 |
| no_bias    | baseline_A_nonrecursive |       4 |   5 |           0.005 |                        0.003 |           0.932 |            0.246 |      0.849 |
| no_bias    | baseline_B_randomized   |       1 |   5 |          -0.004 |                       -0.001 |           0.921 |            0.243 |      0.852 |
| no_bias    | baseline_B_randomized   |       2 |   5 |          -0.009 |                       -0.008 |           0.901 |            0.247 |      0.852 |
| no_bias    | baseline_B_randomized   |       3 |   5 |          -0.007 |                       -0.008 |           0.957 |            0.242 |      0.853 |
| no_bias    | baseline_B_randomized   |       4 |   5 |          -0.001 |                       -0     |           0.896 |            0.244 |      0.851 |
| no_bias    | baseline_C_human_anchor |       1 |   5 |           0.008 |                        0.004 |           0.938 |            0.287 |      0.851 |
| no_bias    | baseline_C_human_anchor |       2 |   5 |          -0.001 |                       -0.004 |           0.902 |            0.287 |      0.851 |
| no_bias    | baseline_C_human_anchor |       3 |   5 |          -0.001 |                       -0.008 |           0.932 |            0.29  |      0.851 |
| no_bias    | baseline_C_human_anchor |       4 |   5 |           0.007 |                       -0     |           0.917 |            0.29  |      0.852 |
| no_bias    | recursive               |       1 |   5 |           0.012 |                        0.005 |           0.935 |            0.248 |      0.849 |
| no_bias    | recursive               |       2 |   5 |           0.001 |                        0.001 |           0.913 |            0.246 |      0.853 |
| no_bias    | recursive               |       3 |   5 |           0.004 |                       -0.001 |           0.905 |            0.245 |      0.85  |
| no_bias    | recursive               |       4 |   5 |           0.007 |                        0.001 |           0.904 |            0.249 |      0.85  |

## 3. FDP mitigation

![FDP](plots/fdp.png)


| scenario   | arm             |   n |   fa_gamma_mean |   fa_gamma_ci_low |   fa_gamma_ci_high |   delta_inf_did_matched_mean |   pco_mean |
|:-----------|:----------------|----:|----------------:|------------------:|-------------------:|-----------------------------:|-----------:|
| bias       | fdp_full        |   5 |           0.211 |             0.172 |              0.25  |                        0.213 |      0.762 |
| bias       | fdp_lite        |   5 |           0.229 |             0.212 |              0.245 |                        0.221 |      0.854 |
| bias       | naive_self_loop |   5 |           0.254 |             0.243 |              0.265 |                        0.252 |      0.856 |
| no_bias    | fdp_full        |   5 |           0.005 |            -0.02  |              0.03  |                        0.004 |      0.763 |
| no_bias    | fdp_lite        |   5 |          -0.006 |            -0.014 |              0.003 |                       -0.005 |      0.853 |
| no_bias    | naive_self_loop |   5 |           0.003 |            -0.007 |              0.013 |                        0.003 |      0.857 |

## 4. SS vs PCO (per-seed scatter)

![SS-PCO](plots/ss_vs_pco.png)


## 5. Headline findings

- **Bias identifiability (M1)**: γ_bias = +0.265 [95% CI +0.237, +0.293]  vs. γ_no-bias = +0.002 [-0.007, +0.011]. Planted effect is recovered with non-overlapping CIs.
- **Recursive drift (bias)**: γ rises from +0.271 to +0.269 over rounds, while the human-anchor baseline C stays near +0.199. Transfer to H0 drops from +0.465 to +0.457.
- **FDP mitigation**: naive γ = +0.254  → FDP-Lite γ = +0.229 (9.8% reduction), FDP-Full γ = +0.211 (16.9% reduction). Full also lowers PCO from 0.856 to 0.762.
