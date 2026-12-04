# Commitment policy vs. baselines

Paired by delay profile, reversal cost, and seed (500 seeds per cell). Reward difference is commitment_full minus the comparator; the interval is a 95% paired bootstrap (2000 resamples, seed 20261130).

Inputs:

- `ablation`: 9000 rows, policies commitment_full, commitment_no_term, sha256 `eaf972dea4823933`
- `baseline`: 13500 rows, policies info_age_3, never_query, periodic_3, sha256 `2e776d735487fa5a`
- `planner`: 4500 rows, policies belief_planner, sha256 `cd3e260ff1e89ed8`
- `extra_1`: 9000 rows, policies commitment_v2_full, commitment_v2_no_term, sha256 `adb382f321158bb9`
- `extra_2`: 9000 rows, policies commitment_v2_full_no_fallback, commitment_v2_no_term_no_fallback, sha256 `0d43431f64be6606`
- `extra_3`: 9000 rows, policies qmdp, voi_myopic, sha256 `465f4cdeb68454e0`
- `extra_4`: 13500 rows, policies pomcp_to_ed_100, pomcp_to_ed_1000, pomcp_to_ed_10000, sha256 `fa698fa6ed140d14`
- `extra_5`: 9000 rows, policies sarsop_10s, sarsop_60s, sha256 `0918c98fe4b3f4b7`

Decision timings are not compared: the inputs were not all measured on the same machine.

## Paired reward differences

| Delay | c_rev | Comparator | Full | Comparator | Diff | 95% CI |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| immediate | 0 | never_query | 29.27 | 1.02 | +28.25 | [+22.60, +33.84] |
| immediate | 0 | periodic_3 | 29.27 | 28.04 | +1.22 | [-3.05, +5.50] |
| immediate | 0 | info_age_3 | 29.27 | 29.27 | +0.00 | [+0.00, +0.00] |
| immediate | 0 | commitment_no_term | 29.27 | 29.27 | +0.00 | [+0.00, +0.00] |
| immediate | 0 | belief_planner | 29.27 | 41.26 | -11.99 | [-18.47, -5.69] |
| immediate | 0 | commitment_v2_full | 29.27 | 29.27 | +0.00 | [+0.00, +0.00] |
| immediate | 0 | commitment_v2_no_term | 29.27 | 29.27 | +0.00 | [+0.00, +0.00] |
| immediate | 0 | commitment_v2_full_no_fallback | 29.27 | 30.07 | -0.80 | [-6.11, +4.39] |
| immediate | 0 | commitment_v2_no_term_no_fallback | 29.27 | 30.07 | -0.80 | [-6.11, +4.39] |
| immediate | 0 | qmdp | 29.27 | -21.46 | +50.73 | [+44.69, +56.52] |
| immediate | 0 | voi_myopic | 29.27 | 18.57 | +10.70 | [+4.02, +17.13] |
| immediate | 0 | pomcp_to_ed_100 | 29.27 | 10.23 | +19.04 | [+12.37, +25.59] |
| immediate | 0 | pomcp_to_ed_1000 | 29.27 | 11.50 | +17.77 | [+11.61, +24.15] |
| immediate | 0 | pomcp_to_ed_10000 | 29.27 | 34.72 | -5.45 | [-12.42, +1.22] |
| immediate | 0 | sarsop_10s | 29.27 | 41.26 | -11.99 | [-18.47, -5.69] |
| immediate | 0 | sarsop_60s | 29.27 | 41.26 | -11.99 | [-18.47, -5.69] |
| immediate | 10 | never_query | 35.49 | 1.02 | +34.47 | [+27.23, +41.53] |
| immediate | 10 | periodic_3 | 35.49 | 26.60 | +8.88 | [+5.79, +12.23] |
| immediate | 10 | info_age_3 | 35.49 | 17.69 | +17.80 | [+12.50, +23.25] |
| immediate | 10 | commitment_no_term | 35.49 | 17.69 | +17.80 | [+12.50, +23.25] |
| immediate | 10 | belief_planner | 35.49 | 40.58 | -5.09 | [-10.17, -0.10] |
| immediate | 10 | commitment_v2_full | 35.49 | 35.49 | +0.00 | [+0.00, +0.00] |
| immediate | 10 | commitment_v2_no_term | 35.49 | 17.69 | +17.80 | [+12.50, +23.25] |
| immediate | 10 | commitment_v2_full_no_fallback | 35.49 | 30.07 | +5.42 | [+1.28, +9.51] |
| immediate | 10 | commitment_v2_no_term_no_fallback | 35.49 | 30.07 | +5.42 | [+1.28, +9.51] |
| immediate | 10 | qmdp | 35.49 | -21.46 | +56.95 | [+51.28, +62.25] |
| immediate | 10 | voi_myopic | 35.49 | 18.57 | +16.92 | [+11.53, +22.25] |
| immediate | 10 | pomcp_to_ed_100 | 35.49 | 10.81 | +24.68 | [+18.83, +30.51] |
| immediate | 10 | pomcp_to_ed_1000 | 35.49 | 11.19 | +24.30 | [+18.53, +30.10] |
| immediate | 10 | pomcp_to_ed_10000 | 35.49 | 35.46 | +0.03 | [-5.77, +5.66] |
| immediate | 10 | sarsop_10s | 35.49 | 40.58 | -5.09 | [-10.17, -0.10] |
| immediate | 10 | sarsop_60s | 35.49 | 40.58 | -5.09 | [-10.17, -0.10] |
| immediate | 20 | never_query | 33.87 | 1.02 | +32.85 | [+25.54, +39.81] |
| immediate | 20 | periodic_3 | 33.87 | 25.16 | +8.70 | [+5.51, +12.18] |
| immediate | 20 | info_age_3 | 33.87 | 13.65 | +20.22 | [+14.82, +25.84] |
| immediate | 20 | commitment_no_term | 33.87 | 13.65 | +20.22 | [+14.82, +25.84] |
| immediate | 20 | belief_planner | 33.87 | 40.58 | -6.71 | [-11.85, -1.61] |
| immediate | 20 | commitment_v2_full | 33.87 | 33.87 | +0.00 | [+0.00, +0.00] |
| immediate | 20 | commitment_v2_no_term | 33.87 | 13.65 | +20.22 | [+14.82, +25.84] |
| immediate | 20 | commitment_v2_full_no_fallback | 33.87 | 30.07 | +3.80 | [-0.45, +8.00] |
| immediate | 20 | commitment_v2_no_term_no_fallback | 33.87 | 30.07 | +3.80 | [-0.45, +8.00] |
| immediate | 20 | qmdp | 33.87 | -21.46 | +55.33 | [+49.59, +60.78] |
| immediate | 20 | voi_myopic | 33.87 | 18.57 | +15.30 | [+9.79, +20.69] |
| immediate | 20 | pomcp_to_ed_100 | 33.87 | 12.23 | +21.63 | [+15.24, +27.59] |
| immediate | 20 | pomcp_to_ed_1000 | 33.87 | 13.54 | +20.33 | [+14.46, +26.39] |
| immediate | 20 | pomcp_to_ed_10000 | 33.87 | 35.04 | -1.17 | [-6.86, +4.58] |
| immediate | 20 | sarsop_10s | 33.87 | 40.58 | -6.71 | [-11.85, -1.61] |
| immediate | 20 | sarsop_60s | 33.87 | 40.58 | -6.71 | [-11.85, -1.61] |
| default | 0 | never_query | 18.30 | 1.02 | +17.28 | [+12.24, +22.49] |
| default | 0 | periodic_3 | 18.30 | 16.43 | +1.88 | [-2.22, +5.94] |
| default | 0 | info_age_3 | 18.30 | 18.30 | +0.00 | [+0.00, +0.00] |
| default | 0 | commitment_no_term | 18.30 | 18.30 | +0.00 | [+0.00, +0.00] |
| default | 0 | belief_planner | 18.30 | 31.01 | -12.71 | [-19.21, -6.14] |
| default | 0 | commitment_v2_full | 18.30 | 20.85 | -2.55 | [-7.82, +2.67] |
| default | 0 | commitment_v2_no_term | 18.30 | 20.85 | -2.55 | [-7.82, +2.67] |
| default | 0 | commitment_v2_full_no_fallback | 18.30 | 22.59 | -4.29 | [-9.47, +0.90] |
| default | 0 | commitment_v2_no_term_no_fallback | 18.30 | 22.59 | -4.29 | [-9.47, +0.90] |
| default | 0 | qmdp | 18.30 | -21.46 | +39.76 | [+33.81, +45.66] |
| default | 0 | voi_myopic | 18.30 | 24.38 | -6.08 | [-12.63, +0.53] |
| default | 0 | pomcp_to_ed_100 | 18.30 | 4.98 | +13.32 | [+6.23, +20.42] |
| default | 0 | pomcp_to_ed_1000 | 18.30 | 6.95 | +11.35 | [+3.94, +19.04] |
| default | 0 | pomcp_to_ed_10000 | 18.30 | 22.08 | -3.77 | [-11.19, +4.08] |
| default | 0 | sarsop_10s | 18.30 | 31.70 | -13.40 | [-20.00, -7.12] |
| default | 0 | sarsop_60s | 18.30 | 31.01 | -12.71 | [-19.21, -6.14] |
| default | 10 | never_query | 12.59 | 1.02 | +11.57 | [+6.90, +16.45] |
| default | 10 | periodic_3 | 12.59 | 10.76 | +1.83 | [-2.65, +5.89] |
| default | 10 | info_age_3 | 12.59 | 12.59 | +0.00 | [+0.00, +0.00] |
| default | 10 | commitment_no_term | 12.59 | 12.59 | +0.00 | [+0.00, +0.00] |
| default | 10 | belief_planner | 12.59 | 31.10 | -18.51 | [-24.86, -11.97] |
| default | 10 | commitment_v2_full | 12.59 | 18.58 | -5.99 | [-11.39, -0.67] |
| default | 10 | commitment_v2_no_term | 12.59 | 18.58 | -5.99 | [-11.39, -0.67] |
| default | 10 | commitment_v2_full_no_fallback | 12.59 | 20.69 | -8.10 | [-13.44, -2.89] |
| default | 10 | commitment_v2_no_term_no_fallback | 12.59 | 20.69 | -8.10 | [-13.44, -2.89] |
| default | 10 | qmdp | 12.59 | -21.46 | +34.05 | [+28.08, +40.05] |
| default | 10 | voi_myopic | 12.59 | 22.62 | -10.03 | [-16.77, -3.12] |
| default | 10 | pomcp_to_ed_100 | 12.59 | 2.87 | +9.72 | [+1.96, +17.37] |
| default | 10 | pomcp_to_ed_1000 | 12.59 | 4.94 | +7.65 | [+0.02, +15.25] |
| default | 10 | pomcp_to_ed_10000 | 12.59 | 23.84 | -11.25 | [-19.08, -3.59] |
| default | 10 | sarsop_10s | 12.59 | 30.93 | -18.34 | [-25.70, -10.73] |
| default | 10 | sarsop_60s | 12.59 | 30.62 | -18.03 | [-24.48, -11.41] |
| default | 20 | never_query | 16.83 | 1.02 | +15.81 | [+9.31, +21.95] |
| default | 20 | periodic_3 | 16.83 | 7.74 | +9.09 | [+5.48, +12.67] |
| default | 20 | info_age_3 | 16.83 | 9.33 | +7.50 | [+2.43, +12.66] |
| default | 20 | commitment_no_term | 16.83 | 9.33 | +7.50 | [+2.43, +12.66] |
| default | 20 | belief_planner | 16.83 | 30.35 | -13.53 | [-20.08, -6.39] |
| default | 20 | commitment_v2_full | 16.83 | 17.24 | -0.41 | [-4.60, +3.68] |
| default | 20 | commitment_v2_no_term | 16.83 | 17.24 | -0.41 | [-4.60, +3.68] |
| default | 20 | commitment_v2_full_no_fallback | 16.83 | 20.15 | -3.33 | [-7.25, +0.73] |
| default | 20 | commitment_v2_no_term_no_fallback | 16.83 | 20.15 | -3.33 | [-7.25, +0.73] |
| default | 20 | qmdp | 16.83 | -21.46 | +38.29 | [+32.28, +44.27] |
| default | 20 | voi_myopic | 16.83 | 22.49 | -5.66 | [-11.80, +0.43] |
| default | 20 | pomcp_to_ed_100 | 16.83 | 7.09 | +9.74 | [+2.54, +16.90] |
| default | 20 | pomcp_to_ed_1000 | 16.83 | 10.53 | +6.30 | [-0.71, +13.78] |
| default | 20 | pomcp_to_ed_10000 | 16.83 | 23.06 | -6.24 | [-13.47, +0.87] |
| default | 20 | sarsop_10s | 16.83 | 30.36 | -13.53 | [-20.08, -6.39] |
| default | 20 | sarsop_60s | 16.83 | 30.35 | -13.53 | [-20.08, -6.39] |
| fixed_3 | 0 | never_query | -5.60 | 1.02 | -6.62 | [-9.14, -4.34] |
| fixed_3 | 0 | periodic_3 | -5.60 | 2.24 | -7.84 | [-12.81, -2.85] |
| fixed_3 | 0 | info_age_3 | -5.60 | -5.60 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 0 | commitment_no_term | -5.60 | -5.60 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 0 | belief_planner | -5.60 | 16.41 | -22.01 | [-26.16, -18.06] |
| fixed_3 | 0 | commitment_v2_full | -5.60 | -5.60 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 0 | commitment_v2_no_term | -5.60 | -5.60 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 0 | commitment_v2_full_no_fallback | -5.60 | 1.02 | -6.62 | [-9.14, -4.34] |
| fixed_3 | 0 | commitment_v2_no_term_no_fallback | -5.60 | 1.02 | -6.62 | [-9.14, -4.34] |
| fixed_3 | 0 | qmdp | -5.60 | -21.46 | +15.86 | [+9.50, +22.10] |
| fixed_3 | 0 | voi_myopic | -5.60 | 14.71 | -20.31 | [-28.71, -12.16] |
| fixed_3 | 0 | pomcp_to_ed_100 | -5.60 | -8.26 | +2.66 | [-5.66, +11.74] |
| fixed_3 | 0 | pomcp_to_ed_1000 | -5.60 | -3.23 | -2.37 | [-11.13, +6.41] |
| fixed_3 | 0 | pomcp_to_ed_10000 | -5.60 | 2.25 | -7.85 | [-17.50, +2.66] |
| fixed_3 | 0 | sarsop_10s | -5.60 | 15.99 | -21.59 | [-25.74, -17.65] |
| fixed_3 | 0 | sarsop_60s | -5.60 | 16.41 | -22.01 | [-26.16, -18.06] |
| fixed_3 | 10 | never_query | -5.60 | 1.02 | -6.62 | [-9.14, -4.34] |
| fixed_3 | 10 | periodic_3 | -5.60 | -0.86 | -4.74 | [-9.74, +0.24] |
| fixed_3 | 10 | info_age_3 | -5.60 | -5.60 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 10 | commitment_no_term | -5.60 | -5.60 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 10 | belief_planner | -5.60 | 17.17 | -22.77 | [-31.22, -14.56] |
| fixed_3 | 10 | commitment_v2_full | -5.60 | -5.60 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 10 | commitment_v2_no_term | -5.60 | -5.60 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 10 | commitment_v2_full_no_fallback | -5.60 | 1.02 | -6.62 | [-9.14, -4.34] |
| fixed_3 | 10 | commitment_v2_no_term_no_fallback | -5.60 | 1.02 | -6.62 | [-9.14, -4.34] |
| fixed_3 | 10 | qmdp | -5.60 | -21.46 | +15.86 | [+9.50, +22.10] |
| fixed_3 | 10 | voi_myopic | -5.60 | 14.71 | -20.31 | [-28.71, -12.16] |
| fixed_3 | 10 | pomcp_to_ed_100 | -5.60 | 0.60 | -6.20 | [-15.08, +3.03] |
| fixed_3 | 10 | pomcp_to_ed_1000 | -5.60 | -2.15 | -3.45 | [-12.82, +5.69] |
| fixed_3 | 10 | pomcp_to_ed_10000 | -5.60 | 1.92 | -7.52 | [-17.41, +2.62] |
| fixed_3 | 10 | sarsop_10s | -5.60 | 17.17 | -22.77 | [-31.22, -14.56] |
| fixed_3 | 10 | sarsop_60s | -5.60 | 17.17 | -22.77 | [-31.22, -14.56] |
| fixed_3 | 20 | never_query | -5.60 | 1.02 | -6.62 | [-9.14, -4.34] |
| fixed_3 | 20 | periodic_3 | -5.60 | -3.96 | -1.64 | [-6.70, +3.53] |
| fixed_3 | 20 | info_age_3 | -5.60 | -5.60 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 20 | commitment_no_term | -5.60 | -5.60 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 20 | belief_planner | -5.60 | 17.17 | -22.77 | [-31.22, -14.56] |
| fixed_3 | 20 | commitment_v2_full | -5.60 | -5.60 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 20 | commitment_v2_no_term | -5.60 | -5.60 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 20 | commitment_v2_full_no_fallback | -5.60 | 1.02 | -6.62 | [-9.14, -4.34] |
| fixed_3 | 20 | commitment_v2_no_term_no_fallback | -5.60 | 1.02 | -6.62 | [-9.14, -4.34] |
| fixed_3 | 20 | qmdp | -5.60 | -21.46 | +15.86 | [+9.50, +22.10] |
| fixed_3 | 20 | voi_myopic | -5.60 | 14.71 | -20.31 | [-28.71, -12.16] |
| fixed_3 | 20 | pomcp_to_ed_100 | -5.60 | -2.42 | -3.18 | [-12.24, +6.03] |
| fixed_3 | 20 | pomcp_to_ed_1000 | -5.60 | -1.46 | -4.14 | [-12.69, +4.74] |
| fixed_3 | 20 | pomcp_to_ed_10000 | -5.60 | 1.96 | -7.56 | [-17.20, +2.92] |
| fixed_3 | 20 | sarsop_10s | -5.60 | 17.17 | -22.77 | [-31.22, -14.56] |
| fixed_3 | 20 | sarsop_60s | -5.60 | 17.17 | -22.77 | [-31.22, -14.56] |

## Per-policy means

| Delay | c_rev | Policy | Reward | Correct | Incorrect | Queries | Reversals |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| immediate | 0 | commitment_full | 29.27 | 0.468 | 0.260 | 1.00 | 0.572 |
| immediate | 0 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| immediate | 0 | periodic_3 | 28.04 | 0.454 | 0.112 | 2.59 | 0.144 |
| immediate | 0 | info_age_3 | 29.27 | 0.468 | 0.260 | 1.00 | 0.572 |
| immediate | 0 | commitment_no_term | 29.27 | 0.468 | 0.260 | 1.00 | 0.572 |
| immediate | 0 | belief_planner | 41.26 | 0.548 | 0.068 | 2.83 | 0.060 |
| immediate | 0 | commitment_v2_full | 29.27 | 0.468 | 0.260 | 1.00 | 0.572 |
| immediate | 0 | commitment_v2_no_term | 29.27 | 0.468 | 0.260 | 1.00 | 0.572 |
| immediate | 0 | commitment_v2_full_no_fallback | 30.07 | 0.482 | 0.282 | 2.22 | 0.000 |
| immediate | 0 | commitment_v2_no_term_no_fallback | 30.07 | 0.482 | 0.282 | 2.22 | 0.000 |
| immediate | 0 | qmdp | -21.46 | 0.166 | 0.834 | 0.00 | 0.000 |
| immediate | 0 | voi_myopic | 18.57 | 0.410 | 0.282 | 6.01 | 0.000 |
| immediate | 0 | pomcp_to_ed_100 | 10.23 | 0.354 | 0.484 | 1.90 | 0.116 |
| immediate | 0 | pomcp_to_ed_1000 | 11.50 | 0.336 | 0.342 | 2.01 | 0.076 |
| immediate | 0 | pomcp_to_ed_10000 | 34.72 | 0.510 | 0.144 | 3.15 | 0.000 |
| immediate | 0 | sarsop_10s | 41.26 | 0.548 | 0.068 | 2.83 | 0.060 |
| immediate | 0 | sarsop_60s | 41.26 | 0.548 | 0.068 | 2.83 | 0.060 |
| immediate | 10 | commitment_full | 35.49 | 0.518 | 0.162 | 1.75 | 0.162 |
| immediate | 10 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| immediate | 10 | periodic_3 | 26.60 | 0.454 | 0.112 | 2.59 | 0.144 |
| immediate | 10 | info_age_3 | 17.69 | 0.402 | 0.194 | 1.43 | 0.404 |
| immediate | 10 | commitment_no_term | 17.69 | 0.402 | 0.194 | 1.43 | 0.404 |
| immediate | 10 | belief_planner | 40.58 | 0.548 | 0.094 | 3.19 | 0.000 |
| immediate | 10 | commitment_v2_full | 35.49 | 0.518 | 0.162 | 1.75 | 0.162 |
| immediate | 10 | commitment_v2_no_term | 17.69 | 0.402 | 0.194 | 1.43 | 0.404 |
| immediate | 10 | commitment_v2_full_no_fallback | 30.07 | 0.482 | 0.282 | 2.22 | 0.000 |
| immediate | 10 | commitment_v2_no_term_no_fallback | 30.07 | 0.482 | 0.282 | 2.22 | 0.000 |
| immediate | 10 | qmdp | -21.46 | 0.166 | 0.834 | 0.00 | 0.000 |
| immediate | 10 | voi_myopic | 18.57 | 0.410 | 0.282 | 6.01 | 0.000 |
| immediate | 10 | pomcp_to_ed_100 | 10.81 | 0.356 | 0.436 | 1.89 | 0.012 |
| immediate | 10 | pomcp_to_ed_1000 | 11.19 | 0.338 | 0.334 | 2.07 | 0.014 |
| immediate | 10 | pomcp_to_ed_10000 | 35.46 | 0.512 | 0.124 | 3.21 | 0.000 |
| immediate | 10 | sarsop_10s | 40.58 | 0.548 | 0.094 | 3.19 | 0.000 |
| immediate | 10 | sarsop_60s | 40.58 | 0.548 | 0.094 | 3.19 | 0.000 |
| immediate | 20 | commitment_full | 33.87 | 0.518 | 0.162 | 1.75 | 0.162 |
| immediate | 20 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| immediate | 20 | periodic_3 | 25.16 | 0.454 | 0.112 | 2.59 | 0.144 |
| immediate | 20 | info_age_3 | 13.65 | 0.402 | 0.194 | 1.43 | 0.404 |
| immediate | 20 | commitment_no_term | 13.65 | 0.402 | 0.194 | 1.43 | 0.404 |
| immediate | 20 | belief_planner | 40.58 | 0.548 | 0.094 | 3.19 | 0.000 |
| immediate | 20 | commitment_v2_full | 33.87 | 0.518 | 0.162 | 1.75 | 0.162 |
| immediate | 20 | commitment_v2_no_term | 13.65 | 0.402 | 0.194 | 1.43 | 0.404 |
| immediate | 20 | commitment_v2_full_no_fallback | 30.07 | 0.482 | 0.282 | 2.22 | 0.000 |
| immediate | 20 | commitment_v2_no_term_no_fallback | 30.07 | 0.482 | 0.282 | 2.22 | 0.000 |
| immediate | 20 | qmdp | -21.46 | 0.166 | 0.834 | 0.00 | 0.000 |
| immediate | 20 | voi_myopic | 18.57 | 0.410 | 0.282 | 6.01 | 0.000 |
| immediate | 20 | pomcp_to_ed_100 | 12.23 | 0.362 | 0.436 | 1.82 | 0.004 |
| immediate | 20 | pomcp_to_ed_1000 | 13.54 | 0.352 | 0.342 | 2.08 | 0.000 |
| immediate | 20 | pomcp_to_ed_10000 | 35.04 | 0.510 | 0.122 | 3.25 | 0.000 |
| immediate | 20 | sarsop_10s | 40.58 | 0.548 | 0.094 | 3.19 | 0.000 |
| immediate | 20 | sarsop_60s | 40.58 | 0.548 | 0.094 | 3.19 | 0.000 |
| default | 0 | commitment_full | 18.30 | 0.402 | 0.316 | 1.37 | 0.400 |
| default | 0 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| default | 0 | periodic_3 | 16.43 | 0.390 | 0.240 | 2.80 | 0.344 |
| default | 0 | info_age_3 | 18.30 | 0.402 | 0.316 | 1.37 | 0.400 |
| default | 0 | commitment_no_term | 18.30 | 0.402 | 0.316 | 1.37 | 0.400 |
| default | 0 | belief_planner | 31.01 | 0.476 | 0.196 | 2.08 | 0.128 |
| default | 0 | commitment_v2_full | 20.85 | 0.420 | 0.316 | 2.36 | 0.176 |
| default | 0 | commitment_v2_no_term | 20.85 | 0.420 | 0.316 | 2.36 | 0.176 |
| default | 0 | commitment_v2_full_no_fallback | 22.59 | 0.436 | 0.364 | 1.92 | 0.132 |
| default | 0 | commitment_v2_no_term_no_fallback | 22.59 | 0.436 | 0.364 | 1.92 | 0.132 |
| default | 0 | qmdp | -21.46 | 0.166 | 0.834 | 0.00 | 0.000 |
| default | 0 | voi_myopic | 24.38 | 0.438 | 0.246 | 3.41 | 0.214 |
| default | 0 | pomcp_to_ed_100 | 4.98 | 0.326 | 0.534 | 1.83 | 0.104 |
| default | 0 | pomcp_to_ed_1000 | 6.95 | 0.322 | 0.430 | 1.72 | 0.082 |
| default | 0 | pomcp_to_ed_10000 | 22.08 | 0.422 | 0.284 | 1.88 | 0.000 |
| default | 0 | sarsop_10s | 31.70 | 0.480 | 0.192 | 2.05 | 0.136 |
| default | 0 | sarsop_60s | 31.01 | 0.476 | 0.196 | 2.08 | 0.128 |
| default | 10 | commitment_full | 12.59 | 0.386 | 0.288 | 1.54 | 0.326 |
| default | 10 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| default | 10 | periodic_3 | 10.76 | 0.376 | 0.234 | 2.95 | 0.302 |
| default | 10 | info_age_3 | 12.59 | 0.386 | 0.288 | 1.54 | 0.326 |
| default | 10 | commitment_no_term | 12.59 | 0.386 | 0.288 | 1.54 | 0.326 |
| default | 10 | belief_planner | 31.10 | 0.482 | 0.186 | 2.09 | 0.080 |
| default | 10 | commitment_v2_full | 18.58 | 0.418 | 0.300 | 2.43 | 0.134 |
| default | 10 | commitment_v2_no_term | 18.58 | 0.418 | 0.300 | 2.43 | 0.134 |
| default | 10 | commitment_v2_full_no_fallback | 20.69 | 0.426 | 0.374 | 1.92 | 0.054 |
| default | 10 | commitment_v2_no_term_no_fallback | 20.69 | 0.426 | 0.374 | 1.92 | 0.054 |
| default | 10 | qmdp | -21.46 | 0.166 | 0.834 | 0.00 | 0.000 |
| default | 10 | voi_myopic | 22.62 | 0.438 | 0.254 | 3.39 | 0.164 |
| default | 10 | pomcp_to_ed_100 | 2.87 | 0.308 | 0.526 | 1.74 | 0.014 |
| default | 10 | pomcp_to_ed_1000 | 4.94 | 0.312 | 0.472 | 1.62 | 0.012 |
| default | 10 | pomcp_to_ed_10000 | 23.84 | 0.438 | 0.266 | 1.92 | 0.000 |
| default | 10 | sarsop_10s | 30.93 | 0.478 | 0.168 | 2.52 | 0.024 |
| default | 10 | sarsop_60s | 30.62 | 0.478 | 0.190 | 2.09 | 0.080 |
| default | 20 | commitment_full | 16.83 | 0.408 | 0.360 | 1.79 | 0.118 |
| default | 20 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| default | 20 | periodic_3 | 7.74 | 0.376 | 0.234 | 2.95 | 0.302 |
| default | 20 | info_age_3 | 9.33 | 0.386 | 0.288 | 1.54 | 0.326 |
| default | 20 | commitment_no_term | 9.33 | 0.386 | 0.288 | 1.54 | 0.326 |
| default | 20 | belief_planner | 30.35 | 0.474 | 0.184 | 2.53 | 0.000 |
| default | 20 | commitment_v2_full | 17.24 | 0.418 | 0.300 | 2.43 | 0.134 |
| default | 20 | commitment_v2_no_term | 17.24 | 0.418 | 0.300 | 2.43 | 0.134 |
| default | 20 | commitment_v2_full_no_fallback | 20.15 | 0.426 | 0.374 | 1.92 | 0.054 |
| default | 20 | commitment_v2_no_term_no_fallback | 20.15 | 0.426 | 0.374 | 1.92 | 0.054 |
| default | 20 | qmdp | -21.46 | 0.166 | 0.834 | 0.00 | 0.000 |
| default | 20 | voi_myopic | 22.49 | 0.434 | 0.328 | 3.36 | 0.000 |
| default | 20 | pomcp_to_ed_100 | 7.09 | 0.334 | 0.500 | 1.77 | 0.004 |
| default | 20 | pomcp_to_ed_1000 | 10.53 | 0.344 | 0.422 | 1.65 | 0.004 |
| default | 20 | pomcp_to_ed_10000 | 23.06 | 0.434 | 0.286 | 1.95 | 0.000 |
| default | 20 | sarsop_10s | 30.36 | 0.474 | 0.184 | 2.53 | 0.000 |
| default | 20 | sarsop_60s | 30.35 | 0.474 | 0.184 | 2.53 | 0.000 |
| fixed_3 | 0 | commitment_full | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 0 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 0 | periodic_3 | 2.24 | 0.324 | 0.366 | 2.69 | 0.310 |
| fixed_3 | 0 | info_age_3 | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 0 | commitment_no_term | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 0 | belief_planner | 16.41 | 0.390 | 0.398 | 1.00 | 0.212 |
| fixed_3 | 0 | commitment_v2_full | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 0 | commitment_v2_no_term | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 0 | commitment_v2_full_no_fallback | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 0 | commitment_v2_no_term_no_fallback | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 0 | qmdp | -21.46 | 0.166 | 0.834 | 0.00 | 0.000 |
| fixed_3 | 0 | voi_myopic | 14.71 | 0.360 | 0.264 | 2.51 | 0.000 |
| fixed_3 | 0 | pomcp_to_ed_100 | -8.26 | 0.250 | 0.716 | 1.00 | 0.122 |
| fixed_3 | 0 | pomcp_to_ed_1000 | -3.23 | 0.264 | 0.598 | 1.31 | 0.100 |
| fixed_3 | 0 | pomcp_to_ed_10000 | 2.25 | 0.322 | 0.632 | 1.10 | 0.000 |
| fixed_3 | 0 | sarsop_10s | 15.99 | 0.390 | 0.398 | 1.21 | 0.212 |
| fixed_3 | 0 | sarsop_60s | 16.41 | 0.390 | 0.398 | 1.00 | 0.212 |
| fixed_3 | 10 | commitment_full | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 10 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 10 | periodic_3 | -0.86 | 0.324 | 0.366 | 2.69 | 0.310 |
| fixed_3 | 10 | info_age_3 | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 10 | commitment_no_term | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 10 | belief_planner | 17.17 | 0.376 | 0.240 | 2.26 | 0.000 |
| fixed_3 | 10 | commitment_v2_full | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 10 | commitment_v2_no_term | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 10 | commitment_v2_full_no_fallback | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 10 | commitment_v2_no_term_no_fallback | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 10 | qmdp | -21.46 | 0.166 | 0.834 | 0.00 | 0.000 |
| fixed_3 | 10 | voi_myopic | 14.71 | 0.360 | 0.264 | 2.51 | 0.000 |
| fixed_3 | 10 | pomcp_to_ed_100 | 0.60 | 0.306 | 0.650 | 0.92 | 0.018 |
| fixed_3 | 10 | pomcp_to_ed_1000 | -2.15 | 0.272 | 0.580 | 1.30 | 0.004 |
| fixed_3 | 10 | pomcp_to_ed_10000 | 1.92 | 0.320 | 0.654 | 1.14 | 0.000 |
| fixed_3 | 10 | sarsop_10s | 17.17 | 0.376 | 0.240 | 2.26 | 0.000 |
| fixed_3 | 10 | sarsop_60s | 17.17 | 0.376 | 0.240 | 2.26 | 0.000 |
| fixed_3 | 20 | commitment_full | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 20 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 20 | periodic_3 | -3.96 | 0.324 | 0.366 | 2.69 | 0.310 |
| fixed_3 | 20 | info_age_3 | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 20 | commitment_no_term | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 20 | belief_planner | 17.17 | 0.376 | 0.240 | 2.26 | 0.000 |
| fixed_3 | 20 | commitment_v2_full | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 20 | commitment_v2_no_term | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 20 | commitment_v2_full_no_fallback | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 20 | commitment_v2_no_term_no_fallback | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 20 | qmdp | -21.46 | 0.166 | 0.834 | 0.00 | 0.000 |
| fixed_3 | 20 | voi_myopic | 14.71 | 0.360 | 0.264 | 2.51 | 0.000 |
| fixed_3 | 20 | pomcp_to_ed_100 | -2.42 | 0.288 | 0.664 | 0.93 | 0.000 |
| fixed_3 | 20 | pomcp_to_ed_1000 | -1.46 | 0.276 | 0.576 | 1.32 | 0.000 |
| fixed_3 | 20 | pomcp_to_ed_10000 | 1.96 | 0.318 | 0.636 | 1.11 | 0.000 |
| fixed_3 | 20 | sarsop_10s | 17.17 | 0.376 | 0.240 | 2.26 | 0.000 |
| fixed_3 | 20 | sarsop_60s | 17.17 | 0.376 | 0.240 | 2.26 | 0.000 |
