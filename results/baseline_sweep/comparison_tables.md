# Commitment policy vs. baselines

Paired by delay profile, reversal cost, and seed (500 seeds per cell). Reward difference is commitment_full minus the comparator; the interval is a 95% paired bootstrap (2000 resamples, seed 20261130).

Inputs:

- `ablation`: 9000 rows, policies commitment_full, commitment_no_term, sha256 `eaf972dea4823933`
- `baseline`: 13500 rows, policies info_age_3, never_query, periodic_3, sha256 `2e776d735487fa5a`
- `planner`: 4500 rows, policies belief_planner, sha256 `cd3e260ff1e89ed8`

Decision timings are not compared: the inputs were not all measured on the same machine.

## Paired reward differences

| Delay | c_rev | Comparator | Full | Comparator | Diff | 95% CI |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| immediate | 0 | never_query | 29.27 | 1.02 | +28.25 | [+22.60, +33.84] |
| immediate | 0 | periodic_3 | 29.27 | 28.04 | +1.22 | [-3.05, +5.50] |
| immediate | 0 | info_age_3 | 29.27 | 29.27 | +0.00 | [+0.00, +0.00] |
| immediate | 0 | commitment_no_term | 29.27 | 29.27 | +0.00 | [+0.00, +0.00] |
| immediate | 0 | belief_planner | 29.27 | 41.26 | -11.99 | [-18.47, -5.69] |
| immediate | 10 | never_query | 35.49 | 1.02 | +34.47 | [+27.23, +41.53] |
| immediate | 10 | periodic_3 | 35.49 | 26.60 | +8.88 | [+5.79, +12.23] |
| immediate | 10 | info_age_3 | 35.49 | 17.69 | +17.80 | [+12.50, +23.25] |
| immediate | 10 | commitment_no_term | 35.49 | 17.69 | +17.80 | [+12.50, +23.25] |
| immediate | 10 | belief_planner | 35.49 | 40.58 | -5.09 | [-10.17, -0.10] |
| immediate | 20 | never_query | 33.87 | 1.02 | +32.85 | [+25.54, +39.81] |
| immediate | 20 | periodic_3 | 33.87 | 25.16 | +8.70 | [+5.51, +12.18] |
| immediate | 20 | info_age_3 | 33.87 | 13.65 | +20.22 | [+14.82, +25.84] |
| immediate | 20 | commitment_no_term | 33.87 | 13.65 | +20.22 | [+14.82, +25.84] |
| immediate | 20 | belief_planner | 33.87 | 40.58 | -6.71 | [-11.85, -1.61] |
| default | 0 | never_query | 18.30 | 1.02 | +17.28 | [+12.24, +22.49] |
| default | 0 | periodic_3 | 18.30 | 16.43 | +1.88 | [-2.22, +5.94] |
| default | 0 | info_age_3 | 18.30 | 18.30 | +0.00 | [+0.00, +0.00] |
| default | 0 | commitment_no_term | 18.30 | 18.30 | +0.00 | [+0.00, +0.00] |
| default | 0 | belief_planner | 18.30 | 31.01 | -12.71 | [-19.21, -6.14] |
| default | 10 | never_query | 12.59 | 1.02 | +11.57 | [+6.90, +16.45] |
| default | 10 | periodic_3 | 12.59 | 10.76 | +1.83 | [-2.65, +5.89] |
| default | 10 | info_age_3 | 12.59 | 12.59 | +0.00 | [+0.00, +0.00] |
| default | 10 | commitment_no_term | 12.59 | 12.59 | +0.00 | [+0.00, +0.00] |
| default | 10 | belief_planner | 12.59 | 31.10 | -18.51 | [-24.86, -11.97] |
| default | 20 | never_query | 16.83 | 1.02 | +15.81 | [+9.31, +21.95] |
| default | 20 | periodic_3 | 16.83 | 7.74 | +9.09 | [+5.48, +12.67] |
| default | 20 | info_age_3 | 16.83 | 9.33 | +7.50 | [+2.43, +12.66] |
| default | 20 | commitment_no_term | 16.83 | 9.33 | +7.50 | [+2.43, +12.66] |
| default | 20 | belief_planner | 16.83 | 30.35 | -13.53 | [-20.08, -6.39] |
| fixed_3 | 0 | never_query | -5.60 | 1.02 | -6.62 | [-9.14, -4.34] |
| fixed_3 | 0 | periodic_3 | -5.60 | 2.24 | -7.84 | [-12.81, -2.85] |
| fixed_3 | 0 | info_age_3 | -5.60 | -5.60 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 0 | commitment_no_term | -5.60 | -5.60 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 0 | belief_planner | -5.60 | 16.41 | -22.01 | [-26.16, -18.06] |
| fixed_3 | 10 | never_query | -5.60 | 1.02 | -6.62 | [-9.14, -4.34] |
| fixed_3 | 10 | periodic_3 | -5.60 | -0.86 | -4.74 | [-9.74, +0.24] |
| fixed_3 | 10 | info_age_3 | -5.60 | -5.60 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 10 | commitment_no_term | -5.60 | -5.60 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 10 | belief_planner | -5.60 | 17.17 | -22.77 | [-31.22, -14.56] |
| fixed_3 | 20 | never_query | -5.60 | 1.02 | -6.62 | [-9.14, -4.34] |
| fixed_3 | 20 | periodic_3 | -5.60 | -3.96 | -1.64 | [-6.70, +3.53] |
| fixed_3 | 20 | info_age_3 | -5.60 | -5.60 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 20 | commitment_no_term | -5.60 | -5.60 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 20 | belief_planner | -5.60 | 17.17 | -22.77 | [-31.22, -14.56] |

## Per-policy means

| Delay | c_rev | Policy | Reward | Correct | Incorrect | Queries | Reversals |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| immediate | 0 | commitment_full | 29.27 | 0.468 | 0.260 | 1.00 | 0.572 |
| immediate | 0 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| immediate | 0 | periodic_3 | 28.04 | 0.454 | 0.112 | 2.59 | 0.144 |
| immediate | 0 | info_age_3 | 29.27 | 0.468 | 0.260 | 1.00 | 0.572 |
| immediate | 0 | commitment_no_term | 29.27 | 0.468 | 0.260 | 1.00 | 0.572 |
| immediate | 0 | belief_planner | 41.26 | 0.548 | 0.068 | 2.83 | 0.060 |
| immediate | 10 | commitment_full | 35.49 | 0.518 | 0.162 | 1.75 | 0.162 |
| immediate | 10 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| immediate | 10 | periodic_3 | 26.60 | 0.454 | 0.112 | 2.59 | 0.144 |
| immediate | 10 | info_age_3 | 17.69 | 0.402 | 0.194 | 1.43 | 0.404 |
| immediate | 10 | commitment_no_term | 17.69 | 0.402 | 0.194 | 1.43 | 0.404 |
| immediate | 10 | belief_planner | 40.58 | 0.548 | 0.094 | 3.19 | 0.000 |
| immediate | 20 | commitment_full | 33.87 | 0.518 | 0.162 | 1.75 | 0.162 |
| immediate | 20 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| immediate | 20 | periodic_3 | 25.16 | 0.454 | 0.112 | 2.59 | 0.144 |
| immediate | 20 | info_age_3 | 13.65 | 0.402 | 0.194 | 1.43 | 0.404 |
| immediate | 20 | commitment_no_term | 13.65 | 0.402 | 0.194 | 1.43 | 0.404 |
| immediate | 20 | belief_planner | 40.58 | 0.548 | 0.094 | 3.19 | 0.000 |
| default | 0 | commitment_full | 18.30 | 0.402 | 0.316 | 1.37 | 0.400 |
| default | 0 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| default | 0 | periodic_3 | 16.43 | 0.390 | 0.240 | 2.80 | 0.344 |
| default | 0 | info_age_3 | 18.30 | 0.402 | 0.316 | 1.37 | 0.400 |
| default | 0 | commitment_no_term | 18.30 | 0.402 | 0.316 | 1.37 | 0.400 |
| default | 0 | belief_planner | 31.01 | 0.476 | 0.196 | 2.08 | 0.128 |
| default | 10 | commitment_full | 12.59 | 0.386 | 0.288 | 1.54 | 0.326 |
| default | 10 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| default | 10 | periodic_3 | 10.76 | 0.376 | 0.234 | 2.95 | 0.302 |
| default | 10 | info_age_3 | 12.59 | 0.386 | 0.288 | 1.54 | 0.326 |
| default | 10 | commitment_no_term | 12.59 | 0.386 | 0.288 | 1.54 | 0.326 |
| default | 10 | belief_planner | 31.10 | 0.482 | 0.186 | 2.09 | 0.080 |
| default | 20 | commitment_full | 16.83 | 0.408 | 0.360 | 1.79 | 0.118 |
| default | 20 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| default | 20 | periodic_3 | 7.74 | 0.376 | 0.234 | 2.95 | 0.302 |
| default | 20 | info_age_3 | 9.33 | 0.386 | 0.288 | 1.54 | 0.326 |
| default | 20 | commitment_no_term | 9.33 | 0.386 | 0.288 | 1.54 | 0.326 |
| default | 20 | belief_planner | 30.35 | 0.474 | 0.184 | 2.53 | 0.000 |
| fixed_3 | 0 | commitment_full | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 0 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 0 | periodic_3 | 2.24 | 0.324 | 0.366 | 2.69 | 0.310 |
| fixed_3 | 0 | info_age_3 | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 0 | commitment_no_term | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 0 | belief_planner | 16.41 | 0.390 | 0.398 | 1.00 | 0.212 |
| fixed_3 | 10 | commitment_full | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 10 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 10 | periodic_3 | -0.86 | 0.324 | 0.366 | 2.69 | 0.310 |
| fixed_3 | 10 | info_age_3 | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 10 | commitment_no_term | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 10 | belief_planner | 17.17 | 0.376 | 0.240 | 2.26 | 0.000 |
| fixed_3 | 20 | commitment_full | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 20 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 20 | periodic_3 | -3.96 | 0.324 | 0.366 | 2.69 | 0.310 |
| fixed_3 | 20 | info_age_3 | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 20 | commitment_no_term | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 20 | belief_planner | 17.17 | 0.376 | 0.240 | 2.26 | 0.000 |
