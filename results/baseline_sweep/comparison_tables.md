# Commitment policy vs. baselines

Paired by delay profile, reversal cost, and seed (500 seeds per cell). Reward difference is commitment_full minus the comparator; the interval is a 95% paired bootstrap (2000 resamples, seed 20261130).

Inputs:

- `ablation`: 9000 rows, policies commitment_full, commitment_no_term, sha256 `5d2c0b67f15ef8a0`
- `baseline`: 13500 rows, policies info_age_3, never_query, periodic_3, sha256 `2e776d735487fa5a`
- `planner`: 4500 rows, policies belief_planner, sha256 `cd3e260ff1e89ed8`

Decision timings are not compared: the inputs were not all measured on the same machine.

## Paired reward differences

| Delay | c_rev | Comparator | Full | Comparator | Diff | 95% CI |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| immediate | 0 | never_query | 1.02 | 1.02 | +0.00 | [+0.00, +0.00] |
| immediate | 0 | periodic_3 | 1.02 | 28.04 | -27.02 | [-33.81, -20.04] |
| immediate | 0 | info_age_3 | 1.02 | 29.27 | -28.25 | [-33.84, -22.60] |
| immediate | 0 | commitment_no_term | 1.02 | 1.02 | +0.00 | [+0.00, +0.00] |
| immediate | 0 | belief_planner | 1.02 | 41.26 | -40.24 | [-48.35, -32.07] |
| immediate | 10 | never_query | 27.35 | 1.02 | +26.33 | [+20.35, +32.09] |
| immediate | 10 | periodic_3 | 27.35 | 26.60 | +0.75 | [-4.33, +5.79] |
| immediate | 10 | info_age_3 | 27.35 | 17.69 | +9.66 | [+5.26, +14.17] |
| immediate | 10 | commitment_no_term | 27.35 | 1.02 | +26.33 | [+20.35, +32.09] |
| immediate | 10 | belief_planner | 27.35 | 40.58 | -13.23 | [-19.92, -6.70] |
| immediate | 20 | never_query | 27.35 | 1.02 | +26.33 | [+20.35, +32.09] |
| immediate | 20 | periodic_3 | 27.35 | 25.16 | +2.19 | [-2.99, +7.26] |
| immediate | 20 | info_age_3 | 27.35 | 13.65 | +13.70 | [+9.08, +18.31] |
| immediate | 20 | commitment_no_term | 27.35 | 1.02 | +26.33 | [+20.35, +32.09] |
| immediate | 20 | belief_planner | 27.35 | 40.58 | -13.23 | [-19.92, -6.70] |
| default | 0 | never_query | 1.02 | 1.02 | +0.00 | [+0.00, +0.00] |
| default | 0 | periodic_3 | 1.02 | 16.43 | -15.41 | [-21.60, -8.82] |
| default | 0 | info_age_3 | 1.02 | 18.30 | -17.28 | [-22.49, -12.24] |
| default | 0 | commitment_no_term | 1.02 | 1.02 | +0.00 | [+0.00, +0.00] |
| default | 0 | belief_planner | 1.02 | 31.01 | -29.99 | [-37.78, -21.69] |
| default | 10 | never_query | 1.02 | 1.02 | +0.00 | [+0.00, +0.00] |
| default | 10 | periodic_3 | 1.02 | 10.76 | -9.74 | [-15.75, -3.46] |
| default | 10 | info_age_3 | 1.02 | 12.59 | -11.57 | [-16.45, -6.90] |
| default | 10 | commitment_no_term | 1.02 | 1.02 | +0.00 | [+0.00, +0.00] |
| default | 10 | belief_planner | 1.02 | 31.10 | -30.08 | [-37.77, -21.85] |
| default | 20 | never_query | 20.74 | 1.02 | +19.72 | [+14.25, +25.09] |
| default | 20 | periodic_3 | 20.74 | 7.74 | +13.00 | [+8.08, +17.83] |
| default | 20 | info_age_3 | 20.74 | 9.33 | +11.41 | [+7.11, +15.61] |
| default | 20 | commitment_no_term | 20.74 | 1.02 | +19.72 | [+14.25, +25.09] |
| default | 20 | belief_planner | 20.74 | 30.35 | -9.62 | [-16.75, -2.42] |
| fixed_3 | 0 | never_query | 1.02 | 1.02 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 0 | periodic_3 | 1.02 | 2.24 | -1.22 | [-6.69, +4.46] |
| fixed_3 | 0 | info_age_3 | 1.02 | -5.60 | +6.62 | [+4.34, +9.14] |
| fixed_3 | 0 | commitment_no_term | 1.02 | 1.02 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 0 | belief_planner | 1.02 | 16.41 | -15.39 | [-20.20, -10.58] |
| fixed_3 | 10 | never_query | 1.02 | 1.02 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 10 | periodic_3 | 1.02 | -0.86 | +1.88 | [-3.60, +7.62] |
| fixed_3 | 10 | info_age_3 | 1.02 | -5.60 | +6.62 | [+4.34, +9.14] |
| fixed_3 | 10 | commitment_no_term | 1.02 | 1.02 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 10 | belief_planner | 1.02 | 17.17 | -16.15 | [-24.70, -7.71] |
| fixed_3 | 20 | never_query | 1.02 | 1.02 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 20 | periodic_3 | 1.02 | -3.96 | +4.98 | [-0.46, +10.76] |
| fixed_3 | 20 | info_age_3 | 1.02 | -5.60 | +6.62 | [+4.34, +9.14] |
| fixed_3 | 20 | commitment_no_term | 1.02 | 1.02 | +0.00 | [+0.00, +0.00] |
| fixed_3 | 20 | belief_planner | 1.02 | 17.17 | -16.15 | [-24.70, -7.71] |

## Per-policy means

| Delay | c_rev | Policy | Reward | Correct | Incorrect | Queries | Reversals |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| immediate | 0 | commitment_full | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| immediate | 0 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| immediate | 0 | periodic_3 | 28.04 | 0.454 | 0.112 | 2.59 | 0.144 |
| immediate | 0 | info_age_3 | 29.27 | 0.468 | 0.260 | 1.00 | 0.572 |
| immediate | 0 | commitment_no_term | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| immediate | 0 | belief_planner | 41.26 | 0.548 | 0.068 | 2.83 | 0.060 |
| immediate | 10 | commitment_full | 27.35 | 0.472 | 0.370 | 1.00 | 0.000 |
| immediate | 10 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| immediate | 10 | periodic_3 | 26.60 | 0.454 | 0.112 | 2.59 | 0.144 |
| immediate | 10 | info_age_3 | 17.69 | 0.402 | 0.194 | 1.43 | 0.404 |
| immediate | 10 | commitment_no_term | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| immediate | 10 | belief_planner | 40.58 | 0.548 | 0.094 | 3.19 | 0.000 |
| immediate | 20 | commitment_full | 27.35 | 0.472 | 0.370 | 1.00 | 0.000 |
| immediate | 20 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| immediate | 20 | periodic_3 | 25.16 | 0.454 | 0.112 | 2.59 | 0.144 |
| immediate | 20 | info_age_3 | 13.65 | 0.402 | 0.194 | 1.43 | 0.404 |
| immediate | 20 | commitment_no_term | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| immediate | 20 | belief_planner | 40.58 | 0.548 | 0.094 | 3.19 | 0.000 |
| default | 0 | commitment_full | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| default | 0 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| default | 0 | periodic_3 | 16.43 | 0.390 | 0.240 | 2.80 | 0.344 |
| default | 0 | info_age_3 | 18.30 | 0.402 | 0.316 | 1.37 | 0.400 |
| default | 0 | commitment_no_term | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| default | 0 | belief_planner | 31.01 | 0.476 | 0.196 | 2.08 | 0.128 |
| default | 10 | commitment_full | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| default | 10 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| default | 10 | periodic_3 | 10.76 | 0.376 | 0.234 | 2.95 | 0.302 |
| default | 10 | info_age_3 | 12.59 | 0.386 | 0.288 | 1.54 | 0.326 |
| default | 10 | commitment_no_term | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| default | 10 | belief_planner | 31.10 | 0.482 | 0.186 | 2.09 | 0.080 |
| default | 20 | commitment_full | 20.74 | 0.432 | 0.410 | 1.00 | 0.044 |
| default | 20 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| default | 20 | periodic_3 | 7.74 | 0.376 | 0.234 | 2.95 | 0.302 |
| default | 20 | info_age_3 | 9.33 | 0.386 | 0.288 | 1.54 | 0.326 |
| default | 20 | commitment_no_term | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| default | 20 | belief_planner | 30.35 | 0.474 | 0.184 | 2.53 | 0.000 |
| fixed_3 | 0 | commitment_full | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 0 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 0 | periodic_3 | 2.24 | 0.324 | 0.366 | 2.69 | 0.310 |
| fixed_3 | 0 | info_age_3 | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 0 | commitment_no_term | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 0 | belief_planner | 16.41 | 0.390 | 0.398 | 1.00 | 0.212 |
| fixed_3 | 10 | commitment_full | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 10 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 10 | periodic_3 | -0.86 | 0.324 | 0.366 | 2.69 | 0.310 |
| fixed_3 | 10 | info_age_3 | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 10 | commitment_no_term | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 10 | belief_planner | 17.17 | 0.376 | 0.240 | 2.26 | 0.000 |
| fixed_3 | 20 | commitment_full | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 20 | never_query | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 20 | periodic_3 | -3.96 | 0.324 | 0.366 | 2.69 | 0.310 |
| fixed_3 | 20 | info_age_3 | -5.60 | 0.272 | 0.728 | 1.00 | 0.000 |
| fixed_3 | 20 | commitment_no_term | 1.02 | 0.312 | 0.688 | 0.00 | 0.000 |
| fixed_3 | 20 | belief_planner | 17.17 | 0.376 | 0.240 | 2.26 | 0.000 |
