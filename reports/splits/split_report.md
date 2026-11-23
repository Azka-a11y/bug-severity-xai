# Grouped Leakage-Free Train / Validation / Test Split Report (IPR W1)

Partitioned **88,682 source records** using seed `42` and target ratios `0.70 / 0.15 / 0.15` (`train / val / test`).

## Audit lock verification

- **Audit lock verified:** `True` (`skipped=False`)
- **Input SHA-256:** `5555246b70951ba1573abb7231cb7c6d5ea128962471b1c73b2cd02ef1333e0e`
- **Valid six-class rows:** 88,682 (blank texts: 0, missing labels: 0, unknown labels: 0, duplicate `(Project, Bug ID)` groups: 0)

## Partition summary

| split | records | share_pct | distinct_text_groups | normalized_duplicate_rows | conflicting_label_rows |
| --- | --- | --- | --- | --- | --- |
| train | 62060 | 69.98 | 61558 | 820 | 101 |
| val | 13309 | 15.01 | 13224 | 144 | 28 |
| test | 13313 | 15.01 | 13238 | 135 | 10 |

## Cross-split leakage audit

| split_a | split_b | shared_normalized_texts | shared_exact_texts | rows_in_a | rows_in_b |
| --- | --- | --- | --- | --- | --- |
| train | val | 0 | 0 | 0 | 0 |
| train | test | 0 | 0 | 0 | 0 |
| val | test | 0 | 0 | 0 | 0 |

All pairwise intersections of exact and normalized description hashes across `train`, `val`, and `test` are verified to be **0**.

## Severity class distribution across splits

| severity | train | val | test | total |
| --- | --- | --- | --- | --- |
| blocker | 555 | 121 | 122 | 798 |
| critical | 4151 | 892 | 893 | 5936 |
| major | 3197 | 688 | 688 | 4573 |
| normal | 50519 | 10827 | 10824 | 72170 |
| minor | 2185 | 468 | 472 | 3125 |
| trivial | 1453 | 313 | 314 | 2080 |

| severity | train_within_split_pct | val_within_split_pct | test_within_split_pct | train_class_share_pct | val_class_share_pct | test_class_share_pct |
| --- | --- | --- | --- | --- | --- | --- |
| blocker | 0.89 | 0.91 | 0.92 | 69.55 | 15.16 | 15.29 |
| critical | 6.69 | 6.70 | 6.71 | 69.93 | 15.03 | 15.04 |
| major | 5.15 | 5.17 | 5.17 | 69.91 | 15.04 | 15.04 |
| normal | 81.40 | 81.35 | 81.30 | 70.00 | 15.00 | 15.00 |
| minor | 3.52 | 3.52 | 3.55 | 69.92 | 14.98 | 15.10 |
| trivial | 2.34 | 2.35 | 2.36 | 69.86 | 15.05 | 15.10 |

## Project distribution across splits

| project | train | val | test | total | train_pct | val_pct | test_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Core | 32837 | 7039 | 7040 | 46916 | 69.99 | 15.00 | 15.01 |
| Platform | 9685 | 2077 | 2080 | 13842 | 69.97 | 15.01 | 15.03 |
| Firefox | 8213 | 1762 | 1762 | 11737 | 69.98 | 15.01 | 15.01 |
| JDT | 4127 | 883 | 881 | 5891 | 70.06 | 14.99 | 14.96 |
| CDT | 2954 | 637 | 637 | 4228 | 69.87 | 15.07 | 15.07 |
| Thunderbird | 2565 | 548 | 550 | 3663 | 70.02 | 14.96 | 15.02 |
| Bugzilla | 1679 | 363 | 363 | 2405 | 69.81 | 15.09 | 15.09 |

## Train-only balanced class weights

| severity | train_records | train_pct | balanced_weight | unweighted_weight |
| --- | --- | --- | --- | --- |
| blocker | 555 | 0.89 | 18.64 | 1.00 |
| critical | 4151 | 6.69 | 2.49 | 1.00 |
| major | 3197 | 5.15 | 3.24 | 1.00 |
| normal | 50519 | 81.40 | 0.20 | 1.00 |
| minor | 2185 | 3.52 | 4.73 | 1.00 |
| trivial | 1453 | 2.34 | 7.12 | 1.00 |

Weights are computed strictly from the `train` partition (`N_train / (6 * n_c)`) for the planned weighted vs. unweighted ablation.

## Majority-class reference baseline by split

| split | records | majority_class | majority_count | accuracy | macro_f1_six_classes |
| --- | --- | --- | --- | --- | --- |
| train | 62060 | normal | 50519 | 0.8140 | 0.1496 |
| val | 13309 | normal | 10827 | 0.8135 | 0.1495 |
| test | 13313 | normal | 10824 | 0.8130 | 0.1495 |

## Conflicting-label text groups

- Detected **46** normalized duplicate groups (**139** rows) carrying more than one severity label.
- Consistent with IPR Section 3.4, conflicting rows are preserved without automatic relabeling, kept indivisible within a single partition, and logged in `tables/conflicting_label_rows.csv`.

## Figures

![partition severity distribution](figures/partition_severity_distribution.png)

![train class weights](figures/train_class_weights.png)
