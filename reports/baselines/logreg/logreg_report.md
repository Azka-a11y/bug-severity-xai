# Classical Baseline Report: TF-IDF + Logistic Regression (IPR W2)

Trained L2-regularized multinomial Logistic Regression on TF-IDF unigram/bigram features (seed `42`) strictly using the locked W1 grouped splits (`train=62,060`, `val=13,309`, `test=13,313`).

## Key Findings & Weighted vs. Unweighted Ablation Summary

- **Split lock verified:** `True` (`zero_text_leakage=True`). TF-IDF vocabularies, IDF weights, and balanced class weights were computed strictly on `train.csv`.
- **Primary model by Validation Macro-F1:** `balanced` (Val Macro-F1 = **0.3900**, Test Macro-F1 = **0.3904**).
- **Gain over majority reference (`normal`):** Both Logistic Regression variants substantially outperform the always-`normal` baseline on held-out Test Macro-F1 (`0.1495` → **`0.3810`** unweighted, **`0.3904`** balanced).
- **Ablation trade-off (Macro-F1 & minority recall vs. overall accuracy):**
  - **Unweighted LogReg** achieves higher overall Test Accuracy (**82.32%**) and Weighted-F1 (**0.7907**), with Test Macro-F1 = **0.3810**, `blocker` recall = **29.51%**, and `critical` recall = **55.66%**.
  - **Balanced LogReg** (train-only inverse-frequency weights, `blocker=18.64` to `normal=0.20`) raises minority sensitivity dramatically — `blocker` recall = **36.89%**, `critical` recall = **69.54%**, Test Macro-Recall = **0.4221** — with Test Macro-F1 = **0.3904** and Test Accuracy = **72.76%** due to increased minority false positives on `normal` reports.

## Selected Configurations (Tuned Strictly on `val.csv`)

| variant | min_df | max_features | vocab_size | C | n_iter | val_macro_f1 | val_blocker_critical_recall | fit_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unweighted | 2 | all | 67571 | 20.00 | 213 | 0.3786 | 0.4224 | 9.73 |
| balanced | 2 | all | 67571 | 10.00 | 284 | 0.3900 | 0.5438 | 13.57 |

## Overall Performance: Validation Split (`val.csv`)

| variant | macro_f1 | weighted_f1 | accuracy | macro_precision | macro_recall | blocker_recall | critical_recall | blocker_critical_macro_recall | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| majority_normal | 0.1495 | 0.7299 | 0.8135 | 0.1356 | 0.1667 | 0.0000 | 0.0000 | 0.0000 | 0.7508 |
| unweighted | 0.3786 | 0.7941 | 0.8271 | 0.4952 | 0.3364 | 0.2810 | 0.5639 | 0.4224 | 0.7014 |
| balanced | 0.3900 | 0.7488 | 0.7265 | 0.3718 | 0.4196 | 0.3802 | 0.7074 | 0.5438 | 0.8191 |

## Overall Performance: Held-Out Test Split (`test.csv`)

| variant | macro_f1 | weighted_f1 | accuracy | macro_precision | macro_recall | blocker_recall | critical_recall | blocker_critical_macro_recall | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| majority_normal | 0.1495 | 0.7292 | 0.8130 | 0.1355 | 0.1667 | 0.0000 | 0.0000 | 0.0000 | 0.7524 |
| unweighted | 0.3810 | 0.7907 | 0.8232 | 0.5008 | 0.3390 | 0.2951 | 0.5566 | 0.4258 | 0.7142 |
| balanced | 0.3904 | 0.7483 | 0.7276 | 0.3695 | 0.4221 | 0.3689 | 0.6954 | 0.5321 | 0.8205 |

## Per-Class Performance on Held-Out Test Split (`test.csv`)

### LogReg (unweighted) — Test Per-Class Metrics

| severity | support | precision | recall | f1 | predicted_count |
| --- | --- | --- | --- | --- | --- |
| blocker | 122 | 0.7200 | 0.2951 | 0.4186 | 50 |
| critical | 893 | 0.6932 | 0.5566 | 0.6174 | 717 |
| major | 688 | 0.1839 | 0.0698 | 0.1012 | 261 |
| normal | 10824 | 0.8557 | 0.9533 | 0.9018 | 12058 |
| minor | 472 | 0.2190 | 0.0636 | 0.0985 | 137 |
| trivial | 314 | 0.3333 | 0.0955 | 0.1485 | 90 |

### LogReg (balanced) — Test Per-Class Metrics

| severity | support | precision | recall | f1 | predicted_count |
| --- | --- | --- | --- | --- | --- |
| blocker | 122 | 0.3061 | 0.3689 | 0.3346 | 147 |
| critical | 893 | 0.5943 | 0.6954 | 0.6409 | 1045 |
| major | 688 | 0.1513 | 0.2297 | 0.1824 | 1044 |
| normal | 10824 | 0.8804 | 0.8039 | 0.8404 | 9883 |
| minor | 472 | 0.1027 | 0.1547 | 0.1234 | 711 |
| trivial | 314 | 0.1822 | 0.2803 | 0.2208 | 483 |

## Per-Class Performance on Validation Split (`val.csv`)

### LogReg (unweighted) — Validation Per-Class Metrics

| severity | support | precision | recall | f1 | predicted_count |
| --- | --- | --- | --- | --- | --- |
| blocker | 121 | 0.6939 | 0.2810 | 0.4000 | 49 |
| critical | 892 | 0.7375 | 0.5639 | 0.6391 | 682 |
| major | 688 | 0.2329 | 0.0843 | 0.1238 | 249 |
| normal | 10827 | 0.8564 | 0.9571 | 0.9040 | 12100 |
| minor | 468 | 0.1898 | 0.0556 | 0.0860 | 137 |
| trivial | 313 | 0.2609 | 0.0767 | 0.1185 | 92 |

### LogReg (balanced) — Validation Per-Class Metrics

| severity | support | precision | recall | f1 | predicted_count |
| --- | --- | --- | --- | --- | --- |
| blocker | 121 | 0.3594 | 0.3802 | 0.3695 | 128 |
| critical | 892 | 0.5925 | 0.7074 | 0.6449 | 1065 |
| major | 688 | 0.1532 | 0.2369 | 0.1861 | 1064 |
| normal | 10827 | 0.8839 | 0.8020 | 0.8409 | 9824 |
| minor | 468 | 0.1035 | 0.1517 | 0.1231 | 686 |
| trivial | 313 | 0.1384 | 0.2396 | 0.1754 | 542 |

## Held-Out Test Performance by Project (LogReg (balanced))

| project | records | macro_f1_all6 | macro_f1_present | weighted_f1 | accuracy |
| --- | --- | --- | --- | --- | --- |
| Core | 7040 | 0.3584 | 0.3584 | 0.7962 | 0.7794 |
| Platform | 2080 | 0.2957 | 0.2957 | 0.7000 | 0.6755 |
| Firefox | 1762 | 0.3025 | 0.3025 | 0.7535 | 0.7321 |
| JDT | 881 | 0.2560 | 0.2560 | 0.6614 | 0.6390 |
| CDT | 637 | 0.2102 | 0.2102 | 0.6835 | 0.6515 |
| Thunderbird | 550 | 0.3252 | 0.3252 | 0.6791 | 0.6509 |
| Bugzilla | 363 | 0.3481 | 0.3481 | 0.4702 | 0.4628 |

Full project tables for both `unweighted` and `balanced` models on `val` and `test` are saved in `tables/project_metrics.csv`.

## Top Learned Positive TF-IDF Features (LogReg (balanced))

| severity | top_positive_tfidf_features |
| --- | --- |
| blocker | `crashes` (7.45), `crash on` (6.75), `spawner` (6.55), `pydev` (6.42), `crash in` (6.37), `release` (6.28), `installation` (6.19), `bugzilla` (6.04) |
| critical | `crash` (15.88), `assertion failure` (11.04), `abort` (6.52), `hang` (6.32), `assertion` (5.51), `with` (5.40), `2147500037` (4.89), `oom` (4.87) |
| major | `ionmonkey crash` (7.15), `ionmonkey assertion` (6.31), `tvt3` (6.26), `at ion` (5.83), `move method` (5.56), `tvt33` (5.32), `fix for` (4.98), `statusdialog` (4.89) |
| normal | `ionmonkey` (6.15), `ti jm` (6.02), `gcli` (5.88), `intermittent` (4.58), `investigate` (3.60), `allow` (3.37), `reporting` (3.36), `x86` (3.30) |
| minor | `visiting` (5.36), `up javadoc` (5.33), `difference` (5.26), `in black` (5.25), `xp theme` (5.24), `uselessly` (5.07), `separators` (5.05), `html test` (5.01) |
| trivial | `typo in` (7.36), `init leaks` (7.28), `javadoc` (7.04), `javascript tests` (6.29), `minor` (6.18), `useless` (6.02), `replace` (5.93), `used in` (5.92) |

Full top-15 feature weights per severity class are saved in `tables/top_features_by_class.csv`.

## Validation Grid Search Summary

Evaluated **28** hyperparameter configurations strictly on `val.csv` (see `tables/val_hyperparameter_search.csv`).

## Figures

![model comparison](figures/model_comparison.png)

![per class f1 recall test](figures/per_class_f1_recall_test.png)

![confusion matrices val](figures/confusion_matrices_val.png)

![confusion matrices test](figures/confusion_matrices_test.png)

![val hyperparameter ablation](figures/val_hyperparameter_ablation.png)

![top features by class](figures/top_features_by_class.png)
