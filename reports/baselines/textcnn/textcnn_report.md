# Neural Baseline Report: Hybrid Word + Character 1D Text CNN (IPR W3)

Trained a compact multi-scale 1D Text CNN (code-aware word/sub-identifier branch + case-sensitive character CNN branch, seed `42`, device `NVIDIA GeForce RTX 3060 Laptop GPU`) strictly on the locked W1 grouped splits (`train=62,060`, `val=13,309`, `test=13,313`).

## Key Findings & Comparison Against W2 Logistic Regression

- **Split lock verified:** `True` (`zero_text_leakage=True`). Word vocabulary (`16,027` tokens, `min_freq=2`), character vocabulary (`102` chars, `min_freq=5`), train priors, and balanced class weights were computed strictly on `train.csv`.
- **Primary Text CNN model by Validation Macro-F1:** `logit_adjusted` (Val Macro-F1 = **0.4120**, Held-Out Test Macro-F1 = **0.4111**, Test Accuracy = **79.46%**, Test Weighted-F1 = **0.7884**).
- **Improvement over W2 Primary (Balanced LogReg):** `logit_adjusted` Text CNN improves held-out Test Macro-F1 by **+0.0207** (`0.3904` → **`0.4111`**), overall Test Accuracy by **+6.70 pp** (`72.76%` → **`79.46%`**), and Weighted-F1 by **+0.0400** (`0.7483` → **`0.7884`**).
- **Direct Unweighted Comparison:** Unweighted Text CNN beats Unweighted LogReg on held-out Test Macro-F1 by **+0.0287** (`0.3810` → **`0.4097`**) with Test Accuracy = **82.84%** (+0.52 pp), Weighted-F1 = **0.8023**, and `critical` recall = **64.50%** (vs. `55.66%` for Unweighted LogReg).
- **Imbalance Handling Ablation (Why Logit Adjustment Outperforms Raw Inverse Weights in Neural Nets):**
  - **`unweighted` Text CNN:** Highest overall Test Accuracy (**82.84%**) and Weighted-F1 (**0.8023**), with Test Macro-F1 = **0.4097**, `blocker` recall = **31.15%**, `critical` recall = **64.50%**.
  - **`balanced` Text CNN** (exact W1 inverse-frequency weights, 91:1 `blocker`:`normal` ratio): Pushes urgent recall highest (`critical` recall = **73.80%**, `blocker` recall = **34.43%**), with Test Macro-F1 = **0.3892** and Test Accuracy = **69.37%** due to high minority gradient variance.
  - **`logit_adjusted` Text CNN** (Menon et al., ICLR 2021, `CE(logits + τ·log(π_train), y)`): Avoids extreme 91:1 gradient amplification while enforcing Fisher-consistent class margins — achieving Test Macro-F1 = **0.4111**, Test Accuracy = **79.46%**, Weighted-F1 = **0.7884**, `blocker` recall = **34.43%**, and `critical` recall = **70.21%**.

## Selected Configurations (Tuned Strictly on `val.csv`)

| variant | config_id | pooling | dropout | lr | tau | params | best_epoch | val_macro_f1 | val_accuracy | fit_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unweighted | unw_max_attn_d035_lr2e3 | max_attn | 0.35 | 2.0e-03 | — | 3,707,850 | 13/16 | 0.4046 | 82.56% | 110.4 |
| balanced | bal_max_attn_d025_lr1e3 | max_attn | 0.25 | 1.0e-03 | — | 3,707,850 | 15/16 | 0.3901 | 69.25% | 111.0 |
| logit_adjusted | ladj_tau050_max_avg | max_avg | 0.30 | 2.0e-03 | 0.50 | 3,674,566 | 14/16 | 0.4120 | 79.00% | 95.3 |

## Overall Performance: Validation Split (`val.csv`)

| variant | macro_f1 | weighted_f1 | accuracy | macro_precision | macro_recall | blocker_recall | critical_recall | blocker_critical_macro_recall | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| majority_normal | 0.1495 | 0.7299 | 0.8135 | 0.1356 | 0.1667 | 0.0000 | 0.0000 | 0.0000 | 0.7508 |
| logreg_unweighted | 0.3786 | 0.7941 | 0.8271 | 0.4952 | 0.3364 | 0.2810 | 0.5639 | 0.4224 | 0.7014 |
| logreg_balanced | 0.3900 | 0.7488 | 0.7265 | 0.3718 | 0.4196 | 0.3802 | 0.7074 | 0.5438 | 0.8191 |
| unweighted | 0.4046 | 0.8000 | 0.8256 | 0.4998 | 0.3661 | 0.2975 | 0.6581 | 0.4778 | 0.8044 |
| balanced | 0.3901 | 0.7270 | 0.6925 | 0.3755 | 0.4299 | 0.3636 | 0.7433 | 0.5535 | 1.0761 |
| logit_adjusted | 0.4120 | 0.7857 | 0.7900 | 0.4230 | 0.4043 | 0.3554 | 0.6895 | 0.5224 | 0.8850 |

## Overall Performance: Held-Out Test Split (`test.csv`)

| variant | macro_f1 | weighted_f1 | accuracy | macro_precision | macro_recall | blocker_recall | critical_recall | blocker_critical_macro_recall | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| majority_normal | 0.1495 | 0.7292 | 0.8130 | 0.1355 | 0.1667 | 0.0000 | 0.0000 | 0.0000 | 0.7524 |
| logreg_unweighted | 0.3810 | 0.7907 | 0.8232 | 0.5008 | 0.3390 | 0.2951 | 0.5566 | 0.4258 | 0.7142 |
| logreg_balanced | 0.3904 | 0.7483 | 0.7276 | 0.3695 | 0.4221 | 0.3689 | 0.6954 | 0.5321 | 0.8205 |
| unweighted | 0.4097 | 0.8023 | 0.8284 | 0.4963 | 0.3710 | 0.3115 | 0.6450 | 0.4782 | 0.8074 |
| balanced | 0.3892 | 0.7274 | 0.6937 | 0.3718 | 0.4293 | 0.3443 | 0.7380 | 0.5411 | 1.0628 |
| logit_adjusted | 0.4111 | 0.7884 | 0.7946 | 0.4176 | 0.4066 | 0.3443 | 0.7021 | 0.5232 | 0.8825 |

## Per-Class Performance on Held-Out Test Split (`test.csv`)

### Text CNN (unweighted) — Test Per-Class Metrics

| severity | support | precision | recall | f1 | predicted_count |
| --- | --- | --- | --- | --- | --- |
| blocker | 122 | 0.6032 | 0.3115 | 0.4108 | 63 |
| critical | 893 | 0.7413 | 0.6450 | 0.6898 | 777 |
| major | 688 | 0.2755 | 0.1294 | 0.1761 | 323 |
| normal | 10824 | 0.8654 | 0.9472 | 0.9045 | 11848 |
| minor | 472 | 0.1954 | 0.0720 | 0.1053 | 174 |
| trivial | 314 | 0.2969 | 0.1210 | 0.1719 | 128 |

### Text CNN (balanced) — Test Per-Class Metrics

| severity | support | precision | recall | f1 | predicted_count |
| --- | --- | --- | --- | --- | --- |
| blocker | 122 | 0.3621 | 0.3443 | 0.3529 | 116 |
| critical | 893 | 0.5666 | 0.7380 | 0.6411 | 1163 |
| major | 688 | 0.1375 | 0.3227 | 0.1929 | 1614 |
| normal | 10824 | 0.8852 | 0.7532 | 0.8139 | 9210 |
| minor | 472 | 0.1085 | 0.1758 | 0.1342 | 765 |
| trivial | 314 | 0.1708 | 0.2420 | 0.2003 | 445 |

### Text CNN (logit-adjusted) — Test Per-Class Metrics

| severity | support | precision | recall | f1 | predicted_count |
| --- | --- | --- | --- | --- | --- |
| blocker | 122 | 0.3621 | 0.3443 | 0.3529 | 116 |
| critical | 893 | 0.6967 | 0.7021 | 0.6994 | 900 |
| major | 688 | 0.2019 | 0.1817 | 0.1913 | 619 |
| normal | 10824 | 0.8752 | 0.8931 | 0.8841 | 11045 |
| minor | 472 | 0.1609 | 0.1081 | 0.1293 | 317 |
| trivial | 314 | 0.2089 | 0.2102 | 0.2095 | 316 |

## Per-Class Performance on Validation Split (`val.csv`)

### Text CNN (unweighted) — Validation Per-Class Metrics

| severity | support | precision | recall | f1 | predicted_count |
| --- | --- | --- | --- | --- | --- |
| blocker | 121 | 0.7347 | 0.2975 | 0.4235 | 49 |
| critical | 892 | 0.7229 | 0.6581 | 0.6890 | 812 |
| major | 688 | 0.2544 | 0.1250 | 0.1676 | 338 |
| normal | 10827 | 0.8656 | 0.9435 | 0.9029 | 11801 |
| minor | 468 | 0.1765 | 0.0641 | 0.0940 | 170 |
| trivial | 313 | 0.2446 | 0.1086 | 0.1504 | 139 |

### Text CNN (balanced) — Validation Per-Class Metrics

| severity | support | precision | recall | f1 | predicted_count |
| --- | --- | --- | --- | --- | --- |
| blocker | 121 | 0.4231 | 0.3636 | 0.3911 | 104 |
| critical | 892 | 0.5439 | 0.7433 | 0.6281 | 1219 |
| major | 688 | 0.1402 | 0.3285 | 0.1965 | 1612 |
| normal | 10827 | 0.8887 | 0.7515 | 0.8144 | 9156 |
| minor | 468 | 0.0927 | 0.1496 | 0.1145 | 755 |
| trivial | 313 | 0.1641 | 0.2428 | 0.1959 | 463 |

### Text CNN (logit-adjusted) — Validation Per-Class Metrics

| severity | support | precision | recall | f1 | predicted_count |
| --- | --- | --- | --- | --- | --- |
| blocker | 121 | 0.4574 | 0.3554 | 0.4000 | 94 |
| critical | 892 | 0.6781 | 0.6895 | 0.6837 | 907 |
| major | 688 | 0.1955 | 0.1759 | 0.1852 | 619 |
| normal | 10827 | 0.8759 | 0.8883 | 0.8821 | 10981 |
| minor | 468 | 0.1504 | 0.1154 | 0.1306 | 359 |
| trivial | 313 | 0.1805 | 0.2013 | 0.1903 | 349 |

## Held-Out Test Performance by Project (Text CNN (logit-adjusted))

| project | records | macro_f1_all6 | macro_f1_present | weighted_f1 | accuracy |
| --- | --- | --- | --- | --- | --- |
| Core | 7040 | 0.3972 | 0.3972 | 0.8365 | 0.8412 |
| Platform | 2080 | 0.2555 | 0.2555 | 0.7236 | 0.7361 |
| Firefox | 1762 | 0.3398 | 0.3398 | 0.7944 | 0.8036 |
| JDT | 881 | 0.2261 | 0.2261 | 0.6985 | 0.7117 |
| CDT | 637 | 0.2334 | 0.2334 | 0.7445 | 0.7535 |
| Thunderbird | 550 | 0.3569 | 0.3569 | 0.7292 | 0.7327 |
| Bugzilla | 363 | 0.3389 | 0.3389 | 0.5222 | 0.5482 |

Full project tables for all Text CNN variants on `val` and `test` are saved in `tables/project_metrics.csv`.

## Token Salience Sanity Check on Validation Split (Text CNN (logit-adjusted))

Mean positive Gradient × Input Embedding attribution per predicted severity class on `val.csv` (lightweight sanity check only; formal SHAP attribution & token-masking faithfulness are scheduled for W6–W7).

| severity | top_salient_tokens_val |
| --- | --- |
| blocker | `release` (2.727), `bugzilla` (2.615), `builds` (2.548), `start` (2.111), `linux` (2.095), `advisory` (1.995), `security` (1.522), `build` (1.497) |
| critical | `hang` (4.921), `abort` (4.004), `map` (1.647), `ti` (1.559), `firefox` (1.413), `with` (1.017), `can` (1.002), `loading` (0.979) |
| major | `longer` (1.809), `ion` (1.349), `problem` (1.345), `broken` (1.113), `exception` (1.020), `cannot` (0.806), `are` (0.578), `os` (0.576) |
| normal | `nj` (5.043), `gcli` (4.905), `optimize` (4.544), `sure` (4.458), `webidl` (4.248), `e10s` (3.479), `azure` (3.241), `ipdl` (3.183) |
| minor | `help` (1.191), `dialog` (0.999), `should` (0.874), `cgi` (0.845), `for` (0.405), `of` (0.226), `from` (0.173), `in` (0.139) |
| trivial | `javadoc` (2.417), `use` (1.795), `unused` (1.443), `remove` (1.078), `page` (1.031), `button` (0.989), `is` (0.888), `should` (0.818) |

## Validation Candidate Search Summary

Evaluated **10** Text CNN configurations strictly on `val.csv` (see `tables/val_hyperparameter_search.csv` and `tables/training_history.csv`).

## Figures

![model comparison](figures/model_comparison.png)

![per class f1 recall test](figures/per_class_f1_recall_test.png)

![confusion matrices val](figures/confusion_matrices_val.png)

![confusion matrices test](figures/confusion_matrices_test.png)

![training curves](figures/training_curves.png)

![val hyperparameter ablation](figures/val_hyperparameter_ablation.png)

![top salient tokens by class](figures/top_salient_tokens_by_class.png)
