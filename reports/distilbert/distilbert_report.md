# DistilBERT Fine-Tuning Report (IPR W4–W5)

Fine-tuned `distilbert-base-uncased` for 6-class severity prediction (seed `42`, fp16 on RTX 3060 Laptop GPU) strictly on the locked W1 grouped splits (`train=62,060`, `val=13,309`, `test=13,313`), using the exact same CSVs (SHA-256 recorded in `distilbert_metadata.json`) as the W2 Logistic Regression and W3 Text CNN baselines.

## Key Findings

- **Primary DistilBERT model selected strictly by Validation Macro-F1:** `logit_adjusted` (`tau = 0.50`, best epoch `2/4`, Val Macro-F1 = **0.4217**, Held-Out Test Macro-F1 = **0.4272**, Test Accuracy = **78.21%**, Test Weighted-F1 = **0.7848**).
- **Progression across model families (Held-Out Test Macro-F1):**
  - Majority (`normal`): `0.1495`
  - W2 Balanced LogReg: `0.3904`
  - W3 Logit-Adjusted Text CNN (`tau=0.50`): `0.4127`
  - **W4–W5 Logit-Adjusted DistilBERT (`tau=0.50`):** **`0.4272`** (**`+0.0145`** over Text CNN, **`+0.0368`** over Balanced LogReg).
- **Direct unweighted comparison:** Unweighted DistilBERT (`0.4177` Test Macro-F1, `82.65%` Accuracy) also beats both Unweighted Text CNN (`0.4097`) and Logit-Adjusted Text CNN (`0.4111`).
- **Imbalance handling ablation (same hyperparameters, only loss changes):**
  - **`unweighted`**: Test Macro-F1 = **0.4177**, Accuracy = **82.65%**, Weighted-F1 = **0.8024**, `blocker` recall = **32.79%**, `critical` recall = **67.19%**.
  - **`balanced`**: Test Macro-F1 = **0.3601**, Accuracy = **56.10%**, Weighted-F1 = **0.6351**, `blocker` recall = **40.98%**, `critical` recall = **75.70%**.
  - **`logit_adjusted`**: Test Macro-F1 = **0.4272**, Accuracy = **78.21%**, Weighted-F1 = **0.7848**, `blocker` recall = **32.79%**, `critical` recall = **73.91%**.
- **Why moderate logit adjustment (`tau = 0.50`) wins over `balanced` and `tau = 1.00`:** Both raw 91:1 inverse-frequency class weighting (`balanced`, Val Macro-F1 `0.3700`) and full prior shifting (`tau = 1.00`, Val Macro-F1 `0.3627`) push too many `normal` reports into minority classes (collapsing precision and dropping accuracy to 56–63%). Moderate logit adjustment (`tau = 0.50`, matching W3 Text CNN) achieves the highest Validation Macro-F1 (`0.4217`) while lifting `critical` recall to **73.91%** on test and preserving **78.21%** overall accuracy.
- Class weights (`balanced`) and train priors (`logit_adjusted`) were computed strictly on `train.csv`; `tau` (`0.40`, `0.50`, `1.00`) and best epochs were selected strictly on `val.csv`. Formal paired-bootstrap 95% CIs and SHAP token-masking faithfulness are scheduled for W6–W7.

## Fine-Tuning Setup

| setting | value |
| --- | --- |
| backbone | `distilbert-base-uncased` (~66M params, WordPiece, uncased) |
| input | `Short Description`, `max_len=64` (covers 99.7% of train titles untruncated) |
| optimizer | AdamW, lr `3e-05`, weight decay `0.01` (no decay on bias/LayerNorm) |
| schedule | linear warmup (6%) + linear decay, `4` epochs, batch `32` |
| regularisation | gradient clipping `1.0`, pre-trained dropout `0.1` |
| model selection | best epoch & `tau` strictly by validation Macro-F1 |

## Variant Summary (Selected Strictly on `val.csv`)

| variant | tau | best_epoch | val_macro_f1 | val_accuracy | train_minutes |
| --- | --- | --- | --- | --- | --- |
| unweighted | — | 4/4 | 0.4020 | 82.36% | 14.1 |
| balanced | — | 4/4 | 0.3700 | 56.40% | 11.3 |
| logit_adjusted | 0.50 | 2/4 | 0.4217 | 77.50% | 10.8 |

## Validation Imbalance & Logit-Adjustment (`tau`) Ablation (`val.csv`)

| config | variant | tau | best_epoch | val_macro_f1 | val_weighted_f1 | val_accuracy | val_blocker_recall | val_critical_recall | val_log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unweighted (tau=0.00) | unweighted | 0.00 | 4/4 | 0.4020 | 0.7995 | 0.8236 | 0.2727 | 0.6682 | 0.6686 |
| balanced (91:1 weights) | balanced | — | 4/4 | 0.3700 | 0.6367 | 0.5640 | 0.4298 | 0.7702 | 1.0953 |
| logit_adj (tau=0.40) | logit_adjusted | 0.40 | 2/4 | 0.4214 | 0.7913 | 0.7985 | 0.3058 | 0.7231 | 0.6502 |
| logit_adj (tau=0.50) | logit_adjusted | 0.50 | 2/4 | 0.4217 | 0.7801 | 0.7750 | 0.3223 | 0.7377 | 0.7076 |
| logit_adj (tau=1.00) | logit_adjusted | 1.00 | 4/4 | 0.3627 | 0.6884 | 0.6267 | 0.4463 | 0.7197 | 1.1128 |

## Overall Performance: Held-Out Test Split (`test.csv`)

| model | macro_f1 | weighted_f1 | accuracy | macro_precision | macro_recall | blocker_recall | critical_recall | blocker_critical_macro_recall | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| majority_normal | 0.1495 | 0.7292 | 0.8130 | 0.1355 | 0.1667 | 0.0000 | 0.0000 | 0.0000 | 0.7524 |
| logreg_unweighted | 0.3810 | 0.7907 | 0.8232 | 0.5008 | 0.3390 | 0.2951 | 0.5566 | 0.4258 | 0.7142 |
| logreg_balanced | 0.3904 | 0.7483 | 0.7276 | 0.3695 | 0.4221 | 0.3689 | 0.6954 | 0.5321 | 0.8254 |
| textcnn_unweighted | 0.4097 | 0.8023 | 0.8284 | 0.4963 | 0.3710 | 0.3115 | 0.6450 | 0.4782 | 0.8262 |
| textcnn_balanced | 0.3892 | 0.7274 | 0.6937 | 0.3718 | 0.4293 | 0.3443 | 0.7380 | 0.5411 | 1.0888 |
| textcnn_logit_adjusted | 0.4127 | 0.7851 | 0.7864 | 0.4166 | 0.4091 | 0.3443 | 0.6853 | 0.5148 | 0.8785 |
| distilbert_unweighted | 0.4177 | 0.8024 | 0.8265 | 0.5070 | 0.3803 | 0.3279 | 0.6719 | 0.4999 | 0.6582 |
| distilbert_balanced | 0.3601 | 0.6351 | 0.5610 | 0.3391 | 0.4821 | 0.4098 | 0.7570 | 0.5834 | 1.0878 |
| distilbert_logit_adjusted | 0.4272 | 0.7848 | 0.7821 | 0.4374 | 0.4299 | 0.3279 | 0.7391 | 0.5335 | 0.6989 |

## Overall Performance: Validation Split (`val.csv`)

| model | macro_f1 | weighted_f1 | accuracy | macro_precision | macro_recall | blocker_recall | critical_recall | blocker_critical_macro_recall | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| majority_normal | 0.1495 | 0.7299 | 0.8135 | 0.1356 | 0.1667 | 0.0000 | 0.0000 | 0.0000 | 0.7508 |
| logreg_unweighted | 0.3786 | 0.7941 | 0.8271 | 0.4952 | 0.3364 | 0.2810 | 0.5639 | 0.4224 | 0.7014 |
| logreg_balanced | 0.3900 | 0.7488 | 0.7265 | 0.3718 | 0.4196 | 0.3802 | 0.7074 | 0.5438 | 0.8244 |
| textcnn_unweighted | 0.4046 | 0.8000 | 0.8256 | 0.4998 | 0.3661 | 0.2975 | 0.6581 | 0.4778 | 0.8246 |
| textcnn_balanced | 0.3901 | 0.7270 | 0.6925 | 0.3755 | 0.4299 | 0.3636 | 0.7433 | 0.5535 | 1.0956 |
| textcnn_logit_adjusted | 0.4043 | 0.7787 | 0.7765 | 0.4061 | 0.4030 | 0.3554 | 0.6771 | 0.5163 | 0.9047 |
| distilbert_unweighted | 0.4020 | 0.7995 | 0.8236 | 0.4859 | 0.3678 | 0.2727 | 0.6682 | 0.4704 | 0.6686 |
| distilbert_balanced | 0.3700 | 0.6367 | 0.5640 | 0.3466 | 0.4973 | 0.4298 | 0.7702 | 0.6000 | 1.0953 |
| distilbert_logit_adjusted | 0.4217 | 0.7801 | 0.7750 | 0.4308 | 0.4278 | 0.3223 | 0.7377 | 0.5300 | 0.7076 |

## Per-Class Performance: Held-Out Test Split (`test.csv`)

### DistilBERT (unweighted)

| severity | support | precision | recall | f1 | predicted_count |
| --- | --- | --- | --- | --- | --- |
| blocker | 122 | 0.7143 | 0.3279 | 0.4494 | 56 |
| critical | 893 | 0.7042 | 0.6719 | 0.6877 | 852 |
| major | 688 | 0.2440 | 0.1323 | 0.1715 | 373 |
| normal | 10,824 | 0.8691 | 0.9419 | 0.9041 | 11,730 |
| minor | 472 | 0.2288 | 0.0742 | 0.1120 | 153 |
| trivial | 314 | 0.2819 | 0.1338 | 0.1814 | 149 |

### DistilBERT (balanced)

| severity | support | precision | recall | f1 | predicted_count |
| --- | --- | --- | --- | --- | --- |
| blocker | 122 | 0.2119 | 0.4098 | 0.2793 | 236 |
| critical | 893 | 0.5395 | 0.7570 | 0.6300 | 1,253 |
| major | 688 | 0.1292 | 0.4622 | 0.2019 | 2,462 |
| normal | 10,824 | 0.9153 | 0.5679 | 0.7009 | 6,716 |
| minor | 472 | 0.0902 | 0.3771 | 0.1456 | 1,973 |
| trivial | 314 | 0.1486 | 0.3185 | 0.2026 | 673 |

### DistilBERT (logit-adjusted (tau=0.50))

| severity | support | precision | recall | f1 | predicted_count |
| --- | --- | --- | --- | --- | --- |
| blocker | 122 | 0.4938 | 0.3279 | 0.3941 | 81 |
| critical | 893 | 0.6509 | 0.7391 | 0.6922 | 1,014 |
| major | 688 | 0.1919 | 0.2747 | 0.2259 | 985 |
| normal | 10,824 | 0.8861 | 0.8677 | 0.8768 | 10,599 |
| minor | 472 | 0.1660 | 0.0932 | 0.1194 | 265 |
| trivial | 314 | 0.2358 | 0.2771 | 0.2548 | 369 |

## Per-Class Performance: Validation Split (`val.csv`)

### DistilBERT (unweighted)

| severity | support | precision | recall | f1 | predicted_count |
| --- | --- | --- | --- | --- | --- |
| blocker | 121 | 0.6346 | 0.2727 | 0.3815 | 52 |
| critical | 892 | 0.7172 | 0.6682 | 0.6918 | 831 |
| major | 688 | 0.2298 | 0.1323 | 0.1679 | 396 |
| normal | 10,827 | 0.8669 | 0.9394 | 0.9017 | 11,733 |
| minor | 468 | 0.2137 | 0.0598 | 0.0935 | 131 |
| trivial | 313 | 0.2530 | 0.1342 | 0.1754 | 166 |

### DistilBERT (balanced)

| severity | support | precision | recall | f1 | predicted_count |
| --- | --- | --- | --- | --- | --- |
| blocker | 121 | 0.2407 | 0.4298 | 0.3086 | 216 |
| critical | 892 | 0.5414 | 0.7702 | 0.6358 | 1,269 |
| major | 688 | 0.1351 | 0.5029 | 0.2129 | 2,562 |
| normal | 10,827 | 0.9161 | 0.5675 | 0.7008 | 6,707 |
| minor | 468 | 0.0887 | 0.3462 | 0.1412 | 1,827 |
| trivial | 313 | 0.1580 | 0.3674 | 0.2209 | 728 |

### DistilBERT (logit-adjusted (tau=0.50))

| severity | support | precision | recall | f1 | predicted_count |
| --- | --- | --- | --- | --- | --- |
| blocker | 121 | 0.4937 | 0.3223 | 0.3900 | 79 |
| critical | 892 | 0.6395 | 0.7377 | 0.6851 | 1,029 |
| major | 688 | 0.1849 | 0.2776 | 0.2220 | 1,033 |
| normal | 10,827 | 0.8856 | 0.8585 | 0.8718 | 10,496 |
| minor | 468 | 0.1705 | 0.0962 | 0.1230 | 264 |
| trivial | 313 | 0.2108 | 0.2748 | 0.2386 | 408 |

## Held-Out Test Performance by Project (DistilBERT (logit-adjusted (tau=0.50)))

| project | records | macro_f1_all6 | macro_f1_present | weighted_f1 | accuracy |
| --- | --- | --- | --- | --- | --- |
| Core | 7,040 | 0.4079 | 0.4079 | 0.8344 | 0.8348 |
| Platform | 2,080 | 0.2931 | 0.2931 | 0.7216 | 0.7183 |
| Firefox | 1,762 | 0.3320 | 0.3320 | 0.7930 | 0.7957 |
| JDT | 881 | 0.2242 | 0.2242 | 0.6892 | 0.6935 |
| CDT | 637 | 0.2474 | 0.2474 | 0.7419 | 0.7363 |
| Thunderbird | 550 | 0.3163 | 0.3163 | 0.6999 | 0.6764 |
| Bugzilla | 363 | 0.3713 | 0.3713 | 0.5109 | 0.5152 |

Full project tables for all DistilBERT variants are saved in `tables/project_metrics.csv`.

## Figures

![model comparison](figures/model_comparison.png)

![per class f1 recall test](figures/per_class_f1_recall_test.png)

![val imbalance ablation](figures/val_imbalance_ablation.png)

![confusion matrices val](figures/confusion_matrices_val.png)

![confusion matrices test](figures/confusion_matrices_test.png)

![training curves](figures/training_curves.png)
