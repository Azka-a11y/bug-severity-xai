# Exploratory Data Analysis: Bug Severity

Analyzed **88,682 source records** without removing or modifying input rows.

## Findings and modeling implications

- `normal` accounts for **81.38%** of valid labels. An always-majority predictor has 81.38% descriptive accuracy and 0.1496 macro F1 across the fixed six labels. These are full-dataset reference values, not held-out scores.
- Largest/smallest observed class ratio: **90.44:1**. Report per-class recall and macro F1; recompute any class weights using training labels only.
- Completeness and label checks found **0** blank texts, **0** missing labels, and **0** unknown labels.
- **437** normalized duplicate-text groups affect **1,099** rows; **662** are repeats after the first occurrence. Keep each group in a single partition to reduce text leakage.
- **46** duplicate-text groups contain multiple nonmissing labels (**139** affected rows). Review them; identical summaries can describe distinct bugs, so automatic relabeling is unsafe.
- Absent expected classes: none.

- The corpus covers **7** project groups. `Core` is largest with **46,916** reports (**52.90%** of all rows). Pooled results may be dominated by this project's language and class mix.

- All observed resolution values are `FIXED`. Performance on other resolution populations cannot be assessed from this sample; review corpus selection before generalizing to newly filed reports.

## Schema and completeness

| column | dtype | nulls | blanks | missing_or_blank_pct | distinct_nonblank |
| --- | --- | --- | --- | --- | --- |
| Project | string | 0 | 0 | 0.00 | 7 |
| Bug ID | string | 0 | 0 | 0.00 | 88416 |
| Severity Label | string | 0 | 0 | 0.00 | 6 |
| Resolution Status | string | 0 | 0 | 0.00 | 1 |
| Short Description | string | 0 | 0 | 0.00 | 88039 |

Nulls and whitespace-only strings are counted separately. CSV fields are loaded as strings and literal values such as `NA` are preserved.

## Labels and imbalance

| severity | records | all_rows_pct | valid_labels_pct | exploratory_balanced_weight |
| --- | --- | --- | --- | --- |
| blocker | 798 | 0.90 | 0.90 | 18.52 |
| critical | 5936 | 6.69 | 6.69 | 2.49 |
| major | 4573 | 5.16 | 5.16 | 3.23 |
| normal | 72170 | 81.38 | 81.38 | 0.20 |
| minor | 3125 | 3.52 | 3.52 | 4.73 |
| trivial | 2080 | 2.35 | 2.35 | 7.11 |

Percentages use either all input rows or only the six valid normalized labels, as named. Exploratory balanced weight = N_valid / (6 × class_count); absent-class weights are undefined. These full-data weights must not be used for training.

### All observed labels

| normalized_label | records | valid | all_rows_pct |
| --- | --- | --- | --- |
| normal | 72170 | True | 81.38 |
| critical | 5936 | True | 6.69 |
| major | 4573 | True | 5.16 |
| minor | 3125 | True | 3.52 |
| trivial | 2080 | True | 2.35 |
| blocker | 798 | True | 0.90 |

## Quality and duplicate checks

| issue | rows | all_rows_pct |
| --- | --- | --- |
| Blank text | 0 | 0.00 |
| Missing label | 0 | 0.00 |
| Unknown label | 0 | 0.00 |
| Exact duplicate rows (excess) | 0 | 0.00 |
| Normalized duplicate text (affected) | 1099 | 1.24 |
| Conflicting text labels (affected) | 139 | 0.16 |
| Nonblank text under 3 words | 1684 | 1.90 |
| Text contains non-ASCII | 257 | 0.29 |

Exact duplicate rows after the first occurrence: **0**. Exact nonblank duplicate texts: **421** groups, **643** repeated rows after the first occurrence.

Quality categories overlap and must not be summed. Non-ASCII text and short summaries are review indicators, not proven defects. Normalized text uses Unicode NFKC, casefolding, whitespace collapsing and trimming; punctuation and numbers remain significant. Blank texts are excluded from duplicate groups. Conflicts count all distinct nonmissing normalized labels, including unknown labels. SHA-256 keys in duplicate tables join to the corresponding exact/normalized hash column in `row_features.csv`; source_record is the one-based parsed data-record position, excluding the header and skipped empty lines.

### Identifier checks

Candidate key: `project, bug_id`. Duplicate key groups: **0**, affected rows: **0**. Missing Bug IDs: **0**; IDs failing positive-integer format: **0**. Rows with repeated Bug ID alone: **532**. IDs may belong to different project namespaces. Candidate-key duplicates exclude incomplete keys; no uniqueness guarantee is assumed.

## Text lengths and input budgets

| severity | feature | count | mean | std | min | p25 | median | p75 | p90 | p95 | p99 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL_NONBLANK | characters | 88682 | 59.16 | 24.58 | 1 | 43.00 | 56.00 | 71.00 | 88.00 | 101.00 | 140.00 | 255 |
| ALL_NONBLANK | words | 88682 | 8.10 | 3.60 | 1 | 6.00 | 8.00 | 10.00 | 13.00 | 15.00 | 19.00 | 55 |
| blocker | characters | 798 | 55.13 | 29.10 | 12 | 34.00 | 48.00 | 66.00 | 91.00 | 103.00 | 169.00 | 213 |
| blocker | words | 798 | 7.72 | 3.74 | 1 | 5.00 | 7.00 | 9.00 | 13.00 | 15.00 | 20.00 | 29 |
| critical | characters | 5936 | 66.93 | 28.84 | 5 | 47.00 | 63.00 | 82.00 | 102.00 | 117.00 | 156.65 | 255 |
| critical | words | 5936 | 7.83 | 3.72 | 1 | 5.00 | 7.00 | 10.00 | 12.50 | 14.00 | 20.00 | 46 |
| major | characters | 4573 | 62.01 | 25.15 | 3 | 45.00 | 59.00 | 74.00 | 91.00 | 105.00 | 151.00 | 236 |
| major | words | 4573 | 8.80 | 3.79 | 1 | 6.00 | 8.00 | 11.00 | 14.00 | 15.00 | 21.00 | 44 |
| normal | characters | 72170 | 58.31 | 24.18 | 1 | 42.00 | 55.00 | 70.00 | 87.00 | 99.00 | 138.00 | 255 |
| normal | words | 72170 | 8.07 | 3.58 | 1 | 6.00 | 8.00 | 10.00 | 13.00 | 14.00 | 19.00 | 41 |
| minor | characters | 3125 | 62.11 | 21.64 | 5 | 48.00 | 60.00 | 75.00 | 89.00 | 99.00 | 125.76 | 242 |
| minor | words | 3125 | 8.68 | 3.61 | 1 | 6.00 | 8.00 | 11.00 | 13.00 | 15.00 | 18.00 | 55 |
| trivial | characters | 2080 | 57.37 | 21.03 | 5 | 42.00 | 55.00 | 70.00 | 84.00 | 94.00 | 115.00 | 201 |
| trivial | words | 2080 | 7.66 | 3.31 | 1 | 5.00 | 7.00 | 10.00 | 12.00 | 14.00 | 17.00 | 27 |

Lengths exclude blank text. Character counts include whitespace; words are whitespace-separated units. The boxplot hides outlier marks for readability; histograms and quantiles retain the full range. Word thresholds below are screening proxies, not WordPiece token counts or measured truncation. Measure the actual DistilBERT tokenizer, including special tokens, on training data before choosing max_length.

| severity | word_threshold | nonblank_rows | rows_above | pct_above |
| --- | --- | --- | --- | --- |
| ALL_NONBLANK | 32 | 88682 | 25 | 0.03 |
| ALL_NONBLANK | 64 | 88682 | 0 | 0.00 |
| ALL_NONBLANK | 128 | 88682 | 0 | 0.00 |
| ALL_NONBLANK | 256 | 88682 | 0 | 0.00 |
| ALL_NONBLANK | 512 | 88682 | 0 | 0.00 |

## Severity by project

| project | blocker | critical | major | normal | minor | trivial |
| --- | --- | --- | --- | --- | --- | --- |
| Core | 243 | 4960 | 1805 | 38184 | 1116 | 608 |
| Platform | 132 | 353 | 1097 | 11277 | 520 | 463 |
| Firefox | 69 | 222 | 548 | 10058 | 442 | 398 |
| JDT | 45 | 110 | 396 | 4740 | 360 | 240 |
| CDT | 38 | 81 | 268 | 3580 | 192 | 69 |
| Thunderbird | 27 | 114 | 240 | 2965 | 185 | 132 |
| Bugzilla | 244 | 96 | 219 | 1366 | 310 | 170 |

Tables include invalid/missing labels so totals reconcile. Plots show row percentages, with group sizes labeled; all groups are retained in exported tables. Group differences describe associations and may reflect sampling or label practices.

## Severity by resolution

| resolution | blocker | critical | major | normal | minor | trivial |
| --- | --- | --- | --- | --- | --- | --- |
| FIXED | 798 | 5936 | 4573 | 72170 | 3125 | 2080 |

Tables include invalid/missing labels so totals reconcile. Plots show row percentages, with group sizes labeled; all groups are retained in exported tables. Group differences describe associations and may reflect sampling or label practices.

## Partition limitations

No source split column is available, so cross-partition overlap cannot be measured yet. Group duplicate texts and repeated bug identities before constructing partitions; verify class coverage after splitting.

## Vocabulary and severity language

### Frequent terms

| term | documents | documents_pct |
| --- | --- | --- |
| not | 9377 | 10.57 |
| when | 7100 | 8.01 |
| crash | 4118 | 4.64 |
| remove | 3008 | 3.39 |
| assertion | 2988 | 3.37 |
| use | 2754 | 3.11 |
| add | 2641 | 2.98 |
| js | 2600 | 2.93 |
| doesn | 2492 | 2.81 |
| new | 2362 | 2.66 |
| failure | 2340 | 2.64 |
| error | 2255 | 2.54 |
| build | 2185 | 2.46 |
| after | 2140 | 2.41 |
| no | 2135 | 2.41 |
| firefox | 1935 | 2.18 |
| test | 1919 | 2.16 |
| page | 1911 | 2.15 |
| code | 1900 | 2.14 |
| view | 1876 | 2.12 |

### Frequent adjacent word pairs

| term | documents | documents_pct |
| --- | --- | --- |
| assertion failure | 1605 | 1.81 |
| org eclipse | 775 | 0.87 |
| not work | 593 | 0.67 |
| doesn work | 547 | 0.62 |
| no longer | 506 | 0.57 |
| clean up | 469 | 0.53 |
| when using | 345 | 0.39 |
| context menu | 344 | 0.39 |
| not working | 324 | 0.37 |
| crash when | 274 | 0.31 |
| mac os | 237 | 0.27 |
| timed out | 234 | 0.26 |
| content assist | 227 | 0.26 |
| test unexpected | 227 | 0.26 |
| js src | 223 | 0.25 |
| remove unused | 223 | 0.25 |
| unexpected fail | 217 | 0.24 |
| location bar | 214 | 0.24 |
| new tab | 210 | 0.24 |
| crash js | 201 | 0.23 |

### Terms enriched within a class

| severity | term | documents | within_class_pct | rest_documents | rest_pct | log2_smoothed_prevalence_ratio |
| --- | --- | --- | --- | --- | --- | --- |
| blocker | advisory | 28 | 3.51 | 1 | 0.00 | 10.64 |
| blocker | announcement | 13 | 1.63 | 4 | 0.00 | 8.26 |
| blocker | bumps | 13 | 1.63 | 5 | 0.01 | 8.00 |
| blocker | notes | 81 | 10.15 | 52 | 0.06 | 7.41 |
| blocker | bugzilla | 171 | 21.43 | 288 | 0.33 | 6.03 |
| critical | incrementalgc | 19 | 0.32 | 0 | 0.00 | 8.12 |
| critical | getnextframe | 14 | 0.24 | 0 | 0.00 | 7.71 |
| critical | nscellmapcolumniterator | 14 | 0.24 | 0 | 0.00 | 7.71 |
| critical | typefailure | 13 | 0.22 | 0 | 0.00 | 7.61 |
| critical | nscachedstyledata | 11 | 0.19 | 0 | 0.00 | 7.39 |
| major | tvt3 | 14 | 0.31 | 5 | 0.01 | 5.52 |
| major | a1pre | 14 | 0.31 | 8 | 0.01 | 4.94 |
| major | hcg | 10 | 0.22 | 7 | 0.01 | 4.66 |
| major | lowering | 15 | 0.33 | 11 | 0.01 | 4.62 |
| major | outofmemoryerror | 7 | 0.15 | 6 | 0.01 | 4.39 |
| normal | telemetry | 107 | 0.15 | 0 | 0.00 | 4.63 |
| normal | mingw | 184 | 0.25 | 1 | 0.01 | 4.40 |
| normal | pb | 89 | 0.12 | 0 | 0.00 | 4.36 |
| normal | webidl | 78 | 0.11 | 0 | 0.00 | 4.18 |
| normal | gcli | 299 | 0.41 | 3 | 0.02 | 4.10 |
| minor | pr_min | 29 | 0.93 | 1 | 0.00 | 8.68 |
| minor | ns_max | 28 | 0.90 | 1 | 0.00 | 8.63 |
| minor | ns_min | 28 | 0.90 | 1 | 0.00 | 8.63 |
| minor | pr_max | 29 | 0.93 | 3 | 0.00 | 7.68 |
| minor | fieldvalues | 6 | 0.19 | 2 | 0.00 | 6.00 |
| trivial | crs | 6 | 0.29 | 0 | 0.00 | 8.19 |
| trivial | promiseflatcstring | 5 | 0.24 | 0 | 0.00 | 7.96 |
| trivial | nits | 7 | 0.34 | 3 | 0.00 | 6.38 |
| trivial | el | 5 | 0.24 | 5 | 0.01 | 5.38 |
| trivial | polishing | 5 | 0.24 | 5 | 0.01 | 5.38 |

Counts are document frequencies (each term counts at most once per report), not raw token occurrences. Terms require at least 5 documents globally or within the relevant class. Lexical tokens match `[a-z][a-z0-9_]+` after casefolding and use the small stop list in the script; non-Latin language coverage is limited. Bigrams retain original adjacency and require both words to survive the stop list. Enrichment compares a class with all other valid classes using log2 of add-one-smoothed document prevalence: ((class_df+1)/(class_docs+2)) / ((rest_df+1)/(rest_docs+2)). These exploratory associations are neither significance tests nor SHAP attributions. Fit any learned vocabulary and feature selection on training data only.

## Matplotlib figures

![severity distribution](figures/severity_distribution.png)

![text length distributions](figures/text_length_distributions.png)

![word lengths by severity](figures/word_lengths_by_severity.png)

![data quality](figures/data_quality.png)

![project severity mix](figures/project_severity_mix.png)

![resolution severity mix](figures/resolution_severity_mix.png)

![top unigrams](figures/top_unigrams.png)

![top bigrams](figures/top_bigrams.png)

![terms by severity](figures/terms_by_severity.png)

## Next preprocessing and evaluation checks

1. Resolve missing/unknown labels and blank texts using documented inclusion rules; retain an audit of exclusions.
2. Review conflicting labels and candidate-key collisions; group repeated identities and normalized texts before splitting.
3. Preserve six-class coverage in partitions where feasible. Compare project-specific and pooled performance to expose domain differences.
4. Measure training-tokenizer lengths, choose an input budget and record actual truncation rates by class.
5. Use training-only weights or resampling, then evaluate macro/weighted F1 and per-class precision/recall on held-out data.
6. Confirm feature availability at triage time. Resolution status may be assigned after triage and should not become a predictor without a timing audit.

## Scope and reproducibility

The source has no configured event timestamp; no time trends, freshness guarantees, or temporal generalization claims are made. Whole-corpus EDA can influence modeling decisions; reserve an untouched final test set for confirmatory evaluation. Duplicate checks do not detect semantic near-duplicates. No rows are cleaned, dropped, relabeled, split, or sampled by this command.

See `metadata.json` for the input SHA-256, execution timestamp, column mapping, package versions, configuration and artifact inventory. All calculations are implemented in `src/explore_data.py`; full tables and row-level audit features accompany this report.
