# Matched ablation evidence

These aggregate extracts are from the original research runs. The synthetic demo and its unit tests can be run independently of the study cohorts.

| File | Source and unit |
|---|---|
| [B721 ranking](b721_ranking.csv) | Four MHCflurry arms from `mhcflurry_source_ablation_v1_20261101/results/summary/ranking.csv`. Top-K is computed per assay before threshold filtering. `pooled_Z` ranks by total intensity; `max_source_M` is the alternative pooled-arm ranking. |
| [B721 paired differences](b721_paired_ranking_contrasts.csv) | Matched MHCflurry contrasts from `paired_ranking_contrasts.csv` in the same summary. Macro differences and intervals are fractions. Intervals use 2,000 paired protected-component bootstrap draws and condition on frozen fits and thresholds. |
| [B721 nominations](b721_burden_retention.csv) | Four arms from `burden_retention.csv` in the same summary. Each count is taken at its own frozen calibration threshold. Calibration used the positive-score order statistic and a cap of 5% empty known-positive ORFs. |
| [Ruiz transfer](ruiz_union.csv) | Pooled MHCflurry and MHCflurry+S from `ruiz_union_v1_20261103/comparators/report/cohort_metrics.tsv`, all 135 positives, 95% target. Counts sum over three cell lines. Identical retained counts can include different peptide identities. |

The source fit follows `integration_v1_20261030/scripts/source_fit.py`; the separate sequence-only fit follows `sequence_transfer_v1_20261108/src/checkpoints.py` and `model_core.py`. The four presentation arms follow the completed ablation's `src/common.py` and `src/fit.py`. In the B721 experiment, the comparator used 231 integration positives and 2,758,477 sampled unlabelled observations. Discovery, integration, calibration and test had different roles. Directly interpreting a ranking score as a biological presentation probability would require independent validation.
