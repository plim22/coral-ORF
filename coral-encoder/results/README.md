# Evidence behind the reported results

The tables contain aggregate measurements from the frozen research runs. The CPU demo uses synthetic reads.

| File | Origin and interpretation |
|---|---|
| [Corrected pilot sparse MSE](pilot_sparse_corrected.tsv) | Audit table copied from `v3/audit_revision/corrected_gate.tsv`. Reassigning borderline observations from fractional molecule support moved 6,691 in and 364 out of the band. The paired 95% interval resamples families. |
| [Dense pilot MSE](pilot_frame_mse.tsv) | All-family and 5′UTR dense rows of `checkpoint5/runs/default/pilot/mse.tsv` for intact minus Cleavage-EB. Positive means worse frame MSE for the encoder. |
| [Stage 2 training contract](stage2_contract.json) | Original frozen `checkpoint7/contracts/stage2.json`, including the independent per-seed pass rule. |
| [Stage 2 measurements](stage2_seeds.tsv) | One row per seed from `checkpoint7/runs/<seed>/gate/`. Decoder losses use the all-family cryptic gate rows in `decoder.tsv`. Sparse, dense and dense 5′UTR MSE differences come from `mse.tsv`. Minimum calibration scale comes from the arms in `calibration.json`; the recorded decision comes from `gate.json`. |
| [Stage 2 decision](stage2_decision.json) | Original `checkpoint7/runs/gate_summary.json` with per-seed decisions and evidence hashes. |
| [B721 pilot comparison](pilot_b721.tsv) | Hits and eligible counts summed over alleles in `checkpoint6/runs/recall.tsv` for B721, pooled libraries, native_max, B721@50. PRICE2 is the original comparator. PRICE2-call-only is the later confirmed-call comparator. |
| [Cohort roles](cohort_roles.tsv) and [pilot selection counts](pilot_selection.tsv) | Copies of `publication/pilot/source_data/fig1c_cohorts.tsv` and `checkpoint3/runs/validation_summary.tsv`. |

## Three-seed decision

Each seed needed finite decoder and MSE readouts and positive finite activity calibration scales. Its mean cryptic decoder loss had to beat both Shuffle and B3. Its sparse frame ΔMSE against EB had to be below zero, and pooled dense ΔMSE had to be at most 0.0001. Dense 5′UTR was a subgroup readout. All three seeds had to pass individually. The second seed missed the Shuffle comparison. The original closeout recorded no Stage 2 model release. The result test recalculates these comparisons from the included seed table. [Decision test](../tests/test_results.py)
