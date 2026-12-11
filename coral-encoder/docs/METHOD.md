# From footprints to frame activity

CORAL takes prepared transcript-coordinate Ribo-seq tracks and a zero-based, half-open peptide window. This package contains the encoder, empirical comparators, training loop and window inference. Alignment, track preparation, cohort construction and immunopeptidome ranking belong to the original research workflow.

## Inputs and training populations

The reference used GENCODE v45. The pilot admitted 67 of 77 screened libraries from Chothani and Gillen. The five HCAEC libraries were reserved from training and posterior calibration. This left 62 fitting libraries in 47 preparation groups. Related gene families were assigned together to train, select, calibrate or gate partitions. HCAEC appeared in pilot checkpoint selection and was excluded from Stage 2 selection. [Cohort roles](../results/cohort_roles.tsv)

| Input to `CorpusPaths` | Prepared files |
|---|---|
| `reference` | `transcripts.tsv` with index, offset, length, cds_start, cds_end and biotype, in contiguous transcript-index order. Concatenated byte arrays `sequence.u8` (A/C/G/T/unknown = 0–4), `host.u8` (CDS phase 0–2, upstream 3, remaining bases 4), and `mappable.u8` (0/1). |
| `tracks` | One directory per library. `classes.npy` contains six uint32 columns in transcript/start order (transcript, start, kernel index, copies, compatible isoform count, class ID). `pointers.npy` delimits the rows per transcript. `kernels.npy` holds the offset weights, `host_mass.npy` the transcript totals. `measurement.json` supplies eligible library depth `D`, the 3 × 3 matrix `B` and track mode `full_compatible_transcript_v2`. |

The demo writes a complete example of this format into a temporary directory. [Example writer](../src/coral_encoder/demo.py)

## Masking and learning

Each 1,024-nt tile owns a 720-nt interior and carries a 152-nt halo on either side. Whole-molecule thinning reduces visible coverage. If any positive-weight position of a molecule touches a mask, the complete molecule is hidden from the input, including its contribution across a tile seam. The target retains unthinned counts. Random spans supervise training. Four globally aligned passes over 60-nt blocks supply inference predictions for uniquely owned positions.

Four parallel convolution widths feed four attention blocks. The output layer predicts a positive density, three frame shares, and a within-frame shape score per base. The loss averages frame shares over the mappable sites of each supervised span. Rows of the library matrix B index observed frames and columns index latent frames. Multiplying B by the latent shares gives the distribution scored against observed frame counts. A second cross-entropy fits the relative positions within supported frames. A negative-binomial loss scores total molecule mass using library depth and mappable length as exposure. Zero-count spans still supervise density. Training accumulates the weighted loss over microbatches and divides the gradient by the total number of supervised spans in the effective batch. [Model contract](../src/coral_encoder/configs/model.json) · [Sampling contract](../src/coral_encoder/configs/sampling.json)

Cleavage-EB fits region-specific frame priors by EM using each contributing library’s B. B3 also uses visible counts and codon context. The sequence-only and Shuffle neural controls are separately trained arms. The current data loader applies common dropout before selecting Shuffle permutation candidates, as in Stage 2. Historical pilot Shuffle weights were trained with the earlier masking order. [Empirical comparators](../src/coral_encoder/baseline.py)

## Using prepared data

`coral-encoder-train --help` lists training arguments. Supply the training draw schedule in TSV with columns `gsm, tx, left, seed, d` (library, transcript index, owned start, mask seed, thinning fraction). Supply a selection TSV with the same columns plus `a, b, region` for the masked route interval and label. Both `utr5` and `shifted` regions contribute to selection. A selection table with a `split` column is filtered to `select`. Parquet inputs require the `parquet` package extra. Split construction and the independent selection of families and libraries happen before training.

```bash
coral-encoder-train --reference reference --tracks tracks \
  --schedule train.tsv --selection select.tsv --output runs/intact \
  --arm intact --dispersion 0.25 --amplitude-weight 0.28163157518973486
```

The example loss parameters are the pilot fit. For a new corpus, call `fit_baselines(corpus, training_draws)` to obtain the empirical comparator, dispersion and magnitude weight from training draws. The trainer retains the earliest minimum selection loss. Repeating the command against the same output resumes from an atomic checkpoint after checking hashes of the inputs. Supply a different output directory for another arm. The packaged loop supports CPU and CUDA. The original pilot used 25,000 updates with effective batch 64 on an H200. Stage 2 used 30,000 updates per arm with a revised sampling schedule. The synthetic example checks software behavior independently of either training run.

## Window inference

`predict_window` takes an eval-mode encoder, library, transcript, peptide start, peptide end and scoring end. The original scoring window extended up to 45 nt beyond the peptide and excluded the first in-frame stop. Callers supply the resolved scoring end. Each base contributes a prediction from the pass in which it is hidden. Molecules at other bases of the same route can still influence that prior. For a window with no mappable bases the peptide supplies a prior at zero exposure.

The rate update is `(observed mass + κ × scaled prior density) / (exposure + κ)`. The frame update uses a float64 Newton solve on the three-frame simplex. Subtracting the minimum frame share from each share removes the unphased floor. Multiplication by posterior density gives per-frame activity in CPM/nt. Sequence-only uses the calibrated prior alone. The intact pilot used κ = 500, frame prior mass 5 and density scale 0.9065017194. [Inference](../src/coral_encoder/inference.py) · [Posterior contract](../src/coral_encoder/configs/frame_map.json)

The pilot and follow-up were evaluated against a separate preparation on gate families. The dense 5′UTR regression persisted, and the follow-up rule failed. Ranking experiments on B721 and Ruiz were development analyses. The planned Kowar transfer yielded zero eligible positives under its registered endpoints, leaving recall undefined. [Evaluation tables and decision](../results/README.md)
