# CORAL encoder

The Cryptic ORf ALgorithm (CORAL) encoder estimates reading-frame activity along a candidate peptide using sparse ribosome profiling data. A footprint can support several possible ribosome positions. CORAL learns a latent frame distribution, projects it through each library’s measured cleavage pattern, and scores the frame counts the instrument would observe. Its comparator uses the same measurement model with empirical-Bayes priors.

## Try the five-read example

The CPU example requires Linux, Python 3.11+ and a C++17 compiler to build the molecule-projection kernel. Run these commands from the top of the CORAL checkout.

```bash
cd coral-encoder
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[test]"
coral-encoder-demo
```

Five identical reads each assign 25% of their mass to position 719 and 75% to position 721. Masking positions 720–779 hides the whole read across the tile boundary. The demo reports **0 visible mass**, **3.75 masked target mass**, and **[0, 3.75, 1.25]** observed counts in transcript frames 0, 1, and 2. It takes one CPU optimizer step on the synthetic example, runs four-pass inference, and prints the posterior. The fixed counts check the implementation. The fitted numbers below come from the original research runs.

![Pilot method figure showing a spliced transcript, the masked input tracks, frame posterior and cohort roles](docs/method.png)

[All three pilot figures, with captions, PDFs and panel data](docs/pilot/README.md)

## How the model works

The encoder reads sequence, host annotation, mappability, visible footprints and the mask. Four convolution widths (3, 9, 15 and 29 nucleotides) feed four rotary-attention blocks. The network rotates local phase predictions into transcript coordinates so that neighboring tiles agree on what “frame 0” means. In the loss, the library-specific 3 × 3 cleavage matrix maps the predicted frame shares into the observed frame distribution. At inference, the posterior combines these priors with the counts and mappable exposure for the peptide window. [Encoder](src/coral_encoder/model.py) · [Loss](src/coral_encoder/losses.py) · [Method and input format](docs/METHOD.md)

## What passed and what failed

The pilot improved sparse-window frame MSE over empirical Bayes by **0.000706** (encoder minus baseline −0.000706, 95% family-bootstrap interval −0.001254 to −0.000197, 290 families). The audit corrected how fractional read support at the band boundaries was counted. In dense 5′UTR windows the pilot **increased** MSE by 0.000286 across 16 families. That regression recurred in all three follow-up seeds. [Corrected pilot estimate](results/pilot_sparse_corrected.tsv) · [Dense pilot estimates](results/pilot_frame_mse.tsv)

| Stage 2 seed | Cryptic loss, intact minus retrained Shuffle | Dense 5′UTR ΔMSE vs EB | Registered decision |
|---|---:|---:|---|
| 73001 | −0.00578 | +0.000278 | Pass |
| 73002 | +0.00125 | +0.000322 | Fail |
| 73003 | −0.00471 | +0.000235 | Pass |

The rule required all three seeds to pass independently. Seed 73002 missed the decoder comparison, and Stage 2 closed without a model release. Subsequent scoring was exploratory. On the previously inspected B721 development cohort, the standalone pilot recovered **76/452** eligible allele–peptide observations at 50 candidates per allele. The original PRICE2 comparator recovered **92/452**. The confirmed-call PRICE2 comparator in Figure 3 recovered **100/452**. [Pilot recovery and overlap figure](docs/pilot/README.md#figure-3-ligand-recovery-and-overlap) · [Per-seed measurements](results/stage2_seeds.tsv) · [Gate rule and decision](results/README.md) · [B721 counts](results/pilot_b721.tsv)

Two details affect interpretation. The pilot applied dropout after shuffling, so the ordered and shuffled arms could see different total counts. Stage 2 corrected the order. Five HCAEC libraries were withheld from fitting, but contributed 24 of 384 pilot selection rows. Stage 2 also withheld them from weight selection. [Cohort roles](results/cohort_roles.tsv) · [Pilot selection counts](results/pilot_selection.tsv)

## Run the checks

```bash
make test
```

The tests exercise tile-boundary masking, the measurement-aware loss, training and resume, four-pass inference and an independent reference optimizer for the posterior. The optional [pilot checkpoint notes](weights/README.md) identify the original fit.
