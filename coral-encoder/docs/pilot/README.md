# Single-seed encoder pilot

These three figures follow the pilot from a single peptide window to its replicate and ligand-recovery comparisons. The subsequent three-seed study used a separate release rule. [Three-seed evidence](../../results/README.md)

## Figure 1. From footprints to reading-frame activity

![A spliced transcript with masked footprints, window boundaries, posterior frame shares and a cohort-by-stage diagram](../method.png)

The worked example follows a peptide across a 5′UTR splice junction. Each base contributes an encoder prediction from the pass in which it was masked. The posterior combines those predictions with the observed counts at 67 mappable bases. Panel B shows how a downstream in-frame stop shortens the scoring window. Panel C identifies which cohorts contributed to fitting, selection and evaluation. [Vector PDF](Figure_1.pdf) · [Method parameters](source_data/fig1a_method.tsv) · [Footprint tracks](source_data/fig1a_locus.tsv) · [Window geometry](source_data/fig1b_routes.tsv) · [Cohort roles](../../results/cohort_roles.tsv)

## Figure 2. Replicate prediction across read depths

![Pilot frame-error differences, decoder losses, low-expression calibration and HCAEC subset estimates with paired intervals](Figure_2.png)

Negative frame mean squared error differences favour CORAL over cleavage-corrected empirical Bayes. In sparse windows the audited difference was −0.000706 across 290 families. Dense 5′UTR windows showed a regression of +0.000286 across 16 families. The whiskers are 95% intervals from family-component resampling for this one fit. The pilot Shuffle control could change visible read mass during dropout. [Vector PDF](Figure_2.pdf) · [Frame error](source_data/fig2a_frame_error.tsv) · [Decoder loss](source_data/fig2b_decoder.tsv) · [Calibration](source_data/fig2c_calibration.tsv) · [HCAEC subset](source_data/fig2d_holdout.tsv)

## Figure 3. Ligand recovery and overlap

![Route-activity stability under thinning, fixed-budget B721 and Ruiz recovery, and overlap between the pilot and confirmed-call PRICE2](Figure_3.png)

B721 allocated 50 slots per allele in 92 assays. Of 452 eligible assay–peptide pairs, the encoder recovered 76 and confirmed-call PRICE2 recovered 100. They shared 50 detections, with 26 unique to the encoder and 50 unique to confirmed-call PRICE2. The original PRICE2 comparator recovered 92. The Ruiz panels show how thinning affected activity ranks and recovery by cell line. Both cohorts informed scoring development. [Vector PDF](Figure_3.pdf) · [Depth series](source_data/fig3a_depth.tsv) · [Recovery by cohort](source_data/fig3b_recall.tsv) · [Overlap counts](source_data/fig3c_overlap.tsv) · [B721 comparator definitions](../../results/pilot_b721.tsv)
