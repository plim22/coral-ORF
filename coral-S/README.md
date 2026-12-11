# coral-S

The Cryptic ORf ALgorithm (CORAL) source model estimates how strongly an ORF locus is associated with an observed peptide identification, accounting for how many exclusive peptides the locus could supply. The exported source score, S, can then be added to a peptide presentation model. On the B721 development benchmark, adding S to pooled MHCflurry increased top-50 recovery from 21 to 67 of 452 accepted peptide–assay observations.

## Run the CPU example

Use Python 3.11 or newer. Run these commands from the top of the CORAL checkout.

```bash
cd coral-S
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
coral-s-demo
make test
```

The demo fits a TPM-style source model on 120 synthetic loci, scores a peptide with three occurrences across two source loci, and prints all four MHCflurry ablation scores. It supplies synthetic affinity and processing measurements, so it runs without predictor downloads. For the same locus, changing the opportunity count from one to four changes the modeled probability from $p$ to $1-(1-p)^4$. Its exported S stays fixed.

## The source model

One training row represents one locus. With $n_i$ exclusive peptide opportunities and offset-free linear predictor $\eta_i$, the model is

$$
\Pr(Y_i=1) = 1 - \exp[-n_i\exp(\eta_i)], \qquad
S_i = \frac{\eta_i-\bar{\eta}_{\rm discovery}}{\mathrm{sd}_{\rm discovery}(\eta)}.
$$

The offset lets two loci with the same intrinsic score have different chances of producing an accepted observation. A zero label records that the experiment observed no accepted identification for that locus. The observed-label likelihood uses a ridge penalty on the slopes, with an unpenalized intercept. The fitter uses analytic gradients and checks a second starting point. [Likelihood](src/coral_s/likelihood.py) · [Fit and score](src/coral_s/model.py)

The predictors are a natural cubic spline in log amino-acid length, sequence entropy, cysteine fraction, aromatic fraction, and mean hydropathy. The TPM and density-proxy fits each add their own translation percentile. The sequence-only model fits all coefficients independently using the sequence features alone. For loci with multiple protein sequences, the feature builder takes the median of each descriptor over distinct sequences. Translation percentiles use a fixed catalogue reference with half weight for ties. The historical fit used 141,656 discovery loci, including 2,638 positives. [Feature transforms](src/coral_s/features.py)

```python
from coral_s import fit_source

# Each table has one row per locus. Only discovery needs label and n_exclusive.
# Full models also use expression_percentile on the frozen branch-specific scale.
model = fit_source(discovery, branch="TPM")  # or "density_proxy", "sequence"
s = model.score(new_loci)
probability = model.observation_probability(new_loci, new_loci["n_exclusive"])
```

Required feature columns are `aa_length`, `entropy`, `cys_frac`, `aromatic_frac`, and `gravy`. Supply preassigned discovery rows to `fit_source`. In the research fit, `n_exclusive` counted exclusive 8–14mer opportunities with isoleucine/leucine equivalence. Use `locus_features(members)` with columns `locus_id` and `sequence` to construct the sequence features, and `translation_percentile(values, reference)` on locus-level measurements for the full model. The primary S is unbounded. Full fits also retain the discovery 1st and 99th percentiles for the bounded-score sensitivity. Fitted transforms and coefficients round-trip through `model.to_dict()` and `SourceModel.from_dict(...)`.

## MHCflurry ablations

Each route is one occurrence of a peptide in a compatible source. The with-flanks MHCflurry presentation logit combines allele-specific affinity and route-specific processing. S enters on the logit scale before aggregation. Repeated occurrences first combine within each source. [Scoring, fitting and cutoff implementation](src/coral_s/mhcflurry.py)

| Arm | Source scores | Peptide ranking |
|---|---|---|
| MHCflurry pooled | Annotation-weighted log-sum-exp of route logits plus fitted intercept | Log-sum-exp across sources |
| MHCflurry pooled + S | Same calculation with $\gamma S$ added per source | Log-sum-exp across sources |
| MHCflurry native | Sigmoid of the maximum route logit | Maximum across sources |
| MHCflurry native + S | Sigmoid of the maximum route logit plus $\gamma S$ inside the sigmoid | Maximum across sources |

The B721 integration fit held the MHCflurry slope at one and used unbounded discovery-standardized TPM S. It fitted the pooled intercept at zero source effect, froze the intercept (0.43968), then fitted the source slope (0.51413). The native arms use the predictor's own intercept, and native + S reuses that same source slope. For nomination, all four arms compare the maximum source score with their own calibration cutoff.

```python
from coral_s.mhcflurry import presentation_logit, score_ablations

# One row per occurrence; observation identifies a peptide–assay pair.
routes["presentation_logit"] = presentation_logit(routes.affinity_nm, routes.processing_score)
routes["source_score"] = routes.source.map(scores_by_source)
scores = score_ablations(routes)  # uses the reported B721 integration head
scores.observations.loc["F_pool_S"]  # ranking_score and nomination_score
```

Supply `observation`, `source`, `source_score`, `presentation_logit`, and positive `annotation_weight`. The logit helper uses the MHCflurry 2.2.0 with-flanks coefficients. Existing with-flanks logits can be passed directly. The reported B721 head pairs with the original unbounded TPM source fit. Use the matching source coefficients and catalogue percentile reference when replaying it. To pair a newly fitted S with MHCflurry, or to fit on a separate integration population, call `fit_head(routes, outcomes)` with one outcome per observation ID, indexed by `observation`. Its columns are `label` and `weight_alpha_025`. The historical background weight was $0.25(P/U)/\pi$, where $P$ and $U$ are the full positive and unlabelled population counts and $\pi$ is the background inclusion probability. Positive rows have unit weight. Discovery source parameters stay frozen.

## What adding S changed

B721 used 92 monoallelic assays with 1,448,536 candidate peptide identities per assay. Top-50 recovery counts accepted observations found at 50 candidates per assay. Macro recall averages the 83 assays with accepted positives. Nominations and retention use the separate, nominal 95% calibration operating point.

| B721 arm | Top-50 recovery / 452 | Macro recall@50 | Peptide–assay nominations | Retained / 452 |
|---|---:|---:|---:|---:|
| MHCflurry pooled | 21 | 6.09% | 20,355,039 | 438 |
| MHCflurry pooled + S | 67 | 14.37% | 17,110,287 | 438 |
| MHCflurry native | 34 | 6.63% | 20,348,555 | 438 |
| MHCflurry native + S | 69 | 15.75% | 17,107,627 | 438 |

The paired gain in macro recall was **8.28 percentage points** for pooling (95% interval 4.73–12.27) and **9.12 points** for native scoring (3.43–12.40). At the 95% target both comparisons saved about 3.24 million nominations with the same retained count. At the 99% target both +S arms **increased** nominations, with 451/452 retained across all four arms. These intervals condition on the frozen fits, and B721 had been inspected during development. [Ranking counts](results/b721_ranking.csv) · [Paired intervals](results/b721_paired_ranking_contrasts.csv) · [Nomination and retention counts](results/b721_burden_retention.csv)

The exploratory Ruiz transfer used density-based S with the frozen TPM-trained presentation head. In the pooled comparison, top-50 recovery went from 8 to 9 of 135, while macro recall fell from 6.65% to 6.28%. At the 95% target, nominations fell from 1,561,506 to 1,454,662, with 124/135 retained in each arm. [Ruiz comparison](results/ruiz_union.csv) · [Evidence provenance](results/README.md)
