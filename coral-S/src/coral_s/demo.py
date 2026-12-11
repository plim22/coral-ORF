"""Fit an artificial discovery set and score a peptide with two possible sources."""

import json
import numpy as np
import pandas as pd
from .features import locus_features, translation_percentile
from .mhcflurry import B721_HEAD, presentation_logit, score_ablations
from .model import fit_source


def run():
    rng = np.random.default_rng(1701)
    alphabet = list("ACDEFGHIKLMNPQRSTVWY")
    members = pd.DataFrame(
        {
            "locus_id": range(120),
            "sequence": [
                "".join(rng.choice(alphabet, size=n)) for n in rng.integers(10, 85, 120)
            ],
        }
    )
    loci = locus_features(members)
    abundance = rng.lognormal(size=len(loci))
    loci["expression_percentile"] = translation_percentile(abundance, abundance)
    loci["n_exclusive"] = rng.integers(1, 17, len(loci))
    intensity = loci.n_exclusive * np.exp(-4 + 1.4 * loci.expression_percentile)
    loci["label"] = rng.random(len(loci)) < -np.expm1(-intensity)
    model = fit_source(loci, branch="TPM")
    example = loci.iloc[:2]
    source = model.score(example)
    routes = pd.DataFrame(
        {
            "observation": ["peptide-A / assay-1"] * 3,
            "source": ["locus-0", "locus-0", "locus-1"],
            "source_score": source[[0, 0, 1]],
            "presentation_logit": presentation_logit(400.0, [0.2, 0.6, 0.4]),
            "annotation_weight": [0.5, 0.5, 1.0],
        }
    )
    scores = score_ablations(routes, B721_HEAD)
    return {
        "synthetic_training_loci": len(loci),
        "positive_loci": int(loci.label.sum()),
        "source_scores": source.tolist(),
        "locus_0_probability_one_opportunity": model.observation_probability(
            example.iloc[:1], 1
        ).item(),
        "locus_0_probability_four_opportunities": model.observation_probability(
            example.iloc[:1], 4
        ).item(),
        "ranking_scores": scores.observations.ranking_score.droplevel(
            "observation"
        ).to_dict(),
    }


def main():
    print(json.dumps(run(), indent=2))
