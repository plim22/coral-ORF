# Cryptic ORf ALgorithm (CORAL)

CORAL models ribosome footprint reading-frame activity (coral-encoder) and locus-level source evidence (coral-S) for non-canonical HLA-I peptide presentation.

| Package | What it estimates | Explore |
|---|---|---|
| [coral-encoder](coral-encoder/README.md) | Reading-frame activity from masked ribosome profiling footprints | [Pilot figures and panel data](coral-encoder/docs/pilot/README.md) · [Three-seed evaluation](coral-encoder/results/README.md) |
| [coral-S](coral-S/README.md) | A locus-level source score from a complementary log-log model that accounts for the number of peptide opportunities | [Four MHCflurry ablations](coral-S/README.md#mhcflurry-ablations) · [Benchmark results](coral-S/README.md#what-adding-s-changed) |

Both packages install independently and include a synthetic CPU demo. On the B721 development benchmark, adding S to MHCflurry increased top-50 recovery from **21 to 67 of 452** accepted peptide–assay pairs with pooled scoring and from **34 to 69** with native scoring. [B721 ranking counts](coral-S/results/b721_ranking.csv)

## Acknowledgments

OpenAI Codex helped assemble and package this public repository.
