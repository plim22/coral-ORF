"""Count-independent GENCODE v45 regions used by both sampling and the training loss."""

import numpy as np
import pandas as pd

OTHER, UTR5, EARLY, NONCODING, UTR3, INTERIOR, MIXED = range(7)
REGIONS = (
    "other",
    "utr5",
    "early_cds",
    "noncoding",
    "utr3",
    "interior_cds",
    "mixed_cryptic",
)
TILE_TYPES = (
    "utr5",
    "utr5_and_early",
    "early_cds",
    "noncoding",
    "interior_replay",
    "utr3",
    "other",
)


class Regions:
    def __init__(self, meta, rules):
        self.start = meta.cds_start.to_numpy()
        self.end = meta.cds_end.to_numpy()
        self.length = meta.length.to_numpy()
        self.early_end = np.minimum(self.end, self.start + rules["early_cds_nt"])
        self.noncoding = (
            meta.biotype.isin(rules["noncoding_biotypes"]) & (meta.cds_start < 0)
        ).to_numpy()
        self.rules = rules

    def bases(self, tx, pos):
        label = np.full(pos.shape, OTHER, dtype=np.uint8)
        if self.noncoding[tx]:
            label[:] = NONCODING
        elif self.start[tx] >= 0:
            label[pos < self.start[tx]] = UTR5
            label[(pos >= self.start[tx]) & (pos < self.early_end[tx])] = EARLY
            label[(pos >= self.early_end[tx]) & (pos < self.end[tx])] = INTERIOR
            label[pos >= self.end[tx]] = UTR3
        return label

    def tiles(self, tiles):
        tx, left, width = (tiles[k].to_numpy() for k in ("tx", "left", "owned"))
        right = left + width
        start, end = self.start[tx], self.end[tx]
        if (width <= 0).any() or (right > self.length[tx]).any():
            raise ValueError("Owned interval outside transcript")
        coding = start >= 0
        utr5 = coding & (left < start)
        early = coding & (right > start) & (left < self.early_end[tx])
        noncoding = self.noncoding[tx]
        replay = coding & (left >= self.early_end[tx]) & (right <= end)
        category = np.select(
            (utr5 & early, utr5, early, noncoding, replay, coding & (left >= end)),
            (
                "utr5_and_early",
                "utr5",
                "early_cds",
                "noncoding",
                "interior_replay",
                "utr3",
            ),
            default="other",
        )
        cds_nt = np.maximum(0, np.minimum(right, end) - np.maximum(left, start))
        return pd.DataFrame(
            dict(
                tile_type=pd.Categorical(category, categories=TILE_TYPES),
                draw_weight=np.where(
                    utr5 | early | noncoding, self.rules["cryptic_tile_weight"], 1.0
                ),
                cds_nt=cds_nt,
                start_boundary=coding & (left <= start) & (start < right),
                stop_boundary=coding & (left <= end) & (end < right),
            ),
            index=tiles.index,
        )
