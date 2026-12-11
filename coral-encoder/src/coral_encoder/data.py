"""Whole-molecule projection, deterministic masking and transcript-coordinate tiles."""

import ctypes
import json
import numpy as np
import pandas as pd
import torch
from . import _track
from .config import CorpusPaths, SAMPLING
from .regions import Regions

N = 1024
INTERIOR = 720
HALO = 152


def thin_floor(depth):
    c = SAMPLING["training_thinning"]
    return max(c["minimum_fraction"], c["minimum_expected_input_depth_reads"] / depth)


def span_mask(length, seed):
    rng = np.random.default_rng(seed)
    c = SAMPLING["training_mask"]
    lo, hi = c["min_span_nt_inclusive"], c["max_span_nt_inclusive"]
    lower = max(1, int(np.ceil(0.25 * length)))
    upper = max(lower, int(0.35 * length))
    if upper < lo:
        sizes = [
            rng.integers(lower, upper + 1)
        ]  # visible length of an end-truncated span
    else:
        while True:
            sizes = []
            total = 0
            target = rng.integers(lower, upper + 1)
            while total < target:
                size = rng.integers(lo, hi + 1)
                sizes.append(size)
                total += size
                if lower <= total <= upper:
                    break
            if lower <= total <= upper:
                break
    remaining = length - sum(sizes) - len(sizes) + 1
    cuts = np.sort(rng.integers(remaining + 1, size=len(sizes)))
    gaps = np.diff(np.r_[0, cuts])
    mask = np.zeros(length, dtype="u1")
    pos = 0
    for gap, size in zip(gaps, sizes):
        pos += gap
        mask[pos : pos + size] = 1
        pos += size + 1
    return mask


def phase_shuffle(values, host, mask, pos, rng):
    out = values.copy()
    region = np.where(host < 3, 0, host)
    boundaries = np.r_[0, np.flatnonzero(region[1:] != region[:-1]) + 1, len(host)]
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        for frame in range(3):
            ix = np.flatnonzero((pos[a:b] % 3 == frame) & ~mask[a:b]) + a
            out[ix] = rng.permutation(values[ix])
    return out


class Track:
    def __init__(self, p):
        self.classes = np.load(p / "classes.npy", mmap_mode="r")
        self.pointer = np.load(p / "pointers.npy", mmap_mode="r")
        self.kernel = np.ascontiguousarray(np.load(p / "kernels.npy"), dtype=np.float64)
        if (
            self.kernel.ndim != 2
            or self.classes.ndim != 2
            or self.classes.shape[1] != 6
            or self.classes.dtype != np.uint32
        ):
            raise ValueError(
                "Expected six uint32 columns per class and a two-dimensional kernel table"
            )
        if (
            self.pointer.ndim != 1
            or self.pointer.size == 0
            or self.pointer.dtype.kind not in "iu"
            or self.pointer[0] != 0
            or self.pointer[-1] != len(self.classes)
            or np.any(self.pointer[1:] < self.pointer[:-1])
        ):
            raise ValueError("Invalid transcript class pointers")
        self.measure = json.loads((p / "measurement.json").read_text())
        if self.measure.get("track_mode") != "full_compatible_transcript_v2":
            raise ValueError("Full-molecule CP1 track required")
        self.host_mass = np.load(p / "host_mass.npy", mmap_mode="r")


class Corpus:
    def __init__(self, paths: CorpusPaths):
        self.paths = paths
        reference = paths.reference
        meta = pd.read_csv(
            reference / "transcripts.tsv",
            sep="\t",
            usecols=["index", "offset", "length", "cds_start", "cds_end", "biotype"],
        )
        self.regions = Regions(meta, SAMPLING["regions"])
        self.offset = meta.offset.to_numpy()
        self.length = meta.length.to_numpy()
        self.seq = np.memmap(reference / "sequence.u8", mode="r", dtype="u1")
        self.host = np.memmap(reference / "host.u8", mode="r", dtype="u1")
        self.mappable = np.memmap(reference / "mappable.u8", mode="r", dtype="u1")
        if (
            not np.array_equal(meta["index"], np.arange(len(meta)))
            or (self.length <= 0).any()
        ):
            raise ValueError("Expected positive transcript lengths in index order")
        ends = np.cumsum(self.length)
        if not np.array_equal(self.offset, ends - self.length) or not all(
            len(array) == ends[-1] for array in (self.seq, self.host, self.mappable)
        ):
            raise ValueError("Reference arrays and transcript offsets disagree")
        self.tracks = {}
        self.native = ctypes.CDLL(_track.__file__).project_tile
        ptr = ctypes.c_void_p
        self.native.argtypes = [
            ptr,
            ctypes.c_int,
            ptr,
            ctypes.c_int,
            ctypes.c_int,
            ptr,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_uint64,
            ptr,
            ptr,
        ]
        self.native.restype = ctypes.c_int

    def track(self, gsm):
        if gsm not in self.tracks:
            track = Track(self.paths.tracks / gsm)
            if len(track.pointer) != len(self.length) + 1:
                raise ValueError(
                    "Track pointers and reference transcript count disagree"
                )
            self.tracks[gsm] = track
        return self.tracks[gsm]

    def project(self, track, tx, left, size, mask, d, seed):
        if not 0 <= tx < len(self.length) or not 0 <= d <= 1 or size < 0:
            raise ValueError("Invalid transcript, projection size or thinning fraction")
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        if mask.shape != (self.length[tx],):
            raise ValueError("Mask must cover the full transcript")
        a, b = map(int, track.pointer[tx : tx + 2])
        starts = track.classes[a:b, 1]
        # Include every class whose positive support could reach the tile.
        lower, upper = np.searchsorted(
            starts, [max(0, left - track.kernel.shape[1]), max(0, left + size)]
        )
        rows = np.ascontiguousarray(track.classes[a + lower : a + upper])
        raw = np.zeros(size)
        visible = np.zeros(size)
        code = self.native(
            rows.ctypes.data,
            len(rows),
            track.kernel.ctypes.data,
            *track.kernel.shape,
            mask.ctypes.data,
            len(mask),
            left,
            size,
            d,
            int(seed),
            raw.ctypes.data,
            visible.ctypes.data,
        )
        if code:
            raise ValueError(f"Invalid sparse read-class projection ({code})")
        return raw, visible

    def tile(
        self,
        gsm,
        tx,
        owned_start,
        seed,
        d,
        arm="intact",
        pass_id=None,
        mask=None,
        corrupt=True,
    ):
        if not 0 < d <= 1 or arm not in {"intact", "sequence", "shuffle"}:
            raise ValueError("Expected positive thinning and a supported model arm")
        if pass_id is not None and pass_id not in range(4):
            raise ValueError("Inference pass must be in 0..3")
        n = int(self.length[tx])
        left = int(owned_start) - HALO
        pos = np.arange(left, left + N)
        valid = (pos >= 0) & (pos < n)
        if mask is None:
            mask = (
                span_mask(n, seed)
                if pass_id is None
                else ((np.arange(n) // 60) % 4 == pass_id).astype("u1")
            )
        tr = self.track(gsm)
        # Shuffle on the full transcript to keep copies of the same visible
        # position identical across tiles. The other arms only need the halo.
        dropout = np.zeros(n, bool)
        if corrupt and pass_id is None:
            dropout = np.random.default_rng(seed + 13).random(n) < 0.10
        if arm == "shuffle":
            raw, v = self.project(tr, tx, 0, n, mask, d, seed)
            start = self.offset[tx]
            visible = phase_shuffle(
                v,
                self.host[start : start + n],
                mask.astype(bool) | dropout,
                np.arange(n),
                np.random.default_rng(seed + 11),
            )
            raw_tile = np.zeros(N)
            raw_tile[valid] = raw[pos[valid]]
            vtile = np.zeros(N)
            vtile[valid] = visible[pos[valid]]
        else:
            raw_tile, vtile = self.project(tr, tx, left, N, mask, d, seed)
        vtile[valid] *= ~dropout[pos[valid]]
        vtile *= 1e6 / (tr.measure["D"] * d)
        if arm == "sequence":
            vtile.fill(0)
        seq = np.full(N, 4, np.int64)
        host = np.full(N, 4, np.int64)
        hidden = np.zeros(N, bool)
        mapped = np.zeros(N, bool)
        p = pos[valid]
        ix = self.offset[tx] + p
        seq[valid], host[valid] = self.seq[ix], self.host[ix]
        hidden[valid], mapped[valid] = mask[p], self.mappable[ix]
        owned = valid & (pos >= owned_start) & (pos < owned_start + INTERIOR)
        # Consecutive masked runs on an interior define training spans. Mappability
        # holes remove positions from their span's exposure, without splitting it.
        spans = hidden & owned
        ids = np.cumsum(spans & ~np.r_[False, spans[:-1]])
        ids[~(spans & mapped)] = 0
        region = np.zeros(N, dtype=np.uint8)
        region[valid] = self.regions.bases(tx, p)
        return dict(
            region=region,
            seq=seq,
            host=host,
            mask=hidden,
            mapped=mapped,
            valid=valid,
            owned=owned,
            pos=pos,
            count=raw_tile.astype(np.float32),
            visible=np.log1p(vtile).astype(np.float32),
            span=ids,
            B=np.asarray(tr.measure["B"], dtype=np.float32),
            D=np.float32(tr.measure["D"]),
            d=np.float32(d),
        )


def to_device(samples, device):
    return {
        k: torch.as_tensor(np.stack([s[k] for s in samples]), device=device)
        for k in samples[0]
    }
