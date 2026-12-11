"""Versioned model contracts and user-supplied corpus locations."""

import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path


def contract(name):
    resource = files("coral_encoder").joinpath("configs", name + ".json")
    return json.loads(resource.read_text(encoding="utf-8"))


MODEL = contract("model")
SAMPLING = contract("sampling")
FRAME_MAP = contract("frame_map")


@dataclass(frozen=True)
class CorpusPaths:
    """Reference arrays and the parent of the per-library track directories."""

    reference: Path
    tracks: Path

    def __post_init__(self):
        object.__setattr__(self, "reference", Path(self.reference))
        object.__setattr__(self, "tracks", Path(self.tracks))
