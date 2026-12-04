"""The retina profile: everything about one retina that is entered once and read by every step.

Each value remembers where it came from ("from CZI metadata", "typed", "RetinaMap markup.csv"), so a
wrong value can be traced. Saved as retina.json in the retina folder.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from dataclasses import dataclass, field, asdict

from . import ages as A

FIELDS = ["name", "animal_id", "strain", "sex", "age", "eye", "mirror_lr", "mirror_dv", "um_per_px",
          "rim_deg", "rim_full_deg", "image_path", "channels", "counts", "notes"]


@dataclass
class RetinaProfile:
    name: str = ""
    animal_id: str = ""
    strain: str = ""
    sex: str = ""
    age: str = ""                  # "P8", "Adult" or "" (unknown)
    eye: str = ""                  # "Left", "Right" or ""
    mirror_lr: bool = False        # picture is a left-right mirror image (e.g. inverted microscope)
    mirror_dv: bool = False        # picture is upside down (Retistruct DVflip)
    um_per_px: float | None = None # micrometres per pixel of the picture the coordinates came from
    rim_deg: float | None = None   # rim angle from the optic pole; None = from age
    rim_full_deg: float | None = None  # whole eye's rim angle when periphery is missing
    image_path: str = ""
    channels: list = field(default_factory=list)   # channel names, in file order
    counts: list = field(default_factory=list)     # [{"name":..., "channel": index or None}]; 0, 1 or more per channel
    notes: str = ""
    sources: dict = field(default_factory=dict)    # field -> where the value came from
    app_version: str = ""

    # ---- values with provenance
    def set(self, key, value, source="typed"):
        if key not in FIELDS:
            raise KeyError(key)
        setattr(self, key, value)
        stamp = _dt.date.today().isoformat()
        self.sources[key] = "%s (%s)" % (source, stamp)

    def source(self, key):
        return self.sources.get(key, "")

    # ---- derived
    def rim_angle(self, table=None):
        """(rim angle from the pole, explanation). A typed rim angle wins over the age table."""
        if self.rim_deg is not None:
            return float(self.rim_deg), self.source("rim_deg") or "typed"
        return (table or A.AgeTable()).rim_angle(self.age or None)

    def adult(self):
        return A.is_adult(self.age) if self.age else True

    def eyes_open(self):
        return A.eyes_open(self.age or None)

    def counts_for_channel(self, ch):
        return [c["name"] for c in self.counts if c.get("channel") == ch]

    def add_count(self, name, channel=None):
        if any(c["name"] == name for c in self.counts):
            raise ValueError("There is already a count called %s" % name)
        self.counts.append({"name": name, "channel": channel})

    # ---- file
    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def save(self, path):
        from .. import __version__
        self.app_version = __version__
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=1)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))
