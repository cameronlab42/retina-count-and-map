"""Age table: rim angle (degrees from the optic pole) by age, with the lab's own rows.

Ages are whole postnatal days ("P8") or "Adult". Anything over P64 is Adult. Between table ages the
rim angle is interpolated linearly. Users can add or replace rows; their rows live in
~/.rcmap/ages_user.json and are used exactly like the published ones.
"""
from __future__ import annotations

import json
import os
import re

ADULT_DAYS = 64            # older than this = "Adult"
EYE_OPENING_DAYS = 13      # before this, visual-field views are hidden
ADULT_RIM_DEG = 111.5

_HERE = os.path.dirname(os.path.abspath(__file__))
PUBLISHED_FILE = os.path.join(_HERE, "ages.json")


def user_file():
    return os.path.join(os.path.expanduser("~"), ".rcmap", "ages_user.json")


def parse_age(age):
    """'P8', 'p8', '8', 8, 'P8.5', 'adult', 'Adult', 'P90', None -> days (float) or None.
    Adult (or anything over P64) returns float('inf')."""
    if age is None:
        return None
    if isinstance(age, (int, float)):
        d = float(age)
    else:
        s = str(age).strip().lower()
        if not s:
            return None
        if s in ("adult", "a", "ad"):
            return float("inf")
        m = re.fullmatch(r"p?\s*(\d+(?:\.\d+)?)\s*(?:d|days?)?", s)
        if not m:
            raise ValueError("Age %r not understood: use P0 to P64, or Adult" % age)
        d = float(m.group(1))
    if d < 0:
        raise ValueError("Age cannot be negative")
    return float("inf") if d > ADULT_DAYS else d


def age_label(age):
    d = parse_age(age)
    if d is None:
        return ""
    if d >= ADULT_DAYS:
        return "Adult"
    return "P%g" % d


def is_adult(age):
    d = parse_age(age)
    return d is not None and d >= ADULT_DAYS


def eyes_open(age):
    """True when the age is known and at or after eye opening (P13). Unknown age counts as adult."""
    d = parse_age(age)
    return d is None or d >= EYE_OPENING_DAYS


def _read(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh).get("rows", [])
    except (OSError, ValueError):
        return []


class AgeTable:
    def __init__(self, user_path=None):
        self.user_path = user_path or user_file()
        self.reload()

    def reload(self):
        rows = {}
        for r in _read(PUBLISHED_FILE):
            rows[float(r["age_days"])] = dict(r, user=False)
        for r in _read(self.user_path):
            rows[float(r["age_days"])] = dict(r, user=True)
        self.rows = [rows[k] for k in sorted(rows)]

    def add_user_row(self, age, rim_deg, source="lab measurement"):
        d = parse_age(age)
        if d is None or d == float("inf"):
            raise ValueError("Give an age in days (P0 to P64) for a table row")
        if not 60 <= float(rim_deg) <= 180:
            raise ValueError("Rim angle must be 60 to 180 degrees from the pole")
        user = [r for r in _read(self.user_path) if float(r["age_days"]) != d]
        user.append({"age_days": d, "rim_deg": float(rim_deg), "source": source})
        os.makedirs(os.path.dirname(self.user_path), exist_ok=True)
        with open(self.user_path, "w", encoding="utf-8") as fh:
            json.dump({"rows": sorted(user, key=lambda r: r["age_days"])}, fh, indent=1)
        self.reload()

    def remove_user_row(self, age):
        d = parse_age(age)
        user = [r for r in _read(self.user_path) if float(r["age_days"]) != d]
        with open(self.user_path, "w", encoding="utf-8") as fh:
            json.dump({"rows": user}, fh, indent=1)
        self.reload()

    def rim_angle(self, age):
        """(rim angle in degrees from the pole, how it was found). Unknown age gives the adult value."""
        d = parse_age(age)
        if d is None:
            return ADULT_RIM_DEG, "adult default (no age given)"
        if d >= ADULT_DAYS:
            return ADULT_RIM_DEG, "Adult"
        xs = [r["age_days"] for r in self.rows]
        for r in self.rows:
            if r["age_days"] == d:
                return float(r["rim_deg"]), "P%g from %s" % (d, r.get("source", "table"))
        if d < xs[0]:
            r = self.rows[0]
            return float(r["rim_deg"]), "P%g: before the first table age, using P%g" % (d, r["age_days"])
        for a, b in zip(self.rows, self.rows[1:]):
            if a["age_days"] < d < b["age_days"]:
                t = (d - a["age_days"]) / (b["age_days"] - a["age_days"])
                v = a["rim_deg"] + t * (b["rim_deg"] - a["rim_deg"])
                return round(float(v), 2), "P%g interpolated between P%g and P%g" % (d, a["age_days"], b["age_days"])
        return ADULT_RIM_DEG, "Adult"
