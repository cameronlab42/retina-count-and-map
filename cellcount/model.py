"""The stain model: settings in µm, the training samples and the random forest."""
from __future__ import annotations

import math
import os
import time

import numpy as np

from . import features as F

CELL, BACKGROUND, OTHER, BETWEEN = 1, 2, 3, 4
# OTHER ("not a cell", v0.6 and older) is trained as background; BETWEEN marks the gaps between touching cells
CLASS_NAMES = {CELL: "Cell", BACKGROUND: "Background", OTHER: "Not a cell (dendrites, debris)", BETWEEN: "Between cells"}
MAX_SAMPLES_PER_CLASS = 60000      # cell pixels
MAX_BACKGROUND_SAMPLES = 100000    # background pixels (more of the big strokes are used)

DEFAULT_SETTINGS = dict(
    stain="",
    cell_um=6.0,          # smallest cell body the model is built for: sets the working pixel size
                          # (cell_um / 8). Fixed once a model has training in it.
    min_diam_um=6.0,      # size filter: smallest cell body
    max_diam_um=25.0,     # largest cell body
    threshold=0.5,        # probability cut-off
    fit_id=0,             # which per-group fit the search used (0 = none)
    min_circ=0.3,         # ImageJ circularity 4*pi*A/P^2
    min_brightness=0.0,   # mean grey value inside the cell (raw image units)
    split_touching=True,
    trim_um=0.0,          # opening radius: trims thin processes off the cell body
    elongated=False,      # long or irregular shapes (cone outer segments): filter by area only
    min_area_um2=1.0,     # long shapes: smallest area
    max_area_um2=25.0,    # long shapes: largest area of a single cell (larger = possible clump)
    cut_long=False,       # long shapes: cut objects larger than the largest area (off: one object = one cell)
)


def area_limits(s):
    """Long-shape mode: (smallest, largest) area in µm². Settings saved before v0.6 had width and
    length limits instead; turn those into the matching areas."""
    if "max_width_um" in s:
        w0, w1 = float(s.get("min_width_um", 0.5)), float(s["max_width_um"])
        ln = float(s.get("max_len_um", 0.0)) or 2 * w1
        return math.pi / 4 * w0 * w0, math.pi / 4 * w1 * ln
    if "min_area_um2" in s and "max_area_um2" in s:
        return float(s["min_area_um2"]), float(s["max_area_um2"])
    return DEFAULT_SETTINGS["min_area_um2"], DEFAULT_SETTINGS["max_area_um2"]


def migrate(s):
    """Fill in settings that an older saved model does not have."""
    if "max_width_um" in s:
        a0, a1 = area_limits(s)
        s["min_area_um2"], s["max_area_um2"] = round(a0, 2), round(a1, 1)
    for k in ("min_width_um", "max_width_um", "max_len_um"):
        s.pop(k, None)
    for k, v in DEFAULT_SETTINGS.items():
        s.setdefault(k, v)
    return s


# what the whole-image search depends on (the other settings are filters applied afterwards)
DETECT_KEYS = ("threshold", "trim_um", "split_touching", "elongated", "cut_long", "cell_um", "fit_id")


def detect_key(s):
    k = [round(float(s.get(q, DEFAULT_SETTINGS[q])), 4) for q in DETECT_KEYS]
    if s.get("elongated") and s.get("cut_long"):
        k.append(round(area_limits(s)[1], 3))
    return k


def work_um_per_px(cell_um, native_um_per_px):
    """Working pixel size: the smallest cell is 8 px across, never finer than the image."""
    return max(float(cell_um) / 8.0, float(native_um_per_px))


class StainModel:
    """Everything that is saved for one stain / cell type."""

    def __init__(self, **settings):
        self.settings = dict(DEFAULT_SETTINGS)
        self.settings.update(settings)
        migrate(self.settings)
        self.X = np.zeros((0, F.N_FEATURES), np.float32)   # samples kept in the model
        self.y = np.zeros((0,), np.uint8)
        self.src = np.zeros((0,), np.int32)                 # which image each sample came from
        self.sources = []                                   # image names
        self.rf = None
        self.path = None
        self.history = []
        self.regions = None                                 # group centres of the tile map it was trained with

    # ---- training ----
    def fit(self, X_extra=None, y_extra=None, n_jobs=-1):
        """Train on the saved samples plus (optionally) the current image's samples."""
        from sklearn.ensemble import RandomForestClassifier
        X, y = self.X, self.y
        if X_extra is not None and len(y_extra):
            X = np.concatenate([X, X_extra]) if len(y) else X_extra
            y = np.concatenate([y, y_extra]) if len(y) else y_extra
        # two classes, as in Ilastik: cell body and everything else ("not a cell" labels from v0.5 and
        # older count as background)
        y = np.where(y == OTHER, BACKGROUND, y).astype(np.uint8)
        if len(y) == 0 or CELL not in y or len(np.unique(y)) < 2:
            self.rf = None
            return False
        # Like Ilastik (VIGRA random forest): 100 full-depth trees, sqrt(features) per split, NO class
        # balancing, so every painted background pixel counts as much as a painted cell pixel. (Up to
        # v0.11 the classes were balanced, which up-weighted the few cell pixels and made background
        # clear more slowly.) settings["balanced"] = True brings the old behaviour back.
        bal = bool(self.settings.get("balanced", False))
        rf = RandomForestClassifier(n_estimators=100, max_depth=20 if bal else None, min_samples_leaf=2 if bal else 1,
                                    max_features="sqrt", n_jobs=n_jobs,
                                    class_weight="balanced_subsample" if bal else None, random_state=0)
        rf.fit(X, y)
        self.rf = rf
        return True

    def predict(self, feats):
        """P(cell) for an (H, W, F) feature block, as uint8 0-255."""
        if self.rf is None:
            return None
        h, w, nf = feats.shape
        p = self.rf.predict_proba(feats.reshape(-1, nf))
        ci = list(self.rf.classes_).index(CELL)
        return np.round(p[:, ci].reshape(h, w) * 255).astype(np.uint8)

    def add_samples(self, X, y, source_name):
        """Keep this image's samples in the model (the 'save top-up' choice)."""
        if source_name in self.sources:
            i = self.sources.index(source_name)
            keep = self.src != i
            self.X, self.y, self.src = self.X[keep], self.y[keep], self.src[keep]
        else:
            self.sources.append(source_name)
            i = len(self.sources) - 1
        self.X = np.concatenate([self.X, X.astype(np.float32)])
        self.y = np.concatenate([self.y, y.astype(np.uint8)])
        self.src = np.concatenate([self.src, np.full(len(y), i, np.int32)])
        self.history.append(dict(when=time.strftime("%Y-%m-%d %H:%M"), image=source_name, samples=int(len(y))))

    def n_images(self):
        return len(set(self.src.tolist()))

    # ---- disk ----
    def save(self, path):
        import joblib
        if self.rf is None and len(self.y):
            self.fit()
        joblib.dump(dict(version=1, settings=self.settings, X=self.X, y=self.y, src=self.src, sources=self.sources,
                         rf=self.rf, history=self.history, features=F.feature_names(), norm="local",
                         regions=getattr(self, "regions", None)), path, compress=3)
        self.path = path

    @classmethod
    def load(cls, path):
        import joblib
        d = joblib.load(path)
        if d.get("features") != F.feature_names():
            raise ValueError("This model was saved by an older version of CellCount, which used fewer features. "
                             "Open an image it was trained on (the painted labels are kept with the image) "
                             "and save the model again.")
        if d.get("norm") != "local":
            raise ValueError("This model was saved by CellCount 0.15 or older. CellCount 1.0 corrects brightness "
                             "locally, so older models do not fit it. Open an image the model was trained on (its painted "
                             "labels are brought over) and save a new model.")
        m = cls(**d["settings"])
        m.regions = d.get("regions")
        m.X, m.y, m.src, m.sources = d["X"], d["y"], d["src"], d["sources"]
        m.rf, m.history = d.get("rf"), d.get("history", [])
        m.path = path
        return m


def subsample(X, y, rng=None, cap=MAX_SAMPLES_PER_CLASS):
    """Limit each class to `cap` samples. For background, half are random and half are the brightest
    background pixels (the ones most like cells: blobs, thick dendrites), so a few bright spots under
    a large background stroke are not lost among millions of dark pixels."""
    rng = rng or np.random.default_rng(0)
    keep = []
    for c in np.unique(y):
        i = np.flatnonzero(y == c)
        ccap = MAX_BACKGROUND_SAMPLES if (c != CELL and cap == MAX_SAMPLES_PER_CLASS) else cap
        if len(i) > ccap:
            if c != CELL and X.shape[1] > 6:
                half = ccap // 2
                bright = i[np.argpartition(X[i, 6], len(i) - half)[len(i) - half:]]   # gauss1.6
                rest = np.setdiff1d(i, bright, assume_unique=True)
                i = np.concatenate([bright, rng.choice(rest, ccap - half, replace=False)])
            else:
                i = rng.choice(i, ccap, replace=False)
        keep.append(i)
    keep = np.sort(np.concatenate(keep)) if keep else np.zeros(0, int)
    return X[keep], y[keep]
