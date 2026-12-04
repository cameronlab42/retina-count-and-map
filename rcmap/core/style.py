"""Central display and analysis settings (the Style panel), in layers.

A value is looked up from the highest layer that has it:
    view  >  retina  >  experiment  >  preset  >  app
'app' starts from RetinaMap's display_defaults.json (saved settings), translated to the new
names below. Each view can pin its own value (e.g. the visual field's 15-degree grid).

Settings that change numbers (smoothing, bin size, tolerances...) are ANALYSIS settings; they are
listed in ANALYSIS_KEYS and written into every exported table.
"""
from __future__ import annotations

import copy
import json
import os

LAYERS = ["app", "preset", "experiment", "retina", "view"]
VIEWS = ["flat", "polar", "visual", "density", "brightness", "coloc", "tiling", "reconstruct"]

# The new settings and their built-in values (used when display_defaults.json lacks them)
BUILTIN = {
    # cell groups (per-group values live under "group.<name>.<key>")
    "groups.dot_size": 2.5, "groups.dot_alpha": 0.8, "groups.dot_colour": "group colour", "groups.dot_edge": False,
    # map
    "map.method": "strain", "map.bandwidth_um": 300.0, "map.bin_um": 300.0, "map.rim_um": 0.0,
    "map.lut": "viridis", "map.reverse": False, "map.levels": 256, "map.range_mode": "auto",
    "map.pmin": 0.0, "map.pmax": 99.0, "map.vmin": None, "map.vmax": None, "map.log": False,
    "map.contours": 0, "map.colorbar": True, "map.cb_label": "cells/mm²", "map.heat_alpha": 0.75,
    "map.show_points": True, "map.points_by_density": False,
    # orientation and guides
    "guides.dorsal_up": True, "guides.mirror": True, "guides.grid_on": True, "guides.grid_step": 30,
    "guides.grid_col": "white", "guides.grid_alpha": 0.45, "guides.grid_labels": True, "guides.label_size": 11.0,
    "guides.poles": True, "guides.rimline": True, "guides.outline": True, "guides.tears": True,
    "guides.tear_lw": 2.0, "guides.seams": False, "guides.seam_col": "red", "guides.od_marker": True,
    "guides.scalebar": False, "guides.sb_len_mm": 1.0, "guides.sb_lw": 3.0, "guides.sb_fs": 10.0,
    "guides.picture": True,
    # figure
    "figure.title": "{retina} - {count}", "figure.w": 8.0, "figure.h": 6.7, "figure.dpi": 300,
    "figure.bg": "transparent", "figure.types": ["png", "pdf"],
    # analyses
    "coloc.tolerance_um": 5.0, "coloc.n_chance": 100,
    "tiling.field_um": 300.0, "tiling.n_random": 99, "tiling.null": "soma_exclusion",
    "stats.edge_margin_um": 0.0, "stats.n_sim": 999,
}

ANALYSIS_KEYS = {"map.method", "map.bandwidth_um", "map.bin_um", "map.rim_um", "coloc.tolerance_um",
                 "coloc.n_chance", "tiling.field_um", "tiling.n_random", "tiling.null", "stats.edge_margin_um",
                 "stats.n_sim"}

# RetinaMap 1.x display_defaults.json key -> (view or None for app-wide, new key, converter)
_num = float
LEGACY = {
    "heat.method": (None, "map.method", str), "heat.bw": (None, "map.bandwidth_um", _num),
    "heat.grid": (None, "map.bin_um", _num), "heat.rim": (None, "map.rim_um", _num),
    "heat.lut": (None, "map.lut", str), "heat.rev": (None, "map.reverse", bool), "heat.nlev": (None, "map.levels", int),
    "heat.scale_mode": (None, "map.range_mode", str), "heat.pmin": (None, "map.pmin", _num),
    "heat.pmax": (None, "map.pmax", _num), "heat.logscale": (None, "map.log", bool),
    "heat.contours": (None, "map.contours", int), "heat.colorbar": (None, "map.colorbar", bool),
    "heat.cb_label": (None, "map.cb_label", str), "heat.heat_alpha": (None, "map.heat_alpha", _num),
    "heat.points": (None, "map.show_points", bool), "heat.dorsal_up": (None, "guides.dorsal_up", bool),
    "heat.grid_on": (None, "guides.grid_on", bool), "heat.grid_step": (None, "guides.grid_step", _num),
    "heat.grid_col": (None, "guides.grid_col", str), "heat.grid_alpha": (None, "guides.grid_alpha", _num),
    "heat.grid_labels": (None, "guides.grid_labels", bool), "heat.label_size": (None, "guides.label_size", _num),
    "heat.poles": (None, "guides.poles", bool), "heat.rimline": (None, "guides.rimline", bool),
    "heat.outline": (None, "guides.outline", bool), "heat.seams": (None, "guides.seams", bool),
    "heat.seam_col": (None, "guides.seam_col", str), "heat.scalebar": (None, "guides.scalebar", bool),
    "heat.sb_len": (None, "guides.sb_len_mm", _num), "heat.sb_lw": (None, "guides.sb_lw", _num),
    "heat.sb_fs": (None, "guides.sb_fs", _num), "heat.pt_size": (None, "groups.dot_size", _num),
    "heat.pt_alpha": (None, "groups.dot_alpha", _num), "heat.w": (None, "figure.w", _num),
    "heat.h": (None, "figure.h", _num), "heat.dpi": (None, "figure.dpi", int), "heat.bg": (None, "figure.bg", str),
    "heat.pt_col": ("density", "groups.dot_colour", str), "heat.underlay": ("density", "guides.picture", bool),
    # reconstruct tab
    "rec.num.cell_size": ("reconstruct", "groups.dot_size", _num), "rec.num.cell_alpha": ("reconstruct", "groups.dot_alpha", _num),
    "rec.num.grid_alpha": ("reconstruct", "guides.grid_alpha", _num), "rec.num.label_size": ("reconstruct", "guides.label_size", _num),
    "rec.num.sb_fs": ("reconstruct", "guides.sb_fs", _num), "rec.num.sb_lw": ("reconstruct", "guides.sb_lw", _num),
    "rec.num.tear_lw": ("reconstruct", "guides.tear_lw", _num), "rec.rv_glab": ("reconstruct", "guides.grid_labels", bool),
    "rec.rv_grid": ("reconstruct", "guides.grid_on", bool), "rec.rv_gstep": ("reconstruct", "guides.grid_step", _num),
    "rec.rv_img": ("reconstruct", "guides.picture", bool), "rec.rv_sb": ("reconstruct", "guides.scalebar", bool),
    "rec.rv_tears": ("reconstruct", "guides.tears", bool),
    # visual field tab
    "vis.grid": ("visual", "guides.grid_on", bool), "vis.grid_labels": ("visual", "guides.grid_labels", bool),
    "vis.grid_step": ("visual", "guides.grid_step", _num), "vis.pt_alpha": ("visual", "groups.dot_alpha", _num),
    "vis.pt_col": ("visual", "groups.dot_colour", str), "vis.pt_size": ("visual", "groups.dot_size", _num),
    "vis.colorbar": ("visual", "map.colorbar", bool), "vis.w": ("visual", "figure.w", _num),
    "vis.h": ("visual", "figure.h", _num), "vis.dpi": ("visual", "figure.dpi", int), "vis.bg": ("visual", "figure.bg", str),
    "vis.tears": ("visual", "guides.tears", bool), "vis.od_marker": ("visual", "guides.od_marker", bool),
}


def legacy_defaults_path():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(os.path.dirname(here)), "retinamap", "display_defaults.json")


def from_legacy(d):
    """RetinaMap display defaults -> (app layer dict, {view: dict}, unmapped legacy dict).
    A tab's value becomes a view pin only when it differs from the app-wide value."""
    app, views, rest = {}, {}, {}
    for k, v in d.items():
        m = LEGACY.get(k)
        if m is None:
            rest[k] = v
            continue
        view, key, conv = m
        try:
            v = conv(v) if v not in ("", None) else None
        except (TypeError, ValueError):
            rest[k] = v
            continue
        if view is None:
            app[key] = v
        else:
            views.setdefault(view, {})[key] = v
    base = dict(BUILTIN, **app)
    for view in list(views):
        views[view] = {k: v for k, v in views[view].items() if base.get(k) != v}
        if not views[view]:
            del views[view]
    return app, views, rest


class Style:
    def __init__(self):
        self.layers = {name: {} for name in LAYERS if name != "view"}
        self.views = {}          # view -> {key: value}
        self.layers["app"] = dict(BUILTIN)
        self.legacy = {}

    @classmethod
    def with_app_defaults(cls, legacy_path=None):
        s = cls()
        p = legacy_path or legacy_defaults_path()
        try:
            with open(p, encoding="utf-8") as fh:
                app, views, rest = from_legacy(json.load(fh))
            s.layers["app"].update(app)
            s.views = views
            s.legacy = rest
        except (OSError, ValueError):
            pass
        return s

    def get(self, key, view=None, group=None):
        if group is not None:
            g = "group.%s.%s" % (group, key.split(".", 1)[1])
            v, _ = self._lookup(g, view)
            if v is not None:
                return v
        v, _ = self._lookup(key, view)
        return v

    def source(self, key, view=None):
        """Which layer a value comes from: 'app', 'preset', 'experiment', 'retina' or 'view:<name>'."""
        return self._lookup(key, view)[1]

    def _lookup(self, key, view):
        if view and key in self.views.get(view, {}):
            return self.views[view][key], "view:" + view
        for layer in reversed(LAYERS[:-1]):
            if key in self.layers[layer]:
                return self.layers[layer][key], layer
        return None, None

    def set(self, key, value, layer="retina", view=None):
        if layer == "view":
            if not view:
                raise ValueError("A view pin needs a view name")
            self.views.setdefault(view, {})[key] = value
        else:
            self.layers[layer][key] = value

    def reset(self, key, layer="retina", view=None):
        (self.views.get(view, {}) if layer == "view" else self.layers[layer]).pop(key, None)

    def differs(self, key, view=None):
        """True when the value shown differs from the layer below it (the dot next to a setting)."""
        v, src = self._lookup(key, view)
        if src in (None, "app"):
            return False
        return v != self.layers["app"].get(key)

    def analysis_settings(self, view=None):
        return {k: self.get(k, view) for k in sorted(ANALYSIS_KEYS)}

    # ---- files: one file per layer (presets are shareable lab files)
    def layer_dict(self, layer):
        if layer == "view":
            return copy.deepcopy(self.views)
        return copy.deepcopy(self.layers[layer])

    def load_layer(self, layer, path):
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        if layer == "view":
            self.views = d
        else:
            self.layers[layer] = d

    def save_layer(self, layer, path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.layer_dict(layer), fh, indent=1)
