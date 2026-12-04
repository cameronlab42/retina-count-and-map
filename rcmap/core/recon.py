"""Reconstruction of one retina onto the eye-cup sphere (RetinaMap's port of Retistruct), and the
re-orientation that lets the dorsal mark, eye and mirror options change AFTER reconstruction.

Why the dorsal mark can move freely: the reconstruction energy does not change when the whole sphere is
turned about the optic pole, and Retistruct only uses the dorsal (or nasal) point to fix that turn. So the
sphere mesh is computed once, and each time it is used it is turned so that the CURRENT dorsal mark sits at
longitude 90 deg (nasal: 0 deg for a right eye, 180 deg for a left eye), then mirrored as the profile says.
Only the outline, tears and rim angle need a new reconstruction ("fingerprint" below).

Files in <retina>/reconstruction/:
    reconstruction.npz    RetinaMap's saved mesh (flat in picture pixels, Y flipped about `offset`)
    reconstruction.json   fingerprint, the frame used and quality numbers
    report.txt            the optimiser's log
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
import tempfile

import numpy as np

from . import importers as I

NPZ = "reconstruction.npz"
META = "reconstruction.json"


def fingerprint(profile, geometry):
    """What the sphere mesh depends on: outline, tears, rim angle and scale (not the dorsal mark, eye or mirrors)."""
    rim, _ = profile.rim_angle()
    d = dict(outline=np.round(np.asarray(geometry.outline, float), 4).tolist(),        # as geometry.json stores it
             tears=[{k: [round(float(c), 4) for c in v] for k, v in sorted(t.items())} for t in geometry.tears],
             rim=round(float(rim), 4), um=round(float(profile.um_per_px or 1.0), 8))
    if geometry.image_size_um is not None and len(geometry.outline) and \
            abs(float(geometry.image_size_um[1]) - float(np.max(np.asarray(geometry.outline, float)[:, 1]))) > 1e-3:
        d["markup_frame"] = 2   # 0.5.6: tears / dorsal were snapped in the wrong frame before; older maps are stale
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def _flip(lam, dv, lr):
    lam = np.asarray(lam, float)
    if dv:
        lam = -lam
    if lr:
        lam = math.pi - lam
    return np.arctan2(np.sin(lam), np.cos(lam))


def _unflip(lam, dv, lr):
    lam = np.asarray(lam, float)
    if lr:
        lam = math.pi - lam
    if dv:
        lam = -lam
    return lam


class Reconstructed:
    """A saved reconstruction plus the frame it was made in. `oriented(project)` gives a RetinaMap
    SavedReconstruction turned and mirrored for the project's current marks, with its cells as groups."""

    def __init__(self, saved, meta):
        self.saved = saved
        self.meta = meta

    # ---- files
    @classmethod
    def load(cls, folder):
        from retinamap.folder import SavedReconstruction
        d = os.path.join(folder, "reconstruction")
        f = os.path.join(d, NPZ)
        if not os.path.exists(f):
            return None
        meta = {}
        try:
            with open(os.path.join(d, META), encoding="utf-8") as fh:
                meta = json.load(fh)
        except (OSError, ValueError):
            pass
        return cls(SavedReconstruction.load(f, folder=d), meta)

    def stale(self, project):
        """'' when up to date, else the reason a new reconstruction is needed."""
        if self.meta.get("fingerprint") != fingerprint(project.profile, project.geometry):
            return "The outline, tears, rim angle or scale changed since this reconstruction."
        return ""

    @property
    def eL(self):
        return math.sqrt(max(self.saved.E_l, 0.0))

    # ---- frame conversions
    def to_flat(self, xy_um):
        """Picture micrometres (Y down) -> the saved mesh's flat frame (pixels, Y up about `offset`)."""
        um = float(self.meta.get("um_per_px") or self.saved.scale or 1.0)
        q = np.asarray(xy_um, float).reshape(-1, 2) / um
        return np.c_[q[:, 0], self.saved.offset - q[:, 1]]

    def flat_to_sphere(self, flat):
        """Flat-frame points -> (phi, lam) in the SAVED frame; NaN outside the outline. Points just outside
        (e.g. a mark on the outline) take the nearest mesh point."""
        from retinamap.reconstruct import locate_in_mesh, sph2cart, cart2sph
        s = self.saved
        flat = np.atleast_2d(np.asarray(flat, float))
        phi = np.full(len(flat), np.nan)
        lam = np.full(len(flat), np.nan)
        if not len(flat):
            return phi, lam
        tri, bary = locate_in_mesh(s.mesh_P, s.mesh_T, flat)
        ok = tri >= 0
        if ok.any():
            U = sph2cart(s.mesh_phi, s.mesh_lam, 1.0)
            Tk = s.mesh_T[tri[ok]]
            C = bary[ok, 0:1] * U[Tk[:, 0]] + bary[ok, 1:2] * U[Tk[:, 1]] + bary[ok, 2:3] * U[Tk[:, 2]]
            p, l = cart2sph(C)
            phi[ok], lam[ok] = p, l
        return phi, lam

    def mark_lambda(self, xy_um):
        """Saved-frame longitude of a mark on (or near) the outline: nearest mesh point."""
        q = self.to_flat([xy_um])[0]
        k = int(np.argmin(np.sum((self.saved.mesh_P - q) ** 2, axis=1)))
        return float(self.saved.mesh_lam[k])

    def rotation(self, profile, geometry):
        """Turn (radians, in Retistruct's unmirrored frame) that brings the current dorsal/nasal mark to its place."""
        dv0, lr0 = self.meta.get("mirror_dv", False), self.meta.get("mirror_lr", False)
        if geometry.dorsal is not None:
            mark, target = geometry.dorsal, math.pi / 2
        elif geometry.nasal is not None:
            mark, target = geometry.nasal, (0.0 if (profile.eye or "Right") == "Right" else math.pi)
        else:
            return 0.0
        raw = float(_unflip(self.mark_lambda(mark), dv0, lr0))
        return target - raw

    def relam(self, lam, d, dv, lr):
        dv0, lr0 = self.meta.get("mirror_dv", False), self.meta.get("mirror_lr", False)
        return _flip(_unflip(lam, dv0, lr0) + d, dv, lr)

    def oriented(self, project, counts=None, colours=None):
        """SavedReconstruction for the project's current dorsal mark, eye and mirrors, with one group per count."""
        pr, g = project.profile, project.geometry
        s = copy.copy(self.saved)
        dv, lr = bool(pr.mirror_dv), bool(pr.mirror_lr)
        d = self.rotation(pr, g)
        f = lambda lam: self.relam(lam, d, dv, lr)
        s.mesh_lam = f(self.saved.mesh_lam)
        s.sph_lam = f(self.saved.sph_lam)
        s.seams = [(p, f(l)) for p, l in self.saved.seams]
        s.DVflip, s.LRflip = dv, lr
        s.side = pr.eye or "Right"
        s.i0_name = "Dorsal" if g.dorsal is not None else ("Nasal" if g.nasal is not None else self.saved.i0_name)
        s.rotation_deg = math.degrees(d)
        cells = project.cells
        names = counts if counts is not None else cells.counts()
        colours = colours or {}
        palette = ["red", "green", "blue", "magenta", "cyan", "orange", "yellow", "purple"]
        groups = []
        for i, name in enumerate(names):
            m = cells.select(name)
            xy = cells.xy(m)
            flat = self.to_flat(xy) if len(xy) else np.zeros((0, 2))
            phi, lam = self.flat_to_sphere(flat)
            ok = np.isfinite(lam)
            lam[ok] = f(lam[ok])
            groups.append(dict(name=name, colour=colours.get(name, palette[i % len(palette)]), flat=flat, phi=phi, lam=lam,
                               tri=np.where(np.isfinite(phi), 0, -1)))
        s.groups = groups
        s.od_flat = None
        if g.od is not None:
            s.od_flat = self.to_flat([[g.od["x"], g.od["y"]]])[0]
        return s


def can_reconstruct(project):
    """List of problems that stop a reconstruction (empty = ready)."""
    g, pr = project.geometry, project.profile
    if len(g.outline) < 4:
        return ["Draw the outline first (step 1)."]
    out = list(g.check())
    if not pr.um_per_px:
        out.append("Set the scale (µm per pixel) in step 1.")
    return out


def run(project, progress=None, should_stop=None, report=None):
    """Reconstruct the project's retina; saves into <retina>/reconstruction and returns a Reconstructed."""
    from retinamap.folder import run_reconstruction
    from retinamap.reconstruct import RetistructError
    progress = progress or (lambda msg, frac: None)
    log = []

    def rep(msg):
        log.append(str(msg))
        if report:
            report(msg)
    probs = can_reconstruct(project)
    if probs:
        raise RetistructError(" ".join(probs))
    pr, g = project.profile, project.geometry
    tmp = tempfile.mkdtemp(prefix="rcmap_recon_")
    try:
        # cells are mapped later from cells.csv, so the working folder holds none
        from .cells import CellTable
        work = os.path.join(tmp, "folder")
        I.to_retistruct(pr, g, CellTable(0), work, counts=[])
        progress("Reconstructing", 0.01)
        ds, r, saved = run_reconstruction(work, report=rep, save=False,
                                          progress=lambda frac, msg: progress("Reconstructing: " + msg, frac),
                                          should_stop=should_stop)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out = project.path("reconstruction")
    os.makedirs(out, exist_ok=True)
    saved.save(os.path.join(out, NPZ))
    rim, _ = pr.rim_angle()
    meta = dict(fingerprint=fingerprint(pr, g), um_per_px=float(pr.um_per_px or 1.0), offset=float(saved.offset),
                mirror_dv=bool(pr.mirror_dv), mirror_lr=bool(pr.mirror_lr), eye=pr.eye or "Right",
                rim_deg=float(rim), eL=math.sqrt(max(r.E_l, 0.0)), flipped=int(r.nflip), R_um=float(r.R * 1.0),
                mark="Dorsal" if g.dorsal is not None else "Nasal")
    with open(os.path.join(out, META), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    with open(os.path.join(out, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write("Reconstruction (RetinaMap port of Retistruct 0.8.2)\nRim angle: %.2f deg from the pole\n"
                 "Deformation eL: %.5f\nFlipped triangles: %d\n\n" % (rim, meta["eL"], meta["flipped"]))
        fh.write("\n".join(log))
    return Reconstructed.load(project.folder)
