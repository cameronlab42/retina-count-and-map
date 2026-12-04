"""
Reading and writing Retistruct-style CSV folders, so that folders made here still open in
Retistruct and folders made in Retistruct open here.

Folder contents (all coordinates in image pixels, origin at the top-left as in ImageJ):
  outline.csv     "X","Y"            the tissue outline, in order
  datapoints.csv  "<group>","<colour>" [ "<group2>","<colour2>" ...]   cell positions, two columns per group
  scale.csv       "XY","Z"           micrometres per pixel (Z is unused; write 1)
  image.png       optional picture, same pixel size as the coordinates
  pictures/*.png  optional other pictures of the same flat-mount on the same pixel grid (e.g. one per
                  channel and an overlay, written by CellCount); picture.txt names the one shown
  markup.csv      "iD","iN","phi0","iOD","DVflip","side"   (written by the markup step)
  T.csv           "V0","VB","VF"     tears, as 1-based indices into P.csv
  C.csv           "VF0","VF1","VB1","VB0"  (full cuts; not used for single outlines)
  P.csv           "X","Y"            the outline points the indices refer to (Y flipped, as Retistruct)
  od.csv          optional optic disc outline, "X","Y" (RetinaMap writes a small circle round the clicked
                  centre; its mean is used as the optic disc position)
Reconstruction results written by this app:
  reconstruction.npz, cells_spherical.csv, reconstruction_report.txt
"""
from __future__ import annotations

import csv
import io
import json
import math
import os

import numpy as np

from .reconstruct import RetinalOutline, Reconstruction, RetistructError, NA

MAX_DISPLAY_PIXELS = 4000
# Default rim angle: adult mouse retina, rim 111.5 deg from the optic pole = latitude (Retistruct phi0) 21.5 deg
DEFAULT_RIM_FROM_POLE_DEG = 111.5
DEFAULT_PHI0_DEG = DEFAULT_RIM_FROM_POLE_DEG - 90.0  # images are downsampled to at most this many pixels on the long side for display


def _read_csv_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        text = fh.read()
    dialect = "excel-tab" if ("\t" in text.splitlines()[0] if text else False) else "excel"
    return list(csv.reader(io.StringIO(text), dialect=dialect))


def _num(s):
    try:
        v = float(s)
        return v
    except (TypeError, ValueError):
        return math.nan


def read_xy_csv(path):
    rows = _read_csv_rows(path)
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        raise RetistructError("%s is empty" % os.path.basename(path))
    start = 0
    if any(math.isnan(_num(c)) for c in rows[0][:2]):
        start = 1
    pts = [(_num(r[0]), _num(r[1])) for r in rows[start:] if len(r) >= 2]
    P = np.array([p for p in pts if not (math.isnan(p[0]) or math.isnan(p[1]))], float)
    return P


def read_scale(folder):
    f = os.path.join(folder, "scale.csv")
    if not os.path.exists(f):
        return None
    rows = _read_csv_rows(f)
    if len(rows) < 2:
        return None
    hdr = [h.strip() for h in rows[0]]
    vals = rows[1]
    for key in ("XY", "Scale"):
        if key in hdr:
            v = _num(vals[hdr.index(key)])
            return v if np.isfinite(v) and v > 0 else None
    v = _num(vals[0])
    return v if np.isfinite(v) and v > 0 else None


def read_datapoints(folder):
    """Return an ordered dict-like list of (name, colour, Nx2 array) from datapoints.csv."""
    f = os.path.join(folder, "datapoints.csv")
    out = []
    if not os.path.exists(f):
        return out
    rows = _read_csv_rows(f)
    if not rows:
        return out
    hdr = rows[0]
    for c in range(0, len(hdr) - 1, 2):
        name = hdr[c].strip() or "cells"
        col = hdr[c + 1].strip() or "orange"
        pts = []
        for r in rows[1:]:
            if len(r) > c + 1:
                x, y = _num(r[c]), _num(r[c + 1])
                if np.isfinite(x) and np.isfinite(y):
                    pts.append((x, y))
        out.append((name, col, np.array(pts, float).reshape(-1, 2)))
    return out


PICTURE_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def list_pictures(folder):
    """Pictures this folder can show, as paths relative to the folder: image.png first, then pictures/."""
    out = []
    if os.path.exists(os.path.join(folder, "image.png")):
        out.append("image.png")
    d = os.path.join(folder, "pictures")
    if os.path.isdir(d):
        out += ["pictures/" + n for n in sorted(os.listdir(d), key=str.lower)
                if n.lower().endswith(PICTURE_EXT) and not n.startswith(".")]
    return out


def picture_choice(folder):
    """The picture chosen for display (relative path), image.png when none was chosen."""
    try:
        with open(os.path.join(folder, "picture.txt"), encoding="utf-8") as fh:
            rel = fh.read().strip().replace("\\", "/")
        if rel and os.path.exists(os.path.join(folder, rel)):
            return rel
    except OSError:
        pass
    return "image.png"


def set_picture_choice(folder, rel):
    p = os.path.join(folder, "picture.txt")
    if not rel or rel == "image.png":
        if os.path.exists(p):
            os.remove(p)
        return
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(rel + "\n")


def picture_file(folder):
    """Full path of the picture to show (all pictures share image.png's pixel grid)."""
    return os.path.join(folder, picture_choice(folder))


def image_size(folder):
    f = os.path.join(folder, "image.png")
    if not os.path.exists(f):
        return None
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(f) as im:
        return im.size  # (width, height)


def load_display_image(folder, max_side=MAX_DISPLAY_PIXELS):
    """Load the chosen picture (image.png unless another was chosen) downsampled for display.
    Returns (array, full_width, full_height) or None."""
    f = picture_file(folder)
    if not os.path.exists(f):
        return None
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(f) as im:
        W, H = im.size
        im.draft("RGB", (max_side, max_side))
        if im.mode not in ("RGB", "L", "RGBA"):
            im = im.convert("RGB")
        s = max(W, H) / max_side
        if s > 1:
            im = im.resize((max(1, int(W / s)), max(1, int(H / s))))
        arr = np.asarray(im)
    if f != os.path.join(folder, "image.png"):
        ref = image_size(folder)          # a scaled copy of the same framing: use the main picture's grid
        if ref is not None:
            W, H = ref
    return arr, W, H


class Dataset:
    """A Retistruct-style folder loaded into memory."""

    def __init__(self, folder, report=print):
        self.folder = folder
        self.report = report
        f = os.path.join(folder, "outline.csv")
        if not os.path.exists(f):
            raise RetistructError("No outline.csv in %s" % folder)
        raw = read_xy_csv(f)
        if len(raw) < 4:
            raise RetistructError("outline.csv has fewer than 4 points")
        self.scale = read_scale(folder)
        if self.scale is None:
            report("Warning: no scale.csv found - distances will be in pixels and densities cannot be computed.")
        sz = image_size(folder)
        self.image_wh = sz
        # Retistruct flips Y about the image height (or the outline's max Y when there is no image)
        self.offset = float(sz[1]) if sz is not None else float(np.max(raw[:, 1]))
        # P.csv (the markup's outline, Y flipped) may have been flipped about a picture height that this folder
        # has no image.png for (Retina Count and Map writes such folders). When P.csv matches outline.csv point
        # for point, use the offset it was written with, or every tear / dorsal index snaps to the wrong point.
        fP = os.path.join(folder, "P.csv")
        if os.path.exists(fP):
            try:
                Pm = read_xy_csv(fP)
                if len(Pm) == len(raw) and np.allclose(Pm[:, 0], raw[:, 0], atol=1e-4):
                    offs = Pm[:, 1] + raw[:, 1]
                    if np.ptp(offs) < 1e-3 * max(1.0, abs(float(np.median(offs)))):
                        self.offset = float(np.median(offs))
            except Exception:
                pass
        self.outline_raw = raw
        Pin = raw.copy()
        Pin[:, 1] = self.offset - Pin[:, 1]
        self.outline_in = Pin
        self.groups = []
        for name, col, pts in read_datapoints(folder):
            q = pts.copy()
            if len(q):
                q[:, 1] = self.offset - q[:, 1]
            self.groups.append((name, col, q))
        self.od = None
        fod = os.path.join(folder, "od.csv")
        if os.path.exists(fod):
            q = read_xy_csv(fod)
            q[:, 1] = self.offset - q[:, 1]
            self.od = q
        self.keep_pts = self._markup_points(folder, Pin)
        self.ol = RetinalOutline(Pin, scale=self.scale, report=report, keep=self.keep_pts)
        self.ol.phi0 = DEFAULT_PHI0_DEG * math.pi / 180
        self.rim_full = None  # whole eye's rim angle (deg from pole) for visual space, if periphery is missing
        self.markup_loaded = self.read_markup()

    @staticmethod
    def _markup_points(folder, Pin):
        """Outline points used by the markup (tears, dorsal/nasal), in the flipped frame, so simplifying the
        outline keeps them."""
        Pf = os.path.join(folder, "P.csv")
        try:
            P_old = read_xy_csv(Pf) if os.path.exists(Pf) else np.asarray(Pin, float)
        except Exception:
            return None
        idx = []
        ft = os.path.join(folder, "T.csv")
        if os.path.exists(ft):
            for r in _read_csv_rows(ft)[1:]:
                idx += [_num(c) for c in r[:3]]
        fm = os.path.join(folder, "markup.csv")
        if os.path.exists(fm):
            rows = _read_csv_rows(fm)
            if len(rows) > 1:
                hdr = [h.strip() for h in rows[0]]
                for k, h in enumerate(hdr):
                    if h in ("iD", "iN") and k < len(rows[1]):
                        idx.append(_num(rows[1][k]))
        pts = [P_old[int(i) - 1] for i in idx if np.isfinite(i) and 1 <= int(i) <= len(P_old)]
        return np.array(pts, float).reshape(-1, 2) if pts else None

    # ---- markup (compatible with Retistruct's markup.csv / T.csv / P.csv)
    def read_markup(self):
        folder = self.folder
        ol = self.ol
        fm = os.path.join(folder, "markup.csv")
        if not os.path.exists(fm):
            return False
        Pf = os.path.join(folder, "P.csv")
        P_old = read_xy_csv(Pf) if os.path.exists(Pf) else ol.P.copy()

        def closest(i):
            if i is None or not np.isfinite(i):
                return None
            i = int(i) - 1
            if i < 0 or i >= len(P_old):
                return None
            d = np.sum((ol.P - P_old[i]) ** 2, axis=1)
            return int(np.argmin(d))

        rows = _read_csv_rows(fm)
        hdr = [h.strip() for h in rows[0]]
        vals = rows[1] if len(rows) > 1 else []
        M = {h: (vals[k] if k < len(vals) else "") for k, h in enumerate(hdr)}
        side = M.get("side", "Right").strip()
        ol.side = side if side in ("Left", "Right") else "Right"
        iD = closest(_num(M.get("iD")))
        iN = closest(_num(M.get("iN")))
        if iD is not None:
            ol.set_fixed_point(iD, "Dorsal")
        if iN is not None:
            ol.set_fixed_point(iN, "Nasal")
        phi0 = _num(M.get("phi0"))
        phi0 = phi0 if np.isfinite(phi0) else DEFAULT_PHI0_DEG
        if 90 <= phi0 < 180:
            # Retistruct's phi0 is a latitude (-90..90). A value above 90 was almost certainly entered as the
            # angle from the optic pole (e.g. 111.5 for adult mouse), so convert it.
            self.report("Warning: phi0 = %g in markup.csv is above 90; reading it as %g deg from the pole "
                        "(phi0 = %g)." % (phi0, phi0, phi0 - 90))
            phi0 -= 90
        ol.phi0 = phi0 * math.pi / 180
        ol.DVflip = str(M.get("DVflip", "FALSE")).strip().upper() in ("TRUE", "T", "1")
        ol.LRflip = str(M.get("LRflip", "FALSE")).strip().upper() in ("TRUE", "T", "1")
        rf = _num(M.get("rimFull"))
        self.rim_full = float(rf) if np.isfinite(rf) and 90 <= rf < 180 else None
        ft = os.path.join(folder, "T.csv")
        if os.path.exists(ft):
            for r in _read_csv_rows(ft)[1:]:
                if len(r) >= 3 and all(np.isfinite(_num(c)) for c in r[:3]):
                    pids = [closest(_num(c)) for c in r[:3]]
                    if len(set(pids)) < 3:
                        raise RetistructError(
                            "Tear %d (apex, then its two rim points: outline points %s) has two points on the same "
                            "outline point once the outline is tidied for meshing. Zoom in and move one of its "
                            "points a little further from the others, or delete the tear and draw it again."
                            % (len(ol.tears) + 1, ", ".join(str(int(_num(c))) for c in r[:3])))
                    ol.add_tear(pids)
        return True

    def save_markup(self):
        ol = self.ol
        folder = self.folder
        with open(os.path.join(folder, "T.csv"), "w", newline="") as fh:
            w = csv.writer(fh, quoting=csv.QUOTE_NONNUMERIC)
            w.writerow(["V0", "VB", "VF"])
            for t in ol.tears:
                w.writerow([int(t[0]) + 1, int(t[1]) + 1, int(t[2]) + 1])
        with open(os.path.join(folder, "C.csv"), "w", newline="") as fh:
            csv.writer(fh, quoting=csv.QUOTE_NONNUMERIC).writerow(["VF0", "VF1", "VB1", "VB0"])
        with open(os.path.join(folder, "P.csv"), "w", newline="") as fh:
            w = csv.writer(fh, quoting=csv.QUOTE_NONNUMERIC)
            w.writerow(["X", "Y"])
            for x, y in ol.P:
                w.writerow([float(x), float(y)])
        fod = os.path.join(folder, "od.csv")
        if self.od is not None and len(self.od):
            with open(fod, "w", newline="") as fh:
                w = csv.writer(fh, quoting=csv.QUOTE_NONNUMERIC)
                w.writerow(["X", "Y"])
                for x, y in self.od:
                    w.writerow([round(float(x), 3), round(float(self.offset - y), 3)])
        elif os.path.exists(fod):
            os.remove(fod)
        iD = ol.i0 + 1 if ol.i0_name == "Dorsal" else "NA"
        iN = ol.i0 + 1 if ol.i0_name == "Nasal" else "NA"
        with open(os.path.join(folder, "markup.csv"), "w", newline="") as fh:
            # LRflip is RetinaMap's own column; Retistruct ignores it
            # rimFull (RetinaMap): the whole eye's rim angle from the pole, used for visual space when the
            # flat-mount is missing peripheral retina (NA = same as the rim angle)
            fh.write('"iD","iN","phi0","iOD","DVflip","side","LRflip","rimFull"\n')
            fh.write('%s,%s,%s,NA,%s,"%s",%s,%s\n' % (iD, iN, repr(round(ol.phi0 * 180 / math.pi, 10)),
                                                     "TRUE" if ol.DVflip else "FALSE", ol.side,
                                                     "TRUE" if ol.LRflip else "FALSE",
                                                     repr(round(self.rim_full, 6)) if self.rim_full else "NA"))

    def fresh_outline(self):
        """A new outline with the same markup (reconstruction modifies the outline it works on)."""
        ol = RetinalOutline(self.outline_in, scale=self.scale, report=self.report, keep=getattr(self, "keep_pts", None))
        src = self.ol
        ol.side, ol.DVflip, ol.LRflip, ol.phi0 = src.side, src.DVflip, src.LRflip, src.phi0
        if src.i0_name:
            ol.set_fixed_point(src.i0, src.i0_name)
        for t in src.tears:
            ol.add_tear(list(t))
        return ol


# --------------------------------------------------------------------------- saved reconstruction

class SavedReconstruction:
    """Everything needed for plotting and the density maps, without re-running the optimisation."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    @classmethod
    def from_reconstruction(cls, ds: Dataset, r: Reconstruction):
        P, T, ph, la = r.mesh_flat()
        groups = []
        for name, col, pts in ds.groups:
            if len(pts):
                phi, lam, tri = r.map_flat_to_sphere(pts)
            else:
                phi = lam = np.zeros(0)
                tri = np.zeros(0, int)
            groups.append(dict(name=name, colour=col, flat=pts, phi=phi, lam=lam, tri=tri))
        seams = r.tear_coords()
        # outline in boundary order (flat), and which segments are cut (tear) edges
        bnd = boundary_order(ds.ol)
        # mesh as saved: flat points (pixel frame), triangles, sphere coordinates per flat point
        lam_mesh = ds.ol.flip_lam(la)
        return cls(folder=ds.folder, scale=ds.scale, offset=ds.offset, image_wh=ds.image_wh,
                   phi0=r.phi0, lambda0=r.lambda0, R=r.R, side=ds.ol.side, DVflip=ds.ol.DVflip, LRflip=ds.ol.LRflip,
                   i0_name=ds.ol.i0_name, E_l=r.E_l, E_tot=r.E_tot, nflip=r.nflip,
                   mesh_P=P.copy(), mesh_T=T.copy(), mesh_phi=ph.copy(), mesh_lam=lam_mesh.copy(),
                   outline_in=ds.outline_in.copy(), boundary=bnd,
                   tears=np.array(ds.ol.tears, int).reshape(-1, 3), tears_P=ds.ol.P.copy(),
                   seams=seams, groups=groups,
                   sph_T=r.Trt.copy(), sph_phi=r.phi.copy(), sph_lam=ds.ol.flip_lam(r.lam).copy(),
                   strain=r.strains())

    def save(self, path):
        d = dict(version=np.array([1]), scale=np.array([np.nan if self.scale is None else self.scale]),
                 offset=np.array([self.offset]), phi0=np.array([self.phi0]), lambda0=np.array([self.lambda0]),
                 R=np.array([self.R]), E_l=np.array([self.E_l]), E_tot=np.array([self.E_tot]),
                 nflip=np.array([self.nflip]), mesh_P=self.mesh_P, mesh_T=self.mesh_T,
                 mesh_phi=self.mesh_phi, mesh_lam=self.mesh_lam, outline_in=self.outline_in,
                 boundary=np.asarray(self.boundary, int), tears=self.tears, tears_P=self.tears_P,
                 sph_T=self.sph_T, sph_phi=self.sph_phi, sph_lam=self.sph_lam)
        meta = dict(side=self.side, DVflip=bool(self.DVflip), LRflip=bool(getattr(self, "LRflip", False)), i0_name=self.i0_name,
                    image_wh=list(self.image_wh) if self.image_wh else None,
                    groups=[dict(name=g["name"], colour=g["colour"]) for g in self.groups],
                    nseams=len(self.seams))
        d["meta"] = np.array([json.dumps(meta)])
        for k, g in enumerate(self.groups):
            d["g%d_flat" % k] = g["flat"]
            d["g%d_phi" % k] = g["phi"]
            d["g%d_lam" % k] = g["lam"]
            d["g%d_tri" % k] = g["tri"]
        for k, (sp_, sl_) in enumerate(self.seams):
            d["s%d_phi" % k] = sp_
            d["s%d_lam" % k] = sl_
        np.savez_compressed(path, **d)

    @classmethod
    def load(cls, path, folder=None):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"][0]))
        sc = float(z["scale"][0])
        groups = []
        for k, g in enumerate(meta["groups"]):
            groups.append(dict(name=g["name"], colour=g["colour"], flat=z["g%d_flat" % k],
                               phi=z["g%d_phi" % k], lam=z["g%d_lam" % k], tri=z["g%d_tri" % k]))
        seams = [(z["s%d_phi" % k], z["s%d_lam" % k]) for k in range(meta["nseams"])]
        return cls(folder=folder or os.path.dirname(path), scale=None if not np.isfinite(sc) else sc,
                   offset=float(z["offset"][0]), image_wh=tuple(meta["image_wh"]) if meta["image_wh"] else None,
                   phi0=float(z["phi0"][0]), lambda0=float(z["lambda0"][0]), R=float(z["R"][0]),
                   side=meta["side"], DVflip=meta["DVflip"], LRflip=meta.get("LRflip", False), i0_name=meta["i0_name"],
                   E_l=float(z["E_l"][0]), E_tot=float(z["E_tot"][0]), nflip=int(z["nflip"][0]),
                   mesh_P=z["mesh_P"], mesh_T=z["mesh_T"], mesh_phi=z["mesh_phi"], mesh_lam=z["mesh_lam"],
                   outline_in=z["outline_in"], boundary=z["boundary"], tears=z["tears"], tears_P=z["tears_P"],
                   seams=seams, groups=groups, sph_T=z["sph_T"], sph_phi=z["sph_phi"], sph_lam=z["sph_lam"],
                   strain=None)

    def export_csv(self, path):
        """Cell positions on the reconstructed retina: one row per cell."""
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["group", "X_px", "Y_px_imagej", "phi_deg", "lambda_deg", "colatitude_deg",
                        "polar_x", "polar_y", "inside_outline"])
            for g in self.groups:
                for (x, y), ph, la in zip(g["flat"], g["phi"], g["lam"]):
                    ok = np.isfinite(ph)
                    rho = 2 * math.sin((ph + math.pi / 2) / 2) if ok else math.nan
                    w.writerow([g["name"], "%.3f" % x, "%.3f" % (self.offset - y),
                                "%.5f" % math.degrees(ph) if ok else "NA",
                                "%.5f" % math.degrees(la) if ok else "NA",
                                "%.5f" % (90 + math.degrees(ph)) if ok else "NA",
                                "%.6f" % (rho * math.cos(la)) if ok else "NA",
                                "%.6f" % (rho * math.sin(la)) if ok else "NA",
                                "TRUE" if ok else "FALSE"])


def boundary_order(ol):
    """Indices of the outline points in boundary order (following the forward pointers)."""
    start = int(np.where(ol.gf != NA)[0][0])
    b = [start]
    i = ol.gf[start]
    k = 0
    while i != start and k < 10 * len(ol.gf):
        b.append(int(i))
        i = ol.gf[i]
        k += 1
    return np.array(b, int)


def run_reconstruction(folder, report=print, progress=None, should_stop=None, save=True):
    ds = Dataset(folder, report=report)
    ol = ds.fresh_outline()
    r = Reconstruction(ol, report=report, progress=progress, should_stop=should_stop)
    r.reconstruct()
    ds_for_save = ds
    ds_for_save.ol = ol  # stitched outline, for the boundary / tear sets
    saved = SavedReconstruction.from_reconstruction(ds_for_save, r)
    if save:
        saved.save(os.path.join(folder, "reconstruction.npz"))
        saved.export_csv(os.path.join(folder, "cells_spherical.csv"))
        with open(os.path.join(folder, "reconstruction_report.txt"), "w") as fh:
            fh.write("Reconstruction made with RetinaMap (Python port of Retistruct 0.8.2)\n")
            fh.write("phi0 (rim angle): %.1f deg\n" % math.degrees(r.phi0))
            fh.write("Sphere radius: %.1f %s\n" % (r.R, "um" if ds.scale else "px"))
            fh.write("Deformation eL: %.5f\n" % math.sqrt(r.E_l))
            fh.write("Flipped triangles: %d\n" % r.nflip)
            for g in saved.groups:
                n_out = int(np.sum(~np.isfinite(g["phi"])))
                fh.write("Group %s: %d cells, %d outside the outline (ignored)\n" % (g["name"], len(g["phi"]), n_out))
    return ds, r, saved
