"""Phase 0 checks of the shared core against real retina folders (not in the repository) (read-only copies).

Run:  python -m pytest -q tests        (folders are found under RCM_TEST_DATA, default /mnt/user-data/uploads)
The reconstruction round trip runs RetinaMap 1.27's own code on the exported folder and compares every
cell's position on the eye with the saved cells_spherical.csv, so "same numbers as now" is tested directly.
"""
import csv
import os
import tempfile

import numpy as np
import pytest

from rcmap.core import AgeTable, CellTable, Geometry, RetinaProject, Style, importers as I, untangle, self_crossings

DATA = os.environ.get("RCM_TEST_DATA", "/mnt/user-data/uploads")
ND2 = os.path.join(DATA, "c-fos activated TH-cell counting/ND2/Retina4")
CC = os.path.join(ND2, "ND2_Opn4_cfos_tile_x10_GCL_2_stitched_flat_cellcount_regions")
RM = os.path.join(ND2, "RetinaMap_ND2_Opn4_cfos_tile_x10_GCL_2_stitched_flat")
INL = os.path.join(ND2, "retinamap_ND2_4_INL")
ASC = os.path.join(ND2, "ND2_4.asc")
P8 = os.path.join(DATA, "RetinaMap_P8_L2_cfos_INL_GCL")
need = pytest.mark.skipif(not os.path.isdir(ND2), reason="test folders not staged")


# ---------------------------------------------------------------- ages
def test_age_table_published_interpolated_adult():
    t = AgeTable(user_path=os.path.join(tempfile.mkdtemp(), "u.json"))
    assert t.rim_angle("P8")[0] == 125.31
    assert t.rim_angle("p5")[0] == pytest.approx((130.58 + 127.02) / 2, abs=0.01)
    assert t.rim_angle("P64")[0] == 111.5 and t.rim_angle("P120")[1] == "Adult"
    assert t.rim_angle("Adult")[0] == 111.5 and t.rim_angle(None)[0] == 111.5


def test_age_table_user_rows():
    t = AgeTable(user_path=os.path.join(tempfile.mkdtemp(), "u.json"))
    t.add_user_row("P10", 124.0, "lab calipers")
    assert t.rim_angle("P10") == (124.0, "P10 from lab calipers")
    assert t.rim_angle("P9")[0] == pytest.approx((125.31 + 124.0) / 2, abs=0.01)   # interpolates with user rows
    t.add_user_row("P8", 126.0)                                                     # replaces a published row
    assert t.rim_angle("P8")[0] == 126.0
    t.remove_user_row("P8")
    assert t.rim_angle("P8")[0] == 125.31


# ---------------------------------------------------------------- geometry
def test_untangle_keeps_points_and_area():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    bow = sq[[0, 2, 1, 3]]                      # a figure-of-eight
    assert self_crossings(bow)
    fixed, n = untangle(bow)
    assert not self_crossings(fixed) and n == 1
    assert Geometry(fixed).area_mm2() == pytest.approx(Geometry(sq).area_mm2())


# ---------------------------------------------------------------- style
def test_style_from_saved_display_defaults():
    s = Style.with_app_defaults()
    assert s.get("map.bandwidth_um") == 300 and s.get("map.lut") == "viridis"
    assert s.get("guides.grid_step") == 30 and s.get("guides.grid_step", view="visual") == 15   # vis tab pinned
    assert s.source("guides.grid_step", view="visual") == "view:visual"
    s.set("map.lut", "magma", "experiment")
    s.set("map.lut", "jet", "retina")
    assert s.get("map.lut") == "jet" and s.source("map.lut") == "retina"
    s.reset("map.lut", "retina")
    assert s.get("map.lut") == "magma" and s.differs("map.lut")
    assert "map.bandwidth_um" in s.analysis_settings()


# ---------------------------------------------------------------- importers on real folders
@need
def test_cellcount_cells_match_retinamap_group():
    cc = I.from_cellcount(CC, image_size_px=(7449, 7439))
    rm = I.from_retinamap(RM)
    a = cc[2].xy(cc[2].select("c-fos"))
    b = rm[2].xy(rm[2].select("c-Fos"))
    assert len(a) == len(b) == 28628
    from scipy.spatial import cKDTree
    assert cKDTree(a).query(b)[0].max() < 0.1          # um; RetinaMap stores 3 decimals of a pixel


@need
def test_retinamap_markup_read():
    p, g, t, rep = I.from_retinamap(RM)
    assert p.eye == "Left" and p.mirror_lr and p.rim_deg == 84.5 and len(g.tears) == 10
    assert g.od is not None and g.dorsal is not None
    fin = np.isfinite(t["phi_deg"])
    assert fin.sum() == len(t) - 4          # the 4 Opn4 cells outside the outline have no position (as in 1.27)


@need
def test_merge_reports_mark_differences():
    cc = I.from_cellcount(CC, image_size_px=(7449, 7439))
    rm = I.from_retinamap(RM)
    prof, g, cells, rep = I.merge(cc, rm)
    assert g.tears and prof.eye == "Left"
    assert any(r.startswith("Optic disc") for r in rep) and any(r.startswith("Dorsal") for r in rep)


@need
def test_asc_matches_converted_folder():
    pa, ga, ta, _ = I.from_asc(ASC)
    pf, gf, tf, _ = I.from_retinamap(INL)
    assert ga.area_mm2() == pytest.approx(gf.area_mm2(), rel=1e-4)
    for name in tf.counts():
        assert np.sum(ta["count"] == name) == np.sum(tf["count"] == name)


@need
def test_project_save_load_round_trip():
    parts = I.from_retinamap(INL)
    d = os.path.join(tempfile.mkdtemp(), "x_retina")
    p = RetinaProject.from_import(d, parts)
    p.profile.set("age", "Adult")
    p.save()
    q = RetinaProject.load(d)
    assert q.profile.age == "Adult" and q.profile.eye == p.profile.eye
    assert np.allclose(q.geometry.outline, p.geometry.outline, atol=1e-3)
    assert len(q.geometry.tears) == len(p.geometry.tears)
    assert np.allclose(q.cells.xy(), p.cells.xy(), atol=1e-3)
    assert np.allclose(q.cells["phi_deg"], p.cells["phi_deg"], atol=1e-3, equal_nan=True)


def _fl(s):
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _spherical(folder):
    out = {}
    with open(os.path.join(folder, "cells_spherical.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["group"], []).append((_fl(r["phi_deg"]), _fl(r["lambda_deg"])))
    return {k: np.array(v) for k, v in out.items()}


def _angle(a, b):
    """Great-circle distance (deg) between (phi, lambda) rows; NaN where either is missing."""
    p1, l1, p2, l2 = (np.radians(v) for v in (a[:, 0], a[:, 1], b[:, 0], b[:, 1]))
    c = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(l1 - l2)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def _rerun_original(folder):
    """The original folder, re-reconstructed by RetinaMap 1.27 under the same conditions as the export.
    image.png is not copied to the cloud, so RetinaMap is told the picture height the markup was saved with."""
    import shutil
    from retinamap.folder import run_reconstruction
    d = os.path.join(tempfile.mkdtemp(), "orig")
    shutil.copytree(folder, d, ignore=shutil.ignore_patterns("image.png", "pictures", "reconstruction.npz",
                                                             "cells_spherical.csv"))
    run_reconstruction(d, report=lambda *a: None)
    return d


@pytest.mark.parametrize("folder", [INL, P8])
@need
def test_export_reconstructs_to_same_positions(folder, monkeypatch):
    """Import a RetinaMap folder, write it back out as a Retistruct folder, reconstruct both the export and the
    original with RetinaMap 1.27's code under the same conditions, and compare every cell's position on the eye."""
    import retinamap.folder as F
    from retinamap.folder import run_reconstruction
    prof, g, cells, _ = I.from_retinamap(folder)
    h = g.flip_y_offset() / prof.um_per_px
    monkeypatch.setattr(F, "image_size", lambda f: (1, h))      # both runs flip Y about the same height
    out = os.path.join(tempfile.mkdtemp(), "export")
    cols = {c["name"]: c.get("colour") for c in prof.counts}
    I.to_retistruct(prof, g, cells, out, counts=[c["name"] for c in prof.counts], colours=cols)
    run_reconstruction(out, report=lambda *a: None)
    old, new = _spherical(_rerun_original(folder)), _spherical(out)
    assert set(old) == set(new)
    for k in old:
        d = _angle(old[k], new[k])
        assert np.nanmax(d) < 0.01, (k, np.nanmax(d))


# ---------------------------------------------------------------- Phase 1 additions
def _mbf_svg(path, outline, marks):
    """A small file in the shape of an MBF trace SVG export."""
    pts = lambda P: " ".join("%.2f,%.2f" % (x, y) for x, y in P)
    body = ['<polyline name="Retina" points="%s"/>' % pts(np.vstack([outline, outline[:1]]))]
    for name, P in marks.items():
        for x, y in P:
            sq = [(x - 4, y - 4), (x + 4, y - 4), (x + 4, y + 4), (x - 4, y + 4)]
            body.append('<polygon name="%s" points="%s"/>' % (name, pts(sq)))
            if name == "SquareGunSight":
                body.append('<polyline name="%s" points="%s"/>' % (name, pts([(x - 4, y), (x + 4, y)])))
    open(path, "w").write('<svg xmlns="http://www.w3.org/2000/svg">\n%s\n</svg>\n' % "\n".join(body))


def test_svg_import_and_naming():
    d = tempfile.mkdtemp()
    O = np.array([[100, 100], [2100, 150], [2000, 2100], [150, 2000]], float)
    rng = np.random.default_rng(0)
    marks = {"OpenSquare": rng.uniform(300, 1800, (40, 2)), "SquareGunSight": rng.uniform(300, 1800, (7, 2))}
    f = os.path.join(d, "Balb_test.svg")
    _mbf_svg(f, O, marks)
    assert I.marker_names(f) == {"OpenSquare": 40, "SquareGunSight": 7}
    naming = I.MarkerNaming(os.path.join(d, "names.json"))
    naming.rename = {"OpenSquare": "TH", "SquareGunSight": "Small TH cell"}
    naming.save()
    prof, g, t, rep = I.from_tracing(f, I.MarkerNaming(os.path.join(d, "names.json")))
    assert set(t.counts()) == {"TH", "Small TH cell"} and np.sum(t["count"] == "TH") == 40
    assert np.allclose(g.outline.min(0), 0) and g.area_mm2() == pytest.approx(Geometry(O).area_mm2())
    assert np.allclose(np.sort(t.xy(t.select("TH"))[:, 0]), np.sort(marks["OpenSquare"][:, 0] - 100), atol=0.01)
    res = I.batch_import([f, os.path.join(d, "missing.asc")], d, naming)
    assert res[0][1] and res[1][1] is None and RetinaProject.load(res[0][1]).profile.name == "Balb_test"


def test_tear_overlap_reported():
    t = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    g = Geometry(np.c_[np.cos(t), np.sin(t)] * 1000)
    P = lambda i: tuple(g.outline[i])
    g.dorsal = P(0)
    g.tears = [{"apex": P(10), "a": P(5), "b": P(15)}]
    assert not g.tear_problems()
    g.tears.append({"apex": P(14), "a": P(12), "b": P(20)})
    assert any("overlaps" in s for s in g.check())


def test_vectorised_crossings_match_simple_check():
    rng = np.random.default_rng(3)
    from rcmap.core.geometry import _seg_cross
    for _ in range(5):
        P = rng.uniform(0, 100, (25, 2))
        n = len(P)
        ref = [(i, j) for i in range(n) for j in range(i + 2, n) if not (i == 0 and j == n - 1)
               and _seg_cross(P[i], P[(i + 1) % n], P[j], P[(j + 1) % n])]
        assert self_crossings(P) == ref
