"""Phase 3: reconstruction (and moving the dorsal mark afterwards) and the spatial statistics."""
import math
import os
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rcmap.core import importers as I, recon as RC, stats as S  # noqa: E402
from rcmap.core.project import RetinaProject  # noqa: E402

RM = os.environ.get("RCMAP_TEST_RETINAMAP", "/home/user/testdata/R4/RetinaMap_ND2_Opn4_cfos_tile_x10_GCL_2_stitched_flat")


def _blob():
    t = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    return np.c_[2000 + 1800 * np.cos(t) * (1 + 0.15 * np.sin(5 * t)), 2000 + 1800 * np.sin(t) * (1 + 0.15 * np.sin(5 * t))]


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    if not os.path.isdir(RM):
        pytest.skip("test RetinaMap folder not available")
    out = str(tmp_path_factory.mktemp("p3") / "r_retina")
    kind, parts = I.open_any(RM)
    p = RetinaProject.from_import(out, parts)
    p.save()
    return p


def test_reconstruct_matches_retinamap(project):
    from retinamap.folder import run_reconstruction
    rec = RC.run(project)
    _, r, _ = run_reconstruction(RM, report=lambda m: None, save=False)
    assert abs(rec.eL - math.sqrt(r.E_l)) < 1e-6
    q = RetinaProject.load(project.folder)
    assert rec.stale(q) == ""                     # survives saving and loading
    assert q.status()["reconstruct"][0] == "done"


def test_dorsal_mark_moves_without_new_reconstruction(project):
    rec = RC.Reconstructed.load(project.folder)
    s0 = rec.oriented(project)
    g = project.geometry
    old = g.dorsal
    O = g.outline
    k = int(np.argmin(np.sum((O - np.array(old)) ** 2, 1)))
    g.dorsal = tuple(O[(k + len(O) // 5) % len(O)])
    try:
        assert rec.stale(project) == ""
        s1 = rec.oriented(project)
        d = rec.rotation(project.profile, g)
        lam = rec.relam(np.array([rec.mark_lambda(g.dorsal)]), d, project.profile.mirror_dv, project.profile.mirror_lr)
        assert abs(math.degrees(lam[0]) - 90) < 1e-6 or project.profile.mirror_dv
        a, b = s0.groups[0], s1.groups[0]
        ok = np.isfinite(a["phi"])
        assert np.allclose(a["phi"][ok], b["phi"][ok])                     # same shape...
        dl = np.angle(np.exp(1j * (b["lam"][ok] - a["lam"][ok])))
        assert np.std(dl) < 1e-9 and abs(dl.mean()) > 0.1                   # ...turned as a whole
    finally:
        g.dorsal = old


def test_outline_change_makes_it_stale(project):
    rec = RC.Reconstructed.load(project.folder)
    g = project.geometry
    keep = g.outline.copy()
    g.outline = g.outline * 1.01
    try:
        assert rec.stale(project)
    finally:
        g.outline = keep


def test_stats_random_and_clustered():
    O = _blob()
    win = S.Window(O)
    rng = np.random.default_rng(3)
    res = S.analyse(O, win.sample(800, rng), nsim=39, bw=500, inhom=False)
    assert res["env"]["p_mad"] > 0.05
    par = win.sample(40, rng)
    kids = np.repeat(par, 20, 0) + rng.normal(0, 40, (800, 2))
    res = S.analyse(O, kids[win.contains(kids)], nsim=39, bw=500, inhom=False)
    assert res["env"]["p_mad"] <= 0.05 and res["env"]["above"].any()


def test_stats_gradient_is_not_clustering():
    O = _blob()
    win = S.Window(O)
    rng = np.random.default_rng(4)
    w = np.exp(-(win.cells_xy[:, 1] - 200) / 800.0)
    P = win.sample(1500, rng, w)
    res = S.analyse(O, P, nsim=39, bw=300, od={"x": 2000, "y": 2000}, dorsal=(2000, 200))
    assert res["env_i"]["p_mad"] > 0.05                 # random once the gradient is allowed for
    m = res["model"]
    assert m["p"] < 0.001 and m["effects"][0]["pct_per_mm"] > 50   # denser towards dorsal


def test_edge_margin_shrinks_window():
    O = _blob()
    a = S.Window(O, 0).area
    b = S.Window(O, 200).area
    assert b < a * 0.85
