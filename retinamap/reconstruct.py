"""
Retina reconstruction: a Python port of the core algorithm of Retistruct.

Retistruct (c) David Sterratt and contributors, https://github.com/davidcsterratt/retistruct
Licensed under CC BY-NC-SA 4.0. This port follows Retistruct 0.8.2 (R/Fragment.R,
R/TriangulatedFragment.R, R/Outline.R, R/PathOutline.R, R/AnnotatedOutline.R,
R/StitchedOutline.R, R/ReconstructedOutline.R, R/spheristruct.R, R/fire.R) and is
distributed under the same licence (see LICENSE.txt).

Method: Sterratt DC, Lyngholm D, Willshaw DJ, Thompson ID (2013) Standard anatomical
and visual space for the mouse retina: computational reconstruction and
transformation of flattened retinae with the Retistruct package.
PLoS Comput Biol 9(2): e1002921.

Indices are 0-based. -1 stands for R's NA in pointer vectors.
"""
from __future__ import annotations

import math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize
import triangle as tr

NA = -1


class RetistructError(Exception):
    pass


def _default_report(msg):
    print(msg)


# --------------------------------------------------------------------------- geometry helpers

def vecnorm(X):
    X = np.asarray(X, float)
    if X.ndim == 1:
        return math.sqrt(float(np.sum(X ** 2)))
    return np.sqrt(np.sum(X ** 2, axis=1))


def tri_area_signed(P, T):
    """Signed area of triangles in the XY plane (P has 2 or 3 columns)."""
    P = np.asarray(P, float)
    A = P[T[:, 0], :2]
    B = P[T[:, 1], :2]
    C = P[T[:, 2], :2]
    AB = B - A
    BC = C - B
    return 0.5 * (AB[:, 0] * BC[:, 1] - AB[:, 1] * BC[:, 0])


def sph2cart(phi, lam, R=1.0):
    return np.column_stack([R * np.cos(phi) * np.cos(lam),
                            R * np.cos(phi) * np.sin(lam),
                            R * np.sin(phi)])


def cart2sph(P):
    P = np.asarray(P, float)
    phi = np.arctan2(P[:, 2], np.sqrt(P[:, 0] ** 2 + P[:, 1] ** 2))
    lam = np.arctan2(P[:, 1], P[:, 0])
    return phi, lam


def central_angle(phi1, lam1, phi2, lam2):
    c = np.sin(phi1) * np.sin(phi2) + np.cos(phi1) * np.cos(phi2) * np.cos(lam1 - lam2)
    return np.arccos(np.clip(c, -1.0, 1.0))


def remove_identical_consecutive_rows(P):
    P = np.asarray(P, float)
    if len(P) == 0:
        raise RetistructError("The outline has no points")
    keep = [0]
    for i in range(1, len(P)):
        if not np.array_equal(P[i], P[keep[-1]]):
            keep.append(i)
    P = P[keep]
    while len(P) > 1 and np.array_equal(P[0], P[-1]):
        P = P[:-1]
    return P


def simplify_fragment(P, min_frac_length=0.001, report=_default_report, keep=None):
    """Remove concave/colinear vertices that border very short edges (Retistruct simplifyFragment).
    keep: points (Nx2) that must stay, e.g. tear and dorsal/nasal points (removing one moves the mark onto a
    neighbouring vertex, which can make a tear's three points collide)."""
    P = np.asarray(P, float)
    prot = np.zeros(len(P), bool)
    if keep is not None and len(keep):
        K = np.asarray(keep, float).reshape(-1, 2)
        for q in K:
            d = np.sum((P - q) ** 2, axis=1)
            prot[int(np.argmin(d))] = True
    while True:
        N = len(P)
        Q = np.vstack([P, P[:1]])
        v = np.diff(Q, axis=0)
        l = vecnorm(v)
        vprev = v[np.r_[N - 1, 0:N - 1]]
        e = vprev[:, 0] * v[:, 1] - vprev[:, 1] * v[:, 0]
        S = l / l.sum() < min_frac_length
        Sprev = S[np.r_[N - 1, 0:N - 1]]
        i_rem = np.where((e <= 0) & (S | Sprev) & ~prot)[0]
        if len(i_rem) == 0:
            return P
        report("simplifyFragment: Removing vertex %d" % (i_rem[0] + 1))
        P = np.delete(P, i_rem[0], axis=0)
        prot = np.delete(prot, i_rem[0])


def segments2pointers(S):
    """Convert a list of segments forming a closed loop into a forward pointer vector."""
    S = [list(map(int, s)) for s in S]
    n = max(max(s) for s in S) + 1
    g = np.full(n, NA, dtype=int)
    j, k = 0, 0
    while S:
        i = S[j][1 - k]
        g[S[j][k]] = i
        del S[j]
        if not S:
            return g
        js = [m for m, s in enumerate(S) if s[0] == i]
        if len(js) > 1:
            raise RetistructError("The segment list is not valid as it contains an element more than twice.")
        if js:
            j, k = js[0], 0
        else:
            js = [m for m, s in enumerate(S) if s[1] == i]
            if not js:
                raise RetistructError("No matching index for point %d in S." % i)
            j, k = js[0], 1
    return g


def pointers2segments(g):
    S1 = np.where(g != NA)[0]
    return np.column_stack([S1, g[S1]])


def unique_edges(Cu):
    """Rows as sets, unique (geometry::Unique(X, TRUE))."""
    Cs = np.sort(Cu, axis=1)
    return np.unique(Cs, axis=0)


def _tri_call(P, S, opts):
    d = {"vertices": np.asarray(P, float), "segments": np.asarray(S, dtype=np.int32)}
    out = tr.triangulate(d, opts)
    res = {"P": np.asarray(out["vertices"], float),
           "T": np.asarray(out["triangles"], int),
           "S": np.asarray(out.get("segments", np.zeros((0, 2))), int)}
    sm = out.get("segment_markers")
    res["SB"] = np.asarray(sm, int).ravel() if sm is not None else np.ones(len(res["S"]), int)
    return res


# --------------------------------------------------------------------------- path helpers

def path_next(i, g, h):
    return g[i] if h[i] == i else h[i]


def path(i, j, g, h, maxlen=None):
    if maxlen is None:
        maxlen = len(g) + 5
    out = [i]
    while i != j:
        i = path_next(i, g, h)
        if i == NA:
            raise RetistructError("Path is broken (reached a point with no neighbour)")
        out.append(i)
        if len(out) > maxlen:
            raise RetistructError("Path did not reach its end point; the markup may be invalid")
    return out


def path_length(i, j, g, h, P, maxlen=None):
    if i == NA or j == NA:
        raise RetistructError("i or j contains NA")
    if maxlen is None:
        maxlen = 2 * len(g) + 5
    s = 0.0
    n = 0
    while i != j:
        if h[i] == i:
            s += math.sqrt(float(np.sum((P[i] - P[g[i]]) ** 2)))
            i = g[i]
        else:
            i = h[i]
        n += 1
        if n > maxlen or i == NA:
            raise RetistructError("Path length did not reach its end point; the markup may be invalid")
    return s


def setdiff(a, b):
    bs = set(b)
    seen = set()
    out = []
    for x in a:
        if x not in bs and x not in seen:
            out.append(x)
            seen.add(x)
    return out


# --------------------------------------------------------------------------- triangulated fragment

class TriangulatedFragment:
    """Port of TriangulatedFragment$new(fragment, n, suppress.external.steiner)."""

    def __init__(self, P, gf=None, h=None, n=200, suppress_external_steiner=False,
                 report=_default_report):
        P = np.asarray(P, float)[:, :2]
        self.h = np.arange(len(P)) if h is None else np.array(h, int)
        if gf is None:
            S = np.column_stack([np.arange(len(P)), np.r_[np.arange(1, len(P)), 0]])
        else:
            S = pointers2segments(np.asarray(gf, int))
        out = _tri_call(P, S, "pYjQ")
        out = _tri_call(out["P"], out["S"][out["SB"] == 1], "pYjQ")
        counts = np.bincount(out["S"].ravel(), minlength=len(out["P"]))
        i_bad = np.where(counts == 1)[0]
        if len(i_bad):
            report("Warning: bad points %s" % (i_bad + 1))
        self.A_tot = float(np.sum(np.abs(tri_area_signed(out["P"], out["T"]))))
        P = out["P"]
        S = out["S"]
        if n is not None:
            opts = "pq20a%.10fjQ" % (self.A_tot / n)
            if suppress_external_steiner:
                opts = "Y" + opts
            out = _tri_call(P, S, opts)
        P = out["P"]
        T = out["T"].copy()
        S = out["S"].copy()
        # Orient first segment the same way as the (anticlockwise) triangle containing it
        s0 = set(S[0])
        Tr1 = [m for m in range(len(T)) if s0 <= set(T[m])]
        if Tr1:
            t = T[Tr1[0]]
            i = [q for q in range(3) if t[q] not in s0][0]
            if i == 2:
                S[0] = t[[0, 1]]
            elif i == 1:
                S[0] = t[[2, 0]]
            else:
                S[0] = t[[1, 2]]
        gf = segments2pointers(S)
        Rset = set(int(x) for x in gf if x != NA)
        Cu = unique_edges(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]))
        if n is not None:
            Pl = [p for p in P]
            for C1, C2 in Cu:
                if C1 in Rset and C2 in Rset:
                    g1 = gf[C2] if C2 < len(gf) else NA
                    g2 = gf[C1] if C1 < len(gf) else NA
                    if not (C1 == g1 or C2 == g2):
                        Trind = [m for m in range(len(T)) if C1 in T[m] and C2 in T[m]]
                        report("Non-adjacent points in rim connected by line: %d %d" % (C1 + 1, C2 + 1))
                        if len(Trind) < 2:
                            continue
                        Tr1 = [x for x in T[Trind[0]] if x not in (C1, C2)][0]
                        Tr2 = [x for x in T[Trind[1]] if x not in (C1, C2)][0]
                        p = np.mean(np.array([Pl[C1], Pl[C2], Pl[Tr1], Pl[Tr2]]), axis=0)
                        Pl.append(p)
                        nn = len(Pl) - 1
                        T[Trind[0]] = [nn, C1, Tr1]
                        T[Trind[1]] = [nn, C1, Tr2]
                        T = np.vstack([T, [nn, C2, Tr1], [nn, C2, Tr2]])
            P = np.array(Pl)
            self.h = np.r_[self.h, np.arange(len(self.h), len(P))]
            Cu = unique_edges(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]))
        As = tri_area_signed(P, T)
        neg = As < 0
        T[neg] = T[neg][:, [0, 2, 1]]
        self.A = np.abs(As)
        self.A_tot = float(self.A.sum())
        self.L = vecnorm(P[Cu[:, 0]] - P[Cu[:, 1]])
        if np.any(self.L == 0):
            report("Warning: zero-length lines")
        if len(gf) < len(P):
            gf = np.r_[gf, np.full(len(P) - len(gf), NA)]
        gb = np.full(len(gf), NA, dtype=int)
        src = np.where(gf != NA)[0]
        gb[gf[src]] = src
        self.P = P
        self.Tr = T
        self.gf = gf
        self.gb = gb
        self.Cu = Cu


# --------------------------------------------------------------------------- the outline

class RetinalOutline:
    """Merged port of Outline, PathOutline, AnnotatedOutline, TriangulatedOutline,
    StitchedOutline and RetinalOutline for a single-fragment outline (the CSV format)."""

    def __init__(self, P, scale=None, report=_default_report, keep=None):
        self.report = report
        self.scale = None if scale is None or not np.isfinite(scale) else float(scale)
        P = remove_identical_consecutive_rows(np.asarray(P, float)[:, :2])
        P = simplify_fragment(P, report=report, keep=keep)
        t = TriangulatedFragment(P, n=None, report=report)
        self.P = np.zeros((0, 2))
        self._index = {}
        self.gf = np.zeros(0, int)
        self.gb = np.zeros(0, int)
        self.h = np.zeros(0, int)
        self.hf = np.zeros(0, int)
        self.hb = np.zeros(0, int)
        pids = self.add_points(t.P)
        self._map_fragment(t.gf, t.gb, pids)
        self.A_fragment = t.A_tot
        self.tears = []            # list of [V0, VB, VF]
        self.phi0 = 0.0
        self.lambda0 = 0.0
        self.i0 = 0
        self.i0_name = None
        self.side = "Right"
        self.DVflip = False
        self.LRflip = False
        self.Tr = np.zeros((0, 3), int)
        self.Cu = np.zeros((0, 2), int)
        self.A = None
        self.L = None
        self.A_tot = None
        self.Rset = None
        self.TFset = []
        self.TBset = []
        self.tears_stitched = False
        # StitchedOutline initialisation
        rs = self.get_rim_set()
        self.hf = np.full(len(self.P), NA, int)
        self.hf[rs] = rs
        self.hb = np.full(len(self.P), NA, int)
        self.hb[rs] = rs
        self.epsilon = min(np.min(self.get_outline_lengths()) / 4,
                           np.sum(self.get_rim_lengths()) * 0.01 / 100)

    def flip_lam(self, lam):
        """Apply the mirror option to longitudes on the reconstructed retina.
        DVflip (Retistruct's): mirror top-bottom, lambda -> -lambda.
        LRflip: mirror left-right keeping dorsal at the top, i.e. about the dorsal-ventral meridian
        (dorsal is at lambda = 90 deg): lambda -> 180 deg - lambda."""
        lam = np.asarray(lam, float)
        if self.DVflip:
            lam = -lam
        if getattr(self, "LRflip", False):
            lam = np.arctan2(np.sin(math.pi - lam), np.cos(math.pi - lam))
        return lam

    # ---- points
    def add_points(self, Pnew):
        Pnew = np.atleast_2d(np.asarray(Pnew, float))[:, :2]
        pids = np.empty(len(Pnew), int)
        newrows = []
        n0 = len(self.P)
        for k, p in enumerate(Pnew):
            key = (float(p[0]), float(p[1]))
            if key in self._index:
                pids[k] = self._index[key]
            else:
                idx = n0 + len(newrows)
                self._index[key] = idx
                newrows.append(p)
                pids[k] = idx
        if newrows:
            m = len(newrows)
            self.P = np.vstack([self.P, np.array(newrows)])
            ids = np.arange(n0, n0 + m)
            self.h = np.r_[self.h, ids]
            self.gf = np.r_[self.gf, np.full(m, NA, int)]
            self.gb = np.r_[self.gb, np.full(m, NA, int)]
            self.hf = np.r_[self.hf, ids]
            self.hb = np.r_[self.hb, ids]
        return pids

    @staticmethod
    def _map_pids(x, y, pids):
        y = y.copy()
        x = np.asarray(x, int)
        isna = x == NA
        y[pids[np.where(isna)[0]]] = NA
        nna = np.where(~isna)[0]
        y[pids[nna]] = pids[x[nna]]
        return y

    def _map_fragment(self, gf, gb, pids):
        if len(gf) != len(pids):
            raise RetistructError("Number of fragment indices being mapped is not equal to number of pids supplied")
        self.gf = self._map_pids(gf, self.gf, pids)
        self.gb = self._map_pids(gb, self.gb, pids)

    def points_scaled(self):
        if self.scale is None:
            return self.P.copy()
        return self.scale * self.P

    def get_outline_set(self):
        return np.where(self.gf != NA)[0]

    def get_outline_lengths(self):
        Ps = self.points_scaled()
        s = self.get_outline_set()
        return vecnorm(Ps[s] - Ps[self.gf[s]])

    def next_point(self, pids):
        return np.array([path_next(i, self.gf, self.hf) for i in pids], int)

    def get_rim_lengths(self):
        rs = self.get_rim_set()
        d = self.next_point(rs)
        rss = set(rs)
        m = np.array([x in rss for x in d], bool)
        s = np.asarray(rs)[m]
        d = d[m]
        Ps = self.points_scaled()
        return vecnorm(Ps[d] - Ps[s])

    # ---- tears
    def label_tear_points(self, pids):
        pids = [int(p) for p in pids]
        if len(set(pids)) != 3:
            raise RetistructError("Tears have to be defined by 3 different points")
        perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
        h = np.arange(len(self.P))
        best, tplmin = None, np.inf
        for p in perms:
            V0, VB, VF = pids[p[0]], pids[p[1]], pids[p[2]]
            tpl = path_length(V0, VF, self.gf, h, self.P) + path_length(V0, VB, self.gb, h, self.P)
            if tpl < tplmin:
                best, tplmin = [V0, VB, VF], tpl
        return best

    def compute_tear_relationships(self, tears=None):
        if tears is None:
            tears = self.tears
        N = len(self.P)
        h = np.arange(N)
        hf = h.copy()
        hb = h.copy()
        M = len(tears)
        i_parent = [0] * M
        Rset = [int(x) for x in self.gf if x != NA]
        TFset, TBset = [], []
        V0 = [t[0] for t in tears]
        VB = [t[1] for t in tears]
        VF = [t[2] for t in tears]
        for j in range(M):
            TFset.append(path(V0[j], VF[j], self.gf, h))
            TBset.append(path(V0[j], VB[j], self.gb, h))
            Rset = setdiff(Rset, setdiff(TFset[j], [VF[j]]))
            Rset = setdiff(Rset, setdiff(TBset[j], [VB[j]]))
        for j in range(M):
            pts = (V0[j], VF[j], VB[j])
            for k in range(M):
                if k == j:
                    continue
                if all(p in TFset[k] for p in pts):
                    i_parent[j] = k + 1
                    hf[VB[j]] = VF[j]
                    TFset[k] = setdiff(TFset[k], setdiff(TBset[j] + TFset[j], [VB[j], VF[j]]))
                elif all(p in TBset[k] for p in pts):
                    i_parent[j] = -(k + 1)
                    hb[VF[j]] = VB[j]
                    TBset[k] = setdiff(TBset[k], setdiff(TBset[j] + TFset[j], [VB[j], VF[j]]))
                else:
                    inner = set(TFset[k]) | set(TBset[k])
                    inner -= {VF[k], VB[k]}
                    if any(p in inner for p in pts):
                        raise RetistructError("Tear %d overlaps with tear %d" % (j + 1, k + 1))
            if i_parent[j] == 0:
                hf[VB[j]] = VF[j]
                hb[VF[j]] = VB[j]
        return dict(Rset=Rset, TFset=TFset, TBset=TBset, h=h, hf=hf, hb=hb)

    def add_tear(self, pids):
        t = self.label_tear_points(pids)
        tears = self.tears + [t]
        self.compute_tear_relationships(tears)  # raises if invalid
        self.tears = tears
        self.ensure_fixed_point_in_rim()

    def remove_tear(self, k):
        del self.tears[k]

    def check_tears(self):
        bad = []
        for k, t in enumerate(self.tears):
            if list(t) != self.label_tear_points(t):
                bad.append(k + 1)
        return bad

    def set_fixed_point(self, i0, name):
        self.i0 = int(i0)
        self.i0_name = name
        self.ensure_fixed_point_in_rim()

    def ensure_fixed_point_in_rim(self):
        Rset = self.get_rim_set()
        if self.i0 not in Rset:
            Ra = np.asarray(Rset)
            new = int(Ra[np.argmin(np.abs(Ra - self.i0))])
            if self.i0_name is not None:
                self.report("Warning: %s point has been moved to be in the rim" % self.i0_name)
            self.i0 = new

    # ---- rim / boundary sets
    def _rim_unstitched(self):
        TR = self.compute_tear_relationships(self.tears)
        CRset = self.Rset if self.Rset is not None else [int(x) for x in self.gf if x != NA]
        cs = set(CRset)
        return [x for x in TR["Rset"] if x in cs]

    def get_boundary_sets(self):
        UB = self._rim_unstitched()
        if not self.tears_stitched:
            return {"Rim": UB}
        Ps = self.points_scaled()
        Bsets, Blengths = [], []
        while UB:
            i = UB[0]
            j = path_next(i, self.gf, self.hf)
            B12 = path(i, j, self.gf, self.hf)
            B21 = path(j, i, self.gf, self.hf)
            BL = (path_length(i, j, self.gf, self.hf, Ps) + path_length(j, i, self.gf, self.hf, Ps))
            Bset = B12[1:] + B21[1:]
            Bsets.append(Bset)
            Blengths.append(BL)
            UB = setdiff(UB, Bset)
        out = {}
        k = int(np.argmax(Blengths))
        for m, b in enumerate(Bsets):
            out["Rim" if m == k else str(m + 1)] = b
        return out

    def get_rim_set(self):
        return self.get_boundary_sets()["Rim"]

    # ---- triangulation and stitching
    def triangulate(self, n=200, suppress_external_steiner=False):
        t = TriangulatedFragment(self.P, gf=self.gf, h=self.h, n=n,
                                 suppress_external_steiner=suppress_external_steiner,
                                 report=self.report)
        pids = self.add_points(t.P)
        self._map_fragment(t.gf, t.gb, pids)
        self.Tr = pids[t.Tr]
        self.Cu = pids[t.Cu]
        Ps = self.points_scaled()
        self.A = np.abs(tri_area_signed(Ps, self.Tr))
        self.L = vecnorm(Ps[self.Cu[:, 0]] - Ps[self.Cu[:, 1]])
        self.A_tot = float(self.A.sum())

    def insert_point(self, i0, i1, f):
        if not (self.gf[i0] == i1 or self.gf[i1] == i0):
            raise RetistructError("Points %d and %d are not connected by an edge" % (i0 + 1, i1 + 1))
        if f >= 1 or f <= 0:
            raise RetistructError("f argument should be between 0 and 1. f = %g" % f)
        p = (1 - f) * self.P[i0] + f * self.P[i1]
        if np.array_equal(p, self.P[i0]):
            return i0
        if np.array_equal(p, self.P[i1]):
            return i1
        n = int(self.add_points(p)[0])
        if self.gf[i0] == i1:
            self.gb[n] = i0
            self.gf[n] = i1
            self.gb[i1] = n
            self.gf[i0] = n
        else:
            self.gb[n] = i1
            self.gf[n] = i0
            self.gb[i0] = n
            self.gf[i1] = n
        self.hf[n] = n
        self.hb[n] = n
        return n

    def stitch_subpaths(self, VF0, VF1, VB0, VB1, epsilon):
        Ps = self.points_scaled()
        Sf = path_length(VF0, VF1, self.gf, self.hf, Ps)
        Sb = path_length(VB0, VB1, self.gb, self.hb, Ps)
        i0, j0 = VF0, VB0
        i = path_next(VF0, self.gf, self.hf)
        j = path_next(VB0, self.gb, self.hb)
        sf0 = sb0 = 0.0
        guard = 0
        while not (i == VF1 and j == VB1):
            guard += 1
            if guard > 100000:
                raise RetistructError("Stitching did not terminate")
            Ps = self.points_scaled()
            sf = path_length(VF0, i, self.gf, self.hf, Ps)
            sb = path_length(VB0, j, self.gb, self.hb, Ps)
            if sf - Sf > 1e-10 * Sf:
                raise RetistructError("Distance along forward path is greater than its length")
            if sb - Sb > 1e-10 * Sb:
                raise RetistructError("Distance along backward path is greater than its length")
            if sf / Sf <= sb / Sb:
                hmask = np.ones(len(self.h), bool)
                hmask[i] = False
                if np.any(self.h[hmask] == i):
                    pass
                elif self.hf[i0] == i:
                    self.h[i] = self.h[i0]
                elif abs(sf / Sf * Sb - sb) < epsilon:
                    self.h[i] = j
                else:
                    f = (sf / Sf * Sb - sb0) / (sb - sb0)
                    k = self.insert_point(j0, j, f)
                    self.h[k] = i
                    j0 = k
                    sb0 = sf / Sf * Sb
                i0 = i
                sf0 = sf
                i = path_next(i0, self.gf, self.hf)
            else:
                hmask = np.ones(len(self.h), bool)
                hmask[j] = False
                if np.any(self.h[hmask] == j):
                    pass
                elif self.hb[j0] == j:
                    self.h[j] = self.h[j0]
                elif abs(sb / Sb * Sf - sf) < epsilon:
                    self.h[j] = i
                else:
                    f = (sb / Sb * Sf - sf0) / (sf - sf0)
                    k = self.insert_point(i0, i, f)
                    self.h[k] = j
                    i0 = k
                    sf0 = sb / Sb * Sf
                j0 = j
                sb0 = sb
                j = path_next(j0, self.gb, self.hb)

    def stitch_tears(self):
        self.tears_stitched = True
        r = self.compute_tear_relationships(self.tears)
        if len(r["TFset"]) == 0:
            return
        self.Rset = r["Rset"]
        if self.i0 not in self.Rset:
            raise RetistructError("Fixed point %d is not in rim points" % (self.i0 + 1))
        self.hf = r["hf"].copy()
        self.hb = r["hb"].copy()
        self.h = r["h"].copy()
        for V0, VB, VF in self.tears:
            self.stitch_subpaths(V0, VF, V0, VB, epsilon=self.epsilon)
        R = np.asarray(self.Rset)
        self.h[R] = self.hf[R]
        while not np.all(self.h == self.h[self.h]):
            self.h = self.h[self.h]
        self.TFset = r["TFset"]
        self.TBset = r["TBset"]


# --------------------------------------------------------------------------- energy functions

def _f(x, x0):
    y = np.zeros_like(x)
    c1 = x <= 0
    c2 = (x > 0) & (x < x0)
    y[c1] = -(x[c1] - x0 / 2)
    if x0 > 0:
        y[c2] = 0.5 / x0 * (x0 - x[c2]) ** 2
    return y


def _fp(x, x0):
    y = np.zeros_like(x)
    c1 = x <= 0
    c2 = (x > 0) & (x < x0)
    y[c1] = -1
    if x0 > 0:
        y[c2] = -1 / x0 * (x0 - x[c2])
    return y


def _cross(a, b):
    return np.cross(a, b)


def Ecart(P, Cu, L, Tr, A, R, alpha, x0, nu):
    d = vecnorm(P[Cu[:, 1]] - P[Cu[:, 0]])
    l = 2 * R * np.arcsin(np.clip(d / 2 / R, -1, 1))
    EE = 0.5 / L.sum() * np.sum((l - L) ** 2 / L)
    EA = 0.0
    if alpha:
        a = -0.5 / R * np.sum(P[Tr[:, 0]] * _cross(P[Tr[:, 1]], P[Tr[:, 2]]), axis=1)
        EA = np.sum((A / A.mean()) ** nu * _f(a / A, x0))
    return EE + alpha * EA


def Fcart(P, C, L, Tr, A, R, alpha, x0, nu):
    dP = P[C[:, 1]] - P[C[:, 0]]
    d = vecnorm(dP)
    l = 2 * R * np.arcsin(np.clip(d / 2 / R, -1, 1))
    LL = np.r_[L, L]
    fac = 1 / L.sum() * (l - LL) / LL / LL
    F = _scatter_rows(C[:, 0], fac[:, None] * dP, len(P))
    if alpha:
        Tr3 = np.vstack([Tr, Tr[:, [1, 2, 0]], Tr[:, [2, 0, 1]]])
        A3 = np.r_[A, A, A]
        dAdPt1 = -0.5 / R * _cross(P[Tr3[:, 1]], P[Tr3[:, 2]])
        a = np.sum(P[Tr3[:, 0]] * dAdPt1, axis=1)
        dEdPt1 = -((A3 / A.mean()) ** nu * _fp(a / A3, x0) / A3)[:, None] * dAdPt1
        dEdpi = _scatter_rows(Tr3[:, 0], -dEdPt1, len(P))
        F = F - alpha * dEdpi
    return F


def _scatter_rows(idx, V, n):
    """Sum rows of V into an n x 3 array at row indices idx (R's sum_force_components)."""
    return np.column_stack([np.bincount(idx, weights=V[:, k], minlength=n) for k in range(V.shape[1])])


def Rcart(P, R, Rset, i0, phi0, lambda0):
    P = P.copy()
    mask = np.ones(len(P), bool)
    mask[Rset] = False
    rxy = vecnorm(P[Rset, :2])
    P[Rset, :2] = R * math.cos(phi0) * P[Rset, :2] / rxy[:, None]
    P[Rset, 2] = R * math.sin(phi0)
    P[mask] = R * P[mask] / vecnorm(P[mask])[:, None]
    P[i0] = R * np.array([math.cos(phi0) * math.cos(lambda0),
                          math.cos(phi0) * math.sin(lambda0),
                          math.sin(phi0)])
    return P


def flipped_triangles(phi, lam, Trt, R=1.0):
    P = sph2cart(phi, lam, R)
    P1, P2, P3 = P[Trt[:, 0]], P[Trt[:, 1]], P[Trt[:, 2]]
    cents = (P1 + P2 + P3) / 3
    normals = 0.5 * _cross(P2 - P1, P3 - P2)
    areas = -0.5 / R * np.sum(P1 * _cross(P2, P3), axis=1)
    flipped = -np.sum(cents * normals, axis=1) < 0
    return flipped, areas


def fire(r, force, restraint, m=1.0, dt=0.1, maxmove=1e2, dtmax=1.0, Nmin=5, finc=1.1,
         fdec=0.5, astart=0.1, fa=0.99, a=0.1, nstep=100, tol=1e-5):
    """Fast Inertial Relaxation Engine (Bitzek et al. 2006), as in Retistruct's fire.R."""
    Nsteps = 0
    conv = 1
    v = np.zeros_like(r)
    dt = min(dt, dtmax)
    m = np.asarray(m, float)
    mcol = m[:, None] if m.ndim == 1 else m
    for _ in range(nstep):
        f = force(r)
        rn = r / vecnorm(r)[:, None]
        frad2 = np.sum(f * rn, axis=1) ** 2
        ftan2 = np.sum(f * f, axis=1) - frad2
        ftanrms = math.sqrt(max(float(np.mean(ftan2)), 0.0))
        if ftanrms < tol:
            conv = 0
            break
        vf = np.sum(f * v, axis=1)
        if vf.sum() > 0:
            fn = vecnorm(f)
            fn[fn == 0] = 1.0
            v = (1 - a) * v + a * f / fn[:, None] * vecnorm(v)[:, None]
            if Nsteps > Nmin:
                dt = min(dt * finc, dtmax)
                a = a * fa
            Nsteps += 1
        else:
            v = np.zeros_like(r)
            a = astart
            dt = dt * fdec
            Nsteps = 0
        v = v + dt * f / mcol
        dr = dt * v
        normdr = math.sqrt(float(np.sum(dr * dr)))
        if normdr > maxmove:
            dr = maxmove * dr / normdr
        r = restraint(r + dr)
    return r, conv


def vmmin(fg, b, maxit=100, abstol=-np.inf, reltol=1.490116119384765625e-08):
    """Variable-metric (BFGS) minimiser: a line-by-line port of vmmin() in R's src/appl/optim.c,
    which is what optim(method="BFGS") uses. Returns (b, fail) where fail = 1 if maxit was reached."""
    stepredn, acctol, reltest = 0.2, 0.0001, 10.0
    b = np.array(b, float)
    n = len(b)
    f, g = fg(b)
    if not np.isfinite(f):
        raise RetistructError("initial value in 'vmmin' is not finite")
    Fmin = f
    gradcount = 1
    it = 1
    ilast = gradcount
    from scipy.linalg import blas
    symv = blas.dsymv
    syr2 = blas.dsyr2
    syr = blas.dsyr
    B = None
    while True:
        if ilast == gradcount:
            B = np.asfortranarray(np.eye(n))
        X = b.copy()
        c = g.copy()
        t = -symv(1.0, B, g, lower=1)
        gradproj = float(t @ g)
        if gradproj < 0.0:
            steplength = 1.0
            accpoint = False
            while True:
                bn = X + steplength * t
                count = int(np.sum(reltest + X == reltest + bn))
                if count < n:
                    fn_, gn_ = fg(bn)
                    f = fn_
                    accpoint = np.isfinite(f) and (f <= Fmin + gradproj * steplength * acctol)
                    if not accpoint:
                        steplength *= stepredn
                b = bn
                if count == n or accpoint:
                    break
            enough = (f > abstol) and abs(f - Fmin) > reltol * (abs(Fmin) + reltol)
            if not enough:
                count = n
                Fmin = f
            if count < n:
                Fmin = f
                g = gn_
                gradcount += 1
                it += 1
                t = steplength * t
                c = g - c
                D1 = float(t @ c)
                if D1 > 0:
                    Xv = symv(1.0, B, c, lower=1)
                    D2 = 1.0 + float(Xv @ c) / D1
                    # B += (D2 t t' - Xv t' - t Xv') / D1, updating the lower triangle in place
                    B = syr(D2 / D1, t, a=B, lower=1, overwrite_a=1)
                    B = syr2(-1.0 / D1, Xv, t, a=B, lower=1, overwrite_a=1)
                else:
                    ilast = gradcount
            else:
                if ilast < gradcount:
                    count = 0
                    ilast = gradcount
        else:
            count = 0
            if ilast == gradcount:
                count = n
            else:
                ilast = gradcount
        if it >= maxit:
            break
        if gradcount - ilast > 2 * n:
            ilast = gradcount
        if not (count != n or ilast != gradcount):
            break
    return b, (0 if it < maxit else 1)


def stretch_mesh(Cu, L, i_fix, P_fix):
    """Place free mesh points by spring relaxation with the rim fixed on a circle."""
    N = int(Cu.max()) + 1
    w = 1.0 / np.asarray(L, float)
    fixed = np.zeros(N, bool)
    fixed[i_fix] = True
    free = np.where(~fixed)[0]
    fidx = -np.ones(N, int)
    fidx[free] = np.arange(len(free))
    Pfull = np.zeros((N, 2))
    Pfull[i_fix] = P_fix
    diag = np.zeros(len(free))
    rows, cols, vals = [], [], []
    rhs = np.zeros((len(free), 2))
    for (a, b), wi in zip(Cu, w):
        for u, v in ((a, b), (b, a)):
            if fixed[u]:
                continue
            iu = fidx[u]
            if fixed[v]:
                diag[iu] += 2 * wi
                rhs[iu] += 2 * wi * Pfull[v]
            else:
                diag[iu] += wi
                rows.append(iu)
                cols.append(fidx[v])
                vals.append(-wi)
    M = sp.csr_matrix((vals, (rows, cols)), shape=(len(free), len(free))) + sp.diags(diag)
    M = M.tocsc()
    if len(free):
        Q = np.column_stack([spla.spsolve(M, rhs[:, 0]), spla.spsolve(M, rhs[:, 1])])
        Pfull[free] = Q
    return Pfull


# --------------------------------------------------------------------------- the reconstruction

class Reconstruction:
    """Port of ReconstructedOutline / RetinalReconstructedOutline."""

    def __init__(self, ol: RetinalOutline, n=200, alpha=8.0, x0=0.5, report=_default_report,
                 progress=None, should_stop=None):
        self.ol = ol
        self.n = n
        self.alpha = alpha
        self.x0 = x0
        self.report = report
        self.progress = progress or (lambda frac, msg: None)
        self.should_stop = should_stop or (lambda: False)

    # -- setup
    def load_outline(self):
        ol = self.ol
        if ol.i0_name is None:
            raise RetistructError("Neither the dorsal nor the nasal pole has been marked")
        bad = ol.check_tears()
        if bad:
            raise RetistructError("Invalid tears %s marked up. Move or redraw them." % bad)
        ol.lambda0 = 0.0
        if ol.i0_name == "Dorsal":
            ol.lambda0 = math.pi / 2
        if ol.i0_name == "Nasal":
            ol.lambda0 = 0.0 if ol.side == "Right" else math.pi
        self.report("Triangulating...")
        ol.triangulate(n=self.n)
        self.report("Stitching tears...")
        ol.stitch_tears()
        self.report("Triangulating stitched outline...")
        ol.triangulate(n=self.n, suppress_external_steiner=True)
        if not (-math.pi / 2 < ol.phi0 < math.pi / 2):
            raise RetistructError("The rim angle phi0 must be between -90 and 90 degrees (latitude of the rim; "
                                  "0 = equator). For a rim 111.5 degrees from the optic pole use phi0 = 21.5.")
        self.phi0 = ol.phi0
        self.lambda0 = ol.lambda0
        self.report("Merging points...")
        self.merge_points_edges()
        self.report("Projecting to sphere...")
        self.project_to_sphere()

    def merge_points_edges(self):
        ol = self.ol
        h = ol.h
        u, first = [], {}
        for x in h:
            if x not in first:
                first[x] = len(u)
                u.append(int(x))
        u = np.array(u, int)
        ht = np.array([first[x] for x in h], int)
        P = ol.points_scaled()
        self.Pt = P[u]
        self.Trt = ht[ol.Tr]
        Cut = np.sort(ht[ol.Cu], axis=1)
        keys = {}
        H = np.empty(len(Cut), int)
        for i, (a, b) in enumerate(Cut):
            k = (a, b)
            if k not in keys:
                keys[k] = len(keys)
            H[i] = keys[k]
        firsts = {}
        for i, hh in enumerate(H):
            if hh not in firsts:
                firsts[hh] = i
        order = sorted(firsts.keys())
        Uidx = np.array([firsts[hh] for hh in order], int)
        self.Cut = Cut[Uidx]
        self.Ht = H.copy()  # already consecutive in order of first appearance
        Lt = np.zeros(len(Uidx))
        cnt = np.zeros(len(Uidx))
        np.add.at(Lt, H, ol.L)
        np.add.at(cnt, H, 1)
        self.Lt = Lt / cnt
        Rset = ol.get_rim_set()
        seen, Rsett = set(), []
        for x in ht[Rset]:
            if x not in seen:
                seen.add(x)
                Rsett.append(int(x))
        self.Rsett = np.array(Rsett, int)
        self.i0t = int(ht[ol.i0])
        self.Ct = np.vstack([self.Cut, self.Cut[:, ::-1]])
        self.ht = ht
        self.u = u

    def project_to_sphere(self):
        Rsett = self.Rsett
        phi0 = self.phi0
        A_tot = self.ol.A_tot
        self.R = math.sqrt(A_tot / (2 * math.pi * (math.sin(phi0) + 1)))
        Lmap = {}
        for (a, b), l in zip(self.Cut, self.Lt):
            Lmap[(a, b)] = l
            Lmap[(b, a)] = l
        nR = len(Rsett)
        LR = np.empty(nR)
        for i in range(nR):
            key = (Rsett[i], Rsett[(i + 1) % nR])
            if key not in Lmap:
                raise RetistructError("Rim is not connected; check the tears")
            LR[i] = Lmap[key]
        angles = (np.cumsum(LR) - LR[0]) / LR.sum() * 2 * math.pi
        circ = np.column_stack([np.cos(angles), np.sin(angles)])
        Ps = stretch_mesh(self.Cut, self.Lt, Rsett, circ)
        x, y = Ps[:, 0], Ps[:, 1]
        phi = -math.pi / 2 + np.sqrt(x ** 2 + y ** 2) * (phi0 + math.pi / 2)
        phi[Rsett] = phi0
        lam = np.arctan2(y, x)
        lam = lam - lam[self.i0t] + self.lambda0
        self.phi = phi
        self.lam = lam
        self.Ps = Ps

    # -- energies on the parameter vector
    def _decode(self, p):
        Nt = len(self.Pt)
        phi = np.full(Nt, self.phi0)
        phi[self._free_phi] = p[:self._Nphi]
        lam = np.full(Nt, self.lambda0)
        lam[self._free_lam] = p[self._Nphi:]
        return phi, lam

    def _setup_free(self):
        Nt = len(self.Pt)
        mask = np.ones(Nt, bool)
        mask[self.Rsett] = False
        self._free_phi = np.where(mask)[0]
        mask = np.ones(Nt, bool)
        mask[self.i0t] = False
        self._free_lam = np.where(mask)[0]
        self._Nphi = len(self._free_phi)

    def E_and_grad(self, p, alpha, x0, nu):
        phi, lam = self._decode(p)
        R = self.R
        cosp, sinp = np.cos(phi), np.sin(phi)
        cosl, sinl = np.cos(lam), np.sin(lam)
        P = R * np.column_stack([cosp * cosl, cosp * sinl, sinp])
        E = Ecart(P, self.Cut, self.Lt, self.Trt, self.ol.A, R, alpha, x0, nu)
        dEdp = -Fcart(P, self.Ct, self.Lt, self.Trt, self.ol.A, R, alpha, x0, nu)
        dp_dphi = R * np.column_stack([-sinp * cosl, -sinp * sinl, cosp])
        dp_dlam = R * np.column_stack([-cosp * sinl, cosp * cosl, np.zeros_like(cosp)])
        g_phi = np.sum(dEdp * dp_dphi, axis=1)
        g_lam = np.sum(dEdp * dp_dlam, axis=1)
        return E, np.r_[g_phi[self._free_phi], g_lam[self._free_lam]]

    def energy(self, alpha=None, x0=None, nu=1.0):
        P = sph2cart(self.phi, self.lam, self.R)
        return Ecart(P, self.Cut, self.Lt, self.Trt, self.ol.A, self.R,
                     self.alpha if alpha is None else alpha, self.x0 if x0 is None else x0, nu)

    def _after_step(self, alpha, x0, nu, label):
        self.E_tot = Ecart(sph2cart(self.phi, self.lam, self.R), self.Cut, self.Lt, self.Trt,
                           self.ol.A, self.R, alpha, x0, nu)
        self.E_l = Ecart(sph2cart(self.phi, self.lam, self.R), self.Cut, self.Lt, self.Trt,
                         self.ol.A, self.R, 0, x0, nu)
        fl, _ = flipped_triangles(self.phi, self.lam, self.Trt, self.R)
        self.nflip = int(fl.sum())
        self.report("%s: E = %8.5f | E_L = %8.5f | E_A = %8.5f | %3d flipped triangles"
                    % (label, self.E_tot, self.E_l, self.E_tot - self.E_l, self.nflip))

    def optimise_mapping(self, alpha, x0, nu, label="BFGS"):
        """R's optim(method="BFGS") with default settings, restarted until it converges,
        exactly as in Retistruct's optimiseMapping()."""
        self._setup_free()
        p = np.r_[self.phi[self._free_phi], self.lam[self._free_lam]]
        fn = lambda q: self.E_and_grad(q, alpha, x0, nu)
        for k in range(1000):
            if self.should_stop():
                raise RetistructError("Stopped")
            p, fail = vmmin(fn, p, maxit=100)
            if not fail:
                break
            if k % 10 == 9:
                self.report("  %s: still optimising, E = %.5f" % (label, fn(p)[0]))
        self.phi, self.lam = self._decode(p)
        self._after_step(alpha, x0, nu, label)

    def optimise_mapping_cart(self, alpha, x0, nu, dtmax=500, maxmove=None, tol=1e-5):
        R = self.R
        Rset, i0t = self.Rsett, self.i0t
        x = sph2cart(self.phi, self.lam, R)
        minL = np.full(len(self.Pt), np.inf)
        np.minimum.at(minL, self.Cut[:, 0], self.Lt)
        np.minimum.at(minL, self.Cut[:, 1], self.Lt)
        m = 1 / minL
        m = m / m.mean()
        A = self.ol.A
        force = lambda X: Fcart(X, self.Ct, self.Lt, self.Trt, A, R, alpha, x0, nu)
        restraint = lambda X: Rcart(X, R, Rset, i0t, self.phi0, self.lambda0)
        conv, count = 1, 50
        while conv and count:
            if self.should_stop():
                raise RetistructError("Stopped")
            x, conv = fire(x, force, restraint, m=m, dt=1, nstep=200, dtmax=dtmax,
                           maxmove=maxmove, tol=tol)
            count -= 1
            self.phi, self.lam = cart2sph(x)
            self.progress(0.25 + 0.35 * (50 - count) / 50, "FIRE")
        self._after_step(alpha, x0, nu, "FIRE")

    def reconstruct(self):
        self.progress(0.02, "Preparing mesh")
        self.load_outline()
        fl, _ = flipped_triangles(self.phi, self.lam, self.Trt, self.R)
        self.nflip0 = int(fl.sum())
        self.report("Optimising mapping with no area constraint...")
        self.progress(0.1, "Optimising (no area constraint)")
        self.optimise_mapping(alpha=0, x0=0, nu=1, label="Step 1")
        if self.should_stop():
            raise RetistructError("Stopped")
        self.report("Optimising mapping with area constraint using FIRE...")
        self.progress(0.25, "Optimising (FIRE)")
        self.optimise_mapping_cart(alpha=self.alpha, x0=self.x0, nu=1, dtmax=500,
                                   maxmove=0.002 * math.sqrt(self.ol.A_tot), tol=1e-5)
        self.report("Optimising mapping with strong area constraint...")
        self.progress(0.65, "Optimising (strong area constraint)")
        self.optimise_mapping(alpha=self.alpha, x0=self.x0, nu=1, label="Step 3")
        self.report("Optimising mapping with weak area constraint...")
        self.progress(0.85, "Optimising (weak area constraint)")
        self.optimise_mapping(alpha=self.alpha, x0=self.x0, nu=0.5, label="Step 4")
        self.report("Mapping optimised. Deformation eL: %.5f ; %d flipped triangles."
                    % (math.sqrt(self.E_l), self.nflip))
        self.progress(1.0, "Done")

    # -- results
    def strains(self):
        lt = self.R * central_angle(self.phi[self.Cut[:, 0]], self.lam[self.Cut[:, 0]],
                                    self.phi[self.Cut[:, 1]], self.lam[self.Cut[:, 1]])
        return lt / self.Lt

    def mesh_flat(self):
        """Flat (pixel) mesh points, triangles and the sphere coordinates of each flat point."""
        ol = self.ol
        return ol.P, ol.Tr, self.phi[self.ht], self.lam[self.ht]

    def map_flat_to_sphere(self, XY):
        """Map flat points (same frame as the outline, pixels) to (phi, lambda); NaN outside."""
        P, T, ph, la = self.mesh_flat()
        XY = np.atleast_2d(np.asarray(XY, float))
        tri_idx, bary = locate_in_mesh(P, T, XY)
        out_phi = np.full(len(XY), np.nan)
        out_lam = np.full(len(XY), np.nan)
        ok = tri_idx >= 0
        if ok.any():
            U = sph2cart(ph, la, 1.0)
            Tk = T[tri_idx[ok]]
            C = (bary[ok, 0:1] * U[Tk[:, 0]] + bary[ok, 1:2] * U[Tk[:, 1]] + bary[ok, 2:3] * U[Tk[:, 2]])
            p, l = cart2sph(C)
            out_phi[ok] = p
            out_lam[ok] = l
        out_lam = self.ol.flip_lam(out_lam)
        return out_phi, out_lam, tri_idx

    def tear_coords(self):
        out = []
        for TF in self.ol.TFset:
            j = self.ht[np.asarray(TF, int)]
            lam = self.ol.flip_lam(self.lam[j])
            out.append((self.phi[j], lam))
        return out


def locate_in_mesh(P, T, XY):
    """Return triangle index (-1 if outside) and barycentric coordinates for points XY."""
    import matplotlib.tri as mtri
    XY = np.asarray(XY, float)
    idx = np.full(len(XY), -1, int)
    try:
        trg = mtri.Triangulation(P[:, 0], P[:, 1], T)
        finder = trg.get_trifinder()
        idx = np.asarray(finder(XY[:, 0], XY[:, 1]), int)
    except Exception:
        idx = _brute_locate(P, T, XY)
    bary = np.full((len(XY), 3), np.nan)
    ok = idx >= 0
    if ok.any():
        Tk = T[idx[ok]]
        a, b, c = P[Tk[:, 0], :2], P[Tk[:, 1], :2], P[Tk[:, 2], :2]
        bary[ok] = _bary(a, b, c, XY[ok])
    return idx, bary


def _bary(a, b, c, p):
    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = np.sum(v0 * v0, 1)
    d01 = np.sum(v0 * v1, 1)
    d11 = np.sum(v1 * v1, 1)
    d20 = np.sum(v2 * v0, 1)
    d21 = np.sum(v2 * v1, 1)
    den = d00 * d11 - d01 * d01
    w1 = (d11 * d20 - d01 * d21) / den
    w2 = (d00 * d21 - d01 * d20) / den
    return np.column_stack([1 - w1 - w2, w1, w2])


def _brute_locate(P, T, XY, chunk=2000):
    idx = np.full(len(XY), -1, int)
    a, b, c = P[T[:, 0], :2], P[T[:, 1], :2], P[T[:, 2], :2]
    for s in range(0, len(XY), chunk):
        pts = XY[s:s + chunk]
        for k in range(len(T)):
            w = _bary(np.repeat(a[k:k + 1], len(pts), 0), np.repeat(b[k:k + 1], len(pts), 0),
                      np.repeat(c[k:k + 1], len(pts), 0), pts)
            inn = np.all(w >= -1e-9, axis=1) & (idx[s:s + chunk] < 0)
            idx[s:s + chunk][inn] = k
    return idx
