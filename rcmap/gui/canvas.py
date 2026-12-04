"""What is drawn on top of the picture (outline, optic disc, dorsal/nasal marks, tears, cells) and the
mouse tools that change the geometry. Every change goes through Markup.change(), which records it for
Undo and tells the window the retina has changed.
"""
from __future__ import annotations

import copy

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.geometry import Geometry, self_crossings

PALETTE = ["#ff4040", "#40ff40", "#4aa8ff", "#ff40ff", "#40ffff", "#ffff40", "#ff9a3c", "#ffffff"]


def count_colour(count, k):
    c = count.get("colour") if isinstance(count, dict) else None
    q = QtGui.QColor(c) if c else QtGui.QColor()
    return q if q.isValid() else QtGui.QColor(PALETTE[k % len(PALETTE)])


def _pen(col, w=1.5, style=QtCore.Qt.SolidLine):
    p = QtGui.QPen(QtGui.QColor(col), w, style)
    p.setCosmetic(True)
    return p


class GeometryItem(QtWidgets.QGraphicsItem):
    """Outline, OD, dorsal/nasal, tears and any draft of the active tool, in one item (um)."""

    def __init__(self, geometry):
        super().__init__()
        self.g = geometry
        self.draft = None             # (kind, points) drawn by the active tool
        self.show_vertices = False
        self.highlight = None         # ("vertex", i) / ("tear", k)
        self.setZValue(10)
        self._rect = QtCore.QRectF()
        self.recompute()

    def recompute(self, outline_changed=True):
        self.prepareGeometryChange()
        if outline_changed:
            O = self.g.outline
            self._outline_poly = self._poly(O, close=True) if len(O) >= 2 else QtGui.QPolygonF()
            self.crossing = bool(len(O) >= 4 and self_crossings(O))
        pts = [self.g.outline] if len(self.g.outline) else []
        if self.g.od:
            o = self.g.od
            r = o.get("r") or 0.0
            pts.append(np.array([[o["x"] - r, o["y"] - r], [o["x"] + r, o["y"] + r]]))
        for m in (self.g.dorsal, self.g.nasal):
            if m is not None:
                pts.append(np.array([m]))
        if self.draft and len(self.draft[1]):
            pts.append(np.asarray(self.draft[1]).reshape(-1, 2))
        if pts:
            P = np.vstack(pts)
            lo, hi = P.min(0), P.max(0)
            m = 0.1 * max(1.0, *(hi - lo))
            self._rect = QtCore.QRectF(lo[0] - m, lo[1] - m, hi[0] - lo[0] + 2 * m, hi[1] - lo[1] + 2 * m)
        else:
            self._rect = QtCore.QRectF()
        self.update()

    def boundingRect(self):
        return self._rect

    def move_vertex(self, i, p):
        """Quick redraw while a point is dragged (the full check runs when it is let go)."""
        q = QtCore.QPointF(float(p[0]), float(p[1]))
        self._outline_poly[i] = q
        if i == 0:
            self._outline_poly[len(self._outline_poly) - 1] = q
        self.update()

    @staticmethod
    def _poly(P, close=False):
        poly = QtGui.QPolygonF([QtCore.QPointF(float(x), float(y)) for x, y in P])
        if close and len(P):
            poly.append(poly[0])
        return poly

    def _label(self, painter, pos, text, col):
        t = painter.worldTransform()
        p = t.map(QtCore.QPointF(*pos))
        painter.save()
        painter.resetTransform()
        f = painter.font()
        f.setBold(True)
        f.setPointSizeF(11)
        painter.setFont(f)
        r = QtCore.QRectF(p.x() + 7, p.y() - 20, 60, 18)
        painter.setPen(QtGui.QColor(0, 0, 0))
        painter.drawText(r.translated(1, 1), QtCore.Qt.AlignLeft, text)
        painter.setPen(QtGui.QColor(col))
        painter.drawText(r, QtCore.Qt.AlignLeft, text)
        painter.restore()

    def _dot(self, painter, pos, col, r_px=5):
        s = painter.worldTransform().m11()
        r = r_px / max(1e-9, s)
        painter.setPen(_pen("black", 1))
        painter.setBrush(QtGui.QColor(col))
        painter.drawEllipse(QtCore.QPointF(*pos), r, r)
        painter.setBrush(QtCore.Qt.NoBrush)

    def paint(self, painter, option, widget=None):
        g = self.g
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        O = g.outline
        if len(O) >= 2:
            painter.setPen(_pen("#ff5050" if self.crossing else "#ffd400", 2))
            painter.drawPolyline(self._outline_poly)
            if self.show_vertices:
                s = painter.worldTransform().m11()
                r = 3 / max(1e-9, s)
                vis = option.exposedRect
                n_vis = np.sum((O[:, 0] >= vis.left()) & (O[:, 0] <= vis.right()) & (O[:, 1] >= vis.top()) & (O[:, 1] <= vis.bottom()))
                if n_vis < 1500:
                    painter.setPen(_pen("black", 1))
                    painter.setBrush(QtGui.QColor("#ffd400"))
                    for x, y in O:
                        if vis.contains(QtCore.QPointF(x, y)):
                            painter.drawRect(QtCore.QRectF(x - r, y - r, 2 * r, 2 * r))
                    painter.setBrush(QtCore.Qt.NoBrush)
            if self.highlight and self.highlight[0] == "vertex" and self.highlight[1] < len(O):
                self._dot(painter, O[self.highlight[1]], "#ffffff", 6)
        # tears
        if len(O) >= 4:
            for k, (ia, i1, i2) in enumerate(g.tear_indices()):
                hot = self.highlight == ("tear", k)
                painter.setPen(_pen("#ffffff" if hot else "#ff3b3b", 3 if hot else 2))
                A, B, C = O[ia], O[i1], O[i2]
                painter.drawPolyline(self._poly([B, A, C]))
                self._dot(painter, A, "#ff3b3b", 4)
                self._dot(painter, B, "#ffb0b0", 3)
                self._dot(painter, C, "#ffb0b0", 3)
                self._label(painter, A, str(k + 1), "#ff8080")
        # optic disc
        if g.od:
            o = g.od
            painter.setPen(_pen("#00e5ff", 2))
            if o.get("r"):
                painter.drawEllipse(QtCore.QPointF(o["x"], o["y"]), o["r"], o["r"])
            s = 6 / max(1e-9, painter.worldTransform().m11())
            painter.drawLine(QtCore.QPointF(o["x"] - s, o["y"]), QtCore.QPointF(o["x"] + s, o["y"]))
            painter.drawLine(QtCore.QPointF(o["x"], o["y"] - s), QtCore.QPointF(o["x"], o["y"] + s))
            self._label(painter, (o["x"], o["y"]), "OD", "#00e5ff")
        for m, lab, col in ((g.dorsal, "D", "#3cff6e"), (g.nasal, "N", "#ff9a3c")):
            if m is not None:
                if len(O) and g.od:
                    painter.setPen(_pen(col, 1, QtCore.Qt.DashLine))
                    painter.drawLine(QtCore.QPointF(g.od["x"], g.od["y"]), QtCore.QPointF(*m))
                self._dot(painter, m, col, 7)
                self._label(painter, m, lab, col)
        # draft of the active tool
        if self.draft:
            kind, P = self.draft
            P = np.asarray(P).reshape(-1, 2)
            if kind == "outline" and len(P):
                painter.setPen(_pen("#ffffff", 1.5, QtCore.Qt.DashLine))
                painter.drawPolyline(self._poly(P))
            elif kind == "tear" and len(P):
                painter.setPen(_pen("#ffffff", 2, QtCore.Qt.DashLine))
                if len(P) >= 2:
                    painter.drawPolyline(self._poly([P[1], P[0]] + ([P[2]] if len(P) > 2 else [])))
                for q in P:
                    self._dot(painter, q, "#ffffff", 4)
            elif kind == "od" and len(P) == 2:
                painter.setPen(_pen("#ffffff", 1.5, QtCore.Qt.DashLine))
                r = float(np.hypot(*(P[1] - P[0])))
                painter.drawEllipse(QtCore.QPointF(*P[0]), r, r)


class CellsItem(QtWidgets.QGraphicsItem):
    """Dots of every count; drawn as round points of a fixed screen size, so 100,000 cells stay quick."""

    def __init__(self):
        super().__init__()
        self.layers = []        # [(name, QColor, Nx2 array, visible)]
        self.dot_px = 4.0
        self.alpha = 0.85
        self._rect = QtCore.QRectF()
        self.setZValue(5)

    def set_cells(self, cells, counts):
        self.prepareGeometryChange()
        self.layers = []
        names = list(dict.fromkeys([c["name"] for c in counts] + list(cells.counts()))) if len(cells) else []
        info = {c["name"]: c for c in counts}
        for k, nm in enumerate(names):
            P = cells.xy(cells.select(nm))
            if len(P):
                poly = QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in P])
                self.layers.append([nm, count_colour(info.get(nm, {}), k), P, True, poly])
        allp = np.vstack([l[2] for l in self.layers]) if self.layers else np.zeros((0, 2))
        if len(allp):
            lo, hi = allp.min(0), allp.max(0)
            self._rect = QtCore.QRectF(lo[0] - 50, lo[1] - 50, hi[0] - lo[0] + 100, hi[1] - lo[1] + 100)
        else:
            self._rect = QtCore.QRectF()
        self.update()

    def boundingRect(self):
        return self._rect

    def paint(self, painter, option, widget=None):
        r = option.exposedRect
        for nm, col, P, vis, poly in self.layers:
            if not vis:
                continue
            m = (P[:, 0] >= r.left()) & (P[:, 0] <= r.right()) & (P[:, 1] >= r.top()) & (P[:, 1] <= r.bottom())
            nvis = int(m.sum())
            if not nvis:
                continue
            c = QtGui.QColor(col)
            c.setAlphaF(self.alpha)
            pen = QtGui.QPen(c, self.dot_px)
            pen.setCosmetic(True)
            pen.setCapStyle(QtCore.Qt.RoundCap)
            painter.setPen(pen)
            if nvis > 0.5 * len(P):
                painter.drawPoints(poly)
            else:
                painter.drawPoints(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in P[m]]))


# ============================================================================================ undo
class GeometryCommand(QtGui.QUndoCommand):
    def __init__(self, markup, before, after, label):
        super().__init__(label)
        self.m, self.before, self.after = markup, before, after
        self._first = True

    def redo(self):
        if self._first:          # the change is already applied when the command is pushed
            self._first = False
            return
        self.m._apply(self.after)

    def undo(self):
        self.m._apply(self.before)


class Markup(QtCore.QObject):
    """The geometry being edited, its picture item and the undo stack."""
    changed = QtCore.Signal(str)        # what changed: "outline", "od", "dorsal", "nasal", "tears", "all"

    def __init__(self, geometry=None):
        super().__init__()
        self.g = geometry or Geometry()
        self.item = GeometryItem(self.g)
        self.undo = QtGui.QUndoStack(self)
        self._before = None

    def set_geometry(self, g):
        self.g = g
        self.item.g = g
        self.undo.clear()
        self.item.recompute()
        self.changed.emit("all")

    def _apply(self, d):
        g = Geometry.from_dict(d)
        for k in ("outline", "image_size_um", "od", "dorsal", "nasal", "tears", "sources", "flip_offset_um"):
            setattr(self.g, k, getattr(g, k))
        self.item.recompute()
        self.changed.emit("all")

    def begin(self):
        self._before = copy.deepcopy(self.g.to_dict())

    def commit(self, what, label):
        if self._before is None:
            return
        after = copy.deepcopy(self.g.to_dict())
        if after != self._before:
            self.g.sources[what] = "drawn in Retina Count and Map"
            after = copy.deepcopy(self.g.to_dict())
            self.undo.push(GeometryCommand(self, self._before, after, label))
            self.changed.emit(what)
        self._before = None
        self.item.recompute()

    def change(self, what, label, fn):
        """Run fn() as one undoable change."""
        self.begin()
        fn()
        self.commit(what, label)


# ============================================================================================ tools
class Tool:
    cursor = QtCore.Qt.CrossCursor
    help = ""

    def __init__(self, markup):
        self.m = markup

    def enter(self, view):
        pass

    def leave(self, view):
        self.m.item.draft = None
        self.m.item.highlight = None
        self.m.item.show_vertices = False
        self.m.item.recompute()

    def press(self, view, p, e):
        pass

    def move(self, view, p, e):
        pass

    def release(self, view, p, e):
        pass

    def double(self, view, p, e):
        pass

    def key(self, view, e):
        return False


def _nearest(P, p):
    if not len(P):
        return -1, np.inf
    d = np.hypot(P[:, 0] - p[0], P[:, 1] - p[1])
    i = int(np.argmin(d))
    return i, float(d[i])


def _nearest_edge(P, p):
    """Index i of the edge P[i]-P[i+1] nearest to p, and the distance."""
    A, B = P, np.roll(P, -1, axis=0)
    AB = B - A
    t = np.clip(np.einsum("ij,ij->i", p - A, AB) / np.maximum(1e-12, np.einsum("ij,ij->i", AB, AB)), 0, 1)
    Q = A + t[:, None] * AB
    d = np.hypot(*(Q - p).T)
    i = int(np.argmin(d))
    return i, float(d[i]), Q[i]


class DrawOutlineTool(Tool):
    help = ("Click round the edge of the retina, or hold the button down and trace. Double-click or press "
            "Enter to close the outline. Backspace removes the last point, Esc gives up.")

    def enter(self, view):
        self.pts, self.down = [], False

    def press(self, view, p, e):
        if e.button() != QtCore.Qt.LeftButton:
            return
        self.down = True
        self.pts.append(p)
        self._show()

    def move(self, view, p, e):
        if self.down and self.pts and np.hypot(*(p - self.pts[-1])) > view.screen_tol_um(6):
            self.pts.append(p)
            self._show()
        elif self.pts:
            self.m.item.draft = ("outline", np.array(self.pts + [p]))
            self.m.item.update()

    def release(self, view, p, e):
        self.down = False

    def double(self, view, p, e):
        self.finish()

    def _show(self):
        self.m.item.draft = ("outline", np.array(self.pts))
        self.m.item.recompute(outline_changed=False)

    def finish(self):
        P = np.array(self.pts)
        if len(P) < 4:
            return
        keep = np.r_[True, np.hypot(*np.diff(P, axis=0).T) > 1e-6]
        P = P[keep]

        def do():
            self.m.g.outline = P
        self.m.change("outline", "Draw outline", do)
        self.pts = []
        self.m.item.draft = None
        self.m.item.recompute()

    def key(self, view, e):
        if e.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            self.finish()
            return True
        if e.key() == QtCore.Qt.Key_Backspace and self.pts:
            self.pts.pop()
            self._show()
            return True
        if e.key() == QtCore.Qt.Key_Escape:
            self.pts = []
            self.m.item.draft = None
            self.m.item.recompute()
            return True
        return False


class EditOutlineTool(Tool):
    help = ("Drag a point to move it. Shift-click on the line adds a point; Alt-click (Option on a Mac) or "
            "right-click a point deletes it. Tears follow the outline.")

    def enter(self, view):
        self.m.item.show_vertices = True
        self.m.item.update()
        self.drag = None

    def press(self, view, p, e):
        O = self.m.g.outline
        if not len(O):
            return
        tol = view.screen_tol_um(8)
        i, d = _nearest(O, p)
        if (e.button() == QtCore.Qt.RightButton or e.modifiers() & QtCore.Qt.AltModifier) and d < tol:
            if len(O) <= 4:
                return
            self.m.change("outline", "Delete outline point", lambda: setattr(self.m.g, "outline", np.delete(O, i, axis=0)))
            return
        if e.modifiers() & QtCore.Qt.ShiftModifier:
            j, de, q = _nearest_edge(O, p)
            if de < tol:
                self.m.change("outline", "Add outline point", lambda: setattr(self.m.g, "outline", np.insert(O, j + 1, q, axis=0)))
            return
        if d < tol:
            self.m.begin()
            self.drag = i

    def move(self, view, p, e):
        O = self.m.g.outline
        if self.drag is not None:
            O[self.drag] = p
            self.m.item.move_vertex(self.drag, p)
            return
        if len(O):
            i, d = _nearest(O, p)
            hl = ("vertex", i) if d < view.screen_tol_um(8) else None
            if hl != self.m.item.highlight:
                self.m.item.highlight = hl
                self.m.item.update()

    def release(self, view, p, e):
        if self.drag is not None:
            self.drag = None
            self.m.commit("outline", "Move outline point")


class ODTool(Tool):
    help = "Click the centre of the optic disc and drag out to its edge."

    def press(self, view, p, e):
        if e.button() == QtCore.Qt.LeftButton:
            self.c = p
            self.m.item.draft = ("od", np.array([p, p]))

    def move(self, view, p, e):
        if self.m.item.draft and self.m.item.draft[0] == "od":
            self.m.item.draft = ("od", np.array([self.c, p]))
            self.m.item.recompute(outline_changed=False)

    def release(self, view, p, e):
        if not (self.m.item.draft and self.m.item.draft[0] == "od"):
            return
        r = float(np.hypot(*(p - self.c)))
        if r < view.screen_tol_um(4):           # a plain click keeps the old radius (or 100 um)
            r = (self.m.g.od.get("r") if self.m.g.od else None) or 100.0
        c = self.c
        self.m.item.draft = None
        self.m.change("od", "Place optic disc", lambda: setattr(self.m.g, "od", {"x": float(c[0]), "y": float(c[1]), "r": r}))


class MarkTool(Tool):
    """Dorsal or nasal mark: a point on the outline (snapped to the nearest outline point)."""

    def __init__(self, markup, which):
        super().__init__(markup)
        self.which = which
        self.help = ("Click the %s edge of the retina (the mark snaps to the outline). It can be moved at any time, "
                     "also after reconstruction: the maps turn to match." % which)

    def press(self, view, p, e):
        if e.button() != QtCore.Qt.LeftButton:
            return
        O = self.m.g.outline
        q = O[_nearest(O, p)[0]] if len(O) else p
        q = (float(q[0]), float(q[1]))
        self.m.change(self.which, "Place %s mark" % self.which, lambda: setattr(self.m.g, self.which, q))


class TearTool(Tool):
    help = ("Click the tip (apex) of a cut, then the outline on one side of it, then the other side. "
            "Each click snaps to the outline. Drag a tear's point to move it; right-click or Alt-click a "
            "tear to delete it. Esc gives up the tear being drawn.")

    def enter(self, view):
        self.pts, self.drag = [], None

    def _snap(self, p, view=None):
        """The nearest outline point; when none is close (a coarse outline), the nearest spot on the
        line, which becomes a new outline point when the tear is added."""
        O = self.m.g.outline
        i, d = _nearest(O, p)
        if view is not None and d > view.screen_tol_um(8):
            j, de, q = _nearest_edge(O, p)
            if de < d:
                return np.asarray(q, float).copy()
        return O[i].copy()

    def _ensure_vertices(self, pts):
        O = self.m.g.outline
        for q in pts:
            i, d = _nearest(O, q)
            if d > 1e-6:
                j = _nearest_edge(O, q)[0]
                O = np.insert(O, j + 1, q, axis=0)
        self.m.g.outline = O

    def _hit(self, view, p):
        tol = view.screen_tol_um(8)
        best = None
        for k, t in enumerate(self.m.g.tears):
            for key in ("apex", "a", "b"):
                d = float(np.hypot(*(np.asarray(t[key]) - p)))
                if d < tol and (best is None or d < best[2]):
                    best = (k, key, d)
        return best

    def press(self, view, p, e):
        if len(self.m.g.outline) < 4:
            return
        hit = self._hit(view, p) if not self.pts else None
        if hit and (e.button() == QtCore.Qt.RightButton or e.modifiers() & QtCore.Qt.AltModifier):
            k = hit[0]
            self.m.change("tears", "Delete tear", lambda: self.m.g.tears.pop(k))
            return
        if e.button() != QtCore.Qt.LeftButton:
            return
        if hit:
            self.m.begin()
            self.drag = hit[:2]
            return
        self.pts.append(self._snap(p, view))
        if len(self.pts) == 3:
            P = [tuple(map(float, q)) for q in self.pts]
            self.pts = []
            self.m.item.draft = None

            def add():
                self._ensure_vertices(P)
                self.m.g.tears.append({"apex": P[0], "a": P[1], "b": P[2]})
            self.m.change("tears", "Add tear", add)
        else:
            self.m.item.draft = ("tear", np.array(self.pts))
            self.m.item.recompute(outline_changed=False)

    def move(self, view, p, e):
        if self.drag is not None:
            k, key = self.drag
            self.m.g.tears[k][key] = tuple(map(float, self._snap(p)))
            self.m.item.update()
            return
        if self.pts:
            self.m.item.draft = ("tear", np.array(self.pts + [self._snap(p, view)]))
            self.m.item.update()
            return
        hit = self._hit(view, p)
        hl = ("tear", hit[0]) if hit else None
        if hl != self.m.item.highlight:
            self.m.item.highlight = hl
            self.m.item.update()

    def release(self, view, p, e):
        if self.drag is not None:
            self.drag = None
            self.m.commit("tears", "Move tear point")

    def key(self, view, e):
        if e.key() == QtCore.Qt.Key_Escape and self.pts:
            self.pts = []
            self.m.item.draft = None
            self.m.item.recompute()
            return True
        return False
