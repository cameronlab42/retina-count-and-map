"""Step 2, Count: CellCount's way of counting (map of similar regions, paint, find, check, review,
manual count) on the shared picture. The engine is CellCount 1.3's own Project class, so its working
files stay in <picture>_cellcount_regions/ and CellCount 1.3 can still open the same work. Every
change to the cells is copied into the retina's cells.csv.

The outline, optic disc and dorsal mark come from the Retina step (drawn once).
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
from PIL import Image
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.cells import CellTable
from .style import primary

LABEL_COL = {1: (255, 225, 25), 2: (0, 140, 255), 3: (0, 140, 255), 4: (255, 60, 200)}
PROB_COL = (0, 255, 120)
FIND_PAL = [(255, 230, 25), (150, 150, 150), (255, 140, 0)]
REVIEW_PAL = [(255, 230, 25), (255, 48, 48), (48, 255, 96), (255, 140, 0)]
# colours offered for the cell outlines (red and green are kept for wrong and added cells)
ROI_COLOURS = {"Yellow": (255, 230, 25), "Cyan": (0, 230, 255), "Magenta": (255, 60, 255),
               "White": (255, 255, 255), "Blue": (70, 120, 255)}


def _cc():
    """CellCount modules (imported late: they sit beside rcmap/)."""
    from cellcount import detect, features, model, project, regions
    return project, model, regions, features, detect


def models_dir():
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    d = os.path.join(here, "models")
    os.makedirs(d, exist_ok=True)
    return d


def model_start_dir():
    """The new app's models folder, or CellCount's (beside it on the Mac) when that holds models."""
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cc = os.path.join(os.path.dirname(here), "CellCount", "models")
    own = models_dir()
    if not any(f.endswith(".ccmodel") for f in os.listdir(own)) and os.path.isdir(cc):
        return cc
    return own


# ============================================================================================ overlay
class CountOverlay(QtWidgets.QGraphicsItem):
    """Prediction, painted labels, region map, found/reviewed cells and review boxes, drawn from the
    engine's arrays (image px) onto the micrometre scene."""

    def __init__(self, step):
        super().__init__()
        self.s = step
        self.setZValue(4)
        self.setFlag(QtWidgets.QGraphicsItem.ItemUsesExtendedStyleOption, True)

    def boundingRect(self):
        p = self.s.proj
        if p is None:
            return QtCore.QRectF()
        um = p.um_per_px
        return QtCore.QRectF(0, 0, p.src.width * um, p.src.height * um)

    # ---- raster part (prediction, labels, map tint, review dimming)
    def _raster(self, painter, exposed, s_px):
        s, p = self.s, self.s.proj
        um = p.um_per_px
        ix0, iy0, ix1, iy1 = exposed.left() / um, exposed.top() / um, exposed.right() / um, exposed.bottom() / um
        ix0, iy0 = max(0.0, ix0), max(0.0, iy0)
        ix1, iy1 = min(float(p.src.width), ix1), min(float(p.src.height), iy1)
        if ix1 <= ix0 or iy1 <= iy0:
            return
        dw, dh = max(1, int(round((ix1 - ix0) * s_px))), max(1, int(round((iy1 - iy0) * s_px)))
        if dw * dh > 9e6:
            return
        mode = s.mode
        rgba = None
        f = p.f if p.work is not None else 1.0

        def layer():
            nonlocal rgba
            if rgba is None:
                rgba = np.zeros((dh, dw, 4), np.float32)
            return rgba

        def blend(mask_alpha, col):
            L = layer()
            a = mask_alpha[..., None]
            L[..., :3] = L[..., :3] * (1 - a) + np.array(col, np.float32) * a
            L[..., 3:] = L[..., 3:] + a * (1 - L[..., 3:])

        def sample(arr, resample):
            H, W = arr.shape
            r0, r1 = int(max(0, math.floor(iy0 / f))), int(min(H, math.ceil(iy1 / f) + 1))
            c0, c1 = int(max(0, math.floor(ix0 / f))), int(min(W, math.ceil(ix1 / f) + 1))
            if r1 <= r0 or c1 <= c0:
                return None, None
            stp = max(1, int((c1 - c0) / (dw * 1.5)))
            crop = np.asarray(arr[r0:r1:stp, c0:c1:stp])
            box = (max(0.0, (ix0 / f - c0) / stp), max(0.0, (iy0 / f - r0) / stp),
                   min(float(crop.shape[1]), (ix1 / f - c0) / stp), min(float(crop.shape[0]), (iy1 / f - r0) / stp))
            return crop, (box, r0, c0, stp)

        if p.work is not None and not s.hide_all:
            Fe = _cc()[3]
            if s.show_prob.isChecked() and p.gen > 0 and mode in ("train", "find"):
                crop, info = sample(p.prob, Image.BILINEAR)
                if crop is not None:
                    box, r0, c0, stp = info
                    rows = r0 + np.arange(crop.shape[0]) * stp
                    cols = c0 + np.arange(crop.shape[1]) * stp
                    valid = p.tile_gen[np.ix_(rows // Fe.TILE, cols // Fe.TILE)] == p.gen
                    crop = np.where(valid, crop, 0).astype(np.uint8)
                    pr = np.asarray(Image.fromarray(crop).resize((dw, dh), Image.BILINEAR, box=box)).astype(np.float32)
                    a = pr / 255.0 * s.opacity.value() / 100.0
                    a[pr < 26] = 0
                    blend(a, PROB_COL)
            if s.show_labels.isChecked() and mode in ("train", "find"):
                crop, info = sample(p.labels, Image.NEAREST)
                if crop is not None and crop.any():
                    lab = np.asarray(Image.fromarray(crop).resize((dw, dh), Image.NEAREST, box=info[0]))
                    la = min(1.0, s.opacity.value() / 100.0 + 0.2)
                    for v, col in LABEL_COL.items():
                        m = lab == v
                        if m.any():
                            blend(m.astype(np.float32) * la, col)
            if mode == "map" and s.show_map.isChecked() and p.has_map():
                _, _, R, _, _ = _cc()
                ex, et = p.excluded_groups(), p.excluded_tiles()
                L = layer()
                for ti, ((ty0, tx0, ty1, tx1), g) in enumerate(zip(p.tiles, p.tile_group)):
                    a0, a1 = int(round((tx0 * f - ix0) * s_px)), int(round((tx1 * f - ix0) * s_px))
                    b0, b1 = int(round((ty0 * f - iy0) * s_px)), int(round((ty1 * f - iy0) * s_px))
                    if a1 <= 0 or b1 <= 0 or a0 >= dw or b0 >= dh:
                        continue
                    a0c, b0c, a1c, b1c = max(0, a0), max(0, b0), min(dw, a1), min(dh, b1)
                    if int(g) in ex or ti in et:
                        L[b0c:b1c, a0c:a1c] = (0, 0, 0, 0.65)
                    else:
                        L[b0c:b1c, a0c:a1c] = R.GROUP_COLOURS[int(g) % len(R.GROUP_COLOURS)] + (0.38,)
                    if a0 >= 0:
                        L[b0c:b1c, a0c:a0c + 1] = (0, 0, 0, 1)
                    if b0 >= 0:
                        L[b0c:b0c + 1, a0c:a1c] = (0, 0, 0, 1)
        bx = s.review_box_rect()
        if bx is not None:
            m = np.ones((dh, dw), np.float32) * 0.55
            q0, r0_ = int((bx[0] - ix0) * s_px), int((bx[1] - iy0) * s_px)
            q1, r1_ = int(math.ceil((bx[2] - ix0) * s_px)), int(math.ceil((bx[3] - iy0) * s_px))
            m[max(0, r0_):max(0, r1_), max(0, q0):max(0, q1)] = 0
            blend(m, (0, 0, 0))
        if rgba is None:
            return
        out = np.empty((dh, dw, 4), np.uint8)
        a = np.clip(rgba[..., 3], 0, 1)
        out[..., 3] = (a * 255).astype(np.uint8)
        for c in range(3):              # premultiplied
            out[..., c] = np.clip(rgba[..., c] * a, 0, 255).astype(np.uint8)
        img = QtGui.QImage(out.data, dw, dh, 4 * dw, QtGui.QImage.Format_RGBA8888_Premultiplied).copy()
        painter.drawImage(QtCore.QRectF(ix0 * um, iy0 * um, (ix1 - ix0) * um, (iy1 - iy0) * um), img)

    # ---- vector part (cells, boxes)
    def _cells(self, painter, exposed, s_px):
        s, p = self.s, self.s.proj
        if s.hide_all:
            return
        um = p.um_per_px
        x0, y0, x1, y1 = exposed.left() / um, exposed.top() / um, exposed.right() / um, exposed.bottom() / um
        if s.mode == "find" and p.work is not None and len(p.objs_num):
            f = p.f
            A, ok, cl, objs = p.objs_num, p.pass_mask(), p.clump_mask(), p.objs
            pv = s.preview if s.preview_active() else None
            if pv is not None:
                rx0, ry0, rx1, ry1 = pv["rect"]
                keep = np.flatnonzero(~((A[:, 0] >= rx0) & (A[:, 0] < rx1) & (A[:, 1] >= ry0) & (A[:, 1] < ry1)))
                A = np.concatenate([A[keep], pv["num"]])
                ok = np.concatenate([ok[keep], p.pass_mask(pv["num"])])
                cl = np.concatenate([cl[keep], p.clump_mask(pv["num"])])
                objs = [p.objs[i] for i in keep] + pv["objs"]
            X, Y = A[:, 0] * f, A[:, 1] * f
            m = 3 * float(np.median(A[:, 3])) / um if len(A) else 0
            vis = (X >= x0 - m) & (X <= x1 + m) & (Y >= y0 - m) & (Y <= y1 + m)
            if not s.show_out.isChecked():
                vis &= ok
            idx = np.flatnonzero(vis)
            R = A[idx, 3] / 2 / um
            cols = np.where(ok[idx], np.where(cl[idx], 2, 0), 1)
            outline = lambda j: objs[idx[j]]["outline"] * f
            pal, widths = [s.roi_rgb()] + FIND_PAL[1:], np.full(len(idx), s.roi_width())
            X, Y = X[idx], Y[idx]
        elif s.mode in ("review", "save") and p.cells:
            r = s.rv
            k = 1.0 + (r["inf"] if r and s.mode == "review" else 0.0)
            cells = p.cells
            CX, CY = p.xy()
            st = p.status_codes(cells)
            if len(CX) != len(cells) or len(st) != len(cells):
                return
            m = 3 * p.mean_diam_um() / um
            idx = np.flatnonzero((st != 2) & (CX >= x0 - m) & (CX <= x1 + m) & (CY >= y0 - m) & (CY <= y1 + m))
            X, Y = CX[idx], CY[idx]
            R = np.array([cells[i]["diam_um"] for i in idx], float) / 2 / um * k
            srcs = [cells[i]["src"] for i in idx]
            added = np.array([q == "added" for q in srcs], bool)
            clump = np.array([q == "clump" for q in srcs], bool)
            cols = np.where(st[idx] == 1, 1, np.where(added, 2, np.where(clump, 3, 0)))
            w0 = s.roi_width()
            pal, widths = [s.roi_rgb()] + REVIEW_PAL[1:], np.where(cols == 1, w0 + 1.0, w0)

            def outline(j):
                c = cells[idx[j]]
                ctr = np.array([c["x"], c["y"]])
                return ctr + (np.asarray(c["outline"]) - ctr) * k
        else:
            return
        if not len(idx):
            return
        painter.save()
        painter.scale(um, um)                      # draw in image px
        rad = R * s_px
        small = rad < 3.0
        for c in np.unique(cols[small]) if small.any() else []:
            sel = small & (cols == c)
            pen = QtGui.QPen(QtGui.QColor(*pal[c]), max(1.5, 2 * float(np.median(rad[sel]))))
            pen.setCosmetic(True)
            pen.setCapStyle(QtCore.Qt.RoundCap)
            painter.setPen(pen)
            painter.drawPoints(QtGui.QPolygonF([QtCore.QPointF(a, b) for a, b in zip(X[sel], Y[sel])]))
        big = np.flatnonzero(~small)
        if len(big) > 6000:                        # too many outlines: rings
            for c in np.unique(cols[big]):
                pen = QtGui.QPen(QtGui.QColor(*pal[c]), s.roi_width())
                pen.setCosmetic(True)
                painter.setPen(pen)
                for j in big[cols[big] == c]:
                    painter.drawEllipse(QtCore.QPointF(X[j], Y[j]), R[j], R[j])
        else:
            for j in big:
                pen = QtGui.QPen(QtGui.QColor(*pal[cols[j]]), float(widths[j]))
                pen.setCosmetic(True)
                painter.setPen(pen)
                P = outline(j)
                painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(a, b) for a, b in P]))
        painter.restore()

    def _boxes(self, painter, s_px):
        s, p = self.s, self.s.proj
        um = p.um_per_px

        def rect(b):
            return QtCore.QRectF(b[0] * um, b[1] * um, (b[2] - b[0]) * um, (b[3] - b[1]) * um)

        def pen(col, w):
            q = QtGui.QPen(QtGui.QColor(col), w)
            q.setCosmetic(True)
            return q
        painter.setBrush(QtCore.Qt.NoBrush)
        if s.cur_tile is not None and p.work is not None and p.has_map() and s.mode in ("map", "train") \
                and s.cur_tile < len(p.tiles):
            painter.setPen(pen("#ffffff", 2))
            painter.drawRect(rect(p.tile_rect_image(s.cur_tile)))
        if s.mode == "find" and s.preview_active() and not s.hide_all:
            f = p.f
            r = s.preview["rect"]
            painter.setPen(pen("#3ca0ff", 2))
            painter.drawRect(rect([q * f for q in r]))
        r = s.rv
        if s.mode == "review" and r is not None:
            if r.get("overview"):
                sel = set(r["sel"])
                for i, b in enumerate(r["boxes"]):
                    if i in sel:
                        col = "#30ff60" if i in r["done"] else "#ffffff"
                        painter.setPen(pen(col, 3 if (i == r["idx"] and not r.get("choosing")) else 2))
                    else:
                        col = "#707070"
                        painter.setPen(pen(col, 1))
                    painter.drawRect(rect(b))
                    if (b[2] - b[0]) * um * painter.worldTransform().m11() > 26:
                        painter.drawText(rect(b), QtCore.Qt.AlignCenter, str(i + 1))
            else:
                painter.setPen(pen("#ffffff", 1))
                painter.drawRect(rect(r["boxes"][r["idx"]]))

    def _live_stroke(self, painter):
        """With H held, only the stroke being painted is shown."""
        s = self.s
        P = s._stroke_pts
        if not P or s.proj is None:
            return
        um = s.proj.um_per_px
        col = LABEL_COL.get(int(s.brush_group.checkedId()), (200, 200, 200))
        c = QtGui.QColor(*col)
        c.setAlphaF(0.6)
        pen = QtGui.QPen(c, 2 * s._brush_px() * um)
        pen.setCapStyle(QtCore.Qt.RoundCap)
        pen.setJoinStyle(QtCore.Qt.RoundJoin)
        painter.setPen(pen)
        if len(P) == 1:
            painter.drawPoint(QtCore.QPointF(P[0][0] * um, P[0][1] * um))
        else:
            painter.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x * um, y * um) for x, y in P]))

    def paint(self, painter, option, widget=None):
        p = self.s.proj
        if p is None or self.s.busy_swapping:
            return
        exposed = option.exposedRect
        s_px = painter.worldTransform().m11() * p.um_per_px     # screen px per image px
        if self.s.hide_all:
            self._live_stroke(painter)
            return
        try:
            self._raster(painter, exposed, s_px)
            self._cells(painter, exposed, s_px)
            self._boxes(painter, s_px)
        except Exception:
            import traceback
            traceback.print_exc()


# ============================================================================================ tools
class _Tool:
    cursor = QtCore.Qt.CrossCursor
    shift_pans = True
    right_pans = True        # right-drag moves the picture (painting); the review uses right-click itself
    claims_space = False

    def __init__(self, step):
        self.s = step

    def enter(self, view):
        pass

    def leave(self, view):
        pass

    def press(self, view, p, e):
        pass

    def move(self, view, p, e):
        pass

    def release(self, view, p, e):
        pass

    def double(self, view, p, e):
        pass

    def key(self, view, e):
        return self.s.key(e)

    def key_release(self, view, e):
        return self.s.key_release(e)


class PaintTool(_Tool):
    def press(self, view, p, e):
        if e.button() == QtCore.Qt.LeftButton:
            self.s.paint_begin(p)

    def move(self, view, p, e):
        if e.buttons() & QtCore.Qt.LeftButton:
            self.s.paint_to(p)

    def release(self, view, p, e):
        self.s.paint_end()


class MapTool(_Tool):
    def press(self, view, p, e):
        if e.button() == QtCore.Qt.LeftButton:
            self.s.map_click(p)


class ReviewTool(_Tool):
    claims_space = True
    right_pans = False

    def press(self, view, p, e):
        if e.button() in (QtCore.Qt.LeftButton, QtCore.Qt.RightButton) and not (e.modifiers() & QtCore.Qt.ShiftModifier):
            self.s.review_click(p, right=e.button() == QtCore.Qt.RightButton or bool(e.modifiers() & QtCore.Qt.ControlModifier))


class LookTool(_Tool):
    cursor = QtCore.Qt.OpenHandCursor


# ============================================================================================ widgets
def _h(text):
    l = QtWidgets.QLabel("<b>%s</b>" % text)
    l.setContentsMargins(0, 8, 0, 2)
    return l


def _note(text):
    l = QtWidgets.QLabel(text)
    l.setWordWrap(True)
    l.setStyleSheet("color: #555")
    return l


def _info():
    l = QtWidgets.QLabel("")
    l.setWordWrap(True)
    l.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
    return l


def _btn(text, fn, tip=None):
    b = QtWidgets.QPushButton(text)
    b.clicked.connect(lambda *_: fn())
    if tip:
        b.setToolTip(tip)
    return b


def _row(*ws):
    w = QtWidgets.QWidget()
    l = QtWidgets.QHBoxLayout(w)
    l.setContentsMargins(0, 0, 0, 0)
    for x in ws:
        if isinstance(x, str):
            l.addWidget(QtWidgets.QLabel(x))
        elif x is None:
            l.addStretch()
        else:
            l.addWidget(x)
    return w


class SliderRow(QtWidgets.QWidget):
    """A setting with a slider and a box to type the value (like CellCount's)."""
    moved = QtCore.Signal()
    final = QtCore.Signal()

    def __init__(self, text, lo, hi, fmt, unit=""):
        super().__init__()
        self.lo, self.hi, self.fmt = float(lo), float(hi), fmt
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 0)
        lay.setSpacing(0)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel(text), 1)
        self.edit = QtWidgets.QLineEdit()
        self.edit.setFixedWidth(64)
        self.edit.setAlignment(QtCore.Qt.AlignRight)
        top.addWidget(self.edit)
        if unit:
            top.addWidget(QtWidgets.QLabel(unit))
        lay.addLayout(top)
        self.sl = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sl.setRange(0, 1000)
        lay.addWidget(self.sl)
        self._v = lo
        self.sl.valueChanged.connect(self._slid)
        self.sl.sliderReleased.connect(self.final)
        self.edit.editingFinished.connect(self._typed)

    def value(self):
        return self._v

    def set_value(self, v, quiet=True):
        v = float(v)
        if v > self.hi:
            self.hi = v
        self._v = v
        self.sl.blockSignals(True)
        self.sl.setValue(int(round(1000 * (v - self.lo) / max(1e-12, self.hi - self.lo))))
        self.sl.blockSignals(False)
        self.edit.setText(self.fmt % v)

    def _slid(self, i):
        self._v = self.lo + (self.hi - self.lo) * i / 1000.0
        self.edit.setText(self.fmt % self._v)
        self.moved.emit()
        if not self.sl.isSliderDown():
            self.final.emit()

    def _typed(self):
        try:
            v = max(self.lo, float(self.edit.text()))
        except ValueError:
            self.edit.setText(self.fmt % self._v)
            return
        if abs(v - self._v) < 1e-12:
            return
        self.set_value(v)
        self.moved.emit()
        self.final.emit()


# ============================================================================================ step
class CountStep(QtWidgets.QWidget):
    cellsChanged = QtCore.Signal(str)        # a count's cells changed: copy them into cells.csv
    countsChanged = QtCore.Signal()          # a count was added (profile changed)
    say = QtCore.Signal(str)

    MODES = ["map", "train", "find", "review", "save"]

    def __init__(self, view, jobs):
        super().__init__()
        self.view, self.jobs = view, jobs
        self.project = None            # the retina (RetinaProject)
        self.proj = None               # CellCount engine for the open count
        self.count = None
        self.mode = "map"
        self.rv = None
        self.preview = None
        self.cur_tile = None
        self.hide_all = False
        self.busy_swapping = False
        self._labels_dirty = False
        self._live_running = False
        self._live_dirty = False
        self._live_train = False
        self._stroke = None
        self._stroke_pts = []
        self.also_hide = []            # other items hidden while H is held (the outline)
        self._topup_unsaved = False
        self._asked_refind = False
        self.overlay = CountOverlay(self)
        self.overlay.setVisible(False)
        view.scene().addItem(self.overlay)
        self.tools = {"map": MapTool(self), "train": PaintTool(self), "find": LookTool(self),
                      "review": ReviewTool(self), "save": LookTool(self)}
        self._view_timer = QtCore.QTimer(self)
        self._view_timer.setSingleShot(True)
        self._view_timer.setInterval(350)
        self._view_timer.timeout.connect(self._view_settled)
        view.horizontalScrollBar().valueChanged.connect(lambda *_: self._view_changed())
        view.verticalScrollBar().valueChanged.connect(lambda *_: self._view_changed())
        view.zoomChanged.connect(lambda *_: self._view_changed())
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self):
        panel = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(panel)
        pl.setContentsMargins(6, 6, 6, 6)
        self.count_combo = QtWidgets.QComboBox()
        self.count_combo.activated.connect(lambda i: self.open_count(self.count_combo.itemData(i)))
        pl.addWidget(_row("Count", self.count_combo, _btn("Add a count…", self.add_count)))
        self.count_info = _info()
        pl.addWidget(self.count_info)
        self.roi_combo = QtWidgets.QComboBox()
        for nm, rgb in ROI_COLOURS.items():
            pm = QtGui.QPixmap(12, 12)
            pm.fill(QtGui.QColor(*rgb))
            self.roi_combo.addItem(QtGui.QIcon(pm), nm)
        st = QtCore.QSettings("RetinaCountMap", "RetinaCountMap")
        self.roi_combo.setCurrentText(st.value("roi_colour", "Yellow"))
        self.roi_combo.currentTextChanged.connect(lambda v: (st.setValue("roi_colour", v), self.overlay.update()))
        self.picture_box = QtWidgets.QWidget()          # the channel list is put here (shared with step 1)
        QtWidgets.QVBoxLayout(self.picture_box).setContentsMargins(0, 0, 0, 0)
        pl.addWidget(self.picture_box)
        self.roi_w = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.roi_w.setRange(1, 12)
        try:
            self.roi_w.setValue(int(float(st.value("roi_width", 6))))
        except (TypeError, ValueError):
            self.roi_w.setValue(6)
        self.roi_w.setToolTip("Thickness of the cell outlines (points on screen)")
        self.roi_w.setMinimumWidth(80)
        self.roi_w_lab = QtWidgets.QLabel("%d pt" % self.roi_w.value())
        self.roi_w.valueChanged.connect(lambda v: (st.setValue("roi_width", int(v)), self.roi_w_lab.setText("%d pt" % v),
                                                   self.overlay.update()))
        pl.addWidget(_row("Cell outlines", self.roi_combo, "Thickness", self.roi_w, self.roi_w_lab))
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setDocumentMode(True)
        for key, title, fn in (("map", "Map", self._tab_map), ("train", "Train", self._tab_train),
                               ("find", "Find", self._tab_find), ("review", "Review", self._tab_review),
                               ("save", "Save", self._tab_save)):
            w = QtWidgets.QWidget()
            lay = QtWidgets.QVBoxLayout(w)
            lay.setContentsMargins(4, 4, 4, 4)
            fn(lay)
            lay.addStretch()
            sc = QtWidgets.QScrollArea()
            sc.setWidget(w)
            sc.setWidgetResizable(True)
            sc.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
            self.tabs.addTab(sc, title)
        self.tabs.currentChanged.connect(lambda i: self.set_mode(self.MODES[i]))
        pl.addWidget(self.tabs, 1)
        outer = QtWidgets.QWidget()
        outer.setMinimumWidth(400)
        QtWidgets.QVBoxLayout(outer).addWidget(panel)
        outer.layout().setContentsMargins(0, 0, 0, 0)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.split = QtWidgets.QSplitter()
        self.holder = QtWidgets.QWidget()
        QtWidgets.QVBoxLayout(self.holder).setContentsMargins(0, 0, 0, 0)
        self.split.addWidget(self.holder)
        self.split.addWidget(outer)
        self.split.setStretchFactor(0, 1)
        self.split.setSizes([900, 420])
        lay.addWidget(self.split)
        self._enable(False)

    def _tab_map(self, L):
        L.addWidget(_h("Map of similar regions"))
        L.addWidget(_note("The area inside the outline is cut into tiles. Tiles that look alike (background, "
                          "noise, staining, texture, position from the optic disc) get the same colour. You then "
                          "paint in one typical tile of each group. The outline, optic disc and dorsal mark come "
                          "from step 1."))
        self.tile_um = QtWidgets.QDoubleSpinBox()
        self.tile_um.setRange(20, 5000)
        self.tile_um.setValue(250)
        self.tile_um.setSuffix(" µm")
        self.n_groups = QtWidgets.QComboBox()
        self.n_groups.addItems(["Auto"] + [str(i) for i in range(2, 9)])
        L.addWidget(_row("Tile size", self.tile_um, "Groups", self.n_groups, None))
        L.addWidget(primary(_btn("Make the map", self.make_map)))
        self.show_map = QtWidgets.QCheckBox("Show the map on the picture  [M]")
        self.show_map.setChecked(True)
        self.show_map.toggled.connect(lambda *_: self.overlay.update())
        L.addWidget(self.show_map)
        self.map_info = _info()
        L.addWidget(self.map_info)
        self.legend = QtWidgets.QVBoxLayout()
        L.addLayout(self.legend)
        L.addWidget(_h("Where to paint"))
        L.addWidget(_btn("Go to the next suggested tile  [T]", self.next_tile))
        L.addWidget(_row(_btn("Paint in the tile I clicked", self.goto_cur_tile),
                         _btn("Leave it out / count it  [X]", self.toggle_cur_tile)))
        self.tile_info = _info()
        L.addWidget(self.tile_info)
        L.addWidget(_note("Folds and damaged patches can be left out of the count: click such a tile and press X "
                          "(dark = left out), or untick Count for a whole group."))

    def _tab_train(self, L):
        _, M, _, _, _ = _cc()
        L.addWidget(_h("Stain model"))
        self.model_info = _info()
        L.addWidget(self.model_info)
        L.addWidget(_row(_btn("Open…", self.open_model), _btn("Save…", self.save_model), _btn("New", self.new_model)))
        self.cell_um = QtWidgets.QDoubleSpinBox()
        self.cell_um.setRange(0.5, 100)
        self.cell_um.setValue(6)
        self.cell_um.setSuffix(" µm")
        L.addWidget(_row("Smallest cell body", self.cell_um, _btn("Apply", self.apply_cell_um), None))
        L.addWidget(_note("About 3 µm for nuclei (c-Fos, DAPI) and 6 µm for cell bodies. The model works in µm, "
                          "so it can be used on pictures of any magnification."))
        L.addWidget(_h("Paint"))
        L.addWidget(_btn("Go to the next suggested tile  [T]", self.next_tile))
        self.sug_info = _info()
        L.addWidget(self.sug_info)
        self.brush_group = QtWidgets.QButtonGroup(self)
        self.brush = {}
        for v, key, txt, hi, default in ((M.CELL, "1", "Cell body", 30, 4.0), (M.BACKGROUND, "2", "Background (everything else)", 80, 12.0),
                                         (M.BETWEEN, "3", "Between touching cells", 10, 1.0), (0, "E", "Eraser", 80, 12.0)):
            rb = QtWidgets.QRadioButton("%s   [%s]" % (txt, key))
            col = LABEL_COL.get(v, (136, 136, 136))
            pm = QtGui.QPixmap(12, 12)
            pm.fill(QtGui.QColor(*col))
            rb.setIcon(QtGui.QIcon(pm))
            self.brush_group.addButton(rb, v)
            sb = SliderRow("Brush width", 0.1 if v == M.BETWEEN else 0.5, hi, "%.1f", "µm")
            sb.set_value(default)
            sb.setContentsMargins(22, 0, 0, 0)
            self.brush[v] = sb
            L.addWidget(rb)
            L.addWidget(sb)
        self.brush_group.button(M.CELL).setChecked(True)
        L.addWidget(_note("Drag to paint. Shift-drag or right-drag moves the picture; the wheel zooms. [ and ] change "
                          "the brush. Z undoes a stroke."))
        self.auto = QtWidgets.QCheckBox("Update the model after each stroke")
        self.auto.setChecked(True)
        self.auto.toggled.connect(lambda on: self.live_kick(True) if on and self._labels_dirty else None)
        L.addWidget(self.auto)
        L.addWidget(_row(_btn("Update now  [U]", lambda: self.live_kick(True)), _btn("Undo stroke  [Z]", self.undo)))
        L.addWidget(_h("Show"))
        self.show_labels = QtWidgets.QCheckBox("My painted labels  [L]")
        self.show_labels.setChecked(True)
        self.show_prob = QtWidgets.QCheckBox("The model's prediction (green)  [P]")
        self.show_prob.setChecked(True)
        for cb in (self.show_labels, self.show_prob):
            cb.toggled.connect(lambda *_: (self.overlay.update(), self._view_changed()))
            L.addWidget(cb)
        self.opacity = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.opacity.setRange(10, 90)
        self.opacity.setValue(45)
        self.opacity.valueChanged.connect(lambda *_: self.overlay.update())
        L.addWidget(_row("Opacity", self.opacity))
        L.addWidget(_note("Hold H to hide everything and see the bare picture."))
        self.label_info = _info()
        L.addWidget(self.label_info)
        L.addWidget(_btn("Clear all labels on this picture…", self.clear_labels))

    def _tab_find(self, L):
        self.fv = {}
        L.addWidget(_h("Find cells"))
        L.addWidget(_note("After training: 1) Suggest settings. 2) Find cells. 3) Look at a few places (centre, edge, "
                          "dim and bright areas) and fine-tune with the sliders. 4) Check groups or review."))
        L.addWidget(_btn("Suggest settings from my training", self.suggest_settings))
        L.addWidget(primary(_btn("Find cells on the whole picture", self.find_cells)))
        self.find_info = _info()
        self.find_info.setStyleSheet("font-weight: bold")
        L.addWidget(self.find_info)
        self.elong = QtWidgets.QCheckBox("Long shapes (cone outer segments): filter by area")
        self.elong.toggled.connect(self.elong_toggled)
        L.addWidget(self.elong)
        L.addWidget(_h("Filters (like Analyze Particles)"))
        self.flt_round = QtWidgets.QWidget()
        fr = QtWidgets.QVBoxLayout(self.flt_round)
        fr.setContentsMargins(0, 0, 0, 0)
        self._slider(fr, "Smallest size (diameter)", "min_diam_um", 0.5, 30, "%.1f", False, "µm")
        self._slider(fr, "Largest size (diameter)", "max_diam_um", 1, 80, "%.1f", False, "µm")
        self.area_lbl = _note("")
        fr.addWidget(self.area_lbl)
        self._slider(fr, "Roundness at least (0 = any shape, 1 = circle)", "min_circ", 0, 1, "%.2f", False)
        self.split_cb = QtWidgets.QCheckBox("Split touching cells")
        self.split_cb.setChecked(True)
        self.split_cb.toggled.connect(lambda *_: self.redetect())
        fr.addWidget(self.split_cb)
        self.flt_long = QtWidgets.QWidget()
        fl = QtWidgets.QVBoxLayout(self.flt_long)
        fl.setContentsMargins(0, 0, 0, 0)
        self._slider(fl, "Smallest area", "min_area_um2", 0.1, 30, "%.1f", False, "µm²")
        self._slider(fl, "Largest area of one cell", "max_area_um2", 1, 100, "%.1f", False, "µm²")
        self.typ_lbl = _note("")
        fl.addWidget(self.typ_lbl)
        self.cut_cb = QtWidgets.QCheckBox("Cut apart objects larger than the largest area")
        self.cut_cb.toggled.connect(lambda *_: self.redetect())
        fl.addWidget(self.cut_cb)
        fl.addWidget(_note("Area does not depend on which way a cone points. Orange: larger than the largest area "
                           "(counted as one, check in the review). Grey: smaller than the smallest or over twice the largest."))
        L.addWidget(self.flt_round)
        L.addWidget(self.flt_long)
        self._slider(L, "Brightness at least (mean grey value)", "min_brightness", 0, 255, "%.0f", False)
        L.addWidget(_h("Detection"))
        self._slider(L, "Certainty needed (0 to 1)", "threshold", 0.05, 0.95, "%.2f", True)
        self._slider(L, "Trim dendrites by", "trim_um", 0, 6, "%.1f", True, "µm")
        self.auto_whole = QtWidgets.QCheckBox("Search the whole picture after every change")
        self.auto_whole.toggled.connect(lambda on: self.update_whole() if on and self.proj and self.proj.detect_stale() else None)
        L.addWidget(self.auto_whole)
        self.stale_lbl = _info()
        self.stale_lbl.setStyleSheet("color: #b35900")
        L.addWidget(_row(_btn("Update whole picture", self.update_whole), self.stale_lbl))
        L.addWidget(_note("Unticked: certainty, trim, split and long-shape changes only search the area in view "
                          "(blue box). Press Update whole picture when happy."))
        self.show_out = QtWidgets.QCheckBox("Also show what the filters removed (grey)")
        self.show_out.toggled.connect(lambda *_: self.overlay.update())
        L.addWidget(self.show_out)
        L.addWidget(_h("Fine-tuning tips"))
        L.addWidget(_note("Faint cells missed: lower the certainty (or paint a few of them as cells).\n"
                          "Background spots counted: raise the certainty, or raise the brightness or smallest size.\n"
                          "Two cells drawn as one: raise the certainty, or paint the gap with 'Between touching cells'.\n"
                          "One cell cut in two: lower the smallest size, or untick Split touching cells.\n"
                          "Outlines too tight or too loose do not change the count; only the number of cells matters."))
        self._show_filter_set()

    def _slider(self, L, text, key, lo, hi, fmt, redetect, unit=""):
        _, M, _, _, _ = _cc()
        w = SliderRow(text, lo, hi, fmt, unit)
        w.set_value(M.DEFAULT_SETTINGS[key])
        if redetect:
            w.final.connect(self.redetect)
        else:
            w.moved.connect(lambda: self.filters_changed(False))
            w.final.connect(lambda: self.filters_changed(True))
        L.addWidget(w)
        self.fv[key] = w

    def _tab_review(self, L):
        L.addWidget(_h("Check each group"))
        L.addWidget(_note("The app picks unpainted tiles in every group of the map. Correct them as in a review "
                          "(click wrong cells, click missed cells). From your corrections it sets the certainty (and, "
                          "with enough cells, the roundness, brightness and smallest size) for each group."))
        self.pass_pct = QtWidgets.QDoubleSpinBox()
        self.pass_pct.setRange(0.5, 50)
        self.pass_pct.setValue(5)
        self.pass_pct.setSuffix(" %")
        L.addWidget(_row("Pass mark: count within", self.pass_pct, None))
        L.addWidget(_row(_btn("Check groups", self.check_start), _btn("Paint more where it fails", self.check_paint_more)))
        self.use_fit = QtWidgets.QCheckBox("Use the settings fitted per group")
        self.use_fit.setChecked(True)
        self.use_fit.toggled.connect(self._use_fit_toggled)
        L.addWidget(_row(self.use_fit, None, _btn("Forget checks", self.check_forget)))
        self.chk_info = _info()
        L.addWidget(self.chk_info)
        L.addWidget(_h("Review box by box"))
        form = QtWidgets.QFormLayout()
        self.rv_box = QtWidgets.QDoubleSpinBox()
        self.rv_box.setRange(20, 20000)
        self.rv_box.setValue(500)
        self.rv_box.setSuffix(" µm")
        self.rv_sur = QtWidgets.QDoubleSpinBox()
        self.rv_sur.setRange(0, 5000)
        self.rv_sur.setValue(10)
        self.rv_sur.setSuffix(" µm")
        self.rv_inf = QtWidgets.QDoubleSpinBox()
        self.rv_inf.setRange(0, 500)
        self.rv_inf.setValue(30)
        self.rv_inf.setSuffix(" %")
        self.rv_add = QtWidgets.QDoubleSpinBox()
        self.rv_add.setRange(0, 200)
        self.rv_add.setSpecialValueText("mean size")
        self.rv_add.setSuffix(" µm")
        form.addRow("Box size", self.rv_box)
        form.addRow("Surround shown", self.rv_sur)
        form.addRow("Draw cells larger by", self.rv_inf)
        form.addRow("Added cell diameter", self.rv_add)
        L.addLayout(form)
        for w in (self.rv_sur, self.rv_inf, self.rv_add):
            w.valueChanged.connect(lambda *_: self._rv_live())
        self.rv_which = QtWidgets.QButtonGroup(self)
        rb_all = QtWidgets.QRadioButton("Every box")
        rb_s = QtWidgets.QRadioButton("A sample spread evenly, covering")
        rb_c = QtWidgets.QRadioButton("Boxes I click on the overview")
        for i, rb in enumerate((rb_all, rb_s, rb_c)):
            self.rv_which.addButton(rb, i)
        rb_all.setChecked(True)
        self.rv_pct = QtWidgets.QDoubleSpinBox()
        self.rv_pct.setRange(0.1, 100)
        self.rv_pct.setValue(10)
        self.rv_pct.setSuffix(" %")
        L.addWidget(rb_all)
        L.addWidget(_row(rb_s, self.rv_pct, None))
        L.addWidget(rb_c)
        self.rv_start_btn = primary(_btn("Start review", self.review_start))
        L.addWidget(_row(self.rv_start_btn, _btn("Review an ROI zip…", self.review_load_zip)))
        L.addWidget(_btn("Manual cell count", self.manual_count,
                         "The same box-by-box review, starting with no cells: click every cell to add it."))
        self.rv_info = _info()
        self.rv_info.setStyleSheet("font-weight: bold")
        L.addWidget(self.rv_info)
        L.addWidget(_row(_btn("< Back  [B]", lambda: self.review_step(-1)), _btn("Next  [Space] >", lambda: self.review_step(1))))
        L.addWidget(_row(_btn("Undo  [Z]", self.review_undo), _btn("Overview  [O]", self.review_overview)))
        L.addWidget(_row(_btn("Choose boxes  [C]", self.review_choose), _btn("Pause review", self.review_pause)))
        L.addWidget(_row(primary(_btn("Finish and save", self.review_finish)), _btn("End and start over…", self.review_restart)))
        L.addWidget(_note("Click a yellow cell: mark it wrong (red); click again to restore it.\n"
                          "Right-click a cell: remove it completely (two cells drawn as one).\n"
                          "Click an empty spot: add a cell (green). Click a green cell to take it away.\n"
                          "Orange cells are possible clumps of two or more (long-shape mode).\n"
                          "Space / N / right arrow: next box. B / left arrow: back. Z: undo. H: hide. "
                          "O: overview (click a box to go to it). C: choose boxes, then Enter.\n"
                          "It saves every time you change box, and can be resumed later."))

    def _tab_save(self, L):
        L.addWidget(_h("Cells of this count"))
        L.addWidget(_note("The cells are copied into the retina's table (cells.csv) every time they change, so "
                          "Reconstruct and Explore always use the latest count. Here you can also write the "
                          "CellCount files: an ImageJ ROI zip with every cell's outline and a measurements table."))
        L.addWidget(primary(_btn("Save ROI zip and measurements", self.save_rois)))
        self.save_info = _info()
        L.addWidget(self.save_info)

    # ------------------------------------------------------------------ project / counts
    def roi_rgb(self):
        return ROI_COLOURS.get(self.roi_combo.currentText(), ROI_COLOURS["Yellow"])

    def roi_width(self):
        """Cell outline thickness (screen points), from the slider next to the outline colour."""
        w = getattr(self, "roi_w", None)
        return float(w.value()) if w is not None else 6.0

    def take_view(self):
        self.holder.layout().addWidget(self.view)
        self.view.show()
        self.overlay.setVisible(True)
        self.view.set_tool(self.tools[self.mode] if self.proj else None)

    def leave_view(self):
        self.overlay.setVisible(False)
        self.review_autosave()

    def _enable(self, on):
        self.tabs.setEnabled(on)

    def set_project(self, project, picture_path):
        self.close_count()
        self.project = project
        self.picture = picture_path
        self.refresh_counts()

    def can_count(self):
        pr = self.project
        if pr is None:
            return "Open a retina first."
        if not self.picture or self.picture.lower().endswith((".png", ".jpg", ".jpeg")):
            return ("Counting needs the microscope picture (.tif, .czi or .lif). This retina has %s. Use "
                    "File ▸ Choose picture." % ("no picture" if not self.picture else "only a PNG"))
        if not pr.profile.um_per_px:
            return "Type the scale (µm per pixel) in step 1 first."
        if len(pr.geometry.outline) < 3:
            return "Draw the retina outline in step 1 first: cells are only looked for inside it."
        return None

    def refresh_counts(self):
        self.count_combo.blockSignals(True)
        self.count_combo.clear()
        pr = self.project
        if pr is not None:
            for c in pr.profile.counts:
                ch = c.get("channel")
                chn = pr.profile.channels[ch] if isinstance(ch, int) and ch < len(pr.profile.channels) else None
                lab = c["name"] + (("  (channel: %s)" % chn) if chn and chn != c["name"] else "")
                if not isinstance(ch, int):
                    lab += "  (imported)"
                self.count_combo.addItem(lab, c["name"])
        self.count_combo.setCurrentIndex(-1 if self.count is None else self.count_combo.findData(self.count["name"]))
        self.count_combo.blockSignals(False)
        why = self.can_count()
        if why:
            self.count_info.setText(why)
        elif self.count is None:
            self.count_info.setText("Choose a count above, or add one (each channel can have none, one or several counts).")

    def _cc_names(self):
        """Write CellCount's channel / extra-count names so CellCount 1.3 sees the same counts."""
        P, *_ = _cc()
        pr = self.project.profile
        n = len(pr.channels) or 1
        names = P.load_channel_names(self.picture, n)
        for ch, nm in enumerate(pr.channels[:n]):
            if nm:
                names[ch] = nm
        extras = {}
        for ch in range(n):
            mine = [c["name"] for c in pr.counts if c.get("channel") == ch]
            if mine:
                names[ch] = mine[0]
                if mine[1:]:
                    extras[ch] = mine[1:]
        P.save_channel_names(self.picture, names, for_all=False, extras=extras)

    def add_count(self):
        why = self.can_count()
        if why:
            return QtWidgets.QMessageBox.information(self, "Count", why)
        pr = self.project.profile
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Add a count")
        f = QtWidgets.QFormLayout(dlg)
        name = QtWidgets.QLineEdit()
        ch = QtWidgets.QComboBox()
        for i, nm in enumerate(pr.channels or ["Channel 1"]):
            ch.addItem("%d: %s" % (i + 1, nm), i)
        f.addRow("Name of the cells (e.g. TH, c-Fos, small TH)", name)
        f.addRow("Channel they are counted in", ch)
        f.addRow(_note("A channel can have several counts (for example large and small TH cells)."))
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        f.addRow(bb)
        if dlg.exec() != QtWidgets.QDialog.Accepted or not name.text().strip():
            return
        nm = name.text().strip()
        if any(c["name"].lower() == nm.lower() for c in pr.counts):
            return QtWidgets.QMessageBox.information(self, "Count", "There is already a count called %s." % nm)
        pr.add_count(nm, ch.currentData())
        self._cc_names()
        self.countsChanged.emit()
        self.refresh_counts()
        self.open_count(nm)

    def close_count(self):
        p = self.proj
        if p is None:
            return
        self.review_autosave()
        try:
            if p.work is not None and not p.detect_stale() and p.cells_stale():
                p.cells_from_detection()
            p.flush()
        except Exception:
            pass
        self._push_cells()
        self.proj = None
        self.count = None
        self.rv = None
        self.preview = None
        self.cur_tile = None
        self.overlay.prepareGeometryChange()
        self.overlay.update()
        self._enable(False)

    def open_count(self, name):
        if name is None:
            return
        why = self.can_count()
        if why:
            return QtWidgets.QMessageBox.information(self, "Count", why)
        if self.jobs.busy:
            return
        if self.count is not None and self.count["name"] == name and self.proj is not None:
            return
        self.close_count()
        pr = self.project
        c = next((c for c in pr.profile.counts if c["name"] == name), None)
        if c is None:
            return
        if not isinstance(c.get("channel"), int):
            chans = pr.profile.channels or ["Channel 1"]
            guess = next((k for k, nm in enumerate(chans) if nm and nm.lower() in name.lower()), 0)
            item, ok = QtWidgets.QInputDialog.getItem(
                self, "Which channel?", "%s came in without a channel (from a tracing, another app or an ROI file).\n"
                "Which channel of this picture was it counted in? Its cells are loaded so you can review and edit "
                "them (Review tab)." % name, chans, guess, False)
            if not ok:
                self.refresh_counts()
                return
            c["channel"] = chans.index(item)
            c["imported"] = True
            self._cc_names()
            self.countsChanged.emit()
        ch = int(c["channel"])
        first = [q["name"] for q in pr.profile.counts if q.get("channel") == ch][0]
        extra = first != name
        self._cc_names()
        um = float(pr.profile.um_per_px)
        img = self.picture
        P, M, *_ = _cc()

        def work(prog):
            p = P.Project(img, ch, name, um_per_px=um, progress=prog, extra=extra)
            mp = p.state.get("model_path")
            if mp and not os.path.exists(mp):
                alt = os.path.join(models_dir(), os.path.basename(mp))
                mp = alt if os.path.exists(alt) else mp
            if mp and os.path.exists(mp):
                try:
                    m = M.StainModel.load(mp)
                    saved = p.state.get("settings") or {}
                    m.settings.update({k: v for k, v in saved.items() if k not in ("cell_um", "stain")})
                    M.migrate(m.settings)
                    p.model = m
                except Exception:
                    pass
            self._sync_geometry(p)
            p.prepare(prog)
            if p.model.rf is None and len(p.model.y) and not np.asarray(p.labels[::7, ::7]).any():
                p.train()
            elif p.model.rf is not None:
                p.model.rf.n_jobs = 1
                if p.gen == 0:
                    p.gen = 1
            p.load_cells()
            if not p.cells and not p.is_manual():
                self._take_imported(p, name, um)
            return p

        def done(p):
            self.proj = p
            self.count = c
            self._labels_dirty = False
            if p.work is not None and np.asarray(p.labels[::4, ::4]).any():
                self._labels_dirty = True
                p.gen = int(p.tile_gen.max()) + 1 if p.tile_gen is not None and p.tile_gen.size else 1
                if self.auto.isChecked():
                    QtCore.QTimer.singleShot(600, lambda: self.live_kick(True))
            self._topup_unsaved = bool(p.model.path) and bool(np.asarray(p.labels[::5, ::5]).any()) and \
                os.path.basename(p.image_path) not in p.model.sources
            mx = float(np.iinfo(p.src.dtype).max) if np.issubdtype(p.src.dtype, np.integer) else float(p.src.display_range()[1] * 2)
            self.fv["min_brightness"].hi = mx
            self._enable(True)
            self.overlay.prepareGeometryChange()
            self.settings_to_ui()
            self.refresh_all()
            self.refresh_counts()
            self.view.set_tool(self.tools[self.mode])
            self.say.emit("%s open. Make the map, then paint in the suggested tiles (Train)." % name)
        self.jobs.run(work, done, "Opening the count %s..." % name)

    def _take_imported(self, p, name, um):
        """Cells of this count that came from elsewhere (a RetinaMap/CellCount folder, a tracing, a co-localised
        group) become the count's cells, so they show in Review and can be edited."""
        t = self.project.cells
        m = t.select(name)
        if not m.any():
            return
        D = _cc()[4]
        xy = t.xy(m) / um
        d = np.asarray(t.c["diameter_um"][m], float) if "diameter_um" in t.c else np.full(len(xy), np.nan)
        cells = []
        for (x, y), dd in zip(xy, d):
            dd = dd if np.isfinite(dd) and dd > 0 else 10.0
            a = math.pi * (dd / 2) ** 2
            cells.append(dict(x=float(x), y=float(y), outline=D.circle_outline(x, y, dd / 2 / um), status="keep",
                              src="file", area_um2=a, diam_um=float(dd), circ=float("nan"), mean=float("nan"),
                              major_um=float(dd), minor_um=float(dd)))
        p._xy = None
        p.cells = cells
        p.state["review"] = None
        p.state["cells_from"] = "imported"
        p.save_cells()

    def _sync_geometry(self, p):
        """The engine's outline and marks (image px) from the retina's geometry (µm)."""
        g, um = self.project.geometry, float(self.project.profile.um_per_px)
        cont = (np.asarray(g.outline) / um).tolist() if len(g.outline) >= 3 else None
        old = p.state.get("contour")
        if cont is not None and (old is None or len(old) != len(cont) or
                                 np.max(np.abs(np.asarray(old, float) - np.asarray(cont))) > 0.01):
            p.set_contour(cont)
        if g.od is not None:
            p.set_mark("onh", (g.od["x"] / um, g.od["y"] / um))
        if g.dorsal is not None:
            p.set_mark("dorsal", (g.dorsal[0] / um, g.dorsal[1] / um))

    def geometry_changed(self):
        """Called when step 1 changed the outline or marks."""
        p = self.proj
        if p is None:
            return
        old_map = p.has_map()
        self._sync_geometry(p)
        if old_map and not p.has_map():
            self.say.emit("The outline changed, so the region map was cleared: make it again (Map).")
        self.refresh_all()

    # ------------------------------------------------------------------ cells into the retina table
    def table_of_count(self):
        p, name = self.proj, self.count["name"]
        um = p.um_per_px
        keep = [c for c in p.cells if c["status"] == "keep"]
        if not keep:
            return CellTable(0)
        reviewed = bool(p.state.get("review")) or p.is_manual()
        t = CellTable.from_points(name, np.array([[c["x"] * um, c["y"] * um] for c in keep]))
        t.c["area_um2"] = np.array([c["area_um2"] for c in keep], float)
        t.c["diameter_um"] = np.array([c["diam_um"] for c in keep], float)
        t.c["roundness"] = np.array([c["circ"] for c in keep], float)
        t.c["mean_grey"] = np.array([c["mean"] for c in keep], float)
        src = {"auto": "auto", "clump": "auto", "added": "added", "file": "imported"}
        t.c["source"] = np.array([("manual" if p.is_manual() else src.get(c["src"], c["src"])) for c in keep], dtype=object)
        t.c["review"] = np.array([("added" if c["src"] == "added" else ("kept" if reviewed else "unreviewed")) for c in keep], dtype=object)
        if p.has_map() and p.work is not None:
            f = p.f
            T = p.tiles
            g = np.full(len(keep), np.nan)
            X, Y = np.array([c["x"] for c in keep]) / f, np.array([c["y"] for c in keep]) / f
            for i, (y0, x0, y1, x1) in enumerate(T):
                m = (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)
                g[m] = p.tile_group[i] + 1
            t.c["region_group"] = g
        return t

    def _push_cells(self):
        if self.proj is None or self.count is None or self.project is None:
            return
        if not self.proj.cells and not self.proj.is_manual() and not self.proj.state.get("cells_from"):
            return       # nothing counted here yet: keep any imported cells
        name = self.count["name"]
        self.project.cells = self.project.cells.replace_count(name, self.table_of_count())
        self.cellsChanged.emit(name)

    # ------------------------------------------------------------------ modes, keys
    def set_mode(self, mode):
        if mode != "review":
            self.review_autosave()
        self.mode = mode
        if self.tabs.currentIndex() != self.MODES.index(mode):
            self.tabs.setCurrentIndex(self.MODES.index(mode))
        if self.proj is not None:
            self.view.set_tool(self.tools[mode])
            if mode in ("review", "save"):
                self.ensure_cells()
            self.refresh_all()
        self.overlay.update()
        self._view_changed()

    def key(self, e):
        k = e.key()
        t = e.text().lower()
        mode = self.mode
        if self.proj is None:
            return False
        _, M, *_ = _cc()
        if t == "h":
            if not e.isAutoRepeat():
                self.hide_all = True
                for it in self.also_hide:
                    it.setVisible(False)
                self.overlay.update()
            return True
        if mode == "review" and self.rv is not None:
            if k in (QtCore.Qt.Key_Space, QtCore.Qt.Key_Right) or t == "n":
                self.review_step(1)
                return True
            if k == QtCore.Qt.Key_Left or t == "b":
                self.review_step(-1)
                return True
            if t == "o":
                self.review_overview()
                return True
            if t == "c":
                self.review_choose()
                return True
            if k in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter) and self.rv.get("choosing"):
                self.review_choose(enter=False)
                return True
        if t == "z":
            self.undo()
            return True
        if t == "t":
            self.next_tile()
            return True
        if t == "x" and mode == "map":
            self.toggle_cur_tile()
            return True
        if t == "m":
            self.show_map.toggle()
            return True
        if mode == "train":
            if t in ("1", "2", "3", "e"):
                v = {"1": M.CELL, "2": M.BACKGROUND, "3": M.BETWEEN, "e": 0}[t]
                self.brush_group.button(v).setChecked(True)
                return True
            if t in ("[", "]"):
                sb = self.brush[self.brush_group.checkedId()]
                sb.set_value(min(sb.hi, max(sb.lo, sb.value() * (1.25 if t == "]" else 0.8))))
                return True
            if t == "l":
                self.show_labels.toggle()
                return True
            if t == "p":
                self.show_prob.toggle()
                return True
            if t == "u":
                self.live_kick(True)
                return True
        return False

    def key_release(self, e):
        if e.text().lower() == "h":
            if not e.isAutoRepeat():
                self.hide_all = False
                for it in self.also_hide:
                    it.setVisible(True)
                self.overlay.update()
            return True
        return False

    def refresh_all(self):
        self.update_map_info()
        self.update_model_info()
        self.update_label_info()
        self.update_find_info()
        self.check_refresh_info()
        self.review_refresh_info()
        p = self.proj
        if p is not None:
            c = p.counts() if p.cells else None
            self.count_info.setText("%s: %s." % (self.count["name"], ("%d cells" % c["total"]) if c else "no cells yet"))
        self.overlay.update()

    def _fit_image_rect(self, rect, margin=1.0):
        """Show an image-px rectangle (x0, y0, x1, y1)."""
        um = self.proj.um_per_px
        x0, y0, x1, y1 = rect
        r = QtCore.QRectF(x0 * um, y0 * um, (x1 - x0) * um, (y1 - y0) * um)
        self.view.fitInView(r, QtCore.Qt.KeepAspectRatio)
        if margin != 1.0:
            self.view.zoom_by(margin)
        self.view.zoomChanged.emit(self.view.transform().m11())

    def _image_px(self, p_um):
        um = self.proj.um_per_px
        return float(p_um[0]) / um, float(p_um[1]) / um

    def _view_rect_px(self):
        r = self.view.mapToScene(self.view.viewport().rect()).boundingRect()
        um = self.proj.um_per_px
        return r.left() / um, r.top() / um, r.right() / um, r.bottom() / um

    # ------------------------------------------------------------------ map
    def make_map(self):
        p = self.proj
        if p is None or self.jobs.busy:
            return
        if p.mask is None:
            return QtWidgets.QMessageBox.information(self, "Map", "Draw the retina outline first (step 1).")
        k = None if self.n_groups.currentText() == "Auto" else int(self.n_groups.currentText())
        if not p.marks().get("onh") and QtWidgets.QMessageBox.question(
                self, "Map", "The optic disc is not marked (step 1), so the map cannot tell centre from periphery.\n\n"
                "Make the map anyway?") != QtWidgets.QMessageBox.Yes:
            return
        tum = self.tile_um.value()

        def done(res):
            self.cur_tile = None
            self.refresh_all()
            self.say.emit("Map made: %d tiles in %d groups. Go to the next suggested tile to start painting." % res)
        self.jobs.run(lambda prog: p.make_map(tum, k, prog), done, "Making the map...")

    def update_map_info(self):
        _, _, R, _, _ = _cc()
        while self.legend.count():
            w = self.legend.takeAt(0).widget()
            if w:
                w.hide()
                w.deleteLater()
        p = self.proj
        if p is None or p.work is None or not p.has_map():
            self.map_info.setText("No map yet.")
            return
        st = p.state.get("map") or {}
        self.map_info.setText("%d tiles of %g µm in %d groups." % (len(p.tiles), st.get("tile_um", R.TILE_UM), p.n_groups()))
        painted = p.tile_painted().sum(axis=1) > 0
        ex = p.excluded_groups()
        for g in range(p.n_groups()):
            sel = p.tile_group == g
            _, words = R.describe_group(p.tile_fp, p.tile_group, g)
            sw = QtWidgets.QLabel()
            pm = QtGui.QPixmap(14, 14)
            pm.fill(QtGui.QColor(*R.GROUP_COLOURS[g % len(R.GROUP_COLOURS)]))
            sw.setPixmap(pm)
            lab = QtWidgets.QLabel("Group %d: %d tiles, %d painted. %s." % (g + 1, int(sel.sum()), int(painted[sel].sum()), words.capitalize()))
            lab.setWordWrap(True)
            cb = QtWidgets.QCheckBox("Count")
            cb.setChecked(g not in ex)
            cb.toggled.connect(lambda on, g=g: (p.set_group_excluded(g, not on), self.overlay.update(),
                                                self.say.emit("Group %d will %sbe counted. Find the cells again for this to take effect." % (g + 1, "" if on else "not "))))
            w = QtWidgets.QWidget()
            l = QtWidgets.QHBoxLayout(w)
            l.setContentsMargins(0, 0, 0, 0)
            l.addWidget(sw)
            l.addWidget(lab, 1)
            l.addWidget(cb)
            self.legend.addWidget(w)

    def map_click(self, p_um):
        p = self.proj
        if p is None or not p.has_map():
            return
        x, y = self._image_px(p_um)
        wx, wy = x / p.f, y / p.f
        t = p.tiles
        hit = np.flatnonzero((t[:, 1] <= wx) & (wx < t[:, 3]) & (t[:, 0] <= wy) & (wy < t[:, 2]))
        if len(hit):
            self.cur_tile = int(hit[0])
            self.tile_info.setText(self._describe_tile(self.cur_tile))
            self.overlay.update()

    def _describe_tile(self, i):
        p = self.proj
        g = int(p.tile_group[i])
        pt = p.tile_painted()[i]
        return "Tile %d, group %d%s. Background %.0f, noise %.1f. Painted here: %d cell and %d background pixels." % (
            i + 1, g + 1, " (left out of the count)" if p.tile_left_out(i) else "",
            math.exp(p.tile_fp[i, 0]), math.exp(p.tile_fp[i, 1]), pt[0], pt[1])

    def toggle_cur_tile(self):
        p = self.proj
        if p is None or self.cur_tile is None or not p.has_map():
            return self.say.emit("Click a tile on the map first.")
        out = p.toggle_tile_excluded(self.cur_tile)
        self.tile_info.setText(self._describe_tile(self.cur_tile))
        self.overlay.update()
        self.say.emit("Tile %d %s. Find the cells again for this to take effect." % (
            self.cur_tile + 1, "left out of the count" if out else "counted again"))

    def next_tile(self):
        p = self.proj
        if p is None or self.jobs.busy:
            return
        if not p.has_map():
            return QtWidgets.QMessageBox.information(self, "Map", "Make the map first (Map tab).")
        sug = p.suggest_tiles()
        if not sug:
            return self.say.emit("No more tiles to suggest: every group has been visited. Click any tile on the map to paint there.")
        s = sug[0]
        p.mark_tile_visited(s["tile"])
        self._goto_tile(s["tile"], "Suggested: %s. " % s["why"])

    def goto_cur_tile(self):
        if self.proj is None or self.cur_tile is None or not self.proj.has_map():
            return self.say.emit("Click a tile on the map first.")
        self._goto_tile(self.cur_tile, "")

    def _goto_tile(self, i, why):
        self.cur_tile = int(i)
        txt = why + self._describe_tile(i)
        self.tile_info.setText(txt)
        self.sug_info.setText(txt)
        if self.mode != "train":
            self.set_mode("train")
        self._fit_image_rect(self.proj.tile_rect_image(i), margin=0.9)
        self._view_changed()
        self.say.emit(why + "Paint a few cell bodies and plenty of background inside the white square.")

    # ------------------------------------------------------------------ model and training
    def settings_to_ui(self):
        _, M, *_ = _cc()
        s = self.proj.model.settings if self.proj else M.DEFAULT_SETTINGS
        for k, w in self.fv.items():
            if k not in s:
                s[k] = M.DEFAULT_SETTINGS[k]
            w.set_value(s[k])
        for cb, key, dflt in ((self.split_cb, "split_touching", True), (self.cut_cb, "cut_long", False),
                              (self.elong, "elongated", False)):
            cb.blockSignals(True)
            cb.setChecked(bool(s.get(key, dflt)))
            cb.blockSignals(False)
        self._show_filter_set()
        self.cell_um.setValue(float(s["cell_um"]))
        self._area_note()

    def _area_note(self):
        a = [math.pi * (self.fv[k].value() / 2) ** 2 for k in ("min_diam_um", "max_diam_um")]
        self.area_lbl.setText("Size is the diameter of a circle of the same area: %.1f to %.0f µm²" % (a[0], a[1]))

    def ui_to_settings(self):
        if self.proj is None:
            return
        s = self.proj.model.settings
        for k, w in self.fv.items():
            s[k] = float(w.value())
        s["split_touching"] = self.split_cb.isChecked()
        s["cut_long"] = self.cut_cb.isChecked()
        s["elongated"] = self.elong.isChecked()
        self._area_note()

    def _show_filter_set(self):
        long_ = self.elong.isChecked()
        self.flt_long.setVisible(long_)
        self.flt_round.setVisible(not long_)

    def elong_toggled(self, *_):
        self._show_filter_set()
        if self.proj is not None:
            self.ui_to_settings()
            self.filters_changed(False)
            self.redetect()

    def update_model_info(self):
        p = self.proj
        if p is None:
            self.model_info.setText("")
            return
        m = p.model
        if m.path:
            t = "Model: %s  (training from %d picture%s)" % (os.path.basename(m.path), len(m.sources), "" if len(m.sources) == 1 else "s")
            if self._topup_unsaved:
                t += "\n+ top-up on this picture (not saved in the model)"
        else:
            t = "New model (not saved yet)."
        self.model_info.setText(t)

    def update_label_info(self):
        _, M, *_ = _cc()
        p = self.proj
        if p is None or p.work is None:
            self.label_info.setText("")
            return
        c = p.label_counts()
        a = p.work_um ** 2
        t = "Painted: cell %.0f µm², background %.0f µm²" % (c[M.CELL] * a, (c[M.BACKGROUND] + c[M.OTHER]) * a)
        t += (", between cells %.0f µm²." % (c[M.BETWEEN] * a)) if c.get(M.BETWEEN) else "."
        if not p.has_model():
            t += "\nPaint some cell bodies AND some background to get a first prediction."
        self.label_info.setText(t)

    def _prepare_then(self, then):
        p = self.proj

        def work(prog):
            p.prepare(prog)
            if p.model.rf is None and len(p.model.y) and not np.asarray(p.labels[::7, ::7]).any():
                p.train()
            elif p.model.rf is not None:
                p.model.rf.n_jobs = 1
                if p.gen == 0:
                    p.gen = 1
            return True
        self.jobs.run(work, lambda _: then(), "Preparing the picture for the model...")

    def apply_cell_um(self):
        _, M, *_ = _cc()
        p = self.proj
        if p is None or self.jobs.busy:
            return
        v = self.cell_um.value()
        if abs(v - p.model.settings["cell_um"]) < 1e-6:
            return
        if len(p.model.y):
            if QtWidgets.QMessageBox.question(self, "Cell size", "The saved model was trained for cells of %.4g µm. Changing "
                                              "this starts a new, empty model for this picture (the saved model file is not "
                                              "touched). Continue?" % p.model.settings["cell_um"]) != QtWidgets.QMessageBox.Yes:
                self.cell_um.setValue(p.model.settings["cell_um"])
                return
            p.model = M.StainModel(**dict(p.model.settings))
        p.model.settings["cell_um"] = v
        p.model.settings["min_diam_um"] = v
        p.model.rf = None
        self._prepare_then(lambda: (self.settings_to_ui(), self.refresh_all(), self.say.emit("Cell size set. Labels were kept.")))

    def new_model(self):
        _, M, *_ = _cc()
        p = self.proj
        if p is None or self.jobs.busy:
            return
        if QtWidgets.QMessageBox.question(self, "New model", "Start a new, empty model for this picture? Your painted labels "
                                          "are kept; training from other pictures is dropped (saved model files are not "
                                          "touched).") != QtWidgets.QMessageBox.Yes:
            return
        p.model = M.StainModel(**dict(p.model.settings))
        self._topup_unsaved = False
        self._labels_dirty = True
        self.update_model_info()
        self.live_kick(True)

    def open_model(self):
        _, M, *_ = _cc()
        p = self.proj
        if p is None or self.jobs.busy:
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open a saved stain model", model_start_dir(),
                                                        "CellCount model (*.ccmodel);;All files (*)")
        if not path:
            return
        try:
            m = M.StainModel.load(path)
        except Exception as e:
            return QtWidgets.QMessageBox.warning(self, "Model", "Could not open the model:\n\n%s" % e)
        p.model = m
        self._topup_unsaved = bool(np.asarray(p.labels[::5, ::5]).any()) if p.work is not None else False
        self._labels_dirty = True

        def after():
            self.settings_to_ui()
            self.refresh_all()
            self.live_kick(True)
            self.say.emit("Model opened. Look at the green prediction; paint corrections if this staining needs a top-up.")
        self._prepare_then(after)

    def save_model(self):
        _, M, *_ = _cc()
        p = self.proj
        if p is None or self.jobs.busy:
            return
        has = bool(p.label_counts()[M.CELL])
        if p.model.path and has:
            b = QtWidgets.QMessageBox.question(
                self, "Save model", "Add the training on this picture to the model %s?\n\n(No saves a new model file "
                "instead.)" % os.path.basename(p.model.path),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No | QtWidgets.QMessageBox.Cancel)
            if b == QtWidgets.QMessageBox.Cancel:
                return
            if b == QtWidgets.QMessageBox.Yes:
                return self._save_model_to(p.model.path, include=True)
        elif p.model.path:
            return self._save_model_to(p.model.path, include=False)
        elif not has:
            return QtWidgets.QMessageBox.information(self, "Save model", "There is nothing to save yet: paint some cells and background first.")
        name, ok = QtWidgets.QInputDialog.getText(self, "Save model", "Name of the stain or cell type (for example Opn4, TH, c-Fos):",
                                                  text=p.model.settings.get("stain") or self.count["name"])
        if not ok or not name.strip():
            return
        p.model.settings["stain"] = name.strip()
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the stain model", os.path.join(models_dir(), name.strip() + ".ccmodel"),
                                                        "CellCount model (*.ccmodel)")
        if path:
            self._save_model_to(path, include=True)

    def _save_model_to(self, path, include):
        p = self.proj
        self.ui_to_settings()
        try:
            if include:
                X, y = p.gather_samples()
                if len(y):
                    p.model.add_samples(X, y, os.path.basename(p.image_path))
                p.model.fit()
                if p.model.rf is not None:
                    p.model.rf.n_jobs = 1
            p.model.save(path)
        except Exception as e:
            return QtWidgets.QMessageBox.warning(self, "Save model", "Could not save the model:\n\n%s" % e)
        self._topup_unsaved = False
        p.save_state()
        self.update_model_info()
        self.say.emit("Model saved: %s" % path)

    # painting
    def _brush_px(self):
        return max(0.05, self.brush[self.brush_group.checkedId()].value() / 2 / self.proj.um_per_px)

    def paint_begin(self, p_um):
        p = self.proj
        if p is None or p.work is None or self.jobs.busy:
            return
        x, y = self._image_px(p_um)
        p.begin_stroke()
        self._stroke = (x, y)
        self._stroke_pts = [(x, y)]
        p.paint(x, y, x, y, self._brush_px(), int(self.brush_group.checkedId()))
        self._update_around(x, y)

    def paint_to(self, p_um):
        p = self.proj
        if p is None or self._stroke is None:
            return
        x, y = self._image_px(p_um)
        p.paint(self._stroke[0], self._stroke[1], x, y, self._brush_px(), int(self.brush_group.checkedId()))
        self._update_around(x, y, self._stroke)
        self._stroke = (x, y)
        self._stroke_pts.append((x, y))

    def _update_around(self, x, y, prev=None):
        um = self.proj.um_per_px
        r = self._brush_px() * 2 + 4
        xs, ys = [x] + ([prev[0]] if prev else []), [y] + ([prev[1]] if prev else [])
        self.overlay.update(QtCore.QRectF((min(xs) - r) * um, (min(ys) - r) * um, (max(xs) - min(xs) + 2 * r) * um,
                                          (max(ys) - min(ys) + 2 * r) * um))

    def paint_end(self):
        if self._stroke is None:
            return
        self._stroke = None
        self._stroke_pts = []
        self.overlay.update()
        self._labels_changed()

    def _labels_changed(self):
        self._labels_dirty = True
        if self.proj.model.path:
            self._topup_unsaved = True
            self.update_model_info()
        if self.auto.isChecked():
            self.live_kick(True)
        else:
            self.update_label_info()

    def undo(self):
        if self.mode == "review":
            return self.review_undo()
        p = self.proj
        if p is None or p.work is None:
            return
        if p.undo_stroke():
            self._labels_changed()
            self.overlay.update()

    def clear_labels(self):
        p = self.proj
        if p is None or p.work is None:
            return
        if QtWidgets.QMessageBox.question(self, "Clear labels", "Remove every painted label on this picture? (A saved "
                                          "model keeps its own training.)") == QtWidgets.QMessageBox.Yes:
            p.clear_labels()
            self._labels_changed()
            self.overlay.update()

    def _view_tiles(self):
        """Working-image tiles in view, nearest the centre first."""
        _, _, _, F, _ = _cc()
        p = self.proj
        x0, y0, x1, y1 = self._view_rect_px()
        f = p.f * F.TILE
        nty, ntx = p.n_tiles()
        ts = [(ty, tx) for ty in range(max(0, int(y0 // f)), min(nty, int(y1 // f) + 1))
              for tx in range(max(0, int(x0 // f)), min(ntx, int(x1 // f) + 1))]
        cx, cy = (x0 + x1) / 2 / f, (y0 + y1) / 2 / f
        ts.sort(key=lambda t: (t[0] + 0.5 - cy) ** 2 + (t[1] + 0.5 - cx) ** 2)
        return ts

    def live_kick(self, train):
        p = self.proj
        if p is None or p.work is None or self.jobs.busy:
            return
        if train:
            self._live_train = True
        self._live_dirty = True
        if not self._live_running:
            self._live_start()

    def _live_start(self):
        p = self.proj
        self._live_running = True
        self._live_dirty = False
        do_train = self._live_train and self._labels_dirty
        self._live_train = False
        allt = self._view_tiles()
        tiles = [t for t in allt if p.tile_in_mask(*t)][:150]
        n_view = len(allt)
        show = self.show_prob.isChecked() and self.mode in ("train", "find")
        upd = _TileUpdate(self.overlay.update)
        self._upd = upd

        def work(prog):
            msg = ""
            if do_train:
                prog("Updating the model...", 0)
                t0 = time.time()
                self._labels_dirty = False
                if not p.train():
                    return "Paint some cell bodies and some background to get a prediction."
                msg = "Model updated (%.1f s)." % (time.time() - t0)
            if p.has_model() and show:
                p.predict_tiles(tiles, on_tile=lambda t: upd.tile.emit(), cancelled=lambda: self._live_dirty and self._live_train)
                if n_view > len(tiles) + 4:
                    msg += " Prediction shown for the middle of the view; zoom in to see it everywhere."
            return msg

        def done(msg):
            self._live_running = False
            if self.proj is not p:
                return
            self.update_label_info()
            self.overlay.update()
            if msg:
                self.say.emit(msg)
            if self._live_dirty:
                self._live_start()

        def failed(e):
            self._live_running = False
            self.say.emit("Could not update the model: %s" % e)
        ok = self.jobs.run(work, done, "Updating the model...", main=False, on_error=failed)
        if not ok:
            self._live_running = False

    def _view_changed(self):
        if self.proj is not None and self.overlay.isVisible():
            self._view_timer.start()

    def _view_settled(self):
        p = self.proj
        if p is None or p.work is None:
            return
        if (self.mode == "find" and p.objs and p.detect_stale() and not self.auto_whole.isChecked()
                and not self.jobs.busy and not p.state.get("review")):
            pv = self.preview
            r = self._preview_rect()
            if pv is None or pv["key"] != self._cur_detect_key() or not (
                    pv["rect"][0] <= r[0] + 1 and pv["rect"][1] <= r[1] + 1 and pv["rect"][2] >= r[2] - 1 and pv["rect"][3] >= r[3] - 1):
                self.redetect()
            return
        if not p.has_model() or self.mode != "train" or not self.show_prob.isChecked():
            return
        self.live_kick(False)

    # ------------------------------------------------------------------ find
    def find_cells(self):
        p = self.proj
        if p is None or self.jobs.busy:
            return
        if self._live_running:
            self.say.emit("Waiting for the model update to finish...")
            QtCore.QTimer.singleShot(300, self.find_cells)
            return
        self.ui_to_settings()
        if p.state.get("review") and p.cells and QtWidgets.QMessageBox.question(
                self, "Find cells", "A review of this count has been started. Finding the cells again replaces the "
                "reviewed cells. Continue?") != QtWidgets.QMessageBox.Yes:
            return

        def work(prog):
            if self._labels_dirty or not p.has_model():
                prog("Updating the model...", 0)
                self._labels_dirty = False
                if not p.train():
                    raise RuntimeError("There is no trained model yet. Paint some cell bodies and some background "
                                       "(Train), or open a saved model.")
            p.predict_all(prog)
            p.detect(prog)
            p.state["find_sig"] = p.training_signature()
            p.cells_from_detection()
            p.flush()
            return True

        def done(_):
            self.rv = None
            self.preview = None
            self._asked_refind = False
            self._push_cells()
            self.refresh_all()
            self.say.emit("Done. Adjust the filters if needed, then check groups or review.")
        self.jobs.run(work, done, "Finding cells...")

    def suggest_settings(self):
        p = self.proj
        if p is None or self.jobs.busy or p.work is None:
            return
        if self._live_running:
            QtCore.QTimer.singleShot(300, self.suggest_settings)
            return
        self.ui_to_settings()

        def done(res):
            sug, info = res
            st = p.model.settings
            names = {"threshold": ("Certainty needed", "%.2f", ""), "min_diam_um": ("Smallest size", "%.1f", " µm"),
                     "max_diam_um": ("Largest size", "%.1f", " µm"), "min_circ": ("Roundness at least", "%.2f", ""),
                     "min_brightness": ("Brightness at least", "%.0f", ""),
                     "min_area_um2": ("Smallest area", "%.1f", " µm²"), "max_area_um2": ("Largest area of one cell", "%.1f", " µm²")}
            lines = []
            for k, v in sug.items():
                nm, fmt, unit = names[k]
                lines.append("%s:  %s%s   (now %s)" % (nm, fmt % v, unit, fmt % float(st.get(k, 0))))
            msg = ("Tested on %d painted cells in %d tiles, with a model that had not seen them.\n\n" %
                   (info["n_cells"], info["n_tiles"])) + "\n".join(lines)
            msg += ("\n\nAt this certainty: %d painted cells found, %d missed, %d merged with a neighbour, %d cut in "
                    "pieces, %d objects on painted background." % (info["tp"], info["miss"], info["merge"], info["frag"], info["fp"]))
            if "typical_diam" in info:
                msg += "\nTypical cell: %.1f µm across." % info["typical_diam"]
            if info["n_good"] < 10:
                msg += "\n\nToo few clean examples to suggest sizes: paint more whole cell bodies in more places."
            if info["n_cells"] < 30:
                msg += "\n\nOnly %d painted cells: the suggestion is rough." % info["n_cells"]
            msg += "\n\nUse these settings?"
            if QtWidgets.QMessageBox.question(self, "Suggested settings", msg) != QtWidgets.QMessageBox.Yes:
                return
            for k, v in sug.items():
                st[k] = float(v)
            self.settings_to_ui()
            self.update_find_info()
            if p.objs:
                self.filters_changed(False)
                self.redetect()
            self.say.emit("Suggested settings applied. Press Find cells on the whole picture%s." % (" (or Update whole picture)" if p.objs else ""))
        self.jobs.run(lambda prog: p.suggest_settings(prog), done, "Testing the settings on your painted cells...")

    def _cur_detect_key(self):
        _, M, *_ = _cc()
        return M.detect_key(self.proj.model.settings) if self.proj else None

    def preview_active(self):
        p, pv = self.proj, self.preview
        return bool(p is not None and pv is not None and p.objs and p.detect_stale() and pv["key"] == self._cur_detect_key())

    def _preview_rect(self):
        p = self.proj
        f = p.f
        H, W = p.prob.shape
        x0, y0, x1, y1 = [q / f for q in self._view_rect_px()]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        cap = 1200
        if x1 - x0 > cap:
            c = (x0 + x1) / 2
            x0, x1 = c - cap / 2, c + cap / 2
        if y1 - y0 > cap:
            c = (y0 + y1) / 2
            y0, y1 = c - cap / 2, c + cap / 2
        return x0, y0, x1, y1

    def update_whole(self):
        self._redetect(True)

    def redetect(self):
        self._redetect(self.auto_whole.isChecked())

    def _redetect(self, whole):
        p = self.proj
        if p is None or p.work is None or not p.objs:
            return
        if self.jobs.busy:
            self._redetect_pending = True
            return
        self._redetect_pending = False
        self.ui_to_settings()
        if p.state.get("review"):
            return self.say.emit("These settings are locked while a review is in progress (Find cells starts again).")
        if not p.detect_stale() and not whole:
            self.preview = None
            self.update_find_info()
            self.overlay.update()
            return
        if whole:
            def done(_):
                self.preview = None
                p.cells_from_detection()
                self._push_cells()
                self.update_find_info()
                self.overlay.update()
                self.say.emit("Whole picture searched with the new settings.")
                if getattr(self, "_redetect_pending", False):
                    self.redetect()
            self.jobs.run(lambda prog: p.detect(prog), done, "Searching the whole picture with the new settings...")
            return
        rect = self._preview_rect()
        key = self._cur_detect_key()

        def work(prog):
            objs, num = p.detect_region(rect)
            return dict(rect=rect, objs=objs, num=num, key=key)

        def done(pv):
            self.preview = pv
            self.update_find_info()
            self.overlay.update()
            self.say.emit("Preview of the area in view. Press Update whole picture to use these settings everywhere.")
            if getattr(self, "_redetect_pending", False):
                self.redetect()
        self.jobs.run(work, done, "Searching the area in view...")

    def filters_changed(self, final=False):
        p = self.proj
        if p is None or p.work is None:
            return
        self.ui_to_settings()
        self.update_find_info()
        self.overlay.update()
        if final and p.objs and p.detect_stale() and (self.preview or {}).get("key") != self._cur_detect_key():
            self.redetect()
        if final and p.objs and not p.detect_stale() and p.cells_stale() and not self.jobs.busy:
            p.cells_from_detection()
            self._push_cells()

    def update_find_info(self):
        p = self.proj
        self.stale_lbl.setText("")
        self.typ_lbl.setText("")
        if p is None or p.work is None or not p.objs:
            self.find_info.setText("No cells found yet." if p is None or not p.is_manual() else "Manual count (no search).")
            return
        st = p.model.settings
        n = int(p.pass_mask().sum())
        t = "%d cells  (%d candidates before the filters)" % (n, len(p.objs))
        if st.get("elongated"):
            nc = int((p.clump_mask() & p.pass_mask()).sum())
            if nc:
                t += "\n%d possible clumps (orange)" % nc
            ok = p.pass_mask() & ~p.clump_mask()
            if ok.any():
                q = np.percentile(p.objs_num[ok, 2], [10, 50, 90])
                self.typ_lbl.setText("Cells found now: half are under %.1f µm², 80%% are between %.1f and %.1f µm²." % (q[1], q[0], q[2]))
        if p.detect_stale():
            if self.preview_active():
                t += "\nArea in view with the new settings: %d cells" % int(p.pass_mask(self.preview["num"]).sum())
                self.stale_lbl.setText("New settings shown in the area in view only.")
            else:
                self.stale_lbl.setText("Settings changed: press Update whole picture.")
        elif p.group_fit() is not None:
            e = p.estimate()
            t += "\nSettings fitted per group in use."
            if e is not None:
                t += "\nEstimated total: %.0f (likely %.0f to %.0f)" % (e["total"], e["lo"], e["hi"])
        self.find_info.setText(t)

    def ensure_cells(self, then=None):
        """Make the review's list of cells from the current search and filters (if out of date)."""
        p = self.proj
        if p is None or p.work is None or not p.objs or p.state.get("review") or p.is_manual():
            return then() if then else None
        fg = p.state.get("find_sig")
        if fg is not None and p.has_model() and not self._asked_refind and fg != p.training_signature():
            self._asked_refind = True
            if QtWidgets.QMessageBox.question(self, "Find again?", "The model was trained more after the cells were "
                                              "found, so the cells still come from the earlier prediction.\n\nFind the "
                                              "cells again with the current model now?") == QtWidgets.QMessageBox.Yes:
                self._asked_refind = False
                self.set_mode("find")
                self.find_cells()
                return None
        if p.detect_stale():
            if QtWidgets.QMessageBox.question(self, "New settings", "The search settings were changed and only tried "
                                              "on the area in view.\n\nSearch the whole picture with them now?\n\n(No keeps "
                                              "the cells found with the earlier settings.)") != QtWidgets.QMessageBox.Yes:
                self._revert_detect_settings()
            else:
                def done(_):
                    self.preview = None
                    self._push_cells()
                    self.refresh_all()
                    if then:
                        then()
                self.jobs.run(lambda prog: (p.detect(prog), p.cells_from_detection()), done, "Searching the whole picture...")
                return
        if p.cells_stale():
            p.cells_from_detection()
            self._push_cells()
            self.review_refresh_info()
            self.overlay.update()
        return then() if then else None

    def _revert_detect_settings(self):
        _, M, *_ = _cc()
        p = self.proj
        old = p.state.get("detect_key")
        if not old:
            return
        for k, v in zip(M.DETECT_KEYS, old):
            p.model.settings[k] = bool(v) if k in ("split_touching", "elongated", "cut_long") else float(v)
        if len(old) > len(M.DETECT_KEYS):
            p.model.settings["max_area_um2"] = float(old[-1])
        self.preview = None
        self.settings_to_ui()
        self.update_find_info()

    # ------------------------------------------------------------------ check groups
    def check_refresh_info(self):
        p = self.proj
        if p is None or p.work is None:
            self.chk_info.setText("")
            return
        gf = p.state.get("group_fit")
        self.use_fit.blockSignals(True)
        self.use_fit.setChecked(bool(gf and gf.get("use", True)))
        self.use_fit.blockSignals(False)
        if not p.has_map():
            self.chk_info.setText("Make the map first (Map tab).")
            return
        data = p.check_data()
        if not gf:
            self.chk_info.setText("No groups checked yet." if not data else "%d areas checked, not fitted yet." % len(data))
            return
        pm = self.pass_pct.value()
        lines = []
        ex = p.excluded_groups()
        for g in range(p.n_groups()):
            v = gf["groups"].get(str(g))
            if g in ex:
                lines.append("Group %d: not counted." % (g + 1))
            elif v is None:
                lines.append("Group %d: not checked." % (g + 1))
            elif v.get("borrowed") is not None:
                lines.append("Group %d: not checked, uses group %d's settings." % (g + 1, v["borrowed"] + 1))
            else:
                ok = v["err"] * 100 <= pm
                lines.append("Group %d: %d areas, %d true cells, found %d (%+.0f%%), F1 %.2f. Certainty %.2f, roundness "
                             "%.2f, brightness %.0f, smallest %.1f µm. %s" % (
                                 g + 1, len(v["tiles"]), v["truth"], v["found"], 100.0 * (v["found"] - v["truth"]) / max(v["truth"], 1),
                                 v["f1"], v["threshold"], v["min_circ"], v["min_brightness"], v["min_diam_um"], "PASS" if ok else "NEEDS WORK"))
        e = p.estimate() if p.objs and not p.detect_stale() else None
        if e is not None:
            lines.append("Estimated total: %.0f cells (likely %.0f to %.0f)." % (e["total"], e["lo"], e["hi"]))
        self.chk_info.setText("\n".join(lines))

    def check_start(self):
        p = self.proj
        if p is None or self.jobs.busy:
            return
        if not p.has_map():
            return QtWidgets.QMessageBox.information(self, "Check", "Make the map first (Map tab).")
        if self.rv is not None and self.rv.get("kind") != "check":
            return QtWidgets.QMessageBox.information(self, "Check", "A review is open. Pause or finish it first.")
        if self.rv is not None:
            return self.review_show()
        if not p.cells:
            if p.objs:
                p.cells_from_detection()
            else:
                return QtWidgets.QMessageBox.information(self, "Check", "Find the cells first (Find tab).")
        sur, inf, add = self.rv_sur.value(), self.rv_inf.value() / 100.0, (self.rv_add.value() or None)
        sv = p.state.get("check_session")
        if sv and sv.get("tiles"):
            tiles = [t for t in sv["tiles"] if t < len(p.tiles)]
            done, idx = set(sv.get("done", [])), sv.get("idx", 0)
        else:
            tiles = p.choose_check_tiles(2, seed=int(time.time()))
            done, idx = set(), 0
        if not tiles:
            return QtWidgets.QMessageBox.information(self, "Check", "There are no unpainted, unchecked tiles left to check.")
        boxes = [list(p.tile_rect_image(t)) for t in tiles]
        self.rv = dict(boxes=boxes, fracs=[1.0] * len(boxes), sel=list(range(len(boxes))), idx=min(idx, len(boxes) - 1),
                       done=done, undo=[], sur=sur, inf=inf, add=add, box=0, kind="check", tiles=tiles)
        self.set_mode("review")
        self.review_show()
        self.say.emit("Check: correct this tile (group %d) completely, then Space for the next. %d tiles to check." % (
            int(p.tile_group[tiles[self.rv["idx"]]]) + 1, len(tiles)))

    def check_finish(self):
        p, r = self.proj, self.rv
        tiles = [r["tiles"][i] for i in sorted(r["done"])]
        self.rv = None
        p.state["check_session"] = None
        p.save_review_cells()
        if not tiles:
            return self.say.emit("Check closed: no tile was finished.")
        p.record_check(tiles)

        def done(fits):
            self.check_refresh_info()
            self.update_find_info()
            pm = self.pass_pct.value()
            bad = [g for g, v in fits.items() if v.get("borrowed") is None and v["err"] * 100 > pm]
            if QtWidgets.QMessageBox.question(self, "Settings per group", "Settings fitted for each group:\n\n%s\n\nFind the "
                                              "cells on the whole picture with these settings now?" % self.chk_info.text()) == QtWidgets.QMessageBox.Yes:
                self.set_mode("find")
                self.find_cells()
            elif bad:
                self.say.emit("Group(s) %s missed the pass mark: paint more there, or check more tiles." % ", ".join(str(g + 1) for g in bad))
        self.jobs.run(lambda prog: p.fit_groups(prog), done, "Fitting the settings...")

    def check_paint_more(self):
        p = self.proj
        if p is None or not p.has_map():
            return
        gf = p.state.get("group_fit")
        pm = self.pass_pct.value()
        bad = sorted([(v["err"], int(g)) for g, v in gf["groups"].items()
                      if v.get("borrowed") is None and v["err"] * 100 > pm], reverse=True) if gf else []
        if not bad:
            return self.say.emit("Every checked group passes. Check more tiles if you want to be surer.")
        g = bad[0][1]
        i = p.suggest_in_group(g)
        if i is None:
            return self.say.emit("Group %d has no unpainted tiles left." % (g + 1))
        self._goto_tile(i, "Group %d missed the pass mark. " % (g + 1))

    def check_forget(self):
        p = self.proj
        if p is None:
            return
        if QtWidgets.QMessageBox.question(self, "Forget checks", "Forget all checked tiles and the settings fitted from "
                                          "them?") == QtWidgets.QMessageBox.Yes:
            p.forget_check()
            p.model.settings["fit_id"] = 0
            self.check_refresh_info()
            self.update_find_info()

    def _use_fit_toggled(self, on):
        p = self.proj
        if p is None:
            return
        p.set_use_fit(on)
        self.check_refresh_info()
        self.update_find_info()
        self.say.emit("Per-group settings %s. Find the cells again to apply." % ("on" if on else "off"))

    # ------------------------------------------------------------------ review
    def review_box_rect(self):
        if self.mode != "review" or self.rv is None or self.rv.get("overview"):
            return None
        return self.rv["boxes"][self.rv["idx"]]

    def _rv_pct_sel(self):
        r = self.rv
        fr = r["fracs"]
        area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
        tot = sum(area(b) * f for b, f in zip(r["boxes"], fr))
        sel = sum(area(r["boxes"][i]) * fr[i] for i in r["sel"])
        return 100.0 * sel / tot if tot else 0.0

    def review_refresh_info(self):
        p = self.proj
        if p is None:
            self.rv_info.setText("")
            return
        saved = p.state.get("review")
        if self.rv is None:
            if p.is_manual():
                self.rv_start_btn.setText("Resume review" if saved else "Start review")
                self.rv_info.setText("Manual count%s: %d cells added so far." % (
                    " started (%d of %d boxes done)" % (len(saved.get("done", [])), len(saved.get("sel") or saved["boxes"]))
                    if saved else "", len([c for c in p.cells if c["status"] == "keep"])))
                return
            self.rv_start_btn.setText("Resume review" if saved and p.cells else "Start review")
            if saved and p.cells:
                self.rv_info.setText("A review was started: %d of %d boxes done." % (len(saved.get("done", [])), len(saved.get("sel") or saved["boxes"])))
            elif p.cells:
                self.rv_info.setText("%d cells ready to review." % len(p.cells))
            else:
                self.rv_info.setText("Find the cells first (Find tab), or review an ROI zip, or count by hand.")
            return
        c = p.counts()
        r = self.rv
        sel = r["sel"]
        if r.get("choosing"):
            self.rv_info.setText("%d boxes chosen = %.1f%% of the retina.\nClick boxes on or off, then press Enter." % (len(sel), self._rv_pct_sel()))
            return
        pos = sel.index(r["idx"]) + 1 if r["idx"] in sel else 0
        nd = len([i for i in sel if i in r["done"]])
        t = "Box %d of %d   (%d done)" % (pos, len(sel), nd)
        if len(sel) < len(r["boxes"]):
            t += "   %.1f%% of the retina" % self._rv_pct_sel()
        self.rv_info.setText(t + "\nCells %d   wrong %d   removed %d   added %d" % (c["total"], c["rejected"], c["removed"], c["added"]))

    def review_load_zip(self):
        p = self.proj
        if p is None or self.jobs.busy:
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "ROI zip to review", os.path.dirname(p.image_path),
                                                        "ImageJ ROI set (*.zip *.roi);;All files (*)")
        if not path:
            return
        if p.cells and QtWidgets.QMessageBox.question(self, "ROI zip", "Replace the cells of this count with the ROIs in "
                                                      "this file?") != QtWidgets.QMessageBox.Yes:
            return
        try:
            p.cells_from_roi_zip(path)
        except Exception as e:
            return QtWidgets.QMessageBox.warning(self, "ROI zip", "Could not read the ROI file:\n\n%s" % e)
        self.rv = None
        self._push_cells()
        self.review_start()

    def manual_count(self):
        p = self.proj
        if p is None or self.jobs.busy:
            return
        if self.rv is not None:
            return QtWidgets.QMessageBox.information(self, "Manual count", "A review is open. Use End and start over (or Pause review) first.")
        if p.is_manual() and p.state.get("review"):
            return self.review_start()
        if (p.cells or p.state.get("review")) and QtWidgets.QMessageBox.question(
                self, "Manual count", "Start a manual count of %s?\n\nThe cells found automatically (and any review of "
                "them) are set aside for this count. Find cells brings them back." % self.count["name"]) != QtWidgets.QMessageBox.Yes:
            return
        d, ok = QtWidgets.QInputDialog.getDouble(self, "Manual count", "Diameter of the circle drawn for each cell you add (µm)?\n\n"
                                                 "(It can be changed during the count: Added cell diameter.)",
                                                 self.rv_add.value() or round(float(p.model.settings.get("cell_um", 6.0)) * 1.5, 1), 0.5, 200, 1)
        if not ok:
            return
        self.rv_add.setValue(d)
        p.cells_manual()
        self.update_find_info()
        self.review_start()
        self.say.emit("Manual count: click every cell to add it (click again to take it away), Space for the next box.")

    def review_start(self):
        p = self.proj
        if p is None:
            return
        if self.jobs.busy:
            # Something (e.g. a preview) is still finishing: start as soon as it is done, instead of doing nothing.
            self.say.emit("Starting the review as soon as the current step finishes...")
            if not getattr(self, "_rv_waiting", False):
                self._rv_waiting = True
                def again():
                    if self.jobs.busy:
                        return QtCore.QTimer.singleShot(300, again)
                    self._rv_waiting = False
                    self.review_start()
                QtCore.QTimer.singleShot(300, again)
            return
        if self.rv is not None:
            if self.rv.get("choosing"):
                self.review_choose(enter=True)
            else:
                self.review_show()
            return
        if not p.cells and not p.is_manual():
            if p.objs:
                p.cells_from_detection()
            else:
                return QtWidgets.QMessageBox.information(self, "Review", "There are no cells to review yet. Use Find cells "
                                                         "first, or press Manual cell count.")
        box, sur, inf = self.rv_box.value(), self.rv_sur.value(), self.rv_inf.value() / 100.0
        add = self.rv_add.value() or None
        saved = p.state.get("review")
        if saved and saved.get("boxes"):
            a = QtWidgets.QMessageBox.question(
                self, "Review", "A review of this count was started (%d boxes done).\n\nYes: carry on where you stopped.\n"
                "No: start again with the settings on this tab (your marks so far are kept)." % len(saved.get("done", [])),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No | QtWidgets.QMessageBox.Cancel)
            if a == QtWidgets.QMessageBox.Cancel:
                return
            if a == QtWidgets.QMessageBox.Yes:
                nb = len(saved["boxes"])
                self.rv = dict(boxes=saved["boxes"], fracs=saved.get("fracs") or [1.0] * nb, sel=saved.get("sel") or list(range(nb)),
                               idx=int(saved["idx"]), done=set(saved.get("done", [])), undo=[], sur=sur, inf=inf, add=add,
                               box=saved.get("box", box))
                self.rv_box.setValue(saved.get("box", box))
                self.set_mode("review")
                return self.review_show()
        boxes, fracs = p.make_boxes(box)
        if not boxes:
            return QtWidgets.QMessageBox.information(self, "Review", "No boxes to review.")
        which = self.rv_which.checkedId()
        if which == 1:
            sel = p.sample_boxes(boxes, fracs, self.rv_pct.value())
        elif which == 2:
            sel = []
        else:
            sel = list(range(len(boxes)))
        self.rv = dict(boxes=boxes, fracs=fracs, sel=sel, idx=sel[0] if sel else 0, done=set(), undo=[], sur=sur,
                       inf=inf, add=add, box=box)
        self.set_mode("review")
        if which == 2:
            self.review_choose(enter=True)
        else:
            self.review_autosave()
            self.review_show()

    def review_choose(self, enter=None):
        r = self.rv
        if r is None or self.mode != "review":
            return
        if enter is None:
            enter = not r.get("choosing")
        if enter:
            r["choosing"] = True
            r["overview"] = True
            self._fit_whole()
            self.review_refresh_info()
            self.overlay.update()
            return self.say.emit("Choose boxes: click a box to switch it on (white) or off (grey). Press Enter to start reviewing.")
        if not r["sel"]:
            return QtWidgets.QMessageBox.information(self, "Review", "Click at least one box to review.")
        r["choosing"] = False
        todo = [i for i in r["sel"] if i not in r["done"]]
        if r["idx"] not in r["sel"] or r["idx"] in r["done"]:
            r["idx"] = todo[0] if todo else r["sel"][0]
        self.review_autosave()
        self.review_show()

    def _fit_whole(self):
        g = self.project.geometry.outline
        if len(g) >= 3:
            lo, hi = g.min(0), g.max(0)
            self.view.fit(QtCore.QRectF(lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]))

    def review_show(self):
        r = self.rv
        r["overview"] = False
        r["choosing"] = False
        x0, y0, x1, y1 = r["boxes"][r["idx"]]
        s = r["sur"] / self.proj.um_per_px
        self._fit_image_rect((x0 - s, y0 - s, x1 + s, y1 + s))
        self.review_refresh_info()
        self.overlay.update()
        self.say.emit("Click wrong cells, click missed cells, then Space for the next box.")

    def review_autosave(self):
        p, r = self.proj, self.rv
        if r is None or p is None:
            return
        if r.get("kind") == "check":
            p.state["check_session"] = dict(tiles=r["tiles"], done=sorted(r["done"]), idx=r["idx"])
            try:
                p.save_review_cells()
            except Exception:
                pass
            return
        p.state["review"] = dict(boxes=r["boxes"], fracs=r["fracs"], sel=r["sel"], idx=r["idx"], done=sorted(r["done"]),
                                 sur=r["sur"], inf=r["inf"], add=r["add"], box=r.get("box", 500))
        try:
            p.save_review_cells()
            if len(p.cells) <= 5000:
                p.export(reviewed=True)
        except Exception:
            pass
        self._push_cells()

    def review_step(self, d):
        r = self.rv
        if r is None or self.mode != "review":
            return
        if r.get("choosing"):
            return self.review_choose(enter=False)
        if r.get("overview"):
            return self.review_show()
        sel = r["sel"]
        pos = sel.index(r["idx"]) if r["idx"] in sel else 0
        if d > 0:
            r["done"].add(r["idx"])
        if d > 0 and pos == len(sel) - 1 and r.get("kind") == "check":
            self.review_autosave()
            return self.check_finish()
        if d > 0 and pos == len(sel) - 1:
            self.review_autosave()
            self.review_refresh_info()
            if QtWidgets.QMessageBox.question(self, "Review", "That was the last box. Finish and save the review?") == QtWidgets.QMessageBox.Yes:
                self.review_finish()
            return
        r["idx"] = sel[max(0, min(len(sel) - 1, pos + d))]
        self.review_autosave()
        self.review_show()

    def review_overview(self):
        r = self.rv
        if r is None:
            return
        if r.get("overview"):
            if r.get("choosing"):
                self.review_choose(enter=False)
            else:
                self.review_show()
        else:
            r["overview"] = True
            self._fit_whole()
            self.overlay.update()
            self.say.emit("Overview: green boxes are done, white are still to do. Click a box to go to it, or press O to return.")

    def _add_diam(self):
        r = self.rv
        return r["add"] if r.get("add") else self.proj.mean_diam_um()

    def _rv_live(self):
        r, p = self.rv, self.proj
        if r is None or p is None:
            return
        D = _cc()[4]
        sur, inf, add = self.rv_sur.value(), self.rv_inf.value() / 100.0, (self.rv_add.value() or None)
        moved = sur != r["sur"]
        r["sur"], r["inf"] = sur, inf
        if add != r.get("add"):
            r["add"] = add
            d = self._add_diam()
            for c in p.cells:
                if c.get("src") == "added" and c["status"] != "removed":
                    rad = d / 2 / p.um_per_px
                    c.update(outline=D.circle_outline(c["x"], c["y"], rad), area_um2=math.pi * (d / 2) ** 2,
                             diam_um=d, major_um=d, minor_um=d)
        if moved and not r.get("overview") and self.mode == "review":
            self.review_show()
        else:
            self.overlay.update()

    def review_hit(self, x, y):
        p, r = self.proj, self.rv
        k = 1.0 + r["inf"]
        cx, cy = p.xy()
        if not len(cx):
            return None
        d = np.hypot(cx - x, cy - y)
        reach = 2.5 * k * max(p.model.settings["max_diam_um"], 3 * p.mean_diam_um()) / p.um_per_px
        tol = 4 / max(1e-9, self.view.px_per_um() * p.um_per_px)
        best, bd = None, 1e18
        for i in np.flatnonzero(d <= reach):
            c = p.cells[i]
            if c["status"] == "removed":
                continue
            rad = c["diam_um"] / 2 / p.um_per_px * k
            P = np.asarray(c["outline"])
            ctr = np.array([c["x"], c["y"]])
            Q = ctr + (P - ctr) * k
            from matplotlib.path import Path
            inside = Path(Q).contains_point((x, y)) or d[i] <= max(rad * 0.6, tol)
            if inside and d[i] < bd:
                best, bd = int(i), d[i]
        return best

    def review_click(self, p_um, right=False):
        p, r = self.proj, self.rv
        if p is None or r is None:
            return
        x, y = self._image_px(p_um)
        if r.get("overview"):
            for i, (x0, y0, x1, y1) in enumerate(r["boxes"]):
                if x0 <= x < x1 and y0 <= y < y1:
                    if r.get("choosing"):
                        r["sel"] = sorted(set(r["sel"]) ^ {i})
                        self.review_refresh_info()
                        self.overlay.update()
                    elif not right:
                        if i not in r["sel"]:
                            r["sel"] = sorted(r["sel"] + [i])
                        r["idx"] = i
                        self.review_show()
                    return
            return
        i = self.review_hit(x, y)
        if right:
            if i is None:
                return
            c = p.cells[i]
            r["undo"].append(("status", i, c["status"]))
            c["status"] = "removed"
        elif i is None:
            if not (0 <= x < p.src.width and 0 <= y < p.src.height):
                return
            p.add_cell(x, y, self._add_diam())
            r["undo"].append(("add", len(p.cells) - 1, None))
        else:
            c = p.cells[i]
            r["undo"].append(("status", i, c["status"]))
            if c["src"] == "added":
                c["status"] = "removed"
            else:
                c["status"] = "rejected" if c["status"] == "keep" else "keep"
        self.review_refresh_info()
        self.overlay.update()

    def review_undo(self):
        p, r = self.proj, self.rv
        if r is None or not r["undo"]:
            return
        what, i, old = r["undo"].pop()
        if what == "add":
            if i == len(p.cells) - 1:
                p.cells.pop()
            else:
                p.cells[i]["status"] = "removed"
        else:
            p.cells[i]["status"] = old
        self.review_refresh_info()
        self.overlay.update()

    def review_finish(self):
        p, r = self.proj, self.rv
        if r is None or self.jobs.busy:
            return
        r["choosing"] = False
        if r.get("kind") == "check":
            self.review_autosave()
            return self.check_finish()
        left = len([i for i in r["sel"] if i not in r["done"]])
        if left > 0 and QtWidgets.QMessageBox.question(self, "Review", "%d chosen box%s not been reviewed yet. Finish anyway?" % (
                left, " has" if left == 1 else "es have")) != QtWidgets.QMessageBox.Yes:
            return
        self.review_autosave()

        def work(prog):
            prog("Writing the ROI zip...", 0.3)
            written = p.export(reviewed=True)
            log, st = p.write_review_log(r["boxes"], r["fracs"], r["done"])
            return written, log, st
        self.jobs.run(work, self._review_finished, "Saving the review...")

    def _review_finished(self, res):
        p = self.proj
        written, log, st = res
        c = p.counts()
        msg = "Saved %d cells (%d marked wrong, %d removed, %d added).\n\n%s\n%s" % (
            c["total"], c["rejected"], c["removed"], c["added"], "\n".join(os.path.basename(w) for w in written), os.path.basename(log))
        if p.is_manual() and st["n_done"] and 0 < st["pct"] < 99.0:
            msg += ("\n\nManual count: %d cells in %d boxes = %.1f%% of the retina, so about %.0f cells on the whole retina."
                    % (st["final_in"], st["n_done"], st["pct"], st["final_in"] * 100.0 / st["pct"]))
        if st["n_done"] and st["pct"] < 99.0 and st["tot"]["auto"]:
            msg += ("\n\nYou reviewed %d boxes = %.1f%% of the retina.\nIn those boxes: %d found automatically, %d after "
                    "your review (x %.3f).\nWhole retina: %d found automatically, so about %.0f cells after correction."
                    % (st["n_done"], st["pct"], st["tot"]["auto"], st["final_in"], st["ratio"], st["n_auto_all"], st["estimate"]))
        self.save_info.setText(msg)
        self._push_cells()
        n_corr = c["rejected"] + c["removed"]
        if n_corr and not p.is_manual() and p.work is not None and (p.has_model() or len(p.model.y)):
            if QtWidgets.QMessageBox.question(self, "Review saved", msg + "\n\nUse the %d cells you marked wrong or removed to "
                                              "improve the model? (They become background labels on this picture.)" % n_corr) == QtWidgets.QMessageBox.Yes:
                n = p.corrections_to_labels()
                self._labels_dirty = True
                if p.model.path:
                    self._topup_unsaved = True

                def done(n):
                    self.refresh_all()
                    self.say.emit("The model learned from %d corrections. Save the model (Train) to keep this." % n)
                    self.save_model()
                self.jobs.run(lambda prog: (p.train(), n)[1], done, "Learning from the corrections...")
        else:
            QtWidgets.QMessageBox.information(self, "Review saved", msg)
        self.review_refresh_info()

    def review_pause(self):
        r = self.rv
        if r is None or self.jobs.busy:
            return
        self.review_autosave()
        self.rv = None
        self.refresh_all()
        self.say.emit("Check paused. Press Check groups to carry on." if r.get("kind") == "check" else
                      "Review paused and saved. Press Resume review to carry on.")

    def review_restart(self):
        p = self.proj
        if p is None or self.jobs.busy:
            return
        if self.rv is not None and self.rv.get("kind") == "check":
            return QtWidgets.QMessageBox.information(self, "Review", "This is a group check. Use Pause review, or Forget checks, instead.")
        if self.rv is None and not p.state.get("review"):
            return QtWidgets.QMessageBox.information(self, "Review", "No review has been started on this count.")
        a = QtWidgets.QMessageBox.question(
            self, "Start over", "End this review and start again?\n\nYes: keep the corrections you made so far.\nNo: throw "
            "them away and start from the cells as found.", QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No | QtWidgets.QMessageBox.Cancel)
        if a == QtWidgets.QMessageBox.Cancel:
            return
        self.rv = None
        p.state["review"] = None
        if a == QtWidgets.QMessageBox.No:
            p.cells = [dict(c, status="keep") for c in p.cells[:p._n_static]]
            p._xy = None
        p.save_review_cells()
        self._push_cells()
        self.refresh_all()
        self.say.emit("Review ended. Change the settings, then press Start review.")

    # ------------------------------------------------------------------ save
    def save_rois(self):
        p = self.proj
        if p is None:
            return
        if not p.cells:
            if p.objs:
                p.cells_from_detection()
            else:
                return QtWidgets.QMessageBox.information(self, "Save", "There are no cells yet. Use Find cells first.")
        reviewed = bool(p.state.get("review"))
        try:
            w = p.export(reviewed=reviewed)
        except Exception as e:
            return QtWidgets.QMessageBox.warning(self, "Save", "Could not save:\n\n%s" % e)
        c = p.counts()
        self.save_info.setText("Saved %d cells%s:\n%s\n\nin %s" % (c["total"], "" if reviewed else " (not reviewed)",
                                                                  "\n".join(os.path.basename(x) for x in w), p.roi_dir))
        self._push_cells()
        self.say.emit("Saved.")


class _TileUpdate(QtCore.QObject):
    """Lives in the window's thread: a tile finished in a worker thread redraws the overlay here."""
    tile = QtCore.Signal()

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.tile.connect(self._fire, QtCore.Qt.QueuedConnection)

    @QtCore.Slot()
    def _fire(self):
        self.fn()
