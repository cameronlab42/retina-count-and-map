"""Zoom and pan on a matplotlib figure the way the picture in steps 1 and 2 works (trackpad pinch or mouse
wheel zooms about the pointer, two-finger scroll or dragging pans, 0 or a double-click shows it all), and the
picture drawn at full resolution for whatever part of the reconstruction is on screen."""
from __future__ import annotations

import math
import threading

import numpy as np
from PySide6 import QtCore


class ZoomPan(QtCore.QObject):
    """viewChanged: the visible area changed (sent ~0.2 s after the last move)."""
    viewChanged = QtCore.Signal()

    def __init__(self, plot):
        super().__init__(plot)
        self.plot = plot
        self.canvas = plot.canvas
        self.ax = None
        self.home = None               # (xlim, ylim) of the whole figure
        self.limits = None             # the zoomed view, kept across redraws
        self._drag = None
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self.viewChanged.emit)
        self.canvas.installEventFilter(self)
        self.canvas.setFocusPolicy(QtCore.Qt.ClickFocus)
        self.canvas.setAttribute(QtCore.Qt.WA_AcceptTouchEvents, True)
        self._tidy_toolbar()

    def _tidy_toolbar(self):
        """matplotlib's own zoom-to-rectangle and pan buttons would fight this zoom: replace them with Fit."""
        bar = self.plot.bar
        for a in list(bar.actions()):
            if a.text() in ("Pan", "Zoom", "Back", "Forward", "Home", "Subplots", "Customize"):
                a.setVisible(False)
        fit = bar.addAction("Fit")
        fit.setToolTip("Show the whole retina (or press 0, or double-click)")
        fit.triggered.connect(self.reset)
        bar.addAction("+").triggered.connect(lambda: self.zoom_by(1.5, self._centre()))
        bar.addAction("−").triggered.connect(lambda: self.zoom_by(1 / 1.5, self._centre()))

    def _centre(self):
        return QtCore.QPointF(self.canvas.width() / 2, self.canvas.height() / 2)

    # ------------------------------------------------------------------ after a redraw
    def attach(self, ax, keep=True):
        """The figure was drawn again: remember its full view and put back the zoom (keep=False forgets it)."""
        self.ax = ax
        self.home = (tuple(ax.get_xlim()), tuple(ax.get_ylim()))
        if keep and self.limits is not None:
            ax.set_xlim(*self.limits[0])
            ax.set_ylim(*self.limits[1])
        else:
            self.limits = None

    def zoomed(self):
        if self.ax is None or self.home is None:
            return False
        return abs(np.diff(self.ax.get_xlim())[0]) < 0.9 * abs(np.diff(self.home[0])[0])

    def reset(self):
        if self.ax is None or self.home is None:
            return
        self.ax.set_xlim(*self.home[0])
        self.ax.set_ylim(*self.home[1])
        self.limits = None
        self.canvas.draw_idle()
        self._timer.start()

    # ------------------------------------------------------------------ events
    def _data(self, pos):
        r = self.canvas.device_pixel_ratio or 1.0
        x, y = pos.x() * r, (self.canvas.height() - pos.y()) * r
        return self.ax.transData.inverted().transform((x, y))

    def _changed(self):
        self.limits = (tuple(self.ax.get_xlim()), tuple(self.ax.get_ylim()))
        self.canvas.draw_idle()
        self._timer.start()

    def zoom_by(self, k, pos):
        if self.ax is None or k <= 0:
            return
        cx, cy = self._data(pos)
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        hx = abs(self.home[0][1] - self.home[0][0])
        if (x1 - x0) / k > 1.5 * hx or abs(x1 - x0) / k < hx / 2000:
            return
        self.ax.set_xlim(cx - (cx - x0) / k, cx + (x1 - cx) / k)
        self.ax.set_ylim(cy - (cy - y0) / k, cy + (y1 - cy) / k)
        self._changed()

    def pan_px(self, dx, dy):
        if self.ax is None:
            return
        r = self.canvas.device_pixel_ratio or 1.0
        inv = self.ax.transData.inverted()
        a = inv.transform((0, 0))
        b = inv.transform((dx * r, -dy * r))
        d = b - a
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        self.ax.set_xlim(x0 - d[0], x1 - d[0])
        self.ax.set_ylim(y0 - d[1], y1 - d[1])
        self._changed()

    def _toolbar_busy(self):
        return bool(getattr(self.plot.bar, "mode", "")) and str(self.plot.bar.mode) != ""

    def eventFilter(self, obj, e):
        if self.ax is None:
            return False
        t = e.type()
        if t == QtCore.QEvent.NativeGesture:
            if e.gestureType() == QtCore.Qt.ZoomNativeGesture:         # macOS trackpad pinch, about the fingers
                self.zoom_by(1.0 + e.value(), e.position())
            elif e.gestureType() == QtCore.Qt.SmartZoomNativeGesture:  # two-finger double tap
                self.reset()
            return True
        if t == QtCore.QEvent.Wheel:
            ctrl = e.modifiers() & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier)
            if not e.pixelDelta().isNull() and not ctrl:           # trackpad two-finger scroll pans
                d = e.pixelDelta()
                self.pan_px(d.x(), d.y())
            else:
                dy = e.angleDelta().y() or e.pixelDelta().y()
                self.zoom_by(1.0015 ** dy, e.position())
            return True
        if self._toolbar_busy():
            return False
        if t == QtCore.QEvent.MouseButtonDblClick and e.button() == QtCore.Qt.LeftButton:
            self.reset()
            return True
        if t == QtCore.QEvent.MouseButtonPress and e.button() == QtCore.Qt.LeftButton:
            self._drag = e.position()
            return False
        if t == QtCore.QEvent.MouseMove and self._drag is not None and e.buttons() & QtCore.Qt.LeftButton:
            p = e.position()
            self.pan_px(p.x() - self._drag.x(), p.y() - self._drag.y())
            self._drag = p
            return True
        if t == QtCore.QEvent.MouseButtonRelease:
            self._drag = None
        if t == QtCore.QEvent.KeyPress:
            if e.key() == QtCore.Qt.Key_0:
                self.reset()
                return True
            if e.key() in (QtCore.Qt.Key_Plus, QtCore.Qt.Key_Equal, QtCore.Qt.Key_Minus):
                c = QtCore.QPointF(self.canvas.width() / 2, self.canvas.height() / 2)
                self.zoom_by(1.25 if e.key() != QtCore.Qt.Key_Minus else 0.8, c)
                return True
        return False


# ====================================================================================== full-resolution picture
class PictureSampler:
    """Colours of picture pixels (full-resolution pixel coordinates), read from the picture pyramid at the
    level that just gives one picture pixel per screen pixel or better."""

    def __init__(self, channels):
        self.channels = channels
        lv = channels[0].src.levels
        self.H, self.W = lv[0].shape[:2]
        self.f = [self.W / l.shape[1] for l in lv]          # downsampling of each level

    def __call__(self, cols, rows, px_per_out):
        """RGB uint8 (n x 3) for full-res (cols, rows); None where outside the picture."""
        from .viewer import _to_rgb
        out = np.zeros((len(cols), 3), np.uint8)
        ok = (cols >= 0) & (cols < self.W) & (rows >= 0) & (rows < self.H)
        if not ok.any():
            return out, ok
        k = 0
        while k + 1 < len(self.f) and self.f[k + 1] <= max(1.0, px_per_out):
            k += 1
        while True:
            f = self.f[k]
            c, r = cols[ok] / f, rows[ok] / f
            c0, c1 = int(c.min()), int(c.max()) + 1
            r0, r1 = int(r.min()), int(r.max()) + 1
            if (c1 - c0) * (r1 - r0) <= 36e6 or k + 1 >= len(self.f):
                break
            k += 1
        a = _to_rgb(self.channels, k, r0, r1, c0, c1)
        ci = np.clip((c - c0).astype(int), 0, a.shape[1] - 1)
        ri = np.clip((r - r0).astype(int), 0, a.shape[0] - 1)
        out[ok] = a[ri, ci]
        return out, ok


class PolarWarper:
    """The picture warped onto the polar plot for any window of it (same method as figures.warp_image_polar,
    so the picture and the cells stay together)."""

    def __init__(self, rec):
        from retinamap import density as D
        self.rec = rec
        self.P = np.asarray(rec.mesh_P, float)
        self.T = np.asarray(rec.mesh_T, int)
        U = D.unitvec(rec.mesh_phi, rec.mesh_lam)
        Mt = np.transpose(U[self.T], (0, 2, 1))
        det = np.linalg.det(Mt)
        self.good = np.isfinite(det) & (np.abs(det) > 1e-12)
        self.Minv = np.zeros_like(Mt)
        self.Minv[self.good] = np.linalg.inv(Mt[self.good])
        self.loc = D.SphereMeshLocator(rec)
        self.rm = 2 * math.sin((rec.phi0 + math.pi / 2) / 2)
        self.unitvec = D.unitvec

    def render(self, sampler, x0, x1, y0, y1, nw, nh):
        rec = self.rec
        out = np.zeros((nh, nw, 4), np.uint8)
        if self.loc.finder is None:
            return out
        px = (x1 - x0) / nw
        xs = x0 + (np.arange(nw) + 0.5) * px
        ys = y1 - (np.arange(nh) + 0.5) * (y1 - y0) / nh
        X, Y = np.meshgrid(xs, ys)
        inside = np.hypot(X, Y) <= self.rm * (1 + 1e-9)
        x, y = X[inside], Y[inside]
        if not len(x):
            return out
        idx = np.asarray(self.loc.finder(x, y), int)
        ok = idx >= 0
        ok[ok] = self.good[idx[ok]]
        if not ok.any():
            return out
        xo, yo, io = x[ok], y[ok], idx[ok]
        psi = 2 * np.arcsin(np.clip(np.hypot(xo, yo) / 2, 0, 1))
        V = self.unitvec(psi - math.pi / 2, np.arctan2(yo, xo))
        b = np.einsum("nij,nj->ni", self.Minv[io], V)
        b = b / b.sum(axis=1, keepdims=True)
        Tk = self.T[io]
        fx = np.sum(b * self.P[Tk, 0], axis=1)
        fy = np.sum(b * self.P[Tk, 1], axis=1)
        cols, rows = fx, rec.offset - fy
        # picture pixels per output pixel, from the spread of neighbouring samples
        span = max(np.ptp(cols), np.ptp(rows), 1.0)
        dens = span / max(1.0, math.sqrt(ok.sum()))
        rgb, good = sampler(cols, rows, dens)
        ii, jj = np.where(inside)
        ii, jj = ii[ok][good], jj[ok][good]
        out[ii, jj, :3] = rgb[good]
        out[ii, jj, 3] = 255
        return out


def render_flat(rec, sampler, Minv, x0, x1, y0, y1, nw, nh):
    """The picture for a window of the flat-mount view (Minv: data coords -> folder pixels, or None)."""
    xs = x0 + (np.arange(nw) + 0.5) * (x1 - x0) / nw
    ys = y1 - (np.arange(nh) + 0.5) * (y1 - y0) / nh
    X, Y = np.meshgrid(xs, ys)
    Q = np.c_[X.ravel(), Y.ravel()]
    if Minv is not None:
        Q = Q @ Minv[:2, :2].T + Minv[:2, 2]
    cols, rows = Q[:, 0], rec.offset - Q[:, 1]
    dens = abs(x1 - x0) / nw            # data units are folder pixels (turned/mirrored, same size)
    rgb, good = sampler(cols, rows, dens)
    out = np.zeros((nh * nw, 4), np.uint8)
    out[good, :3] = rgb[good]
    out[good, 3] = 255
    return out.reshape(nh, nw, 4)


class Background(QtCore.QObject):
    """Run one function at a time off the main thread; only the newest result is delivered."""
    done = QtCore.Signal(object, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._tok = 0

    def run(self, fn, tag):
        self._tok += 1
        tok = self._tok

        def go():
            try:
                r = fn()
            except Exception as e:          # a failed detail just leaves the overview picture
                import traceback
                traceback.print_exc()
                r = None
            if tok == self._tok:
                self.done.emit(tag, r)
        threading.Thread(target=go, daemon=True).start()
