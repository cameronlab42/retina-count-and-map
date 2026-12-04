"""The picture viewer: a QGraphicsView whose scene is in micrometres (X right, Y down).

The picture is drawn by PyramidItem from CellCount's memory-mapped zoom levels (cellcount.imageio), in
512-pixel tiles made in background threads, so only what is on screen is ever read. While a tile is
being made the coarsest level stands in, so panning never waits. Everything else (outline, marks,
cells) is an ordinary scene item in micrometres on top.
"""
from __future__ import annotations

import collections
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

TILE = 512

CHANNEL_COLOURS = {"grey": (255, 255, 255), "red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 120, 255),
                   "magenta": (255, 0, 255), "cyan": (0, 255, 255), "yellow": (255, 255, 0)}


class Channel:
    """One channel of the picture and how it is shown."""

    def __init__(self, source, name, colour="grey", visible=True):
        self.src, self.name, self.colour, self.visible = source, name, colour, visible
        self.lo, self.hi = source.display_range()
        self.gamma = 1.0


def _to_rgb(channels, level, y0, y1, x0, x1):
    out = None
    for ch in channels:
        if not ch.visible:
            continue
        a = ch.src.read(level, y0, y1, x0, x1).astype(np.float32)
        v = np.clip((a - ch.lo) / max(1e-6, ch.hi - ch.lo), 0, 1)
        if ch.gamma != 1.0:
            v **= 1.0 / ch.gamma
        col = np.array(CHANNEL_COLOURS.get(ch.colour, (255, 255, 255)), np.float32)
        rgb = v[..., None] * col
        out = rgb if out is None else out + rgb
    if out is None:
        h, w = max(0, min(y1, channels[0].src.levels[level].shape[0]) - y0), max(0, min(x1, channels[0].src.levels[level].shape[1]) - x0)
        out = np.zeros((h, w, 3), np.float32)
    return np.ascontiguousarray(np.clip(out, 0, 255).astype(np.uint8))


def _qimage(rgb):
    h, w = rgb.shape[:2]
    img = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
    return img.copy()      # own the memory


class _TileSignals(QtCore.QObject):
    done = QtCore.Signal(object, object)


class _TileJob(QtCore.QRunnable):
    def __init__(self, key, channels, level, box, signals):
        super().__init__()
        self.key, self.channels, self.level, self.box, self.signals = key, channels, level, box, signals

    def run(self):
        try:
            rgb = _to_rgb(self.channels, self.level, *self.box)
            self.signals.done.emit(self.key, _qimage(rgb))
        except Exception as e:     # a tile that fails stays blank; the viewer keeps working
            self.signals.done.emit(self.key, e)


class PyramidItem(QtWidgets.QGraphicsItem):
    """Draws the multi-channel picture. Scene units are micrometres."""

    def __init__(self, channels, um_per_px, cache_mb=600):
        super().__init__()
        self.channels = channels
        self.um = float(um_per_px)
        src = channels[0].src
        self.H, self.W = src.height, src.width
        self.nlev = len(src.levels)
        self.version = 0
        self.cache = collections.OrderedDict()
        self.cache_bytes, self.cache_max = 0, cache_mb * 1e6
        self.pending = set()
        self.pool = QtCore.QThreadPool()
        self.pool.setMaxThreadCount(max(2, min(6, QtCore.QThread.idealThreadCount() - 1)))
        self.signals = _TileSignals()
        self.signals.done.connect(self._tile_done)
        self.stats = {"tiles": 0, "ms": 0.0}
        self.setFlag(QtWidgets.QGraphicsItem.ItemUsesExtendedStyleOption, True)
        self.setZValue(-10)
        self._make_overview()

    def _make_overview(self):
        L = self.nlev - 1
        a = self.channels[0].src.levels[L]
        self.overview = _qimage(_to_rgb(self.channels, L, 0, a.shape[0], 0, a.shape[1]))

    def boundingRect(self):
        return QtCore.QRectF(0, 0, self.W * self.um, self.H * self.um)

    def refresh(self):
        """Channel colours / ranges changed: drop tiles and redraw."""
        self.version += 1
        self.cache.clear()
        self.cache_bytes = 0
        self._make_overview()
        self.update()

    def _tile_done(self, key, img):
        self.pending.discard(key)
        if isinstance(img, Exception) or key[0] != self.version:
            return
        self.cache[key] = img
        self.cache_bytes += img.sizeInBytes()
        while self.cache_bytes > self.cache_max and self.cache:
            _, old = self.cache.popitem(last=False)
            self.cache_bytes -= old.sizeInBytes()
        f = 2 ** key[1]
        ty, tx = key[2], key[3]
        self.update(QtCore.QRectF(tx * TILE * f * self.um, ty * TILE * f * self.um, TILE * f * self.um, TILE * f * self.um))

    def paint(self, painter, option, widget=None):
        t0 = time.perf_counter()
        exposed = option.exposedRect.intersected(self.boundingRect())
        if exposed.isEmpty():
            return
        scale = painter.worldTransform().m11() * self.um        # screen px per picture px
        src = self.channels[0].src
        level = src.level_for(abs(scale))
        f = 2 ** level
        lv = src.levels[level]
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, abs(scale) < 1.5)
        # the stand-in picture under everything
        painter.drawImage(self.boundingRect(), self.overview)
        px = lambda v: v / self.um / f        # scene um -> level px
        tx0, tx1 = int(px(exposed.left()) // TILE), int(px(exposed.right()) // TILE)
        ty0, ty1 = int(px(exposed.top()) // TILE), int(px(exposed.bottom()) // TILE)
        for ty in range(max(0, ty0), min(ty1, (lv.shape[0] - 1) // TILE) + 1):
            for tx in range(max(0, tx0), min(tx1, (lv.shape[1] - 1) // TILE) + 1):
                key = (self.version, level, ty, tx)
                img = self.cache.get(key)
                y0, x0 = ty * TILE, tx * TILE
                y1, x1 = min(lv.shape[0], y0 + TILE), min(lv.shape[1], x0 + TILE)
                target = QtCore.QRectF(x0 * f * self.um, y0 * f * self.um, (x1 - x0) * f * self.um, (y1 - y0) * f * self.um)
                if img is not None:
                    self.cache.move_to_end(key)
                    painter.drawImage(target, img)
                elif level == self.nlev - 1:
                    continue        # the overview already is this level
                elif key not in self.pending:
                    self.pending.add(key)
                    self.pool.start(_TileJob(key, list(self.channels), level, (y0, y1, x0, x1), self.signals))
        self.stats["ms"] = (time.perf_counter() - t0) * 1000
        self.stats["level"] = level


class ImageView(QtWidgets.QGraphicsView):
    """Zoom with the wheel (or pinch / trackpad), pan by dragging with the middle button, Space+drag,
    or a plain drag when no tool is active. Tools receive scene (um) positions."""
    mouseMoved = QtCore.Signal(float, float)
    zoomChanged = QtCore.Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QtWidgets.QGraphicsScene(self))
        self.setRenderHints(QtGui.QPainter.Antialiasing)
        self.setViewportUpdateMode(QtWidgets.QGraphicsView.SmartViewportUpdate)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QtWidgets.QGraphicsView.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setBackgroundBrush(QtGui.QColor(30, 30, 30))
        self.setMouseTracking(True)
        self.tool = None                 # object with press/move/release/double/key(view, pos, event)
        self.picture = None
        self._pan = None
        self._space = False
        self.setTransformationAnchor(QtWidgets.QGraphicsView.NoAnchor)   # zoom_by keeps its own anchor

    # ---- content
    def set_picture(self, item):
        if self.picture is not None:
            self.scene().removeItem(self.picture)
        self.picture = item
        if item is not None:
            self.scene().addItem(item)

    def fit(self, rect=None):
        r = rect or self.scene().itemsBoundingRect()
        if r.isEmpty():
            return
        m = 0.03 * max(r.width(), r.height())
        r = r.adjusted(-m, -m, m, m)
        # a generous scene, so the scroll bars never stop a zoom or pan at the edge (which looks like a jump)
        self.setSceneRect(r.adjusted(-20 * r.width(), -20 * r.height(), 20 * r.width(), 20 * r.height()))
        self.fitInView(r, QtCore.Qt.KeepAspectRatio)
        self.zoomChanged.emit(self.transform().m11())

    def px_per_um(self):
        return self.transform().m11()

    def screen_tol_um(self, px=8):
        return px / max(1e-9, self.px_per_um())

    def zoom_by(self, k, anchor=None):
        """Zoom by k, keeping the picture point under `anchor` (viewport px; default: the mouse if it is
        over the picture, else the centre) exactly where it is, so nothing jumps."""
        s = self.transform().m11() * k
        if s < 1e-4 or s > 200 or k <= 0:
            return
        vp = self.viewport()
        if anchor is None:
            m = vp.mapFromGlobal(QtGui.QCursor.pos())
            anchor = QtCore.QPointF(m) if vp.rect().contains(m) else QtCore.QPointF(vp.rect().center())
        anchor = QtCore.QPointF(anchor)
        before = self.mapToScene(anchor.toPoint())
        self.scale(k, k)
        after = self.mapToScene(anchor.toPoint())
        d = after - before
        self.translate(d.x(), d.y())
        # keep exact: correct the remaining sub-pixel drift through the scroll bars
        now = self.mapFromScene(before)
        dx, dy = now.x() - anchor.x(), now.y() - anchor.y()
        if abs(dx) >= 1 or abs(dy) >= 1:
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() + int(round(dx)))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() + int(round(dy)))
        self.zoomChanged.emit(self.transform().m11())

    # ---- events
    def viewportEvent(self, e):
        if e.type() == QtCore.QEvent.NativeGesture and e.gestureType() == QtCore.Qt.ZoomNativeGesture:
            self.zoom_by(1.0 + e.value(), e.position())       # macOS trackpad pinch, about the fingers
            return True
        return super().viewportEvent(e)

    def wheelEvent(self, e):
        """Mouse wheel zooms. A trackpad's two-finger scroll pans (hold Ctrl/Cmd to zoom with it)."""
        ctrl = e.modifiers() & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier)
        if not e.pixelDelta().isNull() and not ctrl:
            d = e.pixelDelta()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
            return
        dy = e.angleDelta().y() or e.pixelDelta().y()
        self.zoom_by(1.0015 ** dy, e.position())

    def keyPressEvent(self, e):
        if e.key() == QtCore.Qt.Key_Space and getattr(self.tool, "claims_space", False):
            if self.tool.key(self, e):
                return
        if e.key() == QtCore.Qt.Key_Space and not e.isAutoRepeat():
            self._space = True
            self.viewport().setCursor(QtCore.Qt.OpenHandCursor)
            return
        if e.key() in (QtCore.Qt.Key_Plus, QtCore.Qt.Key_Equal):
            return self.zoom_by(1.25)
        if e.key() == QtCore.Qt.Key_Minus:
            return self.zoom_by(0.8)
        if e.key() == QtCore.Qt.Key_0:
            return self.fit()
        if self.tool is not None and self.tool.key(self, e):
            return
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if self.tool is not None and hasattr(self.tool, "key_release") and self.tool.key_release(self, e):
            return
        if e.key() == QtCore.Qt.Key_Space and not e.isAutoRepeat():
            self._space = False
            self.viewport().unsetCursor()
            if self.tool is not None:
                self.viewport().setCursor(self.tool.cursor)
            return
        super().keyReleaseEvent(e)

    def _pos(self, e):
        p = self.mapToScene(e.position().toPoint())
        return np.array([p.x(), p.y()])

    def mousePressEvent(self, e):
        self.setFocus()
        shift_pan = (getattr(self.tool, "shift_pans", False) and e.modifiers() & QtCore.Qt.ShiftModifier) or \
            (getattr(self.tool, "right_pans", False) and e.button() == QtCore.Qt.RightButton)
        if e.button() == QtCore.Qt.MiddleButton or self._space or shift_pan or (self.tool is None and e.button() == QtCore.Qt.LeftButton):
            self._pan = e.position()
            self.viewport().setCursor(QtCore.Qt.ClosedHandCursor)
            return
        if self.tool is not None:
            self.tool.press(self, self._pos(e), e)

    def enterEvent(self, e):
        w = QtWidgets.QApplication.focusWidget()
        if not isinstance(w, (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox, QtWidgets.QPlainTextEdit, QtWidgets.QTextEdit)):
            self.setFocus()
        super().enterEvent(e)

    def mouseMoveEvent(self, e):
        p = self._pos(e)
        self.mouseMoved.emit(p[0], p[1])
        if self._pan is not None:
            d = e.position() - self._pan
            self._pan = e.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
            return
        if self.tool is not None:
            self.tool.move(self, p, e)

    def mouseReleaseEvent(self, e):
        if self._pan is not None:
            self._pan = None
            self.viewport().unsetCursor()
            if self.tool is not None:
                self.viewport().setCursor(self.tool.cursor)
            return
        if self.tool is not None:
            self.tool.release(self, self._pos(e), e)

    def mouseDoubleClickEvent(self, e):
        if self.tool is not None:
            self.tool.double(self, self._pos(e), e)

    def set_tool(self, tool):
        if self.tool is not None:
            self.tool.leave(self)
        self.tool = tool
        self.viewport().setCursor(tool.cursor if tool else QtCore.Qt.ArrowCursor)
        if tool is not None:
            tool.enter(self)


def load_channels(image_path, cache_root, names=None, colours=None, progress=None):
    """Channels of a picture as pyramids cached in <retina folder>/cache/c<k>."""
    import os
    from cellcount import imageio
    info = imageio.inspect(image_path)
    n = info["n_channels"]
    default_cols = ["grey"] if n == 1 else ["red", "green", "blue", "magenta", "cyan", "yellow"]
    out = []
    for k in range(n):
        src = imageio.ImageSource(image_path, channel=k, cache_dir=os.path.join(cache_root, "c%d" % k),
                                  progress=progress)
        nm = (names[k] if names and k < len(names) else None) or (info["names"][k] if k < len(info.get("names") or []) else "Channel %d" % (k + 1))
        col = (colours[k] if colours and k < len(colours) else None) or default_cols[k % len(default_cols)]
        out.append(Channel(src, nm, col))
    return info, out
