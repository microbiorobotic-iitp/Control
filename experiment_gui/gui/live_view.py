"""Live microscope view: shows BGR frames, lets the user drag a box (robot selection) and reports it in
image pixel coordinates.  Overlays are drawn on the frame by the caller (OpenCV) before show_frame()."""
from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QPoint, QRect, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QLabel, QRubberBand, QSizePolicy


class LiveView(QLabel):
    boxSelected = pyqtSignal(int, int, int, int)        # x, y, w, h in image pixels

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet('background: #202020; color: #cccccc;')
        self.setText('no frames yet')
        self._img_w, self._img_h = 640, 480
        self._draw_rect = QRect()
        self._band = None
        self._origin = None

    def show_frame(self, bgr: np.ndarray):
        h, w = bgr.shape[:2]
        self._img_w, self._img_h = w, h
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(pix)
        x = (self.width() - pix.width()) // 2
        y = (self.height() - pix.height()) // 2
        self._draw_rect = QRect(x, y, pix.width(), pix.height())

    def to_image(self, pt: QPoint):
        if self._draw_rect.isEmpty():
            return None
        sx = self._img_w / self._draw_rect.width()
        sy = self._img_h / self._draw_rect.height()
        return ((pt.x() - self._draw_rect.x()) * sx, (pt.y() - self._draw_rect.y()) * sy)

    # ---- rubber band selection ------------------------------------------------------------------
    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton and not self._draw_rect.isEmpty():
            self._origin = ev.pos()
            if self._band is None:
                self._band = QRubberBand(QRubberBand.Rectangle, self)
            self._band.setGeometry(QRect(self._origin, QSize()))
            self._band.show()
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._band is not None and self._origin is not None:
            self._band.setGeometry(QRect(self._origin, ev.pos()).normalized())
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self._band is not None and self._origin is not None and ev.button() == Qt.LeftButton:
            r = QRect(self._origin, ev.pos()).normalized()
            self._band.hide()
            self._origin = None
            a, b = self.to_image(r.topLeft()), self.to_image(r.bottomRight())
            if a is not None and b is not None:
                x0, y0 = max(0, int(a[0])), max(0, int(a[1]))
                x1, y1 = min(self._img_w, int(b[0])), min(self._img_h, int(b[1]))
                if x1 - x0 >= 4 and y1 - y0 >= 4:
                    self.boxSelected.emit(x0, y0, x1 - x0, y1 - y0)
        super().mouseReleaseEvent(ev)
