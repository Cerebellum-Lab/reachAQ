"""The STOP window: a small always-on-top window with the one STOP button nothing can hide.

Audit B7-01 to B7-03 (2026-12-17): the panel's STOP was hidden by a selected training plan,
covered by the expanded Laser and Protocol panel, and dead while any application-modal dialog
was open, since Qt drops input to every window a modal blocks. Ben chose a separate
always-on-top window (2026-12-17).

A window an application-modal dialog blocks is let through by Qt only when the dialog is its
transient parent (QGuiApplicationPrivate::isWindowBlocked). So when this window is blocked it
makes the dialog that blocked it, the topmost modal, its transient parent, and lets go of it
once the dialog is gone: STOP takes clicks while any modal dialog is open, nested ones too.
"""

from __future__ import annotations

import time
from typing import Callable, Optional

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QGuiApplication, QWindow
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from reachaq.core.logging import get_verbose_logger

logger = get_verbose_logger(__name__)

#: Gap between the window and the screen's available edges, where it opens by default.
_EDGE_MARGIN_PX = 16
#: Room left below it by default for the main window's status bar.
_BOTTOM_MARGIN_PX = 48
#: How far from where it was placed a move must take it to be saved.
_MOVE_SAVE_THRESHOLD_PX = 40

STOP_WINDOW_TOOLTIP = (
    "Stop every pellet axis now (ESTOP), and put the laser out: shutters closed, output to "
    "0 V, any pulse cancelled.\n"
    "Home the stage before continuing; Refresh Hardware reopens the laser.\n"
    "This window stays on top and takes clicks while any dialog is open. Drag it by its "
    "title to move it; it opens where it was left."
)


class StopWindow(QWidget):
    """The always-on-top STOP window. `on_stop` is called on the Qt thread at each click.

    It cannot be closed by the operator (no close button; Alt+F4 is ignored) for as long as
    the application runs; close_for_exit() closes it as the main window finishes closing.
    """

    def __init__(self, on_stop: Callable[[], object], preferences=None):
        super().__init__(
            None,
            Qt.WindowType.Tool
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.CustomizeWindowHint
            | Qt.WindowType.WindowTitleHint,
        )
        self._on_stop = on_stop
        self._preferences = preferences
        self._closing_for_exit = False
        self._placed = False
        #: Where place() put it: a move that small is the window manager's, not the operator's.
        self._placed_at: Optional[QPoint] = None
        #: The modal window this one is the transient child of, while one blocks it.
        self._followed_modal: Optional[QWindow] = None
        self._filtered_handle: Optional[QWindow] = None
        self.setObjectName("StopWindow")
        self.setWindowTitle("reachAQ STOP")
        # Shown beside the main window without taking the keyboard from it.
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        # Never what keeps reachAQ running once the main window has closed.
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)

        self._button = QPushButton("STOP")
        self._button.setObjectName("floatingStopButton")
        self._button.setToolTip(STOP_WINDOW_TOOLTIP)
        # No keyboard focus: a Space or Enter meant for another window never presses it.
        self._button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._button.setMinimumSize(150, 64)
        self._button.setStyleSheet(
            "QPushButton { color: white; background-color: #b42318; font-weight: bold;"
            " font-size: 22px; border-radius: 6px; }"
            "QPushButton:pressed { background-color: #7a1710; }")
        self._button.clicked.connect(self._on_clicked)
        self._label = QLabel("Stage and laser")
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setToolTip(STOP_WINDOW_TOOLTIP)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 4)
        layout.setSpacing(2)
        layout.addWidget(self._button)
        layout.addWidget(self._label)

    @property
    def button(self) -> QPushButton:
        return self._button

    # --- STOP --------------------------------------------------------------------------

    def _on_clicked(self) -> None:
        try:
            self._on_stop()
        except Exception:
            logger.exception("STOP failed")
        self._label.setText(f"STOP pressed {time.strftime('%H:%M:%S')}")

    # --- placement ---------------------------------------------------------------------

    def place(self, near: Optional[QWidget] = None) -> None:
        """Open where the operator left it, if that is on a screen, else in the bottom-right
        corner of the screen `near` is on."""
        self.adjustSize()
        saved = self._saved_position()
        if saved is not None and self._is_on_a_screen(QRect(saved, self.size())):
            self.move(saved)
        else:
            self.move(self.default_position(near))
        self._placed_at = self.pos()
        self._placed = True

    def default_position(self, near: Optional[QWidget] = None) -> QPoint:
        screen = near.screen() if near is not None else None
        if screen is None:
            screen = QGuiApplication.primaryScreen()
        available = screen.availableGeometry() if screen is not None else QRect(0, 0, 1440, 900)
        size = self.frameGeometry().size() if self.isVisible() else self.sizeHint()
        return QPoint(
            available.right() - size.width() - _EDGE_MARGIN_PX,
            available.bottom() - size.height() - _BOTTOM_MARGIN_PX,
        )

    def _saved_position(self) -> Optional[QPoint]:
        if self._preferences is None:
            return None
        try:
            return self._preferences.stop_window_position
        except Exception:
            logger.exception("Could not read where the STOP window was left")
            return None

    @staticmethod
    def _is_on_a_screen(geometry: QRect) -> bool:
        return any(screen.availableGeometry().intersects(geometry)
                   for screen in QGuiApplication.screens())

    def moveEvent(self, event) -> None:
        super().moveEvent(event)
        # Only once placed, and only a real move: the placement itself, or a window manager
        # nudging it by its frame, is not the operator moving it, and saves nothing.
        if (self._placed and self._preferences is not None and self.isVisible()
                and self._placed_at is not None
                and (self.pos() - self._placed_at).manhattanLength() > _MOVE_SAVE_THRESHOLD_PX):
            try:
                self._preferences.stop_window_position = self.pos()
            except Exception:
                logger.exception("Could not save where the STOP window was left")

    # --- staying usable ----------------------------------------------------------------

    def showEvent(self, event) -> None:
        super().showEvent(event)
        handle = self.windowHandle()
        if handle is not None and handle is not self._filtered_handle:
            handle.installEventFilter(self)
            self._filtered_handle = handle
        # A modal already open when this shows blocks it from the start.
        QTimer.singleShot(0, self._follow_modal)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self._filtered_handle and event.type() == QEvent.Type.WindowBlocked:
            # Not changed inside the blocking update that sent this.
            QTimer.singleShot(0, self._follow_modal)
        return super().eventFilter(watched, event)

    def _follow_modal(self) -> None:
        """Be the transient child of the topmost modal window, or of none once none is open."""
        handle = self.windowHandle()
        if handle is None:
            return
        modal = QGuiApplication.modalWindow()
        if modal is handle:
            modal = None
        if modal is self._followed_modal and handle.transientParent() is modal:
            return
        previous = self._followed_modal
        if previous is not None:
            try:
                previous.visibleChanged.disconnect(self._on_followed_modal_visible_changed)
            except (RuntimeError, TypeError):
                pass  # Gone, or already disconnected.
        self._followed_modal = modal
        if modal is not None:
            modal.visibleChanged.connect(self._on_followed_modal_visible_changed)
        handle.setTransientParent(modal)
        if modal is not None:
            # Above the dialog it now belongs to.
            self.raise_()

    def _on_followed_modal_visible_changed(self, visible: bool) -> None:
        if not visible:
            QTimer.singleShot(0, self._follow_modal)

    # --- closing -----------------------------------------------------------------------

    def closeEvent(self, event) -> None:
        if not self._closing_for_exit:
            # No close button, and Alt+F4 does nothing: STOP is there while reachAQ runs.
            event.ignore()
            return
        super().closeEvent(event)

    def close_for_exit(self) -> None:
        """Close it for good: reachAQ is closing."""
        self._closing_for_exit = True
        handle = self.windowHandle()
        if handle is not None:
            handle.setTransientParent(None)
        self.close()
