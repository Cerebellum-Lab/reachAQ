"""Preferences → Cameras: the camera order (camera1..N, left to right from behind the mount) and nicknames."""

from typing import List, Optional

from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
from PySide6.QtCore import Qt

from reachaq.core.configuration.camera_order import camera_id_name, camera_key
from reachaq.core.logging import get_verbose_logger
from reachaq.app.model.operator_alerts import operator_text

logger = get_verbose_logger(__name__)

_ID, _NICKNAME, _CAMERA = range(3)
_SLOT_ROLE = Qt.ItemDataRole.UserRole


class CameraOrderWidget(QWidget):
    """A table of the configured cameras, leftmost first, with their nicknames.

    Up and Down move a camera; "Suggest from calibration" orders the calibrated cameras as the
    active calibration's fit places them; "Confirm order" saves the order and nicknames, and the
    configuration is loaded again so every camera takes its id. Nicknames are display only.
    """

    def __init__(self, app_model, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._app_model = app_model
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Cameras are numbered camera1, camera2, ... from left to right as seen from behind the camera"
            " mount. Every file and setting uses that id; the nickname is only shown beside it.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self._status = QLabel()
        self._status.setWordWrap(True)
        layout.addWidget(self._status)
        table = self._table = QTableWidget(0, 3, self)
        table.setHorizontalHeaderLabels(["Id", "Nickname", "Camera"])
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)
        table.verticalHeader().setVisible(False)
        layout.addWidget(table)
        buttons = QHBoxLayout()
        self._up = QPushButton("Move left (up)")
        self._down = QPushButton("Move right (down)")
        self._suggest = QPushButton("Suggest from calibration")
        self._confirm = QPushButton("Confirm order")
        for button in (self._up, self._down, self._suggest, self._confirm):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self._up.clicked.connect(lambda: self._move(-1))
        self._down.clicked.connect(lambda: self._move(1))
        self._suggest.clicked.connect(self._on_suggest)
        self._confirm.clicked.connect(self._on_confirm)
        self.refresh()

    def refresh(self) -> None:
        """Show the order the app applies now."""
        self._fill(list(self._app_model.ordered_cameras()))
        warning = self._app_model.camera_order_warning
        self._status.setText("The order is confirmed." if warning is None else f"⚠ {warning[0].upper()}{warning[1:]}.")

    def _fill(self, cameras: List) -> None:
        table = self._table
        nicknames = self.nicknames() if table.rowCount() else {}
        table.setRowCount(len(cameras))
        for row, camera in enumerate(cameras):
            id_item = QTableWidgetItem(camera_id_name(row + 1))
            id_item.setFlags(id_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            id_item.setData(_SLOT_ROLE, camera.camera_id)
            nickname = QTableWidgetItem(nicknames.get(camera.camera_id, camera.nickname))
            described = QTableWidgetItem(self._describe(camera))
            described.setFlags(described.flags() & ~Qt.ItemFlag.ItemIsEditable)
            table.setItem(row, _ID, id_item)
            table.setItem(row, _NICKNAME, nickname)
            table.setItem(row, _CAMERA, described)

    @staticmethod
    def _describe(camera) -> str:
        key = camera_key(camera.active_config)
        source = f"serial {key}" if not key.startswith("slot") else "no serial"
        state = "" if camera.is_enabled else ", disabled"
        return f"now {camera.name}; {source}{state}"

    def slots(self) -> list:
        """The configuration slots, leftmost first, as the table shows them."""
        return [self._table.item(row, _ID).data(_SLOT_ROLE) for row in range(self._table.rowCount())]

    def nicknames(self) -> dict:
        return {self._table.item(row, _ID).data(_SLOT_ROLE): self._table.item(row, _NICKNAME).text().strip()
                for row in range(self._table.rowCount())}

    def _cameras_in_table_order(self) -> list:
        by_slot = {camera.camera_id: camera for camera in self._app_model.ordered_cameras()}
        return [by_slot[slot] for slot in self.slots()]

    def _move(self, step: int) -> None:
        row = self._table.currentRow()
        target = row + step
        if row < 0 or not 0 <= target < self._table.rowCount():
            return
        cameras = self._cameras_in_table_order()
        cameras[row], cameras[target] = cameras[target], cameras[row]
        self._fill(cameras)
        self._table.selectRow(target)

    def _on_suggest(self) -> None:
        placed, unplaced = self._app_model.suggest_camera_order()
        if len(placed) < 2:
            QMessageBox.information(self, "Camera order", "The active 3D calibration cannot suggest an order: it"
                                    " places fewer than two of the configured cameras.")
            return
        # The cameras the calibration cannot place keep their positions; the placed ones fill the rest.
        current = self._cameras_in_table_order()
        queue = iter(placed)
        self._fill([camera if camera in unplaced else next(queue) for camera in current])
        self._status.setText(
            "Suggested from the calibration (it assumes image-upright cameras): check it, move any camera it"
            " could not place (" + (", ".join(c.nickname for c in unplaced) or "none") + "), then confirm.")

    def _on_confirm(self) -> None:
        try:
            self._app_model.set_camera_order(self.slots(), self.nicknames())
        except Exception as err:
            QMessageBox.warning(self, "Camera order", f"The camera order was not saved: {operator_text(err)}")
            return
        self.refresh()
