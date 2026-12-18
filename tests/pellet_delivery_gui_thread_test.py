"""The pellet delivery tool updates its widgets on the GUI thread only.

Board status arrives on the CAN message-handler thread, and the model raises
its property-changed events there. (Audit B8-02.)
"""

import os
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QLabel

from reachaq.core import Offset3DTuple
from reachaq.pellet_delivery.view.pellet_control import PelletControl
from reachaq.pellet_delivery.view.pellet_status import PelletStatus
from reachaq.pyside.xyz_label import XYZQLabel

from pellet_control_construction_test import _PelletModelStub


class _ConnectedModel(_PelletModelStub):
    def __init__(self):
        super().__init__()
        self.is_connected = True
        self.send_xyz = Offset3DTuple(0.0, 0.0, 0.0)
        self.load_arm = None
        self.cover_arm = None


def test_status_from_a_worker_thread_reaches_widgets_on_the_gui_thread(monkeypatch):
    app = QApplication.instance() or QApplication([])
    model = _ConnectedModel()
    control = PelletControl(model)
    status = PelletStatus(model)
    app.processEvents()
    calls = []

    def recording(cls, name):
        original = getattr(cls, name)

        def wrapper(self, *args, **kwargs):
            calls.append((name, QThread.currentThread() is app.thread()))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(cls, name, wrapper)

    recording(QDoubleSpinBox, "setValue")
    recording(XYZQLabel, "update_coordinate")
    recording(QLabel, "setText")

    def board_status():
        model.xyz = Offset3DTuple(5.5, 0.0, 0.0)
        model.property_changed("x", 5.5, 0.0)
        model.property_changed("send_x", 20.0, 0.0)
        model.property_changed("load_arm", 30.0, None)

    worker = threading.Thread(target=board_status, name="SystemMessageHandler")
    try:
        worker.start()
        worker.join(5)
        app.processEvents()

        assert {name for name, _ in calls} >= {"setValue", "update_coordinate", "setText"}
        assert [name for name, on_gui in calls if not on_gui] == []
        assert control._x_pos.value() == 5.5
        assert status._load_arm.text() == "30.0"
    finally:
        control.close()
        status.close()
