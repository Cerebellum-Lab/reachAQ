import math
from typing import Optional, Callable
from functools import partial

from PySide6.QtCore import Signal, Qt, QTimer
from PySide6.QtWidgets import (QLabel, QSpinBox, QWidget, QPushButton, QVBoxLayout, QHBoxLayout, QGridLayout,
                               QDoubleSpinBox)

from reachaq.behavior.behavior_algorithm import BehaviorAlgoProps
from reachaq.core import AnimalSubject, Offset3DTuple
from reachaq.core.logging import get_verbose_logger

from reachaq.pyside import CardWidget
from reachaq.pyside.StackedContent import StackedLayout
from reachaq.pyside.content_widget import ContentWidget, invoke_method
from reachaq.app.model.app_model import AppModel

from reachaq.app.model.hardware_model import HardwareModel
from reachaq.app.model.operator_actions import manual_command_state_refusal, operator_stop, stage_home


logger = get_verbose_logger(__name__)


_UI_POSITION_MIN = 0.0
_UI_POSITION_MAX = 35.0

#: How long a click keeps every manual command disabled when no command shows up for it,
#: as when the pellet machine refuses it: a second click, a double-click's, sent nothing
#: (audit B7-05). A command that shows up ends the hold at once.
COMMAND_CLICK_HOLD_MS = 1000


def _format_motor_feedback_value(value: float) -> str:
    if not math.isfinite(value):
        return "—"
    formatted = f"{value:.1f}"
    if formatted == "-0.0":
        formatted = "0.0"
    return formatted.replace("-", "−", 1)


def _format_motor_feedback(status: str, position: Offset3DTuple) -> str:
    x, y, z = (_format_motor_feedback_value(value) for value in position)
    return f"• {status} •   X {x} | Y {y} | Z {z} mm"


def _motor_to_ui_value(value: float) -> float:
    if not math.isfinite(value):
        return value
    return min(_UI_POSITION_MAX, max(_UI_POSITION_MIN, value))


def _motor_to_ui_position(position: Offset3DTuple) -> Offset3DTuple:
    return Offset3DTuple(*(
        _motor_to_ui_value(value)
        for value in position
    ))


class _EditablePositionSpinBox(QDoubleSpinBox):
    """A position editor whose first keyboard input replaces the current value."""

    def __init__(self):
        super().__init__()
        self._replace_on_next_key = False

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self._replace_on_next_key = True

    def keyPressEvent(self, event):
        if self._replace_on_next_key and (
            event.text()
            or event.key() in {Qt.Key.Key_Backspace, Qt.Key.Key_Delete}
        ):
            self.selectAll()
        self._replace_on_next_key = False
        super().keyPressEvent(event)


class HardwareControlContent(ContentWidget):

    position_changed = Signal(int, name="position_changed")
    command_changed = Signal(str, name="command_changed")

    def __init__(self, app_model: AppModel):
        super().__init__()

        self._app_model = app_model
        self._hardware_model = app_model.hardware

        self._commands_widgets = []
        add_cmd_widget = self._commands_widgets.append
        #: The command widgets that move the stage or a servo. After a STOP, or with an
        #: axis needing a home, only these disable: Home clears either state (B7-07).
        self._motion_widgets = []

        def add_motion_widget(widget):
            add_cmd_widget(widget)
            self._motion_widgets.append(widget)
        #: Set by a command's click until its command shows up (pending), or
        #: COMMAND_CLICK_HOLD_MS pass: the commands stay disabled meanwhile (B7-05).
        self._click_held = False
        self._click_hold_timer = QTimer(self)
        self._click_hold_timer.setSingleShot(True)
        self._click_hold_timer.setInterval(COMMAND_CLICK_HOLD_MS)
        self._click_hold_timer.timeout.connect(self._end_click_hold)

        def log_hardware_cmd(cmd: Callable):
            orig_func = getattr(cmd, "_orig_func_qualname", cmd)
            logger.verbose("User-control: Executing %s", orig_func)
            # Disabled before the command is asked for: its token is made later, on the
            # behaviour thread, and a double-click's second click came in between.
            self._begin_click_hold()
            return cmd()

        # Header
        layout = QHBoxLayout()
        layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
        layout.setSpacing(8)

        layout.addWidget(QLabel("Pellet:"))
        self._pellet_version = QLabel("(unknown version)")
        layout.addWidget(self._pellet_version)

        self._card_widget = CardWidget(title="Hardware Control", header_right_layout=layout)
        # self._card_widget.setSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Preferred)

        layout = QGridLayout()
        layout.setContentsMargins(8, 4, 8, 6)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(4)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

        label = QLabel("<b>Pellet Release Location (mm)</b>")
        label.setAlignment(Qt.AlignCenter)
        layout.addWidget(label, 0, 0)

        label = QLabel("<b>Compound Move</b>")
        label.setAlignment(Qt.AlignCenter)
        label.setContentsMargins(0, 0, 0, 4)  # ensure small margin below
        layout.addWidget(label, 0, 1)

        def set_xyz(coord: str):
            value = getattr(self, f"_{coord}_pos").value()
            meth = getattr(self._hardware_model, f"set_{coord}")
            self._begin_click_hold()
            meth(value, sender="UI-Set-Button")

        sub_layout = QGridLayout()
        sub_layout.setContentsMargins(0, 0, 0, 0)
        sub_layout.setHorizontalSpacing(4)
        sub_layout.setVerticalSpacing(4)
        sub_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        row = col = 0

        def add_coord(coord: str):
            nonlocal row
            pos = _EditablePositionSpinBox()
            add_cmd_widget(pos)
            pos.setReadOnly(False)
            pos.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            pos.lineEdit().setReadOnly(False)
            pos.setValue(0)
            pos.setContentsMargins(0, 0, 0, 0)
            pos.setMinimumWidth(60)
            pos.setDecimals(1)
            pos.setSingleStep(0.5)
            pos.setRange(_UI_POSITION_MIN, _UI_POSITION_MAX)
            pos.setAlignment(Qt.AlignmentFlag.AlignRight)
            range_label = QLabel(
                f"[ {_UI_POSITION_MIN:>5.1f} : {_UI_POSITION_MAX:<5.1f}]"
            )
            set_button = QPushButton("Set")
            add_motion_widget(set_button)
            set_button.clicked.connect(partial(set_xyz, coord))
            sub_layout.addWidget(QLabel(f"{coord.upper()} :"), row, col)
            sub_layout.addWidget(pos, row, col + 1)
            sub_layout.addWidget(range_label, row, col + 2)
            sub_layout.addWidget(set_button, row, col + 3)
            row += 1
            return pos, set_button

        self._x_pos, self._x_set_button = add_coord('x')
        self._y_pos, self._y_set_button = add_coord('y')
        self._z_pos, self._z_set_button = add_coord('z')

        self._motor_feedback_label = QLabel()
        self._motor_feedback_label.setObjectName("motorFeedbackLabel")
        self._motor_feedback_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        sub_layout.addWidget(self._motor_feedback_label, row, col, 1, 4)
        row += 1

        self._motor_set_feedback_label = QLabel()
        self._motor_set_feedback_label.setObjectName("motorSetFeedbackLabel")
        self._motor_set_feedback_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        sub_layout.addWidget(self._motor_set_feedback_label, row, col, 1, 4)

        layout.addLayout(sub_layout, 1, 0, alignment=Qt.AlignmentFlag.AlignTop)

        self._update_motor_feedback()

        #

        pellet_machine = app_model.behavior.system_machine.pellet

        button_layout = QVBoxLayout()
        button_layout.setSpacing(4)
        #
        # STOP is not a command widget: it stays enabled while a command runs, and goes
        # to the hardware model directly, never through the pellet machine. The STOP
        # window does the same (operator_stop), wherever this panel is.
        self._stop_button = QPushButton("STOP")
        self._stop_button.setObjectName("pelletStopButton")
        self._stop_button.setToolTip(
            "Stop every pellet axis now (ESTOP), and put the laser out (shutters closed, "
            "output to 0 V). Home before continuing; Refresh Hardware reopens the laser.\n"
            "With the board disconnected nothing can be sent, but the app then does not home the "
            "stage until Refresh Hardware.")
        self._stop_button.setStyleSheet("QPushButton { color: white; background-color: #b42318; font-weight: bold; }")
        self._stop_button.clicked.connect(self._on_stop_clicked)
        button_layout.addWidget(self._stop_button)
        #
        def home():
            # After a stop only the operator's home releases the board's latch (stage_home).
            return stage_home(app_model)

        button = QPushButton("Home")
        add_cmd_widget(button)
        button.clicked.connect(lambda: log_hardware_cmd(home))
        button_layout.addWidget(button)
        #
        button = QPushButton("Load")
        add_motion_widget(button)
        button.clicked.connect(
            lambda: log_hardware_cmd(partial(pellet_machine.load_pellet, force=True, reason="manual_button")))
        button_layout.addWidget(button)
        #
        button = QPushButton("Send")
        add_motion_widget(button)
        button.clicked.connect(
            lambda: log_hardware_cmd(partial(app_model.request_pellet_send, force=True))
        )
        button_layout.addWidget(button)
        #
        button = QPushButton("Retract")
        add_motion_widget(button)
        button.clicked.connect(lambda: log_hardware_cmd(partial(pellet_machine.move_retract, force=True)))
        button_layout.addWidget(button)
        #
        button = QPushButton("Release")
        add_motion_widget(button)
        button.clicked.connect(
            lambda: log_hardware_cmd(partial(pellet_machine.release_pellet, force=True)))
        button_layout.addWidget(button)
        #
        button = QPushButton("Cover")
        add_motion_widget(button)
        button.clicked.connect(
            lambda: log_hardware_cmd(partial(pellet_machine.cover_pellet, force=True)))
        button_layout.addWidget(button)
        layout.addLayout(button_layout, 1, 1, alignment=Qt.AlignmentFlag.AlignTop)
        layout.setColumnStretch(0, 0)
        layout.setColumnStretch(1, 0)

        # central layout/widget
        widget = QWidget()
        widget.setLayout(layout)
        # widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Pre)
        self._card_widget.setContentWidget(widget)

        # Footer
        self._basic_footer = QWidget()
        layout = QHBoxLayout()
        layout.setAlignment(Qt.AlignmentFlag.AlignLeft)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Command in progress:"))
        self._command_label = QLabel("None")
        layout.addWidget(self._command_label)
        self._basic_footer.setLayout(layout)
        self._stack_layout = StackedLayout()
        self._stack_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._stack_layout.addWidget(self._basic_footer)
        widget = QWidget()
        widget.setLayout(self._stack_layout)
        self._card_widget.footer.setContent(widget)

        # Final layout
        layout = QVBoxLayout()
        layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self._card_widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.setLayout(layout)
        # self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

        self._refresh_enabled_state()

        self.command_changed.connect(lambda x: self._command_label.setText(x))

        app_model.behavior.algorithm.property_changed += self._on_algo_property_changed
        app_model.property_changed += self._on_app_model_property_changed
        self._hardware_model.property_changed += self._on_hardware_model_property_changed

    @invoke_method
    def set_is_capture_active(self, is_active: bool):
        # Manual commands do not depend on acquisition (_refresh_enabled_state).
        self._refresh_enabled_state()

    @invoke_method
    def set_selected_animal(self, animal: Optional[AnimalSubject]):
        cfg = self._app_model.behavior.algorithm.diamond_triangle_config
        if animal is None:
            xyz = Offset3DTuple(0, 0, 0)
        else:
            xyz = Offset3DTuple(animal.pellet_x, animal.pellet_y, animal.pellet_z)
            if animal.is_pellet_dcs:
                if cfg is not None and cfg.fully_valid:
                    xyz = cfg.diamond_to_motor(xyz)
                else:
                    logger.notice(
                        "Cannot display the animal's Diamond coordinates without "
                        "a valid calibration; displaying UI home"
                    )
                    xyz = Offset3DTuple(0, 0, 0)

        xyz = _motor_to_ui_position(xyz)

        for widget, value in (
            (self._x_pos, xyz.x),
            (self._y_pos, xyz.y),
            (self._z_pos, xyz.z),
        ):
            assert isinstance(widget, (QDoubleSpinBox, QSpinBox))
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)

        self.update()

    def _update_motor_feedback(self):
        # The reported position as it is: clamping it to the 0-35 mm editor range
        # showed a position past travel as 35 (audit B7-08).
        position = self._hardware_model.last_position
        if position is None:
            position = Offset3DTuple(math.nan, math.nan, math.nan)
        set_position = _motor_to_ui_position(
            self._hardware_model.motor_send_coordinates
        )

        if not self._hardware_model.pellet_version:
            status = "DISCONNECTED"
            color = "#6b7280"
        elif self._hardware_model.pellet_status_timeout_engaged:
            status = "STALE"
            color = "#9a6700"
        elif self._hardware_model.pellet_estop is not None:
            status = "STOPPED"
            color = "#b42318"
        elif self._hardware_model.pellet_axes_needing_home:
            status = "NEEDS HOME"
            color = "#9a6700"
        elif all(math.isfinite(value) for value in position):
            status = "LIVE"
            color = "#1a7f37"
        else:
            status = "STALE"
            color = "#9a6700"

        self._motor_feedback_label.setText(_format_motor_feedback(status, position))
        self._motor_feedback_label.setStyleSheet(f"color: {color};")
        self._motor_set_feedback_label.setText(
            _format_motor_feedback("SET", set_position)
        )
        self._motor_set_feedback_label.setStyleSheet("color: #2563a8;")

    def _update_title(self, value: str):
        if value:
            if value.find("emulator") != -1:
                self._card_widget.header.setTitle("Hardware Control: Pellet Board Emulation")
            else:
                self._card_widget.header.setTitle("Hardware Control: Pellet Board")
        else:
            self._card_widget.header.setTitle("Hardware Control")

    def set_commands_enabled(self, enabled: bool = True):
        for widget in self._commands_widgets:
            widget.setEnabled(enabled)

    def _on_stop_clicked(self) -> None:
        operator_stop(self._app_model)

    def _begin_click_hold(self) -> None:
        self._click_held = True
        self._click_hold_timer.start()
        self._refresh_enabled_state()

    def _end_click_hold(self) -> None:
        self._click_hold_timer.stop()
        if self._click_held:
            self._click_held = False
            self._refresh_enabled_state()

    def _refresh_enabled_state(self) -> None:
        connected = bool(self._hardware_model.pellet_version)
        # Manual commands follow the connection in every mode, Idle included: the board
        # stays connected across a System Mode Stop. They wait for pellet_ready: the
        # version and compatibility are known before the connect has written the motion
        # configuration and homed, and nothing may interleave with that. The ESTOP,
        # travel and needs-home gates are the hardware model's and apply whatever the mode.
        # Nor while 3D calibration or DCS moves the stage, or a session arms, stops or
        # aborts: the model refuses them there too (manual_command_state_refusal, B7-04).
        state_refusal = manual_command_state_refusal(self._app_model)
        commands_enabled = (
            connected
            and self._hardware_model.pellet_ready
            and self._hardware_model.pellet_commands_allowed
            and state_refusal is None
            and not self._click_held
        )
        # STOP stays enabled whenever the pellet board is in use: with a command running, with a
        # firmware the commands refuse, and with no connection, also while the app reconnects,
        # when the stage may be about to home by itself. The panel is its parent, so it stays
        # enabled too; every other control is a command widget, set below.
        stop_enabled = connected or self._hardware_model.requires_connection
        self.setEnabled(stop_enabled)
        self._stop_button.setEnabled(stop_enabled)
        self.set_commands_enabled(
            commands_enabled and not self._hardware_model.pending_tokens
        )
        for widget in self._commands_widgets:
            widget.setToolTip(state_refusal or "")
        # The model refuses motion after a STOP and while an axis needs a home; say so on
        # the buttons rather than let a click be refused. Home and STOP stay as set above.
        if self._hardware_model.pellet_estop is not None:
            motion_refusal = "The stage was stopped: Home before moving it again."
        elif self._hardware_model.pellet_axes_needing_home:
            axes = ", ".join(self._hardware_model.pellet_axes_needing_home)
            motion_refusal = f"Axis {axes} needs a home: Home before moving the stage."
        else:
            motion_refusal = None
        if motion_refusal is not None:
            for widget in self._motion_widgets:
                widget.setEnabled(False)
                widget.setToolTip(motion_refusal)

    @invoke_method
    def _on_app_model_property_changed(self, name, value, _):
        app_model = self._app_model
        if name in (app_model.Props.STATUS, app_model.Props.SESSION_RECORDING_STATUS):
            self._refresh_enabled_state()

    @invoke_method
    def _on_hardware_model_property_changed(self, property_name: str, value, _):
        if property_name == HardwareModel.PELLET_VERSION_PROPERTY:
            self._update_title(value)
            if value:
                self._pellet_version.setText(value.replace("emulator", "").strip())
            else:
                self._pellet_version.setText("(unknown version)")
                self.command_changed.emit("None")
            self._refresh_enabled_state()
            self._update_motor_feedback()

        elif property_name in {
            HardwareModel.FIRMWARE_COMPATIBILITY_PROPERTY,
            HardwareModel.PELLET_READY_PROPERTY,
            HardwareModel.CAN_ENABLED,
            HardwareModel.PELLET_CONTROLLER_ENABLED,
        }:
            self._refresh_enabled_state()

        elif property_name in {
            HardwareModel.POS_XYZ,
            HardwareModel.SEND_X,
            HardwareModel.SEND_Y,
            HardwareModel.SEND_Z,
            HardwareModel.DEVICE_PELLET_STATUS_TIMEOUT_ENGAGED,
        }:
            self._update_motor_feedback()

        elif property_name in {
            HardwareModel.PELLET_ESTOP_PROPERTY,
            HardwareModel.PELLET_NEEDS_HOME_PROPERTY,
        }:
            self._update_motor_feedback()
            self._refresh_enabled_state()

        elif property_name == HardwareModel.PENDING_COMMAND_PROPERTY:
            if value is not None:
                self.command_changed.emit(value)
            else:
                self.command_changed.emit("None")
            # The command a click asked for showed up: pending_tokens holds the commands
            # from here.
            self._click_hold_timer.stop()
            self._click_held = False
            self._refresh_enabled_state()

    @invoke_method
    def _on_algo_property_changed(self, name, value, _):
        if name == BehaviorAlgoProps.DIAMOND_TRIANGLE_CONFIG:
            # force execute set-selected-animal
            self.set_selected_animal(self._app_model.selected_animal)
