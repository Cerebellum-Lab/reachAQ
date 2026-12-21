import math

from PySide6.QtCore import Qt
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QLabel, QWidget, QVBoxLayout,
                               QHBoxLayout, QStackedLayout, QGridLayout, QPushButton, QSizePolicy)

from reachaq.inference.analysis import IntersessionResponse
from reachaq.inference import InferenceStatus
from reachaq.behavior.behavior_algorithm import BehaviorAlgoProps
from reachaq.behavior.pellet_shift import ShiftXYZHandler
from reachaq.pyside import CardWidget, QSwitch
from reachaq.pyside.StackedContent import StackedLayout
from reachaq.pyside.content_widget import ContentWidget, invoke_method
from reachaq.pyside.xyz_label import XYZQLabel

from reachaq.app.model.app_model import AppModel
from reachaq.app.model.app_model_status import SessionRecordingStatus
from reachaq.app.model.inference_model import InferenceModel
from reachaq.app.model.behavior_model import BehaviorModel
from reachaq.app.view.calibration_dialog import confirm_camera_setup


def inference_status_display(value) -> str:
    if value == InferenceStatus.intersession:
        return "Post-session analysis"
    return str(value)


class BehaviorContent(ContentWidget):

    status_changed = Signal(str, name="status_changed")

    def __init__(self,
                 app_model: AppModel,
                 behavior_model: BehaviorModel,
                 inference_model: InferenceModel):
        super().__init__()

        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Minimum)

        system_machine = behavior_model.system_machine
        algo = system_machine.algorithm

        self._app_model = app_model
        self._behavior_model = behavior_model
        self._inference_model = inference_model
        self._analysis = behavior_model.analysis

        header_right_layout = QHBoxLayout()
        header_right_layout.setContentsMargins(0, 0, 0, 0)
        header_right_layout.setSpacing(8)
        self._recording_status_label = QLabel("")
        self._recording_status_label.setStyleSheet("font-weight: 600;")
        header_right_layout.addWidget(self._recording_status_label)
        self._inference_status = QLabel("")
        header_right_layout.addWidget(self._inference_status)
        self._validation_status = QLabel("")
        header_right_layout.addWidget(self._validation_status)
        card = self._card_widget = CardWidget(title="Behavior", header_right_layout=header_right_layout)

        controls_layout = QHBoxLayout()
        controls_layout.setContentsMargins(4, 4, 4, 0)
        controls_layout.setSpacing(6)
        self._record_button = QPushButton("Record")
        self._record_button.clicked.connect(self._start_recording)
        controls_layout.addWidget(self._record_button)
        self._stop_button = QPushButton("Stop")
        self._stop_button.clicked.connect(self._app_model.stop_recording)
        controls_layout.addWidget(self._stop_button)
        self._abort_button = QPushButton("Abort")
        self._abort_button.clicked.connect(self._app_model.abort_recording)
        controls_layout.addWidget(self._abort_button)
        self._validate_fast_button = QPushButton("Validate Fast")
        self._validate_fast_button.clicked.connect(
            lambda: self._app_model.validate_last_session("fast")
        )
        controls_layout.addWidget(self._validate_fast_button)
        self._validate_full_button = QPushButton("Validate Full")
        self._validate_full_button.clicked.connect(
            lambda: self._app_model.validate_last_session("full")
        )
        controls_layout.addWidget(self._validate_full_button)
        self._cancel_validation_button = QPushButton("Cancel Validation")
        self._cancel_validation_button.clicked.connect(
            self._app_model.cancel_session_validation
        )
        controls_layout.addWidget(self._cancel_validation_button)
        controls_layout.addStretch(1)

        counts_layout = QGridLayout()
        counts_layout.setContentsMargins(4, 2, 4, 4)
        counts_layout.setHorizontalSpacing(6)
        for column, (title, attr, initial) in enumerate((
            ("Reaches", "_pellet_reaches_label", algo.pellet_reaches),
            ("Presented", "_pellets_presented_label", algo.pellets_presented),
            ("Success", "_successful_reaches_label", algo.successful_reaches),
            ("Consumed", "_pellets_consumed_label", algo.pellets_consumed),
        )):
            widget = QWidget()
            widget_layout = QHBoxLayout(widget)
            widget_layout.setContentsMargins(6, 2, 6, 2)
            widget_layout.setSpacing(5)
            title_label = QLabel(f"{title}:")
            title_label.setStyleSheet("font-weight: 600;")
            widget_layout.addWidget(title_label)
            value_label = QLabel(str(initial))
            value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            value_label.setMinimumWidth(24)
            widget_layout.addWidget(value_label)
            widget.setStyleSheet("background: #f5f6f8; border-radius: 3px;")
            counts_layout.addWidget(widget, 0, column)
            setattr(self, attr, value_label)

        hbox_main_layout = QHBoxLayout()
        hbox_main_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        hbox_main_layout.setContentsMargins(4, 4, 4, 4)
        hbox_main_layout.setSpacing(16)

        left_main_layout = QVBoxLayout()
        left_main_layout.setContentsMargins(0, 0, 0, 0)
        left_main_layout.setSpacing(0)

        left_layout = self._left_layout = QGridLayout()
        left_main_layout.addLayout(left_layout)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setHorizontalSpacing(8)
        left_layout.setVerticalSpacing(4)
        left_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

        right_layout = self._right_layout = QGridLayout()
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setHorizontalSpacing(8)
        right_layout.setVerticalSpacing(4)
        right_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

        left_cur_row = 0
        left_layout.addWidget(QLabel("Live trial analysis:"), left_cur_row, 0)
        toggle = self._intersession_toggle = QSwitch()
        toggle.stateChanged.connect(self._intersession_toggle_state_changed)
        toggle.setToolTip(
            "Analyze each completed pellet delivery from already-produced live "
            "tracking. No video replay or second inference pass is performed.")
        left_layout.addWidget(toggle, left_cur_row, 1, alignment=Qt.AlignmentFlag.AlignLeft)

        right_cur_row = 0
        label = QLabel("<b>Pellet Shift XYZ</b>")
        label.setContentsMargins(0, 0, 0, 4)
        right_layout.addWidget(label, right_cur_row, 0)
        label = QLabel("<b>mm</b>")
        label.setContentsMargins(0, 0, 0, 4)
        right_layout.addWidget(label, right_cur_row, 1)
        right_cur_row += 1

        right_layout.addWidget(QLabel("Previous trial:"), right_cur_row, 0)
        label = self._prev_pellet_shift_label = XYZQLabel(n_digits=2)
        right_layout.addWidget(label, right_cur_row, 1)
        right_cur_row += 1

        right_layout.addWidget(QLabel("Prev. processed:"), right_cur_row, 0)
        label = self._prev_processed_pellet_shift_label = XYZQLabel()
        right_layout.addWidget(label, right_cur_row, 1)

        for r_idx in range(right_layout.rowCount()):
            i = right_layout.itemAtPosition(r_idx, 1)
            if i:
                w = i.widget()
                if isinstance(w, (QLabel, )):
                    w.setAlignment(Qt.AlignmentFlag.AlignRight)

        #

        hbox_main_layout.addLayout(left_main_layout)
        hbox_main_layout.addLayout(right_layout)

        #

        content = QWidget()
        content.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        content.setContentsMargins(4, 4, 4, 4)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(2)
        content_layout.addLayout(controls_layout)
        content_layout.addLayout(counts_layout)
        content_layout.addLayout(hbox_main_layout)

        card.setContentWidget(content)

        # Footer
        self._basic_footer = QWidget()
        self._basic_footer.setContentsMargins(0, 0, 0, 0)
        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.setAlignment(Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(QLabel("Inference model:"))
        self._model_location_label = QLabel("")
        layout.addWidget(self._model_location_label)

        self._basic_footer.setLayout(layout)

        self._stack_layout = StackedLayout()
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

        self._inference_status.setText(
            f"Inference: {inference_status_display(inference_model.status)}"
        )
        # Signals blocked: showing the stored value is not an operator change.
        self._intersession_toggle.blockSignals(True)
        self._intersession_toggle.setChecked(
            behavior_model.algorithm.active_config.session_control.intertrial_analysis_enabled
        )
        self._intersession_toggle.blockSignals(False)

        self._inference_model_property_changed("model_location", inference_model.model_location, None)
        #

        inference_model.property_changed += self._inference_model_property_changed
        system_machine.shift_xyz_handler.property_changed += self._shift_xyz_property_changed

        algo.property_changed += self._algorithm_property_changed
        app_model.property_changed += self._app_model_property_changed
        self.status_changed.connect(self._inference_status.setText)
        self.set_is_editable(False)
        self._update_recording_controls(app_model.session_recording_status)
        self._update_validation_status(app_model.session_validation_state)

    def set_is_editable(self, is_editable: bool):
        self._stack_layout.setCurrentIndex(1 if is_editable else 0)

    def set_is_capture_active(self, is_active: bool):
        self._update_recording_controls(self._app_model.session_recording_status)

    def _start_recording(self):
        # Asked before the start: cameras that differ from the active calibration's, or that
        # the reference-image check finds moved, need the operator's "Record anyway";
        # calibrated cameras only turned off are a passive note. The check registers the frames
        # the camera views show now (frame_source, set by MainContent): the GUI is the only
        # holder of a current frame. A camera without one is "can't tell".
        frame_source = getattr(self, "frame_source", None)
        frames = frame_source() if frame_source is not None else {}
        proceed, setup_note = confirm_camera_setup(self, self._app_model, frames)
        if not proceed:
            return
        if not self._app_model.start_recording():
            return
        # Warnings do not hold Record back, so they are said as it starts.
        notices = [text for text in (self._app_model.protocol_check_notice, setup_note) if text]
        window = self.window()
        if notices and hasattr(window, "statusBar"):
            window.statusBar().showMessage(" | ".join(notices), 15000)

    def _update_recording_controls(self, status: SessionRecordingStatus):
        self._recording_status_label.setText(status.value.capitalize())
        acquisition_ready = self._app_model.acquisition_started
        blockers = self._app_model.recording_blockers
        self._record_button.setEnabled(
            acquisition_ready
            and status == SessionRecordingStatus.READY
            and not blockers
        )
        self._record_button.setToolTip(
            ""
            if not blockers
            else "Record unavailable:\n" + "\n".join(blockers)
        )
        # The model changes it only while READY; elsewhere a click would be refused.
        self._intersession_toggle.setEnabled(status == SessionRecordingStatus.READY)
        self._stop_button.setEnabled(status == SessionRecordingStatus.RECORDING)
        self._abort_button.setEnabled(status in {
            SessionRecordingStatus.ARMING,
            SessionRecordingStatus.RECORDING,
            SessionRecordingStatus.STOPPING,
            SessionRecordingStatus.ANALYZING,
        })
        validation = self._app_model.session_validation_state
        validation_active = validation["status"] in {"pending", "running"}
        can_validate = (
            status is SessionRecordingStatus.READY
            and not validation_active
            and self._app_model.last_stopped_session_path is not None
        )
        self._validate_fast_button.setEnabled(can_validate)
        self._validate_full_button.setEnabled(can_validate)
        self._cancel_validation_button.setEnabled(validation_active)
        self._cancel_validation_button.setText(
            f"Cancel {validation['profile'].capitalize()}"
            if validation_active else "Cancel Validation"
        )

    @invoke_method
    def _app_model_property_changed(self, name, value, _):
        if name == self._app_model.Props.SESSION_RECORDING_STATUS:
            self._update_recording_controls(value)
        elif name == self._app_model.Props.TRIAL_PROTOCOL_STATE:
            self._intersession_toggle.setChecked(
                bool((value.get("analysis") or {}).get("enabled"))
            )
        elif name == self._app_model.Props.SESSION_VALIDATION_STATE:
            self._update_validation_status(value)
            self._update_recording_controls(
                self._app_model.session_recording_status
            )
        elif name in {
            self._app_model.Props.STATUS,
            self._app_model.Props.ACQUISITION_RUNNING,
            self._app_model.Props.RECORDING_BLOCKERS,
            self._app_model.Props.SUBSYSTEM_STATUSES,
        }:
            self._update_recording_controls(self._app_model.session_recording_status)

    def _update_validation_status(self, state):
        status = state.get("status", "idle")
        profile = state.get("profile", "")
        if status == "idle":
            text = "Validation: —"
        else:
            text = f"Validation {profile or 'session'}: {status}"
        self._validation_status.setText(text)
        self._validation_status.setToolTip(
            "\n".join(filter(None, (
                state.get("session_path", ""),
                state.get("report_path", ""),
                state.get("error", ""),
            )))
        )

    def _intersession_toggle_state_changed(self, x: int):
        try:
            self._app_model.set_intertrial_analysis_enabled(x != 0)
        except RuntimeError as err:
            # Refused (not READY): the switch goes back to what the model holds.
            control = self._behavior_model.algorithm.active_config.session_control
            self._intersession_toggle.blockSignals(True)
            self._intersession_toggle.setChecked(control.intertrial_analysis_enabled)
            self._intersession_toggle.blockSignals(False)
            window = self.window()
            if hasattr(window, "statusBar"):
                window.statusBar().showMessage(str(err), 10000)

    @invoke_method
    def _algorithm_property_changed(self, name, value, _):
        props = BehaviorAlgoProps
        if name == props.SESSION_PELLETS_CONSUMED:
            self._pellets_consumed_label.setText(str(value))

        elif name == props.SESSION_PELLETS_PRESENTED:
            self._pellets_presented_label.setText(str(value))

        elif name == props.SESSION_REACHES:
            self._pellet_reaches_label.setText(str(value))

        elif name == props.SESSION_SUCCESSFUL_REACHES:
            self._successful_reaches_label.setText(str(value))

    @invoke_method
    def _inference_model_property_changed(self, name, value, _):
        props = self._inference_model
        if name == props.IS_ENABLED:
            self._intersession_toggle.setEnabled(value)
        elif name == props.STATUS:
            self.status_changed.emit(
                f"Inference: {inference_status_display(value)}"
            )
        elif name == props.MODEL_LOCATION:
            if value is not None and len(value) > 0:
                self._model_location_label.setText(value)
            else:
                self._model_location_label.setText("Inference model not specified")

    @invoke_method
    def _shift_xyz_property_changed(self, name, value, _):
        if name == ShiftXYZHandler.LAST_SHIFT_XYZ:
            self._prev_pellet_shift_label.update_coordinate(value)
        elif name == ShiftXYZHandler.LAST_PROCESSED_SHIFT_XYZ:
            self._prev_processed_pellet_shift_label.update_coordinate(value)
