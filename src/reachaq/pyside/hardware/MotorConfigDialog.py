import copy
import logging
import math
from typing import Optional, Union

from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
                               QComboBox, QDoubleSpinBox, QCheckBox, QLabel,
                               QPushButton, QGroupBox, QSpinBox)
from PySide6.QtCore import Qt, QMetaObject, Signal, Q_ARG

from reachaq.device import Motor, StepperConfig, ServoConfig
from reachaq.pyside import QSwitch

logger = logging.getLogger(__name__)


def invalid_config_reason(config: Union[StepperConfig, ServoConfig]) -> Optional[str]:
    """Why a motor configuration must not be written to the board, or None when it may."""
    def positive(value) -> bool:
        return (not isinstance(value, bool) and isinstance(value, (int, float))
                and math.isfinite(value) and value > 0)

    if not positive(config.maximum_velocity):
        return f"Maximum velocity must be above 0 (is {config.maximum_velocity})."
    if not positive(config.maximum_acceleration):
        return f"Maximum acceleration must be above 0 (is {config.maximum_acceleration})."
    if isinstance(config, StepperConfig):
        if not positive(config.homing_velocity):
            return f"Homing velocity must be above 0 (is {config.homing_velocity})."
        if not positive(config.microsteps) or int(config.microsteps) != config.microsteps:
            return f"Micro steps must be a whole number above 0 (is {config.microsteps})."
        if not positive(config.steps_per_revolution):
            return f"Steps/revolution must be above 0 (is {config.steps_per_revolution})."
    else:
        if not config.minimum_position < config.maximum_position:
            return (f"Minimum position ({config.minimum_position}) must be below the maximum "
                    f"position ({config.maximum_position}).")
        # A reversed servo has min_pwm above max_pwm, so only equal durations are refused.
        if not (positive(config.minimum_pwm_duration) and positive(config.maximum_pwm_duration)):
            return "PWM durations must be above 0."
        if config.minimum_pwm_duration == config.maximum_pwm_duration:
            return "Minimum and maximum PWM durations must differ."
    return None


class MotorConfigDialog(QDialog):
    """Dialog for configuring motor parameters."""

    motor_selected = Signal(Motor, name="motor_selected")
    update_stepper_signal = Signal(object, name="update_stepper")
    update_servo_signal = Signal(object, name="update_servo")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Motor Configuration")
        self.resize(400, 500)

        # Motor types
        self.motor_mapping = {
            "X": Motor.PELLET_X_MOTOR,
            "Y": Motor.PELLET_Y_MOTOR,
            "Z": Motor.PELLET_Z_MOTOR,
            "Load Arm": Motor.PELLET_LOAD_SERVO,
            "Barrier": Motor.PELLET_COVER_SERVO,
        }

        self.stepper_motors = [name for name, motor_id in self.motor_mapping.items()
                               if motor_id in (
                                   Motor.PELLET_X_MOTOR, Motor.PELLET_Y_MOTOR,
                                   Motor.PELLET_Z_MOTOR)]
        self.servo_motors = [name for name, motor_id in self.motor_mapping.items()
                             if motor_id in (
                                 Motor.PELLET_LOAD_SERVO,
                                 Motor.PELLET_COVER_SERVO,
                             )]

        self.all_motors = self.stepper_motors + self.servo_motors

        self.config = None
        # The selected motor's configuration as read back (a copy), and the form values it was
        # shown as. Save starts from the copy and applies only the fields edited since.
        self._loaded: Optional[Union[StepperConfig, ServoConfig]] = None
        self._shown: Optional[dict] = None

        self.update_stepper_signal.connect(self._update_stepper_ui)
        self.update_servo_signal.connect(self._update_servo_ui)

        self._init_ui()
        self._init_connections()

    def _init_ui(self):
        """Initialize the UI components."""
        # Create the main layout with self as parent
        main_layout = QVBoxLayout(self)  # This sets the layout to self directly

        # Motor selection
        form_layout = QFormLayout()  # No parent in constructor
        self.motor_combo = QComboBox(self)
        self.motor_combo.addItems(self.all_motors)
        form_layout.addRow("Motor:", self.motor_combo)
        main_layout.addLayout(form_layout)

        # Common fields group
        self.common_group = QGroupBox("Common Parameters", self)
        common_layout = QFormLayout()  # Create layout without parent

        self.max_velocity_spin = QDoubleSpinBox(self)
        self.max_velocity_spin.setRange(0, 10000)
        self.max_velocity_spin.setSuffix(" units/s")
        common_layout.addRow("Maximum Velocity:", self.max_velocity_spin)

        self.max_accel_spin = QDoubleSpinBox(self)
        self.max_accel_spin.setRange(0, 10000)
        self.max_accel_spin.setSuffix(" units/s²")
        common_layout.addRow("Maximum Acceleration:", self.max_accel_spin)

        self.common_group.setLayout(common_layout)  # Set layout to group box
        main_layout.addWidget(self.common_group)

        # Stepper-specific fields group
        self.stepper_group = QGroupBox("Stepper Parameters", self)
        stepper_layout = QFormLayout()  # Create layout without parent

        self.homing_velocity_spin = QDoubleSpinBox(self)
        self.homing_velocity_spin.setRange(0, 80)
        self.homing_velocity_spin.setSuffix(" mm/s")
        stepper_layout.addRow("Homing Velocity:", self.homing_velocity_spin)

        self.flip_orientation_check = QCheckBox(self)
        stepper_layout.addRow("Flip Motor Orientation:", self.flip_orientation_check)

        self.micro_steps_combo = QComboBox(self)
        micro_steps_options = [2, 4, 8, 16, 32, 64]
        self.micro_steps_combo.addItems([str(x) for x in micro_steps_options])
        stepper_layout.addRow("Micro Steps:", self.micro_steps_combo)

        self.steps_per_rev_spin = QSpinBox(self)
        self.steps_per_rev_spin.setRange(1, 10000)
        stepper_layout.addRow("Steps/Revolution:", self.steps_per_rev_spin)

        self.stepper_group.setLayout(stepper_layout)  # Set layout to group box
        main_layout.addWidget(self.stepper_group)

        # Servo-specific fields group
        self.servo_group = QGroupBox("Servo Parameters", self)
        servo_layout = QFormLayout()  # Create layout without parent

        self.min_position_spin = QDoubleSpinBox(self)
        self.min_position_spin.setRange(0, 120)
        self.min_position_spin.setSuffix("°")
        servo_layout.addRow("Minimum Position:", self.min_position_spin)

        self.max_position_spin = QDoubleSpinBox(self)
        self.max_position_spin.setRange(0, 120)
        self.max_position_spin.setSuffix("°")
        servo_layout.addRow("Maximum Position:", self.max_position_spin)

        self.min_pwm_spin = QDoubleSpinBox(self)
        self.min_pwm_spin.setRange(0, 10000)
        self.min_pwm_spin.setSuffix(" usec")
        servo_layout.addRow("Minimum PWM duration:", self.min_pwm_spin)

        self.max_pwm_spin = QDoubleSpinBox(self)
        self.max_pwm_spin.setRange(0, 10000)
        self.max_pwm_spin.setSuffix(" usec")
        servo_layout.addRow("Maximum PWM duration:", self.max_pwm_spin)

        self.servo_detach_toggle = QSwitch()
        servo_layout.addRow("detach:", self.servo_detach_toggle)

        self.servo_group.setLayout(servo_layout)  # Set layout to group box
        main_layout.addWidget(self.servo_group)

        self.status_label = QLabel(self)
        self.status_label.setWordWrap(True)
        main_layout.addWidget(self.status_label)

        # Buttons
        button_layout = QHBoxLayout()  # No parent
        self.cancel_button = QPushButton("Cancel", self)
        self.save_button = QPushButton("Save", self)
        self.save_button.setDefault(True)
        # Enabled once the selected motor's settings have been read back.
        self.save_button.setEnabled(False)

        button_layout.addStretch()
        button_layout.addWidget(self.cancel_button)
        button_layout.addWidget(self.save_button)

        main_layout.addStretch()
        main_layout.addLayout(button_layout)

    def _init_connections(self):
        """Initialize signal-slot connections."""
        self.motor_combo.currentIndexChanged.connect(self._query_config)
        self.save_button.clicked.connect(self._on_save)
        self.cancel_button.clicked.connect(self.reject)

    def _adjust_view(self):
        """Show/hide appropriate fields based on motor selection"""
        motor_name = self.motor_combo.currentText()

        if motor_name in self.stepper_motors:
            self.stepper_group.setVisible(True)
            self.servo_group.setVisible(False)
            self.max_velocity_spin.setSuffix(" mm/s")
            self.max_accel_spin.setSuffix(" mm/s²")

        elif motor_name in self.servo_motors:
            self.stepper_group.setVisible(False)
            self.servo_group.setVisible(True)
            self.max_velocity_spin.setSuffix(" deg/s")
            self.max_accel_spin.setSuffix(" deg/s²")

    def _selected_motor(self) -> Motor:
        return self.motor_mapping[self.motor_combo.currentText()]

    def _query_config(self):
        motor_name = self.motor_combo.currentText()
        motor = self.motor_mapping[motor_name]

        # The form still shows the previous motor's values: Save waits for this motor's read-back.
        self._loaded = None
        self._shown = None
        self.save_button.setEnabled(False)
        self.status_label.setText(f"Reading the {motor_name} settings from the board...")

        self._adjust_view()
        self.motor_selected.emit(motor)

    def showEvent(self, event):
        super().showEvent(event)
        self._query_config()

    def _form_values(self) -> dict:
        """The values the form shows for the selected motor, by config attribute."""
        values = {
            "maximum_velocity": self.max_velocity_spin.value(),
            "maximum_acceleration": self.max_accel_spin.value(),
        }
        if self.motor_combo.currentText() in self.stepper_motors:
            values.update(
                homing_velocity=self.homing_velocity_spin.value(),
                flip_limit_orientation=self.flip_orientation_check.isChecked(),
                microsteps=int(self.micro_steps_combo.currentText()),
                steps_per_revolution=self.steps_per_rev_spin.value(),
            )
        else:
            values.update(
                minimum_position=self.min_position_spin.value(),
                maximum_position=self.max_position_spin.value(),
                minimum_pwm_duration=self.min_pwm_spin.value(),
                maximum_pwm_duration=self.max_pwm_spin.value(),
                detach=self.servo_detach_toggle.isChecked(),
            )
        return values

    def _on_save(self):
        """Handle save button click."""
        motor = self._selected_motor()
        if self._loaded is None or self._loaded.motor != motor or self._shown is None:
            self.status_label.setText(
                f"The {self.motor_combo.currentText()} settings have not been read back yet; "
                "nothing was saved.")
            return

        # Start from the read-back configuration (travel limits, ack timeout and values the form
        # cannot show exactly are kept) and apply only the fields edited since it was shown.
        config = copy.deepcopy(self._loaded)
        for name, value in self._form_values().items():
            if value != self._shown[name]:
                setattr(config, name, value)
        config.motor = motor

        reason = invalid_config_reason(config)
        if reason is not None:
            self.status_label.setText(f"Not saved: {reason}")
            return

        self.config = config
        self.accept()

    def _loaded_for_selected(self, config) -> bool:
        """Whether a read-back is for the selected motor; a late one for another is ignored."""
        if config.motor != self._selected_motor():
            logger.info("Ignoring the %s configuration read back while %s is selected",
                        config.motor, self.motor_combo.currentText())
            return False
        return True

    def _finish_load(self, config):
        self._loaded = copy.deepcopy(config)
        self._shown = self._form_values()
        self.save_button.setEnabled(True)
        self.status_label.setText("")

    def update_servo_config(self, servo_config: ServoConfig):
        """
        Update the UI with values from a ServoConfig structure.
        This method is designed to be called from a non-Qt thread.
        
        Args:
            servo_config
        """
        self.update_servo_signal.emit(servo_config)

    def _update_servo_ui(self, servo_config: ServoConfig):
        """
        Update UI with servo config values.
        """
        if not self._loaded_for_selected(servo_config):
            return

        self.max_velocity_spin.setValue(servo_config.maximum_velocity)
        self.max_accel_spin.setValue(servo_config.maximum_acceleration)

        self.min_position_spin.setValue(servo_config.minimum_position)
        self.max_position_spin.setValue(servo_config.maximum_position)
        self.min_pwm_spin.setValue(servo_config.minimum_pwm_duration)
        self.max_pwm_spin.setValue(servo_config.maximum_pwm_duration)
        self.servo_detach_toggle.setChecked(servo_config.detach)
        self._finish_load(servo_config)

    def update_stepper_config(self, stepper_config: StepperConfig):
        """
        Update the UI with values from a StepperConfig structure.
        This method is designed to be called from a non-Qt thread.
        
        Args:
            stepper_config
        """
        self.update_stepper_signal.emit(stepper_config)

    def _update_stepper_ui(self, stepper_config: StepperConfig):
        """
        Update UI with stepper config values.
        """
        if not self._loaded_for_selected(stepper_config):
            return

        self.max_velocity_spin.setValue(stepper_config.maximum_velocity)
        self.max_accel_spin.setValue(stepper_config.maximum_acceleration)

        self.homing_velocity_spin.setValue(stepper_config.homing_velocity)
        self.flip_orientation_check.setChecked(stepper_config.flip_limit_orientation)
        microsteps = str(stepper_config.microsteps)
        index = self.micro_steps_combo.findText(microsteps)
        if index < 0:
            # A value the list does not offer (e.g. 128) is shown, so it can be kept.
            self.micro_steps_combo.addItem(microsteps)
            index = self.micro_steps_combo.findText(microsteps)
        self.micro_steps_combo.setCurrentIndex(index)
        self.steps_per_rev_spin.setValue(stepper_config.steps_per_revolution)
        self._finish_load(stepper_config)
