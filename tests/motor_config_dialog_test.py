import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from reachaq.device import Motor  # noqa: E402
from reachaq.pyside import MotorConfigDialog  # noqa: E402


def test_motor_configuration_only_exposes_pellet_board_motors():
    app = QApplication.instance() or QApplication([])
    dialog = MotorConfigDialog()

    assert set(dialog.motor_mapping.values()) == {
        Motor.PELLET_X_MOTOR,
        Motor.PELLET_Y_MOTOR,
        Motor.PELLET_Z_MOTOR,
        Motor.PELLET_LOAD_SERVO,
        Motor.PELLET_COVER_SERVO,
    }
    assert dialog.motor_combo.count() == 5

    dialog.close()
    app.processEvents()


# Audit B12-01: Save must start from the motor's read-back configuration, change only the
# fields the form edits, wait for the selected motor's read-back, and refuse invalid values.

import copy  # noqa: E402

import pytest  # noqa: E402

from reachaq.device import ServoConfig, StepperConfig  # noqa: E402


def _stepper(motor=Motor.PELLET_X_MOTOR, **overrides):
    config = StepperConfig.from_dict({"min_pos": 0.0, "max_pos": 35.0, "max_vel": 61.0,
                                      "max_acc": 244.0, "home_vel": 60.0, "uuid_ack_timeout": 4.0})
    config.motor = motor
    for name, value in overrides.items():
        setattr(config, name, value)
    return config


def _servo(motor=Motor.PELLET_LOAD_SERVO, **overrides):
    config = ServoConfig.from_dict({"min_pos": 10.0, "max_pos": 110.0, "min_pwm": 900.0,
                                    "max_pwm": 2100.0, "max_vel": 200.0, "max_acc": 100.0,
                                    "detach": True, "uuid_ack_timeout": 2.5})
    config.motor = motor
    for name, value in overrides.items():
        setattr(config, name, value)
    return config


@pytest.fixture
def dialog():
    app = QApplication.instance() or QApplication([])
    dialog = MotorConfigDialog()
    requested = []
    dialog.motor_selected.connect(requested.append)
    dialog.requested = requested
    accepted = []
    dialog.accepted.connect(lambda: accepted.append(dialog.config))
    dialog.accepted_configs = accepted
    dialog.show()
    app.processEvents()
    yield dialog
    dialog.close()
    app.processEvents()


def _read_back(dialog, config):
    if isinstance(config, ServoConfig):
        dialog.update_servo_config(config)
    else:
        dialog.update_stepper_config(config)
    QApplication.processEvents()


def _select(dialog, name):
    dialog.motor_combo.setCurrentIndex(dialog.motor_combo.findText(name))
    QApplication.processEvents()


def test_save_keeps_the_travel_limits_and_ack_timeout_of_the_read_back(dialog):
    read_back = _stepper()
    _read_back(dialog, read_back)

    dialog.max_velocity_spin.setValue(40.0)
    dialog.save_button.click()

    assert len(dialog.accepted_configs) == 1
    saved = dialog.accepted_configs[0]
    assert saved.motor == Motor.PELLET_X_MOTOR
    assert saved.maximum_velocity == 40.0
    assert saved.minimum_position == 0.0
    assert saved.maximum_position == 35.0
    assert saved.uuid_ack_timeout == 4.0
    assert saved.maximum_acceleration == read_back.maximum_acceleration
    assert saved.microsteps == read_back.microsteps
    assert saved.steps_per_revolution == read_back.steps_per_revolution
    # The read-back object belongs to the device layer and is not changed in place.
    assert saved is not read_back
    assert read_back.maximum_velocity == 61.0


def test_unedited_fields_keep_values_the_form_cannot_show_exactly(dialog):
    # A homing velocity above the spin box's range and an unrounded velocity are kept as read.
    read_back = _stepper(homing_velocity=100.0, maximum_velocity=61.000123456)
    _read_back(dialog, read_back)

    dialog.save_button.click()

    saved = dialog.accepted_configs[0]
    assert saved.homing_velocity == 100.0
    assert saved.maximum_velocity == 61.000123456


def test_save_is_disabled_until_the_selected_motor_is_read_back(dialog):
    assert dialog.requested[-1] == Motor.PELLET_X_MOTOR
    assert not dialog.save_button.isEnabled()

    dialog._on_save()
    assert dialog.accepted_configs == []
    assert dialog.config is None

    _read_back(dialog, _stepper())
    assert dialog.save_button.isEnabled()


def test_switching_motor_waits_for_that_motors_read_back(dialog):
    _read_back(dialog, _stepper(flip_limit_orientation=True))
    _select(dialog, "Z")

    assert dialog.requested[-1] == Motor.PELLET_Z_MOTOR
    assert not dialog.save_button.isEnabled()
    dialog._on_save()
    assert dialog.accepted_configs == []

    z_read_back = _stepper(Motor.PELLET_Z_MOTOR, maximum_position=30.0, homing_velocity=20.0)
    _read_back(dialog, z_read_back)
    assert dialog.save_button.isEnabled()
    dialog.save_button.click()

    saved = dialog.accepted_configs[0]
    assert saved.motor == Motor.PELLET_Z_MOTOR
    assert saved.maximum_position == 30.0
    assert saved.homing_velocity == 20.0
    assert saved.flip_limit_orientation is False


def test_a_late_read_back_for_another_motor_does_not_take_over_the_form(dialog):
    _select(dialog, "Z")
    _read_back(dialog, _stepper(Motor.PELLET_X_MOTOR, maximum_velocity=12.0))

    assert dialog.motor_combo.currentText() == "Z"
    assert not dialog.save_button.isEnabled()


def test_an_unlisted_microstep_value_is_shown_and_kept(dialog):
    _read_back(dialog, _stepper(microsteps=128))

    assert dialog.micro_steps_combo.currentText() == "128"
    dialog.save_button.click()

    assert dialog.accepted_configs[0].microsteps == 128


@pytest.mark.parametrize("field, value", [
    ("maximum_velocity", 0.0),
    ("maximum_acceleration", 0.0),
    ("homing_velocity", 0.0),
    ("steps_per_revolution", 0),
    ("microsteps", 0),
])
def test_save_refuses_an_invalid_stepper_value(dialog, field, value):
    _read_back(dialog, _stepper(**{field: value}))

    dialog._on_save()

    assert dialog.accepted_configs == []
    assert dialog.config is None
    assert dialog.status_label.text()


def test_save_refuses_a_velocity_set_to_zero_in_the_form(dialog):
    _read_back(dialog, _stepper())
    dialog.max_velocity_spin.setValue(0.0)

    dialog.save_button.click()

    assert dialog.accepted_configs == []
    assert "velocity" in dialog.status_label.text().lower()


def test_servo_save_keeps_unedited_fields(dialog):
    _select(dialog, "Load Arm")
    read_back = _servo()
    _read_back(dialog, read_back)

    dialog.max_position_spin.setValue(100.0)
    dialog.save_button.click()

    saved = dialog.accepted_configs[0]
    assert saved.motor == Motor.PELLET_LOAD_SERVO
    assert saved.maximum_position == 100.0
    assert saved.minimum_position == 10.0
    assert saved.minimum_pwm_duration == 900.0
    assert saved.maximum_pwm_duration == 2100.0
    assert saved.detach is True
    assert saved.uuid_ack_timeout == 2.5
    assert read_back.maximum_position == 110.0


def test_servo_save_refuses_min_position_above_max(dialog):
    _select(dialog, "Barrier")
    _read_back(dialog, _servo(Motor.PELLET_COVER_SERVO))
    dialog.min_position_spin.setValue(115.0)
    dialog.max_position_spin.setValue(20.0)

    dialog.save_button.click()

    assert dialog.accepted_configs == []
    assert dialog.status_label.text()
