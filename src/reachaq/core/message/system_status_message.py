from enum import IntEnum
from typing import Protocol


class SystemStatusMessageKind(IntEnum):
    """
    This class defines the messages types that are sent by the device.  If there is a request/command that generates
    a response, the command will be defined in the SystemCommandKind class.

    A message type is sent to the caller with an optional context/data value.  This value is dependent on the message
    type.

    This is implemented and represented in the send_message() method in the DeviceApi class.
    """

    ACKNOWLEDGE = 1
    """
    This message should be send when a command completes along with the context that is provided with the command.  It
    should not be sent with status messages that are generated independently by the hardware.  The is the mechanism by
    which callers determine if and when specific commands are completed.
    """

    COMMAND_REFUSED = 2
    """
    Sent instead of ACKNOWLEDGE when the board refused a command or stopped it part way: the board's ACK carried an
    error other than 0 or -EAGAIN. Data is (context, perf_c, refusal), the refusal a
    ``reachaq.device.CommandRefusal``. The command ended; it will never be acknowledged.
    """

    FIRMWARE_VERSION = 101
    """Message will contain the firmware version of the device as a string."""
    # TODO: This needs to be more complex than a string now that different modules are part of the same device and
    #  connection.

    PELLET_MOTOR_X = 201
    """Message will contain the pellet X motor status as a StepperStatusMessage."""

    PELLET_MOTOR_Y = 202
    """Message will contain the pellet Y motor status as a StepperStatusMessage."""

    PELLET_MOTOR_Z = 203
    """Message will contain the pellet Z motor status as a StepperStatusMessage."""

    PELLET_LOAD = 204
    """Pellet load arm servo position"""

    PELLET_COVER = 205
    """Pellet cover arm servo position"""

    PELLET_X = 208
    """Pellet X motor position as a float."""

    PELLET_Y = 209
    """Pellet Y motor position as a float."""

    PELLET_Z = 210
    """Pellet Z motor position as a float."""

    STIMULUS_INPUTS = 305
    """Message will contain a list of 4 states as True/False"""

    TONE_STATUS = 306
    """Immediate pellet-board tone-generator state and requested duration."""

    BOARD_TIME_SYNC = 307
    BOARD_CAPABILITIES = 308
    DIGITAL_PULSE_STATUS = 309

    PRESSURE_READING = 310
    """One pellet-board FSR sample as a PressureReading (raw 12-bit ADC count)."""

    SYNC_CLAP_OBSERVATION = 311
    """A board's SYNC_CLAP_OBSERVED report as a SyncClapObservation (clock-chain evidence)."""

    SYNC_BARCODE_REPORT = 312
    """The timekeeper's SYNC_BARCODE report as a SyncBarcodeReport (clock-chain evidence)."""

    PELLET_STEPPER_FAULT = 313
    """A pellet 2.4.0 STEPPER_FAULT as a device.StepperFault: why the board stopped or refused a stepper."""

    PELLET_BOOT_CHAIN = 314
    """A pellet 2.4.0 BOOT_CHAIN report as a device.PelletBootChainReport (stage 0, MCUboot, running build)."""

    IO_DIGITAL_STATE = 315
    """An IO module's GPIO_READ as an IoDigitalState: every digital input and TTL output level."""

    IO_ANALOG_BLOCK = 316
    """An IO module's ANALOG_BLOCK as an IoAnalogBlock: raw ADC counts, two scans per block."""

    IO_ANALOG_STOPPED = 317
    """An IO module's analog stream stopped, as an IoAnalogStopped (by its flag, or by silence)."""

    IO_PULSE_STATUS = 318
    """A TTL pulse phase on an IO module, as an IoPulseStatus."""

    IO_COMMAND_RESULT = 319
    """How a command to an IO module ended (accepted, refused, or unconfirmed), as an IoCommandResult."""

    IO_MODULE_STATE = 320
    """An IO module's state as the host knows it, as an IoModuleState."""

    COLOR_LED = 403
    """Message is the original ColorLed message"""

    MOTOR_CONFIGURATION = 501

    CAMERA_STATUS_CHANGE = 1001

    CAMERA_RECORDING_CLOSED_FINISHED = 1002  # current associated args is (cam_idx, tot_frames_written, project_info)
    """Sent when camera recording files are closed by record thread"""

    STIM_CAMERA_TRIGGER = 1003
    """One-shot high-rate stim-camera threshold decision."""

    STIM_CAMERA_EVIDENCE_STATUS = 1004
    """Stim-camera evidence writer terminal status and diagnostics."""

    CAMERA_FRAME_STATS = 1005
    """Periodic per-camera frame accounting: (cam_idx, frames_received, frames_missed).

    Absolute session totals, not deltas. The capture process emits these on a
    timer, and an absolute value corrects itself if a message is lost or
    arrives out of order, where a delta would corrupt a running sum silently.

    frames_missed counts gaps in the camera's own frame-ID sequence - frames
    the sensor produced that never reached the host. It is not the pose path
    skipping frames, which is by design and is not a fault.
    """



class StepperStatusMessage(Protocol):
    @property
    def position(self) -> float:
        """Current motor position in mm."""

    @property
    def send_position(self) -> float:
        """Current motor delivery position in mm."""

    @property
    def is_at_limit(self) -> bool:
        """True if the limit switch has been hit, otherwise False."""


class ServoStatusMessage(Protocol):

    @property
    def location(self) -> float:
        """Current servo position in degrees."""

    @property
    def status(self) -> int:
        """Current servo status value."""
