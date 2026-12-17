"""IO module frames become Sources, apart from the pellet's.

The IO module shares the bus with the pellet board. Its frames use the pellet's message
types, so every one of them is read by its address first: an IO board's ACK is not a pellet
ack, and its capabilities are not the pellet's. A frame that cannot be read costs the batch
nothing.
"""

import logging
import struct
from unittest import mock

import pytest
from io_module_fakes import io_frame

from reachaq.core import SystemStatusMessageKind
from reachaq.core.message.system_message_handler import SystemMessageHandler
from reachaq.device import (BoardCapabilities, BoardTimeSync, CanDevice, CanTransportConfiguration,
                                DeviceApi, Heartbeat, SyncBarcodeReport, SyncClapObservation, Target)
from reachaq.device.can_interface import CanInterface
from reachaq.device.device_interface import (IoAnalogBlock, IoAnalogStopped, IoCommandResult,
                                                 IoDigitalState, IoModuleState, IoPulseStatus)
from reachaq.device.io_module import IoModuleBank, is_io_module_address
from reachaq.device.socketcan_jerrycan import JerryCANCmdType, JerryCANTimestampKind

IO_MODULE = 8
PELLET = 0


def _interface(*, io=True):
    interface = CanInterface(
        required_targets=(Target.PELLET_DEVICE,),
        can_transport=CanTransportConfiguration(kind="socketcan", fd=True),
    )
    interface._get_index = lambda item: item.index
    interface._get_timestamp_ns = lambda item: item.timestamp_ns
    if io:
        interface.enable_io_modules()
    return interface


def _gpio_read(state):
    return struct.pack("<BI", 0, state)


def _analog_block(samples, *, flags=0, scan_count=2):
    return struct.pack("<BBBBH16H", 0, 8, scan_count, flags, 1000, *samples)


def _pulse_status(gpio_idx, phase, *, duration_us=100, error=0):
    return struct.pack("<BHIBi", 0, gpio_idx, duration_us, phase, error)


def _periodic_gpio_read(**kwargs):
    return io_frame(JerryCANCmdType.GPIO_READ, _gpio_read(0), kind=JerryCANTimestampKind.SAMPLED, **kwargs)


# --- frames that become Sources ------------------------------------------------------------

def test_gpio_read_becomes_digital_state():
    frame = io_frame(
        JerryCANCmdType.GPIO_READ, _gpio_read(1 << 2),
        kind=JerryCANTimestampKind.OBSERVED, flags=1, board_us=5_000,
    )

    result = _interface()._translate(frame)

    assert isinstance(result, IoDigitalState)
    assert (result.board_address, result.state, result.coalesced) == (IO_MODULE, 4, True)
    assert result.target is None
    assert result.board_timestamp_kind == "observed"
    assert result.board_time_us == 5_000
    assert result.board_boot_id == 0xB007


def test_periodic_gpio_read_is_sampled_and_not_coalesced():
    frame = io_frame(
        JerryCANCmdType.GPIO_READ, _gpio_read(0b101 << 2),
        kind=JerryCANTimestampKind.SAMPLED, board_us=100_000,
    )

    result = _interface()._translate(frame)

    assert isinstance(result, IoDigitalState)
    assert (result.state, result.coalesced) == (0b101 << 2, False)
    assert result.board_timestamp_kind == "sampled"
    assert result.board_time_us == 100_000


def test_analog_block_keeps_samples_and_sampled_time():
    samples = tuple(range(100, 116))  # scan 0 channels 0..7, then scan 1
    frame = io_frame(
        JerryCANCmdType.ANALOG_BLOCK, _analog_block(samples),
        kind=JerryCANTimestampKind.SAMPLED, board_us=42_000,
    )

    result = _interface()._translate(frame)

    assert isinstance(result, IoAnalogBlock)
    assert (result.board_address, result.instance, result.channel_count, result.scan_count,
            result.scan_period_us) == (IO_MODULE, 0, 8, 2, 1000)
    assert result.samples == samples
    assert result.board_timestamp_kind == "sampled"
    assert result.board_time_us == 42_000


def test_stopped_block_becomes_analog_stopped_not_samples():
    frame = io_frame(
        JerryCANCmdType.ANALOG_BLOCK, _analog_block([0] * 16, flags=0x11, scan_count=0),
        kind=JerryCANTimestampKind.TX_QUEUE,
    )

    result = _interface()._translate(frame)

    assert not isinstance(result, IoAnalogBlock)
    assert isinstance(result, IoAnalogStopped)
    assert (result.board_address, result.reason_code, result.reason, result.detected_by) == (
        IO_MODULE, 1, "adc_overrun", "flag")


@pytest.mark.parametrize("phase,name", [(0, "rejected"), (1, "asserted"), (2, "completed")])
def test_pulse_status_phase_is_read_from_its_number(phase, name):
    frame = io_frame(
        JerryCANCmdType.GPIO_PULSE_STATUS, _pulse_status(14, phase, duration_us=250, error=-16),
        kind=JerryCANTimestampKind.PHYSICAL_START, uuid=7,
    )

    result = _interface()._translate(frame)

    assert isinstance(result, IoPulseStatus)
    assert (result.board_address, result.gpio_idx, result.channel, result.uuid, result.duration_us,
            result.phase, result.error) == (IO_MODULE, 14, "TTL1", 7, 250, name, -16)


def test_pulse_status_for_a_pin_that_is_no_output_has_no_channel():
    frame = io_frame(
        JerryCANCmdType.GPIO_PULSE_STATUS, _pulse_status(99, 0, error=-2),
        kind=JerryCANTimestampKind.COMMAND_RECEIVED,
    )

    result = _interface()._translate(frame)

    assert isinstance(result, IoPulseStatus)
    assert (result.gpio_idx, result.channel) == (99, None)


# --- frames that are consumed ---------------------------------------------------------------

def test_own_heartbeat_frame_is_not_an_echo():
    interface = _interface()
    board = interface.io_modules.board(IO_MODULE)

    # The host's own heartbeat, looped back: same id, but the host adds no timing trailer.
    assert interface._translate(io_frame(JerryCANCmdType.HEARTBEAT, b"\xff")) is None
    assert not board.echo_seen.is_set()
    assert board.last_echo_board_us is None

    # The board's answer carries its trailer.
    reply = io_frame(
        JerryCANCmdType.HEARTBEAT, b"\xff", kind=JerryCANTimestampKind.TX_QUEUE, board_us=7_000,
    )
    assert interface._translate(reply) is None
    assert board.echo_seen.is_set()
    assert board.last_echo_board_us == 7_000


@pytest.mark.parametrize("uuid", [0, 1, 200])
def test_io_ack_is_not_a_pellet_ack(uuid):
    interface = _interface()
    ack = io_frame(
        JerryCANCmdType.ACKNOWLEDGE, struct.pack("<i", 0), kind=JerryCANTimestampKind.TX_QUEUE, uuid=uuid,
    )
    interface._is_open = True
    interface._read_msgs = lambda max_count, collect_ms: [ack]

    assert interface._translate(ack) is None
    assert interface.read(max_count=1) == []


def test_io_capabilities_never_use_the_pellet_kind():
    interface = _interface()
    capabilities = io_frame(JerryCANCmdType.CAPABILITIES_RESPONSE, struct.pack("<BII", 1, 0x37, 0xC0DE))
    pellet = io_frame(JerryCANCmdType.CAPABILITIES_RESPONSE, struct.pack("<BII", 1, 0x07, 0xBEEF), address=PELLET)

    assert interface._translate(capabilities) is None
    board = interface.io_modules.board(IO_MODULE)
    assert (board.capabilities, board.wire_schema_version) == (0x37, 1)

    translated = interface._translate(pellet)
    assert isinstance(translated, BoardCapabilities)
    assert (translated.target, translated.capabilities) == (Target.PELLET_DEVICE, 0x07)


def test_a_boot_id_comes_only_from_a_frames_trailer():
    # A new boot is what note_frame finds there. Written from anywhere else, it would never be noticed.
    interface = _interface()
    board = interface.io_modules.board(IO_MODULE)
    payload = struct.pack("<BII", 1, 0x37, 0xC0DE)

    interface._translate(io_frame(JerryCANCmdType.CAPABILITIES_RESPONSE, payload))  # no trailer
    assert board.boot_id is None

    board.on_new_boot = mock.Mock()
    interface._translate(io_frame(JerryCANCmdType.CAPABILITIES_RESPONSE, payload, kind=JerryCANTimestampKind.TX_QUEUE))
    assert board.boot_id == 0xB007
    interface._translate(_periodic_gpio_read())
    board.on_new_boot.assert_not_called()


@pytest.mark.parametrize("message_type", [
    JerryCANCmdType.TONE, JerryCANCmdType.PRESSURE_READ, JerryCANCmdType.PWM_SET,
    JerryCANCmdType.SYNC_CLAP,
])
def test_other_io_traffic_is_dropped_without_a_warning(message_type, caplog):
    with caplog.at_level(logging.WARNING):
        translated = _interface()._translate(io_frame(message_type, kind=JerryCANTimestampKind.TX_QUEUE))

    assert translated is None
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


# --- a bad IO frame costs the pellet nothing ------------------------------------------------

def test_bad_io_frame_never_reaches_read(caplog):
    interface = _interface()
    interface._is_open = True

    def garbled(message):
        raise ValueError("garbled frame")

    interface.io_modules.translate = garbled
    batch = [
        _periodic_gpio_read(),
        io_frame(JerryCANCmdType.HEARTBEAT, b"\xff", address=PELLET, kind=JerryCANTimestampKind.TX_QUEUE),
    ]
    interface._read_msgs = lambda max_count, collect_ms: list(batch)

    with caplog.at_level(logging.WARNING):
        first = interface.read(max_count=2)
        second = interface.read(max_count=2)

    for result in (first, second):
        assert len(result) == 1
        assert isinstance(result[0], Heartbeat)
        assert result[0].target == Target.PELLET_DEVICE
    assert len([r for r in caplog.records if r.levelno >= logging.ERROR]) == 1


# --- who is foreign -------------------------------------------------------------------------

@pytest.mark.parametrize("message_type", [
    JerryCANCmdType.GPIO_READ, JerryCANCmdType.ANALOG_BLOCK, JerryCANCmdType.ACKNOWLEDGE,
])
def test_io_disabled_keeps_foreign_board_behaviour(message_type, caplog):
    interface = _interface(io=False)

    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            assert interface._translate(io_frame(message_type, kind=JerryCANTimestampKind.TX_QUEUE)) is None
        assert interface._translate(io_frame(message_type, address=9)) is None

    assert interface.io_modules is None
    assert len([r for r in caplog.records if "no driver for that board" in r.getMessage()]) == 2


def test_magnet_address_is_still_foreign_when_io_enabled(caplog):
    interface = _interface()
    magnet = 4  # board type 1

    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            assert interface._translate(
                io_frame(JerryCANCmdType.GPIO_READ, _gpio_read(1), address=magnet,
                         kind=JerryCANTimestampKind.SAMPLED)) is None

    notices = [r for r in caplog.records if "no driver for that board" in r.getMessage()]
    assert len(notices) == 1
    assert interface.io_modules.boards() == ()


def test_sync_frames_still_reach_their_t3_translators():
    interface = _interface()
    clap = io_frame(
        JerryCANCmdType.SYNC_CLAP_OBSERVED, struct.pack("<IB", 41, IO_MODULE),
        address=9, kind=JerryCANTimestampKind.OBSERVED,
    )
    barcode = io_frame(
        JerryCANCmdType.SYNC_BARCODE, struct.pack("<I", 41), kind=JerryCANTimestampKind.PHYSICAL_START,
    )

    observed = interface._translate(clap)
    report = interface._translate(barcode)

    assert isinstance(observed, SyncClapObservation)
    assert (observed.board_address, observed.tick, observed.clapper_node) == (9, 41, IO_MODULE)
    assert isinstance(report, SyncBarcodeReport)
    assert (report.board_address, report.tick) == (IO_MODULE, 41)


def test_io_frame_counts_on_its_own_sequence_tracker():
    interface = _interface()
    pellet_gaps, io_gaps = [], []
    for n, io_sequence in enumerate((500, 502, 503)):  # the IO board lost one frame
        pellet = interface._translate(io_frame(
            JerryCANCmdType.HEARTBEAT, b"\xff", address=PELLET,
            kind=JerryCANTimestampKind.TX_QUEUE, sequence=10 + n))
        io = interface._translate(_periodic_gpio_read(sequence=io_sequence))
        pellet_gaps.append(pellet.board_sequence_status["gap"])
        io_gaps.append(io.board_sequence_status["gap"])

    assert pellet_gaps == [0, 0, 0]
    assert io_gaps == [0, 1, 0]


# --- clocking each module ---------------------------------------------------------------------

class _FakeJc:
    """The two requests the clock exchange sends, recorded."""

    def __init__(self):
        self.time_syncs = []
        self.capabilities = []

    def TimeSync(self, dst_id, request_id, host_send_perf_ns):
        self.time_syncs.append((dst_id, request_id, host_send_perf_ns))
        return 0

    def RequestCapabilities(self, dst_id):
        self.capabilities.append(dst_id)
        return 0


def _clocked_interface(pellet_address=2, **kwargs):
    interface = _interface(**kwargs)
    interface._jc = _FakeJc()
    interface.pellet_address = pellet_address
    return interface


def _sync_response(request, address, *, receive_us=1_000_000, queue_us=1_000_200, rtt_ns=2_000_000,
                   boot_id=0xB007):
    """The answer to the request ``_FakeJc`` recorded, as the reader sees it ``rtt_ns`` later."""
    _, request_id, host_send_ns = request
    frame = io_frame(
        JerryCANCmdType.TIME_SYNC_RESPONSE, struct.pack("<IQQ", request_id, receive_us, queue_us),
        address=address, kind=JerryCANTimestampKind.TX_QUEUE, boot_id=boot_id, board_us=queue_us,
    )
    frame.index = host_send_ns + rtt_ns
    return frame


def test_io_time_sync_fits_its_own_clock_not_the_pellet():
    interface = _clocked_interface()
    assert interface.request_clock_sync() and interface.request_clock_sync(IO_MODULE)
    pellet_request, io_request = interface._jc.time_syncs
    interface._translate(_sync_response(pellet_request, 2, boot_id=7))
    pellet_estimate = interface._board_clock(2).estimate

    result = interface._translate(_sync_response(io_request, IO_MODULE))

    assert isinstance(result, BoardTimeSync)
    assert (result.board_address, result.target, result.request_id) == (IO_MODULE, None, io_request[1])
    assert result.clock_model["boot_id"] == 0xB007
    assert interface._board_clock(IO_MODULE).estimate.boot_id == 0xB007
    # The pellet's estimate is the very object it was before the IO module answered.
    assert interface._board_clock(2).estimate is pellet_estimate
    # The IO board's own frames now land on host time through its own clock.
    assert result.timestamp_method == "board_clock_affine"
    assert result.board_clock_model_id == interface._board_clock(IO_MODULE).estimate.model_id
    assert result.board_aligned_perf_time - io_request[2] / 1e9 == pytest.approx(0.0011, abs=1e-6)
    reading = interface._translate(io_frame(
        JerryCANCmdType.GPIO_READ, _gpio_read(0), kind=JerryCANTimestampKind.OBSERVED, board_us=1_500_100,
    ))
    assert reading.board_clock_model_id == result.board_clock_model_id
    assert reading.board_aligned_perf_time - io_request[2] / 1e9 == pytest.approx(0.501, abs=1e-6)


def test_pellet_time_sync_unchanged():
    interface = _clocked_interface(pellet_address=2)

    assert interface.request_clock_sync()
    assert interface.request_clock_sync(2)
    assert [request[0] for request in interface._jc.time_syncs] == [2, 2]
    result = interface._translate(_sync_response(interface._jc.time_syncs[0], 2, boot_id=7))

    assert isinstance(result, BoardTimeSync)
    assert (result.target, result.board_address) == (Target.PELLET_DEVICE, 2)
    assert result.clock_model["boot_id"] == 7
    assert interface._board_clock(2).estimate is not None
    assert interface._board_clock(IO_MODULE).estimate is None


def test_clock_requests_need_an_address_to_ask():
    interface = _clocked_interface()
    interface._pellet_addr = None

    assert not interface.request_clock_sync() and not interface.request_capabilities()
    assert interface._jc.time_syncs == [] and interface._jc.capabilities == []
    # An IO module is asked by its own address, whether or not the pellet has been found.
    assert interface.request_clock_sync(IO_MODULE) and interface.request_capabilities(IO_MODULE)
    assert [request[0] for request in interface._jc.time_syncs] == [IO_MODULE]
    assert interface._jc.capabilities == [IO_MODULE]


def test_capabilities_are_asked_of_the_pellet_unless_told_otherwise():
    interface = _clocked_interface(pellet_address=2)

    assert interface.request_capabilities() and interface.request_capabilities(9)
    assert interface._jc.capabilities == [2, 9]


def test_rejected_io_exchange_does_not_abort_read(caplog):
    interface = _clocked_interface()
    interface._is_open = True
    assert interface.request_clock_sync(IO_MODULE)
    # The board "sent" before it "received": the exchange is out of order and observe() refuses it.
    bad = _sync_response(interface._jc.time_syncs[0], IO_MODULE, receive_us=2_000, queue_us=1_000)
    batch = [bad, io_frame(JerryCANCmdType.HEARTBEAT, b"\xff", address=PELLET, kind=JerryCANTimestampKind.TX_QUEUE)]
    interface._read_msgs = lambda max_count, collect_ms: list(batch)

    with caplog.at_level(logging.WARNING):
        result = interface.read(max_count=2)

    assert [type(item) for item in result] == [BoardTimeSync, Heartbeat]
    assert (result[0].board_address, result[0].clock_model) == (IO_MODULE, {})
    assert result[0].timestamp_method == "host_receive_perf_time"
    assert interface._board_clock(IO_MODULE).estimate is None
    assert len([r for r in caplog.records if "Rejected board time-sync exchange" in r.getMessage()]) == 1


def test_io_time_sync_frame_reaches_recorder_kind():
    received = []
    device = _socketcan_device(DeviceApi(message_callback=lambda k, m: received.append((k, m))),
                               io_module_enabled=True)
    interface = device.device_interface
    interface._get_index = lambda item: item.index
    interface._get_timestamp_ns = lambda item: item.timestamp_ns
    interface._jc = _FakeJc()
    assert interface.request_clock_sync(IO_MODULE)

    device.notify_data([interface._translate(_sync_response(interface._jc.time_syncs[0], IO_MODULE))])

    assert [kind for kind, _ in received] == [SystemStatusMessageKind.BOARD_TIME_SYNC]
    assert (received[0][1].board_address, received[0][1].target) == (IO_MODULE, None)


def test_io_disabled_time_sync_from_an_io_module_is_still_foreign(caplog):
    interface = _clocked_interface(io=False)
    assert interface.request_clock_sync(IO_MODULE)

    with caplog.at_level(logging.WARNING):
        result = interface._translate(_sync_response(interface._jc.time_syncs[0], IO_MODULE))

    assert result is None
    assert interface._board_clock(IO_MODULE).estimate is None
    assert len([r for r in caplog.records if "no driver for that board" in r.getMessage()]) == 1


# --- what a module remembers of its frames --------------------------------------------------

def test_a_frame_with_a_trailer_notes_host_time_boot_and_board_time():
    interface = _interface()
    frame = _periodic_gpio_read(boot_id=0xAB, board_us=42_000)

    interface._translate(frame)

    board = interface.io_modules.board(IO_MODULE)
    assert board.last_frame_host_perf == frame.index / 1e9
    assert (board.boot_id, board.last_board_us) == (0xAB, 42_000)


def test_a_frame_without_a_trailer_is_no_sign_the_module_is_alive():
    interface = _interface()

    # Only the board stamps its frames, so one without a trailer is the host's own, looped back.
    interface._translate(io_frame(JerryCANCmdType.GPIO_READ, _gpio_read(0)))

    board = interface.io_modules.board(IO_MODULE)
    assert board.last_frame_host_perf is None
    assert (board.boot_id, board.last_board_us) == (None, None)


@pytest.mark.parametrize("frame", [
    lambda: io_frame(JerryCANCmdType.SYNC_CLAP, kind=JerryCANTimestampKind.TX_QUEUE),
    lambda: io_frame(JerryCANCmdType.SYNC_CLAP_OBSERVED, struct.pack("<IB", 41, 9),
                     kind=JerryCANTimestampKind.OBSERVED),
    lambda: io_frame(JerryCANCmdType.SYNC_BARCODE, struct.pack("<I", 41), kind=JerryCANTimestampKind.PHYSICAL_START),
    lambda: io_frame(JerryCANCmdType.TIME_SYNC_RESPONSE, struct.pack("<IQQ", 1, 1_000_000, 1_000_200),
                     kind=JerryCANTimestampKind.TX_QUEUE),
], ids=["SYNC_CLAP", "SYNC_CLAP_OBSERVED", "SYNC_BARCODE", "TIME_SYNC_RESPONSE"])
def test_timing_frames_are_no_sign_the_module_is_alive(frame):
    # A timer in a hardware peripheral can go on making these when the board has stopped answering.
    interface = _interface()

    interface._translate(frame())

    board = interface.io_modules.board(IO_MODULE)
    assert board.last_frame_host_perf is None
    assert (board.boot_id, board.last_board_us) == (None, None)


def test_outbox_drain_returns_in_order_and_empties():
    board = IoModuleBank(jc=None).board(IO_MODULE)
    first = IoAnalogStopped(board_address=IO_MODULE, reason_code=0, reason="unspecified", detected_by="silence")
    second = IoPulseStatus(board_address=IO_MODULE, gpio_idx=14, phase="completed_inferred")
    board.outbox.append(first)
    board.outbox.append(second)

    assert board.drain_outbox() == [first, second]
    assert len(board.outbox) == 0
    assert board.drain_outbox() == []


# --- the bank ---------------------------------------------------------------------------------

@pytest.mark.parametrize("address,expected", [
    (0, False), (3, False), (4, False), (7, False), (8, True), (9, True), (10, True), (11, True),
    (12, False), (16, False), (24, False), (25, False), (26, False), (27, False), (31, False),
])
def test_io_module_addresses_are_board_type_2(address, expected):
    assert is_io_module_address(address) is expected


def test_bank_keeps_one_board_per_io_address():
    bank = IoModuleBank(jc=None)

    assert bank.boards() == ()
    ninth, eighth = bank.board(9), bank.board(8)
    assert bank.board(9) is ninth
    assert bank.boards() == (eighth, ninth)
    assert (eighth.address, ninth.address) == (8, 9)
    for address in (PELLET, 4, 12):
        with pytest.raises(ValueError):
            bank.board(address)


def test_enabling_io_modules_needs_socketcan():
    interface = CanInterface(
        required_targets=(Target.PELLET_DEVICE,),
        can_transport=CanTransportConfiguration(kind="pyjerrycan"),
    )

    with pytest.raises(ValueError, match="SocketCAN"):
        interface.enable_io_modules()
    assert interface.io_modules is None


# --- CanDevice ------------------------------------------------------------------------------

def _socketcan_device(api=None, **kwargs):
    return CanDevice(api=api, can_transport=CanTransportConfiguration(kind="socketcan"), **kwargs)


def test_can_device_enables_io_modules_on_socketcan():
    device = _socketcan_device(io_module_enabled=True, io_module_max_on_cap_s=4.0)

    assert isinstance(device.io_modules, IoModuleBank)
    assert device.io_modules is device.device_interface.io_modules
    assert device.io_modules.max_on_cap_s == 4.0


def test_can_device_leaves_io_modules_off_by_default():
    device = _socketcan_device()

    assert device.io_modules is None
    assert device.device_interface.io_modules is None


@pytest.mark.parametrize("kind", ["emulation", "pyjerrycan"])
def test_can_device_enables_no_io_modules_off_socketcan(kind, caplog):
    with caplog.at_level(logging.WARNING):
        device = CanDevice(can_transport=CanTransportConfiguration(kind=kind), io_module_enabled=True)

    assert device.io_modules is None
    assert "IO module" in caplog.text


_IO_KINDS = [
    (IoDigitalState(board_address=IO_MODULE), SystemStatusMessageKind.IO_DIGITAL_STATE),
    (IoAnalogBlock(board_address=IO_MODULE), SystemStatusMessageKind.IO_ANALOG_BLOCK),
    (IoAnalogStopped(board_address=IO_MODULE), SystemStatusMessageKind.IO_ANALOG_STOPPED),
    (IoPulseStatus(board_address=IO_MODULE), SystemStatusMessageKind.IO_PULSE_STATUS),
    (IoCommandResult(board_address=IO_MODULE), SystemStatusMessageKind.IO_COMMAND_RESULT),
    (IoModuleState(board_address=IO_MODULE), SystemStatusMessageKind.IO_MODULE_STATE),
]


def test_io_message_kinds_have_their_numbers():
    assert [int(kind) for _, kind in _IO_KINDS] == [315, 316, 317, 318, 319, 320]


@pytest.mark.parametrize("source,kind", _IO_KINDS)
def test_io_sources_reach_the_api_under_their_own_kind(source, kind):
    received = []
    device = _socketcan_device(DeviceApi(message_callback=lambda k, m: received.append((k, m))))

    device.notify_data([source])

    assert received == [(kind, source)]


def test_the_message_handler_passes_io_messages_through_silently(caplog):
    from queue import Queue

    handler = SystemMessageHandler(Queue())
    with caplog.at_level(logging.WARNING):
        for _, kind in _IO_KINDS:
            handler.message_received(kind, object())

    assert "unhandled msg" not in caplog.text
