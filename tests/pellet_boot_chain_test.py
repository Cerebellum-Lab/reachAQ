"""The pellet board's boot chain, read once at connect (pellet 2.4.0 BOOT_CHAIN).

HardwareModel.pellet_boot_chain is a PelletBootChain, or None when the board did not report
one. The request goes only to a board advertising capability bit 9, moves nothing, and never
fails the connect.
"""

from types import SimpleNamespace

from reachaq.core.message.system_status_message import SystemStatusMessageKind
from reachaq.device.device_interface import (BOOT_CHAIN_HEADER_OK, BOOT_CHAIN_MCUBOOT_VALID,
                                             BOOT_CHAIN_READ_ERROR, BOOT_CHAIN_STAGE0,
                                             CAPABILITY_STEPPER_MOTION_SAFETY, PelletBootChain,
                                             PelletBootChainReport, Target)

_ALL_OK = BOOT_CHAIN_STAGE0 | BOOT_CHAIN_MCUBOOT_VALID | BOOT_CHAIN_HEADER_OK


def _report(flags=_ALL_OK, sequence=12, prefix=b"\xde\xad\xbe\xef", build=1):
    return PelletBootChainReport(target=Target.PELLET_DEVICE, flags=flags, desc_sequence=sequence,
                                 mcuboot_sha256_prefix=prefix, running_build_num=build)


def test_a_full_report_decodes_every_field():
    chain = PelletBootChain.from_report(_report())

    assert chain == PelletBootChain(stage0_present=True, mcuboot_valid=True, descriptor_sequence=12,
                                    mcuboot_sha256_prefix="deadbeef", running_build_number=1,
                                    read_error=False, flags=0x07)


def test_values_the_board_marks_as_unread_are_none():
    # Stage 0 present but its descriptor does not match MCUboot, header unread, a read error.
    chain = PelletBootChain.from_report(_report(flags=BOOT_CHAIN_STAGE0 | BOOT_CHAIN_READ_ERROR,
                                                sequence=0, prefix=bytes(4), build=0))

    assert chain.stage0_present and chain.read_error
    assert not chain.mcuboot_valid
    assert chain.descriptor_sequence is None
    assert chain.mcuboot_sha256_prefix is None
    assert chain.running_build_number is None


def _board(hardware, *, answer=True, sent=None):
    """A device whose BOOT_CHAIN request is answered the way the reader thread delivers it."""
    def request_boot_chain():
        if sent is not None:
            sent.append("boot_chain")
        if answer:
            hardware._decoded_device_message(SystemStatusMessageKind.PELLET_BOOT_CHAIN, _report(), 0.0, 0.0)
        return True
    return SimpleNamespace(device_interface=SimpleNamespace(request_boot_chain=request_boot_chain))


def test_a_2_4_0_board_is_asked_and_its_boot_chain_is_published(hardware_model):
    hardware_model._board_capabilities = CAPABILITY_STEPPER_MOTION_SAFETY
    published = []
    hardware_model.property_changed += lambda name, value, previous: (
        published.append(value) if name == hardware_model.PELLET_BOOT_CHAIN_PROPERTY else None)

    hardware_model._request_boot_chain(_board(hardware_model))

    assert hardware_model.pellet_boot_chain == PelletBootChain.from_report(_report())
    assert published == [hardware_model.pellet_boot_chain]


def test_firmware_before_2_4_0_is_not_asked_and_reads_none(hardware_model):
    hardware_model._board_capabilities = 0x4  # 2.3.x: no bit 9
    sent = []

    hardware_model._request_boot_chain(_board(hardware_model, sent=sent))

    assert sent == []
    assert hardware_model.pellet_boot_chain is None


def test_a_board_that_nacks_or_stays_silent_reads_none(hardware_model):
    hardware_model._board_capabilities = CAPABILITY_STEPPER_MOTION_SAFETY

    hardware_model._request_boot_chain(_board(hardware_model, answer=False))

    assert hardware_model.pellet_boot_chain is None


def test_a_failing_or_missing_request_never_raises(hardware_model):
    hardware_model._board_capabilities = CAPABILITY_STEPPER_MOTION_SAFETY

    def broken():
        raise OSError("bus off")

    for device in (SimpleNamespace(device_interface=None),
                   SimpleNamespace(device_interface=SimpleNamespace(request_boot_chain=lambda: False)),
                   SimpleNamespace(device_interface=SimpleNamespace(request_boot_chain=broken))):
        hardware_model._request_boot_chain(device)
        assert hardware_model.pellet_boot_chain is None


def test_a_malformed_report_is_logged_not_raised(hardware_model):
    hardware_model._decoded_device_message(SystemStatusMessageKind.PELLET_BOOT_CHAIN,
                                           SimpleNamespace(flags="bad"), 0.0, 0.0)

    assert hardware_model.pellet_boot_chain is None


def test_the_next_connect_forgets_the_previous_boards_boot_chain(hardware_model):
    hardware_model._board_capabilities = CAPABILITY_STEPPER_MOTION_SAFETY
    hardware_model._request_boot_chain(_board(hardware_model))
    assert hardware_model.pellet_boot_chain is not None

    hardware_model._board_capabilities = 0  # the next board runs older firmware
    hardware_model._request_boot_chain(_board(hardware_model))

    assert hardware_model.pellet_boot_chain is None


def test_disconnect_clears_the_boot_chain(hardware_model):
    hardware_model._board_capabilities = CAPABILITY_STEPPER_MOTION_SAFETY
    hardware_model._request_boot_chain(_board(hardware_model))
    assert hardware_model.pellet_boot_chain is not None

    hardware_model.disconnect()

    assert hardware_model.pellet_boot_chain is None
