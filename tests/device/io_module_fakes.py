"""Frames as the IO module puts them on the bus, for the IO module tests."""

import struct
from typing import Optional

from reachaq.device import socketcan_jerrycan
from reachaq.device.socketcan_jerrycan import JerryCANCmdType, JerryCANMsg, JerryCANTimestampKind


def io_frame(
    type: JerryCANCmdType,
    payload: bytes = b"",
    *,
    address: int = 8,
    kind: Optional[JerryCANTimestampKind] = None,
    flags: int = 0,
    boot_id: int = 0xB007,
    sequence: int = 1,
    board_us: int = 1000,
    uuid: int = 0,
) -> JerryCANMsg:
    """One frame, built as the wire carries it and read by the real decoder.

    The payload is padded to the type's size, then come the uuid and, when a ``kind`` is given,
    the timing trailer with ``flags``, ``boot_id``, ``sequence`` and ``board_us``. No ``kind``
    means no trailer: the board stamps every frame it sends, so such a frame is the host's own.
    """
    data = bytes(payload).ljust(socketcan_jerrycan._payload_size(type), b"\0")
    data += struct.pack("<B", uuid)
    if kind is not None:
        data += struct.pack(
            "<BBBBIIQ", socketcan_jerrycan.JERRYCAN_TIMING_TRAILER_TAG,
            socketcan_jerrycan.JERRYCAN_TIMING_TRAILER_VERSION,
            int(kind), flags, boot_id, sequence, board_us,
        )
    return socketcan_jerrycan.decode_frame(socketcan_jerrycan.encode_can_id(type, address), data)


def pulse_status_frame(
    gpio_idx: int,
    phase: int,
    *,
    uuid: int,
    board_us: int,
    duration_us: int = 100,
    error: int = 0,
    address: int = 8,
    boot_id: int = 0xB007,
) -> JerryCANMsg:
    """A ``GPIO_PULSE_STATUS`` with the stamp the board gives its phase.

    ``phase`` is the wire's number: 0 rejected (stamped when queued), 1 asserted (the edge),
    2 completed (the edge back).
    """
    kind = (JerryCANTimestampKind.TX_QUEUE, JerryCANTimestampKind.PHYSICAL_START,
            JerryCANTimestampKind.COMPLETED)[phase]
    return io_frame(
        JerryCANCmdType.GPIO_PULSE_STATUS, struct.pack("<BHIBi", 0, gpio_idx, duration_us, phase, error),
        address=address, kind=kind, boot_id=boot_id, board_us=board_us, uuid=uuid,
    )


def sampled_gpio_read_frame(state: int, *, board_us: int, address: int = 8, boot_id: int = 0xB007) -> JerryCANMsg:
    """A ``GPIO_READ`` stamped with the time its pins were read: the periodic one, and the one around a pulse."""
    return io_frame(
        JerryCANCmdType.GPIO_READ, struct.pack("<BI", 0, state),
        address=address, kind=JerryCANTimestampKind.SAMPLED, boot_id=boot_id, board_us=board_us,
    )


def ack_frame(uuid: int, error: int, *, board_us: int = 1000, address: int = 8, boot_id: int = 0xB007) -> JerryCANMsg:
    """The board's ``ACKNOWLEDGE`` for command ``uuid``: ``error`` 0 for accepted, a negative errno otherwise."""
    return io_frame(
        JerryCANCmdType.ACKNOWLEDGE, struct.pack("<i", error),
        address=address, kind=JerryCANTimestampKind.TX_QUEUE, boot_id=boot_id, board_us=board_us, uuid=uuid,
    )
