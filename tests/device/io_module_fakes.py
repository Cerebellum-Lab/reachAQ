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
