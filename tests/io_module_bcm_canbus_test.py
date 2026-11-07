"""The heartbeat lease on the real bus: what the kernel does with it.

The IO module's safety rests on three properties of the lease, and only the kernel can show
them: a lease that is renewed keeps sending, one that is abandoned stops by itself, and one
whose process is killed stops at once.

Every test transmits HEARTBEATs on the live ``can0``, addressed to node 11, where nothing
answers. The pellet board must be powered: its CAN controller acks the frames, which lets
them leave the host, and its address filter then drops them. A raw socket of the test's own,
with a kernel filter for exactly that id, counts them. Frames are timed by the kernel when
they are looped back, so the times are those of the wire and not of this process.

Run it only through the rig lock, with no reachAQ app running.
"""

import os
import re
import select
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from reachaq.device import CanTransportConfiguration, CanTransportKind
from reachaq.device.can_ownership import CanChannelInUseError, CanChannelOwnership
from reachaq.device.io_module_heartbeat import HeartbeatLease
from reachaq.device.io_module_protocol import (
    HEARTBEAT_LEASE_S,
    HEARTBEAT_PERIOD_S,
    HEARTBEAT_RENEW_S,
)
from reachaq.device.socketcan_jerrycan import SocketCanJerryCAN, decode_frame

pytestmark = pytest.mark.canbus

CHANNEL = "can0"
NODE = 11
HEARTBEAT_ID = (0x3F << 5) | NODE

#: The same transport the app builds for a SocketCAN rig.
TRANSPORT = CanTransportConfiguration(kind=CanTransportKind.SOCKETCAN, channel=CHANNEL, fd=True)

#: A process that holds a renewed lease on the node until it is killed.
LEASE_HOLDER = textwrap.dedent(f"""
    import time

    from reachaq.device import CanTransportConfiguration, CanTransportKind
    from reachaq.device.io_module_heartbeat import HeartbeatLease
    from reachaq.device.socketcan_jerrycan import SocketCanJerryCAN

    jc = SocketCanJerryCAN(CanTransportConfiguration(kind=CanTransportKind.SOCKETCAN, channel={CHANNEL!r}, fd=True))
    assert jc.Open() == 0
    lease = HeartbeatLease(jc, {NODE})
    lease.start()
    print("READY", flush=True)
    while True:
        time.sleep({HEARTBEAT_RENEW_S})
        lease.renew()
""")


class FrameListener:
    """A raw socket of its own on the channel, with a kernel filter for exactly the heartbeat id."""

    def __init__(self):
        import can
        self._bus = can.Bus(
            interface="socketcan", channel=CHANNEL, fd=True,
            can_filters=[{"can_id": HEARTBEAT_ID, "can_mask": 0x7FF, "extended": False}],
        )
        self.frames = []
        self.error = None
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._read, name="heartbeat listener", daemon=True)
        self._thread.start()

    def _read(self):
        try:
            while not self._stopping.is_set():
                frame = self._bus.recv(timeout=0.05)
                if frame is not None:
                    self.frames.append(frame)
        except Exception as exc:
            self.error = exc

    def stamps(self):
        """When the kernel looped each frame back, in seconds since the epoch."""
        return [frame.timestamp for frame in list(self.frames)]

    def assert_still_hearing(self, jc):
        """After a window that had to be quiet. A listener that has died hears nothing either, so the
        quiet says something only if it is alive at the end and hears one more frame sent for it."""
        assert self.error is None, f"the listener died in the window: {self.error!r}"
        assert self._thread.is_alive(), "the listener thread ended in the window"
        heard = len(self.frames)
        assert jc.Heartbeat(NODE) == 0
        deadline = time.monotonic() + 1.0
        while len(self.frames) == heard:
            assert time.monotonic() < deadline, "the listener did not hear a frame sent for it"
            time.sleep(0.01)

    def close(self):
        self._stopping.set()
        self._thread.join(timeout=2.0)
        self._bus.shutdown()


@pytest.fixture(scope="module", autouse=True)
def bus_is_ours_and_healthy():
    """Nothing else owns the channel, and the controller is in its normal error state."""
    ownership = CanChannelOwnership(CHANNEL)
    try:
        ownership.acquire()
    except CanChannelInUseError as exc:
        pytest.fail(f"{CHANNEL} is in use, so nothing is transmitted: {exc}")
    try:
        state = subprocess.run(
            ["ip", "-details", "link", "show", CHANNEL], capture_output=True, text=True, check=True,
        ).stdout
        if not re.search(r"\bstate ERROR-ACTIVE\b", state):
            pytest.fail(f"{CHANNEL} is not ERROR-ACTIVE, so nothing is transmitted:\n{state}")
        yield
    finally:
        ownership.release()


@pytest.fixture
def jc():
    backend = SocketCanJerryCAN(TRANSPORT)
    assert backend.Open() == 0
    try:
        yield backend
    finally:
        backend.Close()


@pytest.fixture
def listener():
    listener = FrameListener()
    try:
        yield listener
    finally:
        listener.close()


def _gaps(stamps):
    return [later - earlier for earlier, later in zip(stamps, stamps[1:])]


def _require_frames(stamps, at_least=1):
    assert len(stamps) >= at_least, (
        f"{len(stamps)} heartbeat frames seen on {CHANNEL}, wanted {at_least}: is the pellet "
        f"powered, so that its controller acks them?"
    )


def test_renewed_lease_keeps_sending(jc, listener):
    lease = HeartbeatLease(jc, NODE)
    try:
        started = time.time()
        lease.start()
        for _ in range(6):
            time.sleep(HEARTBEAT_RENEW_S)
            lease.renew()
        ended = time.time()
    finally:
        lease.stop()
    time.sleep(0.2)

    stamps = listener.stamps()
    _require_frames(stamps, 12)
    assert stamps[0] - started < 0.1, "the lease did not send at once"
    assert ended - stamps[-1] < HEARTBEAT_PERIOD_S + 0.05
    assert max(_gaps(stamps)) <= HEARTBEAT_PERIOD_S + 0.05, _gaps(stamps)


def test_abandoned_lease_stops_by_itself(jc, listener):
    lease = HeartbeatLease(jc, NODE)
    try:
        lease.start()
        time.sleep(HEARTBEAT_RENEW_S)
        renewed_at = time.time()
        lease.renew()
        # Then nobody renews it: the last frame is due by the end of the lease, and the bus
        # stays quiet for as long again.
        time.sleep(HEARTBEAT_LEASE_S + 0.1 + 3.0)
    finally:
        lease.stop()

    after_renewal = [stamp - renewed_at for stamp in listener.stamps() if stamp >= renewed_at]
    listener.assert_still_hearing(jc)
    _require_frames(after_renewal)
    assert after_renewal[-1] > HEARTBEAT_PERIOD_S, "the lease stopped at the renewal"
    assert after_renewal[-1] <= HEARTBEAT_LEASE_S + 0.1, (
        f"a frame {after_renewal[-1]:.3f} s after the last renewal: {after_renewal}"
    )


def test_unrenewed_lease_sends_at_once_then_every_period_until_the_lease_ends(jc, listener):
    lease = HeartbeatLease(jc, NODE)
    try:
        started = time.time()
        lease.start()
        time.sleep(HEARTBEAT_LEASE_S + 0.6)
    finally:
        lease.stop()

    stamps = listener.stamps()
    listener.assert_still_hearing(jc)
    _require_frames(stamps, 6)
    assert stamps[0] - started < 0.1
    assert 6 <= len(stamps) <= 7, [stamp - started for stamp in stamps]
    assert all(abs(gap - HEARTBEAT_PERIOD_S) < 0.05 for gap in _gaps(stamps)), _gaps(stamps)
    assert HEARTBEAT_LEASE_S - 1.0 < stamps[-1] - started <= HEARTBEAT_LEASE_S + 0.1


def test_modify_data_alone_does_not_extend_the_lease(jc, listener):
    # Why HeartbeatLease.renew restarts the task rather than calling modify_data: modify_data
    # leaves the kernel's countdown alone, so the frames still stop at the end of the lease.
    task = jc.start_heartbeat_task(NODE, HEARTBEAT_PERIOD_S, HEARTBEAT_LEASE_S)
    try:
        started = time.time()
        time.sleep(2.0)
        task.modify_data(task.messages)
        time.sleep(HEARTBEAT_LEASE_S + 0.6 - 2.0)
    finally:
        task.stop()

    stamps = [stamp - started for stamp in listener.stamps()]
    listener.assert_still_hearing(jc)
    _require_frames(stamps)
    assert stamps[-1] <= HEARTBEAT_LEASE_S + 0.1, stamps


def test_own_frames_loop_back_without_trailer(jc, listener):
    lease = HeartbeatLease(jc, NODE)
    try:
        lease.start()
        time.sleep(1.2)
    finally:
        lease.stop()

    _require_frames(listener.stamps(), 2)
    for frame in list(listener.frames):
        assert frame.arbitration_id == HEARTBEAT_ID
        assert bytes(frame.data) == b"\xff\x00"
        assert frame.dlc == 2
        assert frame.is_fd and frame.bitrate_switch
        assert not decode_frame(frame.arbitration_id, bytes(frame.data)).board_timing_valid


def test_killed_process_stops_at_once(jc, listener):
    holder = subprocess.Popen(
        [sys.executable, "-c", LEASE_HOLDER], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        if not select.select([holder.stdout], [], [], 30.0)[0] or holder.stdout.readline().strip() != "READY":
            holder.kill()
            pytest.fail(f"the lease holder did not start: {holder.communicate()[1]}")
        time.sleep(2.0 * HEARTBEAT_RENEW_S + 0.5)
        _require_frames(listener.stamps(), 4)

        killed_at = time.time()
        holder.kill()
        holder.wait(timeout=5.0)
        time.sleep(2.0)
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait()
        holder.stdout.close()
        holder.stderr.close()

    after_kill = [stamp - killed_at for stamp in listener.stamps() if stamp >= killed_at]
    listener.assert_still_hearing(jc)
    late = [seconds for seconds in after_kill if seconds > 0.6]
    assert not late, f"frames {late} s after the process was killed: {after_kill}"


def test_a_listener_that_has_died_is_noticed(jc):
    # What the check above is for: every test that asserts silence would pass with this listener.
    listener = FrameListener()
    try:
        listener._bus.shutdown()  # its next recv raises
        listener._thread.join(timeout=2.0)

        assert listener.error is not None
        with pytest.raises(AssertionError, match="the listener died"):
            listener.assert_still_hearing(jc)
    finally:
        listener.close()
