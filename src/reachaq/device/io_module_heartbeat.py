"""A lease on one IO module's heartbeat: the kernel sends the HEARTBEATs, and they stop unless renewed.

The firmware switches every power output off 2 s after the last HEARTBEAT it saw. The frames
therefore must not depend on a Python thread, which a stall, a GC pause or a crash would stop
without anyone noticing at the board for 2 s. They come from a SocketCAN BCM task instead:
the kernel times them, gives them a finite duration, and drops the task when the BCM socket
closes, which the kernel does when the process dies, however it dies.

The caller renews the lease (``HEARTBEAT_RENEW_S``, well inside ``HEARTBEAT_LEASE_S``). A
caller that stalls stops renewing, and the frames stop by themselves at the end of the lease.
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

from .io_module_protocol import BROADCAST_ADDRESS, HEARTBEAT_LEASE_S, HEARTBEAT_PERIOD_S, check_lease_timing

if TYPE_CHECKING:
    from .socketcan_jerrycan import SocketCanJerryCAN

logger = logging.getLogger(__name__)


class HeartbeatLease:
    """The lease on the heartbeat to one IO module.

    ``start``, ``renew`` and ``stop`` may be called from different threads. They share one
    lock, so a ``renew`` that is racing a ``stop`` cannot set the kernel's task going again
    after it was stopped.
    """

    def __init__(self, jc: "SocketCanJerryCAN", address: int, *,
                 period_s: float = HEARTBEAT_PERIOD_S, lease_s: float = HEARTBEAT_LEASE_S):
        if address == BROADCAST_ADDRESS:
            raise ValueError("a heartbeat lease is unicast: it is one module's, and a broadcast would be every module's")
        check_lease_timing(period_s, lease_s)
        self._jc = jc
        self.address = address
        self.period_s = period_s
        self.lease_s = lease_s
        self._lock = threading.Lock()
        self._task = None

    @property
    def active(self) -> bool:
        """True from ``start`` until ``stop``. A lease that nobody renews stays active here
        after the kernel has stopped sending."""
        return self._task is not None

    def start(self) -> None:
        """Start the kernel sending HEARTBEATs to the module: the first one at once, then one
        every ``period_s`` for ``lease_s``. On a lease that is already active this is a
        ``renew``. Raises when the transport cannot start the task."""
        with self._lock:
            if self._task is not None:
                self._task.start()
                return
            self._task = self._jc.start_heartbeat_task(self.address, self.period_s, self.lease_s)

    def renew(self) -> None:
        """Start the lease's ``lease_s`` over, with the same frame. Does nothing on a lease
        that is not active, so it never brings back one that was stopped.

        This is ``task.start()``, not ``modify_data``: ``modify_data`` re-issues the BCM's
        ``TX_SETUP`` for the frame's data only and leaves the countdown running, so a lease
        renewed by it would still run out (``io_module_bcm_canbus_test`` shows it does).
        ``start`` re-issues it with the timer flags, which sets the countdown again.

        Raises only on a closed socket or an interface that is no longer registered. With the
        interface down or the controller off the bus it returns normally and no frame leaves
        (kernel ``bcm.c``), so the host learns of that from the module going silent, not from here.
        """
        with self._lock:
            if self._task is not None:
                self._task.start()

    def stop(self) -> None:
        """Delete the kernel's task, so no more HEARTBEATs are sent. Never raises.

        If the task cannot be deleted it is dropped and its BCM socket closed: the kernel
        removes a socket's tasks when it closes, so the heartbeats stop either way. The
        socket is shared by every lease on this transport, so those stop too.
        """
        with self._lock:
            task, self._task = self._task, None
            if task is None:
                return
            try:
                task.stop()
            except Exception as exc:  # python-can raises CanOperationError, not OSError
                logger.warning("Could not stop the heartbeat to node %s (%s); closing its BCM socket",
                               self.address, exc)
                try:
                    task.bcm_socket.close()
                except (AttributeError, OSError) as close_exc:
                    logger.warning("Could not close the BCM socket of the heartbeat to node %s: %s",
                                   self.address, close_exc)
