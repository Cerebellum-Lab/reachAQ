"""Operator actions shared by the GUI's buttons and the local API, so both act and refuse alike."""

import threading
import weakref
from contextlib import contextmanager
from typing import Callable, Iterator, List, Optional
from uuid import UUID

from reachaq.core.logging import get_verbose_logger
from reachaq.app.model.app_model_status import AppModelStatus, SessionRecordingStatus

logger = get_verbose_logger(__name__)

#: One hardware refresh at a time, whether the GUI or the local API asked for it.
_refresh_lock = threading.Lock()
#: Edit DAQ Ports' NI-DAQ discovery (the GUI's), which a refresh must not run beside.
_nidaq_discovery_lock = threading.Lock()
#: Called with True when a refresh starts and False when it ends, on the refreshing thread:
#: the GUI follows a refresh the local API started. Held weakly, so a window that is gone
#: is not called.
_refresh_listeners: List[weakref.WeakMethod] = []

REFRESH_IN_PROGRESS = "Hardware refresh already in progress"
NIDAQ_DISCOVERY_IN_PROGRESS = "NI-DAQ discovery is already in progress"


def refresh_in_progress() -> bool:
    """A hardware refresh is running (refresh_hardware), from the GUI or the local API."""
    return _refresh_lock.locked()


def add_refresh_listener(listener: Callable[[bool], None]) -> None:
    """`listener` is a bound method; it is held weakly."""
    _refresh_listeners.append(weakref.WeakMethod(listener))


def remove_refresh_listener(listener: Callable[[bool], None]) -> None:
    _refresh_listeners[:] = [ref for ref in _refresh_listeners if ref() not in (None, listener)]


def _notify_refresh(running: bool) -> None:
    for ref in tuple(_refresh_listeners):
        listener = ref()
        if listener is None:
            continue
        try:
            listener(running)
        except Exception:
            logger.exception("hardware refresh listener failed")


def begin_nidaq_discovery() -> Optional[str]:
    """Take the hold Edit DAQ Ports keeps while it discovers NI-DAQ devices (a refresh is refused
    meanwhile), or say why not: a discovery or a refresh already running. Taken on the GUI
    thread before the discovery thread starts, so a local API refresh cannot slip in between;
    end_nidaq_discovery gives it back. Each side takes its own lock before checking the
    other's, so a refresh and a discovery never both go ahead."""
    if not _nidaq_discovery_lock.acquire(blocking=False):
        return NIDAQ_DISCOVERY_IN_PROGRESS
    if _refresh_lock.locked():
        _nidaq_discovery_lock.release()
        return REFRESH_IN_PROGRESS
    return None


def end_nidaq_discovery() -> None:
    _nidaq_discovery_lock.release()


@contextmanager
def nidaq_discovery() -> Iterator[None]:
    """begin_nidaq_discovery and end_nidaq_discovery around a block; RuntimeError when refused."""
    refusal = begin_nidaq_discovery()
    if refusal is not None:
        raise RuntimeError(refusal)
    try:
        yield
    finally:
        end_nidaq_discovery()


def nidaq_discovery_in_progress() -> bool:
    return _nidaq_discovery_lock.locked()


def manual_command_refusal(app_model) -> Optional[str]:
    """Why Hardware Control's manual commands (Home, Set, the Compound Move buttons) are
    unavailable now, or None: the panel's own rule. They need the board connected, its
    connect finished (configured and homed), a firmware that accepts commands, and no
    command still in flight. STOP is never refused."""
    hardware = app_model.hardware
    if not hardware.pellet_version:
        return "the pellet board is not connected"
    if not hardware.pellet_ready:
        return "the pellet board is still connecting (configuring and homing)"
    if not hardware.pellet_commands_allowed:
        return "the pellet board's firmware does not accept commands; see Hardware Status"
    if hardware.pending_tokens:
        return "a pellet command is still running; wait for it (reachaq-ctl status shows pendingTokens)"
    return None


def stage_home(app_model) -> Optional[UUID]:
    """Hardware Control ▸ Home: after a stop (ESTOP) only the operator's home releases the
    board's latch (home_after_estop); otherwise the pellet machine's forced home. The token
    of the command sent, or None when it was refused (the reason is logged)."""
    hardware = app_model.hardware
    if hardware.estop_active:
        return hardware.home_after_estop()
    return app_model.behavior.system_machine.pellet.move_home(force=True)


def hardware_refresh_refusal(app_model) -> Optional[str]:
    """Why Refresh Hardware cannot run now, or None. While acquisition runs it retries the
    failed subsystems, which is refused during recording or analysis; otherwise it rebinds
    all hardware, which needs System Mode Idle."""
    if _refresh_lock.locked():
        return REFRESH_IN_PROGRESS
    if _nidaq_discovery_lock.locked():
        return NIDAQ_DISCOVERY_IN_PROGRESS
    if app_model.acquisition_started:
        if app_model.session_recording_status is not SessionRecordingStatus.READY:
            return "Hardware retry is unavailable during recording or analysis"
        return None
    if app_model.status != AppModelStatus.IDLE:
        return "Hardware refresh is unavailable while System Mode is changing"
    return None


def refresh_hardware(app_model) -> str:
    """Refresh Hardware: retry the failed subsystems while acquisition runs, else rebind all
    hardware. Returns the message the GUI shows. Call hardware_refresh_refusal first; a
    refresh already running raises RuntimeError(REFRESH_IN_PROGRESS), and one beside an
    NI-DAQ discovery RuntimeError(NIDAQ_DISCOVERY_IN_PROGRESS). The listeners hear its start
    and end."""
    if not _refresh_lock.acquire(blocking=False):
        raise RuntimeError(REFRESH_IN_PROGRESS)
    try:
        if _nidaq_discovery_lock.locked():
            raise RuntimeError(NIDAQ_DISCOVERY_IN_PROGRESS)
        _notify_refresh(True)
        try:
            if app_model.acquisition_started:
                return app_model.retry_failed_subsystems()
            return app_model.refresh_hardware_bindings()
        finally:
            _notify_refresh(False)
    finally:
        _refresh_lock.release()
