import functools
import logging
import queue
import threading
import math
import time
from functools import partial
from queue import Queue, Empty
from threading import Thread
from typing import Callable, Union, Any, Optional, Protocol

from reachaq.core.logging import get_verbose_logger
from ..observable_object import ObservableObject

from .system_status_message import SystemStatusMessageKind

logger = get_verbose_logger(__name__)

TERMINATE = -1001



class AckReceivedHandlerT(Protocol):

    def __call__(self, token: str, *, perf_c: Optional[float]=None):
        """Acknowledge of given token"""


class CommandRefusedHandlerT(Protocol):

    def __call__(self, token: str, *, perf_c: Optional[float]=None, refusal: Any=None):
        """The board refused the command of given token: it ended, and will never be acknowledged"""


class MessageHandler(ObservableObject):
    """
    Base class for handling messages that come from the hardware.  It has two primary purposes.

    The first is to ensure that any middle-management of information or data happens in a separate thread from both the
    hardware interfacing and any downstream consumers without requiring either the hardware code or the downstream code
    to know whether that is taken care of or not - other than knowing to call start() on this object when ready to
    receive messages.

    The second is to insulate downstream consumers from any specifics of the hardware implementation such as how
    commands are acknowledged, what capabilities different versions of the hardware may have, etc.  Subclasses for
    elements such as pellet delivery present properties (with change
    notification), callbacks, and other means of making the data available in a consistent format that downstream
    consumers care about rather than as specifically implemented the hardware.
    """
    FIRMWARE_VERSION_PROPERTY = "firmware_version"

    DEVICE_X_PROPERTY = "device_x"
    DEVICE_Y_PROPERTY = "device_y"
    DEVICE_Z_PROPERTY = "device_z"

    STEPPER_X_PROPERTY = "stepper_x"
    STEPPER_Y_PROPERTY = "stepper_y"
    STEPPER_Z_PROPERTY = "stepper_z"

    LOAD_ARM_ANGLE_PROPERTY = "load_angle"
    COVER_ARM_ANGLE_PROPERTY = "cover_angle"
    STIMULI_PROPERTY = "stimuli"
    CONFIG_PROPERTY = "config"

    COLOR_LED = "color_led"

    # type hints helper:
    # dynamic event:
    ack_received: AckReceivedHandlerT
    command_refused: CommandRefusedHandlerT

    def __init__(self, input_queue: Queue, name: str = "message-handler", event_names=()):
        super().__init__(
            event_names=event_names + ("ack_received", "command_refused", "decoded_message_received"),
        )
        self._input_queue = input_queue
        self._name = name
        self._current_thread = None

    def __del__(self):
        thread = self._current_thread
        if thread is not None:
            self.request_terminate()

    @property
    def input_queue(self) -> Queue:
        return self._input_queue

    def start(self):
        if self._current_thread is None or not self._current_thread.is_alive():
            logger.verbose("Starting system message handler thread")
            self._current_thread = Thread(
                target=self.run, name=self.__class__.__name__,
                daemon=True,  # in case main thread exits: also have the current handler thread to exit
            )
            self._current_thread.start()

    def run(self):
        logger.debug(f"<{self._name}>: entering message event loop")
        q_get = self._input_queue.get
        task_done = self._input_queue.task_done
        tot_read_count = 0
        t_next_check_size = time.perf_counter()
        while True:
            if __debug__:
                tot_read_count += 1
                t_now = time.perf_counter()
                if t_now > t_next_check_size:
                    logger.debug("system message handler input queue: size=%s read=%.1f / s",
                                 self._input_queue.qsize(), tot_read_count / 60)
                    t_next_check_size += 60
                    tot_read_count = 0
            try:
                msg, data = q_get(timeout=0.5)
            except queue.Empty:
                continue
            if msg == TERMINATE:
                task_done()
                break
            #
            try:
                self.decoded_message_received(
                    msg,
                    data,
                    time.perf_counter(),
                    time.time(),
                )
            except Exception as err:
                logger.exception(
                    "Error during decoded_message_received callback: %s",
                    err,
                )
            # Every path below is inside a try: an exception that escaped one
            # ended this thread, and with it every later status, ACK and
            # refusal for the rest of the run (audit B6-04).
            if msg == SystemStatusMessageKind.ACKNOWLEDGE:
                try:
                    tok, perf_c = data
                    self.ack_received(tok, perf_c=perf_c)
                except Exception as err:
                    logger.exception("Error during ack_received callback: %s ; data=%s", err, data)
            elif msg == SystemStatusMessageKind.COMMAND_REFUSED:
                try:
                    tok, perf_c, refusal = data
                    self.command_refused(tok, perf_c=perf_c, refusal=refusal)
                except Exception as err:
                    logger.exception("Error during command_refused callback: %s ; data=%s", err, data)
            elif msg == SystemStatusMessageKind.FIRMWARE_VERSION:
                try:
                    self.property_changed(MessageHandler.FIRMWARE_VERSION_PROPERTY, data, None)
                except Exception as err:
                    logger.exception("Error during firmware_version property change: %s ; data=%s",
                                     err, data)
            else:
                try:
                    self.message_received(msg, data)
                except Exception as err:
                    logger.exception("Error during msg_received callback: msg=%s err=%s ; data=%s",
                                     msg, err, data)
            task_done()
        logger.debug(f"<{self._name}>: exiting message event loop")

    def request_terminate(self):
        """
        Sends a termination request to the device reader queue.  The thread may have not yet terminated when this call
        returns.
        """
        if self._input_queue is not None:
            self._input_queue.put((TERMINATE, None))

    def wait_terminated(self, *, timeout: float=3):
        """Wait up to `timeout` for the thread to end, then drop what is left in its queue.

        Bounded: a thread still busy after `timeout` (a slow callback) keeps
        its queue and is not waited for. The queue.join() that used to follow
        had no timeout, and hung app close after the thread had died with a
        message in hand (audit B6-04).
        """
        thread = self._current_thread
        queue = self._input_queue
        if thread is not None:
            self._current_thread = None
            thread.join(timeout)
            if thread.is_alive():
                logger.warning("message handler thread still alive after %.1f s; not waiting for it", timeout)
                self._input_queue = None
                return
        if queue is not None:
            self._input_queue = None
            while not queue.empty():
                try:
                    obj = queue.get_nowait()
                except Empty:
                    break
                logger.warning("drop unhandled %s ; %s", type(obj), obj)
                queue.task_done()

    def message_received(self, msg, _data):
        pass
