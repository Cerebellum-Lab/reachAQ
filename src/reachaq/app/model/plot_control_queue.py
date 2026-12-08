"""The control queue between a plot facade and its worker process."""


def new_control_queue(mp_ctx):
    control_queue = mp_ctx.Queue()
    # When the worker died with messages unread, release_control_queue() breaks the pipe
    # to free the feeder thread. That is expected: end the thread without a traceback.
    control_queue._ignore_epipe = True
    return control_queue


def release_control_queue(control_queue, timeout: float = 0.5) -> None:
    """Close the parent's end of the queue, in bounded time even when nobody reads it.

    Queue.join_thread() is not bounded: the feeder thread may be blocked writing to a
    full pipe. The parent's own read end is what keeps that pipe open once the worker is
    gone, so close it first; the blocked write then fails and the thread ends. This must
    come before Queue.close(), after which the feeder closes the read end itself.

    If the worker survived its terminate(), it still holds a read end and the feeder may
    stay blocked. It is a daemon thread and the exit-time join is cancelled, so this
    costs one descriptor and never a hang.
    """
    control_queue.cancel_join_thread()
    control_queue._reader.close()
    control_queue.close()
    feeder = control_queue._thread
    if feeder is not None:
        feeder.join(timeout)
    if feeder is None or not feeder.is_alive():
        control_queue._writer.close()  # the feeder leaves it open when the pipe broke
