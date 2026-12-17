# process pool usage for live inference 3d-triangulation
import dataclasses
import sys
import functools
import math
import multiprocessing.managers
import queue
import signal
import logging.config
import time
from typing import Optional, Union, Dict, List, Tuple, Sequence

from reachaq.core import get_perf_now
from reachaq.core.logging import (
    get_verbose_logger,
    setup_logging,
    install_log_exception_hook,
    make_log_dict_config,
)
from reachaq.core.multiproc import pool_init, get_mp_ctx
from reachaq.inference import PoseAlgorithm, InferenceMonitorDataMsg


logger = get_verbose_logger(__name__)

# Poses in a row one worker fails on before the application is told.
FAILED_POSES_BEFORE_REPORT = 3
# Between two tracebacks, and two reports, of poses that keep failing.
FAILED_POSES_REPORT_DELAY = 30.0


class LivePoseResultProcessWorker(multiprocessing.Process):
    """Dedicated process worker, with "is_ready" event handling,
    This is necessary since the start of a new worker takes up to ~3-4-5 seconds sometimes, depending on system load.
    And during that start/import time you don't want to use the new worker yet.
    Or else it would delay the live data stream of that amount of time.
    """

    def __init__(
        self,
        *,
        pose_algo: PoseAlgorithm,
        monitored_parts_offsets: List[Tuple[str, str]],
        input_q: multiprocessing.Queue,
        output_q: multiprocessing.Queue,
        camera_names: Sequence[str],
        generation: int,
        log_config: Optional[Dict] = None,
    ):
        super().__init__(name="LivePoseProcess", daemon=True)
        self._log_dict_config = make_log_dict_config() if log_config is None else log_config
        mp_ctx = get_mp_ctx()
        self._is_ready_event = mp_ctx.Event()
        self._stop_requested = mp_ctx.Event()
        self._stop_request_perf_c = math.nan
        self._input_q = input_q
        self._pose_algo = pose_algo
        self._monitored_parts_offsets = monitored_parts_offsets
        self._output_q = output_q
        # The live queue's cameras in queue order: slot i of every batch is camera_names[i].
        self._camera_names = tuple(camera_names)
        self._camera_count = len(self._camera_names)
        self._generation = generation

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def pose_algo(self) -> PoseAlgorithm:
        return self._pose_algo

    def is_ready(self):
        return self._is_ready_event.is_set()

    def request_stop(self):
        if self.is_alive():
            logger.debug("requesting stop to %s", self)
            self._stop_requested.set()
            self._stop_request_perf_c = get_perf_now()
        else:
            self.join(0)  # just to ensure collect the exit code
            logger.verbose("worker already stopped: %s", self)

    def get_stop_request_age(self) -> float:
        return get_perf_now() - self._stop_request_perf_c

    def _interrupted(self, sig, frame):
        self._stop_requested.set()

    def run(self):
        signal.signal(signal.SIGINT, self._interrupted)
        log_dict_config = self._log_dict_config
        if log_dict_config is None:
            setup_logging(logger_level=logging.DEBUG)
        else:
            logging.config.dictConfig(log_dict_config)
            install_log_exception_hook()
        # logging.getLogger("reachaq").setLevel(logging.DEBUG)
        warn_full = False
        count_processed = 0
        count_out_full = 0
        count_failed = failed_in_a_row = 0
        p_next_log_failure = p_next_report_failure = -math.inf
        log_every_delay = 60
        p_next_log_info = time.perf_counter() + log_every_delay
        logger.verbose("setting ready to work")
        self._is_ready_event.set()
        while True:
            if self._stop_requested.is_set():
                break
            p_now = time.perf_counter()
            if p_now > p_next_log_info:
                logger.debug("%.2f / sec tot=%s out_full=%s failed=%s",
                             count_processed / log_every_delay, count_processed, count_out_full,
                             count_failed)
                count_processed = count_out_full = count_failed = 0
                p_next_log_info = p_now + log_every_delay
            try:
                payload = self._input_q.get(timeout=0.1)
            except queue.Empty:
                continue
            received = time.perf_counter()
            if len(payload) == 2:
                # Compatibility with callers/tests that predate source-frame
                # propagation. New monitor processes always send four items.
                pose_data, seq_nr = payload
                source_frame_ids = source_frame_perf_times = ()
            elif len(payload) == 3:
                pose_data, seq_nr, source_frame_ids = payload
                source_frame_perf_times = ()
            else:
                pose_data, seq_nr, source_frame_ids, source_frame_perf_times = payload
            count_processed += 1
            try:
                rsp = self._pose_algo.process(
                    pose_data,
                    pairs_3d_offsets=self._monitored_parts_offsets,
                    sequence=seq_nr,
                    camera_count=self._camera_count,
                    camera_names=self._camera_names,
                )
                rsp = dataclasses.replace(
                    rsp,
                    source_frame_ids=tuple(
                        tuple(int(frame_id) for frame_id in camera_ids)
                        for camera_ids in source_frame_ids
                    ),
                    source_frame_perf_times=tuple(
                        tuple(float(frame_perf) for frame_perf in camera_perf)
                        for camera_perf in source_frame_perf_times
                    ),
                    # The latency record: when this worker took the pose, and when
                    # it hands the result on (perf_c already marks triangulation).
                    live_recv_perf_c=received,
                    live_put_perf_c=time.perf_counter(),
                )
            except Exception as err:
                # One pose without a result. Raised out of here it would end the worker,
                # and the next one would end the same way on the same cause.
                count_failed += 1
                failed_in_a_row += 1
                if received >= p_next_log_failure:
                    p_next_log_failure = received + FAILED_POSES_REPORT_DELAY
                    logger.exception("live pose %s failed (%s in a row)", seq_nr, failed_in_a_row)
                if failed_in_a_row >= FAILED_POSES_BEFORE_REPORT and received >= p_next_report_failure:
                    try:
                        self._output_q.put((
                            InferenceMonitorDataMsg.LIVE_POSE_RESULTS_FAILED,
                            ((f"{type(err).__name__}: {err}",), {}),
                        ), block=False)
                    except queue.Full:
                        pass  # again with the next failure
                    else:
                        p_next_report_failure = received + FAILED_POSES_REPORT_DELAY
                continue
            failed_in_a_row = 0
            data = (
                InferenceMonitorDataMsg.POSE_RESULT_READY,  # cmd
                ((rsp,), None)  # args, kwargs
            )
            try:
                self._output_q.put(data, block=False)
            except queue.Full:
                count_out_full += 1
                if not warn_full:
                    warn_full = True
                    logger.warning("output queue full")
            else:
                if warn_full:
                    logger.info("recovered from output queue full. count=%s", count_out_full)
                    count_out_full = 0
                    warn_full = False
        logger.debug("exiting")
