import ctypes
import math
import logging
import multiprocessing
import threading
import time

from multiprocessing import RawArray, Value
from multiprocessing import synchronize
from multiprocessing.context import BaseContext
from typing import Tuple, List, Optional

import numpy

from reachaq.core.logging import get_verbose_logger
from reachaq.core.frame_index import FrameIndexCategory
from reachaq.core.fixed_array_queue import BufferResult
from reachaq.core.multiproc import get_mp_ctx

logger = get_verbose_logger(__name__)


class FixedArrayMultiQueue:
    """
    Alternative to multiprocessing.Queue.

    FixedArrayMultiQueue is an alternative to multiprocessing.Queue that
    * Explicitly queues batches of 2D data from one or more sources
    * Pre-allocates RawArray instances to hold the data for performance

    The class does not share the exact put/get_xyz interface of the standard Queue classes as it is not a drop-in
    replacement for Queue in terms of behavior.
    """
    def __init__(self,
                 depth: int,
                 cam_count: int,
                 frames_per_camera: int,
                 shape: Tuple[int, int],
                 *,
                 primary: int = 0,
                 name: str="noname",
                 mp_ctx: Optional[BaseContext] = None,
                 ):
        """
        :param depth: queue length before discarding old data if consumers can not keep up
        :param cam_count: number of sources (e.g., cameras) providing 2D data (frames)
        :param frames_per_camera: number of frames per source
        :param shape: size of each frame
        :param primary: indicates which source (index) defines when frames_per_camera is met and a buffer rotates
        """
        if mp_ctx is None:
            mp_ctx = get_mp_ctx()

        self._name = name
        self._barrier = mp_ctx.Barrier(cam_count)
        # How many end-of-recording hand-offs each camera has reached, and the
        # latest one the cameras gave up waiting for: see pad_to_batch_size.
        self._hand_off_lock = mp_ctx.Lock()
        self._hand_offs = mp_ctx.RawArray(ctypes.c_int64, cam_count)
        self._abandoned_hand_off = mp_ctx.RawValue(ctypes.c_int64, 0)
        # indexing: [buffer][camera][batch_frame]
        self._buffers: List[List[List[RawArray]]] = []

        self._depth = depth
        self._cam_count = cam_count
        self._frames_per_camera = frames_per_camera
        self._primary = primary

        # writers:
        self._buffer_index = [0] * self._cam_count
        self._batch_index = [0] * self._cam_count

        # reader: one position per camera, since a camera's frame can be skipped
        # on its own (see _unpaired_heads).
        self._read_index = [0] * self._cam_count
        self._read_sem_acquired = [False] * self._cam_count

        self._shape = shape
        self._byte_count = shape[0] * shape[1]  # 1 frame byte count, no RGB, only 8-bit gray.

        self._buff_views = []
        for idx in range(self._depth):
            buffer = []
            view = []
            for cdx in range(self._cam_count):
                cam_buffer = []
                cam_view = []
                for bdx in range(self._frames_per_camera):
                    # TODO: could use a single rawarray per camera
                    cam_buffer.append(mp_ctx.RawArray(ctypes.c_ubyte, self._byte_count))
                buffer.append(cam_buffer)
                view.append(cam_view)

            self._buffers.append(buffer)
            self._buff_views.append(view)

        # "free" buckets:
        self._sem_free = [mp_ctx.Semaphore(self._depth) for _ in range(self._cam_count)]
        # "busy" buckets:
        self._sem_busy = [mp_ctx.Semaphore(0) for _ in range(self._cam_count)]

        self._cams_tot_frames = [
            mp_ctx.Value(ctypes.c_int64)
            for _ in range(self._cam_count)
        ]

        # a single shared array for all frames indices of all cameras:
        self._frame_indices = mp_ctx.RawArray(ctypes.c_int64, self._depth * self._frames_per_camera * self._cam_count)
        # The host clock time of each frame, carried beside its index. It is
        # fitted to host arrival (spinnaker_cam._capture), not to exposure.
        #
        # Without this the consumer knows WHICH frames it has but not WHEN they
        # arrived, so it can time its own work and nothing else. Arrival to
        # result needs the frame's time to travel with it. perf_counter is the
        # same monotonic clock in every process on both platforms, so the two
        # ends are directly comparable. NaN means the writer supplied nothing.
        self._frame_perf_c = mp_ctx.RawArray(
            ctypes.c_double, self._depth * self._frames_per_camera * self._cam_count)
        # The camera's own frame id for each slot, which names the exposure: the
        # secondary is triggered by the primary, so both cameras give the same
        # trigger the same id. The reader pairs the cameras by it - see
        # _unpaired_heads. -1 means the writer supplied none.
        self._frame_ids = mp_ctx.RawArray(
            ctypes.c_int64, self._depth * self._frames_per_camera * self._cam_count)

        # The moment each frame was written into its slot, for the latency
        # record's queue stage. The record names a pose's exposure by
        # _frame_ids above rather than by the recording-relative index, which
        # is -1 outside a recording.
        self._put_perf_c = mp_ctx.RawArray(
            ctypes.c_double, self._depth * self._frames_per_camera * self._cam_count)

        # Set once nothing will read this queue again. Frames go in with
        # block=False, but the end-of-recording marker and its padding block
        # for a free slot, and with the reader gone none is ever freed: on the
        # rig every Stop after a pose crash waited 5 s per camera - the camera
        # watchdog's own threshold - and then raised out of the capture loop.
        self._consumer_closed = mp_ctx.RawValue(ctypes.c_bool, False)

        self._frame_indexing: List[int] = list(numpy.repeat(range(self._frames_per_camera), self._cam_count))
        self._camera_indexing: List[int] = list(numpy.tile(range(self._cam_count), self._frames_per_camera))

        self._next_counts_log_time = time.perf_counter()
        self._overflow_count = 0
        self._put_count = 0

    def __str__(self):
        return f"{self.__class__.__name__}({self._name!r})"

    @property
    def depth(self):
        return self._depth

    @property
    def camera_count(self):
        return self._cam_count

    @property
    def frames_per_camera(self):
        return self._frames_per_camera

    @property
    def batch_size(self):
        return self.camera_count * self.frames_per_camera

    @property
    def shape(self):
        return self._shape

    @property
    def buffer_index(self) -> int:
        return self._buffer_index[0]

    @property
    def consumer_closed(self) -> bool:
        return bool(self._consumer_closed.value)

    def close_consumer(self) -> None:
        """Tell the writers nothing reads this queue any more.

        Markers and padding are then not put at all: they only mean something
        to a reader, and waiting for a slot that no reader will free only
        stalls the writer. Frames are unaffected - they never wait.
        """
        self._consumer_closed.value = True

    def set_cam_tot_frames(self, cam_idx: int, tot_frames: int):
        """Set the total nbr of frames for cam_idx for eventual sync between camera writers"""
        self._cams_tot_frames[cam_idx].value = tot_frames

    def pad_to_batch_size(self, cam_idx: int, empty_frame, cnt_net_q_put, *, timeout: float=10) -> bool:
        """Pad the queue so that all the cams are on same bucket, and the start of it.

        Every camera calls this once per Stop, before its end-of-recording
        marker, and the cameras meet at the barrier to compare counts. Returns
        False, with the late camera logged, when they did not all meet within
        `timeout`; nothing is padded then, and the caller still puts its marker.

        A camera that arrived after the timeout used to leave the barrier
        broken for good, so every later Stop raised at once and no recording in
        that run told live inference it had ended (audit B6-01). Now the
        cameras that gave up reset it, and record that hand-off as abandoned: a
        camera reaching an abandoned hand-off late hands off at once rather than
        waiting another `timeout` for cameras that have already gone on.
        """
        with self._hand_off_lock:
            hand_off = self._hand_offs[cam_idx] + 1
            abandoned = self._abandoned_hand_off.value
            self._hand_offs[cam_idx] = max(hand_off, abandoned)
        if hand_off <= abandoned:
            logger.error("%s: camera %s reached the end-of-recording hand-off late, after the other "
                         "cameras stopped waiting for it; its frames were not padded", self, cam_idx)
            return False
        try:
            self._meet_and_pad(cam_idx, empty_frame, cnt_net_q_put, timeout)
        except threading.BrokenBarrierError:
            self._abandon_hand_off(cam_idx, timeout)
            return False
        return True

    def _abandon_hand_off(self, cam_idx: int, timeout: float) -> None:
        """Give up this Stop's meeting, name the cameras that missed it, and reset the barrier."""
        with self._hand_off_lock:
            reached = list(self._hand_offs)
            latest = max(reached)
            self._abandoned_hand_off.value = max(self._abandoned_hand_off.value, latest)
            # Level with the others, should this camera have missed an earlier hand-off.
            self._hand_offs[cam_idx] = latest
        late = [camera for camera, count in enumerate(reached) if count < latest]
        # The other waiters raised as this one did; reset() waits for them to
        # leave before the barrier takes new arrivals.
        self._barrier.reset()
        if late:
            logger.error("%s: camera %s late to the end-of-recording hand-off; camera %s stopped "
                         "waiting after %.1f s and handed off without padding",
                         self, ", ".join(map(str, late)), cam_idx, timeout)
        else:
            logger.error("%s: the cameras did not all meet at the end-of-recording hand-off within "
                         "%.1f s; camera %s handed off without padding", self, timeout, cam_idx)

    def _meet_and_pad(self, cam_idx: int, empty_frame, cnt_net_q_put, timeout: float) -> None:
        barrier_wait = self._barrier.wait
        #
        p_before = time.perf_counter()
        barrier_wait(timeout=timeout)
        p_now = time.perf_counter()
        timeout -= p_now - p_before
        # set the tot_frames in different sync_barrier session than the next get_cam_missing_frames
        self.set_cam_tot_frames(cam_idx, cnt_net_q_put)
        p_before = p_now
        barrier_wait(timeout=timeout)
        p_now = time.perf_counter()
        timeout -= p_now - p_before
        missing = self.get_cam_missing_frames(cam_idx)
        p_before = p_now
        barrier_wait(timeout=timeout)
        logger.verbose("padding %s frames (put=%s) to sync with others writers",
                     missing, cnt_net_q_put)
        if self.consumer_closed:
            # After the barriers, so every writer still meets the others there.
            logger.info("%s: nothing reads this queue; not padding %s frame(s)", self, missing)
            return
        for _ in range(missing):
            p_now = time.perf_counter()
            timeout -= p_now - p_before
            p_before = p_now
            self.put_block(empty_frame, cam_idx, FrameIndexCategory.PADDING,
                           timeout=timeout)

    def get_cam_missing_frames(self, cam_idx: int) -> int:
        """Returns the number of missing frame for camera idx,
        to fill in the batch up to the max camera writer"""
        tot_puts = [self._cams_tot_frames[cdx].value for cdx in range(self._cam_count)]
        max_tot_put = max(tot_puts)
        reminder_max = max_tot_put % self._frames_per_camera
        missing_max = (self._frames_per_camera - reminder_max) % self._frames_per_camera
        max_tot_put += missing_max
        res = max_tot_put - tot_puts[cam_idx]
        logger.debug("get_cam_missing_frames(%s): res=%s tot_puts=%s", cam_idx, res, tot_puts)
        return res

    def _frame_id_view(self) -> numpy.ndarray:
        return numpy.frombuffer(
            memoryview(self._frame_ids).cast("B"), "int64", len(self._frame_ids)
        ).reshape((self._cam_count, self._depth, self._frames_per_camera))

    def put_block(self, content: numpy.ndarray, camera: int, frame_idx: int, *, timeout: float=10):
        if self.put(content, camera, frame_idx, timeout=timeout) != BufferResult.Ok:
            raise RuntimeError(f"Timeout waiting space in queue for cam-{camera}")

    def put(self, content: numpy.ndarray, camera: int, frame_idx: Optional[int],
            *, block=True, timeout=0.01,
            frame_perf_c: Optional[float] = None,
            frame_id: Optional[int] = None) -> BufferResult:
        batch_index = self._batch_index[camera]  # 0 ... up to frames per camera - 1
        if batch_index == 0:
            if not self._sem_free[camera].acquire(block, timeout):
                return BufferResult.Overflow
        buffer_index = self._buffer_index[camera]  # 0 ... up to depth - 1
        cur_view = memoryview(self._buffers[buffer_index][camera][batch_index]).cast("B")
        # reshape does not copy if not necessary
        cur_view[:] = content.reshape(-1)
        # No index is a plain live frame (-1, ONLINE_NO_RECORDING): the slot must
        # not keep a previous frame's EOF or PADDING category.
        b = numpy.frombuffer(
            memoryview(self._frame_indices).cast("B"), "int64", len(self._frame_indices)
        ).reshape((self._cam_count, self._depth, self._frames_per_camera))[camera]
        b[buffer_index][batch_index] = -1 if frame_idx is None else frame_idx
        stamps = numpy.frombuffer(
            memoryview(self._frame_perf_c).cast("B"), "float64",
            len(self._frame_perf_c)
        ).reshape((self._cam_count, self._depth, self._frames_per_camera))[camera]
        stamps[buffer_index][batch_index] = (
            math.nan if frame_perf_c is None else frame_perf_c)
        self._frame_id_view()[camera][buffer_index][batch_index] = (
            -1 if frame_id is None else frame_id)
        put_stamps = numpy.frombuffer(
            memoryview(self._put_perf_c).cast("B"), "float64", len(self._put_perf_c)
        ).reshape((self._cam_count, self._depth, self._frames_per_camera))[camera]
        put_stamps[buffer_index][batch_index] = time.perf_counter()
        self._put_count += 1
        #
        batch_index = self._batch_index[camera] = (batch_index + 1) % self._frames_per_camera
        if batch_index == 0:
            self._sem_busy[camera].release()
            self._buffer_index[camera] = (1 + buffer_index) % self._depth

        return BufferResult.Ok  # if not is_overflow else BufferResult.Overflow

    def get_output(self, output: numpy.ndarray, frames_indices: Optional[numpy.ndarray] = None, *, timeout: float=0.01,
                   frames_perf_c: Optional[numpy.ndarray] = None,
                   cam_frame_ids: Optional[numpy.ndarray] = None,
                   put_perf_c: Optional[numpy.ndarray] = None) -> bool:
        """Get the next available "output" : i.e: 1 batch of frames_per_camera * nbr_cameras"""
        while True:
            for cdx in range(self._cam_count):
                if not self._read_sem_acquired[cdx]:
                    p0 = time.perf_counter()
                    if not self._sem_busy[cdx].acquire(timeout=timeout):
                        return False
                    p1 = time.perf_counter()
                    timeout -= p1 - p0
                    self._read_sem_acquired[cdx] = True
            unpaired = self._unpaired_heads()
            if not unpaired:
                break
            # No other camera can match these frames: hand their slots back to
            # the writers and wait for each camera's next frame instead.
            for cdx in unpaired:
                self._read_index[cdx] = (self._read_index[cdx] + 1) % self._depth
                self._read_sem_acquired[cdx] = False
                self._sem_free[cdx].release()
        read_idx = self._read_index
        cameras = list(range(self._cam_count))
        for idx, cdx in enumerate(self._camera_indexing):  # cdx: 0 1 0 1 0 1 0 1
            v = numpy.frombuffer(
                self._buffers[read_idx[cdx]][cdx][self._frame_indexing[idx]], "uint8", self._byte_count
            ).reshape(self.shape)
            # NB: current predict model expects an RGB frame,
            # we have so to copy 3 times the current gray image/frame into the 3 planes:
            # for fn in range(3):
            #     output[idx, :, :, fn] = v
            # we do that after releasing the sema free below
            output[idx, :, :, 0] = v

        if frames_indices is not None:
            # copy frames indices
            frames_indices[:, :] = numpy.frombuffer(
                memoryview(self._frame_indices).cast("B"), "int64", len(self._frame_indices)
            ).reshape(
                (self._cam_count, self._depth, self._frames_per_camera)
            )[cameras, read_idx, :]

        if frames_perf_c is not None:
            frames_perf_c[:, :] = numpy.frombuffer(
                memoryview(self._frame_perf_c).cast("B"), "float64",
                len(self._frame_perf_c)
            ).reshape(
                (self._cam_count, self._depth, self._frames_per_camera)
            )[cameras, read_idx, :]

        if cam_frame_ids is not None:
            cam_frame_ids[:, :] = self._frame_id_view()[cameras, read_idx, :]

        if put_perf_c is not None:
            put_perf_c[:, :] = numpy.frombuffer(
                memoryview(self._put_perf_c).cast("B"), "float64",
                len(self._put_perf_c)
            ).reshape(
                (self._cam_count, self._depth, self._frames_per_camera)
            )[cameras, read_idx, :]

        # put back the used/copied bucket as free:
        for cdx in range(self._cam_count):
            self._sem_free[cdx].release()
            self._read_sem_acquired[cdx] = False

        # make the copy for rgb after having released sema_free
        for idx, cdx in enumerate(self._camera_indexing):
            for fn in (1, 2):
                output[idx, :, :, fn] = output[idx, :, :, 0]

        # don't forget to:
        for cdx in cameras:
            self._read_index[cdx] = (read_idx[cdx] + 1) % self._depth
        return True

    def _unpaired_heads(self) -> List[int]:
        """The cameras whose next frame no other camera can match.

        Each camera's ring fills and drains on its own: the capture loops put
        with block=False, so a full ring drops that camera's frame alone, and a
        frame a camera never received is simply absent from its ring. Paired by
        slot position, one camera holding a frame the others lacked shifted
        every later batch by a frame - left N+1 beside right N - until the rings
        next refilled.

        A ring holds its frames in order, so a head older than another camera's
        head can never be matched. The end-of-recording marker sorts after
        every frame, so frames still ahead of it are skipped and it arrives as
        one batch; padding, which only evens out the writers' counts, sorts
        before every frame and so is never paired with one. Without a frame id
        from every camera, or with several frames per camera, where a skew
        would sit inside a batch, pairing stays positional.
        """
        if self._frames_per_camera != 1:
            return []
        categories = numpy.frombuffer(
            memoryview(self._frame_indices).cast("B"), "int64", len(self._frame_indices)
        ).reshape((self._cam_count, self._depth, self._frames_per_camera))
        frame_ids = self._frame_id_view()
        keys = []
        for cdx in range(self._cam_count):
            head = self._read_index[cdx]
            if categories[cdx, head, 0] == FrameIndexCategory.EOF_RECORDING:
                keys.append(math.inf)
            elif categories[cdx, head, 0] == FrameIndexCategory.PADDING:
                keys.append(-math.inf)
            elif frame_ids[cdx, head, 0] >= 0:
                keys.append(int(frame_ids[cdx, head, 0]))
            else:
                return []
        newest = max(keys)
        return [cdx for cdx, key in enumerate(keys) if key < newest]

    def put_frame_index_category(self, frame, frame_idx: FrameIndexCategory, *,
                                 cam_idx: Optional[int] = None, timeout: float = 10):
        logger.verbose("putting frame index category %s", frame_idx)
        if self.consumer_closed:
            logger.info("%s: nothing reads this queue; not sending %s", self, frame_idx)
            return
        for _ in range(self._frames_per_camera):
            for cdx in range(self._cam_count):
                if cam_idx is None or cam_idx == cdx:
                    t0 = time.perf_counter()
                    # put_block() will take care to raise if timeout occurs
                    self.put_block(frame, cdx, frame_idx, timeout=timeout)
                    timeout -= time.perf_counter() - t0

    def get_frame_indices(self):
        return list(self._frame_indices)
