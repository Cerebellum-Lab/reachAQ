import copy
import dataclasses
import itertools
import math
import operator
import warnings
from typing import List, Dict, Optional, Tuple, Literal
from collections import namedtuple, defaultdict
from dataclasses import dataclass

import cv2
import numpy
import pandas

from reachaq.core import ObservableObject, Pairs3dOffsetT, Offset3DTuple, get_perf_now
from reachaq.inference.calibration import triangulate_3d_with_params
from reachaq.core.logging import get_verbose_logger
from reachaq.inference.config import StereoParams
from reachaq.inference.triangulation import (
    MIN_VIEWS, LiveCamera, triangulate_dlt, undistort_normalised,
)
from reachaq.core.pose_elements import SceneElement, AllHandsParts, ScenePartsPresenceContext, AllSceneParts

from reachaq.inference.analysis.prepare_jetson_data import (
    process_hand_data, reorient_and_center_step1, rotate_3d_points,
    _undistort_points,
)


logger = get_verbose_logger(__name__)

#: x, y and a likelihood of 0 for a part the model does not have.
_MISSING_PART = numpy.zeros(3)


PoseTuple = namedtuple("PoseTuple", ["x", "y"])


_xy_col_names = ['x', 'y']

# How PoseResponse.pellet_seen and mouse_seen combine the live cameras: a per-rig setting
# (the calibration library's settings.yaml, liveSeen).
SEEN_ALL = "all"  # every live camera, in one frame; the behaviour before the setting existed
SEEN_ANY = "any"
SEEN_MAJORITY = "majority"
SEEN_CAMERA_PREFIX = "camera:"  # "camera:<live camera name>"
DEFAULT_SEEN_POLICY = SEEN_ALL


def _pair_role(name: str) -> str:
    """left or right for a pair camera name: a legacy calibration names its pair by its source
    videos' stems (<prefix>left, <prefix>right), a format-2 one by left and right."""
    for role in ("left", "right"):
        if name == role or name.endswith(role):
            return role
    return name


def parse_seen_policy(value) -> Tuple[str, Optional[str]]:
    """(the seen policy `value` names, None) or (DEFAULT_SEEN_POLICY, why `value` was not one)."""
    if value is None:
        return DEFAULT_SEEN_POLICY, None
    if isinstance(value, str):
        text = value.strip()
        if text in (SEEN_ALL, SEEN_ANY, SEEN_MAJORITY):
            return text, None
        if text.startswith(SEEN_CAMERA_PREFIX) and text[len(SEEN_CAMERA_PREFIX):].strip():
            return SEEN_CAMERA_PREFIX + text[len(SEEN_CAMERA_PREFIX):].strip(), None
    return DEFAULT_SEEN_POLICY, (
        f"liveSeen {value!r} is not one of {SEEN_ALL!r}, {SEEN_ANY!r}, {SEEN_MAJORITY!r} or"
        f" '{SEEN_CAMERA_PREFIX}<camera name>'; using {DEFAULT_SEEN_POLICY!r}")


@dataclass(frozen=True)
class PoseLocation:
    index: int
    x: float
    y: float

    def __repr__(self):
        return f"PoseLocation(index={self.index}, x={self.x:.2f}, y={self.y:.2f})"


@dataclass(frozen=True)
class PoseResponse:
    """Defines response of various input"""

    sequence: int = 0
    """Simple index to track responses"""

    perf_c: float = dataclasses.field(default_factory=get_perf_now)
    """Perf counter when this response applies"""

    source_frame_ids: Tuple[Tuple[int, ...], ...] = ()
    """Actual camera frame IDs used to produce this response, by camera.

    ``perf_c`` is the completion time of live pose processing and may lag the
    camera timeline.  These IDs preserve the acquisition identity required to
    associate live tracking with an exact recording/trial window.
    """

    source_frame_perf_times: Tuple[Tuple[float, ...], ...] = ()
    """Host perf time of each source frame on the capture's clock, parallel to ``source_frame_ids``.

    ``frame_perf_c``: the camera stamp fitted to host arrival, not the exposure
    instant (see ``video_capture``). Empty when the producer did not supply them.
    """

    live_recv_perf_c: float = math.nan
    """perf_counter when a live worker took this pose off its queue; NaN off the live path."""

    live_put_perf_c: float = math.nan
    """perf_counter just before the live worker queued this response for the GUI."""

    parts_flags: Tuple[Dict[str, bool], ...] = dataclasses.field(default_factory=lambda: ({}, {}, {}))
    """Tuple indicating part seen for each camera, followed by all cameras in the same frame."""

    locations: List[Dict[str, PoseLocation]] = dataclasses.field(default_factory=list)
    """X, Y locations for each part for each camera, if above threshold, otherwise -1, -1 (or not present)"""

    parts_3d_offsets: Dict[str, Dict[str, Offset3DTuple]] = dataclasses.field(default_factory=dict)
    """3D offsets of the pairs of parts requested during the response creation"""

    locations_3d: Dict[str, Offset3DTuple] = dataclasses.field(default_factory=dict)
    """3D locations of the monitored parts/elements"""

    raw_loc_3d: Dict[str, Offset3DTuple] = dataclasses.field(default_factory=dict)

    camera_names: Tuple[str, ...] = ()
    """The live queue's camera names, parallel to parts_flags[:-1]; empty when the producer did not give them."""

    seen_policy: str = SEEN_ALL
    """How pellet, mouse, star, diamond and triangle seen combine the cameras (parse_seen_policy)."""

    def _seen(self, part: str) -> bool:
        """`part` seen under seen_policy. SEEN_ALL is the all-cameras-in-one-frame entry, parts_flags[-1]."""
        cams = self.parts_flags[:-1]
        policy = self.seen_policy
        if policy == SEEN_ANY:
            return any(flags.get(part, False) for flags in cams)
        if policy == SEEN_MAJORITY:
            return 2 * sum(bool(flags.get(part, False)) for flags in cams) > len(cams)
        if policy.startswith(SEEN_CAMERA_PREFIX):
            name = policy[len(SEEN_CAMERA_PREFIX):]
            if name in self.camera_names and len(self.camera_names) == len(cams):
                return bool(cams[self.camera_names.index(name)].get(part, False))
            # The camera is not live: PoseAlgorithm warned once; read it as SEEN_ALL.
        return bool(self.parts_flags[-1].get(part, False))

    @property
    def pellet_seen(self) -> bool:
        """The pellet seen, combined over the cameras as seen_policy says (default: by every live camera)."""
        return self._seen(SceneElement.Pellet)

    @property
    def star_seen(self):
        """The star seen, combined over the cameras as seen_policy says."""
        return self._seen(SceneElement.Star)

    @property
    def mouse_seen(self) -> bool:
        """The nose seen, combined over the cameras as seen_policy says (default: by every live camera)."""
        return self._seen(SceneElement.Nose)

    @property
    def diamond_seen(self):
        """The diamond seen, combined over the cameras as seen_policy says."""
        return self._seen(SceneElement.Diamond)

    @property
    def triangle_seen(self):
        """The triangle seen, combined over the cameras as seen_policy says."""
        return self._seen(SceneElement.Triangle)

    @property
    def lh_grab_seen(self):
        return self.is_part_seen(SceneElement.LH_grab)  # both cams

    @property
    def rh_grab_seen(self):
        return self.is_part_seen(SceneElement.RH_grab)  # both cams

    def is_part_seen(self, part: str, *, cams_idx: Tuple[int, ...] = ()):
        """Check whether `part` is seen or not in cams_idx, if cams_idx empty: check all"""
        if len(cams_idx) == 0:
            # last part flags is conjunction of all previous cams
            cams_idx = [-1]
        return all(
            self.parts_flags[idx].get(part, None)
            for idx in cams_idx
        )

    def get_parts_3d_offset(
        self,
        part1: str,
        part2: str,
    ) -> Optional[Offset3DTuple]:
        """Return the 3d offsets between part1 and part2, relatively to part1,
        i.e: returns loc3d[part2] - loc3d[part1]
        if none exist/is available return None instead
        """
        value = self.parts_3d_offsets.get(part1, {}).get(part2, None)
        if value is None:
            value = self.parts_3d_offsets.get(part2, {}).get(part1, None)
            if value is None:
                return None
            logger.debug("get_parts_3d_offset(%r, %r): detected reversed offsets 3d, "
                         "you shall switch your pair key.",
                         part1, part2)
            value = tuple(map(operator.neg, value))
        return Offset3DTuple(value)

    def round(self, ndigits: int=1):
        return self.__class__(
            sequence=self.sequence,
            perf_c=self.perf_c,
            source_frame_ids=self.source_frame_ids,
            source_frame_perf_times=self.source_frame_perf_times,
            live_recv_perf_c=self.live_recv_perf_c,
            live_put_perf_c=self.live_put_perf_c,
            parts_flags=self.parts_flags,
            locations=self.locations,
            locations_3d=dict((n, loc.round(ndigits)) for n, loc in self.locations_3d.items()),
            raw_loc_3d=dict((n, loc.round(ndigits)) for n, loc in self.raw_loc_3d.items()),
            parts_3d_offsets=dict(
                (k1, dict((k2, o.round(ndigits)) for k2, o in d1.items()))
                for k1, d1 in self.parts_3d_offsets.items()
            ),
            camera_names=self.camera_names,
            seen_policy=self.seen_policy,
        )


class PoseAlgorithm:
    """
    The PoseAlgorithm is the autotrainer-specific interpretation of the output from a pose model.

    A pose model implementation will return frames of data containing parts with their locations and confidence values.
    The PoseAlgorithm determines interpreted values such as whether a part has been "seen" (e.g., above some confidence
    threshold), or may map locations to a normalized coordinate system.

    The objective is for applications and scripts to not have to know low-level part names as used by the model, how
    thresholds are applied and similar (though they may want to be able to set or modify those thresholds).

    The PoseResponse returned by the PoseAlgorithm captures the interpreted values (e.g., "mouse seen" which may be
    some function of multiple parts being present and/or at different confidence levels).
    """
    # Calibrated for the DeepLabCut TensorFlow engine, whose likelihood is a
    # saturated 1.0, so these have never rejected anything on that engine. The
    # PyTorch engine reports a real distribution around 0.77 and would lose
    # ~92% of keypoints at 0.9, so the effective value is injected per backend
    # by whoever constructs this. These remain the fallback.
    # See reachaq.inference.backend_selection.confidence_threshold.
    MIN_CONFIDENCE_PLOT_THRESHOLD = 0.9
    MIN_CONFIDENCE_PRESENT_THRESHOLD = 0.9

    # could eventually be re-used at some point:
    # process_frames_select_frames_method: Literal['all_most_likely', 'last_one'] = "all_most_likely"

    def __init__(
        self,
        *,
        stereo_params: Optional[StereoParams] = None,
        calib_metadata: Optional[Dict] = None,
        cam_names: Optional[List[str]] = None,
        square_size: Optional[int] = None,
        cam_offsets: Optional[List[float]] = None,
        confidence_threshold: Optional[float] = None,
        frame_transform: Optional[numpy.ndarray] = None,
        live_cameras: Tuple[LiveCamera, ...] = (),
        seen_policy: str = DEFAULT_SEEN_POLICY,
        min_views: int = MIN_VIEWS,
        pair_queue_names: Tuple[str, ...] = (),
    ):
        """`live_cameras` (2 or more) with `frame_transform` (diag(signs)) select the N-camera
        live 3D of a format-3 calibration (see _compute_3d_locations): raw 3D and `cam_offsets`
        are then in the motor frame, and stereo_params, calib_metadata, cam_names and
        square_size are not used."""
        super().__init__()
        self._live_cameras = tuple(live_cameras)
        if self._live_cameras and (len(self._live_cameras) < MIN_VIEWS or frame_transform is None):
            raise ValueError("N-camera live 3D needs 2 or more cameras and a frame transform")
        self._seen_policy = seen_policy
        # The live-queue names of the legacy or format-2 pair's left and right cameras (configuration
        # slots Left and Right); () reads them from the calibration's pair names (left, right).
        self._pair_queue_names = tuple(pair_queue_names)
        # The views an N-camera live 3D point needs (min3dCameras).
        self._min_views = max(MIN_VIEWS, int(min_views))
        self._warned_binding: set = set()
        # None keeps the class defaults, so every existing caller and test is
        # unaffected and only a backend-aware caller changes behaviour.
        self._present_threshold = (
            self.MIN_CONFIDENCE_PRESENT_THRESHOLD
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        self._plot_threshold = (
            self.MIN_CONFIDENCE_PLOT_THRESHOLD
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        self._parts_list: List[str] = []
        self._parts: Dict[str, int] = {}  # key is part name, value is part model index
        self._sequence = 0
        self._default_parts_flag: Dict[str, bool] = {}
        self._default_locations = []
        self._pose_result_columns: Optional[pandas.MultiIndex] = None
        self._has_hands_part_names: bool = False
        self._stereo_params = stereo_params
        self._calib_metadata = calib_metadata
        self._cam_names = cam_names
        self._square_size = square_size
        self._cam_offsets = cam_offsets
        # A format-2 calibration's measured 3D frame: oriented = (raw - offsets)
        # @ frame_transform, in mm. It takes the place of the camera angles in
        # calib_metadata, the axis flip and square_size, which only legacy
        # calibrations have.
        self._frame_transform = (
            None if frame_transform is None
            else numpy.array(frame_transform, dtype=float)
        )
        if self._frame_transform is not None and self._frame_transform.shape != (3, 3):
            raise ValueError(
                f"frame_transform must be 3x3, got shape {self._frame_transform.shape}")
        self._frame_rate: Optional[int] = None
        #
        axis_labels = self._2d_axis_labels = ['x', 'y', 'likelihood']
        self._hand_base_names = ['H_flat', 'H_spread', 'H_grab']
        self._hand_options = ['R', 'L']
        self._hands_columns = pandas.MultiIndex.from_product([
            [SceneElement.R_Hand, SceneElement.L_Hand], axis_labels],
            names=['bodyparts', 'coordinates'])
        # Where each hand's x, y and likelihood sit inside _hands_columns.
        # MultiIndex.from_product sorts its levels, so these are looked up
        # rather than assumed. They let the live path read the winning row
        # out of a numpy view instead of indexing pandas per hand per camera.
        # Cache for the triangulation column index, keyed by the mask of
        # confident parts; see _handle_3d_triangulate.
        self._confident_columns_cache = {}
        # The live 3D path's constants and its precondition check, both
        # resolved on first use; see _live_3d_reason.
        self._live_3d_cache = None
        self._live_3d_reason_cache = self._UNRESOLVED
        # Which rows of a pose frame hold each hand's sub-parts.
        # Filled by initialize(), once the part order is known.
        self._hand_part_indices = {}
        self._hand_value_columns = {
            elem: tuple(
                self._hands_columns.get_loc((elem, axis)) for axis in axis_labels
            )
            for elem in (SceneElement.R_Hand, SceneElement.L_Hand)
        }
        self._hands_input_parts = list(AllHandsParts)
        self._hands_input_columns = pandas.MultiIndex.from_product(
            [self._hands_input_parts, axis_labels], names=['bodyparts', 'coordinates']
        )
        #
        self._3d_names = ["bodyparts", "coords"]
        self._measure_offset_parts = [
            SceneElement.Star,
            SceneElement.Triangle,
            SceneElement.Diamond,
            SceneElement.Pellet,
            # also include all hands parts:
            *self._hands_input_parts,
        ]
        self._measure_offset_parts_columns = pandas.MultiIndex.from_product(
            [self._measure_offset_parts, axis_labels],
            names=self._3d_names,
        )
        # MultiIndex.from_product sorts its levels, and the original pandas
        # path iterated `columns.levels[0]`. Triangulation input order depends
        # on it, so cache that ordering rather than reproducing the sort per
        # live batch.
        self._measure_offset_level_parts = list(
            self._measure_offset_parts_columns.levels[0]
        )
        self._measure_offset_level_order = [
            self._measure_offset_parts.index(part)
            for part in self._measure_offset_level_parts
        ]
        self._3d_axis_labels = ("x", "y", "z", "p")
        self._columns_3d = pandas.MultiIndex.from_product(
            [self._measure_offset_parts, self._3d_axis_labels],
            names=self._3d_names,
        )
        empty_3d_columns = pandas.MultiIndex.from_product([[], self._3d_axis_labels], names=self._3d_names)
        self._empty_3d = pandas.DataFrame(index=[0], columns=empty_3d_columns)

    @property
    def frame_rate(self):
        return self._frame_rate

    @frame_rate.setter
    def frame_rate(self, frame_rate):
        self._frame_rate = frame_rate

    @property
    def stereo_params(self):
        return self._stereo_params

    @property
    def calib_metadata(self):
        return self._calib_metadata

    @property
    def square_size(self):
        return self._square_size

    @property
    def cam_names(self):
        return self._cam_names

    @property
    def cam_offsets(self):
        return self._cam_offsets

    @property
    def frame_transform(self) -> Optional[numpy.ndarray]:
        return self._frame_transform

    @property
    def live_cameras(self) -> Tuple[LiveCamera, ...]:
        return self._live_cameras

    @property
    def seen_policy(self) -> str:
        return self._seen_policy

    @property
    def min_views(self) -> int:
        return self._min_views

    @property
    def has_live_3d(self) -> bool:
        """Whether this algorithm was given a calibration to triangulate with."""
        return bool(self._live_cameras) or self._stereo_params is not None

    @property
    def part_names(self) -> list:
        return list(self._parts_list)

    @property
    def part_count(self) -> int:
        return len(self._parts_list)

    def get_part_index(self, part: str) -> int:
        """Give the model part index, or -1 if unknown"""
        return self._parts.get(part, -1)

    def set_confidence_threshold(self, threshold: float) -> None:
        """Re-gate once the loaded model is known.

        The algorithm is constructed during app startup, before any
        configuration is read - at that point the inference model is still
        None, so the threshold could only ever be the backend default and
        a YOLO model was gated on TensorFlow's scale for the whole run.
        The model's identity is only certain when the pose process reports
        Initialized, so the gate is applied again there.
        """
        threshold = float(threshold)
        if threshold == self._present_threshold == self._plot_threshold:
            return
        logger.info("confidence gate set to %.3f (was present=%.3f plot=%.3f)",
                    threshold, self._present_threshold, self._plot_threshold)
        self._present_threshold = threshold
        self._plot_threshold = threshold

    def initialize(
        self,
        parts: List[str],
        # *,  # not sure yet for:
        # map_model_2_scene_element: Optional[Dict[str, str]] = None,
    ):
        """
        Will be called once after the model initialized and body parts properties have been set.
        See part_names() and get_part_index(name).
        """
        logger.info("Initializing with parts: %s", parts)
        parts = self._parts_list[:] = [
            SceneElement(part)  # this is not exactly required anymore,
            # but only ensure the given part will be cached within SceneElement cached items list/dict.
            for part in parts
        ]
        self._parts.clear()
        self._default_parts_flag.clear()
        self._default_locations.clear()

        for idx, part in enumerate(parts):
            self._parts[part] = idx
            self._default_parts_flag[part] = False
            self._default_locations.append(None)

        axis_labels = self._2d_axis_labels
        columns = pandas.MultiIndex.from_product([self._parts_list, axis_labels],
                                                 names=["bodyparts", "coords"])
        self._pose_result_columns = columns
        self._has_hands_part_names = all(map(parts.__contains__, (
            SceneElement.RH_flat, SceneElement.RH_spread, SceneElement.RH_grab,
            SceneElement.LH_flat, SceneElement.LH_spread, SceneElement.LH_grab,
        )))
        self._hand_part_indices = {}
        if self._has_hands_part_names:
            for option, elem in (("R", SceneElement.R_Hand),
                                 ("L", SceneElement.L_Hand)):
                self._hand_part_indices[elem] = [
                    self.get_part_index(f"{option}{base}")
                    for base in self._hand_base_names
                ]

    @property
    def pose_result_columns(self) -> pandas.MultiIndex:
        return self._pose_result_columns

    @staticmethod
    def _combine_frames_likelihood(frames_gen):
        return sum(frame["likelihood"] for frame in frames_gen)

    def _take_cams_most_likely(self, *dfs):
        """Returns the most likely cameras frame data for each element"""
        df0 = dfs[0]
        # create a df_res with len(dfs) entries with all NaNs :
        no_result = (math.nan, math.nan, 0)  # x, y, p
        df_res = pandas.DataFrame(index=list(range(len(dfs))), columns=self._measure_offset_parts_columns)
        min_combined_score = len(dfs) * self._present_threshold
        for elem in df0.columns.levels[0]:
            combined = [
                (idx, self._combine_frames_likelihood(frames.loc[idx, elem] for frames in dfs))
                for idx in range(len(df0))
            ]
            # NB: this sorted, if it's equal to other(s), keeps the most recent last, so we take the last one [-1]:
            best_frame_idx, best_frame_score = sorted(combined, key=lambda e: e[1])[-1]
            for idx in range(len(dfs)):
                vals = (no_result if best_frame_score < min_combined_score
                        else dfs[idx].loc[best_frame_idx, elem].values)
                df_res.loc[idx, elem] = vals
        return df_res

    def _select_most_likely_2d(self, per_cam_detection):
        """Pick the most likely frame per part across cameras.

        Args:
            per_cam_detection: one array per camera, each shaped
                (frames_per_camera, len(self._measure_offset_parts), 3) with the
                last axis holding x, y, likelihood.

        Returns:
            A (camera_count, part_count, 3) float array holding each camera's
            values at the winning frame for every part, and a (part_count,)
            boolean mask of parts every camera saw confidently.
        """
        cams = numpy.asarray(per_cam_detection, dtype=float)
        camera_count, frames_per_cam, part_count, _ = cams.shape
        # Sum likelihood across cameras so a part is judged on joint evidence.
        combined = cams[:, :, :, 2].sum(axis=0)  # (frames, parts)
        # argmax returns the first maximum; reverse the frame axis so ties
        # resolve to the most recent frame, as the pandas version did.
        best_frame = frames_per_cam - 1 - numpy.argmax(combined[::-1], axis=0)
        parts = numpy.arange(part_count)
        selected = cams[:, best_frame, parts, :]  # (cams, parts, 3)
        best_score = combined[best_frame, parts]
        min_combined_score = camera_count * self._present_threshold
        below = best_score < min_combined_score
        if below.any():
            selected[:, below, 0:2] = numpy.nan
            selected[:, below, 2] = 0
        confident_mask = (
            selected[:, :, 2] >= self._present_threshold
        ).all(axis=0)
        return selected, confident_mask

    # --- the live 3D path ---------------------------------------------------
    #
    # _handle_3d_triangulate below is the reference. It builds DataFrames and
    # calls the helpers shared with the offline pipeline, and on one frame per
    # camera it measured 1.529 ms p50 / 2.488 ms p99. 85% of that is pandas
    # construction and per-part Python loops inside triangulate_3d_step1
    # (0.555 / 1.101) and reorient_and_center_step1 (0.744 / 1.339), not
    # arithmetic: the actual maths is a ten-point triangulation.
    #
    # At one frame per camera those helpers reduce to far less than they
    # express, and each reduction is exact rather than an approximation:
    #
    #   min_cluster  triangulate_3d_step1 marks a point low-confidence only
    #                when it is low-confidence for min_cluster consecutive
    #                frames. Only confident parts are passed in, gated on the
    #                same p_thresh it is given, so low_conf is all-False
    #                before the cluster loop runs and every point is p=1.
    #   center_len   reorient_and_center_step1 needs ten frames to recompute
    #                the centre and sets center_len = 0 below that, so with
    #                one frame cam_offsets keeps its loaded values.
    #   rotate_3d    its reorient loop rebuilds three rotation matrices per
    #                body part from angles that vary by neither part, frame
    #                nor session, then applies a fixed axis flip and scale.
    #                That whole loop is one constant 3x3 matrix. A format-2
    #                calibration measures that matrix and passes it in as
    #                frame_transform.
    #
    # So the live path is undistort, triangulate, one affine transform. The
    # shared helpers are untouched and still serve the offline pipeline, and
    # the reference runs whenever _live_3d_reason() reports a precondition
    # that does not hold.

    _UNRESOLVED = object()

    def _live_3d_reason(self) -> Optional[str]:
        """Why the live 3D path cannot run here, or None if it can."""
        if self._live_3d_reason_cache is not self._UNRESOLVED:
            return self._live_3d_reason_cache
        self._live_3d_reason_cache = self._resolve_live_3d_reason()
        return self._live_3d_reason_cache

    def _resolve_live_3d_reason(self) -> Optional[str]:
        if self._live_cameras:
            return None  # the N-camera path (_live_cameras_3d) has no further precondition
        if self._stereo_params is None:
            return "no stereo params"
        if not self._cam_names or len(self._cam_names) < 2:
            return "fewer than two camera names"
        pair = f"{self._cam_names[0]}-{self._cam_names[1]}"
        if pair not in self._stereo_params.as_pickle_dict():
            return f"no stereo entry for {pair!r}"
        # A measured frame replaces the camera angles and the square size.
        legacy_frame = self._frame_transform is None
        if legacy_frame and (
                not self._calib_metadata
                or self._calib_metadata.get("camera_pos") is None):
            # The reference reads camLele and its siblings unconditionally in
            # its reorient loop, so without camera_pos it raises rather than
            # returning something different. Fall back and let it raise.
            return "no camera_pos in the calibration metadata"
        if not self._cam_offsets:
            # The reference synthesises its own offsets in this case.
            return "no camera offsets"
        if legacy_frame and self._square_size is None:
            return "no square size"
        return None

    def _live_3d_constants(self):
        """The per-session constants the live 3D path applies to each batch."""
        if self._live_3d_cache is not None:
            return self._live_3d_cache
        params = self._stereo_params.matrix
        pair = f"{self._cam_names[0]}-{self._cam_names[1]}"
        rot_cor = self._stereo_params.as_pickle_dict()[pair]["rot_cor"]
        if self._frame_transform is not None:
            # Measured whole, already in mm; a format-2 rot_cor is 0.0.
            transform = self._frame_transform
        else:
            camera_pos = self._calib_metadata["camera_pos"]
            # The means reorient_and_center_step1 takes, in its argument order.
            avg_azi = numpy.mean((camera_pos["camLazi"], camera_pos["camRazi"]))
            avg_ele = numpy.mean((camera_pos["camLele"], camera_pos["camRele"]))
            # Derived by running the shared rotation on the identity rather than
            # transcribing its matrices, so the two cannot drift apart.
            rotation = rotate_3d_points(
                numpy.eye(3), x_degrees=avg_azi, y_degrees=avg_ele,
                z_degrees=-rot_cor,
            )
            # The loop then writes (-x, -z, -y), which is itself a linear map.
            flip = numpy.array([[-1.0, 0.0, 0.0],
                                [0.0, 0.0, -1.0],
                                [0.0, -1.0, 0.0]])
            transform = (rotation @ flip) * float(self._square_size)
        self._live_3d_cache = {
            "undistort": tuple(
                (params[f"cameraMatrix{i}"], params[f"distCoeffs{i}"],
                 params[f"R{i}"], params[f"P{i}"], rot_cor)
                for i in (1, 2)
            ),
            "projection": (params["P1"][:3], params["P2"][:3]),
            "offsets": numpy.array(
                [self._cam_offsets["x_off"], self._cam_offsets["y_off"],
                 self._cam_offsets["z_off"]], dtype=float),
            "transform": transform,
        }
        return self._live_3d_cache

    def _triangulate_3d_live(self, selected, confident_order):
        """Raw and reoriented 3D points for the confident parts, in numpy."""
        constants = self._live_3d_constants()
        # Fancy indexing copies, so _undistort_points writing back into its
        # argument cannot reach the caller's array.
        points = numpy.asarray(selected[:2, confident_order, :], dtype=float)
        undistorted = [
            _undistort_points(
                points[index].reshape(1, -1), *constants["undistort"][index],
            ).reshape(-1, 3)[:, :2].T.astype(numpy.float64)
            for index in (0, 1)
        ]
        projection1, projection2 = constants["projection"]
        homogeneous = cv2.triangulatePoints(
            projection1, projection2, undistorted[0], undistorted[1])
        raw = (homogeneous / homogeneous[3])[:3].T
        oriented = (raw - constants["offsets"]) @ constants["transform"]
        return raw, oriented

    def _warn_once(self, key: str, message: str, *args) -> None:
        if key not in self._warned_binding:
            self._warned_binding.add(key)
            logger.warning(message, *args)

    def _compute_3d_locations(self, per_cam_detection, camera_names: Tuple[str, ...] = ()):
        """The confident parts' raw and reoriented 3D locations.

        Batch slot i is the live queue's camera camera_names[i]. The N-camera path binds each
        calibrated camera to its slot by that name. The pair path (legacy and format-2
        calibrations) triangulates slots 0 and 1 with its stereo pair, so it refuses, with a
        warning once, a queue whose first two cameras are not that pair: it would otherwise
        triangulate the wrong cameras silently.
        """
        if self._live_cameras:
            return self._live_cameras_3d(per_cam_detection, camera_names)
        if self._stereo_params is not None and camera_names and self._cam_names:
            pair = self._pair_queue_names or tuple(_pair_role(name) for name in self._cam_names[:2])
            if not all(name in camera_names[:len(per_cam_detection)] for name in pair):
                self._warn_once(
                    "pair", "no live 3D: the calibration's pair %s is not in the live queue %s",
                    list(pair), list(camera_names))
                return {}, {}
            # The pair first, in its own order, wherever the queue has it.
            per_cam_detection = [per_cam_detection[list(camera_names).index(name)] for name in pair]
        if len(per_cam_detection) < 2 or self._live_3d_reason() is not None:
            return self._reference_3d_locations(per_cam_detection)
        selected, confident_mask = self._select_most_likely_2d(
            per_cam_detection[:2])
        confident_order = [
            column
            for column in self._measure_offset_level_order
            if confident_mask[column]
        ]
        if not confident_order:
            return {}, {}
        # Every triangulated point comes out p=1, as explained above, so the
        # reference's per-part gate is this one comparison.
        if 1.0 < self._present_threshold:
            return {}, {}
        confident_parts = [
            part
            for part, column in zip(
                self._measure_offset_level_parts, self._measure_offset_level_order
            )
            if confident_mask[column]
        ]
        raw, oriented = self._triangulate_3d_live(selected, confident_order)
        raw_3d_loc = {
            part: Offset3DTuple(raw[index])
            for index, part in enumerate(confident_parts)
        }
        locations_3d = {
            part: Offset3DTuple(oriented[index])
            for index, part in enumerate(confident_parts)
        }
        return raw_3d_loc, locations_3d

    def _live_cameras_3d(self, per_cam_detection, camera_names: Tuple[str, ...]):
        """N-camera live 3D (format 3): masked N-view DLT in the motor frame, which is the raw 3D.

        Per part, the frame with the highest likelihood summed over the cameras is taken (at
        one frame per camera, the only one), and every camera at or above the confidence gate
        there is a view. A part needs min_views views (default 2); at two cameras that is today's rule of
        both confident.
        """
        if not camera_names:
            self._warn_once("names", "no live 3D: the live queue did not name its cameras")
            return {}, {}
        slots, cameras = [], []
        for camera in self._live_cameras:
            if camera.name in camera_names and camera_names.index(camera.name) < len(per_cam_detection):
                slots.append(camera_names.index(camera.name))
                cameras.append(camera)
            else:
                self._warn_once(f"missing:{camera.name}", "live 3D camera %s is not in the live queue %s",
                                camera.name, list(camera_names))
        if len(cameras) < self._min_views or 1.0 < self._present_threshold:
            return {}, {}
        detections = numpy.asarray([per_cam_detection[slot] for slot in slots], dtype=float)
        frames = detections.shape[1]
        combined = detections[:, :, :, 2].sum(axis=0)  # (frames, parts)
        # Ties go to the most recent frame, as _select_most_likely_2d.
        best_frame = frames - 1 - numpy.argmax(combined[::-1], axis=0)
        selected = detections[:, best_frame, numpy.arange(detections.shape[2]), :]  # (cams, parts, 3)
        valid = selected[:, :, 2] >= self._present_threshold
        enough = valid.sum(axis=0) >= self._min_views
        order = [column for column in self._measure_offset_level_order if enough[column]]
        if not order:
            return {}, {}
        names = [part for part, column in zip(self._measure_offset_level_parts, self._measure_offset_level_order)
                 if enough[column]]
        normalised = numpy.stack([
            undistort_normalised(selected[i, order, :2], camera) for i, camera in enumerate(cameras)])
        projections = numpy.stack([camera.projection for camera in cameras])
        motor = triangulate_dlt(normalised[:, None], projections, valid[:, order][:, None],
                                min_views=self._min_views)[0]
        raw = motor
        offsets = numpy.array([self._cam_offsets[k] for k in ("x_off", "y_off", "z_off")], dtype=float) \
            if self._cam_offsets else numpy.zeros(3)
        oriented = (raw - offsets) @ self._frame_transform
        raw_3d_loc, locations_3d = {}, {}
        for index, part in enumerate(names):
            if numpy.isfinite(raw[index]).all():
                raw_3d_loc[part] = Offset3DTuple(raw[index])
                locations_3d[part] = Offset3DTuple(oriented[index])
        return raw_3d_loc, locations_3d

    def _reference_3d_locations(self, per_cam_detection):
        """The DataFrame path, kept as the reference and as the fallback."""
        raw_df_3d, df_3d = self._handle_3d_triangulate(*per_cam_detection)
        raw_3d_loc = {}
        locations_3d = {}
        df_3d_row = df_3d.iloc[0]  # there is only a single result in the df_3d
        raw_df_3d_row = raw_df_3d.iloc[0]
        for part in df_3d.columns.levels[0]:
            p_3d = df_3d_row[part]
            r_p_3d = raw_df_3d_row[part]
            if r_p_3d["p"] >= self._present_threshold:
                raw_3d_loc[part] = Offset3DTuple(r_p_3d[0:3])
                locations_3d[part] = Offset3DTuple(p_3d[0:3])
        return raw_3d_loc, locations_3d

    def _handle_3d_triangulate(
        self,
        *per_cam_detection: numpy.ndarray
    ):
        """Handle pose data offsets"""
        stereo_params = self._stereo_params
        if stereo_params is None:
            warnings.warn("no stereo params available, can't 3d-triangulate", UserWarning, stacklevel=3)
            return self._empty_3d, self._empty_3d
        if len(per_cam_detection) < 2:
            warnings.warn("at least two cameras are required for 3d-triangulate", UserWarning, stacklevel=3)
            return self._empty_3d, self._empty_3d
        p_thresh = self._present_threshold  # per-backend; see backend_selection
        min_cluster = 10  # maximum allowed interpolation
        # not sure min_cluster change anything for when nbr frames == 1 (per cam)
        #
        # Select the most likely frame per part and build only the confident
        # subset as a DataFrame. The vote itself is numpy: the previous pandas
        # implementation cost a scalar .loc read and write per part per camera
        # on every live batch.
        selected, confident_mask = self._select_most_likely_2d(per_cam_detection[:2])
        confident_parts = [
            part
            for part, column in zip(
                self._measure_offset_level_parts, self._measure_offset_level_order
            )
            if confident_mask[column]
        ]
        if len(confident_parts) == 0:
            return self._empty_3d, self._empty_3d
        # from_product measured 0.38 ms per live batch. Its result depends
        # only on which parts are confident, and a running session sees the
        # same handful of masks over and over, so it is cached by the mask
        # instead of rebuilt. The cache is bounded because a pathological
        # session could otherwise reach one entry per distinct mask.
        mask_key = confident_mask.tobytes()
        confident_columns = self._confident_columns_cache.get(mask_key)
        if confident_columns is None:
            if len(self._confident_columns_cache) >= 64:
                self._confident_columns_cache.clear()
            confident_columns = pandas.MultiIndex.from_product(
                [confident_parts, self._2d_axis_labels], names=self._3d_names,
            )
            self._confident_columns_cache[mask_key] = confident_columns
        confident_order = [
            column
            for column in self._measure_offset_level_order
            if confident_mask[column]
        ]
        confident_df = pandas.DataFrame(
            selected[:, confident_order, :].reshape(len(selected), -1),
            columns=confident_columns,
        )
        # df_2d = interpolate_coordinates(df_2d, p_thresh)  # not required probably
        raw_df_3d = triangulate_3d_with_params(
            # [df_2d.iloc[0:1][confident_parts], df_2d.iloc[1:2]],
            [confident_df.iloc[0:1], confident_df.iloc[1:2]],
            body_parts=confident_parts,  # self._measure_offset_parts,
            stereo_params=self._stereo_params,
            p_thresh=p_thresh,
            min_cluster=min_cluster,
        )
        # but reorient and center looks required:
        center_method = (1, SceneElement.Diamond)
        df_3d = reorient_and_center_step1(
            df_3d=raw_df_3d,
            stereo_file=stereo_params.as_pickle_dict(),
            center_method=center_method,
            frame_rate=self._frame_rate,
            bpts=confident_parts,  # self._measure_offset_parts,
            calib_metadata=self._calib_metadata,
            cam_names=self._cam_names,
            cam_offsets=self._cam_offsets,
            square_size=self._square_size,
            save_offsets=False,
            src_dir="/dev/null",
            frame_transform=self._frame_transform,
        )
        return raw_df_3d, df_3d

    def process(self,
        all_frames: List[numpy.ndarray],
        *,
        pairs_3d_offsets: Pairs3dOffsetT = (),
        sequence: Optional[int] = None,
        camera_count: int = 2,
        camera_names: Tuple[str, ...] = (),
    ) -> PoseResponse:
        """
        Process the frames from the pose model and return a PoseResponse.
        Args:
            all_frames: an interleaved list of pose frame data from all cameras.
            pairs_3d_offsets: List of 2-tuple pairs of parts to compute their 3d offsets.
            camera_names: the live queue's camera names in slot order, when known; live 3D
                binds cameras by them.
        Returns:
            PoseResponse: a PoseResponse object with the processed data
        """
        if camera_count < 1:
            raise ValueError(f"camera_count must be at least 1, got {camera_count}")
        per_cam_frames = [
            all_frames[camera_index::camera_count]
            for camera_index in range(camera_count)
        ]

        return self.process_frames(*per_cam_frames,
                                   pairs_3d_offsets=pairs_3d_offsets,
                                   sequence=sequence,
                                   camera_names=camera_names)

    def process_frames(
        self,
        *per_cam_frames: List[numpy.ndarray],
        pairs_3d_offsets: Pairs3dOffsetT,
        sequence: Optional[int] = None,
        camera_names: Tuple[str, ...] = (),
    ) -> PoseResponse:
        """
        Function to process frames with all cameras frame results separated. Each frame is
        already reshaped to (num_body_parts, 3).
        Args:
            per_cam_frames: tuple of all frames per cam, sorted, for each cam, sorted.
            pairs_3d_offsets: List of 2-tuple pairs of parts to compute their 3d offsets.
        Returns:
            PoseResponse: a PoseResponse object with the processed data
        """
        self._sequence += 1

        if len(per_cam_frames) == 0:
            raise ValueError("At least one camera frame sequence is required")

        locations_by_cam = [
            self._find_parts(frames)
            for frames in per_cam_frames
        ]

        parts_flags_by_cam = [
            dict(self._default_parts_flag)
            for _ in per_cam_frames
        ]
        parts_flag_all = dict(self._default_parts_flag)

        # get parts presence:
        for poses in zip(*per_cam_frames):
            for idx, part in enumerate(self._parts_list):
                seen_by_all = True
                for cam_idx, pose in enumerate(poses):
                    if pose[idx, 2] >= self._present_threshold:
                        parts_flags_by_cam[cam_idx][part] = True
                    else:
                        seen_by_all = False
                if seen_by_all:
                    parts_flag_all[part] = True

        selected_cams_frames = per_cam_frames
        # if self.process_frames_select_frames_method == "last_one":
        #     cams_last_frame = [[cam_frames[-1]] for cam_frames in per_cam_frames]
        #     selected_cams_frames = cams_last_frame
        # elif self.process_frames_select_frames_method == "all_most_likely":
        #     selected_cams_frames = per_cam_frames
        # else:
        #     raise RuntimeError(f"unexpected select_frames_method: {self.process_frames_select_frames_method}")

        gpi = self.get_part_index
        #
        if self._has_hands_part_names:
            # Each hand's position is whichever of H_flat, H_spread and
            # H_grab that camera saw most confidently, in whichever frame.
            #
            # This was two DataFrame constructions feeding process_hand_data,
            # which read 18 columns by label and wrote 6 back, followed by a
            # per-hand per-camera pandas row selection. Measured on the rig
            # that route cost about 2.7 ms of a 4.2 ms PoseAlgorithm.process,
            # to take an argmax over a 3x3 array of numbers the caller
            # already had. pandas is a session-analysis structure and this is
            # a 150 fps loop, so the live path selects directly;
            # prepare_jetson_data.process_hand_data stays for offline use.
            #
            # The two stages collapse into one: the best sub-part per frame
            # and then the best frame is the same as the best (frame,
            # sub-part) pair, and a flat argmax in C order breaks ties to the
            # first frame and then the first sub-part, as the staged version
            # did.
            for cam_idx, frames in enumerate(selected_cams_frames):
                if len(frames) == 0:
                    continue
                poses = numpy.asarray(frames, dtype=float)
                for elem, rows in self._hand_part_indices.items():
                    hand = poses[:, rows, :]        # (frames, sub-parts, 3)
                    likelihood = hand[:, :, 2]
                    frame_index, sub_index = divmod(
                        int(numpy.argmax(likelihood)), likelihood.shape[1])
                    x, y, score = hand[frame_index, sub_index]
                    if score >= self._present_threshold:
                        locations_by_cam[cam_idx][elem] = PoseLocation(-1, x, y)
        #
        # A part the model lacks has index -1: it is missing (no confidence), not the
        # model's last part.
        measured = [gpi(p) for p in self._measure_offset_parts]
        raw_3d_loc, locations_3d = self._compute_3d_locations([
            numpy.asarray([
                [frame[index] if index >= 0 else _MISSING_PART for index in measured]
                for frame in frames
            ])
            for frames in selected_cams_frames
        ], tuple(camera_names))
        #
        parts_3d_offsets = defaultdict(dict)
        if len(pairs_3d_offsets) > 0:
            for part1, part2 in pairs_3d_offsets:
                loc1 = None
                if part1 in locations_3d:
                    loc1 = locations_3d[part1]
                    if part2 in locations_3d:
                        loc2 = locations_3d[part2]
                        parts_3d_offsets[part1][part2] = Offset3DTuple(loc2 - loc1)

        if sequence is None:
            sequence = self._sequence
        response = PoseResponse(
            sequence=sequence,
            parts_flags=tuple(parts_flags_by_cam + [parts_flag_all]),
            locations=locations_by_cam,
            parts_3d_offsets=dict(parts_3d_offsets),
            locations_3d=locations_3d,
            raw_loc_3d=raw_3d_loc,
            camera_names=tuple(camera_names),
            seen_policy=self._seen_policy,
        )
        policy_camera = self._seen_policy[len(SEEN_CAMERA_PREFIX):] if self._seen_policy.startswith(
            SEEN_CAMERA_PREFIX) else None
        if policy_camera is not None and camera_names and policy_camera not in camera_names:
            self._warn_once("seen", "liveSeen names camera %r, which is not live (%s); pellet and mouse seen"
                            " use every live camera", policy_camera, list(camera_names))
        return response

    def _find_parts(self, frames: List[numpy.ndarray]) -> Dict[str, PoseLocation]:
        locations: Dict[str, PoseLocation] = {}
        for pose in frames:
            for idx, part in enumerate(self._parts_list):
                if pose[idx, 2] >= self._plot_threshold:
                    locations[part] = PoseLocation(idx, pose[idx, 0], pose[idx, 1])
        return locations


def _loop_parts(perf_c, parts, is_seen, p_miss, p_pres):
    changes_seen = set()
    changes_miss = set()
    for part in parts:
        seen = is_seen(part)
        #
        prev_miss = p_miss.get(part)
        prev_seen = p_pres.get(part)
        if seen:
            if prev_seen is None or (prev_miss is not None and prev_miss > prev_seen):
                changes_seen.add(part)
        else:
            if prev_miss is None or (prev_seen is not None and prev_seen > prev_miss):
                changes_miss.add(part)
    #
    for part in changes_seen:
        p_pres[part] = perf_c
    for part in changes_miss:
        p_miss[part] = perf_c


def update_scene_elements_context_from_pose(
    any_cam_context: ScenePartsPresenceContext,
    all_cams_context: ScenePartsPresenceContext,
    pose_response: PoseResponse,
):
    """Update in-place the given context based on the given response"""
    perf_c = pose_response.perf_c
    cam_flags = pose_response.parts_flags[:-1]
    pall = pose_response.parts_flags[-1]
    p_any_miss = any_cam_context.missing_last_perf_c
    p_any_pres = any_cam_context.present_last_perf_c
    p_all_miss = all_cams_context.missing_last_perf_c
    p_all_pres = all_cams_context.present_last_perf_c
    prev_parts = set(p_any_miss) | set(p_any_pres)
    all_seen_parts = set().union(*cam_flags) if len(cam_flags) > 0 else set()
    all_parts = prev_parts | all_seen_parts
    _loop_parts(perf_c, all_parts, lambda p: any(flags.get(p, False) for flags in cam_flags), p_any_miss, p_any_pres)
    _loop_parts(perf_c, all_parts, lambda p: pall.get(p, False), p_all_miss, p_all_pres)
    any_cam_context.last_perf_c = all_cams_context.last_perf_c = perf_c
