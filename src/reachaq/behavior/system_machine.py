import math
from typing import Optional

from transitions import Machine

from reachaq.core.api import ApiEventKind

from reachaq.core import (ProjectInfo, Offset3DTuple,
                              transitions_allow_functions, SystemMessageHandler, get_perf_now)
from reachaq.core.analysis import ReachAnalysis
from reachaq.core.logging import get_verbose_logger
from reachaq.core.interfaces import (CaptureAnalysisResult, RecordingEndingReason)
from reachaq.core.pose_elements import SceneElement, AllHandsParts

from reachaq.inference import PoseResponse, InferenceCommandMessageKind
from reachaq.inference.analysis import IntersessionResponse

from .behavior_algorithm import BehaviorAlgorithm, BehaviorAlgoProps, BehaviorAlgoStatus
from .inference_protocol import InferenceProtocol
from .intersession import IntersessionMachine, IntersessionState
from .pellet import PelletState
from .pellet.pellet_machine import PelletAutomationController
from .pellet_device_protocol import PelletDeviceProtocol
from .pellet_shift import ShiftRecommendationController
from .state_machine import StateMachine
from .system_machine_state import SystemState

logger = get_verbose_logger(__name__)

class SystemMachine(StateMachine):

    # _events_class

    states = list(SystemState)

    def __init__(self,
                 *,
                 msg_handler: SystemMessageHandler,
                 analysis: ReachAnalysis,
                 pellet_device: PelletDeviceProtocol,
                 inference: InferenceProtocol,
                 algorithm: Optional[BehaviorAlgorithm] = None,
                 project_info: Optional[ProjectInfo] = None,
                 ):

        initial_state = SystemState.ready
        super().__init__(initial_state=initial_state)

        self.machine = Machine(
            model=[self],
            states=self.states,
            transitions=self.transitions,
            auto_transitions=False,
            initial=initial_state,
            model_override=True,
        )

        if project_info is None:
            project_info = ProjectInfo()
        project_info: ProjectInfo
        self._project_info = project_info
        self._aborted_session_ids = set()
        # reachAQ owns per-pellet live analysis. Other applications using this
        # reusable behavior machine retain the historical whole-session path.
        self.use_live_intertrial_analysis = False
        #
        self._is_handling_diamond_triangle = False

        self._session_started_perf_c = -math.inf

        self._pellet_device = pellet_device
        self._msg_handler = msg_handler

        algo = self._algorithm = BehaviorAlgorithm(
            project_info=project_info,
        ) if algorithm is None else algorithm
        del algorithm  # using algo

        algo.session_starting += self._on_session_capture_started
        algo.session_capture_ending += self.on_session_capture_ended
        algo.property_changed += self._on_algorithm_property_changed
        algo.relay_transitions(self, wait=False)  # NB: must be done AFTER creation of previous `self.machine` instance

        shift_xyz_handler = self._shift_xyz_handler = ShiftRecommendationController(algo=algo)
        # NB: could use the shift_xyz_handler.property_changed callback handler with LAST_PROCESSED_SHIFT_XYZ name too:
        shift_xyz_handler.set_processed_handler(self._handle_processed_shift_xyz)
        #

        def sync_algo_system_state(_, new_state):
            self._algorithm.system_state = new_state
        self.events.state_changed += sync_algo_system_state
        algo.system_state = self._state  # to be sure

        self._analysis = analysis
        if analysis is not None:
            analysis.pellet_misplaced_monitor.dcs_config = algo.diamond_triangle_config

        self._inference = inference
        inference.pose_response_ready += self._on_pose_changed
        inference.detection_result_ready += self._on_detection_result_ready
        inference.segmentation_finished += self._on_inference_segmentation_finished

        pellet_machine = self._pellet_machine = PelletAutomationController(
            algo,
            msg_handler,
            pellet_device,
        )
        pellet_events = pellet_machine.events
        pellet_events.state_changed += self._on_pellet_state_changed
        pellet_events.pellet_loading += self._on_pellet_loading
        pellet_events.pellet_loaded += self._on_pellet_loaded
        pellet_events.pellet_sent += self._on_pellet_sent
        pellet_events.pellet_load_failed += self._on_pellet_load_failed
        pellet_events.pellet_released += self._on_pellet_released
        self._last_pellet_loaded_perf_c = -math.inf
        self._last_pellet_loading_perf_c = -math.inf
        self._last_pellet_failed_loaded_perf_c = -math.inf

        intersession_machine = self._intersession = IntersessionMachine(
            algorithm=algo,
            inference=inference,
        )
        intersession_machine.events.on_analysis_ended += self._on_intersession_analysis_ended
        intersession_machine.events.state_changed += self._on_intersession_state_changed

    @property
    def analysis(self) -> ReachAnalysis:
        return self._analysis

    @property
    def algorithm(self) -> BehaviorAlgorithm:
        return self._algorithm

    @property
    def pellet(self) -> PelletAutomationController:
        return self._pellet_machine

    @property
    def pellet_automation(self) -> PelletAutomationController:
        return self._pellet_machine

    @property
    def intersession(self) -> IntersessionMachine:
        return self._intersession

    @property
    def project(self) -> ProjectInfo:
        return self._project_info

    @project.setter
    def project(self, value: ProjectInfo):
        logger.verbose("Received new project-info, relaying to event manager, algo and inference ..")
        self._project_info = value
        self._event_manager.project = value
        self._algorithm.project = value
        self._inference.project = value

    @property
    def shift_xyz_handler(self) -> ShiftRecommendationController:
        return self._shift_xyz_handler

    @property
    def shift_recommendations(self) -> ShiftRecommendationController:
        return self._shift_xyz_handler

    def after_enter_intersession(self, project_info: ProjectInfo, *, reason="NA"):
        algo = self._algorithm
        intersession = self._intersession
        inference = self._inference
        logger.verbose("enter_intersession: reason=%s, in-session=%s",
                       reason, algo.is_in_session)

        logger.info("processing session project %s", project_info)
        algo.session_processing_starting()
        with algo.set_allow_reentrant(True):
            intersession.perform_segmentation(project_info)
        inference.send_message(InferenceCommandMessageKind.ProcessOffline, (project_info, True))
        # pellet machine can react to system-state == intersession,
        # which is here the case (def *after*_enter_intersession):
        with algo.set_allow_reentrant(True):
            self._pellet_machine.environment_changed()

    def after_exit_intersession(self):
        with self._algorithm.set_allow_reentrant(True):
            self.exit_intersession_to_ready()

    def after_exit_intersession_to_ready(self):
        # ensure pellet goes back where necessary:
        self._pellet_machine.environment_changed(caller="exit_intersession_to_ready")

    @BehaviorAlgorithm.relay_func(wait=False)
    def _on_session_capture_started(self):
        project = self._project_info
        self._aborted_session_ids.discard(project.short_id)
        dcs_send_pos = self._pellet_device.last_dcs_set_position
        if dcs_send_pos is None:
            logger.warning("current dcs_send_pos None (DCS), diamond-triangle not calibrated?")
        p_now = self._session_started_perf_c = get_perf_now()
        pellet_recent_seen = self._algorithm.is_pellet_recently_seen()
        pellet_m = self._pellet_machine
        logger.verbose("session_capture_started: dcs_send_pos=%s prj.when=%s",
                       dcs_send_pos, project.when)
        # Ensure inference has the current session identity.
        project.send_position = self._pellet_device.last_set_position
        project.dcs_send_position = dcs_send_pos
        logger.info("Associated dcs_send_pos=%s with project", dcs_send_pos)
        if pellet_m.state == PelletState.monitoring and pellet_recent_seen:
            self._set_first_pellet_boundaries(project, 0)
        self._inference.project = project
    @BehaviorAlgorithm.relay_func(wait=False)
    def on_session_capture_ended(self, reason: RecordingEndingReason):
        cur_project = self._project_info.to_local_value()
        logger.verbose("capture_ended: project=%s", cur_project)
        algo = self._algorithm
        if reason == RecordingEndingReason.MANUAL_ABORT:
            self._aborted_session_ids.add(cur_project.short_id)
            self._inference.send_message(InferenceCommandMessageKind.SetOfflineToLive)
            return
        if not algo.active_config.pellet_delivery.retract_enabled:
            # then stays at current position, whatever it is,
            # it will be resumed/continued once intersession finishes (and inference comes back live).
            pass
        elif self._pellet_machine.state == PelletState.monitoring:
            with algo.set_allow_reentrant(True):
                self._pellet_machine.move_retract()

        if self.use_live_intertrial_analysis:
            logger.notice(
                "session ended: prj=%s intersession.state=%s system_machine.state=%s "
                "algo.system_state=%s pellet_machine.state=%s analysis=live-per-pellet",
                cur_project.short_id,
                self._intersession.state,
                self.state,
                algo.system_state,
                self._pellet_machine.state,
            )
            self._inference.send_message(InferenceCommandMessageKind.SetOfflineToLive)
            algo.end_session(cur_project, CaptureAnalysisResult.CAPTURE_ONLY)
            return

        can_perform_analysis = (
            algo.can_perform_intersession_analysis()
            and self._intersession.can_perform_segmentation(cur_project)
        )
        logger.notice(
            "session ended: prj=%s intersession.state=%s system_machine.state=%s algo.system_state=%s "
            "pellet_machine.state=%s intersession_enabled=%s session_mouse_seen=%s "
            "can_perform_analysis=%s",
            cur_project.short_id,
            self._intersession.state, self.state, algo.system_state,
            self._pellet_machine.state,
            algo.intersession_enabled, algo.session_mouse_seen,
            can_perform_analysis,
        )
        if can_perform_analysis:
            with algo.set_allow_reentrant(True):
                self.enter_intersession(
                    cur_project,
                    reason="capture-ended-and-can-perform-analysis",
                )
        else:
            self._inference.send_message(InferenceCommandMessageKind.SetOfflineToLive)
            algo.end_session(cur_project, CaptureAnalysisResult.CAPTURE_ONLY)

    @BehaviorAlgorithm.relay_func(wait=False)
    def _on_intersession_analysis_ended(self, project: ProjectInfo, result: CaptureAnalysisResult):
        if project.short_id in self._aborted_session_ids:
            logger.info("Ignoring analysis completion for aborted %s", project.short_id)
            return
        logger.verbose("intersession ended: trial=%s result=%s", project.short_id, result)
        algo = self._algorithm
        with algo.set_allow_reentrant(True):
            self.exit_intersession()

    @BehaviorAlgorithm.relay_func(wait=False)
    def _on_inference_segmentation_finished(self, project: ProjectInfo, success: bool, *, error: str="NA"):
        logger.verbose("got inference segmentation finished: %s ; err=%s prj=%s", success, error, project)
        self._inference.send_message(InferenceCommandMessageKind.SetOfflineToLive)

    def _evaluate_home_on_excessive_drift(self):
        # might be todo: convert to a detector
        algo = self._algorithm
        home_on_drift_cfg = algo.home_on_excessive_drift_distance_config
        nb_points = algo.diamond_triangle_drift_data_points_size
        #
        if not (
            home_on_drift_cfg.enabled
            and nb_points >= home_on_drift_cfg.min_samples
        ):
            return
        # also reset if distance is good,
        # so that we'll have to get min_samples data point before next check
        cur_drift = algo.get_diamond_triangle_drifts(reset=True, show_log=False)
        drift_dist = math.nan if cur_drift is None else cur_drift.distance
        if math.isnan(drift_dist) or drift_dist < home_on_drift_cfg.excessive_distance_threshold:
            return
        logger.notice("Measured motor drift too high (%.1fmm), executing home procedure",
                      drift_dist)
        self._event_manager.post_event_content(
            ApiEventKind.pelletDriftReset, data=dict(drift=dict(x=cur_drift.x, y=cur_drift.y, z=cur_drift.z)))
        self._pellet_machine.move_home()

    # @BehaviorAlgorithm.relay_func(wait=False)
    # not needed, already called by _pose_changed which has already it.
    def _handle_diamond_triangle_offset_changed(self, offset: Optional[Offset3DTuple]):
        if offset is None:
            return
        algo = self._algorithm
        if (
            # Ensure the pellet is at the delivery position.
            self._pellet_machine.state == PelletState.monitoring
            and self._pellet_machine.can_use_pellet_command()
        ):
            last_pos = self._pellet_device.last_position
            if last_pos is not None:
                if not self._is_handling_diamond_triangle:
                    self._is_handling_diamond_triangle = True
                    logger.info("Starting handling diamond-triangle offset ; current offset=%s pos=%s",
                                offset.humanize(), last_pos.humanize())
                    # ensure we get refreshed data:
                    algo.get_diamond_triangle_drifts(reset=True, show_log=False)
                    # don't show log, to not show most likely bad value due to previous motor move
                algo.handle_diamond_triangle_offset(offset, last_pos)
                # if not algo.is_in_session:
                self._evaluate_home_on_excessive_drift()
        else:
            if self._is_handling_diamond_triangle:
                self._is_handling_diamond_triangle = False
                algo.get_diamond_triangle_drifts(show_log=True)

    def _handle_triangle_pellet_offset_changed(self, offset: Optional[Offset3DTuple]):
        if offset is None:  # not sure we should not let it pass to algo
            return
        self._algorithm.triangle_pellet_offset = offset

    def _handle_star_triangle_offset_changed(self, offset: Optional[Offset3DTuple]):
        if offset is None:
            return
        pellet_machine = self._pellet_machine
        if not pellet_machine.can_use_pellet_command():
            # never consider any release or cover check when pellet cannot be used yet.
            return
        algo = self._algorithm
        # only check cover if not in session and pellet covered state is True (== covered) and in monitoring
        check_cover_distance = not algo.is_in_session and (
            (pellet_machine.state == PelletState.monitoring
             and pellet_machine.covered_state is True)
        )
        if check_cover_distance:
            algo.handle_cover_pellet_offset(offset)
            # ofc never consider the check release position when we checked the cover one
            return
        # otherwise, given can_use_pellet_command() is True (check above),
        # we know we have to check release pos distance if state is monitoring and covered state is False ( == released)
        check_release_distance = (
            pellet_machine.state == PelletState.monitoring
            and pellet_machine.covered_state is False
        )
        if check_release_distance:
            algo.handle_release_pellet_offset(offset)

    def _handle_pellet_uncover(self, response: PoseResponse):
        project = self._project_info
        algo = self._algorithm
        active_cfg = self._algorithm.active_config
        if not (algo.is_in_session and active_cfg.pellet_delivery.is_pellet_cover_enabled):
            return
        pellet_m = self._pellet_machine
        if pellet_m.covered_state is False:  # already uncovered/released
            return
        if not math.isfinite(project.first_pellet_delivery_offset):
            return
        uncov_cfg = active_cfg.pellet_uncover
        min_y = math.inf
        max_y = -math.inf
        for part in AllHandsParts:
            part_3d = response.locations_3d.get(part, None)
            if part_3d is not None:
                if part_3d.y < min_y:
                    min_y = part_3d.y
                if part_3d.y > max_y:
                    max_y = part_3d.y
        perf_now = get_perf_now()
        valid = max_y < uncov_cfg.min_y_dcs
        ctx = self._algorithm.uncover_context
        prev_valid = ctx.y_dcs_valid
        if not prev_valid and valid:
            logger.verbose("setting pellet-uncover valid ; dist: min=%.1f max=%.1f loc3d=%s",
                           min_y, max_y, response.locations_3d)
            ctx.start_min_y = min_y
        elif not valid and prev_valid:
            logger.verbose("unsetting pellet-uncover valid ; max_dist=%.1f loc3d=%s",
                           max_y, response.locations_3d)
        if valid:
            if not math.isfinite(ctx.start_y_dcs_valid_perf_c):
                ctx.start_y_dcs_valid_perf_c = perf_now
        else:
            # as well, so that compare with minimum duration threshold give expected result
            ctx.start_y_dcs_valid_perf_c = perf_now

        ctx.y_dcs_valid = valid

    @BehaviorAlgorithm.relay_func(wait=False)
    def _on_pose_changed(self, response: PoseResponse):
        p_now = get_perf_now()
        analysis = self._analysis
        algo = self._algorithm
        if algo.is_in_session and not algo.session_mouse_seen and response.mouse_seen:
            logger.success("session first mouse_seen: parts=%s locations=%s", response.parts_flags, response.locations)
        if __debug__:
            t_last = getattr(self, "_last_pose_changed_logged", 0)
            p_now = get_perf_now()
            if p_now - t_last >= 30:
                logger.debug("pose_changed: %s", response.round(2))
                self._last_pose_changed_logged = p_now
        #
        pellet_3d = response.locations_3d.get(SceneElement.Pellet)
        analysis.pellet_misplaced_monitor.update(pellet_3d)
        #
        self._handle_diamond_triangle_offset_changed(
            response.get_parts_3d_offset(SceneElement.Diamond, SceneElement.Triangle))

        self._handle_star_triangle_offset_changed(
            response.get_parts_3d_offset(SceneElement.Star, SceneElement.Triangle))

        self._handle_triangle_pellet_offset_changed(
            response.get_parts_3d_offset(SceneElement.Triangle, SceneElement.Pellet))
        #
        algo.update_parts_seen(response)  # replace many previous update_xxx_seen()
        new_pellet_recently_seen = algo.is_pellet_recently_seen()
        if math.isinf(self._last_pellet_loaded_perf_c) and new_pellet_recently_seen:
            # ensure ok if pellet already loaded on start
            # take the min of response and p_now for loading_perf_c:
            self._last_pellet_loading_perf_c = min(response.perf_c, p_now)
            # so that loaded_perf_c is always >= than loading.
            self._last_pellet_loaded_perf_c = p_now
            logger.info("set first last_pellet_loading=%.4f and last_pellet_loaded=%.4f",
                        self._last_pellet_loading_perf_c, self._last_pellet_loaded_perf_c)
        #
        self._handle_pellet_uncover(response)
        self._pellet_machine.pellet_seen(response.pellet_seen)

    def _set_first_pellet_boundaries(self, project: ProjectInfo, t_rel_start: float):
        if not math.isfinite(project.first_pellet_delivery_offset):
            logger.debug("set first pellet delivery offset=%.3f", t_rel_start)
            project.first_pellet_delivery_offset = t_rel_start
        #
        if (
            math.isfinite(project.first_pellet_delivery_offset)
            and not math.isfinite(project.first_pellet_presentation_offset)
            and self._pellet_machine.covered_state is False
        ):
            logger.debug("set first pellet presentation offset=%.3f", t_rel_start)
            project.first_pellet_presentation_offset = t_rel_start

    @BehaviorAlgorithm.relay_func(wait=False)
    def _on_algorithm_property_changed(self, name: str, new_value, old_value):
        pellet_dev = self._pellet_device
        props = BehaviorAlgoProps

        if name == props.AUTO_CORRECT_MOTOR_DRIFT:
            pellet_dev.set_auto_correct_motor_drift(new_value)

        elif name == props.ALGO_PAUSED:
            algo = self._algorithm
            if new_value and algo.pellet_delivery_config.home_on_pause_enabled:
                if algo.status != BehaviorAlgoStatus.IDLE:
                    with algo.set_allow_reentrant(True):
                        try:
                            self._pellet_machine.move_home(force=True)
                        except Exception as err:
                            logger.warning("pellet home failed while pausing: %s", err)

        elif name == props.DIAMOND_TRIANGLE_CONFIG:
            self._analysis.pellet_misplaced_monitor.dcs_config = new_value

    def _on_pellet_loading(self):
        p_now = get_perf_now()

        # ensure this new loading was preceded by a successful pellet_loaded:
        consumed = (
            self._last_pellet_loaded_perf_c >
            self._last_pellet_loading_perf_c >
            self._last_pellet_failed_loaded_perf_c
        )
        logger.verbose("on_pellet_loading: consumed=%s last_loaded=%.4f last_loading=%.4f  last_failed=%.4f",
                    consumed, self._last_pellet_loaded_perf_c, self._last_pellet_loading_perf_c,
                    self._last_pellet_failed_loaded_perf_c)
        self._last_pellet_loading_perf_c = p_now

    def _on_pellet_loaded(self):
        p_now = get_perf_now()
        self._last_pellet_loaded_perf_c = p_now
        logger.verbose("received pellet_loaded p_now=%.4f", self._last_pellet_loaded_perf_c)
        self._algorithm.pellet_loaded()

    def _on_pellet_load_failed(self, *, consecutive: int):
        logger.verbose("received pellet_load_failed consecutive=%s", consecutive)
        self._last_pellet_failed_loaded_perf_c = get_perf_now()

    def _on_pellet_state_changed(self, old_value, new_value):
        logger.verbose("pellet_state_changed: %s -> %s", old_value, new_value)
        algo = self._algorithm
        if new_value == PelletState.releasing:
            if algo.is_in_session:
                algo.pellet_uncover_context.has_released = True

    def _on_pellet_sent(
        self,
        *,
        perf_c: float,
        context: Optional[str] = None,
    ):
        if self._algorithm.is_in_session:
            project = self._project_info
            if not math.isfinite(project.first_pellet_delivery_offset):
                t_delivered = perf_c - self._algorithm.recording_start_perf_c
                self._set_first_pellet_boundaries(project, t_delivered)

    def _on_pellet_released(self, *, perf_c: float):
        project = self._project_info
        # for some reason the cover arm looks to sometimes still be finishing its move up to ~2-3 frames after
        # the perf_c we receive, it might be it's related to its inertia.
        perf_c += 0.012  # small correction for best result
        algo = self._algorithm
        logger.debug(
            "_on_pellet_released: perf_c=%.2f in_session=%s sess_started=%.2f project=%s",
            perf_c, algo.is_in_session, self._session_started_perf_c, project)
        if algo.is_in_session:
            self._set_first_pellet_boundaries(project, perf_c - algo.recording_start_perf_c)

    def _on_intersession_state_changed(self, old, new):
        self._algorithm.intersession_state = new

    @BehaviorAlgorithm.relay_func(wait=False)
    def _on_detection_result_ready(self, prj: ProjectInfo, res: IntersessionResponse):
        if prj.short_id in self._aborted_session_ids:
            logger.info("Ignoring detection result for aborted %s", prj.short_id)
            return
        if prj.short_id != self._project_info.short_id:
            logger.warning(
                "Ignoring detection result for non-current session %s (current=%s)",
                prj.short_id,
                self._project_info.short_id,
            )
            return
        logger.success("Intersession analysis result: prj=%s result=%s", prj, res)
        self._shift_xyz_handler.put_intersession_response(prj, res)
        #
        algo = self._algorithm
        algo.set_previous_intersession_analysis_rsp(prj, res)
        #
        if res.food_consumed > 0:
            algo.increase_pellets_consumed(res.food_consumed)
        if res.successful_reaches > 0:
            algo.increase_successful_reaches(res.successful_reaches)
        # NB: now using pellet-sent event to count presented.
        # if res.pellets_presented > 0:
        #     algo.increase_pellets_presented(res.pellets_presented)
        if res.total_reaches > 0:
            algo.increase_pellet_total_reaches(res.total_reaches)
        #

    def _handle_processed_shift_xyz(self, project: ProjectInfo, shift: Offset3DTuple):
        logger.success("Received processed shift xyz: %s ; project=%s", shift.round(1), project)
        return self._apply_processed_shift_xyz(shift)

    def _apply_processed_shift_xyz(self, shift: Offset3DTuple) -> Optional[str]:
        """Shift the send position by `shift`. Returns None only when every shifted axis was
        sent to the board; otherwise why not (no pellet device, the shift is disabled, a
        shifted axis would leave the configured travel, or a SET was not queued), so the
        caller records the shift as not applied."""
        algo = self._algorithm
        dev = self._pellet_device
        if dev is None:
            logger.debug("pellet_device None")
            return "no pellet device"
        if not algo.intersession_pellet_shift_enabled:
            logger.debug("intersession_pellet_shift_enabled False")
            return "the intersession shift is disabled"
        # The shift is in DCS (true mm); set_x/y/z take motor (commanded) mm, and only the
        # DCS converts between them. It is None while held off (stale, or live 3D off), which
        # can happen after the session's DCS send position was taken: the shift is refused.
        cfg = algo.diamond_triangle_config
        if cfg is None:
            logger.error("Not applying the pellet send_position shift %s: no coordinate system (DCS) "
                         "to convert it to motor coordinates", shift.round(1))
            return "no coordinate system to convert the shift"
        delta = cfg.motor_delta(shift)
        # All axes or none: a shift applied on some axes only would present at a position
        # neither the old one nor the shifted one.
        if dev.refuse_shift_outside_travel(delta):
            logger.error("Not applying the pellet send_position shift %s: a shifted axis would leave "
                         "the configured travel, so no axis is shifted", shift.round(1))
            return "a shifted axis would leave the configured travel"
        logger.notice("applying pellet send_position shift: %s (motor %s)", shift.round(1), delta.round(2))
        not_queued = []
        for idx, (dcs_val, val, meth) in enumerate((
            (shift[0], delta[0], dev.set_x),
            (shift[1], delta[1], dev.set_y),
            (shift[2], delta[2], dev.set_z),
        )):
            coord = "XYZ"[idx]
            if dcs_val != 0:
                logger.debug("applying shift-%s with: %.1f (motor %.2f)", coord, dcs_val, val)
                token = meth(val, absolute=False, sender="processed_shift_xyz")
                if token is None:
                    logger.error("Could not apply shift-%s ; command not successfully sent", coord)
                    not_queued.append(coord)
            else:
                logger.debug("%s == 0 ; skip", coord)
        if not_queued:
            return ", ".join(f"shift-{coord}" for coord in not_queued) + " was not queued"
        return None

    # region State Machine Requirements
    # Methods required for model_override=True to work.
    def trigger(self):
        """Trigger"""

    def may_trigger(self):
        """Trigger"""

    def enter_intersession(self, project_info: ProjectInfo, *, reason: str="NA"):
        """Enter intersession"""

    def may_enter_intersession(self):
        """May Enter intersession"""

    def reenter_intersession(self, project_info: ProjectInfo, *, reason: str="NA"):
        """ReEnter intersession (from previous intersession)"""

    def may_reenter_intersession(self):
        """May ReEnter intersession"""

    def exit_intersession(self):
        """Exit intersession"""

    def exit_intersession_to_ready(self):
        """Exit intersession"""

    def may_exit_intersession(self):
        """Exit intersession"""

    def may_exit_intersession_to_ready(self):
        """Exit intersession"""

    def is_ready(self):
        """Is ready"""

    def is_intersession(self):
        """Is intersession"""
    # endregion

    transitions = transitions_allow_functions([
        dict(
            trigger=enter_intersession,
            source=SystemState.ready,
            dest=SystemState.intersession,
            after=after_enter_intersession,
        ),

        dict(
            trigger=reenter_intersession,
            source=SystemState.intersession,
            dest=SystemState.intersession,
            after=after_enter_intersession,
        ),

        dict(  # previous behavior
            trigger=exit_intersession,
            source=SystemState.intersession,
            dest=SystemState.intersession,
            after=after_exit_intersession,
        ),

        dict(
            trigger=exit_intersession_to_ready,
            source=SystemState.intersession, dest=SystemState.ready,
            after=after_exit_intersession_to_ready,
        )
    ])
