import threading
from types import SimpleNamespace

from reachaq.inference import InferenceMonitorDataMsg
from reachaq.app.model.inference_model import InferenceModel


def _make_model():
    model = InferenceModel.__new__(InferenceModel)
    model._is_enabled = True
    model._live_recording_closed_event = threading.Event()
    model._live_recording_closed_session_id = None
    return model


def test_pose_writer_acknowledgement_is_scoped_to_session():
    model = _make_model()
    expected = SimpleNamespace(short_id="trial-2")
    stale = SimpleNamespace(short_id="trial-1")

    model.prepare_session_recording(expected)
    model._handle_monitor_data_proc_msg(
        InferenceMonitorDataMsg.LIVE_RECORDING_CLOSED,
        ((stale,), {}),
    )
    assert not model.wait_session_pose_closed(expected, timeout=0.01)

    model._handle_monitor_data_proc_msg(
        InferenceMonitorDataMsg.LIVE_RECORDING_CLOSED,
        ((expected,), {}),
    )
    assert model.wait_session_pose_closed(expected, timeout=0.01)


def test_disabled_inference_has_no_pose_writer_to_wait_for():
    model = _make_model()
    model._is_enabled = False

    assert model.wait_session_pose_closed(
        SimpleNamespace(short_id="trial-1"),
        timeout=0,
    )



def _live_result_model():
    model = _make_model()
    model._pair_offsets_2_handler = {}
    model._parts_offsets = {}
    model._last_live_sequence = -1
    seen = []
    model.pose_response_ready = lambda response: seen.append(response.sequence)
    return model, seen


def _deliver(model, *sequences):
    for sequence in sequences:
        model._handle_monitor_data_proc_msg(
            InferenceMonitorDataMsg.POSE_RESULT_READY,
            ((SimpleNamespace(sequence=sequence),), {}),
        )


def test_a_live_pose_older_than_the_last_one_delivered_is_dropped():
    # B4-05: four workers share one queue; a late pose 5 came after 6 to 9.
    model, seen = _live_result_model()

    _deliver(model, 4, 6, 7, 8, 9, 5, 10)

    assert seen == [4, 6, 7, 8, 9, 10]


def test_live_pose_sequences_start_again_with_a_new_result_process():
    model, seen = _live_result_model()
    _deliver(model, 0, 1, 2)

    model._last_live_sequence = -1  # what start() does for a new result process
    _deliver(model, 0, 1)

    assert seen == [0, 1, 2, 0, 1]


def test_the_project_setter_does_not_wait_for_a_result_process_that_died():
    # B4-07: the setter waited for the acknowledgement with no timeout.
    from reachaq.app.model import inference_model

    model = InferenceModel.__new__(InferenceModel)
    model._project = None
    model._data_monitor_cmd_ack_event = threading.Event()
    model._data_monitor_cmd_queue = SimpleNamespace(put=lambda _item: None)
    alive = [True]
    model._data_monitor_proc = SimpleNamespace(is_alive=lambda: alive[0])
    threading.Timer(0.3, lambda: alive.__setitem__(0, False)).start()

    setter = threading.Thread(target=setattr, args=(model, "project", SimpleNamespace(short_id="p")),
                              daemon=True)
    setter.start()
    setter.join(5.0)

    assert not setter.is_alive(), "the setter still waits for a dead process"
    assert inference_model.PROJECT_ACK_TIMEOUT_S >= 5
