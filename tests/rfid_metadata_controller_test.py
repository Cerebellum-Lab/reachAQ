import logging

from reachaq.device.rfid_reader import RfidTagRead

from reachaq.app.model.rfid_metadata_controller import RfidMetadataController


TAG = "360002353933099"


class _Reader:
    def __init__(self, *, on_tag, on_status, device="/dev/rfid", **_options):
        self.on_tag = on_tag
        self.on_status = on_status
        self.device = device
        self.started = False

    def start(self):
        self.started = True

    def stop(self):
        self.started = False


class _Registry:
    def resolve_rfid(self, rfid):
        assert rfid == TAG
        return None

    def last_complete_import(self):
        return None


class _AppModel:
    def __init__(self):
        self.calls = []

    def handle_rfid_scan(self, record, **kwargs):
        self.calls.append((record, kwargs))
        return "unknown"


def test_reader_scan_and_registry_miss_are_logged(caplog):
    caplog.set_level(
        logging.INFO,
        logger="reachaq.app.model.rfid_metadata_controller",
    )
    app_model = _AppModel()
    controller = RfidMetadataController(
        app_model=app_model,
        registry=_Registry(),
        dispatch=lambda callback: callback(),
        reader_factory=_Reader,
        device="/dev/rfid",
    )

    controller._on_tag(RfidTagRead(TAG, b"frame", 1.0))

    assert app_model.calls[0][1]["scanned_rfid"] == TAG
    messages = [entry.getMessage() for entry in caplog.records]
    assert f"RFID scan received: rfid={TAG}" in messages[0]
    assert any(
        f"RFID registry lookup: rfid={TAG} matched=False" in message
        for message in messages
    )


def _status_controller(clock):
    from reachaq.device.rfid_reader import RfidReaderState, RfidReaderStatus

    applied = []

    class _StatusAppModel(_AppModel):
        def set_rfid_reader_status(self, status):
            applied.append((status.state.value, status.reason))

    controller = RfidMetadataController(
        app_model=_StatusAppModel(),
        registry=_Registry(),
        dispatch=lambda callback: callback(),
        reader_factory=_Reader,
        device="/dev/rfid",
        clock=lambda: clock["now"],
        status_repeat_log_seconds=600.0,
    )

    def publish(state, reason=""):
        controller._on_status(RfidReaderStatus(RfidReaderState(state), "/dev/rfid", reason))

    return controller, applied, publish


def test_an_absent_reader_is_reported_once_then_at_most_every_ten_minutes(caplog):
    # A configured reader that is not plugged in retried every 10 s and logged
    # two warnings each time, about 5.8 MB a day.
    caplog.set_level(logging.INFO, logger="reachaq.app.model.rfid_metadata_controller")
    clock = {"now": 0.0}
    controller, applied, publish = _status_controller(clock)
    missing = "[Errno 2] could not open port /dev/rfid"

    publish("connecting")
    publish("reconnecting", missing)
    for _ in range(59):  # ten minutes of retries, 10 s apart
        clock["now"] += 10.0
        publish("reconnecting")
        publish("reconnecting", missing)

    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 2, messages
    assert "state=reconnecting" in messages[1] and missing in messages[1]
    # The operator's status keeps the error, applied once.
    assert applied == [("connecting", ""), ("reconnecting", missing)]
    assert controller.reader_status.reason == missing

    clock["now"] += 10.0
    publish("reconnecting")
    publish("reconnecting", missing)
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 3
    assert "unchanged" in messages[2] and "60 repeats" in messages[2]
    assert caplog.records[2].levelno == logging.WARNING


def test_a_change_of_state_or_reason_is_logged_and_applied_at_once(caplog):
    caplog.set_level(logging.INFO, logger="reachaq.app.model.rfid_metadata_controller")
    clock = {"now": 0.0}
    controller, applied, publish = _status_controller(clock)

    publish("reconnecting", "port missing")
    publish("reconnecting", "permission denied")
    publish("ready")
    publish("reconnecting", "port missing")
    publish("failed", "pyserial is required")

    assert [state for state, _ in applied] == [
        "reconnecting", "reconnecting", "ready", "reconnecting", "failed"]
    assert len(caplog.records) == 5
    assert caplog.records[-1].levelno == logging.ERROR
