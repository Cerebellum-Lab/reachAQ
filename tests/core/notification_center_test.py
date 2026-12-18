import threading

from reachaq.core.notification.notification_center import NotificationCenter


def test_a_raising_observer_does_not_stop_the_fan_out(caplog):
    # B5-08: the first exception skipped every later observer, so cameras
    # later in the list never got ENABLE or DISABLE_RECORDING.
    center = NotificationCenter()
    calls = []

    def broken(notification):
        calls.append("broken")
        raise RuntimeError("queue closed")

    center.add_observer("trigger", broken)
    center.add_observer("trigger", lambda notification: calls.append("good"))

    center.post_notification(event_type="trigger")

    assert calls == ["broken", "good"]
    assert "queue closed" in caplog.text


def test_an_observer_may_change_observers_and_post_again():
    # B5-23: the subscriber lock was held during callbacks, so this deadlocked.
    center = NotificationCenter()
    seen = []

    def first(notification):
        seen.append(notification.event_type)
        center.remove_observer("a", first)
        center.add_observer("b", lambda n: seen.append(n.event_type))
        center.post_notification(event_type="b")

    center.add_observer("a", first)
    worker = threading.Thread(
        target=center.post_notification, kwargs={"event_type": "a"}, daemon=True)
    worker.start()
    worker.join(2)

    assert not worker.is_alive()
    assert seen == ["a", "b"]
