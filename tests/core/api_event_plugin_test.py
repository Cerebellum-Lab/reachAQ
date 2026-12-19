"""Coalesced repeats are not sent to API clients a second time (B6-06)."""
from reachaq.core.api import ApiOptions
from reachaq.core.event.api_event_plugin import ApiEventPlugin


class _Service:
    def __init__(self):
        self.sent = []

    def send_event(self, info):
        self.sent.append(info)


def test_a_repeat_record_is_not_sent_again():
    plugin = ApiEventPlugin(ApiOptions(enabled=False))
    service = plugin._service = _Service()
    plugin.process_event("first", 0)
    plugin.process_event("last of the run", 2)
    plugin.process_event("next", 0)
    assert service.sent == ["first", "next"]
