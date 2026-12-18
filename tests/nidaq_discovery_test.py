import pytest

from reachaq.app.model.nidaq_discovery import _optional_device_property


class _DaqError(Exception):
    def __init__(self, error_code):
        super().__init__(f"DAQ error {error_code}")
        self.error_code = error_code


class _Device:
    def __init__(self, error_code):
        self._error_code = error_code

    @property
    def capability(self):
        raise _DaqError(self._error_code)


def test_optional_device_property_ignores_unsupported_capability():
    assert _optional_device_property(_Device(-200197), "capability", _DaqError) is None


def test_optional_device_property_propagates_other_daq_errors():
    with pytest.raises(_DaqError, match="DAQ error -1"):
        _optional_device_property(_Device(-1), "capability", _DaqError)



def test_a_probe_that_cannot_be_started_is_a_discovery_error(monkeypatch):
    # B3-19: only a timeout was caught; an OSError from starting the child escaped.
    from reachaq.app.model import nidaq_discovery

    def cannot_start(*_args, **_kwargs):
        raise OSError(14, "Bad address")

    monkeypatch.setattr(nidaq_discovery, "is_simulation", lambda: False)
    monkeypatch.setattr(nidaq_discovery.subprocess, "run", cannot_start)

    devices, error = nidaq_discovery.discover_nidaq_devices()

    assert devices == ()
    assert "Bad address" in error
