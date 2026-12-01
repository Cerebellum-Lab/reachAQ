import pytest

# See spinnaker_cam_test.py: PySpin is a vendor wheel, present on the rig.
PySpin = pytest.importorskip("PySpin")

from reachaq.video.camera import spinnaker_cam
from reachaq.video.camera.spinnaker_cam import SpinCam, SpinCamDefaultParams
from reachaq.video.video_manager import VideoManager


class _NoCameras:
    """A Spinnaker system with no cameras, so no test opens the rig's own."""

    def GetCameras(self):
        return self

    def GetBySerial(self, serial):
        return None

    def Clear(self):
        pass


@pytest.fixture(autouse=True)
def _no_spinnaker_system(monkeypatch):
    monkeypatch.setattr(spinnaker_cam, "_start_spincam_lib_instance", lambda: None)
    monkeypatch.setattr(spinnaker_cam, "sSystem", _NoCameras())


def _apply_url(url):
    """What VideoManager.create_camera does before init(), without the hardware."""
    cam = SpinCam("12345678", "camera1")
    _, parameters = VideoManager.parse_params(url)
    for name, value in parameters.items():
        cam.set_property(name, value)
    return cam


def test_a_url_without_gain_or_gamma_keeps_the_float_defaults():
    # The defaults reach set_property as floats, not strings; literal_eval of a
    # float raised, and the capture child reported "Could not create camera".
    cam = _apply_url("spinnaker://12345678?fps=150&width=256&height=256")
    assert cam._gain == SpinCamDefaultParams.gain
    assert cam._gamma == SpinCamDefaultParams.gamma


@pytest.mark.parametrize("text, expected", [("2.5", 2.5), ("None", None), ("3", 3)])
def test_gain_and_gamma_from_the_url_are_still_parsed(text, expected):
    cam = _apply_url(f"spinnaker://12345678?gain={text}&gamma={text}")
    assert cam._gain == expected
    assert cam._gamma == expected
