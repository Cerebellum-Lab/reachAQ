"""Section keys: unknown ones are named (B6-07); nested keys are kept (B6-08)."""
import io

import pytest
import yaml

from reachaq.core.configuration import SystemConfigurationDumper, SystemConfigurationLoader
from reachaq.core.configuration.camera_configuration import CameraConfiguration


def _load(text):
    return yaml.load(io.StringIO(text), SystemConfigurationLoader)


def test_an_unknown_key_is_a_value_error_that_names_the_section_and_key():
    with pytest.raises(ValueError, match=r"CameraConfiguration: unknown setting\(s\) isEnabld"):
        _load("!CameraConfiguration\nid: 1\nname: left\nisEnabld: true\n")


def test_camera_params_keys_come_back_as_written():
    camera = _load("!CameraConfiguration\nid: 1\nname: left\nparams:\n  ExposureAuto: 'Off'\n  my key: 3\n")
    assert camera.params == {"ExposureAuto": "Off", "my key": 3}


def test_a_dump_and_load_keeps_params_and_names():
    camera = CameraConfiguration(id=1, name="camLeft", params={"ExposureAuto": "Off", "fps": 150})
    text = yaml.dump(camera, Dumper=SystemConfigurationDumper)
    again = _load(text)
    assert again.params == camera.params
    assert again.name == "camLeft"
