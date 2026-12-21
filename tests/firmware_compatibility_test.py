import threading
from pathlib import Path

import pytest

from reachaq.app.model.firmware_compatibility import (
    FirmwareCompatibilityPolicy, IoModuleCompatibilityPolicy,
)


def test_policy_accepts_exact_legacy_version_with_visible_fallback():
    result = FirmwareCompatibilityPolicy.load().evaluate("2.0.0")

    assert result.commands_allowed
    assert "time_sync" in result.optional_capabilities
    assert result.reported_capabilities == ()


def test_policy_rejects_unknown_or_wrong_connection_type():
    policy = FirmwareCompatibilityPolicy.load()

    assert not policy.evaluate("9.9.9").commands_allowed
    assert not policy.evaluate("0.1.0", emulation=False).commands_allowed
    assert policy.evaluate("0.1.0", emulation=True).commands_allowed


def test_policy_reports_board_timing_capabilities():
    result = FirmwareCompatibilityPolicy.load().evaluate(
        "Pellet: 2.1.0", wire_schema_version=1, capabilities=0b111,
    )

    assert result.commands_allowed
    assert result.reported_capabilities == (
        "timing_trailer", "time_sync", "finite_stim3_pulse",
    )


SYNTHETIC_POLICY = """
schema_version: 1
board_type: pellet_module
versions:
  - version: 9.9.9
    wire_schema_version: 1
    required_capabilities:
      - timing_trailer
      - time_sync
      - finite_stim3_pulse
    optional_capabilities: []
    hardware_release: synthetic
    qualification_status: test_only
"""


def test_requirement_enforcement_still_rejects_a_missing_capability(tmp_path):
    """A version that DOES declare requirements must still reject a short board.

    Written against a synthetic policy rather than a shipped version, because
    no shipped firmware declares required capabilities today: v2.1.0 asked for
    three its firmware never implemented, and requiring them rejected every
    real board. Pointing this at a real version again would delete the only
    coverage of the enforcement path the moment the policy changed - and that
    path is what protects the rig when a firmware finally does report
    capabilities.
    """
    policy_file = tmp_path / "policy.yaml"
    policy_file.write_text(SYNTHETIC_POLICY, encoding="utf-8")

    result = FirmwareCompatibilityPolicy.load(policy_file).evaluate(
        "9.9.9", wire_schema_version=1, capabilities=0b011,
    )

    assert not result.commands_allowed
    assert result.missing_capabilities == ("finite_stim3_pulse",)


def test_shipped_v2_1_0_runs_without_capability_reporting():
    """The real v2.1.0 firmware answers no capability query at all.

    Verified on the rig and against the release source (commit 6f3fd6d): its
    command set has no counterpart to CAPABILITIES_REQUEST (0x23) or
    TIME_SYNC_REQUEST (0x1F). A board reporting nothing must still run, with
    the three timing capabilities simply absent.
    """
    result = FirmwareCompatibilityPolicy.load().evaluate(
        "2.1.0", wire_schema_version=1, capabilities=0,
    )

    assert result.commands_allowed
    assert result.missing_capabilities == ()
    assert "time_sync" in result.optional_capabilities


def test_a_required_capability_is_asked_for_before_it_is_judged():
    """The connect check read a bitmask the board had never been asked for.

    So a required capability could never be satisfied: the mask was still
    zero when it was evaluated, and 2.3.0 - the first firmware that can
    answer - was refused with "Required capability mismatch". Found by
    flashing it and watching the host refuse to connect.
    """
    from types import SimpleNamespace
    from reachaq.app.model.hardware_model import HardwareModel

    model = HardwareModel.__new__(HardwareModel)
    model._board_capabilities = 0
    model._board_capabilities_received = threading.Event()
    asked = []

    def request_capabilities():
        asked.append(True)
        # What the board does a moment later, on its own thread.
        model._board_capabilities = 0x4
        model._board_capabilities_received.set()
        return True

    device = SimpleNamespace(device_interface=SimpleNamespace(
        request_capabilities=request_capabilities))

    HardwareModel._request_board_capabilities(model, device)

    assert asked == [True]
    assert model._board_capabilities == 0x4


def test_a_board_that_cannot_answer_is_not_treated_as_a_failure():
    """Silence is what every firmware through 2.2.0 does.

    Those versions list their capabilities as optional precisely because they
    report none, so a timeout here has to leave the mask alone and let the
    policy decide rather than refusing the connection.
    """
    from types import SimpleNamespace
    from reachaq.app.model.hardware_model import HardwareModel

    model = HardwareModel.__new__(HardwareModel)
    model._board_capabilities = 0
    model._board_capabilities_received = threading.Event()

    for interface in (
        SimpleNamespace(device_interface=None),
        SimpleNamespace(device_interface=SimpleNamespace(
            request_capabilities=lambda: False)),
    ):
        HardwareModel._request_board_capabilities(model, interface)
        assert model._board_capabilities == 0


def test_policy_names_the_sync_role_capabilities():
    result = FirmwareCompatibilityPolicy.load().evaluate(
        "Pellet: 2.1.0", wire_schema_version=1, capabilities=0b110011,
    )

    assert result.reported_capabilities == (
        "timing_trailer", "time_sync", "sync_listener", "timekeeper",
    )


def test_2_3_1_is_listed_and_a_v1_2_board_reporting_0x04_is_accepted():
    """A pellet v1.2 board on 2.3.1 has no enable net and so no bit 6."""
    result = FirmwareCompatibilityPolicy.load().evaluate(
        "Pellet: 2.3.1", wire_schema_version=1, capabilities=0x04,
    )

    assert result.supported
    assert result.commands_allowed
    assert result.reported_capabilities == ("finite_stim3_pulse",)
    assert result.required_capabilities == ("finite_stim3_pulse",)


def test_2_3_1_names_stepper_driver_fault_for_a_v1_3_board_reporting_0x44():
    result = FirmwareCompatibilityPolicy.load().evaluate(
        "Pellet: 2.3.1", wire_schema_version=1, capabilities=0x44,
    )

    assert result.commands_allowed
    assert result.reported_capabilities == (
        "finite_stim3_pulse", "stepper_driver_fault",
    )
    assert "stepper_driver_fault" in result.optional_capabilities


def test_2_4_0_accepts_a_v1_2_board_reporting_0x217():
    """Pellet 2.4.0 on a v1.2 board: timing bits, pulse, clap listener and motion safety."""
    result = FirmwareCompatibilityPolicy.load().evaluate(
        "Pellet: 2.4.0", wire_schema_version=1, capabilities=0x217,
    )

    assert result.supported
    assert result.commands_allowed
    assert result.reported_capabilities == (
        "timing_trailer", "time_sync", "finite_stim3_pulse", "sync_listener", "stepper_motion_safety",
    )
    assert set(result.required_capabilities) == {
        "finite_stim3_pulse", "timing_trailer", "time_sync", "stepper_motion_safety",
    }


def test_2_4_0_accepts_a_v1_3_board_reporting_0x257():
    result = FirmwareCompatibilityPolicy.load().evaluate(
        "Pellet: 2.4.0", wire_schema_version=1, capabilities=0x257,
    )

    assert result.commands_allowed
    assert "stepper_driver_fault" in result.reported_capabilities
    assert "stepper_motion_safety" in result.reported_capabilities


def test_2_4_0_refuses_a_board_without_motion_safety():
    """A 2.4.0 build without bit 9 (the board-time work alone, 0x17) is not the released 2.4.0:
    the entry requires stepper_motion_safety so that only a host with STOP accepts it (H7)."""
    result = FirmwareCompatibilityPolicy.load().evaluate(
        "Pellet: 2.4.0", wire_schema_version=1, capabilities=0x17,
    )

    assert not result.commands_allowed
    assert result.missing_capabilities == ("stepper_motion_safety",)


def test_2_3_1_is_still_accepted_without_motion_safety():
    result = FirmwareCompatibilityPolicy.load().evaluate(
        "Pellet: 2.3.1", wire_schema_version=1, capabilities=0x04,
    )

    assert result.commands_allowed
    assert "stepper_motion_safety" not in result.required_capabilities


def test_2_4_0_refuses_a_board_without_time_sync():
    result = FirmwareCompatibilityPolicy.load().evaluate(
        "Pellet: 2.4.0", wire_schema_version=1, capabilities=0x215,
    )

    assert not result.commands_allowed
    assert result.missing_capabilities == ("time_sync",)


def test_every_capability_name_in_the_shipped_policy_is_known():
    """A name missing from CAPABILITY_BITS makes load() reject every version."""
    import yaml
    from pathlib import Path
    from reachaq.app.model.firmware_compatibility import CAPABILITY_BITS

    path = (Path(__file__).resolve().parents[1]
            / "src/reachaq/app/model/pellet-firmware-compatibility.yaml")
    record = yaml.safe_load(path.read_text(encoding="utf-8"))
    names = {
        name
        for item in record["versions"]
        for key in ("required_capabilities", "optional_capabilities")
        for name in item.get(key, ())
    }

    assert names <= set(CAPABILITY_BITS)
    FirmwareCompatibilityPolicy.load()


def test_bit_6_does_not_collide_with_the_bits_reserved_for_timing_and_io():
    from reachaq.app.model.firmware_compatibility import CAPABILITY_BITS

    assert CAPABILITY_BITS["stepper_driver_fault"] == 1 << 6
    assert CAPABILITY_BITS["sync_listener"] == 1 << 4
    assert CAPABILITY_BITS["timekeeper"] == 1 << 5
    # Bits 7 and 8 are reserved for the stepper home report; 9 is motion safety (2.4.0).
    assert CAPABILITY_BITS["stepper_motion_safety"] == 1 << 9
    assert not {1 << 7, 1 << 8} & set(CAPABILITY_BITS.values())
    assert len(set(CAPABILITY_BITS.values())) == len(CAPABILITY_BITS)


# The IO module's allowlist. The image has no MCUboot, so BOOTLOADER_COMMAND VERSION gets
# no answer and the policy keys on what the board does report: its node, the exact
# capability mask and the wire schema. 0x37 and 0x17 are the firmware README's (section
# Timekeeper): the timekeeper at node 8 reports 0x37, a node that only listens 0x17.

CONFIG = Path(__file__).resolve().parents[1] / "src/reachaq/app/model"
IO_POLICY_FILE = CONFIG / "io-module-firmware-compatibility.yaml"
PELLET_POLICY_FILE = CONFIG / "pellet-firmware-compatibility.yaml"

SYNTHETIC_IO_POLICY = """
schema_version: 1
board_type: io_module
images:
  - image: {image}
    version: null
    wire_schema_version: {wire}
    timekeeper_node: {timekeeper}
    timekeeper_capabilities: {timekeeper_mask}
    listener_capabilities: {listener_mask}
    hardware_release: synthetic
    qualification_status: test_only
"""


def _write_io_policy(tmp_path, **overrides):
    values = dict(image="synthetic", wire=1, timekeeper=8,
                  timekeeper_mask="0x77", listener_mask="0x07")
    values.update(overrides)
    path = tmp_path / "io-policy.yaml"
    path.write_text(SYNTHETIC_IO_POLICY.format(**values), encoding="utf-8")
    return path


@pytest.mark.parametrize("address,capabilities,allowed,reason_part", [
    (8, 0x37, True, ""), (9, 0x17, True, ""), (11, 0x17, True, ""),
    (8, 0x17, False, "timekeeper"), (9, 0x37, False, "timekeeper"),
    (8, 0x37 | 1 << 11, False, "0x837"), (8, 0x37 | 1 << 6, False, "0x77"),
    (8, 0x07, False, "0x7"), (8, None, False, "not answered")])
def test_io_policy_is_an_exact_mask(address, capabilities, allowed, reason_part):
    result = IoModuleCompatibilityPolicy.load().evaluate(address, capabilities, 1)

    assert result.commands_allowed is allowed
    assert result.supported is allowed
    assert result.board_type == "io_module"
    assert reason_part in result.reason
    if allowed:
        assert result.missing_capabilities == ()
        assert result.qualification_status == "hardware_pending"
        assert result.hardware_release == "feat/io-module-firmware 0b366a7 (unreleased)"
        assert result.limitations


def test_io_policy_names_what_each_node_reports():
    policy = IoModuleCompatibilityPolicy.load()

    timekeeper = policy.evaluate(8, 0x37, 1)
    listener = policy.evaluate(10, 0x17, 1)

    assert timekeeper.reported_capabilities == (
        "timing_trailer", "time_sync", "finite_stim3_pulse", "sync_listener", "timekeeper",
    )
    assert listener.reported_capabilities == (
        "timing_trailer", "time_sync", "finite_stim3_pulse", "sync_listener",
    )
    assert timekeeper.wire_schema_version == listener.wire_schema_version == 1


def test_io_policy_says_which_capabilities_the_node_lacks():
    result = IoModuleCompatibilityPolicy.load().evaluate(8, 0x17, 1)

    assert not result.commands_allowed
    assert result.missing_capabilities == ("timekeeper",)


@pytest.mark.parametrize("address", [0, 7, 12, 16])
def test_io_policy_rejects_an_address_that_is_not_an_io_module(address):
    result = IoModuleCompatibilityPolicy.load().evaluate(address, 0x17, 1)

    assert not result.commands_allowed
    assert result.board_type == "io_module"
    assert "8-11" in result.reason


def test_io_policy_rejects_another_wire_schema():
    result = IoModuleCompatibilityPolicy.load().evaluate(8, 0x37, 2)

    assert not result.commands_allowed
    assert result.wire_schema_version == 2
    assert "Wire schema 2" in result.reason


def test_io_policy_rejects_a_board_that_reports_no_wire_schema():
    """An exact allowlist cannot match a board that does not say which schema it speaks."""
    result = IoModuleCompatibilityPolicy.load().evaluate(8, 0x37, None)

    assert not result.commands_allowed
    assert "wire schema" in result.reason.lower()


def test_io_policy_loads_from_its_own_file_and_rejects_a_bad_schema(tmp_path):
    policy = IoModuleCompatibilityPolicy.load(
        _write_io_policy(tmp_path, timekeeper=9, timekeeper_mask="0x77", listener_mask="0x07"))

    # The masks and the timekeeper node come from the file, not from the code.
    assert policy.evaluate(9, 0x77, 1).commands_allowed
    assert policy.evaluate(8, 0x07, 1).commands_allowed
    assert not policy.evaluate(9, 0x37, 1).commands_allowed
    assert not policy.evaluate(8, 0x77, 1).commands_allowed

    bad = tmp_path / "bad-schema.yaml"
    bad.write_text(
        _write_io_policy(tmp_path).read_text(encoding="utf-8").replace(
            "\nschema_version: 1", "\nschema_version: 2"), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        IoModuleCompatibilityPolicy.load(bad)


@pytest.mark.parametrize("edit", [
    ("board_type: io_module", "board_type: pellet_module"),
    ("images:", "images: []\nunused:"),
    ("timekeeper_node: 8", "timekeeper_node: 7"),
    ("timekeeper_node: 8", "timekeeper_node: 12"),
    ("wire_schema_version: 1", "wire_schema_version: one"),
    ("timekeeper_capabilities: 0x77", "timekeeper_capabilities: all"),
    ("version: null", "version: 1.0.0"),
])
def test_io_policy_refuses_a_policy_it_cannot_enforce(tmp_path, edit):
    path = _write_io_policy(tmp_path)
    path.write_text(path.read_text(encoding="utf-8").replace(*edit), encoding="utf-8")

    with pytest.raises(ValueError):
        IoModuleCompatibilityPolicy.load(path)


def test_io_policy_refuses_two_images_with_one_name(tmp_path):
    path = _write_io_policy(tmp_path)
    text = path.read_text(encoding="utf-8")
    path.write_text(text + text.split("images:\n")[1], encoding="utf-8")

    with pytest.raises(ValueError):
        IoModuleCompatibilityPolicy.load(path)


def test_io_policy_allows_a_board_that_matches_any_listed_image(tmp_path):
    path = _write_io_policy(tmp_path)
    path.write_text(path.read_text(encoding="utf-8") + """  - image: second
    version: null
    wire_schema_version: 1
    timekeeper_node: 8
    timekeeper_capabilities: 0x37
    listener_capabilities: 0x17
    hardware_release: second
    qualification_status: test_only
""", encoding="utf-8")
    policy = IoModuleCompatibilityPolicy.load(path)

    assert policy.evaluate(8, 0x77, 1).hardware_release == "synthetic"
    assert policy.evaluate(8, 0x37, 1).hardware_release == "second"
    assert not policy.evaluate(8, 0x17, 1).commands_allowed


def test_pellet_policy_is_untouched():
    """The IO module's file is separate: the pellet allowlist gains no entry from it."""
    pellet = FirmwareCompatibilityPolicy.load()

    for reported in ("h1-nucleo", "io_module", "", "0x37"):
        result = pellet.evaluate(reported, wire_schema_version=1, capabilities=0x37)
        assert not result.commands_allowed
    assert "io_module" not in PELLET_POLICY_FILE.read_text(encoding="utf-8")
    # Neither loader takes the other's file.
    with pytest.raises(ValueError):
        FirmwareCompatibilityPolicy.load(IO_POLICY_FILE)
    with pytest.raises(ValueError):
        IoModuleCompatibilityPolicy.load(PELLET_POLICY_FILE)


def test_the_policy_and_the_device_layer_name_the_same_io_module_addresses():
    from reachaq.app.model import firmware_compatibility
    from reachaq.device import io_module_protocol

    assert firmware_compatibility.IO_MODULE_ADDRESSES == io_module_protocol.IO_MODULE_ADDRESSES


@pytest.mark.parametrize("reported", [
    "2.4.0-dirty", "2.4.0-rc1", "v2.4.0-3-gabc123", "Pellet: 2.3.1 (debug build)",
    "2.4.0.1",
])
def test_a_build_suffix_is_not_the_listed_release(reported):
    # B5-06: the first X.Y.Z was taken from any string, so dirty, rc and dev
    # builds passed as the qualified release. Boards send three integers
    # (MCUboot), which the host formats as "Pellet: X.Y.Z".
    result = FirmwareCompatibilityPolicy.load().evaluate(
        reported, wire_schema_version=1, capabilities=0x257,
    )
    assert not result.supported
    assert result.version == reported
    assert "not a release version" in result.reason


@pytest.mark.parametrize("reported", ["2.4.0", "Pellet: 2.4.0", "v2.4.0", "pellet 2.4.0"])
def test_the_forms_boards_and_the_host_report_still_match(reported):
    result = FirmwareCompatibilityPolicy.load().evaluate(
        reported, wire_schema_version=1, capabilities=0x257,
    )
    assert result.supported
    assert result.version == "2.4.0"


def test_the_emulator_version_still_matches():
    result = FirmwareCompatibilityPolicy.load().evaluate(
        "emulator v0.1.0", emulation=True)
    assert result.version == "0.1.0"
    assert result.commands_allowed


def test_a_physical_board_reporting_wire_schema_zero_is_refused():
    # 0 is the decoder default, not schema 1 (B5-22). The emulator's own entry
    # is schema 0 and still matches.
    policy = FirmwareCompatibilityPolicy.load()

    result = policy.evaluate("Pellet: 2.4.0", wire_schema_version=0, capabilities=0x217)

    assert not result.commands_allowed
    assert "Wire schema 0" in result.reason
    assert policy.evaluate("0.1.0", wire_schema_version=0, emulation=True).commands_allowed


@pytest.mark.parametrize("text", ["- just\n- a list\n", "schema_version: 1\nversions: [2.4.0]\n"])
def test_a_malformed_pellet_policy_is_a_value_error(tmp_path, text):
    path = tmp_path / "policy.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="policy"):
        FirmwareCompatibilityPolicy.load(path)


@pytest.mark.parametrize("text", ["- just\n- a list\n",
                                  "schema_version: 1\nboard_type: io_module\nimages: [x]\n"])
def test_a_malformed_io_module_policy_is_a_value_error(tmp_path, text):
    path = tmp_path / "policy.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="policy"):
        IoModuleCompatibilityPolicy.load(path)
