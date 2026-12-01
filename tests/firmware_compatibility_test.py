import threading
from reachaq.app.model.firmware_compatibility import FirmwareCompatibilityPolicy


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
