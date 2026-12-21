"""Exact pellet-firmware compatibility policy and capability assessment."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Mapping, Optional, Tuple

import yaml


#: Package data beside this module, so a wheel install has it as a checkout
#: does. Found through __file__, not importlib.resources: reachaq.app.model is
#: a namespace package, and files() on one can raise NotADirectoryError under
#: an editable install (see reachaq/version.py).
POLICY_FILE = "pellet-firmware-compatibility.yaml"
IO_MODULE_POLICY_FILE = "io-module-firmware-compatibility.yaml"


CAPABILITY_BITS = {
    "timing_trailer": 1 << 0,
    "time_sync": 1 << 1,
    "finite_stim3_pulse": 1 << 2,
    # Reserved for the pre-cue pellet authorization path. No released
    # firmware advertises it yet, so precheck methods stay unavailable
    # until a board reports this bit.
    "pellet_precheck": 1 << 3,
    # Board reports the CAN sync claps it hears (SYNC_CLAP_OBSERVED).
    "sync_listener": 1 << 4,
    # Board sends the CAN sync clap and drives the NI-DAQ barcode line.
    "timekeeper": 1 << 5,
    # Pellet v1.3 on 2.3.1 and later: the board found its stepper enable net
    # at boot and reports driver faults in STEPPER_STATUS.status. A v1.2
    # board never sets it, so it is optional in the policy.
    "stepper_driver_fault": 1 << 6,
    # Bits 7 and 8 are reserved on the board for the stepper home report (z-homing).
    # Pellet 2.4.0: STEPPER_STOP, STEPPER_FAULT, the per-move watchdog, the limit-fault
    # rules and STEPPER_STATUS bits NEEDS_HOME / HOMED_SINCE_BOOT. Required by 2.4.0, so
    # only a host that stops with STEPPER_STOP accepts that firmware (design H7).
    "stepper_motion_safety": 1 << 9,
}


@dataclasses.dataclass(frozen=True)
class FirmwareCompatibility:
    version: str
    supported: bool
    board_type: str = "pellet_module"
    wire_schema_version: Optional[int] = None
    reported_capabilities: Tuple[str, ...] = ()
    required_capabilities: Tuple[str, ...] = ()
    missing_capabilities: Tuple[str, ...] = ()
    optional_capabilities: Tuple[str, ...] = ()
    qualification_status: str = "unknown"
    hardware_release: str = ""
    limitations: Tuple[str, ...] = ()
    reason: str = ""

    @property
    def commands_allowed(self) -> bool:
        return self.supported and not self.missing_capabilities

    def to_record(self):
        record = dataclasses.asdict(self)
        record["commands_allowed"] = self.commands_allowed
        return record


class FirmwareCompatibilityPolicy:
    def __init__(self, entries: Mapping[str, dict]):
        self._entries = dict(entries)

    @classmethod
    def load(cls, path=None):
        path = Path(path) if path else Path(__file__).with_name(POLICY_FILE)
        with path.open("r", encoding="utf-8") as stream:
            record = yaml.safe_load(stream) or {}
        if not isinstance(record, dict):
            raise ValueError("Pellet firmware compatibility policy must be a mapping")
        if record.get("schema_version") != 1:
            raise ValueError("Unsupported pellet firmware compatibility schema")
        entries = {}
        for item in record.get("versions", ()):
            if not isinstance(item, dict):
                raise ValueError("Pellet firmware compatibility policy versions must be mappings")
            version = str(item.get("version", "")).strip()
            if not version or version in entries:
                raise ValueError("Firmware policy versions must be nonempty and unique")
            for name in (
                *item.get("required_capabilities", ()),
                *item.get("optional_capabilities", ()),
            ):
                if name not in CAPABILITY_BITS:
                    raise ValueError(f"Unknown firmware capability in policy: {name}")
            entries[version] = dict(item)
        if not entries:
            raise ValueError("Firmware compatibility policy is empty")
        return cls(entries)

    def evaluate(
        self,
        version: str,
        *,
        wire_schema_version: Optional[int] = None,
        capabilities: int = 0,
        emulation: bool = False,
    ) -> FirmwareCompatibility:
        reported_version = str(version or "").strip()
        # Boards send three integers (MCUboot), which the host formats as
        # "Pellet: X.Y.Z"; the emulator says "Pellet Emulator vX.Y.Z". Only a
        # plain release after an optional name matches: a build suffix
        # (-dirty, -rc1, -3-gabc) is not the listed release (B5-06).
        match = re.fullmatch(
            r"(?:[A-Za-z][A-Za-z ]*:?\s*)?[vV]?(\d+\.\d+\.\d+)",
            reported_version,
        )
        version = match.group(1) if match else reported_version
        if reported_version and match is None:
            return FirmwareCompatibility(
                version=version,
                supported=False,
                reason=(
                    f"Firmware version {reported_version!r} is not a release "
                    "version (X.Y.Z)"
                ),
            )
        entry = self._entries.get(version)
        if entry is None:
            return FirmwareCompatibility(
                version=version,
                supported=False,
                reason=(
                    "Firmware version has not been explicitly qualified"
                    if version else "Firmware version has not been reported"
                ),
            )
        board_type = str(entry.get("board_type", "pellet_module"))
        if (board_type == "pellet_emulator") != bool(emulation):
            return FirmwareCompatibility(
                version=version,
                supported=False,
                board_type=board_type,
                reason="Emulator/physical-board policy type does not match the connection",
            )
        reported = tuple(
            name for name, bit in CAPABILITY_BITS.items() if int(capabilities) & bit
        )
        required = tuple(entry.get("required_capabilities", ()))
        missing = tuple(name for name in required if name not in reported)
        expected_wire = int(entry.get("wire_schema_version", 0))
        # Only an unreported schema passes unchecked: 0 is the decoder's default,
        # not a schema a physical board qualified with (B5-22).
        if wire_schema_version is not None and wire_schema_version != expected_wire:
            return FirmwareCompatibility(
                version=version,
                supported=False,
                board_type=board_type,
                wire_schema_version=wire_schema_version,
                reported_capabilities=reported,
                required_capabilities=required,
                missing_capabilities=missing,
                reason=(
                    f"Wire schema {wire_schema_version} does not match qualified "
                    f"schema {expected_wire}"
                ),
            )
        return FirmwareCompatibility(
            version=version,
            supported=True,
            board_type=board_type,
            wire_schema_version=wire_schema_version,
            reported_capabilities=reported,
            required_capabilities=required,
            missing_capabilities=missing,
            optional_capabilities=tuple(entry.get("optional_capabilities", ())),
            qualification_status=str(entry.get("qualification_status", "unknown")),
            hardware_release=str(entry.get("hardware_release", "")),
            limitations=tuple(entry.get("limitations", ())),
            reason=(
                "Required capability mismatch" if missing
                else "Exact firmware version is listed in the compatibility policy"
            ),
        )


#: CAN addresses of the IO modules: board type 2, bits 2-3 of the 5-bit address. The policy
#: refuses anything else before it looks at a mask.
IO_MODULE_ADDRESSES = range(8, 12)


def _capability_names(mask: int) -> Tuple[str, ...]:
    return tuple(name for name, bit in CAPABILITY_BITS.items() if mask & bit)


class IoModuleCompatibilityPolicy:
    """The IO module's allowlist, apart from the pellet's.

    The IO image has no MCUboot, so BOOTLOADER_COMMAND VERSION gets no answer and there is
    no version to key on. A board is allowed when its node, its exact capability mask and
    its wire schema all match one listed image. The mask is exact, not a minimum: a bit the
    policy does not name (a ``custom_build`` image, say) fails it until the policy lists it.
    """

    def __init__(self, images: Tuple[dict, ...]):
        self._images = tuple(images)

    @classmethod
    def load(cls, path=None):
        path = Path(path) if path else Path(__file__).resolve().with_name(IO_MODULE_POLICY_FILE)
        with path.open("r", encoding="utf-8") as stream:
            record = yaml.safe_load(stream) or {}
        if not isinstance(record, dict):
            raise ValueError("IO module firmware compatibility policy must be a mapping")
        if record.get("schema_version") != 1:
            raise ValueError("Unsupported IO module firmware compatibility schema")
        if record.get("board_type") != "io_module":
            raise ValueError("IO module firmware policy must declare board_type io_module")
        images = []
        names = set()
        for item in record.get("images") or ():
            if not isinstance(item, dict):
                raise ValueError("IO module firmware policy images must be mappings")
            name = str(item.get("image", "")).strip()
            if not name or name in names:
                raise ValueError("IO module firmware policy images must be nonempty and unique")
            names.add(name)
            if item.get("version") is not None:
                # evaluate() takes no version, so a listed one would be silently unenforced.
                raise ValueError(
                    f"IO module image {name} names a version; versions cannot be checked yet"
                )
            for key in (
                "wire_schema_version", "timekeeper_node",
                "timekeeper_capabilities", "listener_capabilities",
            ):
                if type(item.get(key)) is not int:
                    raise ValueError(f"IO module image {name} needs an integer {key}")
            if item["timekeeper_node"] not in IO_MODULE_ADDRESSES:
                raise ValueError(
                    f"IO module image {name} timekeeper_node is not an IO module address"
                )
            images.append(dict(item))
        if not images:
            raise ValueError("IO module firmware compatibility policy is empty")
        return cls(images)

    def evaluate(
        self,
        address: int,
        capabilities: Optional[int],
        wire_schema_version: Optional[int],
    ) -> FirmwareCompatibility:
        if address not in IO_MODULE_ADDRESSES:
            return FirmwareCompatibility(
                version="",
                supported=False,
                board_type="io_module",
                reason=(
                    f"Address {address} is not an IO module node "
                    f"({IO_MODULE_ADDRESSES[0]}-{IO_MODULE_ADDRESSES[-1]})"
                ),
            )
        if capabilities is None:
            return FirmwareCompatibility(
                version="",
                supported=False,
                board_type="io_module",
                reason="The IO module has not answered the capabilities request",
            )
        if wire_schema_version is None:
            return FirmwareCompatibility(
                version="",
                supported=False,
                board_type="io_module",
                reported_capabilities=_capability_names(int(capabilities)),
                reason="The IO module has not reported a wire schema version",
            )
        # The first image that admits the board decides. When none does, the first image's
        # refusal is the one reported: images are listed newest first, as the pellet's are.
        first_refusal = None
        for image in self._images:
            result = self._evaluate_image(
                image, address, int(capabilities), wire_schema_version,
            )
            if result.supported:
                return result
            first_refusal = first_refusal or result
        return first_refusal

    @staticmethod
    def _evaluate_image(
        image, address, capabilities, wire_schema_version,
    ) -> FirmwareCompatibility:
        is_timekeeper = address == image["timekeeper_node"]
        expected = image[
            "timekeeper_capabilities" if is_timekeeper else "listener_capabilities"
        ]
        reported = _capability_names(capabilities)
        required = _capability_names(expected)
        missing = tuple(name for name in required if name not in reported)
        refusal = {
            "version": "",
            "supported": False,
            "board_type": "io_module",
            "wire_schema_version": wire_schema_version,
            "reported_capabilities": reported,
            "required_capabilities": required,
            "missing_capabilities": missing,
        }
        if wire_schema_version != image["wire_schema_version"]:
            return FirmwareCompatibility(
                **refusal,
                reason=(
                    f"Wire schema {wire_schema_version} does not match qualified "
                    f"schema {image['wire_schema_version']}"
                ),
            )
        if capabilities != expected:
            role = (
                f"the timekeeper (node {address})" if is_timekeeper
                else f"a node that only listens (node {address}; the timekeeper is node "
                     f"{image['timekeeper_node']})"
            )
            lacks = expected & ~capabilities
            extra = capabilities & ~expected
            detail = (
                (f"; lacks bits 0x{lacks:x}" if lacks else "")
                + (f"; unexpected bits 0x{extra:x}" if extra else "")
            )
            return FirmwareCompatibility(
                **refusal,
                reason=(
                    f"Capabilities 0x{capabilities:x} differ from the exact mask "
                    f"0x{expected:x} for {role}{detail}"
                ),
            )
        return FirmwareCompatibility(
            **{**refusal, "supported": True},
            qualification_status=str(image.get("qualification_status", "unknown")),
            hardware_release=str(image.get("hardware_release", "")),
            limitations=tuple(image.get("limitations", ())),
            reason="Exact capability mask is listed in the compatibility policy",
        )
