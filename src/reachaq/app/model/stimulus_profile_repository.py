"""Atomic persistence for reusable tone, cue interval and laser profiles."""

from __future__ import annotations

import json
import shutil
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Mapping, Tuple

from reachaq.app.model.atomic_session_io import atomic_write_json
from reachaq.app.model.automatic_pellet_shift import AutomaticShiftPolicy
from reachaq.app.model.trial_action import (
    CueIntervalProfile,
    LaserPulseProfile,
    StimulusTriggerProfile,
    ToneProfile,
)


PROFILE_SCHEMA_VERSION = 6

#: Fields a laser profile carried through schema 5. Schema 6 made the profile
#: only the pulse train; which laser fires it and how is chosen at use.
_LEGACY_LASER_ROUTING = frozenset({
    "channel_id", "trigger_route", "trigger_terminal", "trigger_pulse_us", "stim_line",
})


def _laser_profile(record: Mapping[str, object], schema_version: int) -> LaserPulseProfile:
    """Rebuild a laser profile, dropping routing fields a schema-5 record carried."""

    values = dict(record)
    if schema_version < 6:
        for field in _LEGACY_LASER_ROUTING:
            values.pop(field, None)
    return LaserPulseProfile(**values)


def _cue_interval_profile(record: Mapping[str, object]) -> CueIntervalProfile:
    """Rebuild a cue interval profile, restoring its tuple fields."""

    values = record.get("values") or ()
    manual = record.get("manual_probabilities")
    return CueIntervalProfile(
        profile_id=str(record["profile_id"]),
        revision=int(record["revision"]),
        preset=str(record.get("preset", "published_4s")),
        values=tuple(int(item) for item in values),
        tau_ms=int(record.get("tau_ms", 1400)),
        manual_probabilities=(
            None if manual is None else tuple(float(item) for item in manual)
        ),
    )


def _stimulus_trigger_profile(
    record: Mapping[str, object],
) -> StimulusTriggerProfile:
    """Rebuild a stimulus trigger profile from its stored categories."""

    return StimulusTriggerProfile(
        profile_id=str(record["profile_id"]),
        revision=int(record["revision"]),
        categories=tuple(record.get("categories", ())),
    )


@dataclass(frozen=True)
class StimulusProfileLibrary:
    revision: int = 1
    tone_profiles: Tuple[ToneProfile, ...] = ()
    cue_interval_profiles: Tuple[CueIntervalProfile, ...] = ()
    stimulus_trigger_profiles: Tuple[StimulusTriggerProfile, ...] = ()
    laser_profiles: Tuple[LaserPulseProfile, ...] = ()
    automatic_shift_profiles: Tuple[AutomaticShiftPolicy, ...] = (
        AutomaticShiftPolicy(),
    )
    schema_version: int = PROFILE_SCHEMA_VERSION

    def __post_init__(self):
        if self.schema_version != PROFILE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported stimulus-profile schema {self.schema_version}; "
                f"expected {PROFILE_SCHEMA_VERSION}"
            )
        if int(self.revision) < 1:
            raise ValueError("Stimulus-profile library revision must be positive")
        for kind, profiles in (
            ("tone", self.tone_profiles),
            ("cue interval", self.cue_interval_profiles),
            ("stimulus trigger", self.stimulus_trigger_profiles),
            ("laser", self.laser_profiles),
            ("automatic shift", self.automatic_shift_profiles),
        ):
            identifiers = [
                getattr(profile, "profile_id", getattr(profile, "policy_id", ""))
                for profile in profiles
            ]
            if len(identifiers) != len(set(identifiers)):
                raise ValueError(f"Duplicate {kind} profile ID")

    @classmethod
    def safe_default(cls):
        return cls(tone_profiles=(
            ToneProfile("tone-1", 1, 5_000, 100),
            ToneProfile("tone-2", 1, 6_000, 100),
        ))

    @classmethod
    def from_record(cls, record: Mapping[str, object]):
        schema_version = int(record.get("schema_version", 0))
        if schema_version not in {1, 2, 3, 4, 5, PROFILE_SCHEMA_VERSION}:
            raise ValueError(
                f"Unsupported stimulus-profile schema {schema_version}"
            )
        return cls(
            schema_version=PROFILE_SCHEMA_VERSION,
            revision=int(record.get("revision", 0)),
            tone_profiles=tuple(
                ToneProfile(**item) for item in record.get("tone_profiles", ())
            ),
            cue_interval_profiles=tuple(
                _cue_interval_profile(item)
                for item in record.get("cue_interval_profiles", ())
            ),
            stimulus_trigger_profiles=tuple(
                _stimulus_trigger_profile(item)
                for item in record.get("stimulus_trigger_profiles", ())
            ),
            laser_profiles=tuple(
                _laser_profile(item, schema_version)
                for item in record.get("laser_profiles", ())
            ),
            automatic_shift_profiles=tuple(
                AutomaticShiftPolicy.from_record(item)
                for item in record.get(
                    "automatic_shift_profiles",
                    (AutomaticShiftPolicy().to_record(),),
                )
            ),
        )

    def to_record(self):
        return {
            "schema_version": self.schema_version,
            "revision": self.revision,
            "tone_profiles": [profile.to_record() for profile in self.tone_profiles],
            "cue_interval_profiles": [
                profile.to_record() for profile in self.cue_interval_profiles
            ],
            "stimulus_trigger_profiles": [
                profile.to_record() for profile in self.stimulus_trigger_profiles
            ],
            "laser_profiles": [profile.to_record() for profile in self.laser_profiles],
            "automatic_shift_profiles": [
                profile.to_record() for profile in self.automatic_shift_profiles
            ],
        }


class StimulusProfileRepository:
    """Own one versioned profile library without hiding malformed input."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._library = StimulusProfileLibrary.safe_default()
        self._error = ""

    @property
    def library(self):
        with self._lock:
            return self._library

    @property
    def error(self):
        with self._lock:
            return self._error

    def load(self):
        with self._lock:
            if not self.path.exists():
                self._library = StimulusProfileLibrary.safe_default()
                self._error = ""
                return self._library
            try:
                with self.path.open("r", encoding="utf-8") as stream:
                    library = StimulusProfileLibrary.from_record(json.load(stream))
            except Exception as error:
                self._error = f"{type(error).__name__}: {error}"
                self._keep_unreadable_copy()
                return self._library
            self._library = library
            self._error = ""
            return library

    def _keep_unreadable_copy(self):
        """Copy a file that did not load beside it, once per distinct content.

        The file itself stays where it is, so the version that wrote it can
        still read it after a roll-forward.
        """

        try:
            content = self.path.read_bytes()
            for existing in self.path.parent.glob(
                f"{self.path.stem}.unreadable-*{self.path.suffix}"
            ):
                if existing.read_bytes() == content:
                    return
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            backup = self.path.with_name(
                f"{self.path.stem}.unreadable-{stamp}{self.path.suffix}"
            )
            shutil.copy2(self.path, backup)
        except OSError:
            # Saving is refused while the load error stands, so the
            # original is safe even without the copy.
            pass

    def save(self, library: StimulusProfileLibrary, *, expected_revision: int):
        with self._lock:
            if self._error:
                # The in-memory library is the safe default, not the file:
                # saving it would replace every stored profile (B5-01).
                raise RuntimeError(
                    f"Stimulus profile library {self.path} could not be read "
                    f"({self._error}). Profile edits are refused until the "
                    "file is fixed or moved aside and the configuration is "
                    "loaded again."
                )
            if self._library.revision != int(expected_revision):
                raise RuntimeError(
                    "Stimulus-profile library changed: expected revision "
                    f"{expected_revision}, found {self._library.revision}"
                )
            candidate = StimulusProfileLibrary(
                revision=self._library.revision + 1,
                tone_profiles=tuple(library.tone_profiles),
                cue_interval_profiles=tuple(library.cue_interval_profiles),
                stimulus_trigger_profiles=tuple(library.stimulus_trigger_profiles),
                laser_profiles=tuple(library.laser_profiles),
                automatic_shift_profiles=tuple(library.automatic_shift_profiles),
            )
            atomic_write_json(self.path, candidate.to_record())
            self._library = candidate
            self._error = ""
            return candidate
