"""Rebuild a session's latency analysis from its raw latency streams.

    python -m reachaq.latency.rebuild <session_dir> [--primary-camera NAME]
        [--delivery-calibration-from SYSTEM_CONFIGURATION.yaml]

Writes streams/latency.rebuilt-<UTC>.h5 beside the original. It never rewrites
latency.h5: that file is listed in stream_manifest.json, and changing it after
publication fails session validation (session.manifest).

The camera-latch pairing is judged by the NI delivery calibration alignment.json
recorded. A session recorded without one (before calibrations existed, or on an
uncalibrated rig) has its latch pairing refused unless
--delivery-calibration-from names a system configuration whose
nidaqStream.deliveryCalibration should judge it instead.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .finalize import finalize_session_latency


def _primary_from_alignment(session_dir: Path) -> str:
    path = session_dir / "streams" / "alignment.json"
    try:
        with path.open("r", encoding="utf-8") as stream:
            return str(json.load(stream)["canonicalBoundary"].get("primaryCamera") or "")
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return ""


def _delivery_from_alignment(session_dir: Path) -> dict:
    """The exposure and NI delivery calibration the recorder judged the latch pairing by.

    alignment.json keeps both (cameraNidaqAlignment's exposureSeconds and
    deliveryCalibration), so a rebuild judges the pairing as the session did; without
    them the latch pairing is refused, as it was at recording."""
    path = session_dir / "streams" / "alignment.json"
    try:
        with path.open("r", encoding="utf-8") as stream:
            alignment = json.load(stream)["cameraNidaqAlignment"]
        calibration = alignment.get("deliveryCalibration") or {}
        return {"exposure_seconds": alignment.get("exposureSeconds"),
                "delivery_offset_seconds": calibration.get("offsetSeconds"),
                "delivery_spread_seconds": calibration.get("spreadSeconds"),
                "delivery_sessions": calibration.get("sessions")}
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return {}


def _delivery_from_configuration(path: Path) -> dict:
    """The delivery calibration of a system configuration, as finalize_session_latency takes it."""
    from reachaq.core import SystemConfiguration

    calibration = SystemConfiguration.load_yaml_file(path).nidaq_stream.delivery_calibration
    if calibration is None:
        raise SystemExit(f"{path} has no nidaqStream.deliveryCalibration")
    return {"delivery_offset_seconds": calibration.offset_seconds,
            "delivery_spread_seconds": calibration.spread_seconds,
            "delivery_sessions": calibration.sessions}


def _session_id_from_manifest(session_dir: Path) -> str:
    path = session_dir / "streams" / "stream_manifest.json"
    try:
        with path.open("r", encoding="utf-8") as stream:
            return str(json.load(stream)["sessionId"] or "")
    except (OSError, KeyError, ValueError, TypeError):
        return ""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("session_dir", type=Path)
    parser.add_argument("--primary-camera", default=None)
    parser.add_argument("--delivery-calibration-from", type=Path, default=None,
                        help="judge the latch pairing by this system configuration's "
                             "NI delivery calibration, not the one alignment.json recorded; "
                             "the camera exposure still comes from alignment.json, and a "
                             "session that recorded none keeps its latch pairing refused")
    args = parser.parse_args(argv)
    delivery = _delivery_from_alignment(args.session_dir)
    if args.delivery_calibration_from is not None:
        delivery.update(_delivery_from_configuration(args.delivery_calibration_from))
    primary = args.primary_camera or _primary_from_alignment(args.session_dir)
    # Microseconds, so two rebuilds in one second do not overwrite each other.
    name = f"latency.rebuilt-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.h5"
    status = finalize_session_latency(
        args.session_dir, primary_camera=primary, output_name=name,
        session_id=_session_id_from_manifest(args.session_dir),
        **delivery)
    print(json.dumps(status, indent=2, sort_keys=True))
    return 1 if status["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
