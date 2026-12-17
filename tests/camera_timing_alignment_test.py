import csv
import json
import time

import pytest

from reachaq.app.model.camera_timing_alignment import (
    CameraTimestampInput,
    CameraTimestampIntegrityError,
    align_camera_timestamp_files,
)


def _write_timestamps(path, frame_ids):
    with path.open("w", encoding="utf-8") as stream:
        for index, frame_id in enumerate(frame_ids):
            stream.write(
                f"{1000 + index / 150}, 150, {2000 + index}, "
                f"{3000 + index / 150}, {frame_id}\n"
            )


def test_alignment_joins_by_actual_frame_id_and_marks_missing(tmp_path):
    primary = tmp_path / "left.txt"
    secondary = tmp_path / "right.txt"
    output = tmp_path / "frame_timing.csv"
    diagnostics_path = tmp_path / "streams" / "camera_alignment.json"
    _write_timestamps(primary, (100, 101, 102))
    _write_timestamps(secondary, (99, 100, 102, 103))

    diagnostics = align_camera_timestamp_files(
        (
            CameraTimestampInput("left", "left", primary),
            CameraTimestampInput("right", "right", secondary),
        ),
        output_path=output,
        diagnostics_path=diagnostics_path,
        primary_frame_id=100,
        primary_fps=150,
    )

    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["frame_id"]) for row in rows] == [100, 101, 102]
    assert [int(row["frame_present_right"]) for row in rows] == [1, 0, 1]
    assert rows[1]["frame_when_right"] == ""
    assert not diagnostics["synchronizationComplete"]
    right = diagnostics["cameras"]["right"]
    assert right["missingPrimaryFrameIds"] == [101]
    assert right["earlyFrameIds"] == [99]
    assert right["lateFrameIds"] == [103]
    assert json.loads(diagnostics_path.read_text()) == diagnostics


def test_alignment_counts_each_cameras_present_frames(tmp_path):
    """The exact count the session metadata derives frames dropped from.

    A frame is present when the camera has an arrival time for it. A frame
    the capture filled with a blank has a row but no arrival time, and one
    the camera never reported has no row at all.
    """
    primary = tmp_path / "left.txt"
    secondary = tmp_path / "right.txt"
    _write_timestamps(primary, (100, 101, 102, 103))
    _write_timestamps(secondary, (100, 101, 103))
    lines = secondary.read_text(encoding="utf-8").splitlines()
    fields = lines[1].split(", ")
    fields[2] = "nan"
    lines[1] = ", ".join(fields)
    secondary.write_text("\n".join(lines) + "\n", encoding="utf-8")

    diagnostics = align_camera_timestamp_files(
        (
            CameraTimestampInput("left", "left", primary),
            CameraTimestampInput("right", "right", secondary),
        ),
        output_path=tmp_path / "frame_timing.csv",
        diagnostics_path=tmp_path / "camera_alignment.json",
        primary_frame_id=100,
        primary_fps=150,
    )

    assert diagnostics["cameras"]["left"]["presentFrames"] == 4
    assert diagnostics["cameras"]["right"]["presentFrames"] == 2


def test_the_timing_file_keeps_its_exact_text(tmp_path):
    """frame_timing.csv byte for byte, as the row-at-a-time merge wrote it.

    Integer arrival stamps print as floats. A blank the capture inserted and a
    frame the secondary never wrote both leave empty fields, and a frame with
    no frame_time takes its UTC time from the first frame and the frame rate.
    """
    primary = tmp_path / "left.txt"
    secondary = tmp_path / "right.txt"
    output = tmp_path / "frame_timing.csv"
    primary.write_text(
        "1793995561.4592035, 150, 88836625845888, 259875.39, 1760\n"
        "1793995561.4658704, 150, nan, 259875.3966, 1761\n"
        "nan, 150, 88836639180536, 259875.4033, 1762\n",
        encoding="utf-8",
    )
    secondary.write_text(
        "1793995561.4525366, 150, 88222181270000, 259875.3833, 1759\n"
        "1793995561.4592035, 150, 88222187937592, 259875.39, 1760\n"
        "1793995561.4725371, 150, 88222201272080, 259875.4033, 1762\n"
        "1793995561.479204, 150, 88222207940000, 259875.41, 1763\n",
        encoding="utf-8",
    )

    align_camera_timestamp_files(
        (
            CameraTimestampInput("left", "left", primary),
            CameraTimestampInput("right", "right", secondary),
        ),
        output_path=output,
        diagnostics_path=tmp_path / "camera_alignment.json",
        primary_frame_id=1760,
        primary_fps=150,
    )

    assert output.read_bytes() == (
        b"frame_id,frame_when,frame_present_primary,frame_present_secondary,"
        b"frame_when_left,frame_present_left,frame_when_right,frame_present_right,"
        b"utc_when\r\n"
        b"1760,88836625845888.0,1,1,88836625845888.0,1,88222187937592.0,1,"
        b"1793995561.4592035\r\n"
        b"1761,,1,0,,0,,0,1793995561.4658704\r\n"
        b"1762,88836639180536.0,1,1,88836639180536.0,1,88222201272080.0,1,"
        b"1793995561.4725368\r\n"
    )


def test_the_merge_stays_fast_on_a_long_session(tmp_path):
    # 150,000 frames, under 17 minutes at 150 fps. Looking each value up with
    # DataFrame.loc took 41 s of Stop on a 45-minute session on christielab10,
    # about 11 s at this size.
    primary = tmp_path / "left.txt"
    secondary = tmp_path / "right.txt"
    _write_timestamps(primary, range(150_000))
    _write_timestamps(secondary, range(150_000))

    started = time.perf_counter()
    align_camera_timestamp_files(
        (
            CameraTimestampInput("left", "left", primary),
            CameraTimestampInput("right", "right", secondary),
        ),
        output_path=tmp_path / "frame_timing.csv",
        diagnostics_path=tmp_path / "camera_alignment.json",
        primary_frame_id=0,
        primary_fps=150,
    )
    elapsed = time.perf_counter() - started

    assert elapsed < 5.0, f"the merge took {elapsed:.1f} s on 150,000 frames"


@pytest.mark.parametrize(
    ("frame_ids", "message"),
    (
        ((1, 1, 2), "duplicate"),
        ((1, 3, 2), "strictly increasing"),
        ((1, 2.5, 3), "non-integer"),
    ),
)
def test_alignment_rejects_unprovable_frame_identity(
    tmp_path,
    frame_ids,
    message,
):
    primary = tmp_path / "left.txt"
    _write_timestamps(primary, frame_ids)

    with pytest.raises(CameraTimestampIntegrityError, match=message):
        align_camera_timestamp_files(
            (CameraTimestampInput("left", "left", primary),),
            output_path=tmp_path / "frame_timing.csv",
            diagnostics_path=tmp_path / "camera_alignment.json",
            primary_frame_id=1,
            primary_fps=150,
        )
    diagnostics = json.loads(
        (tmp_path / "camera_alignment.json").read_text(encoding="utf-8")
    )
    assert diagnostics["synchronizationComplete"] is False
    assert message in diagnostics["cameras"]["left"]["integrityError"]


def _write_exposures(path, frame_ids, perf_times, *, blank=()):
    """Rows as the recorder writes them; a frame in `blank` is one the capture filled in."""
    with path.open("w", encoding="utf-8") as stream:
        for frame_id, perf in zip(frame_ids, perf_times):
            when = "nan" if frame_id in blank else 2_000_000 + frame_id
            stream.write(f"{1000 + frame_id / 150}, 150, {when}, {perf}, {frame_id}\n")


def _align_exposures(tmp_path, left, right, *, blank=(), **right_options):
    count = len(left)
    _write_exposures(tmp_path / "left.txt", range(count), left)
    _write_exposures(tmp_path / "right.txt", range(count), right, blank=blank)
    return align_camera_timestamp_files(
        (
            CameraTimestampInput("left", "left", tmp_path / "left.txt"),
            CameraTimestampInput("right", "right", tmp_path / "right.txt", **right_options),
        ),
        output_path=tmp_path / "frame_timing.csv",
        diagnostics_path=tmp_path / "camera_alignment.json",
        primary_frame_id=0,
        primary_fps=150,
    )


PERIOD = 1 / 150


def test_equal_frame_ids_exposed_seconds_apart_are_not_synchronized(tmp_path):
    """A secondary restarted alone counts its frames from 0 again: every id matches a
    primary frame taken seconds earlier, with no gap, nothing missing and nothing extra."""
    left = [3000 + index * PERIOD for index in range(600)]
    diagnostics = _align_exposures(tmp_path, left, [perf + 2.0 for perf in left])

    assert not diagnostics["synchronizationComplete"]
    right = diagnostics["cameras"]["right"]
    assert right["exposureMismatch"] is True
    assert right["exposureOffsetSeconds"] == pytest.approx(2.0)
    assert diagnostics["cameras"]["left"]["exposureMismatch"] is False
    assert json.loads((tmp_path / "camera_alignment.json").read_text()) == diagnostics


def test_a_secondary_that_slips_during_the_recording_is_not_synchronized(tmp_path):
    left = [3000 + index * PERIOD for index in range(3000)]
    right = [perf + (3 * PERIOD if index >= 2700 else 0) for index, perf in enumerate(left)]

    diagnostics = _align_exposures(tmp_path, left, right)

    assert not diagnostics["synchronizationComplete"]
    assert diagnostics["cameras"]["right"]["exposureOffsetSeconds"] == pytest.approx(3 * PERIOD)


@pytest.mark.parametrize("frames", [1, -1])
def test_a_slip_of_one_frame_is_not_synchronized(tmp_path, frames):
    left = [3000 + index * PERIOD for index in range(600)]
    diagnostics = _align_exposures(tmp_path, left, [perf + frames * PERIOD for perf in left])

    assert not diagnostics["synchronizationComplete"]
    assert diagnostics["cameras"]["right"]["exposureMismatch"] is True


def test_host_jitter_on_single_frames_does_not_fail_a_good_session(tmp_path):
    """frame_perf is fitted to the host's poll. A busy host puts single frames tens of
    ms off. The worst steady offset in the rig's recorded sessions is 0.83 ms."""
    left = [3000 + index * PERIOD for index in range(1500)]
    right = [perf + 0.001 + (0.060 if index % 10 < 4 else 0) for index, perf in enumerate(left)]

    diagnostics = _align_exposures(tmp_path, left, right)

    assert diagnostics["synchronizationComplete"]
    assert diagnostics["cameras"]["right"]["exposureOffsetSeconds"] == pytest.approx(0.001)


def test_one_late_second_of_host_times_does_not_fail_a_good_session(tmp_path):
    """The camera reuses its last host-clock fit while it works off a backlog, so one late
    fit shifts every frame of the backlog. A camera that really slipped never comes back."""
    left = [3000 + index * PERIOD for index in range(1500)]
    right = [perf + (0.1 if 450 <= index < 600 else 0) for index, perf in enumerate(left)]

    assert _align_exposures(tmp_path, left, right)["synchronizationComplete"]


def test_a_frame_the_capture_filled_in_has_no_exposure_to_compare(tmp_path):
    left = [3000 + index * PERIOD for index in range(150)]
    right = [perf + (5.0 if index < 100 else 0.0) for index, perf in enumerate(left)]

    assert _align_exposures(
        tmp_path, left, right, blank=range(100))["synchronizationComplete"]


def test_cameras_without_a_shared_trigger_are_not_held_to_one_exposure(tmp_path):
    # Playback and random sources count their own frames from their own start.
    left = [3000 + index * PERIOD for index in range(150)]
    diagnostics = _align_exposures(
        tmp_path, left, [perf + 0.5 for perf in left], shares_trigger=False)

    assert diagnostics["synchronizationComplete"]
    assert diagnostics["cameras"]["right"]["exposureOffsetSeconds"] is None


def test_cameras_with_no_common_exposure_time_are_not_failed_on_timing(tmp_path):
    left = [3000 + index * PERIOD for index in range(20)]
    diagnostics = _align_exposures(tmp_path, left, ["nan"] * 20)

    assert diagnostics["synchronizationComplete"]
    assert diagnostics["cameras"]["right"]["exposureOffsetSeconds"] is None
