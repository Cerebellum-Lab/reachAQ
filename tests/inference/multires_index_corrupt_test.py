"""A calibration index whose fields have the wrong type is skipped like any damaged one (B4-08)."""

import logging

from reachaq.inference.multires_calibration import store

_GOOD = """format: 3
id: aa
created: '2026-12-01T10:00:00'
board: {square_mm: 4.0, rows: 6, cols: 8}
cameras: [{name: left, serial: '1', camera_id: 1, calibrated: true, reason: ''}]
preset_sets: [{name: live, cameras: {left: {binning: 1, width: 10, height: 10, offset_x: 0, offset_y: 0}}}]
verdict: pass
override: null
motor_scale: 1.0
capture: {}
"""


def test_an_index_with_a_field_of_the_wrong_type_is_not_a_calibration(tmp_path, caplog):
    folder = tmp_path / "cal"
    folder.mkdir()
    (folder / "calibration.yaml").write_text(
        _GOOD.replace("board: {square_mm: 4.0, rows: 6, cols: 8}", "board: checker"))

    with caplog.at_level(logging.WARNING):
        assert store._index_or_none(folder) is None
    assert "is not treated as a multi-resolution calibration" in caplog.text
