"""The laser-kill qualification passes only on a reader that followed the output.

A reader on the wrong or an unplugged input reads 0 V throughout, which is also
what a safe output reads: the run must not call that safe to reconnect.
"""

import pytest

import qualify_laser_kill_test as rig
from qualify_laser_kill_test import _no_real_hardware, daq  # noqa: F401  (fixtures)

_ZERO = rig._samples(lambda _t: 0.0)
_ROWS = "--cases=sigkill-software-dc,sigterm-software-dc,sigkill-hardware-pulse-r1"


def _cued(case, level):
    pid = 5000 + int(level)
    return rig._CuedProcess(
        pid=pid, ready=f"READY pid={pid} timing=software waveform=dc mode=clean level={level:.4f}")


def _refused_to_start(case, level):
    return rig._Process(pid=4300, ready="REFUSED the laser did not open", alive=False, returncode=2)


def _execute(daq, tmp_path, capsys, make, *flags, samples):  # noqa: F811
    status, args, _ = rig._execute(daq, tmp_path, make, *flags, samples=samples)
    return status, capsys.readouterr().out, rig._read_jsonl(args)[-1]["end_state"]


@pytest.mark.parametrize("make, flags", [
    (_cued, ["--tracking-check"]),
    (rig._killable, [_ROWS]),
    (_refused_to_start, [_ROWS]),
], ids=["tracking", "rows", "every-victim-refused"])
def test_a_reader_that_never_followed_the_output_fails_the_run(
        daq, tmp_path, capsys, make, flags):  # noqa: F811
    status, text, end_state = _execute(daq, tmp_path, capsys, make, *flags, samples=_ZERO)
    assert status == 1 and "DO NOT RECONNECT" in text
    assert end_state["confirmed"] is False and "the reader never" in end_state["reason"]
    assert "end state: reopen ok" not in text      # no plain all-clear line above the banner


def test_the_level_at_the_kill_without_one_real_verdict_fails_the_run(
        daq, tmp_path, capsys):  # noqa: F811
    """The level was seen, but the victim did not end as its row says, so nothing was judged."""
    class _EndsWrongly(rig._Process):
        def kill_by(self, pid, sig):
            super().kill_by(pid, sig)
            self.returncode = 3

    status, text, end_state = _execute(
        daq, tmp_path, capsys, lambda case, level: _EndsWrongly(), "--cases=sigkill-software-dc",
        samples=rig._samples(rig._held_until_the_reopen))
    assert status == 1 and "DO NOT RECONNECT" in text
    assert "no row gave a verdict" in end_state["reason"]


def test_rows_refused_by_design_are_not_a_verdict(daq, tmp_path, capsys):  # noqa: F811
    status, text, _ = _execute(
        daq, tmp_path, capsys, rig._killable, "--cases=clean-software-pulse", samples=_ZERO)
    assert status == 1 and "DO NOT RECONNECT" in text


def test_the_minimum_read_as_the_minimum_is_not_following(daq, tmp_path, capsys):  # noqa: F811
    """The tracking check's 0 V level, seen at 0 V by a reader that saw nothing else."""
    status, text, _ = _execute(
        daq, tmp_path, capsys, _cued, "--tracking-check", samples=rig._samples(lambda _t: 0.04))
    assert status == 1 and "DO NOT RECONNECT" in text


def test_a_reader_that_followed_the_tracking_levels_passes(daq, tmp_path, capsys):  # noqa: F811
    status, text, end_state = _execute(
        daq, tmp_path, capsys, _cued, "--tracking-check",
        samples=rig._samples(rig._tracked_then_down))
    assert status == 0 and "DO NOT RECONNECT" not in text
    assert end_state["confirmed"] is True


def test_one_row_with_a_verdict_passes(daq, tmp_path, capsys):  # noqa: F811
    status, text, end_state = _execute(
        daq, tmp_path, capsys, rig._killable, _ROWS,
        samples=rig._samples(rig._held_until_the_reopen))
    assert status == 0 and "DO NOT RECONNECT" not in text
    assert end_state["confirmed"] is True
