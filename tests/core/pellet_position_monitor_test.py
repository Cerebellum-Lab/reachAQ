"""A stopped pellet-position monitor keeps no samples (B6-12)."""
from types import SimpleNamespace

from reachaq.core import Offset3DTuple
from reachaq.core.analysis.pellet_position_monitor import PelletMisplacedDetector


def _dcs():
    return SimpleNamespace(fully_valid=True, diamond_coord=Offset3DTuple(0, 0, 0),
                           inference_to_diamond=lambda offset: offset)


def test_poses_while_stopped_are_not_kept():
    monitor = PelletMisplacedDetector()
    monitor.dcs_config = _dcs()
    for _ in range(100):
        monitor.update(Offset3DTuple(1, 2, 3))
    assert monitor._prev_data == []


def test_poses_while_running_are_kept():
    monitor = PelletMisplacedDetector()
    monitor.dcs_config = _dcs()
    monitor._running = True
    monitor.update(Offset3DTuple(1, 2, 3))
    assert len(monitor._prev_data) == 1
