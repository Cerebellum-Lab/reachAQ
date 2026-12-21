"""Audit batch 6 latent defects in the live queue and the behaviour config (B6-22, B6-23)."""
import io

import numpy
import yaml

from reachaq.core.configuration import SystemConfigurationDumper, SystemConfigurationLoader
from reachaq.core.configuration.behavior_configuration import ShiftXYZTarget
from reachaq.core.fixed_array_multiqueue import FixedArrayMultiQueue
from reachaq.core.frame_index import FrameIndexCategory

_FRAME = numpy.zeros((4, 4), dtype="uint8")


def test_a_put_without_an_index_does_not_keep_the_slots_old_category():
    # B6-22: the slot kept a previous EOF marker, which would mis-pair frames.
    queue = FixedArrayMultiQueue(depth=2, cam_count=1, frames_per_camera=1, shape=(4, 4), name="b6-22")
    output = numpy.zeros((1, 4, 4, 3), dtype=numpy.uint8)
    indices = numpy.zeros((1, 1), dtype=numpy.int64)
    # Both slots once held an end marker.
    for _ in range(2):
        queue.put_block(_FRAME, 0, FrameIndexCategory.EOF_RECORDING, timeout=1)
        assert queue.get_output(output, indices, timeout=1)
        assert indices[0, 0] == FrameIndexCategory.EOF_RECORDING
    queue.put(_FRAME, 0, None, timeout=1)
    assert queue.get_output(output, indices, timeout=1)
    assert indices[0, 0] == FrameIndexCategory.ONLINE_NO_RECORDING


def test_a_shift_target_dumps_as_an_offset():
    # B6-23: the representer unpacked the dataclass as a tuple and raised.
    text = yaml.dump(ShiftXYZTarget(), Dumper=SystemConfigurationDumper)
    assert text.startswith("!Offset3DTuple")
    assert tuple(yaml.load(io.StringIO(text), SystemConfigurationLoader)) == (1.5, -3, 1)
