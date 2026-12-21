"""B9-03, Ben's call: the DCS or recorded camera offsets win over the session's own Diamond.

reorient_and_center_step1 with center_method (1, Diamond), which intersession_process and
session_reach_3d always pass, replaced loaded offsets with the session's Diamond median (or
with zeros when the Diamond was seen in fewer than two frames). The Diamond median is now the
fallback for a session with no offsets recorded.
"""

import numpy as np
import pandas as pd
import pytest

from reachaq.inference.analysis.prepare_jetson_data import reorient_and_center_step1

FRAMES = 50
LOADED = {"x_off": 10.0, "y_off": 20.0, "z_off": 30.0}


def _session(diamond_frames):
    columns = pd.MultiIndex.from_product(
        [["Pellet", "Diamond"], ["x", "y", "z", "p"]], names=["bodyparts", "coords"])
    df = pd.DataFrame(np.zeros((FRAMES, len(columns))), columns=columns)
    df[("Pellet", "x")], df[("Pellet", "y")], df[("Pellet", "z")] = 11.0, 22.0, 33.0
    df[("Pellet", "p")] = 1.0
    df[("Diamond", "x")], df[("Diamond", "y")], df[("Diamond", "z")] = 1.0, 2.0, 3.0
    df[("Diamond", "p")] = (np.arange(FRAMES) < diamond_frames).astype(float)
    return df


def _pellet(cam_offsets, diamond_frames):
    out = reorient_and_center_step1(
        df_3d=_session(diamond_frames), src_dir=".", bpts=["Pellet", "Diamond"],
        center_method=(1, "Diamond"), frame_rate=150, stereo_file={}, calib_metadata=None,
        square_size=None, cam_names=["left", "right"], cam_offsets=cam_offsets,
        save_offsets=False, frame_transform=np.eye(3))
    return out["Pellet"][["x", "y", "z"]].iloc[0].tolist()


@pytest.mark.parametrize("diamond_frames", [40, 1])
def test_loaded_offsets_are_used_whatever_the_sessions_diamond_says(diamond_frames):
    assert _pellet(dict(LOADED), diamond_frames) == pytest.approx([1.0, 2.0, 3.0])


@pytest.mark.parametrize("cam_offsets", [None, {}])
def test_with_no_offsets_recorded_the_session_centres_on_its_diamond(cam_offsets):
    assert _pellet(cam_offsets, 40) == pytest.approx([10.0, 20.0, 30.0])
