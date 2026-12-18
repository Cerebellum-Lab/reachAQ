"""Reach segmentation reports the frame a pellet was really placed. (Audit B9-01.)

Synthetic, clean 3D: the pellet sits at home (0, 0, 0) with p = 1 over two
spans and is absent (p = 0, far away) elsewhere; the cover is not installed
and the hands are far from the pellet.
"""

import numpy as np
import pandas as pd

from reachaq.inference.analysis._segment_reaches_f1 import segment_reaches_f11

FPS = 150
N = 6000
PARTS = ["Pellet", "Triangle", "Star", "Tongue_mid", "R_Hand", "L_Hand"]


def scene(spans, flicker=()):
    cols = pd.MultiIndex.from_product([PARTS, ["x", "y", "z", "p"]])
    df = pd.DataFrame(np.zeros((N, len(cols))), columns=cols)
    present = np.zeros(N, bool)
    for start, stop in tuple(spans) + tuple(flicker):
        present[start:stop] = True
    df[("Pellet", "x")] = np.where(present, 0.0, 40.0)
    df[("Pellet", "y")] = np.where(present, 0.0, 40.0)
    df[("Pellet", "z")] = np.where(present, 0.0, -30.0)
    df[("Pellet", "p")] = present.astype(float)
    for part in ("Triangle", "Star"):
        for c in "xyz":
            df[(part, c)] = np.nan
        df[(part, "p")] = 0.0
    for part, x in (("Tongue_mid", 60.0), ("R_Hand", 50.0), ("L_Hand", -50.0)):
        df[(part, "x")] = x
        df[(part, "p")] = 1.0
    return df


def segment(df):
    _, _, _, events, _, found, search_starts = segment_reaches_f11(
        df_3d=df, frame_rate=FPS, pellet_home=(0.0, 0.0, 0.0), debug=0
    )
    return events, found, search_starts


def test_first_and_later_pellets_report_their_own_placement_frame():
    events, found, _ = segment(scene([(1000, 2000), (3500, 4500)]))

    assert [e["placed"] for e in events] == [1000, 3500]
    assert found == [1000, 3500]
    # The loss frame is the last frame the pellet was still at home.
    assert [e["lost"] for e in events] == [1999, 4499]


def test_a_broken_partial_streak_does_not_move_the_placement_frame():
    events, found, _ = segment(scene([(1000, 2000), (3500, 4500)], flicker=[(900, 903)]))

    assert [e["placed"] for e in events] == [1000, 3500]
    assert found == [1000, 3500]


def test_a_pellet_placed_at_the_first_frame_is_placed_at_zero():
    events, _, _ = segment(scene([(0, 1000)]))

    assert [e["placed"] for e in events] == [0]


def test_reach_search_windows_start_where_they_did_before_the_fix():
    # The reach and drop windows are unchanged: they start at 0 for the first
    # pellet and at the previous pellet's loss afterwards, so the counts stay
    # comparable with earlier sessions. Changing them is a separate decision.
    _, _, search_starts = segment(scene([(1000, 2000), (3500, 4500)]))

    assert search_starts == [0, 1999]
