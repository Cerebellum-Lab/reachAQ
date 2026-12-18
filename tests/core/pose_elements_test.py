import pytest

from reachaq.core.pose_elements import SceneElement, _BaseSceneElement


def test_scene_element_base():
    assert SceneElement.Diamond == "Diamond"


@pytest.mark.parametrize('base_cls', [_BaseSceneElement, SceneElement])
def test_scene_element_singleton(base_cls):
    assert base_cls('Diamond') is SceneElement.Diamond


def test_the_presence_age_of_a_missing_part_is_minus_infinity():
    # It used to return the age of the last onset while the part was missing (B5-25).
    import math

    from reachaq.core.pose_elements import ScenePartsPresenceContext

    context = ScenePartsPresenceContext(
        last_perf_c=10.0,
        present_last_perf_c={"Pellet": 5.0},
        missing_last_perf_c={"Pellet": 7.0},
    )

    assert context.get_presence_age("Pellet") == -math.inf
    context.present_last_perf_c["Pellet"] = 9.0
    assert context.get_presence_age("Pellet") == 1.0
