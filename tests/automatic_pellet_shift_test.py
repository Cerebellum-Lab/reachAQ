from reachaq.app.model.automatic_pellet_shift import (
    AutomaticPelletShiftController,
    AutomaticShiftPolicy,
    ReachPositionObservation,
)


def _reach(index, x, outcome="failure"):
    return ReachPositionObservation(f"reach-{index}", outcome, (x, -3.0, 1.0))


def test_legacy_batch_clears_after_window_and_matches_deadband():
    controller = AutomaticPelletShiftController(AutomaticShiftPolicy(window_size=3))

    assert controller.add(_reach(1, 2.5), baseline_dcs=(10, 20, 30)) is None
    assert controller.add(_reach(2, 2.5), baseline_dcs=(10, 20, 30)) is None
    first = controller.add(_reach(3, 2.5), baseline_dcs=(10, 20, 30))
    assert first.recommended_shift_dcs == (1.0, 0.0, 0.0)
    assert first.resolved_target_dcs == (11.0, 20.0, 30.0)
    assert controller.add(_reach(4, 2.5), baseline_dcs=(10, 20, 30)) is None


def test_sliding_window_recalculates_for_every_new_reach():
    policy = AutomaticShiftPolicy(window_method="sliding_last_x", window_size=2)
    controller = AutomaticPelletShiftController(policy)

    controller.add(_reach(1, 2.5), baseline_dcs=(0, 0, 0))
    first = controller.add(_reach(2, 2.5), baseline_dcs=(0, 0, 0))
    controller.accept(first.generation)
    second = controller.add(_reach(3, 0.5), baseline_dcs=(0, 0, 0))

    assert first.reach_ids == ("reach-1", "reach-2")
    assert second.reach_ids == ("reach-2", "reach-3")
    assert second.generation == 2


def test_duplicate_and_ineligible_reaches_do_not_advance_window():
    policy = AutomaticShiftPolicy(window_size=2, eligible_outcomes=frozenset({"failure"}))
    controller = AutomaticPelletShiftController(policy)

    assert controller.add(_reach(1, 2.5, "success"), baseline_dcs=(0, 0, 0)) is None
    assert controller.add(_reach(2, 2.5), baseline_dcs=(0, 0, 0)) is None
    assert controller.add(_reach(2, 3.5), baseline_dcs=(0, 0, 0)) is None
    result = controller.add(_reach(3, 2.5), baseline_dcs=(0, 0, 0))
    assert result.reach_ids == ("reach-2", "reach-3")


def test_accept_is_generation_deduplicated_and_retry_reads_absolute_target():
    controller = AutomaticPelletShiftController(AutomaticShiftPolicy(window_size=1))
    result = controller.add(_reach(1, 3.5), baseline_dcs=(10, 20, 30))

    first = controller.accept(result.generation)
    duplicate = controller.accept(result.generation)

    assert first == result.resolved_target_dcs
    assert duplicate is None
    assert controller.accepted_target == first


def test_recommend_only_policy_does_not_change_accepted_target():
    controller = AutomaticPelletShiftController(AutomaticShiftPolicy(
        window_size=1,
        apply_automatically=False,
    ))
    result = controller.add(_reach(1, 3.5), baseline_dcs=(10, 20, 30))

    assert result.recommended_shift_dcs != (0.0, 0.0, 0.0)
    assert controller.accept(result.generation) is None
    assert controller.accepted_target is None


def test_median_reduction_ignores_one_extreme_reach():
    controller = AutomaticPelletShiftController(AutomaticShiftPolicy(
        window_size=3,
        reduction_method="median",
        deadbands_mm=(0.0, 0.0, 0.0),
        maximum_update_mm=(100.0, 100.0, 100.0),
        maximum_absolute_mm=(100.0, 100.0, 100.0),
    ))

    controller.add(_reach(1, 2.0), baseline_dcs=(0, 0, 0))
    controller.add(_reach(2, 2.0), baseline_dcs=(0, 0, 0))
    result = controller.add(_reach(3, 100.0), baseline_dcs=(0, 0, 0))

    assert result.reduced_reach_offset_dcs[0] == 2.0


def _settle(method, *, give_pellet, trials=20, window=5):
    """The mouse always reaches to absolute x = 3.0 and the policy wants the
    hand 1.5 mm past the pellet, so the right pellet x is 1.5."""
    controller = AutomaticPelletShiftController(AutomaticShiftPolicy(
        window_method=method,
        window_size=window,
        target_reach_offset_dcs=(1.5, 0.0, 0.0),
    ))
    pellet_x, used = 0.0, []
    for trial in range(trials):
        generation = controller.add(
            ReachPositionObservation(
                f"t{trial}", "failure", (3.0 - pellet_x, 0.0, 0.0),
                pellet_dcs=(pellet_x, 0.0, 0.0) if give_pellet else None,
            ),
            baseline_dcs=(0.0, 0.0, 0.0),
        )
        if generation is not None:
            controller.accept(generation.generation)
        pellet_x = (controller.accepted_target or (0.0, 0.0, 0.0))[0]
        used.append(round(pellet_x, 6))
    return used


def test_sliding_window_settles_instead_of_winding_up():
    # B5-02: reaches made before a shift were applied again on top of it,
    # so the target oscillated 1.5, 2.7, 3.36, ... -0.47 ...
    for give_pellet in (True, False):
        used = _settle("sliding_last_x", give_pellet=give_pellet)
        assert used[:4] == [0.0] * 4
        assert used[4:] == [1.5] * 16


def test_legacy_batch_still_settles_the_same_way():
    used = _settle("legacy_batch", give_pellet=True)
    assert used == [0.0] * 4 + [1.5] * 16


def test_a_reach_at_an_older_target_is_judged_at_that_target():
    controller = AutomaticPelletShiftController(AutomaticShiftPolicy(
        window_method="sliding_last_x",
        window_size=2,
        target_reach_offset_dcs=(0.0, 0.0, 0.0),
        deadbands_mm=(0.0, 0.0, 0.0),
    ))
    controller.add(ReachPositionObservation("a", "failure", (1.0, 0, 0),
                                            pellet_dcs=(0, 0, 0)),
                   baseline_dcs=(0, 0, 0))
    first = controller.add(ReachPositionObservation("b", "failure", (1.0, 0, 0),
                                                    pellet_dcs=(0, 0, 0)),
                           baseline_dcs=(0, 0, 0))
    controller.accept(first.generation)
    assert controller.accepted_target == (1.0, 0.0, 0.0)
    # Hand at x = 1 again, from a trial that ran at the new target.
    second = controller.add(ReachPositionObservation("c", "failure", (0.0, 0, 0),
                                                     pellet_dcs=(1.0, 0, 0)),
                            baseline_dcs=(0, 0, 0))
    assert second.reduced_reach_offset_dcs == (0.0, 0.0, 0.0)
    assert second.resolved_target_dcs == (1.0, 0.0, 0.0)


def test_a_whole_float_window_size_is_stored_as_an_int():
    # deque(maxlen=15.0) raised in sliding mode (B5-33).
    policy = AutomaticShiftPolicy(window_method="sliding_last_x", window_size=2.0)

    assert policy.window_size == 2 and type(policy.window_size) is int
    AutomaticPelletShiftController(policy).add(_reach(1, 2.5), baseline_dcs=(0, 0, 0))


def test_a_fractional_window_size_is_refused():
    import pytest

    for size in (2.5, True):
        with pytest.raises(ValueError, match="window size"):
            AutomaticShiftPolicy(window_size=size)
