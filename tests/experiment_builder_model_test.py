import pytest

from reachaq.app.model.trial_protocol_schedule import ProtocolPatch
from reachaq.app.model.trial_protocol_set import (
    ExperimentComposition,
    ExperimentSetEntry,
    TrialProtocolSet,
)
from reachaq.app.model.trial_protocol_set_repository import (
    ExperimentCompositionRepository,
    TrialProtocolSetRepository,
)


def make_set(set_id="baseline"):
    return TrialProtocolSet(
        set_id=set_id,
        name=set_id.title(),
        trial_count=2,
        defaults=ProtocolPatch.from_mapping({"enabled": True}),
    )


@pytest.fixture
def stocked(app_model, tmp_path):
    sets = TrialProtocolSetRepository(tmp_path / "sets")
    sets.reload()
    sets.save(make_set("baseline"))
    sets.save(make_set("stim"))
    experiments = ExperimentCompositionRepository(tmp_path / "experiments")
    experiments.reload()
    app_model._trial_protocol_set_repository = sets
    app_model._experiment_repository = experiments
    return app_model


def test_with_entries_replaces_the_list():
    composition = ExperimentComposition(experiment_id="day3", name="Day 3")

    updated = composition.with_entries(
        (ExperimentSetEntry(set_id="baseline", set_revision=1),)
    )

    assert composition.entries == ()
    assert updated.entries[0].set_id == "baseline"
    assert updated.experiment_id == "day3"


def test_creating_an_experiment_starts_it_empty(stocked):
    created = stocked.create_experiment("day3", "Day 3")

    assert created.experiment_id == "day3"
    assert created.entries == ()
    assert stocked._experiment_repository.get("day3") is not None


def test_creating_a_duplicate_experiment_is_refused(stocked):
    stocked.create_experiment("day3", "Day 3")

    with pytest.raises(ValueError, match="already exists"):
        stocked.create_experiment("day3", "Day 3 again")


def test_saving_entries_replaces_them_and_bumps_the_revision(stocked):
    created = stocked.create_experiment("day3", "Day 3")

    saved = stocked.save_experiment_entries(
        "day3",
        (
            ExperimentSetEntry(set_id="baseline", set_revision=1, repeat=2),
            ExperimentSetEntry(
                set_id="stim", set_revision=1, shuffle_trials=True
            ),
        ),
    )

    assert [entry.set_id for entry in saved.entries] == ["baseline", "stim"]
    assert saved.entries[0].repeat == 2
    assert saved.entries[1].shuffle_trials is True
    assert saved.revision == created.revision + 1


def test_saving_entries_onto_an_unknown_experiment_is_refused(stocked):
    with pytest.raises(ValueError, match="missing"):
        stocked.save_experiment_entries("missing", ())


def test_an_experiment_built_this_way_compiles(stocked):
    stocked.create_experiment("day3", "Day 3")
    stocked.save_experiment_entries(
        "day3",
        (ExperimentSetEntry(set_id="baseline", set_revision=1, repeat=3),),
    )

    compiled = stocked.compile_and_save_experiment("day3")

    assert compiled.trial_count == 6


def test_entries_can_be_cleared(stocked):
    stocked.create_experiment("day3", "Day 3")
    stocked.save_experiment_entries(
        "day3", (ExperimentSetEntry(set_id="baseline", set_revision=1),)
    )

    saved = stocked.save_experiment_entries("day3", ())

    assert saved.entries == ()


def test_recompiling_the_selected_experiment_reselects_its_new_revision(stocked):
    # The compile overwrote the selected protocol's id with a new revision
    # but left the selection and schedule on the old one: the sidebar showed
    # revision N+1 while Record ran revision N (audit prod25-01).
    stocked.create_experiment("day3", "Day 3")
    stocked.save_experiment_entries(
        "day3", (ExperimentSetEntry(set_id="baseline", set_revision=1, repeat=3),))
    stocked.compile_and_save_experiment("day3")
    stocked.select_ordered_protocol("day3")
    stocked.save_experiment_entries(
        "day3", (ExperimentSetEntry(set_id="baseline", set_revision=1, repeat=1),))

    recompiled = stocked.compile_and_save_experiment("day3")

    assert stocked._selected_ordered_protocol.revision == recompiled.revision
    assert stocked._trial_protocol_schedule.document.revision == recompiled.revision


def test_compiling_is_refused_while_a_session_records(stocked):
    from reachaq.app.model.app_model_status import SessionRecordingStatus

    stocked.create_experiment("day3", "Day 3")
    stocked.save_experiment_entries(
        "day3", (ExperimentSetEntry(set_id="baseline", set_revision=1),))
    stocked._recording_session.status = SessionRecordingStatus.RECORDING

    with pytest.raises(RuntimeError):
        stocked.compile_and_save_experiment("day3")
    assert stocked._trial_protocol_repository.get("day3") is None


def _hand_built_protocol(stocked, tmp_path, protocol_id):
    from reachaq.app.model.trial_protocol_repository import TrialProtocolRepository
    from reachaq.app.model.trial_protocol_schedule import TrialProtocolDocument

    stocked._trial_protocol_repository = TrialProtocolRepository(tmp_path / "protocols")
    return stocked.save_ordered_protocol(TrialProtocolDocument(
        protocol_id=protocol_id,
        name="Hand built",
        trial_count=4,
        defaults=ProtocolPatch.from_mapping({"enabled": True}),
    ))


def test_an_experiment_cannot_take_a_hand_built_protocols_id(stocked, tmp_path):
    # B5-07: compiling replaced a protocol of the same id with no warning.
    _hand_built_protocol(stocked, tmp_path, "mouse-a")

    with pytest.raises(ValueError, match="protocol 'mouse-a' already exists"):
        stocked.create_experiment("mouse-a", "Mouse A")


def test_compiling_never_replaces_a_hand_built_protocol(stocked, tmp_path):
    stocked.create_experiment("mouse-a", "Mouse A")
    stocked.save_experiment_entries(
        "mouse-a", (ExperimentSetEntry(set_id="baseline", set_revision=1),))
    # Made after the experiment, e.g. in another window.
    _hand_built_protocol(stocked, tmp_path, "mouse-a")

    with pytest.raises(ValueError, match="protocol 'mouse-a' already exists"):
        stocked.compile_and_save_experiment("mouse-a")

    assert stocked._trial_protocol_repository.get("mouse-a").name == "Hand built"


def test_recompiling_replaces_the_experiments_own_protocol(stocked, tmp_path):
    from reachaq.app.model.trial_protocol_repository import TrialProtocolRepository

    stocked._trial_protocol_repository = TrialProtocolRepository(tmp_path / "protocols")
    stocked.create_experiment("mouse-a", "Mouse A")
    stocked.save_experiment_entries(
        "mouse-a", (ExperimentSetEntry(set_id="baseline", set_revision=1),))
    first = stocked.compile_and_save_experiment("mouse-a")

    second = stocked.compile_and_save_experiment("mouse-a")

    assert second.revision == first.revision + 1


def test_the_compiled_description_names_the_saved_experiment_revision(stocked):
    # The compile saves the composition (revision N+1, the only one kept), so
    # the protocol must name that revision, not the one it compiled from (B5-18).
    stocked.create_experiment("day3", "Day 3")
    stocked.save_experiment_entries(
        "day3", (ExperimentSetEntry(set_id="baseline", set_revision=1),))

    compiled = stocked.compile_and_save_experiment("day3")

    saved = stocked._experiment_repository.get("day3")
    assert "experiment day3 revision {}:".format(saved.revision) in compiled.description
