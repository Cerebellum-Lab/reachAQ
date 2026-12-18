import csv
import hashlib
import json

import pytest

from reachaq.app.model.animal_metadata_sync import AnimalMetadataSyncService
from reachaq.app.model.animal_registry import AnimalRegistry
from reachaq.app.model.animal_sources.config import SourceConfiguration, build_source
from reachaq.app.model.animal_sources.credentials import CredentialStore
from reachaq.app.model.animal_sources.mapping import softmouse_mapping


TAG = "360002353933099"


def publish(directory, *, digest_override=None, total_rows=None, tagged_rows=None):
    source = directory / "SoftMouse-AnimalList-current.csv"
    with source.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Physical Tag", "Plate ID", "State"])
        writer.writerow(["PT-1", TAG, "Stock"])
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest = directory / "SoftMouse-AnimalList-current.manifest.json"
    value = {
                "schemaVersion": 1,
                "filename": source.name,
                "sha256": digest_override or digest,
                "size": source.stat().st_size,
                "publishedUtc": "2026-08-10T00:00:00Z",
            }
    if total_rows is not None:
        value["totalSourceRows"] = total_rows
    if tagged_rows is not None:
        value["taggedRows"] = tagged_rows
    manifest.write_text(json.dumps(value))
    return manifest


def service(tmp_path, manifest, can_refresh=lambda: True):
    configured = build_source(
        SourceConfiguration("publication", {"manifest": str(manifest)}, softmouse_mapping()),
        credentials=CredentialStore(keyring_backend=False, fallback_path=tmp_path / "secrets.json"),
    )
    return AnimalMetadataSyncService(
        configured=configured,
        local_staging_directory=tmp_path / "local",
        registry=AnimalRegistry(tmp_path / "registry.sqlite3"),
        can_refresh=can_refresh,
    )


def test_manifest_is_completion_marker_for_verified_local_refresh(tmp_path):
    manifest = publish(tmp_path)
    sync = service(tmp_path, manifest)

    result = sync.refresh_now()

    assert result.preview.batch.accepted_rows == 1
    assert sync.registry.resolve_rfid(TAG).identity.subject_id == "PT-1"


def test_refresh_is_refused_when_busy(tmp_path):
    manifest = publish(tmp_path)
    with pytest.raises(RuntimeError, match="session is active"):
        service(tmp_path, manifest, can_refresh=lambda: False).refresh_now()


def test_bad_manifest_preserves_last_known_good_cache(tmp_path):
    manifest = publish(tmp_path)
    sync = service(tmp_path, manifest)
    sync.refresh_now()
    publish(tmp_path, digest_override="0" * 64)

    with pytest.raises(ValueError, match="hash differs"):
        sync.refresh_now()

    assert sync.registry.resolve_rfid(TAG).identity.subject_id == "PT-1"


def test_refresh_rechecks_session_state_before_replacing_cache(tmp_path):
    manifest = publish(tmp_path)
    checks = iter((True, False))
    sync = service(tmp_path, manifest, can_refresh=lambda: next(checks))

    with pytest.raises(RuntimeError, match="session became active"):
        sync.refresh_now()

    assert sync.registry.resolve_rfid(TAG) is None


def test_manifest_counts_must_match_parsed_export(tmp_path):
    manifest = publish(tmp_path, total_rows=99, tagged_rows=1)
    sync = service(tmp_path, manifest)

    with pytest.raises(ValueError, match="row count differs"):
        sync.refresh_now()


def test_refresh_due_and_cache_status_use_import_ledger(tmp_path):
    manifest = publish(tmp_path, total_rows=1, tagged_rows=1)
    sync = service(tmp_path, manifest)
    assert sync.refresh_due()

    result = sync.refresh_now()
    status = sync.cache_status()

    assert not sync.refresh_due()
    assert status.source_file_sha256 == result.preview.batch.source_file_sha256
    assert status.tagged_rows == 1
    assert status.age_seconds is not None


def test_refresh_after_a_mapping_change_applies_the_new_mapping(tmp_path):
    # Running setup again to fix the RFID column, then refreshing before the
    # source file changes, must replace the cache, not answer "unchanged".
    from reachaq.app.model.animal_sources.mapping import ColumnMapping

    export = tmp_path / "colony.csv"
    export.write_text(
        "Tag,Name,Plate ID,Alt ID,State\n"
        "T1,mouse-a,111,AAA,active\n"
        "T2,mouse-b,222,BBB,active\n",
        encoding="utf-8",
    )
    registry = AnimalRegistry(tmp_path / "registry.sqlite3")
    credentials = CredentialStore(keyring_backend=False, fallback_path=tmp_path / "s.json")

    def refresh(rfid_column):
        mapping = ColumnMapping(
            external_identity_column="Tag",
            new_animal_name_column="Name",
            rfid_column=rfid_column,
            state_column="State",
        )
        configured = build_source(
            SourceConfiguration("spreadsheet", {"path": str(export)}, mapping),
            credentials=credentials,
        )
        return AnimalMetadataSyncService(
            configured=configured,
            local_staging_directory=tmp_path / "local",
            registry=registry,
            can_refresh=lambda: True,
        ).refresh_now()

    assert not refresh("Plate ID").registry_result.unchanged
    assert registry.resolve_rfid("111").identity.subject_id == "T1"

    result = refresh("Alt ID")

    assert not result.registry_result.unchanged
    assert registry.resolve_rfid("111") is None
    assert registry.resolve_rfid("AAA").identity.subject_id == "T1"
    assert registry.resolve_rfid("BBB").identity.subject_id == "T2"
    # The same mapping again is still recognised as unchanged.
    assert refresh("Alt ID").registry_result.unchanged
