import pytest

from worker import validate_job


@pytest.mark.parametrize("product", ["cmax", "ppi", "cappi", "pcappi", "sri"])
def test_validate_job_accepts_supported_products(product):
    validate_job({"job_id": "job-1", "path": "/mnt/qnap/file.nc4", "product": product})


def test_validate_job_rejects_relative_path():
    with pytest.raises(ValueError, match="absolute"):
        validate_job({"job_id": "job-1", "path": "relative.nc4", "product": "cmax"})


def test_validate_job_rejects_missing_field():
    with pytest.raises(ValueError, match="missing required"):
        validate_job({"job_id": "job-1", "path": "/mnt/qnap/file.nc4"})


def test_validate_job_rejects_unsupported_product():
    with pytest.raises(ValueError, match="unsupported product"):
        validate_job({"job_id": "job-1", "path": "/mnt/qnap/file.nc4", "product": "jpg"})


def test_verify_output_manifest_accepts_fresh_completed(tmp_path):
    import json
    import time
    from datetime import datetime, timezone

    from worker import verify_output_manifest

    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    (tmp_path / "latest.json").write_text(
        json.dumps({"latest": {"status": "completed", "updated_at": now}})
    )
    latest = verify_output_manifest(tmp_path, time.time() - 60)
    assert latest["status"] == "completed"


def test_verify_output_manifest_rejects_stale_manifest(tmp_path):
    import json
    import time

    from worker import verify_output_manifest

    (tmp_path / "latest.json").write_text(
        json.dumps({"latest": {"status": "completed", "updated_at": "2020-01-01T00:00:00Z"}})
    )
    with pytest.raises(RuntimeError, match="not updated"):
        verify_output_manifest(tmp_path, time.time())


def test_verify_output_manifest_rejects_non_completed(tmp_path):
    import json
    import time
    from datetime import datetime, timezone

    from worker import verify_output_manifest

    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    (tmp_path / "latest.json").write_text(
        json.dumps({"latest": {"status": "failed", "updated_at": now}})
    )
    with pytest.raises(RuntimeError, match="not 'completed'"):
        verify_output_manifest(tmp_path, time.time() - 60)
