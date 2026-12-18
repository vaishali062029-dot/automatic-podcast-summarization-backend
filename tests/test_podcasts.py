"""Upload validation, ownership isolation, listing/search/filter, deletion, media streaming."""

from pathlib import Path

from tests.conftest import register, run_worker_once, upload


def test_upload_accepts_audio_and_queues_job(client, auth, sample_mp3):
    r = upload(client, auth, sample_mp3, title="My First Episode")
    assert r.status_code == 202, r.text
    body = r.json()
    assert body["status"] == "queued"
    assert body["title"] == "My First Episode"
    assert body["source_type"] == "upload"
    assert body["file_size"] == sample_mp3.stat().st_size
    status = client.get(f"/api/podcasts/{body['id']}/status", headers=auth).json()
    assert status["is_terminal"] is False
    assert [s["key"] for s in status["stages"]] == [
        "uploaded", "validating", "preprocessing", "transcribing", "summarizing", "completed"]
    assert status["stages"][0]["state"] == "done"


def test_upload_rejects_unsupported_extension(client, auth, tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("hello")
    r = upload(client, auth, p)
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "unsupported_format"


def test_upload_rejects_fake_audio_content(client, auth, tmp_path):
    p = tmp_path / "fake.mp3"
    p.write_bytes(b"<html>definitely not audio</html>" * 10)
    r = upload(client, auth, p)
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "invalid_audio"


def test_upload_rejects_empty_file(client, auth, tmp_path):
    p = tmp_path / "empty.mp3"
    p.write_bytes(b"")
    assert upload(client, auth, p).status_code == 400


def test_upload_rejects_oversized_file(client, auth, tmp_path, container):
    container.settings.max_upload_mb = 1
    p = tmp_path / "big.mp3"
    p.write_bytes(b"ID3" + b"\x00" * (1024 * 1024 + 10))
    r = upload(client, auth, p)
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "file_too_large"


def test_duplicate_upload_is_rejected_with_existing_id(client, auth, sample_mp3):
    first = upload(client, auth, sample_mp3).json()
    r = upload(client, auth, sample_mp3, filename="renamed.mp3")
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "duplicate_podcast"
    assert r.json()["error"]["details"]["podcast_id"] == first["id"]


def test_users_cannot_access_each_others_podcasts(client, auth, sample_mp3):
    pid = upload(client, auth, sample_mp3).json()["id"]
    other = register(client, email="other@example.com")
    for path in ("", "/status", "/transcript", "/summary", "/audio-url"):
        assert client.get(f"/api/podcasts/{pid}{path}", headers=other).status_code == 404
    assert client.delete(f"/api/podcasts/{pid}", headers=other).status_code == 404
    assert client.get("/api/podcasts", headers=other).json()["total"] == 0
    # The same file is not a duplicate for a different user.
    assert upload(client, other, sample_mp3).status_code == 202


def test_list_search_filter_and_sort(client, auth, sample_mp3, tmp_path, container):
    from app.services import audio

    other = tmp_path / "other.wav"
    audio.make_test_tone(other, seconds=2, fmt_args=["-ar", "8000"])
    upload(client, auth, sample_mp3, title="Machine learning basics")
    upload(client, auth, other, title="Cooking with herbs")
    assert run_worker_once(container)  # completes one of them (fake providers)

    all_items = client.get("/api/podcasts", headers=auth).json()
    assert all_items["total"] == 2
    found = client.get("/api/podcasts", headers=auth, params={"q": "machine"}).json()
    assert [i["title"] for i in found["items"]] == ["Machine learning basics"]
    completed = client.get("/api/podcasts", headers=auth, params={"status": "completed"}).json()
    processing = client.get("/api/podcasts", headers=auth, params={"status": "processing"}).json()
    assert completed["total"] == 1 and processing["total"] == 1
    by_title = client.get("/api/podcasts", headers=auth, params={"sort": "title"}).json()
    assert by_title["items"][0]["title"] == "Cooking with herbs"
    paged = client.get("/api/podcasts", headers=auth, params={"page_size": 1, "page": 2}).json()
    assert len(paged["items"]) == 1 and paged["page"] == 2
    assert client.get("/api/podcasts", headers=auth, params={"status": "bogus"}).status_code == 422


def test_rename_podcast(client, auth, sample_mp3):
    pid = upload(client, auth, sample_mp3).json()["id"]
    r = client.patch(f"/api/podcasts/{pid}", headers=auth, json={"title": "  Better   title "})
    assert r.status_code == 200 and r.json()["title"] == "Better title"


def test_delete_removes_data_and_audio(client, auth, sample_mp3, container):
    pid = upload(client, auth, sample_mp3).json()["id"]
    run_worker_once(container)
    storage_root = Path(container.settings.local_storage_dir)
    assert any(storage_root.rglob("audio.mp3"))
    assert client.delete(f"/api/podcasts/{pid}", headers=auth).status_code == 204
    assert client.get(f"/api/podcasts/{pid}", headers=auth).status_code == 404
    assert not any(storage_root.rglob("audio.mp3"))
    assert client.get("/api/search", headers=auth, params={"q": "sleep"}).json()["hits"] == []


def test_audio_url_streams_with_range_support(client, auth, sample_mp3):
    pid = upload(client, auth, sample_mp3).json()["id"]
    info = client.get(f"/api/podcasts/{pid}/audio-url", headers=auth).json()
    assert info["url"].startswith("http://testserver/api/media/")
    path = info["url"].replace("http://testserver", "")
    full = client.get(path)
    assert full.status_code == 200 and full.content == sample_mp3.read_bytes()
    partial = client.get(path, headers={"Range": "bytes=0-99"})
    assert partial.status_code == 206 and len(partial.content) == 100
    assert client.get("/api/media/not-a-valid-token").status_code == 401


def test_health_and_meta(client):
    h = client.get("/api/health")
    assert h.status_code == 200 and h.json()["database"] == "ok"
    m = client.get("/api/meta").json()
    assert "mp3" in m["allowed_extensions"] and m["transcription_configured"] is True


def test_openapi_docs_available(client):
    assert client.get("/docs").status_code == 200
    spec = client.get("/openapi.json").json()
    assert "/api/podcasts/upload" in spec["paths"]
