"""URL safety (SSRF), platform restrictions, RSS parsing, source inspection and URL-based processing."""

import httpx
import pytest

from app.services.ingestion import (
    SafeFetcher,
    SourceError,
    inspect_source,
    parse_feed,
    parse_itunes_duration,
    validate_public_url,
)
from tests.conftest import PUBLIC_IP, run_worker_once

PUBLIC = lambda host: [PUBLIC_IP]  # noqa: E731

RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
<channel>
  <title>The Learning Lab</title>
  <itunes:author>Lab Media</itunes:author>
  <description>&lt;p&gt;Weekly talks about &lt;b&gt;learning&lt;/b&gt;&lt;/p&gt;</description>
  <itunes:image href="https://cdn.example.com/cover.jpg"/>
  <item>
    <title>Episode 2: Sleep</title>
    <pubDate>Tue, 10 Dec 2024 08:00:00 GMT</pubDate>
    <itunes:duration>01:02:03</itunes:duration>
    <enclosure url="https://cdn.example.com/ep2.mp3" length="1234567" type="audio/mpeg"/>
  </item>
  <item><title>Blog post without audio</title></item>
  <item>
    <title>Episode 1: Habits</title>
    <itunes:duration>1800</itunes:duration>
    <enclosure url="https://cdn.example.com/ep1.m4a" type="audio/x-m4a"/>
  </item>
</channel>
</rss>"""


@pytest.mark.parametrize("url,code", [
    ("ftp://example.com/a.mp3", "invalid_source"),
    ("https://www.youtube.com/watch?v=abc", "unsupported_platform"),
    ("https://open.spotify.com/episode/123", "unsupported_platform"),
    ("https://user:pass@example.com/a.mp3", "invalid_source"),
])
def test_rejected_urls(url, code):
    with pytest.raises(SourceError) as exc:
        validate_public_url(url, PUBLIC)
    assert exc.value.code == code


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "::1", "fd00::1", "0.0.0.0"])
def test_private_addresses_blocked(ip):
    with pytest.raises(SourceError) as exc:
        validate_public_url("https://sneaky.example.com/a.mp3", lambda h: [ip])
    assert exc.value.code == "forbidden_address"


def test_public_url_allowed():
    assert validate_public_url("https://cdn.example.com/a.mp3", PUBLIC) == "https://cdn.example.com/a.mp3"


def test_redirect_to_private_address_is_blocked():
    def handler(request):
        return httpx.Response(302, headers={"location": "http://internal.example/secret"})

    resolver = lambda host: ["10.1.2.3"] if host == "internal.example" else [PUBLIC_IP]  # noqa: E731
    fetcher = SafeFetcher(resolver=resolver, transport=httpx.MockTransport(handler))
    with pytest.raises(SourceError) as exc:
        fetcher.fetch_bytes("https://cdn.example.com/a.mp3", 1000)
    assert exc.value.code == "forbidden_address"


def test_parse_feed_extracts_audio_episodes():
    feed = parse_feed(RSS, "https://feeds.example.com/lab.xml")
    assert feed.title == "The Learning Lab" and feed.author == "Lab Media"
    assert feed.description == "Weekly talks about learning"
    assert [e.title for e in feed.episodes] == ["Episode 2: Sleep", "Episode 1: Habits"]
    ep = feed.episodes[0]
    assert ep.duration_seconds == 3723 and ep.file_size == 1234567 and ep.published_at.startswith("2024-12-10")
    assert ep.image_url == "https://cdn.example.com/cover.jpg"


def test_parse_feed_rejects_xml_bombs_and_garbage():
    bomb = b'<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]><rss>&lol2;</rss>'
    with pytest.raises(SourceError):
        parse_feed(bomb, "u")
    with pytest.raises(SourceError):
        parse_feed(b"not xml", "u")


def test_itunes_duration_formats():
    assert parse_itunes_duration("1:00:00") == 3600
    assert parse_itunes_duration("45:30") == 2730
    assert parse_itunes_duration("90") == 90
    assert parse_itunes_duration("abc") is None


def _fetcher(routes: dict[str, httpx.Response]) -> SafeFetcher:
    def handler(request):
        return routes.get(str(request.url), httpx.Response(404))

    return SafeFetcher(resolver=PUBLIC, transport=httpx.MockTransport(handler))


def test_inspect_detects_audio_feed_and_web_page(sample_mp3):
    fetcher = _fetcher({
        "https://cdn.example.com/ep.mp3": httpx.Response(200, headers={"content-type": "audio/mpeg",
                                                                        "content-length": "999"}, content=b"ID3..."),
        "https://feeds.example.com/lab.xml": httpx.Response(200, headers={"content-type": "application/rss+xml"},
                                                             content=RSS),
        "https://example.com/blog": httpx.Response(200, headers={"content-type": "text/html"},
                                                   content=b"<!DOCTYPE html><html></html>"),
    })
    audio_res = inspect_source("https://cdn.example.com/ep.mp3", fetcher)
    assert audio_res.kind == "audio" and audio_res.file_size == 999 and audio_res.title == "ep"
    feed_res = inspect_source("https://feeds.example.com/lab.xml", fetcher)
    assert feed_res.kind == "feed" and len(feed_res.feed.episodes) == 2
    with pytest.raises(SourceError) as exc:
        inspect_source("https://example.com/blog", fetcher)
    assert exc.value.code == "not_audio"


def test_apple_podcasts_link_resolves_to_public_feed():
    fetcher = _fetcher({
        "https://itunes.apple.com/lookup?id=12345&entity=podcast":
            httpx.Response(200, json={"results": [{"feedUrl": "https://feeds.example.com/lab.xml"}]}),
        "https://feeds.example.com/lab.xml": httpx.Response(200, headers={"content-type": "application/xml"},
                                                             content=RSS),
    })
    res = inspect_source("https://podcasts.apple.com/us/podcast/the-lab/id12345", fetcher)
    assert res.kind == "feed" and res.url == "https://feeds.example.com/lab.xml"


def test_inspect_endpoint(client, auth, container):
    container.pipeline_deps.fetcher_factory = lambda: _fetcher({
        "https://feeds.example.com/lab.xml": httpx.Response(200, headers={"content-type": "text/xml"}, content=RSS)})
    r = client.post("/api/sources/inspect", headers=auth, json={"url": "https://feeds.example.com/lab.xml"})
    assert r.status_code == 200 and r.json()["kind"] == "feed"
    assert r.json()["feed"]["episodes"][0]["audio_url"] == "https://cdn.example.com/ep2.mp3"
    r = client.post("/api/sources/inspect", headers=auth, json={"url": "https://youtu.be/xyz123"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "unsupported_platform"


def test_process_url_downloads_and_completes(client, auth, container, sample_mp3):
    audio_bytes = sample_mp3.read_bytes()
    container.pipeline_deps.fetcher_factory = lambda: _fetcher({
        "https://cdn.example.com/ep2.mp3": httpx.Response(200, headers={"content-type": "audio/mpeg",
                                                                         "content-length": str(len(audio_bytes))},
                                                          content=audio_bytes)})
    r = client.post("/api/podcasts/process-url", headers=auth, json={
        "url": "https://cdn.example.com/ep2.mp3", "title": "Episode 2: Sleep", "source_type": "rss",
        "feed_title": "The Learning Lab"})
    assert r.status_code == 202, r.text
    pid = r.json()["id"]
    status = client.get(f"/api/podcasts/{pid}/status", headers=auth).json()
    assert status["stages"][1]["key"] == "downloading"

    assert client.post("/api/podcasts/process-url", headers=auth,
                       json={"url": "https://CDN.example.com/ep2.mp3"}).status_code == 409  # duplicate

    assert run_worker_once(container)
    body = client.get(f"/api/podcasts/{pid}", headers=auth).json()
    assert body["status"] == "completed", body
    assert body["title"] == "Episode 2: Sleep"  # feed titles are kept
    assert body["file_size"] == len(audio_bytes)
    assert client.get(f"/api/podcasts/{pid}/audio-url", headers=auth).status_code == 200


def test_process_url_rejects_html_download(client, auth, container):
    container.pipeline_deps.fetcher_factory = lambda: _fetcher({
        "https://example.com/page.mp3": httpx.Response(200, headers={"content-type": "text/html"}, content=b"<html>")})
    pid = client.post("/api/podcasts/process-url", headers=auth,
                      json={"url": "https://example.com/page.mp3"}).json()["id"]
    run_worker_once(container)
    body = client.get(f"/api/podcasts/{pid}", headers=auth).json()
    assert body["status"] == "failed" and "web page" in body["error_message"]


def test_process_url_rejects_private_address(client, auth, container):
    container.resolver = lambda host: ["127.0.0.1"]
    r = client.post("/api/podcasts/process-url", headers=auth, json={"url": "http://localhost.example/a.mp3"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "forbidden_address"
