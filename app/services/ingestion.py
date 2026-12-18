"""Safe fetching of public podcast sources: direct audio URLs, RSS feeds and Apple Podcasts links.

Security: only http(s); every hop (including redirects) must resolve to public IP addresses (SSRF guard);
response sizes are capped while streaming. Legal: only public, direct audio enclosures are processed;
streaming platforms with DRM or restrictive terms (YouTube, Spotify, ...) are rejected.
"""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import re
import socket
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse, urlunparse

import httpx
from defusedxml import ElementTree as SafeET

from app.core.errors import AppError
from app.services.audio import sniff_audio_format

logger = logging.getLogger(__name__)

MAX_REDIRECTS = 5
MAX_FEED_BYTES = 15 * 1024 * 1024
MAX_EPISODES = 100
USER_AGENT = "PodcastSummarizer/1.0 (+educational project; respects robots and public feeds)"

BLOCKED_PLATFORMS = {
    "youtube.com": "YouTube", "youtu.be": "YouTube", "music.youtube.com": "YouTube Music",
    "spotify.com": "Spotify", "open.spotify.com": "Spotify", "music.amazon.com": "Amazon Music",
    "audible.com": "Audible", "soundcloud.com": "SoundCloud", "deezer.com": "Deezer",
}
AUDIO_EXT_RE = re.compile(r"\.(mp3|m4a|aac|wav|ogg|oga|opus|flac|webm|mp4|mpga|mpeg)$", re.IGNORECASE)
ITUNES_NS = "{http://www.itunes.com/dtds/podcast-1.0.dtd}"
ATOM_NS = "{http://www.w3.org/2005/Atom}"


class SourceError(AppError):
    status_code = 422
    code = "invalid_source"


Resolver = Callable[[str], list[str]]


def default_resolver(host: str) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise SourceError(f"Could not resolve host '{host}'.") from exc
    return list({info[4][0] for info in infos})


def _platform_for(host: str) -> str | None:
    host = host.lower().removeprefix("www.")
    for domain, name in BLOCKED_PLATFORMS.items():
        if host == domain or host.endswith("." + domain):
            return name
    return None


def normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path or "/", "", parsed.query, ""))


def url_hash(url: str) -> str:
    return hashlib.sha256(normalize_url(url).encode()).hexdigest()


def validate_public_url(url: str, resolver: Resolver = default_resolver) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise SourceError("Only http:// and https:// links are supported.")
    if not parsed.hostname:
        raise SourceError("The link is missing a host name.")
    if parsed.username or parsed.password:
        raise SourceError("Links containing credentials are not allowed.")
    platform = _platform_for(parsed.hostname)
    if platform:
        raise SourceError(
            f"{platform} links can't be processed: the platform's terms or DRM don't allow downloading its audio. "
            "Use the podcast's public RSS feed or a direct audio file link instead.",
            code="unsupported_platform",
        )
    for addr in resolver(parsed.hostname):
        ip = ipaddress.ip_address(addr.split("%")[0])
        if not ip.is_global or ip.is_multicast:
            raise SourceError("Links to private or internal network addresses are not allowed.", code="forbidden_address")
    return url.strip()


@dataclass
class Episode:
    title: str
    audio_url: str
    published_at: str | None = None
    duration_seconds: float | None = None
    description: str | None = None
    image_url: str | None = None
    file_size: int | None = None
    mime_type: str | None = None


@dataclass
class FeedPreview:
    title: str
    feed_url: str
    author: str | None = None
    description: str | None = None
    image_url: str | None = None
    episodes: list[Episode] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SourceInspection:
    kind: str  # "audio" | "feed"
    url: str
    title: str | None = None
    file_size: int | None = None
    mime_type: str | None = None
    feed: FeedPreview | None = None


class SafeFetcher:
    def __init__(self, *, timeout: float = 30.0, resolver: Resolver = default_resolver,
                 transport: httpx.BaseTransport | None = None):
        self.resolver = resolver
        self.client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=15), follow_redirects=False, transport=transport,
            headers={"User-Agent": USER_AGENT, "Accept": "*/*"},
        )

    @contextmanager
    def stream(self, url: str, method: str = "GET") -> Iterator[httpx.Response]:
        current = url
        for _ in range(MAX_REDIRECTS + 1):
            validate_public_url(current, self.resolver)
            request = self.client.build_request(method, current)
            response = self.client.send(request, stream=True)
            if response.is_redirect:
                location = response.headers.get("location")
                response.close()
                if not location:
                    raise SourceError("The server returned a redirect without a location.")
                current = urljoin(current, location)
                continue
            try:
                if response.status_code >= 400:
                    raise SourceError(f"The server responded with HTTP {response.status_code} for this link.",
                                      code="source_unreachable")
                response.extensions["final_url"] = current
                yield response
            finally:
                response.close()
            return
        raise SourceError("Too many redirects.")

    def fetch_bytes(self, url: str, max_bytes: int) -> tuple[bytes, httpx.Response]:
        with self.stream(url) as response:
            buf = bytearray()
            for chunk in response.iter_bytes():
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise SourceError("The response is too large.", code="source_too_large")
            return bytes(buf), response

    def download_to(self, url: str, dest: Path, max_bytes: int,
                    on_progress: Callable[[int, int | None], None] | None = None) -> tuple[int, str, str | None]:
        """Stream an audio file to `dest`. Returns (size, sha256, content_type)."""
        digest = hashlib.sha256()
        size = 0
        with self.stream(url) as response:
            content_type = (response.headers.get("content-type") or "").split(";")[0].strip().lower() or None
            if content_type and content_type.startswith(("text/html", "application/json")):
                raise SourceError("This link points to a web page, not an audio file.", code="not_audio")
            total = int(response.headers.get("content-length") or 0) or None
            if total and total > max_bytes:
                raise SourceError(f"The audio file is larger than the {max_bytes // (1024 * 1024)} MB limit.",
                                  code="file_too_large")
            with open(dest, "wb") as fh:
                for chunk in response.iter_bytes(64 * 1024):
                    size += len(chunk)
                    if size > max_bytes:
                        raise SourceError(f"The audio file is larger than the {max_bytes // (1024 * 1024)} MB limit.",
                                          code="file_too_large")
                    digest.update(chunk)
                    fh.write(chunk)
                    if on_progress:
                        on_progress(size, total)
        with open(dest, "rb") as fh:
            if not sniff_audio_format(fh.read(16)):
                raise SourceError("The downloaded file is not a supported audio format.", code="not_audio")
        return size, digest.hexdigest(), content_type

    def close(self) -> None:
        self.client.close()


# --- RSS parsing ---------------------------------------------------------------------------

def _text(el, path: str) -> str | None:
    found = el.find(path)
    if found is None or found.text is None:
        return None
    return " ".join(found.text.split()) or None


def parse_itunes_duration(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip()
    try:
        if ":" in value:
            parts = [float(p) for p in value.split(":")]
            total = 0.0
            for p in parts:
                total = total * 60 + p
            return total
        return float(value)
    except ValueError:
        return None


def _iso_date(value: str | None) -> str | None:
    if not value:
        return None
    try:
        return parsedate_to_datetime(value).isoformat()
    except (TypeError, ValueError):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).isoformat()
        except ValueError:
            return None


def _strip_html(value: str | None, limit: int = 600) -> str | None:
    if not value:
        return None
    text = re.sub(r"<[^>]+>", " ", value)
    text = " ".join(text.split())
    return text[:limit] or None


def parse_feed(content: bytes, feed_url: str) -> FeedPreview:
    try:
        root = SafeET.fromstring(content)
    except Exception as exc:  # defusedxml raises several exception types
        raise SourceError("The link does not contain a valid RSS feed.", code="invalid_feed") from exc

    channel = root.find("channel")
    if channel is not None:  # RSS 2.0
        image_el = channel.find(f"{ITUNES_NS}image")
        image = image_el.get("href") if image_el is not None else _text(channel, "image/url")
        preview = FeedPreview(
            title=_text(channel, "title") or "Untitled feed",
            feed_url=feed_url,
            author=_text(channel, f"{ITUNES_NS}author"),
            description=_strip_html(_text(channel, "description")),
            image_url=image,
        )
        for item in channel.findall("item"):
            enclosure = item.find("enclosure")
            if enclosure is None or not enclosure.get("url"):
                continue
            mime = (enclosure.get("type") or "").lower()
            url = enclosure.get("url", "").strip()
            if mime and not mime.startswith(("audio/", "video/mp4")) and not AUDIO_EXT_RE.search(urlparse(url).path):
                continue
            item_image = item.find(f"{ITUNES_NS}image")
            length = enclosure.get("length")
            preview.episodes.append(Episode(
                title=_text(item, "title") or "Untitled episode",
                audio_url=url,
                published_at=_iso_date(_text(item, "pubDate")),
                duration_seconds=parse_itunes_duration(_text(item, f"{ITUNES_NS}duration")),
                description=_strip_html(_text(item, "description") or _text(item, f"{ITUNES_NS}summary")),
                image_url=item_image.get("href") if item_image is not None else image,
                file_size=int(length) if length and length.isdigit() and int(length) > 0 else None,
                mime_type=mime or None,
            ))
            if len(preview.episodes) >= MAX_EPISODES:
                break
        return preview

    if root.tag == f"{ATOM_NS}feed":  # Atom with enclosure links
        preview = FeedPreview(title=_text(root, f"{ATOM_NS}title") or "Untitled feed", feed_url=feed_url)
        for entry in root.findall(f"{ATOM_NS}entry"):
            for link in entry.findall(f"{ATOM_NS}link"):
                if link.get("rel") == "enclosure" and link.get("href"):
                    preview.episodes.append(Episode(
                        title=_text(entry, f"{ATOM_NS}title") or "Untitled episode",
                        audio_url=link.get("href", ""),
                        published_at=_iso_date(_text(entry, f"{ATOM_NS}updated")),
                        mime_type=link.get("type"),
                    ))
                    break
            if len(preview.episodes) >= MAX_EPISODES:
                break
        return preview

    raise SourceError("The link does not contain a valid RSS feed.", code="invalid_feed")


# --- Source inspection ---------------------------------------------------------------------

_APPLE_ID_RE = re.compile(r"/id(\d+)")


def resolve_apple_podcasts(url: str, fetcher: SafeFetcher) -> str:
    """Apple Podcasts page -> public RSS feed URL via Apple's public lookup API."""
    match = _APPLE_ID_RE.search(urlparse(url).path)
    if not match:
        raise SourceError("Could not find a podcast id in this Apple Podcasts link.")
    data, _ = fetcher.fetch_bytes(f"https://itunes.apple.com/lookup?id={match.group(1)}&entity=podcast", 2_000_000)
    import json

    try:
        results = json.loads(data).get("results") or []
    except ValueError as exc:
        raise SourceError("Apple Podcasts lookup failed.") from exc
    feed_url = next((r.get("feedUrl") for r in results if r.get("feedUrl")), None)
    if not feed_url:
        raise SourceError("This Apple Podcasts show does not publish a public RSS feed.", code="no_public_feed")
    return feed_url


def inspect_source(url: str, fetcher: SafeFetcher) -> SourceInspection:
    url = validate_public_url(url, fetcher.resolver)
    host = (urlparse(url).hostname or "").lower()
    if host == "podcasts.apple.com":
        url = resolve_apple_podcasts(url, fetcher)

    with fetcher.stream(url) as response:
        content_type = (response.headers.get("content-type") or "").split(";")[0].strip().lower()
        final_url = response.extensions.get("final_url", url)
        size = int(response.headers.get("content-length") or 0) or None
        path = urlparse(final_url).path
        is_audio_type = content_type.startswith("audio/") or content_type in ("video/mp4", "application/ogg")
        if is_audio_type or (AUDIO_EXT_RE.search(path) and not content_type.startswith(("text/", "application/xml",
                                                                                          "application/rss"))):
            name = Path(path).name or "audio"
            return SourceInspection(kind="audio", url=url, title=Path(name).stem or None, file_size=size,
                                    mime_type=content_type or None)
        # Otherwise treat it as a (possible) feed: read up to the cap.
        buf = bytearray()
        for chunk in response.iter_bytes():
            buf.extend(chunk)
            if len(buf) > MAX_FEED_BYTES:
                raise SourceError("The feed is too large to read.", code="source_too_large")
    head = bytes(buf[:512]).lstrip().lower()
    if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
        raise SourceError(
            "This link is a web page, not an RSS feed or audio file. Paste the podcast's RSS feed URL "
            "or a direct link to an audio file (.mp3, .m4a, ...).",
            code="not_audio",
        )
    feed = parse_feed(bytes(buf), url)
    if not feed.episodes:
        raise SourceError("The feed has no episodes with audio files.", code="empty_feed")
    return SourceInspection(kind="feed", url=url, title=feed.title, feed=feed)
