"""Resumable public-RSS audio importer for the NVIDIA earnings-call archive."""

from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from urllib.parse import urlparse
import xml.etree.ElementTree as ET

from sqlalchemy.orm import Session, sessionmaker

from earnings_signal.models import AgentRun, AudioFile, Company, DataSource, EarningsCall
from earnings_signal.models.ids import stable_id


PODCAST_ID = "b36592e77a525c0f109d1bc9"
FEED_URL = f"https://casti.fyi/rss/{PODCAST_ID}.xml"
PODCAST_PAGE = "https://podscan.fm/podcasts/nvidia-corp-earnings-call-podcast-nvda"
_TITLE = re.compile(r"^NVIDIA Corp \(\$NVDA\) Q([1-4]) (20\d{2}) Earnings Call$")
_GUID = re.compile(r"^[a-zA-Z0-9-]{1,64}$")


@dataclass(frozen=True)
class Episode:
    guid: str
    title: str
    fiscal_quarter: str
    call_id: str
    published_at: datetime
    media_url: str
    feed_length: int | None
    duplicate_quarter: bool = False
    date_anomaly: bool = False


def _validate_media(url: str, guid: str) -> None:
    parsed = urlparse(url)
    if (parsed.scheme != "https" or parsed.hostname != "casti.fyi" or
            parsed.path != f"/audio/{PODCAST_ID}/{guid}.mp3" or parsed.query or parsed.fragment):
        raise ValueError(f"untrusted media URL for episode {guid}")


def parse_safe_xml(feed: bytes, maximum_bytes: int = 2_000_000) -> ET.Element:
    if len(feed) > maximum_bytes or b"<!DOCTYPE" in feed.upper() or b"<!ENTITY" in feed.upper():
        raise ValueError("RSS feed is too large or contains XML entities")
    return ET.fromstring(feed)


def download_capped(fetcher, url: str, path: Path, maximum_bytes: int) -> tuple[bool, str]:
    existed = path.exists()
    if not existed:
        temporary = path.with_suffix(".part")
        fetcher.download(url, temporary, maximum_bytes)
        if temporary.stat().st_size > maximum_bytes:
            raise ValueError(f"episode exceeds download limit: {path.stem}")
        temporary.replace(path)
    if path.stat().st_size > maximum_bytes:
        raise ValueError(f"episode exceeds download limit: {path.stem}")
    with path.open("rb") as stream:
        digest = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
    return existed, digest


def discover_episodes(feed: bytes, before: datetime) -> list[Episode]:
    """Only exact NVIDIA call titles and the linked Castify media are admitted."""
    root = parse_safe_xml(feed)
    title = root.findtext("./channel/title", default="").strip()
    if title != "NVIDIA Corp Earnings Call Podcast ($NVDA)":
        raise ValueError("feed is not the expected NVIDIA podcast")
    if before.tzinfo is None:
        raise ValueError("cutoff must be timezone-aware")
    found = []
    for item in root.findall("./channel/item"):
        episode_title = (item.findtext("title") or "").strip()
        match = _TITLE.fullmatch(episode_title)
        if not match:
            continue
        guid = (item.findtext("guid") or "").strip()
        if not _GUID.fullmatch(guid):
            raise ValueError("invalid episode GUID")
        published = parsedate_to_datetime(item.findtext("pubDate"))
        if published.tzinfo is None:
            raise ValueError("RSS publication date has no timezone")
        if published.date() >= before.date():
            continue
        enclosure = item.find("enclosure")
        if enclosure is None or enclosure.get("type") != "audio/mpeg":
            raise ValueError(f"missing MP3 enclosure for {guid}")
        media_url = enclosure.get("url", "")
        _validate_media(media_url, guid)
        length = int(enclosure.get("length", "0"))
        if length < 0:
            raise ValueError("negative enclosure length")
        quarter = f"FY{match.group(2)}Q{match.group(1)}"
        call_id = f"nvda-fy{match.group(2)}q{match.group(1)}-{published:%Y%m%d}"
        fiscal_year, fiscal_q = int(match.group(2)), int(match.group(1))
        expected_month = {1: 5, 2: 8, 3: 11, 4: 2}[fiscal_q]
        expected_year = fiscal_year if fiscal_q == 4 else fiscal_year - 1
        expected_date = datetime(expected_year, expected_month, 20, tzinfo=timezone.utc).date()
        date_anomaly = abs((published.date() - expected_date).days) > 75
        found.append(Episode(guid, episode_title, quarter, call_id,
                             published.astimezone(timezone.utc), media_url,
                             length or None, date_anomaly=date_anomaly))
    # Keep alternate uploads but mark them so downstream feature extraction cannot count both.
    found.sort(key=lambda episode: episode.published_at, reverse=True)
    seen = set()
    output = []
    for episode in found:
        duplicate = episode.fiscal_quarter in seen
        output.append(Episode(**{**episode.__dict__, "duplicate_quarter": duplicate}))
        seen.add(episode.fiscal_quarter)
    return output


class CurlFetcher:
    """Use the public download URLs advertised by the RSS feed; no API key."""

    def download(self, url: str, path: Path, maximum_bytes: int) -> None:
        command = ["curl", "--fail", "--location", "--silent", "--show-error",
                   "--retry", "2", "--retry-delay", "2", "--connect-timeout", "15",
                   "--max-time", "900", "--proto", "=https", "--proto-redir", "=https",
                   "--max-filesize", str(maximum_bytes), "--output", str(path), url]
        if path.exists() and path.stat().st_size:
            command[1:1] = ["--continue-at", "-"]
        subprocess.run(command, check=True, timeout=930)


def fetch_feed(fetcher: CurlFetcher, path: Path) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    fetcher.download(FEED_URL, temporary, 2_000_000)
    feed = temporary.read_bytes()
    if len(feed) > 2_000_000:
        raise ValueError("RSS feed exceeds size limit")
    if path.exists():
        if path.read_bytes() == feed:
            temporary.unlink()
            return feed
        path = path.with_name(f"{path.stem}_{sha256(feed).hexdigest()[:12]}{path.suffix}")
    if path.exists() and path.read_bytes() == feed:
        temporary.unlink()
    else:
        temporary.replace(path)
    return feed


def import_episodes(
    sessions: sessionmaker[Session], episodes: list[Episode], raw_dir: Path,
    fetcher: CurlFetcher, maximum_file_bytes: int = 250_000_000,
) -> dict:
    """Download each MP3 atomically and register its source, hash, and call."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for episode in episodes:
        _validate_media(episode.media_url, episode.guid)
        path = raw_dir / f"{episode.guid}.mp3"
        existed, digest = download_capped(fetcher, episode.media_url, path, maximum_file_bytes)
        length_mismatch = episode.feed_length is not None and path.stat().st_size != episode.feed_length
        source_id = stable_id("podscan_source", episode.guid, digest)
        audio_id = stable_id("podscan_audio", episode.guid, digest)
        with sessions.begin() as db:
            company = db.get(Company, "nvda")
            if company is None:
                db.add(Company(id="nvda", ticker="NVDA", name="NVIDIA Corporation"))
            elif company.ticker != "NVDA":
                raise ValueError("NVDA company ID belongs to another ticker")
            call = db.get(EarningsCall, episode.call_id)
            if call is None:
                db.add(EarningsCall(id=episode.call_id, company_id="nvda",
                                    fiscal_quarter=episode.fiscal_quarter,
                                    call_date=episode.published_at, workflow_state="downloaded",
                                    data_quality_status="date_anomaly" if episode.date_anomaly else "publication_date_proxy"))
            elif episode.date_anomaly:
                call.data_quality_status = "date_anomaly"
            elif call.data_quality_status in {"unreviewed", "ok"}:
                call.data_quality_status = "publication_date_proxy"
            source = db.get(DataSource, source_id)
            quality_status = ("duplicate_candidate" if episode.duplicate_quarter else
                              "date_anomaly" if episode.date_anomaly else
                              "rss_length_mismatch" if length_mismatch else "downloaded_unprocessed")
            if source is None:
                db.add(DataSource(
                    id=source_id, call_id=episode.call_id,
                    provider_name="podscan_rss_castify_media",
                    source_url=episode.media_url, local_path=str(path),
                    file_type="audio/mpeg", collected_at=datetime.now(timezone.utc),
                    quality_status=quality_status,
                    content_hash=digest,
                    licensing_notes=("Public RSS media link discovered through Podscan; "
                                     "rights remain with publisher. Local research copy only. "
                                     "RSS publication time is not a verified call start time."),
                ))
                db.add(AudioFile(id=audio_id, call_id=episode.call_id, data_source_id=source_id,
                                 duration_seconds=None, sample_rate_hz=None, channels=None,
                                 quality_metrics={"status": "not_analyzed", "rss_guid": episode.guid,
                                                  "feed_length": episode.feed_length,
                                                  "rss_length_mismatch": length_mismatch,
                                                  "duplicate_quarter": episode.duplicate_quarter,
                                                  "date_anomaly": episode.date_anomaly,
                                                  "podcast_page": PODCAST_PAGE,
                                                  "rss_published_at": episode.published_at.isoformat()}))
            elif episode.date_anomaly:
                source.quality_status = "date_anomaly"
                existing_audio = db.get(AudioFile, audio_id)
                if existing_audio is not None:
                    existing_audio.quality_metrics = {**(existing_audio.quality_metrics or {}),
                                                      "date_anomaly": True}
        results.append({"call_id": episode.call_id, "guid": episode.guid,
                        "fiscal_quarter": episode.fiscal_quarter,
                        "status": "already_present" if existed else "downloaded",
                        "duplicate_quarter": episode.duplicate_quarter,
                        "date_anomaly": episode.date_anomaly,
                        "rss_length_mismatch": length_mismatch,
                        "bytes": path.stat().st_size, "sha256": digest,
                        "path": str(path), "source_url": episode.media_url})
    return {"downloaded": sum(row["status"] == "downloaded" for row in results),
            "already_present": sum(row["status"] == "already_present" for row in results),
            "episodes": results}


def run_import_agent(
    sessions: sessionmaker[Session], episode: Episode, raw_dir: Path,
    fetcher: CurlFetcher, max_retries: int = 3,
) -> dict:
    """Record every attempt and retry an episode without rewriting earlier runs."""
    if max_retries < 0:
        raise ValueError("max_retries must be nonnegative")
    with sessions.begin() as db:
        company = db.get(Company, "nvda")
        if company is None:
            db.add(Company(id="nvda", ticker="NVDA", name="NVIDIA Corporation"))
        elif company.ticker != "NVDA":
            raise ValueError("NVDA company ID belongs to another ticker")
        call = db.get(EarningsCall, episode.call_id)
        if call is None:
            db.add(EarningsCall(id=episode.call_id, company_id="nvda",
                                fiscal_quarter=episode.fiscal_quarter,
                                call_date=episode.published_at, workflow_state="discovered",
                                data_quality_status="date_anomaly" if episode.date_anomaly else "publication_date_proxy"))
        elif episode.date_anomaly:
            call.data_quality_status = "date_anomaly"
        elif call.data_quality_status in {"unreviewed", "ok"}:
            call.data_quality_status = "publication_date_proxy"
    for attempt in range(1, max_retries + 2):
        run_id = stable_id("agent_run", "podscan_rss_import_v1", episode.guid, str(attempt))
        with sessions() as db:
            prior = db.get(AgentRun, run_id)
            if prior and prior.status == "completed":
                path = raw_dir / f"{episode.guid}.mp3"
                if path.is_file():
                    return import_episodes(sessions, [episode], raw_dir, fetcher)["episodes"][0]
                continue
            if prior and prior.status == "failed":
                continue
        started = datetime.now(timezone.utc)
        try:
            record = import_episodes(sessions, [episode], raw_dir, fetcher)["episodes"][0]
        except Exception as exc:
            with sessions.begin() as db:
                if db.get(AgentRun, run_id) is None:
                    db.add(AgentRun(id=run_id, call_id=episode.call_id,
                                    agent_name="podscan_rss_import",
                                    model_version="public_rss_v1", code_version="0.1.0",
                                    started_at=started, ended_at=datetime.now(timezone.utc),
                                    status="failed", attempt=attempt,
                                    input_refs=[FEED_URL, episode.media_url], output_refs=[],
                                    confidence=0.0, error_message=str(exc)[:2000]))
            if attempt > max_retries:
                raise
            continue
        with sessions.begin() as db:
            if db.get(AgentRun, run_id) is None:
                db.add(AgentRun(id=run_id, call_id=episode.call_id,
                                agent_name="podscan_rss_import",
                                model_version="public_rss_v1", code_version="0.1.0",
                                started_at=started, ended_at=datetime.now(timezone.utc),
                                status="completed", attempt=attempt,
                                input_refs=[FEED_URL, episode.media_url],
                                output_refs=[stable_id("podscan_source", episode.guid, record["sha256"]),
                                             stable_id("podscan_audio", episode.guid, record["sha256"])],
                                confidence=0.7 if record["rss_length_mismatch"] or episode.date_anomaly else 0.9))
        return record
    raise RuntimeError("all import attempts failed")
