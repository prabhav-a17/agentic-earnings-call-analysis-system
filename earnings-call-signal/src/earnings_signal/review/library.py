"""Load transcripts, score them (resumably), and write CallReview JSON files."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Callable

from pypdf import PdfReader

from earnings_signal.ingestion.transcripts import parse_transcript
from earnings_signal.review import PROMPT_VERSION
from earnings_signal.review.deviation import CallStats, call_stats
from earnings_signal.review.evasiveness import ExchangeScorer
from earnings_signal.review.market import load_market_context, market_for
from earnings_signal.review.pairing import RawExchange, extract_participants, pair_exchanges
from earnings_signal.review.report import build_review
from earnings_signal.review.schema import CallReview, Exchange


ROOT = Path(__file__).resolve().parents[3]
REVIEW_DIR = ROOT / "data/outputs/review"
MARKET_CSV = ROOT / "data/processed/call_market_context.csv"
Progress = Callable[[str, dict], None]


def load_manifest(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    calls = []
    for call in data["calls"]:
        merged = {"company": data.get("company", ""), "ticker": data.get("ticker", ""), **call}
        calls.append(merged)
    return sorted(calls, key=lambda call: call["call_date"])


def read_transcript_text(path: str | Path) -> tuple[str, str]:
    """Return (text, MIME type) for a PDF, TXT, VTT/SRT or JSON transcript."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        if not text.strip():
            raise ValueError(f"{path.name}: the PDF has no extractable text (is it a scanned image?)")
        return text, "application/pdf"
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    mime = {".json": "application/json", ".vtt": "text/vtt", ".srt": "application/x-subrip"}.get(suffix, "text/plain")
    return text, mime


@dataclass
class PairedCall:
    meta: dict
    raws: list[RawExchange]
    participants: dict[str, dict]
    transcript_format: str
    segments: int


def pair_call_text(meta: dict, text: str, mime: str) -> PairedCall:
    parsed = parse_transcript(text, mime, meta["call_id"])
    participants = extract_participants(text) if mime == "application/pdf" else {}
    raws = pair_exchanges(parsed, participants)
    if mime == "application/pdf" and "CORPORATE PARTICIPANTS" in text:
        fmt = "factset_pdf"
    elif mime == "application/pdf" and "Company Participants" in text:
        fmt = "bloomberg_pdf"
    else:
        fmt = mime
    return PairedCall(meta=meta, raws=raws, participants=participants, transcript_format=fmt,
                      segments=len(parsed.segments))


def pair_call(meta: dict, root: Path = ROOT) -> PairedCall:
    text, mime = read_transcript_text(root / meta["path"])
    return pair_call_text(meta, text, mime)


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)


@dataclass
class ScoreCache:
    """One JSONL file per call and scorer, appended after every exchange."""
    path: Path
    entries: dict[str, Exchange] = field(default_factory=dict)

    @classmethod
    def open(cls, out_dir: Path, call_id: str, model_version: str | None) -> "ScoreCache":
        name = f"{call_id}__{_slug(model_version or 'rules')}__{PROMPT_VERSION}.jsonl"
        path = out_dir / "cache" / name
        cache = cls(path)
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    exchange = Exchange.model_validate_json(line)
                    cache.entries[exchange.exchange_id] = exchange
        return cache

    def add(self, exchange: Exchange) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(exchange.model_dump_json() + "\n")
        self.entries[exchange.exchange_id] = exchange


def score_paired(paired: PairedCall, scorer: ExchangeScorer, out_dir: Path = REVIEW_DIR,
                 progress: Progress | None = None, use_cache: bool = True,
                 cache_only: bool = False) -> list[Exchange]:
    """Score every exchange. With ``cache_only``, reuse the model's cached results and fill any
    gap with the rules instead of calling the model (used for calls not selected this run)."""
    model_version = getattr(scorer.llm, "model_version", None) if scorer.llm else None
    cache = ScoreCache.open(out_dir, paired.meta["call_id"], model_version) if use_cache else None
    rules_only = ExchangeScorer(None, scorer.company, scorer.ticker)
    scored: list[Exchange] = []
    total = len(paired.raws)
    for index, raw in enumerate(paired.raws, start=1):
        cached = cache.entries.get(raw.exchange_id) if cache else None
        # A cached rules fallback caused by a model failure is retried when a model is available.
        if cached is not None and (scorer.llm is None or cached.scorer.method == "llm" or cache_only):
            exchange = cached
        elif cache_only:
            exchange = rules_only.score(raw, paired.meta["call_id"], paired.meta["fiscal_quarter"])
        else:
            exchange = scorer.score(raw, paired.meta["call_id"], paired.meta["fiscal_quarter"])
            if cache is not None:
                cache.add(exchange)
        scored.append(exchange)
        if progress:
            progress("scoring", {"call_id": paired.meta["call_id"], "done": index, "total": total,
                                 "method": exchange.scorer.method})
    return scored


@dataclass
class ScoredCall:
    meta: dict
    exchanges: list[Exchange]
    participants: dict[str, dict]
    transcript_format: str

    @property
    def stats(self) -> CallStats:
        return call_stats(self.meta["call_id"], self.meta["fiscal_quarter"], self.meta["call_date"], self.exchanges)


def known_people(calls: list["ScoredCall"]) -> dict[str, dict]:
    """Titles and firms seen for each person on any call, for transcripts whose header lacks them."""
    known: dict[str, dict] = {}
    for call in sorted(calls, key=lambda c: c.meta["call_date"]):
        for name, info in call.participants.items():
            entry = known.setdefault(name, {})
            for key in ("role", "title", "firm"):
                if info.get(key):
                    entry[key] = info[key]
    return known


def backfill_people(call: "ScoredCall", known: dict[str, dict]) -> "ScoredCall":
    """Fill a missing analyst firm or executive title from the same person on other calls."""
    if not known:
        return call
    exchanges = []
    for exchange in call.exchanges:
        update = {}
        if not exchange.firm and exchange.analyst and known.get(exchange.analyst, {}).get("firm"):
            update["firm"] = known[exchange.analyst]["firm"]
        turns = [turn if turn.title or not known.get(turn.speaker, {}).get("title")
                 else turn.model_copy(update={"title": known[turn.speaker]["title"]}) for turn in exchange.answer_turns]
        if turns != exchange.answer_turns:
            update["answer_turns"] = turns
        exchanges.append(exchange.model_copy(update=update) if update else exchange)
    participants = dict(call.participants)
    for exchange in exchanges:
        for turn in exchange.answer_turns:
            if turn.speaker not in participants and turn.title:
                participants[turn.speaker] = {"role": "management", "title": turn.title, "firm": None}
    return ScoredCall(call.meta, exchanges, participants, call.transcript_format)


def assemble(calls: list[ScoredCall], market_csv: Path | None = MARKET_CSV, origin: str = "library",
             history_calls: list[ScoredCall] | None = None, root: Path = ROOT) -> dict[str, CallReview]:
    """Build reports. History and the pressure grid only ever use calls dated on or before each
    report's call (earlier calls only, for the history baseline)."""
    market = load_market_context(market_csv)
    known = known_people(list(history_calls or []) + list(calls))
    calls = [backfill_people(call, known) for call in calls]
    pool = {call.meta["call_id"]: call for call in (history_calls or [])}
    pool.update({call.meta["call_id"]: call for call in calls})
    stats = {call_id: call.stats for call_id, call in pool.items()}
    reports = {}
    for call in calls:
        date = call.meta["call_date"]
        history = [stats[cid] for cid, other in pool.items() if other.meta["call_date"] < date]
        visible = [(other.meta, other.exchanges) for other in pool.values() if other.meta["call_date"] <= date]
        reports[call.meta["call_id"]] = build_review(
            call.meta, call.exchanges, call.participants, history, visible,
            market_for(call.meta["call_id"], market), call.transcript_format, origin=origin, root=root,
            stats=stats[call.meta["call_id"]])
    return reports


def load_scored_from_reports(out_dir: Path = REVIEW_DIR, include_uploads: bool = False) -> list[ScoredCall]:
    """Rebuild ScoredCall objects from saved reports (used for history on uploads and for refreshes).

    Library reports only by default; ``include_uploads`` adds earlier uploads, so a second call
    uploaded for a company is compared with the first."""
    calls = []
    folders = [(out_dir, "library")] + ([(out_dir / "uploads", "upload")] if include_uploads else [])
    paths = [(path, origin) for folder, origin in folders if folder.exists() for path in sorted(folder.glob("*.json"))]
    for path, origin in paths:
        if path.name == "index.json":
            continue
        try:
            review = CallReview.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - skip files that are not reports
            continue
        if review.origin != origin:
            continue
        meta = {"call_id": review.call_id, "company": review.company, "ticker": review.ticker,
                "fiscal_quarter": review.fiscal_quarter, "period_label": review.period_label,
                "call_date": review.call_date, "source_url": review.source_url}
        participants = {e.name: {"role": "management", "title": e.title} for e in review.executives}
        calls.append(ScoredCall(meta, review.exchanges, participants,
                                review.provenance.transcript_format or ""))
    return calls


def write_reports(reports: dict[str, CallReview], out_dir: Path = REVIEW_DIR, subdir: str | None = None) -> list[Path]:
    target = out_dir / subdir if subdir else out_dir
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    for call_id, review in reports.items():
        path = target / f"{call_id}.json"
        path.write_text(review.model_dump_json(indent=1), encoding="utf-8")
        paths.append(path)
    write_index(out_dir)
    return paths


def write_index(out_dir: Path = REVIEW_DIR) -> dict:
    entries = []
    for folder, origin in ((out_dir, "library"), (out_dir / "uploads", "upload"), (out_dir / "sourced", "sourced")):
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.json")):
            if path.name == "index.json":
                continue
            try:
                review = CallReview.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            entries.append({"call_id": review.call_id, "company": review.company, "ticker": review.ticker,
                            "fiscal_quarter": review.fiscal_quarter, "period_label": review.period_label,
                            "call_date": review.call_date, "origin": origin,
                            "questions": review.summary.questions, "answered": review.summary.answered,
                            "partial": review.summary.partial, "deflected": review.summary.deflected,
                            "methods": review.provenance.scorer_methods, "model": review.provenance.model,
                            "generated_at": review.provenance.generated_at})
    entries.sort(key=lambda entry: (entry["company"], entry["call_date"]), reverse=True)
    index = {"calls": entries}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    return index
