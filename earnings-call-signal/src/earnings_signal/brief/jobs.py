"""Run the whole "analyze a company" workflow in the background, with progress the page can show.

Steps, all with the repo's own agents and local models:

1. find   - Rahil's sourcing agent searches public podcast feeds (Apple Podcasts search), downloads
            the newest call replays and transcribes them with local Whisper;
2. label  - the Q&A labeling agent finds where the Q&A starts and who is talking;
3. judge  - every exchange is cut out and judged by Qwen (local, through Ollama), quotes checked;
4. measure- voice and word measures per answer, history, and the stock's move around each call.

One company runs at a time (Whisper and Qwen both use the whole machine). The status is kept in
``data/processed/brief_jobs/<TICKER>.json`` so a page reload still shows it.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[3]
JOBS_DIR = ROOT / "data/processed/brief_jobs"
WHISPER_MODEL = ROOT / "data/models/base.pt"
DEFAULT_CALLS = 4
STEPS = (
    ("find", "Find and download the call recordings, then transcribe them"),
    ("label", "Find the Q&A and who is talking"),
    ("judge", "Judge each answer with Qwen and check its quotes"),
    ("measure", "Measure voice and wording, compare with earlier calls"),
)
_LOCK = threading.Lock()
_RUNNING: dict[str, threading.Thread] = {}
_EPISODE = re.compile(r"episode (\d+)/(\d+)")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def requirements(judge_model: str | None = None) -> dict:
    """What this computer has for analyzing a new company."""
    from earnings_signal.providers.ollama import DEFAULT_MODEL, ollama_status

    whisper = importlib.util.find_spec("whisper") is not None
    ollama = ollama_status(judge_model or DEFAULT_MODEL)
    missing = []
    if not whisper:
        missing.append("Speech-to-text (Whisper) is not installed: pip install -e \".[transcription]\"")
    if not WHISPER_MODEL.is_file():
        missing.append("The Whisper model file is missing: python scripts/download_whisper_model.py")
    return {"whisper": whisper, "whisper_model": WHISPER_MODEL.is_file(), "ollama": ollama,
            "ready": not missing, "missing": missing}


def _path(ticker: str) -> Path:
    return JOBS_DIR / f"{ticker.upper()}.json"


def status(ticker: str) -> dict:
    path = _path(ticker)
    if not path.exists():
        return {"ticker": ticker.upper(), "state": "none"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"ticker": ticker.upper(), "state": "none"}
    if data.get("state") == "running" and ticker.upper() not in _RUNNING:
        data["state"], data["error"] = "failed", "The analysis stopped (the app was restarted). Start it again."
    return data


class Job:
    def __init__(self, ticker: str, company: str, max_calls: int):
        self.data = {"ticker": ticker, "company": company, "state": "running", "max_calls": max_calls,
                     "started_at": _now(), "finished_at": None, "error": None, "result": None,
                     "steps": [{"id": sid, "label": label, "state": "waiting", "detail": None} for sid, label in STEPS],
                     "log": []}
        self.log: deque[str] = deque(maxlen=40)
        self.save()

    def save(self) -> None:
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        self.data["log"] = list(self.log)
        _path(self.data["ticker"]).write_text(json.dumps(self.data, indent=1), encoding="utf-8")

    def step(self, sid: str, state: str, detail: str | None = None) -> None:
        for row in self.data["steps"]:
            if row["id"] == sid:
                row["state"] = state
                if detail is not None:
                    row["detail"] = detail
        self.save()

    def run_script(self, sid: str, args: list[str]) -> None:
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        process = subprocess.Popen([sys.executable, *args], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:  # type: ignore[union-attr]
            line = line.rstrip()
            if not line:
                continue
            self.log.append(line[:300])
            episode = _EPISODE.search(line)
            if episode:
                self.step(sid, "running", f"Call {episode.group(1)} of {episode.group(2)}: downloading and transcribing")
            elif "searching" in line:
                self.step(sid, "running", "Searching podcast directories for the company's call replays")
            else:
                self.save()
        if process.wait() != 0:
            raise RuntimeError(f"{Path(args[0]).name} stopped with an error: {self.log[-1] if self.log else 'no output'}")


def _company_name(ticker: str) -> str:
    from earnings_signal.brief import sec, snapshot

    listed = snapshot.company(ticker)
    if listed and listed.get("name"):
        return listed["name"]
    found = sec.lookup(ticker)
    return (found or {}).get("name") or ticker


def _work(job: Job, judge_model: str | None) -> None:
    from earnings_signal.brief.analyze import build_company, labeled_calls
    from earnings_signal.providers.ollama import DEFAULT_MODEL, OllamaChat, ollama_status

    ticker, company = job.data["ticker"], job.data["company"]
    try:
        job.step("find", "running", "Searching podcast directories for the company's call replays")
        job.run_script("find", ["scripts/source_earnings_calls.py", f"{ticker}:{company}",
                                "--max-calls", str(job.data["max_calls"]), "--transcribe-all"])
        job.step("find", "done", "Recordings downloaded and transcribed")
        job.step("label", "running", "Labeling operator, analyst and executive turns")
        job.run_script("label", ["scripts/label_qa_speakers.py", "--ticker", ticker, "--all-calls", "--skip-existing"])
        found = labeled_calls(ticker)
        if not found:
            raise RuntimeError("No call with a usable Q&A section was found for this company.")
        job.step("label", "done", f"{len(found)} calls with a Q&A section")
        model = judge_model or DEFAULT_MODEL
        llm = OllamaChat(model) if ollama_status(model).get("model_available") else None
        job.step("judge", "running", f"Judging answers with {'Qwen (' + model + ')' if llm else 'the keyword rules (Qwen is not running)'}")

        def progress(stage: str, info: dict) -> None:
            if stage == "scoring":
                job.step("judge", "running", f"{info['call_id']}: answer {info['done']} of {info['total']}")
            elif stage == "voice":
                job.step("judge", "done")
                job.step("measure", "running", f"{info['call_id']}: answer {info['done']} of {info['total']}")

        result = build_company(ticker, llm, progress=progress)
        job.step("judge", "done")
        job.step("measure", "done", f"{sum(result['voice_answers'].values())} answers measured from audio")
        job.data.update(state="done", result=result, finished_at=_now())
        job.save()
    except Exception as error:  # noqa: BLE001 - shown on the page
        for row in job.data["steps"]:
            if row["state"] == "running":
                row["state"] = "failed"
        job.data.update(state="failed", error=str(error)[:600], finished_at=_now())
        job.save()
    finally:
        with _LOCK:
            _RUNNING.pop(ticker, None)


def start(ticker: str, max_calls: int = DEFAULT_CALLS, judge_model: str | None = None) -> dict:
    """Start analyzing ``ticker`` unless it (or another company) is already running."""
    ticker = ticker.upper()
    needs = requirements(judge_model)
    if not needs["ready"]:
        return {"ticker": ticker, "state": "blocked", "error": " ".join(needs["missing"]), "requirements": needs}
    with _LOCK:
        if ticker in _RUNNING:
            return status(ticker)
        if _RUNNING:
            busy = next(iter(_RUNNING))
            return {"ticker": ticker, "state": "busy", "error": f"Already analyzing {busy}. One company at a time."}
        job = Job(ticker, _company_name(ticker), max(2, min(int(max_calls), 8)))
        thread = threading.Thread(target=_work, args=(job, judge_model), daemon=True, name=f"analyze-{ticker}")
        _RUNNING[ticker] = thread
    thread.start()
    return job.data
