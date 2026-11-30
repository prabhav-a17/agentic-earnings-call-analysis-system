"""Local transcript parsing and append-only import for Phase 2."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from io import BytesIO

from pypdf import PdfReader

from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker, Session

from earnings_signal.models import (
    AnalystQuestion, Company, DataSource, EarningsCall, ManagementAnswer,
    Speaker, Transcript, TranscriptSegment,
)
from earnings_signal.models.ids import stable_id
from earnings_signal.providers import LocalFileTranscriptProvider, TranscriptProvider
from earnings_signal.schemas import (
    CallSchema, CompanySchema, FixtureFile, ImportSummary, ParsedTranscript,
    QuestionAnswerLink, TranscriptSegmentSchema,
)


_SPEAKER = re.compile(r"^([^:\n]{2,100}?):\s*(.+)$")
_ROLE = re.compile(r"^(.*?)\s*\((CEO|CFO|COO|CTO|Analyst|Operator|Investor Relations)\)$", re.I)
_CUE = re.compile(r"^((?:\d{1,2}:)?\d{2}:\d{2}(?:[.,]\d{1,3})?)\s*-->\s*((?:\d{1,2}:)?\d{2}:\d{2}(?:[.,]\d{1,3})?)$")
_INLINE_TIME = re.compile(r"^\[((?:\d{1,2}:)?\d{2}:\d{2}(?:[.,]\d{1,3})?)\]\s*(.+)$")
_QA = re.compile(r"\b(?:q\s*&\s*a|questions?\s+and\s+answers?)\b", re.I)
_PREPARED = re.compile(r"^prepared\s+remarks$", re.I)
_PDF_BIO = re.compile(r"^(?:(Q|A) - )?(.+?) \{BIO \d+ <GO>\}$")


def _normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())


def _seconds(value: str) -> float:
    pieces = value.replace(",", ".").split(":")
    if len(pieces) not in (2, 3):
        raise ValueError(f"invalid timestamp: {value}")
    total = 0.0
    for part in pieces:
        total = total * 60 + float(part)
    return total


def _speaker(label: str | None, known_roles: dict[str, str], explicit_role: str | None = None) -> tuple[str | None, str]:
    if not label:
        return None, "unknown"
    label = _normalize(label)
    match = _ROLE.match(label)
    role_hint = match.group(2).lower() if match else None
    name = _normalize(match.group(1)) if match else label
    if explicit_role in {"management", "analyst", "operator", "unknown"}:
        role = explicit_role
    elif role_hint == "analyst" or re.search(r"\banalyst\b", name, re.I):
        role = "analyst"
    elif role_hint == "operator" or name.casefold() == "operator":
        role = "operator"
    elif role_hint in {"ceo", "cfo", "coo", "cto", "investor relations"}:
        role = "management"
    else:
        role = known_roles.get(name.casefold(), "unknown")
    if role != "unknown":
        known_roles[name.casefold()] = role
    return name, role


def _classify(role: str, in_qa: bool, text: str) -> str:
    if role == "operator":
        return "operator"
    if not in_qa:
        return "prepared_remarks" if role == "management" else "unknown"
    if role == "analyst":
        return "analyst_question"
    if role == "management":
        return "management_answer"
    return "unknown"


def _line_records(raw: str, format: str) -> list[dict]:
    records: list[dict] = []
    if format in {"text/vtt", "application/x-subrip"}:
        blocks = re.split(r"\n\s*\n", raw.replace("\r\n", "\n").strip())
        for block in blocks:
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            cue = next(((_CUE.match(line), i) for i, line in enumerate(lines) if _CUE.match(line)), None)
            if cue is None:
                continue
            match, index = cue
            body = _normalize(" ".join(lines[index + 1:]))
            if body:
                records.append({"text": body, "start_time": _seconds(match.group(1)), "end_time": _seconds(match.group(2))})
        return records
    for line in raw.replace("\r\n", "\n").splitlines():
        line = line.strip()
        if not line:
            continue
        timed = _INLINE_TIME.match(line)
        records.append({"text": timed.group(2) if timed else line, "start_time": _seconds(timed.group(1)) if timed else None})
    return records


def _pdf_records(raw: str) -> list[dict]:
    """Parse the supplied Bloomberg-style PDF text; ignore page furniture."""
    records: list[dict] = []
    started = False
    in_qa = False
    current: dict | None = None
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("This transcript may not be 100 percent accurate"):
            break
        if line == "Presentation":
            started = True
            continue
        if not started:
            continue
        if line == "Questions And Answers":
            if current and current["text"]:
                records.append(current)
            current = None
            in_qa = True
            continue
        if (line == "Bloomberg" or line.startswith(("FINAL TRANSCRIPT ", "NVIDIA Corp (", "© COPYRIGHT ", "Printed on "))
                or re.fullmatch(r"Page \d+ of \d+", line)):
            continue
        match = _PDF_BIO.match(line)
        if match or line == "Operator":
            if current and current["text"]:
                records.append(current)
            if match:
                marker, name = match.groups()
                role = "analyst" if marker == "Q" else ("unknown" if in_qa and marker is None else "management")
                kind = "analyst_question" if marker == "Q" else ("management_answer" if marker == "A" else ("unknown" if in_qa else "prepared_remarks"))
            else:
                name, role, kind = "Operator", "operator", "operator"
            current = {"speaker_name": name, "speaker_role": role, "segment_type": kind,
                       "text": "", "source": "pdf_text_extraction"}
            continue
        if current is not None:
            current["text"] += (" " if current["text"] else "") + line
    if current and current["text"]:
        records.append(current)
    return records


def _factset_pdf_records(raw: str) -> list[dict]:
    """Parse NVIDIA-hosted FactSet PDFs without treating page furniture as speech."""
    # Some FactSet PDFs extract with doubled spaces ("MANAGEMENT DISCUSSION  SECTION").
    lines = [re.sub(r"\s+", " ", line).strip() for line in raw.splitlines() if line.strip()]
    participants: dict[str, str] = {}
    section = None
    for index, line in enumerate(lines):
        if line == "CORPORATE PARTICIPANTS":
            section = "management"
            continue
        if line == "OTHER PARTICIPANTS":
            section = "analyst"
            continue
        if line == "MANAGEMENT DISCUSSION SECTION":
            break
        next_line = lines[index + 1] if index + 1 < len(lines) else ""
        if (section == "management" and len(line) < 100 and "," not in line and "," in next_line
                and not next_line.startswith("Analyst,")):
            participants[line] = "management"
        elif section == "analyst" and next_line.startswith("Analyst,") and len(line) < 100:
            participants[line] = "analyst"
    aliases = {"Colette M. Kress": "Colette Kress", "Jen Hsun Huang": "Jensen Huang"}
    records: list[dict] = []
    started = False
    in_qa = False
    current = None
    skip_role = False

    def finish() -> None:
        nonlocal current
        if current and current["text"]:
            records.append(current)
        current = None

    for line in lines:
        if line == "MANAGEMENT DISCUSSION SECTION":
            started = True
            continue
        if not started:
            continue
        if line == "QUESTION AND ANSWER SECTION":
            finish()
            in_qa = True
            continue
        if line == "Disclaimer":
            finish()
            break
        if skip_role:
            skip_role = False
            continue
        if (line.startswith(("1-877-FACTSET", "Copyright ©", "NVIDIA Corp. (NVDA)",
                             "Corrected Transcript", "Total Pages:")) or
                re.fullmatch(r"Q[1-4] 20\d{2} Earnings Call", line) or
                re.fullmatch(r"\d{1,2}-[A-Za-z]{3}-20\d{2}", line) or
                re.fullmatch(r"\d+", line) or
                re.fullmatch(r"[A-Z][A-Za-z0-9.,&' -]{1,80} \([A-Z.]{1,6}\)", line) or
                (len(line) > 20 and set(line) == {"."})):
            continue
        if line.startswith("Operator:"):
            finish()
            current = {"speaker_name": "Operator", "speaker_role": "operator",
                       "segment_type": "operator", "text": line.split(":", 1)[1].strip(),
                       "source": "factset_pdf_text_extraction"}
            continue
        if line in participants:
            finish()
            role = participants[line]
            current = {"speaker_name": aliases.get(line, line), "speaker_role": role,
                       "segment_type": _classify(role, in_qa, ""), "text": "",
                       "source": "factset_pdf_text_extraction"}
            skip_role = True
            continue
        if current is not None:
            current["text"] += (" " if current["text"] else "") + line
    finish()
    return records


def parse_transcript(raw: str, file_type: str, call_id: str) -> ParsedTranscript:
    """Parse supported local formats; preserve raw text and uncertain turns."""
    file_type = file_type.lower().split(";", 1)[0]
    if file_type in {"application/json", "text/json"}:
        payload = json.loads(raw)
        if isinstance(payload, dict):
            if payload.get("call_id") not in (None, call_id):
                raise ValueError("transcript call_id does not match import call")
            records = payload.get("segments", [])
        elif isinstance(payload, list):
            records = payload
        else:
            raise ValueError("JSON transcript must be a list or object")
    elif file_type == "application/pdf":
        records = (_factset_pdf_records(raw) if "CORPORATE PARTICIPANTS" in raw and
                   re.search(r"MANAGEMENT\s+DISCUSSION\s+SECTION", raw) else _pdf_records(raw))
    elif file_type in {"text/plain", "text/vtt", "application/x-subrip"}:
        records = _line_records(raw, file_type)
    else:
        raise ValueError(f"unsupported transcript type: {file_type}")
    segments: list[TranscriptSegmentSchema] = []
    known_roles: dict[str, str] = {}
    in_qa = False
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("transcript turn must be an object")
        text = _normalize(str(record.get("text", "")))
        if not text:
            continue
        if _PREPARED.fullmatch(text):
            in_qa = False
            continue
        if _QA.fullmatch(text):
            in_qa = True
            continue
        speaker_name = record.get("speaker_name")
        if speaker_name is None:
            match = _SPEAKER.match(text)
            if match:
                speaker_name, text = match.group(1), _normalize(match.group(2))
        name, role = _speaker(speaker_name, known_roles, record.get("speaker_role"))
        explicit_type = record.get("segment_type")
        if explicit_type in {"analyst_question", "management_answer"}:
            in_qa = True
        segment_type = explicit_type or _classify(role, in_qa, text)
        segment = TranscriptSegmentSchema(
            id=stable_id("segment", call_id, str(len(segments)), text),
            call_id=call_id, speaker_id=stable_id("speaker", call_id, name.casefold()) if name else None,
            speaker_name=name, speaker_role=role, segment_type=segment_type,
            start_time=record.get("start_time"), end_time=record.get("end_time"),
            text=text, source=record.get("source", "local_file"), confidence=record.get("confidence"),
        )
        segments.append(segment)
        if role == "operator" and _QA.search(text):
            in_qa = True
    if not segments:
        raise ValueError("transcript contains no parseable speaker turns")
    links: list[QuestionAnswerLink] = []
    active_question: str | None = None
    for segment in segments:
        if segment.segment_type == "analyst_question":
            active_question = segment.id
        elif segment.segment_type == "operator" and "no further questions" in segment.text.casefold():
            active_question = None
        elif segment.segment_type == "management_answer" and active_question:
            links.append(QuestionAnswerLink(question_segment_id=active_question, answer_segment_id=segment.id))
    return ParsedTranscript(call_id=call_id, original_text=raw, format=file_type, segments=segments, question_answer_links=links)


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252")


def import_local_transcript(
    Session: sessionmaker[Session], company: CompanySchema, call: CallSchema,
    source: FixtureFile, path: str | Path, provider: TranscriptProvider | None = None,
) -> ImportSummary:
    """Verify source hash and import atomically. Existing imports are left unchanged."""
    if call.company_id != company.id:
        raise ValueError("call company_id does not match company")
    raw_bytes = (provider or LocalFileTranscriptProvider()).load(path)
    digest = "sha256:" + hashlib.sha256(raw_bytes).hexdigest()
    if digest != source.content_hash:
        raise ValueError("transcript hash differs from source manifest")
    if source.file_type.lower() == "application/pdf":
        reader = PdfReader(BytesIO(raw_bytes))
        extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
        if not extracted.strip():
            raise ValueError("PDF contains no extractable text")
        parsed = parse_transcript(extracted, source.file_type, call.id)
    else:
        parsed = parse_transcript(_decode(raw_bytes), source.file_type, call.id)
    source_id = stable_id("source", call.id, digest)
    transcript_id = stable_id("transcript", call.id, digest)
    with Session.begin() as db:
        prior = db.scalar(select(Transcript).where(Transcript.call_id == call.id, Transcript.format != "whisper_json"))
        if prior is not None:
            prior_source = db.get(DataSource, prior.data_source_id)
            if prior_source.content_hash != digest:
                raise ValueError("call already has a different transcript; no overwrite performed")
            return _summary(db, call.id, prior.id)
        existing_company = db.get(Company, company.id)
        if existing_company is None:
            db.add(Company(id=company.id, ticker=company.ticker, name=company.name))
        elif existing_company.ticker != company.ticker:
            raise ValueError("company ID already exists with a different ticker")
        if db.get(EarningsCall, call.id) is None:
            db.add(EarningsCall(id=call.id, company_id=company.id, fiscal_quarter=call.fiscal_quarter, call_date=call.call_date, workflow_state="discovered", data_quality_status="unreviewed"))
        db.add(DataSource(id=source_id, call_id=call.id, provider_name=source.provider_name,
                          source_url=source.source_url, local_path=str(path), file_type=source.file_type,
                          collected_at=source.collected_at, quality_status=source.quality_status,
                          content_hash=digest, licensing_notes=source.licensing_notes))
        db.add(Transcript(id=transcript_id, call_id=call.id, data_source_id=source_id,
                          original_text=parsed.original_text, format=parsed.format))
        speaker_ids: set[str] = set()
        for index, segment in enumerate(parsed.segments):
            if segment.speaker_id and segment.speaker_id not in speaker_ids:
                db.add(Speaker(id=segment.speaker_id, call_id=call.id, name=segment.speaker_name,
                               role=segment.speaker_role or "unknown", identity_confidence=None))
                speaker_ids.add(segment.speaker_id)
            db.add(TranscriptSegment(id=segment.id, call_id=call.id, transcript_id=transcript_id,
                                     speaker_id=segment.speaker_id, speaker_name=segment.speaker_name,
                                     speaker_role=segment.speaker_role, segment_type=segment.segment_type,
                                     start_time=segment.start_time, end_time=segment.end_time,
                                     text=segment.text, source=segment.source, confidence=segment.confidence,
                                     sequence_number=index))
        questions: dict[str, str] = {}
        for segment in parsed.segments:
            if segment.segment_type == "analyst_question":
                question_id = stable_id("question", segment.id)
                db.add(AnalystQuestion(id=question_id, call_id=call.id, segment_id=segment.id,
                                       speaker_id=segment.speaker_id))
                questions[segment.id] = question_id
        answers = {link.answer_segment_id: questions[link.question_segment_id] for link in parsed.question_answer_links}
        for segment in parsed.segments:
            if segment.segment_type == "management_answer":
                db.add(ManagementAnswer(id=stable_id("answer", segment.id), call_id=call.id,
                                        segment_id=segment.id, question_id=answers.get(segment.id),
                                        speaker_id=segment.speaker_id))
        call_row = db.get(EarningsCall, call.id)
        call_row.workflow_state = "segmented"
        if source.quality_status.startswith("synthetic"):
            call_row.data_quality_status = "synthetic"
        elif call_row.data_quality_status == "synthetic":
            # Replacing a synthetic fixture with a real source clears the fixture flag,
            # while transcript import must preserve independently recorded date quality.
            call_row.data_quality_status = "unreviewed"
        db.flush()
        return _summary(db, call.id, transcript_id)


def _summary(db: Session, call_id: str, transcript_id: str) -> ImportSummary:
    def count(model):
        return db.scalar(select(func.count()).select_from(model).where(model.call_id == call_id)) or 0
    return ImportSummary(call_id=call_id, transcript_id=transcript_id,
                         segment_count=count(TranscriptSegment), question_count=count(AnalystQuestion),
                         answer_count=count(ManagementAnswer), speaker_count=count(Speaker))
