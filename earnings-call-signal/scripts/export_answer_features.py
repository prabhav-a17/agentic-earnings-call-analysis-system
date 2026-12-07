"""Export per-call voice and language features of executive Q&A answers to a CSV keyed by call_id.

Also writes, per call, every question/answer exchange with topic-shift and certainty evidence as JSON
(data/processed/answer_features/<call_id>_exchanges_<unit>.json) and a readable report
(data/outputs/<call_id>_answer_insights_<unit>.md).

Reads every data/processed/*_qa_labels_v1.json from label_qa_speakers.py. --unit company pools all executive
answer speech in a call (works when episodes list no participants); --unit executive keeps named executives only.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.features.answer_features import call_exchanges, call_features
from earnings_signal.models import AudioFile, EarningsCall


def clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def insights_markdown(call_id: str, exchanges: list[dict]) -> str:
    lines = [f"# Answer insights: {call_id}", "",
             "Rule-based description of wording, not a deception or evasion score. Speaker labels and the "
             "question/answer split come from rules-only Q&A labeling and are unverified.", ""]
    for number, row in enumerate(exchanges, start=1):
        shift, certainty = row["topic_shift"], row["certainty"]
        lines += [f"## {number}. {clock(row['start_time'])}–{clock(row['end_time'])} · {row['executive']}", "",
                  f"**Question:** {row['question'][-400:]}", ""]
        if shift:
            lines.append(f"**Topic:** asked about {', '.join(shift['asked_topics']) or 'no listed topic'}; "
                         f"{shift['on_topic_share']:.0%} of the answer's words are in sentences on those topics"
                         + (f"; it also covers {', '.join(shift['adjacent_topics'])}" if shift["adjacent_topics"]
                            else "") + ".")
            lines += [f"- On topic: \"{text}\"" for text in shift["on_topic_examples"]]
            lines += [f"- Off topic: \"{text}\"" for text in shift["off_topic_examples"]]
        counts = certainty["counts"]
        lines += ["", f"**Certainty framing** ({certainty['sentences']} sentences): {counts['conditional']} conditional, "
                  f"{counts['hedged']} hedged, {counts['committed']} committed, {counts['mixed']} mixed, "
                  f"{counts['plain']} plain."]
        for name in ("conditional", "hedged", "committed"):
            lines += [f"- {name.capitalize()} ({', '.join(item['phrases'])}): \"{item['sentence']}\""
                      for item in certainty["examples"][name][:2]]
        lines.append("")
    return "\n".join(lines)


def export(sessions, processed: Path, pool: bool) -> list[dict]:
    unit = "company" if pool else "executive"
    rows = []
    for path in sorted(processed.glob("*_qa_labels_v1.json")):
        labels = json.loads(path.read_text(encoding="utf-8"))
        audio = Path(labels.get("audio_path") or "")
        with sessions() as db:
            call = db.get(EarningsCall, labels.get("call_id"))
            stored = db.query(AudioFile).filter(AudioFile.call_id == labels.get("call_id")).first()
            metrics = (stored.quality_metrics or {}) if stored else {}
        if call is None or not audio.is_file():
            print(f"skip {labels.get('call_id')}: {'call not in database' if call is None else 'audio missing'}")
            continue
        controls = {"call_minutes": round(float(metrics.get("duration_seconds") or 0) / 60, 2),
                    "silence_fraction": metrics.get("silence_fraction"),
                    "audio_warnings": len(metrics.get("warnings") or []),
                    "labeled_by": labels.get("decided_by"),
                    "qa_start_method": (labels.get("qa_start") or {}).get("method")}
        found = call_features(labels, str(audio), call.call_date.date().isoformat(), controls, pool)
        exchanges = call_exchanges(labels, pool)
        folder = ROOT / "data/processed/answer_features"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{labels['call_id']}_exchanges_{unit}.json").write_text(json.dumps(exchanges, indent=2), encoding="utf-8")
        (ROOT / "data/outputs").mkdir(parents=True, exist_ok=True)
        (ROOT / "data/outputs" / f"{labels['call_id']}_answer_insights_{unit}.md").write_text(
            insights_markdown(labels["call_id"], exchanges), encoding="utf-8")
        print(f"{labels['call_id']}: {len(found)} rows")
        rows.extend(found)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--unit", choices=["company", "executive"], default="company")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(ROOT / "configs/signal_config.yaml")
    url = config.paths.database_url
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        url = "sqlite:///" + str(ROOT / url.removeprefix("sqlite:///").removeprefix("./"))
    engine = create_db_engine(url)
    create_schema(engine)
    rows = export(session_factory(engine), ROOT / "data/processed", args.unit == "company")
    output = args.output or ROOT / f"data/processed/answer_features/answer_features_{args.unit}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"rows": len(rows), "calls": len({row["call_id"] for row in rows}), "output": str(output)}))


if __name__ == "__main__":
    main()
