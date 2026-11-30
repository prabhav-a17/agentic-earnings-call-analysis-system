"""Per-call features of executive Q&A answers (voice and language) from a Q&A labels file."""

from collections import defaultdict

from earnings_signal.features.answer_insights import exchange_insights, insight_features
from earnings_signal.features.answer_voice import VOICE_FEATURES, interval_voice, word_count
from earnings_signal.features.qa_language import LANGUAGE_FEATURES, answer_language

INSIGHT_FEATURES = ("on_topic_share", "conditional_sentence_share", "hedged_sentence_share",
                    "committed_sentence_share")
FEATURES = VOICE_FEATURES + LANGUAGE_FEATURES + INSIGHT_FEATURES
EXCLUDED_SPEAKERS = {"unidentified_executive", None, ""}
POOL = "all_executives"


def answer_turns(labels: dict, pool: bool = False) -> list[dict]:
    """Split Q&A at operator segments; each turn holds the analyst question and each executive's intervals.

    With pool=True every executive interval, named or not, belongs to one company-level speaker."""
    by_id = {row["segment_id"]: row for row in labels.get("segments", [])}
    turn_of, turn = {}, 0
    for row in labels.get("segments", []):
        if row.get("role") == "operator":
            turn += 1
        turn_of[row["segment_id"]] = turn
    turns = defaultdict(lambda: {"question": [], "answers": defaultdict(list)})
    for row in labels.get("segments", []):
        if row.get("role") == "analyst":
            turns[turn_of[row["segment_id"]]]["question"].append(row["text"])
    for interval in labels.get("intervals", []):
        rows = [by_id[segment_id] for segment_id in interval.get("segment_ids", []) if segment_id in by_id]
        if not rows or (not pool and interval.get("speaker_label") in EXCLUDED_SPEAKERS):
            continue
        text = " ".join(row["text"] for row in rows)
        speaker = POOL if pool else interval["speaker_label"]
        turns[turn_of[rows[0]["segment_id"]]]["answers"][speaker].append(
            {"start_time": interval["start_time"], "end_time": interval["end_time"], "text": text,
             "words": word_count(text)})
    return [{"turn": key, "question": " ".join(value["question"]), "answers": dict(value["answers"])}
            for key, value in sorted(turns.items())]


def call_features(labels: dict, audio_path: str, call_date: str, controls: dict | None = None,
                  pool: bool = False) -> list[dict]:
    """One row per named executive (or one company-level row with pool=True) with answer intervals in this call."""
    by_speaker = defaultdict(lambda: {"intervals": [], "pairs": []})
    for turn in answer_turns(labels, pool):
        for speaker, intervals in turn["answers"].items():
            by_speaker[speaker]["intervals"].extend(intervals)
            by_speaker[speaker]["pairs"].append((turn["question"], " ".join(row["text"] for row in intervals)))
    rows = []
    for speaker, data in sorted(by_speaker.items()):
        voice = interval_voice(audio_path, data["intervals"])
        language = answer_language(data["pairs"])
        insights = insight_features([exchange_insights(question, answer) for question, answer in data["pairs"]])
        rows.append({"call_id": labels["call_id"], "ticker": labels.get("ticker"), "call_date": call_date,
                     "executive": speaker, "intervals": len(data["intervals"]), **voice, **language, **insights,
                     **(controls or {})})
    return rows


def call_exchanges(labels: dict, pool: bool = False) -> list[dict]:
    """Each analyst question with each executive's answer, topic-shift and certainty evidence attached."""
    output = []
    for turn in answer_turns(labels, pool):
        for speaker, intervals in turn["answers"].items():
            answer = " ".join(row["text"] for row in intervals)
            output.append({"turn": turn["turn"], "executive": speaker,
                           "start_time": intervals[0]["start_time"], "end_time": intervals[-1]["end_time"],
                           **exchange_insights(turn["question"], answer)})
    return output
