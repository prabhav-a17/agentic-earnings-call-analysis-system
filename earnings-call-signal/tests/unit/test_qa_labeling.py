import json

from earnings_signal.agents.qa_labeling import (
    MAX_TOOL_CALLS, UNIDENTIFIED, ReplayLLM, build_intervals, find_qa_start, label_call, parse_chapters,
    parse_participants, review_markdown, rule_labels,
)
from earnings_signal.schemas import TranscriptSegmentSchema


DESCRIPTION = """Listen to the Example Co ($EXM) Q3 2026 earnings call.

Participants:
Pat Lee - VP, Investor Relations
Maria Gomez - CEO
John Park - CFO
Dana Smith - Equity Research Analyst, Big Bank
Chris Wu - Managing Director, Small Bank

Chapters:
0:00 Introduction
1:00 Maria Gomez, CEO
3:20 Q&A: Dana Smith (Big Bank)
4:10 Q&A: Chris Wu (Small Bank)
"""

LINES = [
    (0, "Welcome. After prepared remarks we will host a question and answer session."),
    (60, "Thanks everyone. This is Maria Gomez and results were strong this quarter overall."),
    (190, "With that, operator, we are ready to take questions."),
    (196, "Our first question comes from Dana Smith with Big Bank. Your line is open."),
    (201, "Hi, thanks for taking my question on margins."),
    (206, "How should we think about pricing next year?"),
    (211, "Thanks, Dana. We expect pricing to stay firm across all of our regions."),
    (216, "Volumes are improving and we are investing behind our strongest brands."),
    (221, "We remain confident in the outlook and in our long term growth algorithm."),
    (226, "John, do you want to add anything on the cost side?"),
    (231, "Sure. This is John Park. Costs are stable and we see productivity gains ahead."),
    (236, "We will keep investing while protecting margins through the cycle overall."),
    (241, "Our next question comes from Chris Wu with Small Bank. Please go ahead."),
    (246, "Just one on capital allocation from me today"),
    (251, "and the plan for buybacks over the next few years"),
]


def segments(lines=LINES, length=5.0):
    return [TranscriptSegmentSchema(id=f"s{index}", call_id="exm", segment_type="unknown", start_time=start,
                                    end_time=start + length, text=text, source="test")
            for index, (start, text) in enumerate(lines)]


def test_parses_chapters_and_participant_roles():
    chapters = parse_chapters(DESCRIPTION)
    assert [row["seconds"] for row in chapters] == [0, 60, 200, 250]
    roles = {row["name"]: row["role"] for row in parse_participants(DESCRIPTION, chapters)}
    assert roles == {"Pat Lee": "investor_relations", "Maria Gomez": "executive", "John Park": "executive",
                     "Dana Smith": "analyst", "Chris Wu": "analyst"}


def test_qa_start_from_chapter_is_confirmed_in_transcript():
    qa = find_qa_start(segments(), parse_chapters(DESCRIPTION))
    assert qa["method"] == "chapter_marker" and qa["segment_index"] == 2 and qa["time"] == 190
    assert qa["evidence"]["chapter"] == "3:20 Q&A: Dana Smith (Big Bank)"
    assert "ready to take questions" in qa["evidence"]["transcript_segment"]["text"]


def test_qa_start_from_transcript_ignores_intro_mention():
    qa = find_qa_start(segments(), [])
    assert qa["method"] == "rules_transcript" and qa["segment_index"] == 2
    assert find_qa_start(segments(LINES[:2]), []) is None


def test_rules_split_turns_and_name_executives():
    people = parse_participants(DESCRIPTION, parse_chapters(DESCRIPTION))
    labels = rule_labels(segments(), 2, people)
    assert [labels[index]["role"] for index in range(2, 15)] == [
        "operator", "operator", "analyst", "analyst", "executive", "executive", "executive", "mixed",
        "executive", "executive", "operator", "mixed", "mixed"]
    assert labels[6]["speaker"] == UNIDENTIFIED
    assert [labels[index]["speaker"] for index in (10, 11)] == ["John Park", "John Park"]
    assert labels[4]["speaker"] == "Dana"
    assert labels[9]["evidence"] == "possible analyst follow-up inside the answer"


def test_follow_up_question_inside_answer_is_excluded_and_unlisted_names_kept():
    lines = [(200, "Our first question comes from Sam. Your line is open."), (205, "What about demand?"),
             (210, "Yeah, Sam, this is Brian. Demand is strong in every region we serve."),
             (215, "Okay, thanks. And then one follow up on pricing for next year"),
             (220, "in the southern region specifically"),
             (225, "Sure. Pricing will be stable and we expect modest increases next year."),
             (230, "Great. And then just another question I had on the equity plan"),
             (235, "and any thoughts around alternative instruments"),
             (240, "Yeah, we are comfortable with the plan as announced this morning.")]
    labels = rule_labels(segments(lines), 0, [])
    assert [labels[index]["role"] for index in range(9)] == [
        "operator", "analyst", "executive", "mixed", "mixed", "executive", "mixed", "mixed", "executive"]
    assert labels[2]["speaker"] == "Brian (unlisted)" and labels[5]["speaker"] == "Brian (unlisted)"


def test_intervals_trim_drop_handoffs_and_exclude_ir():
    people = parse_participants(DESCRIPTION, parse_chapters(DESCRIPTION))
    rows = [{"index": index, "segment_id": f"s{index}", "start_time": start, "end_time": start + 5, "text": text,
             "role": role, "speaker": speaker, "confidence": confidence, "method": "rules"}
            for index, (start, text, role, speaker, confidence) in enumerate([
                (0, "We expect pricing to stay firm.", "executive", "Maria Gomez", 0.6),
                (5, "Volumes are improving.", "executive", "Maria Gomez", 0.4),
                (10, "Our next question comes from Chris.", "executive", "Maria Gomez", 0.9),
                (15, "Costs are stable.", "executive", "John Park", 0.5),
                (20, "We see productivity gains.", "executive", "John Park", 0.5),
                (25, "Thanks for joining today.", "executive", "Pat Lee", 0.9),
                (30, "Margins should expand.", "executive", "John Park", 0.5),
                (35, "Past the end of the audio.", "executive", "John Park", 0.5),
            ])]
    intervals = build_intervals(rows, people, duration=38, edge_segments=0)
    assert [(row["start_time"], row["end_time"], row["speaker_code"], row["confidence"]) for row in intervals] == [
        (1.0, 9.0, "voice_1", 0.4), (16.0, 24.0, "voice_2", 0.5)]
    assert intervals[0]["first_line"] == "We expect pricing to stay firm."
    assert intervals[0]["review_status"] == "unverified"
    assert build_intervals(rows, people, duration=38, min_seconds=9, edge_segments=0) == []


def test_edge_segments_that_may_straddle_speakers_are_dropped_by_default():
    rows = [{"index": index, "segment_id": f"s{index}", "start_time": index * 5.0, "end_time": index * 5.0 + 5,
             "text": f"answer part {index}", "role": "executive", "speaker": "Maria Gomez", "confidence": 0.5,
             "method": "rules"} for index in range(5)]
    intervals = build_intervals(rows, [], duration=100)
    assert [(row["start_time"], row["end_time"], row["first_line"], row["last_line"]) for row in intervals] == [
        (6.0, 19.0, "answer part 1", "answer part 3")]


class ScriptedLLM:
    model_version = "fake-llm"

    def __init__(self, calls):
        self.calls, self.system, self.tools = calls, None, None

    def run_tools(self, system, goal, tools, execute, max_turns=12):
        self.system, self.tools = system, {tool["name"] for tool in tools}
        self.results = []
        for name, payload in self.calls:
            result, done = execute(name, payload)
            self.results.append(result)
            if done:
                return


def test_llm_labels_are_validated_and_compared_with_rules():
    llm = ScriptedLLM([
        ("read_segments", {"start": 2, "end": 15}),
        ("label_segments", {"labels": [
            {"index": 6, "role": "executive", "speaker": "Gomez", "confidence": 0.9, "evidence": "CEO answers"},
            {"index": 7, "role": "executive", "speaker": "Somebody Else", "confidence": 2, "evidence": "x"},
            {"index": 5, "role": "analyst", "speaker": "Dana Smith", "confidence": 0.8, "evidence": "question"},
            {"index": 0, "role": "executive", "speaker": "Maria Gomez", "confidence": 0.9, "evidence": "intro"},
            {"index": 8, "role": "narrator", "speaker": None, "confidence": 0.5, "evidence": "bad"}]}),
        ("finish", {"notes": "labeled 40 segments"}),
    ])
    result = label_call(segments(), DESCRIPTION, "Example Co", "EXM", llm)
    assert "set_qa_start" not in llm.tools and "starts at segment 2" in llm.system
    assert result["decided_by"] == "llm:fake-llm" and result["tool_calls"] == 3
    by_index = {row["index"]: row for row in result["segments"]}
    assert by_index[6]["speaker"] == "Maria Gomez" and by_index[6]["method"] == "llm:fake-llm"
    assert by_index[7]["speaker"] == UNIDENTIFIED and by_index[7]["confidence"] == 1.0
    assert by_index[9]["method"] == "rules"
    assert [row["reason"] for row in result["rejected_labels"]] == ["index is not a Q&A segment", "unknown role"]
    assert result["agreement"] == {"llm_labeled_segments": 3, "role_agreement": 1.0,
                                   "pairs": {"executive|executive": 2, "analyst|analyst": 1}}
    assert result["llm_notes"] == "labeled 40 segments"


def test_llm_sets_qa_start_with_a_verified_quote_when_no_chapters():
    llm = ScriptedLLM([
        ("search_transcript", {"text": "first question"}),
        ("set_qa_start", {"index": 3, "quote": "this quote is invented"}),
        ("set_qa_start", {"index": 3, "quote": "Our first question comes from Dana Smith"}),
        ("finish", {"notes": ""}),
    ])
    result = label_call(segments(), "", "Example Co", "EXM", llm)
    assert "set_qa_start" in llm.tools
    assert result["steps"][1]["result"] == "error: quote does not appear in that segment"
    assert result["qa_start"]["method"] == "llm_transcript" and result["qa_start"]["segment_index"] == 3
    assert result["segments"][0]["index"] == 3


def test_llm_budget_cap_and_failure_fallback():
    llm = ScriptedLLM([("read_segments", {"start": 0, "end": 5})] * 30)
    assert label_call(segments(), DESCRIPTION, "Example Co", "EXM", llm)["tool_calls"] == MAX_TOOL_CALLS

    class BrokenLLM(ScriptedLLM):
        def run_tools(self, *args, **kwargs):
            raise RuntimeError("API unavailable")

    result = label_call(segments(), DESCRIPTION, "Example Co", "EXM", BrokenLLM([]))
    assert result["decided_by"] == "rules" and result["llm_error"] == "API unavailable"
    assert result["agreement"] is None and {row["method"] for row in result["segments"]} == {"rules"}


def test_review_markdown_lists_intervals_with_escaped_text():
    result = label_call(segments(), DESCRIPTION, "Example Co", "EXM")
    result.update(call_id="exm-1", company="Example Co", intervals=[{
        "start_time": 212.0, "end_time": 230.0, "speaker_code": "voice_1", "speaker_label": "Maria Gomez",
        "confidence": 0.35, "method": "rules", "first_line": "a | b", "last_line": "end"}])
    text = review_markdown(result)
    assert "chapter_marker" in text and "not available (no LLM labels)" in text
    assert "| 1 |  | voice_1 | Maria Gomez | 3:32.0 | 3:50.0 | 18 | 0.35 | rules | a / b | end |  |" in text
    assert "Hand-check first (contain role or speaker disagreements): none" in text


def test_string_labels_are_parsed_and_first_words_guard_against_index_offsets():
    labels = [{"index": 6, "role": "executive", "speaker": "Maria Gomez", "confidence": 0.9, "evidence": "a",
               "first_words": "Thanks, Dana. We"},
              {"index": 7, "role": "executive", "speaker": "Maria Gomez", "confidence": 0.9, "evidence": "b",
               "first_words": "Thanks, Dana. We"}]
    llm = ScriptedLLM([("label_segments", {"labels": json.dumps(labels) + "}]"}),
                       ("label_segments", {"labels": "not json"}),
                       ("finish", {"notes": ""})])
    result = label_call(segments(), DESCRIPTION, "Example Co", "EXM", llm)
    by_index = {row["index"]: row for row in result["segments"]}
    assert by_index[6]["method"] == "llm:fake-llm" and by_index[6]["index_check"] == "matched"
    assert by_index[7]["method"] == "rules"
    assert [row["reason"] for row in result["rejected_labels"]] == ["first_words do not match the segment"]
    assert result["steps"][1]["result"] == "error: labels must be an array of objects, not text"


def test_agreement_filter_and_review_flags():
    people = parse_participants(DESCRIPTION, parse_chapters(DESCRIPTION))
    rows = [{"index": index, "segment_id": f"s{index}", "start_time": index * 5.0, "end_time": index * 5.0 + 5,
             "text": f"answer {index}", "role": "executive", "speaker": "Maria Gomez", "confidence": 0.8,
             "method": "llm:x", "rule_role": rule, "rule_speaker": rule_speaker}
            for index, (rule, rule_speaker) in enumerate([
                ("executive", UNIDENTIFIED), ("executive", UNIDENTIFIED), ("executive", "John Park"),
                ("mixed", None), ("executive", UNIDENTIFIED), ("executive", UNIDENTIFIED),
                ("executive", UNIDENTIFIED)])]
    agreed = build_intervals(rows, people, duration=100, edge_segments=0)
    assert [(row["start_time"], row["end_time"]) for row in agreed] == [(1.0, 14.0), (21.0, 34.0)]
    assert [row["speaker_disagreements"] for row in agreed] == [1, 0]
    loose = build_intervals(rows, people, duration=100, edge_segments=0, require_agreement=False)
    assert [(row["start_time"], row["end_time"], row["role_disagreements"]) for row in loose] == [(1.0, 34.0, 1)]
    result = label_call(segments(), DESCRIPTION, "Example Co", "EXM")
    result.update(call_id="exm-1", company="Example Co", intervals=loose, settings={"require_agreement": False})
    text = review_markdown(result)
    assert "Hand-check first (contain role or speaker disagreements): #1" in text
    assert "| 1 | CHECK roles:1 speakers:1 |" in text and "both say executive: no" in text


def test_replay_reruns_recorded_tool_calls_through_current_validation():
    recorded = {"decided_by": "llm:claude-haiku-5-5", "steps": [
        {"tool": "label_segments", "input": {"labels": json.dumps([
            {"index": 6, "role": "executive", "speaker": "Gomez", "confidence": 0.9, "evidence": "x"}])}},
        {"tool": "finish", "input": {"notes": "done"}}]}
    result = label_call(segments(), DESCRIPTION, "Example Co", "EXM", ReplayLLM(recorded))
    assert result["decided_by"] == "llm:claude-haiku-5-5+replay"
    row = next(row for row in result["segments"] if row["index"] == 6)
    assert row["speaker"] == "Maria Gomez" and row["index_check"] == "not_provided"


def test_evidence_quotes_reveal_index_offsets():
    lines = [(200 + 5 * index, f"segment number {index} says something different here") for index in range(20)]
    lines[0] = (200, "Our first question comes from Sam. Your line is open.")
    shifted = [{"index": index, "role": "executive", "speaker": None, "confidence": 0.8,
                "evidence": f"segment number {index + 3} says something"} for index in range(2, 10)]
    aligned = [{"index": index, "role": "executive", "speaker": None, "confidence": 0.8,
                "evidence": f"segment number {index} says something"} for index in range(10, 16)]
    aligned.append({"index": 16, "role": "executive", "speaker": None, "confidence": 0.8,
                    "evidence": "segment number 18 says something"})
    llm = ScriptedLLM([("label_segments", {"labels": shifted}), ("label_segments", {"labels": aligned}),
                       ("finish", {"notes": ""})])
    result = label_call(segments(lines), "Chapters:\n3:20 Q&A", "Example Co", "EXM", llm)
    assert result["steps"][0]["result"].startswith("error: index offset suspected: only 0 of 8")
    by_index = {row["index"]: row for row in result["segments"]}
    assert {by_index[index]["method"] for index in range(2, 10)} == {"rules"}
    assert by_index[12]["index_check"] == "evidence_matched" and by_index[12]["method"] == "llm:fake-llm"
    assert by_index[16]["method"] == "rules"
    assert result["rejected_labels"][-1]["reason"] == "evidence quote matches a different segment"


def test_agreement_needs_an_llm_label_when_the_call_has_llm_labels():
    def row(index, method):
        return {"index": index, "segment_id": f"s{index}", "start_time": index * 5.0, "end_time": index * 5.0 + 5,
                "text": "answer", "role": "executive", "speaker": "Maria Gomez", "confidence": 0.5,
                "method": method, "rule_role": "executive", "rule_speaker": None}
    mixed_methods = [row(0, "llm:x"), row(1, "llm:x"), row(2, "llm:x"), row(3, "rules"), row(4, "rules"), row(5, "rules")]
    assert [(r["start_time"], r["end_time"]) for r in build_intervals(mixed_methods, [], 100, edge_segments=0)] == [(1.0, 14.0)]
    rules_only = [row(index, "rules") for index in range(3)]
    assert len(build_intervals(rules_only, [], 100, edge_segments=0)) == 1
