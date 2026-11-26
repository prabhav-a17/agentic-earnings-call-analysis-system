import json

import pytest

from earnings_signal.ingestion.transcripts import parse_transcript


CALL = "sample-call"


def test_plain_text_speaker_turns_and_qa_links():
    raw = """Prepared Remarks
Jordan Lee (CEO): Demand was steady.
Operator: We will now begin the question and answer session.
Sam Rivera (Analyst): Can you quantify orders?
Jordan Lee: Orders varied by region.
Jordan Lee: We will share more next quarter.
"""
    result = parse_transcript(raw, "text/plain", CALL)
    assert [s.segment_type for s in result.segments] == [
        "prepared_remarks", "operator", "analyst_question", "management_answer", "management_answer"
    ]
    assert [s.speaker_role for s in result.segments] == ["management", "operator", "analyst", "management", "management"]
    assert len(result.question_answer_links) == 2
    assert result.question_answer_links[0].question_segment_id == result.segments[2].id
    assert all(link.question_segment_id == result.segments[2].id for link in result.question_answer_links)
    assert result.original_text == raw
    assert result.segments[0].start_time is None


def test_json_timestamps_and_uncertain_speaker_preserved():
    raw = json.dumps({"call_id": CALL, "segments": [
        {"text": "Opening statement.", "speaker_name": "Jordan Lee", "speaker_role": "management", "segment_type": "prepared_remarks", "start_time": 0, "end_time": 2},
        {"text": "Question and answer session.", "speaker_name": "Operator", "speaker_role": "operator", "segment_type": "operator", "start_time": 2, "end_time": 3},
        {"text": "Could you clarify?", "segment_type": "unknown", "start_time": 3, "end_time": 4}
    ]})
    result = parse_transcript(raw, "application/json", CALL)
    assert result.segments[2].speaker_name is None
    assert result.segments[2].segment_type == "unknown"
    assert result.segments[2].start_time == 3
    assert result.segments[2].confidence is None


def test_vtt_timestamped_turns():
    raw = """WEBVTT

00:00:00.000 --> 00:00:02.500
Jordan Lee (CEO): Demand was steady.

00:00:02.500 --> 00:00:04.000
Operator: Question and answer session begins.
"""
    result = parse_transcript(raw, "text/vtt", CALL)
    assert len(result.segments) == 2
    assert result.segments[0].start_time == 0
    assert result.segments[0].end_time == 2.5
    assert result.segments[1].segment_type == "operator"


def test_reversed_timestamp_rejected():
    raw = json.dumps({"segments": [{"text": "Bad", "start_time": 5, "end_time": 2}]})
    with pytest.raises(ValueError, match="end_time"):
        parse_transcript(raw, "application/json", CALL)


def test_unlabeled_text_stays_unknown():
    result = parse_transcript("Some text without a speaker.", "text/plain", CALL)
    assert result.segments[0].segment_type == "unknown"
    assert result.segments[0].speaker_role == "unknown"


def test_bloomberg_style_pdf_text_parses_prepared_and_qa():
    raw = """Q3 Earnings Call
Company Participants
Colette Kress
Presentation
Operator
Welcome to the call.
Colette Kress {BIO 123 <GO>}
Prepared information.
FINAL TRANSCRIPT 2026-11-17
Questions And Answers
Operator
First question.
Q - Joseph Moore {BIO 456 <GO>}
How is demand?
A - Colette Kress {BIO 123 <GO>}
Demand remains strong.
Bloomberg
"""
    result = parse_transcript(raw, "application/pdf", CALL)
    assert [s.segment_type for s in result.segments] == ["operator", "prepared_remarks", "operator", "analyst_question", "management_answer"]
    assert len(result.question_answer_links) == 1
    assert "Bloomberg" not in result.segments[-1].text


def test_pdf_closing_remarks_are_not_linked_and_legal_notice_is_excluded():
    raw = """Presentation
Operator
Welcome.
Questions And Answers
Q - Joseph Moore {BIO 456 <GO>}
Question?
A - Colette Kress {BIO 123 <GO>}
Answer.
Operator
There are no further questions at this time.
A - Colette Kress {BIO 123 <GO>}
Thank you for joining.
Operator
This concludes today's call.
This transcript may not be 100 percent accurate.
Bloomberg retains all rights.
"""
    result = parse_transcript(raw, "application/pdf", CALL)
    assert len(result.question_answer_links) == 1
    assert len(result.segments) == 6
    assert all("Bloomberg" not in segment.text for segment in result.segments)
