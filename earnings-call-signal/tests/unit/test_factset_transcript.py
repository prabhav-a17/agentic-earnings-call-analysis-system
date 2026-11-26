from earnings_signal.ingestion.transcripts import parse_transcript


FACTSET = """Corrected Transcript
CORPORATE PARTICIPANTS
Toshiya Hari
Vice President-Investor Relations & Strategic Finance, NVIDIA Corp.
Colette M. Kress
Chief Financial Officer & Executive Vice President, NVIDIA Corp.
OTHER PARTICIPANTS
Joe Moore
Analyst, Morgan Stanley & Co. LLC
MANAGEMENT DISCUSSION SECTION
Operator: Welcome to the call.
Toshiya Hari
Vice President-Investor Relations & Strategic Finance, NVIDIA Corp.
Welcome everyone.
Colette M. Kress
Chief Financial Officer & Executive Vice President, NVIDIA Corp.
Demand remains high.
QUESTION AND ANSWER SECTION
Operator: Your first question comes from Joe Moore.
Joe Moore
Analyst, Morgan Stanley & Co. LLC Q
How much demand?
Colette M. Kress
Chief Financial Officer & Executive Vice President, NVIDIA Corp. A
We expect growth.
1-877-FACTSET www.callstreet.com
Copyright © 2001-2026 FactSet CallStreet, LLC
"""


def test_factset_pdf_splits_speaker_turns_and_qa():
    parsed = parse_transcript(FACTSET, "application/pdf", "nvda-old")
    assert len(parsed.segments) == 6
    assert [s.segment_type for s in parsed.segments] == [
        "operator", "prepared_remarks", "prepared_remarks", "operator",
        "analyst_question", "management_answer",
    ]
    assert parsed.segments[2].speaker_name == "Colette Kress"
    assert parsed.segments[4].speaker_role == "analyst"
    assert len(parsed.question_answer_links) == 1
    assert "Copyright" not in parsed.segments[-1].text
