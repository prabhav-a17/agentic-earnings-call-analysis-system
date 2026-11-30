import json

import pytest

from earnings_signal.features.answer_features import call_exchanges
from earnings_signal.features.answer_insights import (certainty_statements, insight_features, sentences,
                                                      topic_shift, topics_in)
from tests.unit.test_answer_features import labels

QUESTION = "How should we think about gross margins given higher wafer costs next year?"
ANSWER = ("Gross margins held up well this quarter. We expect margins in the low seventies as costs ease. "
          "Separately, our China export licenses are still under review. Customers in the cloud keep expanding.")


def test_topic_shift_measures_on_topic_share_and_shows_the_text():
    result = topic_shift(QUESTION, ANSWER)
    assert {"margins", "supply", "guidance"} <= set(result["asked_topics"])
    assert result["on_topic_share"] == pytest.approx(17 / 32)
    assert set(result["adjacent_topics"]) == {"china_export", "customers"}
    assert result["on_topic_examples"][0].startswith("Gross margins held up")
    assert result["off_topic_examples"][0].startswith("Separately, our China")
    assert result["first_on_topic_sentence"] == 1
    assert topic_shift("", ANSWER) is None and topic_shift(QUESTION, "ok") is None


def test_key_terms_count_as_on_topic_without_a_listed_topic():
    result = topic_shift("Can you update us on the Blackwell ramp?", "The Blackwell ramp is ahead of plan. Thanks.")
    assert result["on_topic_share"] == 1.0 and result["asked_topics"] == []


def test_certainty_separates_conditional_hedged_and_committed_sentences():
    text = ("Pricing may change if supply stays tight. I think demand is probably durable. "
            "We will ship the new platform on schedule. We could grow, but we are confident that margins hold. "
            "Revenue was twelve billion dollars.")
    result = certainty_statements(text)
    assert result["counts"] == {"conditional": 1, "hedged": 1, "committed": 1, "mixed": 1, "plain": 1}
    assert result["examples"]["conditional"][0]["phrases"] == ["if", "may"]
    assert result["examples"]["committed"][0]["phrases"] == ["we will"]
    assert "probably" in result["examples"]["hedged"][0]["phrases"]


def test_call_level_shares_and_exchanges_from_labels():
    exchanges = call_exchanges(labels())
    assert [(row["executive"], row["question"]) for row in exchanges] == [("Jane Doe", "How much will margins grow?")]
    assert exchanges[0]["topic_shift"]["asked_topics"] == ["growth", "margins"]
    summary = insight_features(exchanges)
    assert summary["on_topic_share"] == pytest.approx(4 / 7) and summary["hedged_sentence_share"] == 0.5
    json.dumps(exchanges)


def test_sentence_split_drops_fragments():
    assert sentences("Yes. We will deliver it. Ok") == ["We will deliver it."]
    assert topics_in("Export controls in China") == {"china_export"}


def test_filler_words_do_not_count_as_on_topic_and_financing_is_a_topic():
    result = topic_shift("What are your terms on vendor financing for neo clouds?",
                         "In terms of our employees, they are committed. Our guarantees start when they are ready.")
    assert "financing" in result["asked_topics"]
    assert result["off_topic_examples"] == ["In terms of our employees, they are committed."]
    assert topics_in("Is there a slowdown coming under the new BIS rules?") == {"demand", "china_export"}


def test_figures_of_speech_are_not_uncertainty():
    result = certainty_statements("If you recall, that was our bottom last year. As you probably are aware, AI is "
                                  "useful. So if I go back to the commitments, they are firm. Demand may slow if rates rise.")
    assert result["counts"]["conditional"] == 1 and result["counts"]["hedged"] == 0
    assert result["examples"]["conditional"][0]["sentence"].startswith("Demand may slow")
