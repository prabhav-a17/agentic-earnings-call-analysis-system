"""Every measure the team built, in plain words, with how to describe a change in it.

Voice measures come from the audio pipeline (Prabhav's management-turn features and Rahil's
gain-normalized answer features). Word measures come from the transcript (Review Copilot and
Rahil's topic-shift and certainty rules). Each answer is compared with the same executive's
earlier answers, measure by measure, and the comparisons are ranked by how far they moved.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Measure:
    id: str
    name: str
    group: str  # "voice" or "words"
    unit: str
    help: str
    up: str  # plain word for "higher than usual"
    down: str  # plain word for "lower than usual"
    floor: float  # smallest spread trusted for a z-score, in the measure's own units
    kind: str  # formatting family
    origin: str
    headline: bool = True  # False for raw counts and durations, which mostly track how long the answer was


VOICE = (
    Measure("speaking_rate", "Speaking pace", "voice", "words/min", "Words per minute with pauses removed",
            "faster", "slower", 6.0, "rate", "Audio pipeline (Prabhav)"),
    Measure("words_per_minute", "Overall pace", "voice", "words/min", "Words per minute including pauses",
            "faster", "slower", 6.0, "rate", "Audio pipeline (Prabhav)"),
    Measure("pause_rate", "Pauses per minute", "voice", "per min", "How often they paused (volume-normalized)",
            "more often", "less often", 1.0, "rate1", "Answer features (Rahil)"),
    Measure("pause_count", "Pauses", "voice", "pauses", "Silent gaps of 0.2 s or more; longer answers have more",
            "more", "fewer", 2.0, "count", "Audio pipeline (Prabhav)", headline=False),
    Measure("long_pause_count", "Long pauses", "voice", "pauses", "Silent gaps of half a second or more; longer answers have more",
            "more", "fewer", 1.0, "count", "Audio pipeline (Prabhav)", headline=False),
    Measure("average_pause_duration", "Pause length", "voice", "s", "Average length of a pause",
            "longer", "shorter", 0.04, "seconds", "Audio pipeline (Prabhav)"),
    Measure("pitch_mean", "Voice pitch", "voice", "Hz", "Average pitch of the voice",
            "higher", "lower", 4.0, "hz", "Audio pipeline (Prabhav)"),
    Measure("pitch_range", "Pitch range", "voice", "Hz", "Gap between the highest and lowest pitch",
            "wider", "narrower", 10.0, "hz", "Audio pipeline (Prabhav)"),
    Measure("pitch_variance", "Pitch variation", "voice", "Hz²", "How much the pitch moved around",
            "more varied", "flatter", 60.0, "int", "Audio pipeline (Prabhav)"),
    Measure("pitch_variability_st", "Pitch movement", "voice", "semitones", "Pitch spread in semitones (robust)",
            "more varied", "flatter", 0.2, "one", "Answer features (Rahil)"),
    Measure("rms_energy", "Loudness", "voice", "", "Average loudness; recording volume affects it",
            "louder", "quieter", 0.004, "energy", "Audio pipeline (Prabhav)"),
    Measure("vocal_energy", "Vocal energy", "voice", "", "Average power of the voice; recording volume affects it",
            "stronger", "weaker", 0.0004, "energy2", "Audio pipeline (Prabhav)"),
    Measure("energy_variability_db", "Loudness swings", "voice", "dB", "How much loudness rose and fell (volume-normalized)",
            "bigger", "smaller", 0.4, "one", "Answer features (Rahil)"),
    Measure("segment_duration", "Answer duration", "voice", "s", "How long the answer took to say",
            "longer", "shorter", 8.0, "duration", "Audio pipeline (Prabhav)", headline=False),
)

WORDS = (
    Measure("answer_words", "Answer length", "words", "words", "Words in the answer",
            "longer", "shorter", 15.0, "int", "Transcript (Review Copilot)"),
    Measure("hedges_per_100", "Hedging", "words", "per 100 words", "Phrases like “we think”, “probably”, “over time”",
            "more hedged", "less hedged", 0.15, "one", "Transcript (Review Copilot)"),
    Measure("numbers_per_100", "Numbers given", "words", "per 100 words", "Figures like 75% or $5 billion",
            "more numbers", "fewer numbers", 0.15, "one", "Transcript (Review Copilot)"),
    Measure("forward_per_100", "Talk about the future", "words", "per 100 words", "Phrases like “next year”, “expect”, “guidance”",
            "more", "less", 0.15, "one", "Transcript (Review Copilot)"),
    Measure("on_topic_share", "Stayed on topic", "words", "%", "Share of the answer spent on what was asked",
            "more on topic", "less on topic", 0.05, "share", "Topic shift (Rahil)"),
    Measure("question_overlap", "Echoed the question", "words", "%", "Share of the question's key words reused in the answer",
            "more", "less", 0.03, "share", "Answer language (Rahil)"),
    Measure("committed_share", "Firm commitments", "words", "%", "Sentences like “we will” or “on track”",
            "more", "fewer", 0.05, "share", "Certainty framing (Rahil)"),
    Measure("conditional_share", "Conditional statements", "words", "%", "Sentences with “if”, “may”, “subject to”",
            "more", "fewer", 0.05, "share", "Certainty framing (Rahil)"),
    Measure("hedged_share", "Hedged statements", "words", "%", "Sentences with “I think”, “probably”, “likely”",
            "more", "fewer", 0.05, "share", "Certainty framing (Rahil)"),
)

# Only meaningful across a whole call, so it appears on executive cards, not on single answers.
DEFLECTION = Measure("deflection_rate", "Questions dodged", "words", "%", "Share of the questions aimed at them that were dodged",
                     "more", "fewer", 0.10, "share", "Q&A judge (Review Copilot)")

ANSWER_MEASURES = VOICE + WORDS
BY_ID = {measure.id: measure for measure in ANSWER_MEASURES + (DEFLECTION,)}


def display(measure: Measure, value: float | None, unit: bool = True) -> str:
    """A value as a person would say it, with its unit (or without, for "x vs y units")."""
    text = _display(measure, value)
    if not unit and measure.unit and text.endswith(" " + measure.unit):
        return text[: -len(measure.unit) - 1]
    return text


def _display(measure: Measure, value: float | None) -> str:
    if value is None:
        return "–"
    kind = measure.kind
    if kind == "share":
        return f"{value * 100:.0f}%"
    if kind == "seconds":
        return f"{value:.2f} s"
    if kind == "duration":
        return f"{value:.0f} s"
    if kind == "hz":
        return f"{value:.0f} Hz"
    if kind == "energy":
        return f"{value:.3f}"
    if kind == "energy2":
        return f"{value:.4f}"
    if kind == "rate":
        return f"{value:.0f} {measure.unit}"
    if kind == "rate1":
        return f"{value:.1f} {measure.unit}"
    if kind == "count":
        return f"{value:.1f}".rstrip("0").rstrip(".") + (f" {measure.unit}" if measure.unit else "")
    if kind == "one":
        return f"{value:.1f} {measure.unit}".strip()
    return f"{value:.0f} {measure.unit}".strip()


# What a change usually suggests, in plain words: (higher than usual, lower than usual).
# Worded as possibilities, never as conclusions about feelings or honesty.
MEANING = {
    "speaking_rate": ("They talked faster than normal, which can mean they were rushing through this topic.",
                      "They talked slower than normal, which can mean they were choosing their words carefully."),
    "words_per_minute": ("They got more words out per minute than normal, a quicker overall delivery.",
                         "They got fewer words out per minute than normal, a slower, more halting delivery."),
    "pause_rate": ("They stopped to pause more often than normal, which can signal careful or hesitant wording.",
                   "They paused less often than normal, a smoother, more rehearsed-sounding delivery."),
    "pause_count": ("More pauses than normal, partly because longer answers leave more room for them.",
                    "Fewer pauses than normal, partly because shorter answers leave less room for them."),
    "long_pause_count": ("More long silences than normal, which can signal hesitation. Check the answer length too.",
                         "Fewer long silences than normal."),
    "average_pause_duration": ("Each pause lasted longer than normal, which can mean more thinking before speaking.",
                               "Their pauses were shorter than normal, a more fluent delivery."),
    "pitch_mean": ("Their voice sat higher than normal. Pitch often rises with emphasis or tension.",
                   "Their voice sat lower than normal, often a calmer delivery."),
    "pitch_range": ("Their pitch swung more than normal, a more animated or emphatic delivery.",
                    "Their pitch moved less than normal, a flatter, more monotone delivery."),
    "pitch_variance": ("Their pitch moved around more than normal, a more animated delivery.",
                       "Their pitch was steadier than normal, a flatter delivery."),
    "pitch_variability_st": ("Their pitch moved around more than normal, a more animated delivery.",
                             "Their pitch was steadier than normal, a flatter delivery."),
    "rms_energy": ("They spoke louder than normal. Recording volume can also cause this.",
                   "They spoke more quietly than normal. Recording volume can also cause this."),
    "vocal_energy": ("Their voice carried more power than normal. Recording volume can also cause this.",
                     "Their voice carried less power than normal. Recording volume can also cause this."),
    "energy_variability_db": ("Their loudness rose and fell more than normal, a more emphatic delivery.",
                              "Their loudness was steadier than normal, a more even delivery."),
    "segment_duration": ("This answer took longer to say than their normal answer.",
                         "This answer was quicker than their normal answer."),
    "answer_words": ("They said much more than usual. That can mean a thorough answer, or talking around the question.",
                     "They kept it shorter than usual."),
    "hedges_per_100": ("They used more hedging words than usual, so they committed less to specifics.",
                       "They used fewer hedging words than usual, so the wording was more direct."),
    "numbers_per_100": ("They gave more concrete figures than usual.",
                        "They gave fewer concrete figures than usual, so the answer was less specific."),
    "forward_per_100": ("They talked about the future more than usual.",
                        "They talked about the future less than usual."),
    "on_topic_share": ("They stayed closer to what was asked than usual.",
                       "They drifted away from the question more than usual."),
    "question_overlap": ("They reused more of the analyst's own words, a sign they answered the question directly.",
                         "They reused fewer of the analyst's words, which can mean they answered a different question."),
    "committed_share": ("They made more firm commitments (“we will”) than usual.",
                        "They made fewer firm commitments (“we will”) than usual."),
    "conditional_share": ("They added more “if” and “may” caveats than usual.",
                          "They added fewer caveats than usual."),
    "hedged_share": ("More of their statements were softened (“I think”, “probably”) than usual.",
                     "Fewer of their statements were softened than usual, so they sounded more decisive."),
    "deflection_rate": ("They dodged a bigger share of questions than they normally do.",
                        "They dodged fewer questions than they normally do."),
}
TYPICAL_MEANING = "This is within their normal range, so there's nothing to read into here."
TOO_NEW_MEANING = "There aren't enough earlier answers yet to know what's normal for them."


def meaning(measure_id: str, flag: str, direction: str | None) -> str:
    if flag == "too_new":
        return TOO_NEW_MEANING
    if flag == "typical" or direction is None:
        return TYPICAL_MEANING
    up, down = MEANING.get(measure_id, ("Higher than usual.", "Lower than usual."))
    return up if direction == "up" else down
