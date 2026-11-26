from datetime import datetime, timezone

import pytest

from earnings_signal.agents.podscan_import import discover_episodes


FEED = b"""<?xml version="1.0"?>
<rss version="2.0"><channel><title>NVIDIA Corp Earnings Call Podcast ($NVDA)</title>
<item><title>NVIDIA Corp ($NVDA) Q3 2027 Earnings Call</title><guid>current</guid>
<pubDate>Tue, 17 Nov 2026 22:00:00 +0000</pubDate>
<enclosure url="https://casti.fyi/audio/b36592e77a525c0f109d1bc9/current.mp3" length="9" type="audio/mpeg" /></item>
<item><title>NVIDIA Corp ($NVDA) Q2 2027 Earnings Call</title><guid>first</guid>
<pubDate>Wed, 26 Aug 2026 21:00:00 +0000</pubDate>
<enclosure url="https://casti.fyi/audio/b36592e77a525c0f109d1bc9/first.mp3" length="5" type="audio/mpeg" /></item>
<item><title>NVIDIA Corp ($NVDA) Q2 2027 Earnings Call</title><guid>second</guid>
<pubDate>Wed, 26 Aug 2026 17:00:00 +0000</pubDate>
<enclosure url="https://casti.fyi/audio/b36592e77a525c0f109d1bc9/second.mp3" length="3" type="audio/mpeg" /></item>
<item><title>Unrelated analysis</title><guid>bad</guid>
<pubDate>Wed, 26 Aug 2026 17:00:00 +0000</pubDate>
<enclosure url="https://casti.fyi/audio/b36592e77a525c0f109d1bc9/bad.mp3" length="3" type="audio/mpeg" /></item>
</channel></rss>"""


def test_discovers_only_older_call_audio_and_marks_duplicate():
    cutoff = datetime(2026, 11, 17, 22, tzinfo=timezone.utc)
    episodes = discover_episodes(FEED, cutoff)
    assert [episode.guid for episode in episodes] == ["first", "second"]
    assert episodes[0].call_id == "nvda-fy2027q2-20260826"
    assert episodes[0].duplicate_quarter is False
    assert episodes[1].duplicate_quarter is True


def test_rejects_untrusted_enclosure_host():
    with pytest.raises(ValueError, match="untrusted media URL"):
        discover_episodes(FEED.replace(b"casti.fyi/audio", b"evil.test/audio"),
                          datetime(2026, 11, 18, tzinfo=timezone.utc))


def test_flags_fiscal_quarter_date_anomaly():
    wrong = FEED.replace(b"Q2 2027 Earnings Call", b"Q2 2020 Earnings Call")
    episodes = discover_episodes(wrong, datetime(2026, 11, 18, tzinfo=timezone.utc))
    anomalies = [episode.date_anomaly for episode in episodes if episode.fiscal_quarter == "FY2020Q2"]
    assert anomalies == [True, True]
