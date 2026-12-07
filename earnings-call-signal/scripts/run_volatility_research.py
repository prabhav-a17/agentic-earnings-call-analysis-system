"""Run an auditable, offline audio-feature versus post-call volatility study.

  python scripts/run_volatility_research.py --prices-csv data/raw/prices/wrds_adjusted_prices.csv

Calls without verified availability timing or sufficient price history remain in
the output with explicit warnings. This is an association study, not a predictor.
"""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqlalchemy import func, select

from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, session_factory
from earnings_signal.models import AcousticFeature, Company, EarningsCall, TranscriptSegment
from earnings_signal.providers.local import LocalCSVMarketDataProvider
from earnings_signal.validation.call_review import load_call_review
from earnings_signal.validation.timing import (DEFAULT_PROCESSING_LATENCY, assess_with_evidence,
                                               load_timing_evidence)
from earnings_signal.validation.volatility import (build_realized_volatility_labels,
                                                  summarize_feature_associations)


FEATURE_NAMES = ["words_per_minute", "speaking_rate", "pause_count", "average_pause_duration",
                 "long_pause_count", "pitch_mean", "pitch_variance", "pitch_range", "rms_energy",
                 "vocal_energy"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prices-csv", type=Path, required=True,
                        help="normalized WRDS CSV with ticker,date,adjusted_close")
    parser.add_argument("--call-review", type=Path, default=ROOT / "data/reference/call_metadata_review.csv")
    parser.add_argument("--timing-evidence", type=Path,
                        help="optional export from scripts/export_call_timing_evidence.py")
    parser.add_argument("--ticker", action="append", help="limit to ticker(s); repeatable")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--window-sessions", type=int, default=20)
    parser.add_argument("--processing-latency-hours", type=float,
                        default=DEFAULT_PROCESSING_LATENCY.total_seconds() / 3600)
    parser.add_argument("--output", type=Path, default=ROOT / "data/outputs/volatility_research")
    args = parser.parse_args()
    config = load_config(ROOT / "configs/signal_config.yaml")
    db_url = config.paths.database_url
    if db_url.startswith("sqlite:///") and not db_url.startswith("sqlite:////"):
        db_url = "sqlite:///" + str(ROOT / db_url.removeprefix("sqlite:///").removeprefix("./"))
    engine = create_db_engine(db_url)
    sessions = session_factory(engine)
    review = load_call_review(args.call_review)
    evidence = load_timing_evidence(args.timing_evidence) if args.timing_evidence else {}
    chosen = {ticker.upper() for ticker in args.ticker} if args.ticker else None
    calls = []
    for item in review.values():
        if chosen and item.ticker.upper() not in chosen:
            continue
        timing = assess_with_evidence(item.call_id, item, evidence.get(item.call_id),
                                      timedelta(hours=args.processing_latency_hours))
        calls.append({"call_id": item.call_id, "ticker": item.ticker, "timing": timing,
                      "fiscal_quarter": item.fiscal_quarter})
    provider = LocalCSVMarketDataProvider(args.prices_csv)
    labels = build_realized_volatility_labels(calls, provider.prices, args.benchmark, args.window_sessions)
    by_call_features: dict[str, dict] = {}
    with sessions() as db:
        query = select(EarningsCall.id, Company.ticker, AcousticFeature.name,
                       func.avg(AcousticFeature.value), func.count(AcousticFeature.id)).join(
            Company, EarningsCall.company_id == Company.id
        ).join(AcousticFeature, AcousticFeature.call_id == EarningsCall.id
        ).join(TranscriptSegment, AcousticFeature.segment_id == TranscriptSegment.id
        ).where(AcousticFeature.name.in_(FEATURE_NAMES), AcousticFeature.value.is_not(None),
                AcousticFeature.quality_flag == "text_audio_aligned",
                TranscriptSegment.segment_type.in_(["management_answer", "prepared_remarks"])
        ).group_by(EarningsCall.id, Company.ticker, AcousticFeature.name)
        for call_id, ticker, feature, value, count in db.execute(query):
            by_call_features.setdefault(call_id, {"ticker": ticker, "feature_segment_counts": {}})
            by_call_features[call_id][feature] = float(value)
            by_call_features[call_id]["feature_segment_counts"][feature] = int(count)
    review_by_id = {item.call_id: item for item in review.values()}
    merged = []
    for row in labels:
        item = review_by_id[row["call_id"]]
        features = by_call_features.get(row["call_id"], {})
        merged.append({**row, "fiscal_quarter": item.fiscal_quarter,
                       "feature_segment_counts": features.get("feature_segment_counts", {}),
                       **{name: features.get(name) for name in FEATURE_NAMES}})
        if not features:
            merged[-1]["warnings"].append("no_usable_management_audio_features")
    association = summarize_feature_associations(merged, FEATURE_NAMES,
                                                 minimum_observations=8)
    eligible_count = sum(row["timing_status"] == "eligible" for row in merged)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "study": "management acoustic feature association with post-call realized volatility",
        "outcome_definition": {"window_sessions": args.window_sessions,
                               "volatility": "sample standard deviation of daily log returns",
                               "post_window_starts": "first close strictly after public-availability plus processing latency",
                               "primary_outcome": "post-call benchmark-residual volatility minus pre-call benchmark-residual volatility",
                               "benchmark": args.benchmark},
        "call_count": len(merged), "timing_eligible_call_count": eligible_count,
        "association": association,
        "limitations": ["does not establish causality or predictive value", "no return-direction signal is produced",
                        "small sample; results are exploratory", "audio segments need reliable timestamps and management labels",
                        "the timing rule is conservative and can exclude calls", "daily closing data cannot measure intraday volatility"],
        "calls": merged,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "volatility_research.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    csv_path = args.output / "volatility_research.csv"
    fields = ["call_id", "ticker", "fiscal_quarter", "timing_status", "entry_date", "pre_volatility",
              "post_volatility", "volatility_change", "pre_residual_volatility", "post_residual_volatility",
              "residual_volatility_change", *FEATURE_NAMES, "warnings"]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in merged:
            writer.writerow({**row, "warnings": json.dumps(row["warnings"], separators=(",", ":"))})
    print(json.dumps({"report": str(report_path), "table": str(csv_path), "calls": len(merged),
                      "timing_eligible": eligible_count,
                      "associations": association["features"]}, indent=2))


if __name__ == "__main__":
    main()
