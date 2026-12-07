"""Calculate prior-call executive baselines; never creates a company signal."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.baselines.pipeline import run_baseline_pipeline
from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.providers.linguistic import get_linguistic_provider


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--call-id", default="nvda-fy2027q3-20261117")
    parser.add_argument("--retrospective", action="store_true",
                        help="Include prior sources collected after the target call, flagged as unverified")
    parser.add_argument("--allow-transcript-name-baseline", action="store_true",
                        help="Build exploratory name/role-matched comparisons without voice identity verification")
    args = parser.parse_args()
    config = load_config(ROOT / "configs/signal_config.yaml")
    url = config.paths.database_url
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        path = ROOT / url.removeprefix("sqlite:///").removeprefix("./")
        url = "sqlite:///" + str(path)
    engine = create_db_engine(url)
    create_schema(engine)
    output = run_baseline_pipeline(
        session_factory(engine), args.call_id,
        config.baseline.minimum_observations,
        config.baseline.max_silence_fraction_delta,
        allow_retrospective_sources=args.retrospective,
        allow_transcript_name_baseline=args.allow_transcript_name_baseline,
        linguistic_method=get_linguistic_provider(
            config.models.linguistic, config.models.linguistic_model,
            config.models.ollama_base_url, config.models.linguistic_timeout_seconds
        ).model_version,
    )
    canonical = json.dumps(output, sort_keys=True, separators=(",", ":"))
    digest = sha256(canonical.encode("utf-8")).hexdigest()[:12]
    path = ROOT / "data/outputs" / f"{args.call_id}_baselines_{digest}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({
        "phase": output["phase"], "call_id": args.call_id, "ticker": output["ticker"],
        "status": output["status"], "executives": len({item["speaker_id"] for item in output["features"]}),
        "retrospective_sources_allowed": args.retrospective,
        "feature_baselines": len(output["features"]),
        "available_z_scores": sum(item["z_score"] is not None for item in output["features"]),
        "historical_call_ids_used": sorted({source for item in output["features"]
                                             for source in item["source_call_ids"]}),
        "signal_status": output["signal_status"], "artifact_path": str(path),
    }, indent=2))


if __name__ == "__main__":
    main()
