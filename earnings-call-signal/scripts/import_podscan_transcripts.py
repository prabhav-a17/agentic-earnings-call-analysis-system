"""Pair imported Podscan audio calls with NVIDIA-hosted transcript PDFs and extract linguistic features."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pypdf import PdfReader

from earnings_signal.agents.podscan_import import CurlFetcher
from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.features.pipeline import run_linguistic_only
from earnings_signal.ingestion.transcripts import import_local_transcript
from earnings_signal.models import Company, EarningsCall
from earnings_signal.providers.linguistic import get_linguistic_provider
from earnings_signal.schemas import CallSchema, CompanySchema, FixtureFile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default="configs/nvda_history_transcripts.json")
    parser.add_argument("--fetch-missing", action="store_true")
    args = parser.parse_args()
    catalog = json.loads((ROOT / args.catalog).read_text(encoding="utf-8"))
    config = load_config(ROOT / "configs/signal_config.yaml")
    linguistic_provider = get_linguistic_provider(
        config.models.linguistic, config.models.linguistic_model,
        config.models.ollama_base_url, config.models.linguistic_timeout_seconds)
    url = config.paths.database_url
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        url = "sqlite:///" + str(ROOT / url.removeprefix("sqlite:///").removeprefix("./"))
    engine = create_db_engine(url)
    create_schema(engine)
    sessions = session_factory(engine)
    results = []
    for item in catalog["transcripts"]:
        path = ROOT / item["path"]
        if not path.exists():
            if not args.fetch_missing:
                results.append({"call_id": item["call_id"], "status": "pdf_missing"})
                continue
            if not item["source_url"].startswith("https://s201.q4cdn.com/141608511/"):
                raise ValueError("untrusted transcript source")
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".part")
            CurlFetcher().download(item["source_url"], temporary, 10_000_000)
            temporary.replace(path)
        with sessions() as db:
            call = db.get(EarningsCall, item["call_id"])
            company = db.get(Company, "nvda")
            if call is None or company is None or call.company_id != company.id:
                raise ValueError(f"Podscan audio call not registered: {item['call_id']}")
            if call.fiscal_quarter != item["fiscal_quarter"]:
                raise ValueError("transcript quarter does not match audio call")
            company_schema = CompanySchema(id=company.id, ticker=company.ticker, name=company.name)
            call_schema = CallSchema(id=call.id, company_id=call.company_id,
                                     fiscal_quarter=call.fiscal_quarter, call_date=call.call_date)
        extracted = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        year, quarter = item["fiscal_quarter"][2:6], item["fiscal_quarter"][-1]
        if f"Q{quarter} {year} Earnings Call" not in extracted:
            raise ValueError(f"PDF title does not match {item['fiscal_quarter']}")
        with path.open("rb") as stream:
            digest = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
        source = FixtureFile(
            path=item["path"], provider_name="nvidia_investor_hosted_factset",
            file_type="application/pdf", source_url=item["source_url"],
            licensing_notes=("Corrected transcript hosted by NVIDIA; FactSet rights and "
                             "reproduction restrictions apply. Local research copy only."),
            quality_status="corrected_transcript_retrospective",
            content_hash=digest, collected_at=datetime.now(timezone.utc),
        )
        imported = import_local_transcript(sessions, company_schema, call_schema, source, path)
        features = run_linguistic_only(sessions, call.id, linguistic_provider)
        results.append({"call_id": call.id, "status": "imported", "quarter": call.fiscal_quarter,
                        "segments": imported.segment_count,
                        "linked_answers": features["linked_answers"],
                        "linguistic_features": features["linguistic_features"],
                        "transcript_hash": digest})
    print(json.dumps({"phase": "historical_transcript_import", "results": results}, indent=2))


if __name__ == "__main__":
    main()
