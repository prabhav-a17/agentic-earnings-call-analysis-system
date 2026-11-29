"""Render a generated signal JSON file as a human-readable Markdown report."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.reports.signal_report import render_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="signal JSON artifact produced by scripts/generate_signal.py")
    parser.add_argument("--output", type=Path,
                        help="Markdown report path (defaults to the input path with .md extension)")
    parser.add_argument("--force", action="store_true", help="replace an existing report at --output")
    args = parser.parse_args()
    source = args.input if args.input.is_absolute() else ROOT / args.input
    if not source.is_file():
        parser.error(f"signal JSON does not exist: {source}")
    destination = args.output or source.with_suffix(".md")
    if not destination.is_absolute():
        destination = ROOT / destination
    if destination.exists() and not args.force:
        parser.error(f"report already exists: {destination}; choose another --output or pass --force")
    report = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        parser.error("signal JSON must contain an object")
    markdown = render_markdown(report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(markdown, encoding="utf-8")
    print(json.dumps({"report_path": str(destination), "company": report.get("company"),
                      "ticker": report.get("ticker"), "direction": report.get("direction", "unavailable")}, indent=2))


if __name__ == "__main__":
    main()
