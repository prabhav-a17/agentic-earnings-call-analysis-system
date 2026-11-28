"""Package a blinded, offline annotation bundle without its private key."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
TEMPLATE = ROOT / "src/earnings_signal/api/static/annotate_offline_template.html"

from earnings_signal.annotation_bundles import export_offline_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.batch_id.startswith("batch_") or Path(args.batch_id).name != args.batch_id:
        parser.error("invalid batch id")
    batch_root = ROOT / "data/processed/voice_annotation_batches" / args.batch_id
    manifest_path = batch_root / "batch.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"batch not found: {args.batch_id}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output = args.output or (ROOT / "data/outputs" / f"voice_annotation_{args.batch_id}.zip")
    export_offline_bundle(batch_root, TEMPLATE, output)
    print(json.dumps({"batch_id": args.batch_id, "clip_count": manifest["clip_count"],
                      "bundle": str(output), "bytes": output.stat().st_size,
                      "private_key_included": False}, indent=2))


if __name__ == "__main__":
    main()
