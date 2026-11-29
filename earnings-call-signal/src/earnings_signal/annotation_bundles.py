"""Create portable offline review bundles containing only anonymous audio clips."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def export_offline_bundle(batch_root: Path, template_path: Path, output_path: Path) -> Path:
    manifest = json.loads((batch_root / "batch.json").read_text(encoding="utf-8"))
    public_batch = {"batch_id": manifest["batch_id"], "clip_seconds": manifest["clip_seconds"],
                    "annotation_protocol_version": manifest.get(
                        "annotation_protocol_version", "legacy_unknown"),
                    "clips": [{"clip_id": clip["clip_id"],
                               "audio_file": f"clips/{clip['audio_file']}"}
                              for clip in manifest["clips"]]}
    template = template_path.read_text(encoding="utf-8")
    html = template.replace("__BATCH_JSON__", json.dumps(public_batch, separators=(",", ":")))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output_path, "w", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr("annotate.html", html)
        for clip in manifest["clips"]:
            source = batch_root / "clips" / clip["audio_file"]
            bundle.write(source, f"clips/{clip['audio_file']}")
        bundle.writestr("README.txt", (
            "Offline vocal-delivery annotation\n\n"
            "1. Extract this folder.\n2. Open annotate.html in a recent browser.\n"
            "3. Rate each clip from 1 (very certain) to 5 (very uncertain), focusing on vocal delivery only.\n"
            "4. Mark clips poor/unratable if delivery cannot be judged.\n"
            "5. Download your ratings JSON and return only that JSON file to the organizer.\n\n"
            "No ticker, call date, transcript, speaker labels, or private mapping key are included.\n"
            "Audio itself may reveal context. Do not search for speaker or call information.\n"
            "Use a pseudonymous reviewer code, not your full name.\n"))
    return output_path
