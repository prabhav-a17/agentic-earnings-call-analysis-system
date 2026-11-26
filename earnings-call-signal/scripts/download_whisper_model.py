"""Explicitly download the Whisper base checkpoint into ignored local storage."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    import whisper

    directory = ROOT / "data/models"
    directory.mkdir(parents=True, exist_ok=True)
    whisper.load_model("base", download_root=str(directory), device="cpu")
    print(f"Whisper base model ready at {directory / 'base.pt'}")


if __name__ == "__main__":
    main()
