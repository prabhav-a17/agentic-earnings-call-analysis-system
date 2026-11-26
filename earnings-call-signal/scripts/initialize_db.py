"""Create local database tables; safe to rerun."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema


def main() -> None:
    config = load_config(ROOT / "configs" / "signal_config.yaml")
    url = config.paths.database_url
    if url.startswith("sqlite:///./"):
        url = "sqlite:///" + str(ROOT / url.removeprefix("sqlite:///./"))
    elif url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        url = "sqlite:///" + str(ROOT / url.removeprefix("sqlite:///"))
    if url.startswith("sqlite:"):
        Path(url.removeprefix("sqlite:///" )).parent.mkdir(parents=True, exist_ok=True)
    create_schema(create_db_engine(url))
    print(f"Initialized 19 tables at {url}")


if __name__ == "__main__":
    main()
