"""Create or upgrade the local database using checked-in Alembic migrations."""

import argparse
from pathlib import Path
import sys

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect

ROOT = Path(__file__).resolve().parents[1]
INITIAL_REVISION = "01704e36db5e"
INITIAL_REVISION_COLUMNS_MISSING = {
    "signals": {"research_score", "research_score_version", "research_score_weights"},
}
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine
from earnings_signal.models import Base


def _sqlite_path(url: str) -> Path | None:
    if not url.startswith("sqlite:") or url in {"sqlite://", "sqlite:///:memory:"}:
        return None
    raw = url.removeprefix("sqlite:///./").removeprefix("sqlite:///")
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def _validate_existing_schema(engine) -> str:
    inspector = inspect(engine)
    existing = set(inspector.get_table_names()) - {"alembic_version"}
    expected = set(Base.metadata.tables)
    if existing != expected:
        missing, extra = sorted(expected - existing), sorted(existing - expected)
        raise RuntimeError(f"existing database does not match initial migration (missing={missing}, extra={extra})")
    current_mismatches = []
    initial_mismatches = []
    for table, model in Base.metadata.tables.items():
        expected_columns = set(model.columns.keys())
        actual_columns = {column["name"] for column in inspector.get_columns(table)}
        if expected_columns != actual_columns:
            current_mismatches.append(table)
        initial_columns = expected_columns - INITIAL_REVISION_COLUMNS_MISSING.get(table, set())
        if initial_columns != actual_columns:
            initial_mismatches.append(table)
    if not current_mismatches:
        return "head"
    if not initial_mismatches:
        return "initial"
    mismatches = sorted(set(current_mismatches) | set(initial_mismatches))
    raise RuntimeError(f"existing database columns match neither the initial migration nor current models: "
                       f"{', '.join(mismatches)}")


def initialize_database(database_url: str, stamp_existing: bool = False) -> str:
    path = _sqlite_path(database_url)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_db_engine(database_url)
    try:
        tables = set(inspect(engine).get_table_names())
    finally:
        engine.dispose()

    alembic_config = Config(str(ROOT / "alembic.ini"))
    alembic_config.attributes["database_url"] = database_url
    if tables and "alembic_version" not in tables:
        if not stamp_existing:
            raise RuntimeError(
                "database exists without migration history; back it up, verify it matches the current schema, "
                "then rerun with --stamp-existing"
            )
        engine = create_db_engine(database_url)
        try:
            schema_revision = _validate_existing_schema(engine)
        finally:
            engine.dispose()
        if schema_revision == "head":
            command.stamp(alembic_config, "head")
            return "stamped_existing"
        command.stamp(alembic_config, INITIAL_REVISION)
        command.upgrade(alembic_config, "head")
        return "upgraded_existing"

    command.upgrade(alembic_config, "head")
    return "upgraded"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stamp-existing", action="store_true",
                        help="stamp an unversioned database only after exact table/column-name validation")
    args = parser.parse_args()
    config = load_config(ROOT / "configs" / "signal_config.yaml")
    action = initialize_database(config.paths.database_url, args.stamp_existing)
    print(f"Database {action} to Alembic head using {config.paths.database_url}")


if __name__ == "__main__":
    main()
