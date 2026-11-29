"""Alembic upgrade and safe adoption of existing schema tests."""

import os
from pathlib import Path
import subprocess
import sys

from sqlalchemy import inspect, text
from alembic import command
from alembic.config import Config

from earnings_signal.database import create_db_engine, create_schema
from earnings_signal.models import Base

ROOT = Path(__file__).resolve().parents[2]


def _run_initialize(database: Path, *args: str):
    env = os.environ.copy()
    env["EARNINGS_SIGNAL_DATABASE_URL"] = f"sqlite:///{database}"
    return subprocess.run([sys.executable, "scripts/initialize_db.py", *args], cwd=ROOT,
                          env=env, capture_output=True, text=True)


def test_initial_migration_creates_all_tables_and_upgrade_is_repeatable(tmp_path):
    database = tmp_path / "fresh.db"
    first = _run_initialize(database)
    assert first.returncode == 0, first.stderr
    second = _run_initialize(database)
    assert second.returncode == 0, second.stderr

    engine = create_db_engine(f"sqlite:///{database}")
    inspector = inspect(engine)
    assert set(Base.metadata.tables).issubset(inspector.get_table_names())
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT version_num FROM alembic_version")) == "4ac0f982df31"
        assert {"research_score", "research_score_version", "research_score_weights"}.issubset(
            {column["name"] for column in inspector.get_columns("signals")})
    engine.dispose()


def test_unversioned_database_requires_explicit_verified_stamp(tmp_path):
    database = tmp_path / "existing.db"
    engine = create_db_engine(f"sqlite:///{database}")
    create_schema(engine)
    engine.dispose()

    refused = _run_initialize(database)
    assert refused.returncode != 0
    assert "--stamp-existing" in refused.stderr
    adopted = _run_initialize(database, "--stamp-existing")
    assert adopted.returncode == 0, adopted.stderr
    repeated = _run_initialize(database)
    assert repeated.returncode == 0, repeated.stderr


def test_unversioned_initial_schema_is_stamped_then_upgraded(tmp_path):
    database = tmp_path / "legacy_initial.db"
    database_url = f"sqlite:///{database}"
    alembic_config = Config(str(ROOT / "alembic.ini"))
    alembic_config.attributes["database_url"] = database_url
    command.upgrade(alembic_config, "01704e36db5e")
    engine = create_db_engine(database_url)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE alembic_version"))
    engine.dispose()

    adopted = _run_initialize(database, "--stamp-existing")
    assert adopted.returncode == 0, adopted.stderr
    engine = create_db_engine(database_url)
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT version_num FROM alembic_version")) == "4ac0f982df31"
    assert {column["name"] for column in inspect(engine).get_columns("signals")} >= {
        "research_score", "research_score_version", "research_score_weights"}
    engine.dispose()
