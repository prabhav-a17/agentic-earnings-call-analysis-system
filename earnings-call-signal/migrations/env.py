"""Alembic environment bound to project configuration and SQLAlchemy models."""

from logging.config import fileConfig
from pathlib import Path
import sys

from alembic import context
from sqlalchemy import engine_from_config, pool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.config import load_config
from earnings_signal.models import Base

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

project_config = load_config(ROOT / "configs/signal_config.yaml")
database_url = config.attributes.get("database_url", project_config.paths.database_url)
if database_url.startswith("sqlite:///./"):
    database_url = "sqlite:///" + str(ROOT / database_url.removeprefix("sqlite:///./"))
elif database_url.startswith("sqlite:///") and not database_url.startswith("sqlite:////"):
    database_url = "sqlite:///" + str(ROOT / database_url.removeprefix("sqlite:///"))
config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    context.configure(url=database_url, target_metadata=target_metadata,
                      literal_binds=True, dialect_opts={"paramstyle": "named"},
                      compare_type=True, render_as_batch=database_url.startswith("sqlite:"))
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.", poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata,
                          compare_type=True, render_as_batch=connection.dialect.name == "sqlite")
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
