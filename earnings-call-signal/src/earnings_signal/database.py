"""Database setup. SQLite is the local default; models use portable SQLAlchemy types."""

from sqlalchemy import create_engine, Engine
from sqlalchemy.orm import Session, sessionmaker

from earnings_signal.models import Base


def create_db_engine(url: str) -> Engine:
    return create_engine(url, future=True)


def session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def create_schema(engine: Engine) -> None:
    Base.metadata.create_all(engine)
