"""Alembic environment: connects migrations to the application's database."""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine

from codesearch.config import get_settings

if context.config.config_file_name is not None:
    fileConfig(context.config.config_file_name)

# Tables are written by hand in the migrations rather than generated from
# models, so there is no metadata to compare against.
target_metadata = None


def run_migrations() -> None:
    engine = create_engine(get_settings().database_url)
    try:
        with engine.connect() as connection:
            context.configure(connection=connection, target_metadata=target_metadata)
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


if context.is_offline_mode():
    raise SystemExit("offline mode is not supported; run against a database")
run_migrations()
