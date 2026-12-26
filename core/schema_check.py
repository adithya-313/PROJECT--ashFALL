# File: core/schema_check.py
# Purpose: Stops a service that would run on a database with missing tables or columns (Level 24a).
"""
A migration is a numbered .sql file in migrations/ that changes the database, for example adds a column. The script
scripts/run_migrations.py applies them and writes each file name into the table schema_migrations.

Until now a service started on any database. A missing column then showed itself hours later as an error on somebody's
payment. Now the API, the outbox relay and the live pipeline compare the two lists when they start, and refuse with
the command that repairs it. They never apply migrations themselves: changing a database is the operator's decision.
"""

from pathlib import Path
from typing import Any

__all__ = ["DatabaseNotMigratedError", "MIGRATIONS_DIR", "missing_migrations", "require_migrated_database"]

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"


class DatabaseNotMigratedError(RuntimeError):
    """The database lacks migrations that this code needs. The message names them and the command to run."""


async def missing_migrations(connection: Any, migrations_dir: Path = MIGRATIONS_DIR) -> list[str]:
    """
    Lists the migration files that were never applied to this database, in order. An empty list means "all applied".

    Example: files 0001 to 0028 exist and the table names 0001 to 0026 -> the names of 0027 and 0028.
    Raises FileNotFoundError when the folder holds no migration at all. Without that check a badly built image would
    find "nothing missing" and start on any database.
    """
    needed = sorted(path.name for path in migrations_dir.glob("*.sql"))
    if not needed:
        raise FileNotFoundError(f"no migration files in {migrations_dir}; the database cannot be checked")
    # to_regclass gives NULL instead of an error when the table does not exist, as in a brand-new database.
    if await connection.fetchval("SELECT to_regclass('schema_migrations')") is None:
        return needed
    rows = await connection.fetch("SELECT filename FROM schema_migrations")
    applied = {row["filename"] for row in rows}
    return [name for name in needed if name not in applied]


async def require_migrated_database(connection: Any, migrations_dir: Path = MIGRATIONS_DIR) -> None:
    """
    Returns when every migration was applied, otherwise raises DatabaseNotMigratedError. Reads only.

    A database that is ahead (it knows migrations this code does not) is accepted, so that an older service can still
    run while a newer one is being rolled out.
    """
    missing = await missing_migrations(connection, migrations_dir)
    if missing:
        raise DatabaseNotMigratedError(
            f"the database is missing {len(missing)} migration(s), from {missing[0]} to {missing[-1]}. "
            "Run this in the project folder, then start again: python scripts/run_migrations.py "
            "(outside Docker, DATABASE_URL must point at localhost)"
        )
