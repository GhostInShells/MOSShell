"""MessageBox implementation — the project-layer assembly of the message plane."""

from .sqlite_store import SCHEMA_VERSION, SqliteMessageStore

__all__ = ["SCHEMA_VERSION", "SqliteMessageStore"]
