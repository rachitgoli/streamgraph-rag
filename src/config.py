"""Local defaults shared by the processor and the API."""
import os

DEFAULT_DATABASE_URL = "postgresql://streamgraph:streamgraph-local-only@localhost:5432/streamgraph"


def database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)
