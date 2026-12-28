"""Config invariants for the local Docker stack. No invented runtime numbers."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(name: str) -> str:
    return (ROOT / name).read_text()


def test_compose_caps_memory_and_uses_pgvector():
    compose = _read("docker-compose.yml")
    assert "mem_limit: 768m" in compose
    assert "mem_limit: 512m" in compose
    assert "pgvector/pgvector:pg16" in compose
    assert "healthcheck:" in compose
    assert "--memory=512M" in compose


def test_env_example_password_matches_compose():
    compose = _read("docker-compose.yml")
    env_example = _read(".env.example")
    assert "POSTGRES_PASSWORD: streamgraph-local-only" in compose
    assert "postgresql://streamgraph:streamgraph-local-only@localhost:5432/streamgraph" in env_example
    assert "GENERATOR_BACKEND=mock" in env_example


def test_makefile_has_smoke_target():
    makefile = _read("Makefile")
    assert "smoke:" in makefile
    assert "python3 -m src.smoke" in makefile


def test_init_sql_enables_pgvector():
    init_sql = _read("db/init.sql")
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in init_sql
    assert "embedding   vector(384)" in init_sql
