"""Infra smoke checks: one Redpanda produce/consume and one pgvector query.

Talks to the compose stack with `docker compose exec` so Step 1 does not
depend on Python Kafka/Postgres clients. Prints PASS/FAIL for each check.
"""
from __future__ import annotations

import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOPIC = "raw-events"
COMPOSE_TIMEOUT_S = 120
CONSUME_TIMEOUT_S = 15
CONSUME_POLL_S = 3


def run_cmd(
    args: list[str],
    *,
    input_text: str | None = None,
    timeout: float | None = 30,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=ROOT,
        input=input_text,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def compose(*args: str, input_text: str | None = None, timeout: float | None = 30):
    return run_cmd(["docker", "compose", *args], input_text=input_text, timeout=timeout)


def ensure_stack() -> tuple[bool, str]:
    result = compose("up", "-d", "--wait", timeout=COMPOSE_TIMEOUT_S)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "docker compose up failed").strip()
        return False, detail
    return True, ""


def ensure_topic() -> tuple[bool, str]:
    listed = compose(
        "exec", "-T", "redpanda",
        "rpk", "topic", "list", "--brokers", "localhost:9092",
    )
    if listed.returncode != 0:
        return False, (listed.stderr or listed.stdout or "rpk topic list failed").strip()
    names = {line.split()[0] for line in listed.stdout.splitlines() if line.strip()}
    if TOPIC in names:
        return True, ""
    created = compose(
        "exec", "-T", "redpanda",
        "rpk", "topic", "create", TOPIC, "--brokers", "localhost:9092",
    )
    if created.returncode != 0:
        return False, (created.stderr or created.stdout or "rpk topic create failed").strip()
    return True, ""


def check_produce(token: str) -> tuple[bool, str]:
    produced = compose(
        "exec", "-T", "redpanda",
        "rpk", "topic", "produce", TOPIC, "--brokers", "localhost:9092", "-f", "%v\\n",
        input_text=token + "\n",
    )
    if produced.returncode != 0:
        return False, (produced.stderr or produced.stdout or "produce failed").strip()
    return True, ""


def _consume_once(timeout: float) -> tuple[list[str], str]:
    try:
        consumed = compose(
            "exec", "-T", "redpanda",
            "rpk", "topic", "consume", TOPIC,
            "--brokers", "localhost:9092",
            "--offset", "start",
            "-f", "%v\\n",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode()
        values = [line.strip() for line in stdout.splitlines() if line.strip()]
        return values, "consume timed out"
    values = [line.strip() for line in consumed.stdout.splitlines() if line.strip()]
    if consumed.returncode != 0:
        return values, (consumed.stderr or consumed.stdout or "consume failed").strip()
    return values, ""


def check_consume(token: str) -> tuple[bool, str]:
    deadline = time.monotonic() + CONSUME_TIMEOUT_S
    last_detail = "message not consumed"
    while time.monotonic() < deadline:
        remaining = max(1.0, min(CONSUME_POLL_S, deadline - time.monotonic()))
        values, detail = _consume_once(remaining)
        if token in values:
            return True, ""
        if detail:
            last_detail = detail
        time.sleep(0.5)
    return False, last_detail


def check_pgvector() -> tuple[bool, str]:
    queried = compose(
        "exec", "-T", "postgres",
        "psql", "-U", "streamgraph", "-d", "streamgraph",
        "-tAc",
        "SELECT extversion FROM pg_extension WHERE extname = 'vector';"
        "SELECT '[1,0,0]'::vector <-> '[0,1,0]'::vector;",
    )
    if queried.returncode != 0:
        return False, (queried.stderr or queried.stdout or "pgvector query failed").strip()
    lines = [line.strip() for line in queried.stdout.splitlines() if line.strip()]
    if len(lines) < 2:
        return False, f"unexpected pgvector output: {queried.stdout!r}"
    try:
        distance = float(lines[-1])
    except ValueError:
        return False, f"non-numeric distance: {lines[-1]!r}"
    if distance <= 0:
        return False, f"expected positive L2 distance, got {distance}"
    return True, ""


def report(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    suffix = f" ({detail})" if detail and not ok else ""
    print(f"{name}: {status}{suffix}")


def main() -> int:
    stack_ok, stack_detail = ensure_stack()
    if not stack_ok:
        report("produce", False, stack_detail)
        report("consume", False, "stack did not become healthy")
        report("pgvector", False, "stack did not become healthy")
        return 1

    topic_ok, topic_detail = ensure_topic()
    token = f"smoke-{uuid.uuid4()}"

    produce_ok, produce_detail = (False, topic_detail) if not topic_ok else check_produce(token)
    report("produce", produce_ok, produce_detail)

    if produce_ok:
        consume_ok, consume_detail = check_consume(token)
    else:
        consume_ok, consume_detail = False, "skipped because produce failed"
    report("consume", consume_ok, consume_detail)

    pg_ok, pg_detail = check_pgvector()
    report("pgvector", pg_ok, pg_detail)

    return 0 if produce_ok and consume_ok and pg_ok else 1


if __name__ == "__main__":
    sys.exit(main())
