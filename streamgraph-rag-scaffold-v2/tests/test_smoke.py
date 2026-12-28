"""Unit tests for smoke PASS/FAIL reporting. Docker is not required."""
from __future__ import annotations

import subprocess
from unittest.mock import patch

from src import smoke


def _completed(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def test_report_prints_pass_and_fail(capsys):
    smoke.report("produce", True)
    smoke.report("consume", False, "timed out")
    out = capsys.readouterr().out
    assert "produce: PASS" in out
    assert "consume: FAIL (timed out)" in out


def test_check_produce_fails_on_nonzero_exit():
    with patch.object(smoke, "compose", return_value=_completed(1, stderr="broker down")):
        ok, detail = smoke.check_produce("smoke-token")
    assert ok is False
    assert "broker down" in detail


def test_check_produce_passes_on_zero_exit():
    with patch.object(smoke, "compose", return_value=_completed(0, stdout="Produced")):
        ok, detail = smoke.check_produce("smoke-token")
    assert ok is True
    assert detail == ""


def test_check_consume_passes_when_token_is_in_output():
    with patch.object(smoke, "compose", return_value=_completed(0, stdout="other\nsmoke-token\n")):
        ok, detail = smoke.check_consume("smoke-token")
    assert ok is True
    assert detail == ""


def test_check_consume_fails_when_token_never_appears():
    with patch.object(smoke, "compose", return_value=_completed(0, stdout="other\n")):
        with patch.object(smoke, "CONSUME_TIMEOUT_S", 0):
            ok, detail = smoke.check_consume("smoke-token")
    assert ok is False
    assert detail


def test_check_pgvector_passes_on_extension_and_distance():
    with patch.object(smoke, "compose", return_value=_completed(0, stdout="1.0.0\n1.41421356237\n")):
        ok, detail = smoke.check_pgvector()
    assert ok is True
    assert detail == ""


def test_check_pgvector_fails_when_query_errors():
    with patch.object(smoke, "compose", return_value=_completed(1, stderr="type vector does not exist")):
        ok, detail = smoke.check_pgvector()
    assert ok is False
    assert "vector" in detail


def test_main_prints_fail_when_stack_is_down(capsys):
    with patch.object(smoke, "ensure_stack", return_value=(False, "docker not running")):
        code = smoke.main()
    out = capsys.readouterr().out
    assert code == 1
    assert "produce: FAIL" in out
    assert "consume: FAIL" in out
    assert "pgvector: FAIL" in out


def test_main_returns_zero_when_all_checks_pass(capsys):
    with patch.object(smoke, "ensure_stack", return_value=(True, "")), \
         patch.object(smoke, "ensure_topic", return_value=(True, "")), \
         patch.object(smoke, "check_produce", return_value=(True, "")), \
         patch.object(smoke, "check_consume", return_value=(True, "")), \
         patch.object(smoke, "check_pgvector", return_value=(True, "")):
        code = smoke.main()
    out = capsys.readouterr().out
    assert code == 0
    assert out.splitlines() == ["produce: PASS", "consume: PASS", "pgvector: PASS"]
