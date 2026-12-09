"""Tests for agent-multi-model-router.

Covers routing decisions, cost maths, stats, and the log round-trip.
No network, no model calls.
"""

import json
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import router  # noqa: E402


@pytest.fixture()
def config():
    return router.default_config()


def test_easy_task_goes_cheap(config):
    difficulty, _ = router.score_task("fix the typo in the README", config)
    assert difficulty == "easy"
    assert router.pick_model(difficulty, config) == "cheap"


def test_hard_keyword_goes_strong(config):
    difficulty, reasons = router.score_task(
        "refactor the auth module to fix the race condition", config
    )
    assert difficulty == "hard"
    assert router.pick_model(difficulty, config) == "strong"
    assert any("refactor" in r for r in reasons)


def test_hard_beats_easy_when_both_match(config):
    difficulty, _ = router.score_task(
        "debug the production incident and fix the typo in the log message",
        config,
    )
    assert difficulty == "hard"


def test_long_task_goes_strong(config):
    task = " ".join(["word"] * 45)
    difficulty, _ = router.score_task(task, config)
    assert difficulty == "hard"


def test_plain_task_uses_default(config):
    difficulty, _ = router.score_task("add a new endpoint for user profiles", config)
    assert difficulty == "medium"
    assert router.pick_model(difficulty, config) == "cheap"


def test_cost_maths(config):
    # 1,000,000 tokens, half in / half out, strong model: 0.5*3 + 0.5*15 = 9.0
    assert router.estimate_cost("strong", 1_000_000, config) == 9.0
    # cheap model: 0.5*0.25 + 0.5*1.25 = 0.75
    assert router.estimate_cost("cheap", 1_000_000, config) == 0.75
    assert router.estimate_cost("cheap", 0, config) == 0.0


def test_route_logs_and_saves(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config, str(log))
    assert record["model_key"] == "cheap"
    assert record["saved_vs_strong_usd"] > 0
    saved = router.read_log(str(log))
    assert len(saved) == 1
    assert saved[0]["task"] == "fix the typo in the README"


def test_override_forces_strong_for_easy_task(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), override="strong")
    # Easy task by scoring, but the override forces the strong model.
    assert record["difficulty"] == "easy"
    assert record["model_key"] == "strong"
    assert record["override"] is True
    saved = router.read_log(str(log))
    assert len(saved) == 1
    assert saved[0]["override"] is True
    assert saved[0]["model_key"] == "strong"


def test_override_cheap_for_hard_task(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("refactor the auth module", 2000, config,
                          str(log), override="cheap")
    assert record["difficulty"] == "hard"
    assert record["model_key"] == "cheap"
    assert record["override"] is True


def test_no_override_is_not_flagged(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config, str(log))
    assert "override" not in record


def test_bad_override_rejected(tmp_path, config):
    with pytest.raises(ValueError):
        router.route("fix the typo in the README", 2000, config,
                     str(tmp_path / "log.jsonl"), override="medium")


def test_cli_override(tmp_path):
    log = tmp_path / "log.jsonl"
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), "route",
         "--task", "fix the typo in the README", "--tokens", "2000",
         "--override", "strong", "--log", str(log)],
        capture_output=True, text=True, cwd=here, check=True,
    )
    assert "strong-model" in out.stdout
    assert "overridden" in out.stdout
    saved = router.read_log(str(log))
    assert saved[0]["override"] is True


def test_dry_run_writes_nothing(tmp_path, config):
    log = tmp_path / "log.jsonl"
    router.route("fix the typo in the README", 2000, config, str(log))
    before = log.read_text(encoding="utf-8")
    record = router.route("refactor the auth module", 2000, config,
                          str(log), dry_run=True)
    # The decision is still computed and returned...
    assert record["model_key"] == "strong"
    assert record["dry_run"] is True
    # ...but the log file is byte-for-byte unchanged.
    assert log.read_text(encoding="utf-8") == before
    assert len(router.read_log(str(log))) == 1


def test_cli_dry_run(tmp_path):
    log = tmp_path / "log.jsonl"
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), "route",
         "--task", "fix the typo in the README", "--tokens", "2000",
         "--dry-run", "--log", str(log)],
        capture_output=True, text=True, cwd=here, check=True,
    )
    assert "cheap-model" in out.stdout
    assert "dry run: decision not logged" in out.stdout
    assert "logged to" not in out.stdout
    assert not log.exists()


def test_dry_run_with_override(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), override="strong", dry_run=True)
    assert record["model_key"] == "strong"
    assert record["override"] is True
    assert not log.exists()


def test_stats_counts_savings(tmp_path, config):
    log = tmp_path / "log.jsonl"
    router.route("fix the typo in the README", 1_000_000, config, str(log))
    router.route("refactor the auth module", 1_000_000, config, str(log))
    summary = router.summarise(router.read_log(str(log)))
    assert summary["tasks"] == 2
    assert summary["by_model"]["cheap-model"] == 1
    assert summary["by_model"]["strong-model"] == 1
    # one cheap task saved 9.0 - 0.75 = 8.25; the strong task saved 0
    assert summary["estimated_saved_vs_all_strong_usd"] == 8.25


def test_missing_config_falls_back_to_defaults(tmp_path):
    config = router.load_config(str(tmp_path / "nope.json"))
    assert config["models"]["cheap"]["name"] == "cheap-model"


def test_bad_config_rejected():
    with pytest.raises(ValueError):
        router.validate_config({"models": {"cheap": {}}})


def test_cli_route_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), "route",
         "--task", "fix the typo in the README", "--tokens", "2000",
         "--log", str(log)],
        capture_output=True, text=True, cwd=here, check=True,
    )
    assert "cheap-model" in out.stdout
    out = subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), "stats",
         "--log", str(log)],
        capture_output=True, text=True, cwd=here, check=True,
    )
    assert "tasks routed: 1" in out.stdout


def test_empty_log_stats(tmp_path):
    summary = router.summarise(router.read_log(str(tmp_path / "nope.jsonl")))
    assert summary["tasks"] == 0
    assert summary["estimated_saved_vs_all_strong_usd"] == 0.0
