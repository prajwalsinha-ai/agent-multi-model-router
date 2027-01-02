"""Tests for agent-multi-model-router.

Covers routing decisions, cost maths, stats, and the log round-trip.
No network, no model calls.
"""

import csv
import io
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


def test_plain_task_uses_medium_model(config):
    difficulty, _ = router.score_task("add a new endpoint for user profiles", config)
    assert difficulty == "medium"
    assert router.pick_model(difficulty, config) == "medium"


def test_medium_keyword_goes_medium(config):
    difficulty, reasons = router.score_task(
        "review the user guide for accuracy", config
    )
    assert difficulty == "medium"
    assert router.pick_model(difficulty, config) == "medium"
    assert any("medium keyword: review" in r for r in reasons)


def test_medium_keyword_not_pushed_strong_by_length(config):
    # 46 words, well over the 40-word long-task limit, but the medium
    # keyword caps it at the medium model, never the strong one.
    task = "review " + " ".join(["word"] * 45)
    difficulty, reasons = router.score_task(task, config)
    assert difficulty == "medium"
    assert router.pick_model(difficulty, config) == "medium"
    assert any("medium keyword: review" in r for r in reasons)
    assert any("long task" in r for r in reasons)


def test_hard_keyword_beats_medium(config):
    difficulty, _ = router.score_task(
        "review the security fix before release", config
    )
    assert difficulty == "hard"
    assert router.pick_model(difficulty, config) == "strong"


def test_cli_medium_keyword(tmp_path):
    log = tmp_path / "log.jsonl"
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), "route",
         "--task", "review the user guide for accuracy", "--tokens", "2000",
         "--log", str(log)],
        capture_output=True, text=True, cwd=here, check=True,
    )
    assert "medium (medium keyword: review)" in out.stdout
    assert "medium-model" in out.stdout
    saved = router.read_log(str(log))
    assert saved[0]["difficulty"] == "medium"


def test_default_config_has_medium_model(config):
    medium = config["models"]["medium"]
    assert medium["name"] == "medium-model"
    # Mid-priced: dearer than cheap, cheaper than strong, both ways.
    assert (
        config["models"]["cheap"]["price_per_1m_input_usd"]
        < medium["price_per_1m_input_usd"]
        < config["models"]["strong"]["price_per_1m_input_usd"]
    )
    assert (
        config["models"]["cheap"]["price_per_1m_output_usd"]
        < medium["price_per_1m_output_usd"]
        < config["models"]["strong"]["price_per_1m_output_usd"]
    )


def test_medium_cost_maths(config):
    # 1,000,000 tokens, half in / half out, medium model: 0.5*1 + 0.5*5 = 3.0
    assert router.estimate_cost("medium", 1_000_000, config) == 3.0


def test_medium_falls_back_to_default_without_medium_model(config):
    # A config with no medium model keeps the old behaviour: medium
    # tasks use the default model.
    config = dict(config)
    config["models"] = {
        k: v for k, v in config["models"].items() if k != "medium"
    }
    difficulty, _ = router.score_task("review the user guide", config)
    assert difficulty == "medium"
    assert router.pick_model(difficulty, config) == "cheap"


def test_override_medium_for_easy_task(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), override="medium")
    assert record["difficulty"] == "easy"
    assert record["model_key"] == "medium"
    assert record["override"] is True


def test_override_medium_rejected_without_medium_model(tmp_path, config):
    config = dict(config)
    config["models"] = {
        k: v for k, v in config["models"].items() if k != "medium"
    }
    with pytest.raises(ValueError):
        router.route("fix the typo in the README", 2000, config,
                     str(tmp_path / "log.jsonl"), override="medium")


def test_cli_override_medium(tmp_path):
    log = tmp_path / "log.jsonl"
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), "route",
         "--task", "fix the typo in the README", "--tokens", "2000",
         "--override", "medium", "--log", str(log)],
        capture_output=True, text=True, cwd=here, check=True,
    )
    assert "medium-model" in out.stdout
    assert "overridden" in out.stdout
    saved = router.read_log(str(log))
    assert saved[0]["model_key"] == "medium"


def test_cost_maths(config):
    # 1,000,000 tokens, half in / half out, strong model: the
    # assumed 500k input passes its 200k long-context threshold,
    # so 0.5*3*2 + 0.5*15*1.5 = 14.25
    assert router.estimate_cost("strong", 1_000_000, config) == 14.25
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
                     str(tmp_path / "log.jsonl"), override="huge")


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
    # one cheap task saved 14.25 - 0.75 = 13.5 (the strong
    # baseline pays its long-context cliff); the strong task saved 0
    assert summary["estimated_saved_vs_all_strong_usd"] == 13.5


def test_stats_breaks_down_spend_by_model(tmp_path, config):
    log = tmp_path / "log.jsonl"
    router.route("fix the typo in the README", 1_000_000, config, str(log))
    router.route("refactor the auth module", 1_000_000, config, str(log))
    router.route("fix the typo in the changelog", 2_000_000, config, str(log))
    summary = router.summarise(router.read_log(str(log)))
    # cheap: 0.75 on 1M tokens + 1.50 on 2M = 2.25; strong: 14.25
    # on 1M (long-context cliff on the assumed 500k input)
    assert summary["by_model_spend"] == {
        "cheap-model": 2.25,
        "strong-model": 14.25,
    }
    assert summary["by_model_tokens"] == {
        "cheap-model": 3_000_000,
        "strong-model": 1_000_000,
    }


def test_stats_empty_log_has_no_spend_breakdown():
    summary = router.summarise([])
    assert summary["by_model_spend"] == {}
    assert summary["by_model_tokens"] == {}


def test_cli_stats_shows_spend_by_model(tmp_path):
    log = tmp_path / "log.jsonl"
    here = os.path.dirname(os.path.abspath(__file__))
    rows = [
        {
            "timestamp": "2026-12-07T10:00:00+00:00",
            "task": "fix the typo in the README",
            "difficulty": "easy",
            "reasons": ["easy keyword: typo"],
            "model": "cheap-model",
            "model_key": "cheap",
            "tokens": 1_000_000,
            "estimated_cost_usd": 0.75,
            "saved_vs_strong_usd": 8.25,
        },
        {
            "timestamp": "2026-12-07T11:00:00+00:00",
            "task": "refactor the auth module",
            "difficulty": "hard",
            "reasons": ["hard keyword: refactor"],
            "model": "strong-model",
            "model_key": "strong",
            "tokens": 1_000_000,
            "estimated_cost_usd": 9.0,
            "saved_vs_strong_usd": 0.0,
        },
    ]
    log.write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    out = subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), "stats",
         "--log", str(log)],
        capture_output=True, text=True, cwd=here, check=True,
    )
    assert "spend by model:" in out.stdout
    assert "cheap-model: $0.7500 (1000000 tokens)" in out.stdout
    assert "strong-model: $9.0000 (1000000 tokens)" in out.stdout


def test_weekly_summary_groups_by_iso_week():
    # 2026-12-07 is a Monday in ISO week 50; 2026-11-30 is the Monday
    # of week 49. Two tasks in week 50, one in week 49.
    records = [
        {
            "timestamp": "2026-12-07T10:00:00+00:00",
            "model": "cheap-model",
            "estimated_cost_usd": 0.75,
            "saved_vs_strong_usd": 8.25,
        },
        {
            "timestamp": "2026-12-08T11:00:00+00:00",
            "model": "strong-model",
            "estimated_cost_usd": 9.0,
            "saved_vs_strong_usd": 0.0,
        },
        {
            "timestamp": "2026-11-30T09:00:00+00:00",
            "model": "cheap-model",
            "estimated_cost_usd": 0.75,
            "saved_vs_strong_usd": 8.25,
        },
    ]
    summary = router.summarise(records)
    assert summary["tasks"] == 3
    assert len(summary["by_week"]) == 2
    week50 = summary["by_week"]["2026-W50"]
    assert week50["tasks"] == 2
    assert week50["by_model"] == {"cheap-model": 1, "strong-model": 1}
    assert week50["estimated_spent_usd"] == 9.75
    assert week50["estimated_saved_vs_all_strong_usd"] == 8.25
    week49 = summary["by_week"]["2026-W49"]
    assert week49["tasks"] == 1
    assert week49["by_model"] == {"cheap-model": 1}
    assert week49["estimated_saved_vs_all_strong_usd"] == 8.25


def test_cli_stats_shows_weekly_breakdown(tmp_path):
    log = tmp_path / "log.jsonl"
    here = os.path.dirname(os.path.abspath(__file__))
    rows = [
        {
            "timestamp": "2026-12-07T10:00:00+00:00",
            "task": "fix the typo in the README",
            "difficulty": "easy",
            "reasons": ["easy keyword: typo"],
            "model": "cheap-model",
            "model_key": "cheap",
            "tokens": 1_000_000,
            "estimated_cost_usd": 0.75,
            "saved_vs_strong_usd": 8.25,
        },
        {
            "timestamp": "2026-11-30T09:00:00+00:00",
            "task": "fix the typo in the changelog",
            "difficulty": "easy",
            "reasons": ["easy keyword: typo"],
            "model": "cheap-model",
            "model_key": "cheap",
            "tokens": 1_000_000,
            "estimated_cost_usd": 0.75,
            "saved_vs_strong_usd": 8.25,
        },
    ]
    log.write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    out = subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), "stats",
         "--log", str(log)],
        capture_output=True, text=True, cwd=here, check=True,
    )
    assert "weekly breakdown:" in out.stdout
    assert "2026-W50: 1 tasks" in out.stdout
    assert "2026-W49: 1 tasks" in out.stdout


def test_export_csv_round_trips_log_rows(tmp_path, config):
    log = tmp_path / "log.jsonl"
    router.route("fix the typo in the README, again", 1_000_000, config, str(log))
    router.route("refactor the auth module", 1_000_000, config, str(log))
    original = router.read_log(str(log))

    buf = io.StringIO()
    router.export_csv(original, buf)
    buf.seek(0)
    rows = list(csv.DictReader(buf))
    assert len(rows) == 2
    assert rows[0]["task"] == "fix the typo in the README, again"
    assert rows[0]["difficulty"] == "easy"
    assert rows[0]["model"] == "cheap-model"
    assert rows[0]["tokens"] == "1000000"
    assert rows[0]["cost"] == "0.75"
    assert rows[0]["saved"] == "13.5"
    assert rows[1]["task"] == "refactor the auth module"
    assert rows[1]["difficulty"] == "hard"
    assert rows[1]["model"] == "strong-model"
    assert rows[1]["saved"] == "0.0"
    # Every column of every row matches the source record.
    for row, record in zip(rows, original):
        assert row["timestamp"] == record["timestamp"]
        assert row["task"] == record["task"]
        assert row["difficulty"] == record["difficulty"]
        assert row["model"] == record["model"]
        assert int(row["tokens"]) == record["tokens"]
        assert float(row["cost"]) == record["estimated_cost_usd"]
        assert float(row["saved"]) == record["saved_vs_strong_usd"]


def test_cli_export_csv(tmp_path):
    log = tmp_path / "log.jsonl"
    out_csv = tmp_path / "log.csv"
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), "route",
         "--task", "fix the typo in the README", "--tokens", "2000",
         "--log", str(log)],
        capture_output=True, text=True, cwd=here, check=True,
    )
    out = subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), "export",
         "--format", "csv", "--log", str(log), "--out", str(out_csv)],
        capture_output=True, text=True, cwd=here, check=True,
    )
    assert "exported 1 tasks" in out.stdout
    rows = list(csv.DictReader(out_csv.open(encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["task"] == "fix the typo in the README"
    assert rows[0]["model"] == "cheap-model"


def test_default_config_has_no_budget_cap(config):
    # No cap unless the user sets one: existing behaviour is unchanged.
    assert config["monthly_budget_usd"] is None


def test_bad_budget_rejected():
    config = router.default_config()
    config["monthly_budget_usd"] = -5
    with pytest.raises(ValueError):
        router.validate_config(config)


def test_month_spent_counts_current_month_only():
    from datetime import timedelta

    now = router.datetime.now(router.timezone.utc)
    this_month = now.strftime("%Y-%m-15T10:00:00+00:00")
    last_month = (
        (now.replace(day=1) - timedelta(days=1))
        .strftime("%Y-%m-15T10:00:00+00:00")
    )
    records = [
        {"timestamp": this_month, "estimated_cost_usd": 0.75},
        {"timestamp": this_month, "estimated_cost_usd": 0.25},
        {"timestamp": last_month, "estimated_cost_usd": 9.0},
        {"timestamp": "not-a-date", "estimated_cost_usd": 5.0},
    ]
    assert router.month_spent(records, now) == 1.0


def test_route_refused_when_task_would_pass_budget(tmp_path, config):
    log = tmp_path / "log.jsonl"
    config = dict(config)
    config["monthly_budget_usd"] = 1.0
    # One cheap 1M-token task costs 0.75 and fits under the $1 cap.
    router.route("fix the typo in the README", 1_000_000, config, str(log))
    # A strong 1M-token task costs 9.0: 0.75 + 9.0 passes the cap.
    with pytest.raises(ValueError, match="monthly budget exceeded"):
        router.route("refactor the auth module", 1_000_000, config, str(log))
    # The refused task was never logged.
    assert len(router.read_log(str(log))) == 1


def test_route_refused_when_budget_already_spent(tmp_path, config):
    log = tmp_path / "log.jsonl"
    config = dict(config)
    config["monthly_budget_usd"] = 0.5
    now = router.datetime.now(router.timezone.utc).isoformat()
    log.write_text(
        json.dumps(
            {
                "timestamp": now,
                "task": "fix the typo in the README",
                "difficulty": "easy",
                "reasons": ["easy keyword: typo"],
                "model": "cheap-model",
                "model_key": "cheap",
                "tokens": 1_000_000,
                "estimated_cost_usd": 0.75,
                "saved_vs_strong_usd": 8.25,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="monthly budget exceeded"):
        router.route("fix the typo in the README", 2000, config, str(log))
    assert len(router.read_log(str(log))) == 1


def test_budget_warning_at_80_percent(tmp_path, config):
    log = tmp_path / "log.jsonl"
    config = dict(config)
    config["monthly_budget_usd"] = 0.75
    # A cheap 1M-token task costs exactly 0.75: 100% of the cap, so it
    # is allowed but flagged.
    record = router.route("fix the typo in the README", 1_000_000, config,
                          str(log))
    assert record["budget_warning"] == "monthly budget 100% used: $0.7500 of $0.75"
    assert len(router.read_log(str(log))) == 1


def test_no_budget_warning_below_80_percent(tmp_path, config):
    log = tmp_path / "log.jsonl"
    config = dict(config)
    config["monthly_budget_usd"] = 1.0
    record = router.route("fix the typo in the README", 1_000_000, config,
                          str(log))
    # 0.75 of a $1 cap is 75%: under the warning line.
    assert "budget_warning" not in record


def test_dry_run_bypasses_budget_cap(tmp_path, config):
    log = tmp_path / "log.jsonl"
    config = dict(config)
    config["monthly_budget_usd"] = 0.01
    # A strong 1M-token task costs 9.0, far past the cap, but a dry
    # run spends nothing, so it is still decided and never logged.
    record = router.route("refactor the auth module", 1_000_000, config,
                          str(log), dry_run=True)
    assert record["model_key"] == "strong"
    assert not log.exists()


def test_cli_route_refused_over_budget(tmp_path):
    log = tmp_path / "log.jsonl"
    cfg = tmp_path / "router.json"
    config = router.default_config()
    config["monthly_budget_usd"] = 0.5
    cfg.write_text(json.dumps(config), encoding="utf-8")
    now = router.datetime.now(router.timezone.utc).isoformat()
    log.write_text(
        json.dumps(
            {
                "timestamp": now,
                "task": "fix the typo in the README",
                "difficulty": "easy",
                "reasons": ["easy keyword: typo"],
                "model": "cheap-model",
                "model_key": "cheap",
                "tokens": 1_000_000,
                "estimated_cost_usd": 0.75,
                "saved_vs_strong_usd": 8.25,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), "route",
         "--task", "fix the typo in the README", "--tokens", "2000",
         "--config", str(cfg), "--log", str(log)],
        capture_output=True, text=True, cwd=here,
    )
    assert out.returncode != 0
    assert "monthly budget exceeded" in out.stderr
    assert "Traceback" not in out.stderr
    assert len(router.read_log(str(log))) == 1


def test_cli_stats_shows_monthly_budget(tmp_path):
    log = tmp_path / "log.jsonl"
    cfg = tmp_path / "router.json"
    config = router.default_config()
    config["monthly_budget_usd"] = 10.0
    cfg.write_text(json.dumps(config), encoding="utf-8")
    router.route("fix the typo in the README", 1_000_000, config, str(log))
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), "stats",
         "--config", str(cfg), "--log", str(log)],
        capture_output=True, text=True, cwd=here, check=True,
    )
    assert "monthly budget: $0.7500 of $10.00 (8% used)" in out.stdout


def test_no_token_cap_by_default(config):
    # No cap unless the user sets one: existing behaviour is unchanged.
    assert config["max_tokens_per_request"] is None


def test_bad_token_cap_rejected():
    for bad in (0, -5, "1000", 1.5, True):
        config = router.default_config()
        config["max_tokens_per_request"] = bad
        with pytest.raises(ValueError):
            router.validate_config(config)


def test_route_refused_when_tokens_over_cap(tmp_path, config):
    log = tmp_path / "log.jsonl"
    config = dict(config)
    config["max_tokens_per_request"] = 1000
    with pytest.raises(ValueError, match="token cap exceeded"):
        router.route("fix the typo in the README", 1001, config, str(log))
    # The refused task was never logged.
    assert not log.exists()


def test_route_allowed_exactly_at_cap(tmp_path, config):
    log = tmp_path / "log.jsonl"
    config = dict(config)
    config["max_tokens_per_request"] = 2000
    record = router.route("fix the typo in the README", 2000, config,
                          str(log))
    assert record["model_key"] == "cheap"
    assert len(router.read_log(str(log))) == 1


def test_dry_run_bypasses_token_cap(tmp_path, config):
    log = tmp_path / "log.jsonl"
    config = dict(config)
    config["max_tokens_per_request"] = 1000
    # 5000 tokens is far over the cap, but a dry run is planning
    # only, so it is still decided and never logged.
    record = router.route("fix the typo in the README", 5000, config,
                          str(log), dry_run=True)
    assert record["model_key"] == "cheap"
    assert not log.exists()


def test_cli_route_refused_over_token_cap(tmp_path):
    log = tmp_path / "log.jsonl"
    cfg = tmp_path / "router.json"
    config = router.default_config()
    config["max_tokens_per_request"] = 1000
    cfg.write_text(json.dumps(config), encoding="utf-8")
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), "route",
         "--task", "fix the typo in the README", "--tokens", "5000",
         "--config", str(cfg), "--log", str(log)],
        capture_output=True, text=True, cwd=here,
    )
    assert out.returncode != 0
    assert "token cap exceeded" in out.stderr
    assert "Traceback" not in out.stderr
    assert not log.exists()


def test_cli_stats_shows_token_cap(tmp_path):
    log = tmp_path / "log.jsonl"
    cfg = tmp_path / "router.json"
    config = router.default_config()
    config["max_tokens_per_request"] = 100000
    cfg.write_text(json.dumps(config), encoding="utf-8")
    router.route("fix the typo in the README", 2000, config, str(log))
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), "stats",
         "--config", str(cfg), "--log", str(log)],
        capture_output=True, text=True, cwd=here, check=True,
    )
    assert "per-request token cap: 100000 tokens" in out.stdout


def test_read_task_file_skips_blanks_and_comments(tmp_path):
    tasks_file = tmp_path / "tasks.txt"
    tasks_file.write_text(
        "# sprint backlog\n"
        "\n"
        "fix the typo in the README\n"
        "   \n"
        "# refactor later\n"
        "review the user guide\n",
        encoding="utf-8",
    )
    assert router.read_task_file(str(tasks_file)) == [
        "fix the typo in the README",
        "review the user guide",
    ]


def test_read_task_file_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        router.read_task_file(str(tmp_path / "nope.txt"))


def test_route_batch_routes_each_line(tmp_path, config):
    log = tmp_path / "log.jsonl"
    tasks = [
        "fix the typo in the README",
        "review the user guide for accuracy",
        "refactor the auth module",
    ]
    result = router.route_batch(tasks, 2000, config, str(log))
    assert result["failed"] == []
    assert [r["model_key"] for r in result["routed"]] == [
        "cheap", "medium", "strong",
    ]
    assert len(router.read_log(str(log))) == 3


def test_route_batch_dry_run_writes_nothing(tmp_path, config):
    log = tmp_path / "log.jsonl"
    result = router.route_batch(
        ["fix the typo in the README", "refactor the auth module"],
        2000, config, str(log), dry_run=True,
    )
    assert len(result["routed"]) == 2
    assert result["failed"] == []
    assert not log.exists()


def test_route_batch_continues_past_refused_task(tmp_path, config):
    log = tmp_path / "log.jsonl"
    config = dict(config)
    config["monthly_budget_usd"] = 0.75
    # A cheap 1M-token task costs exactly 0.75 and fits the cap; the
    # second task would push spend past it and is refused.
    result = router.route_batch(
        ["fix the typo in the README", "fix the typo in the changelog"],
        1_000_000, config, str(log),
    )
    assert len(result["routed"]) == 1
    assert len(result["failed"]) == 1
    assert "monthly budget exceeded" in result["failed"][0][1]
    # The refused task was never logged.
    assert len(router.read_log(str(log))) == 1


def test_cli_route_batch(tmp_path):
    log = tmp_path / "log.jsonl"
    tasks_file = tmp_path / "tasks.txt"
    tasks_file.write_text(
        "fix the typo in the README\n"
        "# skip this\n"
        "\n"
        "refactor the auth module\n",
        encoding="utf-8",
    )
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), "route-batch",
         "--file", str(tasks_file), "--tokens", "2000",
         "--log", str(log)],
        capture_output=True, text=True, cwd=here, check=True,
    )
    assert "fix the typo in the README -> cheap-model (easy)" in out.stdout
    assert "refactor the auth module -> strong-model (hard)" in out.stdout
    assert "routed: 2 tasks" in out.stdout
    assert "logged to" in out.stdout
    saved = router.read_log(str(log))
    assert len(saved) == 2


def test_cli_route_batch_missing_file(tmp_path):
    log = tmp_path / "log.jsonl"
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), "route-batch",
         "--file", str(tmp_path / "nope.txt"), "--log", str(log)],
        capture_output=True, text=True, cwd=here,
    )
    assert out.returncode != 0
    assert "task file not found" in out.stderr
    assert "Traceback" not in out.stderr
    assert not log.exists()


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


def test_estimate_cost_split_uses_real_split(config):
    # Cheap model, 1800 input + 200 output: 1800*0.25 + 200*1.25
    # per million = 0.00045 + 0.00025 = 0.0007. The old 50/50 split
    # of the same 2000 tokens would give 0.0015, so a split matters.
    assert router.estimate_cost("cheap", 2000, config, 1800, 200) == 0.0007
    assert router.estimate_cost("cheap", 2000, config) == 0.0015
    # Strong model, same split: 1800*3 + 200*15 per million = 0.0084.
    assert router.estimate_cost("strong", 2000, config, 1800, 200) == 0.0084
    # One half on its own counts the other as 0.
    assert router.estimate_cost("cheap", 1000, config, 1000, None) == 0.00025


def test_route_with_split_tokens_logs_split(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 0, config,
                          str(log), input_tokens=1800, output_tokens=200)
    assert record["model_key"] == "cheap"
    assert record["tokens"] == 2000
    assert record["input_tokens"] == 1800
    assert record["output_tokens"] == 200
    assert record["estimated_cost_usd"] == 0.0007
    assert record["saved_vs_strong_usd"] == 0.0077
    saved = router.read_log(str(log))
    assert saved[0]["input_tokens"] == 1800
    assert saved[0]["output_tokens"] == 200


def test_split_and_total_tokens_rejected(tmp_path, config):
    log = tmp_path / "log.jsonl"
    with pytest.raises(ValueError, match="not both"):
        router.route("fix the typo in the README", 2000, config, str(log),
                     input_tokens=1800, output_tokens=200)
    assert not log.exists()


def test_negative_split_tokens_rejected(tmp_path, config):
    log = tmp_path / "log.jsonl"
    with pytest.raises(ValueError, match="must not be negative"):
        router.route("fix the typo in the README", 0, config, str(log),
                     input_tokens=-5)
    assert not log.exists()


def test_token_cap_applies_to_split_total(tmp_path, config):
    log = tmp_path / "log.jsonl"
    config = dict(config)
    config["max_tokens_per_request"] = 1000
    # 600 + 500 = 1100 tokens in total, over the cap.
    with pytest.raises(ValueError, match="token cap exceeded"):
        router.route("fix the typo in the README", 0, config, str(log),
                     input_tokens=600, output_tokens=500)
    assert not log.exists()
    # Exactly at the cap is allowed.
    record = router.route("fix the typo in the README", 0, config,
                          str(log), input_tokens=600, output_tokens=400)
    assert record["tokens"] == 1000


def test_cli_route_with_split_tokens(tmp_path):
    log = tmp_path / "log.jsonl"
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), "route",
         "--task", "fix the typo in the README",
         "--input-tokens", "1800", "--output-tokens", "200",
         "--log", str(log)],
        capture_output=True, text=True, cwd=here, check=True,
    )
    assert "tokens: 1800 in / 200 out" in out.stdout
    assert "estimated cost: $0.0007" in out.stdout
    saved = router.read_log(str(log))
    assert saved[0]["input_tokens"] == 1800
    assert saved[0]["output_tokens"] == 200
    assert saved[0]["tokens"] == 2000


def test_cli_route_rejects_mixed_tokens(tmp_path):
    log = tmp_path / "log.jsonl"
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), "route",
         "--task", "fix the typo in the README", "--tokens", "2000",
         "--input-tokens", "1800", "--log", str(log)],
        capture_output=True, text=True, cwd=here,
    )
    assert out.returncode != 0
    assert "not both" in out.stderr
    assert "Traceback" not in out.stderr
    assert not log.exists()


def test_route_batch_with_split_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    result = router.route_batch(
        ["fix the typo in the README", "refactor the auth module"],
        0, config, str(log), input_tokens=1800, output_tokens=200,
    )
    assert result["failed"] == []
    assert [r["model_key"] for r in result["routed"]] == ["cheap", "strong"]
    assert all(r["input_tokens"] == 1800 for r in result["routed"])
    assert all(r["tokens"] == 2000 for r in result["routed"])
    assert len(router.read_log(str(log))) == 2


def _cli(tmp_path, *argv):
    here = os.path.dirname(os.path.abspath(__file__))
    return subprocess.run(
        [sys.executable, os.path.join(here, "router.py"), *argv],
        capture_output=True, text=True, cwd=here,
    )


def test_cli_route_json(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task", "fix the typo in the README",
               "--tokens", "2000", "--json", "--log", str(log))
    assert out.returncode == 0
    payload = json.loads(out.stdout)
    assert payload["model_key"] == "cheap"
    assert payload["difficulty"] == "easy"
    assert payload["logged"] is True
    assert len(router.read_log(str(log))) == 1


def test_cli_route_json_dry_run_not_logged(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task", "refactor the auth module",
               "--tokens", "8000", "--json", "--dry-run",
               "--log", str(log))
    assert out.returncode == 0
    payload = json.loads(out.stdout)
    assert payload["model_key"] == "strong"
    assert payload["logged"] is False
    assert not log.exists()


def test_cli_stats_json(tmp_path):
    log = tmp_path / "log.jsonl"
    _cli(tmp_path, "route", "--task", "fix the typo in the README",
         "--tokens", "2000", "--log", str(log))
    out = _cli(tmp_path, "stats", "--json", "--log", str(log))
    assert out.returncode == 0
    payload = json.loads(out.stdout)
    assert payload["tasks"] == 1
    assert payload["by_model_spend"] == {"cheap-model": 0.0015}
    assert payload["estimated_spent_usd"] == 0.0015


def test_cli_stats_json_empty_log(tmp_path):
    out = _cli(tmp_path, "stats", "--json",
               "--log", str(tmp_path / "missing.jsonl"))
    assert out.returncode == 0
    payload = json.loads(out.stdout)
    assert payload["tasks"] == 0
    assert payload["by_model"] == {}


def test_fallback_chain_escalates_then_degrades(config):
    assert router.fallback_chain("cheap", config) == [
        "medium-model", "strong-model"]
    assert router.fallback_chain("medium", config) == [
        "strong-model", "cheap-model"]
    assert router.fallback_chain("strong", config) == [
        "medium-model", "cheap-model"]


def test_fallback_chain_without_medium(config):
    config = dict(config)
    config["models"] = {k: v for k, v in config["models"].items()
                        if k != "medium"}
    assert router.fallback_chain("cheap", config) == ["strong-model"]
    assert router.fallback_chain("strong", config) == ["cheap-model"]


def test_route_record_carries_fallback(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log))
    assert record["fallback"] == ["medium-model", "strong-model"]
    assert router.read_log(str(log))[0]["fallback"] == record["fallback"]
    hard = router.route("refactor the auth module", 8000, config,
                        str(log))
    assert hard["fallback"] == ["medium-model", "cheap-model"]


def test_cli_route_prints_fallback(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task", "fix the typo in the README",
               "--tokens", "2000", "--log", str(log))
    assert out.returncode == 0
    assert "fallback: medium-model -> strong-model" in out.stdout
    out = _cli(tmp_path, "route", "--task", "fix the typo in the README",
               "--tokens", "2000", "--json", "--log", str(log))
    assert json.loads(out.stdout)["fallback"] == [
        "medium-model", "strong-model"]


def _with_windows(config, cheap=128_000, medium=200_000, strong=1_000_000):
    for key, window in (("cheap", cheap), ("medium", medium),
                        ("strong", strong)):
        if window is not None:
            config["models"][key]["context_window_tokens"] = window
    return config


def test_context_window_escalates_easy_task(tmp_path, config):
    # An easy task carrying more tokens than the cheap window goes to
    # the cheapest stronger tier that fits, not straight to strong.
    config = _with_windows(config)
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 150_000, config,
                          str(log))
    assert record["difficulty"] == "easy"
    assert record["model"] == "medium-model"
    assert record["context_escalated_from"] == "cheap"
    assert any("context window" in r for r in record["reasons"])
    assert router.read_log(str(log))[0]["model"] == "medium-model"


def test_context_window_skips_tiers_that_do_not_fit(tmp_path, config):
    config = _with_windows(config)
    record = router.route("fix the typo in the README", 500_000, config,
                          str(tmp_path / "log.jsonl"))
    assert record["model"] == "strong-model"
    assert record["context_escalated_from"] == "cheap"


def test_context_window_left_alone_when_it_fits_or_unknown(tmp_path, config):
    log = tmp_path / "log.jsonl"
    # No windows declared: even a huge task routes on difficulty alone.
    record = router.route("fix the typo in the README", 5_000_000, config,
                          str(log))
    assert record["model"] == "cheap-model"
    assert "context_escalated_from" not in record
    # Window declared but the task fits, and unknown tokens (0) too.
    config = _with_windows(config)
    record = router.route("fix the typo in the README", 128_000, config,
                          str(log))
    assert record["model"] == "cheap-model"
    record = router.route("fix the typo in the README", 0, config, str(log))
    assert record["model"] == "cheap-model"


def test_context_window_refuses_when_no_tier_fits(tmp_path, config):
    config = _with_windows(config)
    log = tmp_path / "log.jsonl"
    with pytest.raises(ValueError, match="context window exceeded"):
        router.route("refactor the auth module", 2_000_000, config,
                     str(log))
    assert router.read_log(str(log)) == []


def test_context_window_bad_value_rejected(config):
    config["models"]["cheap"]["context_window_tokens"] = -1
    with pytest.raises(ValueError, match="context_window_tokens"):
        router.validate_config(config)


def test_cli_context_escalation_and_models_window(tmp_path, config):
    # A 150k-token easy task escalates cheap -> medium when windows
    # are declared (temp config: the shipped one caps requests at
    # 100k tokens), and models lists the shipped windows.
    config_path = tmp_path / "router.json"
    config_path.write_text(json.dumps(_with_windows(config)),
                           encoding="utf-8")
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task", "fix the typo in the README",
               "--tokens", "150000", "--config", str(config_path),
               "--log", str(log))
    assert out.returncode == 0
    assert "model: medium-model" in out.stdout
    assert "context: escalated from cheap tier" in out.stdout
    out = _cli(tmp_path, "models")
    assert "128000 token context" in out.stdout


def test_estimate_cost_cached_input_uses_cached_rate(config):
    # 80k in (64k cached) + 4k out on cheap ($0.25 in, $0.025
    # cached, $1.25 out): 16k full + 64k cached + 4k out = $0.0106,
    # against $0.025 if the cached part billed at the full rate.
    cost = router.estimate_cost("cheap", 84_000, config,
                                input_tokens=80_000,
                                output_tokens=4_000,
                                cached_input_tokens=64_000)
    assert cost == 0.0106
    # No declared cached price: a tenth of the input rate is assumed.
    del config["models"]["cheap"]["price_per_1m_cached_input_usd"]
    assert router.estimate_cost("cheap", 84_000, config,
                                input_tokens=80_000,
                                output_tokens=4_000,
                                cached_input_tokens=64_000) == 0.0106


def test_route_with_cached_input_logs_and_prices_it(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 0, config,
                          str(log), input_tokens=80_000,
                          output_tokens=4_000,
                          cached_input_tokens=64_000)
    assert record["model"] == "cheap-model"
    assert record["cached_input_tokens"] == 64_000
    assert record["estimated_cost_usd"] == 0.0106
    # Strong at $3 in / $0.30 cached / $15 out would cost $0.1272.
    assert record["saved_vs_strong_usd"] == 0.1166
    assert router.read_log(str(log))[0]["cached_input_tokens"] == 64_000


def test_cached_input_past_input_rejected(tmp_path, config):
    log = tmp_path / "log.jsonl"
    with pytest.raises(ValueError, match="cannot pass input_tokens"):
        router.route("fix the typo", 0, config, str(log),
                     input_tokens=1_000, output_tokens=100,
                     cached_input_tokens=2_000)
    assert router.read_log(str(log)) == []


def test_cached_input_needs_input_and_non_negative(tmp_path, config):
    log = tmp_path / "log.jsonl"
    with pytest.raises(ValueError, match="needs --input-tokens"):
        router.route("fix the typo", 0, config, str(log),
                     output_tokens=100, cached_input_tokens=50)
    with pytest.raises(ValueError, match="must not be negative"):
        router.route("fix the typo", 0, config, str(log),
                     input_tokens=1_000, cached_input_tokens=-1)
    assert router.read_log(str(log)) == []


def test_cached_price_bad_value_rejected(config):
    config["models"]["cheap"]["price_per_1m_cached_input_usd"] = -0.01
    with pytest.raises(ValueError, match="cached_input"):
        router.validate_config(config)


def test_route_batch_with_cached_input(tmp_path, config):
    log = tmp_path / "log.jsonl"
    result = router.route_batch(
        ["fix the typo in the README"], 0, config, str(log),
        input_tokens=80_000, output_tokens=4_000,
        cached_input_tokens=64_000)
    assert result["failed"] == []
    assert result["routed"][0]["estimated_cost_usd"] == 0.0106
    with pytest.raises(ValueError, match="cached-input-tokens"):
        router.route_batch(["fix the typo"], 0, config, str(log),
                           cached_input_tokens=10)


def test_cli_cached_input_and_models_price(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README",
               "--input-tokens", "80000",
               "--cached-input-tokens", "64000",
               "--output-tokens", "4000", "--log", str(log))
    assert out.returncode == 0
    assert "tokens: 80000 in (64000 cached) / 4000 out" in out.stdout
    assert "estimated cost: $0.0106" in out.stdout
    out = _cli(tmp_path, "models")
    assert "$0.025/1M cached input" in out.stdout


def test_estimate_cost_batch_api_halves_and_stacks_with_cache(config):
    # 2000 tokens on cheap is $0.0015 synchronous, $0.00075 on the
    # async batch lane at the usual 50% discount.
    assert router.estimate_cost("cheap", 2000, config) == 0.0015
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True) == 0.00075
    # The discounts stack: the cached-input example ($0.0106) halves.
    assert router.estimate_cost(
        "cheap", 84_000, config, input_tokens=80_000,
        output_tokens=4_000, cached_input_tokens=64_000,
        batch_api=True) == 0.0053


def test_route_batch_api_logs_discount_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), batch_api=True)
    assert record["batch_api"] is True
    assert record["batch_discount_percent"] == 50
    assert record["estimated_cost_usd"] == 0.00075
    # Strong on the batch lane too: $0.018 halves to $0.009, so the
    # saving isolates routing, not the batch discount.
    assert record["saved_vs_strong_usd"] == 0.00825
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "batch_api" not in plain


def test_batch_discount_configurable_and_null_means_none(config):
    # Some providers discount less (20%); null means no discount.
    config["batch_api_discount_percent"] = 20
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True) == 0.0012
    config["batch_api_discount_percent"] = None
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True) == 0.0015
    del config["batch_api_discount_percent"]
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True) == 0.00075


def test_batch_discount_bad_value_rejected(config):
    for bad in (100, -5, True, "50"):
        config["batch_api_discount_percent"] = bad
        with pytest.raises(ValueError, match="batch_api_discount"):
            router.validate_config(config)


def test_route_batch_batch_api_and_stats_count(tmp_path, config):
    log = tmp_path / "log.jsonl"
    result = router.route_batch(
        ["fix the typo in the README", "refactor the auth module"],
        2000, config, str(log), batch_api=True)
    assert result["failed"] == []
    assert all(r["batch_api"] for r in result["routed"])
    summary = router.summarise(router.read_log(str(log)))
    assert summary["batch_api_tasks"] == 2
    assert router.summarise([])["batch_api_tasks"] == 0


def test_cli_batch_api_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--batch-api", "--log", str(log))
    assert out.returncode == 0
    assert "batch API: async lane, 50% discount applied" in out.stdout
    assert "estimated cost: $0.0008" in out.stdout
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert out.returncode == 0
    assert "batch API tasks: 1" in out.stdout


def test_estimate_cost_cache_write_uses_write_rate(config):
    # 80k in (64k cache read, 8k cache write, 8k fresh) + 4k out on
    # cheap ($0.25 in, $0.025 read, $0.3125 write, $1.25 out):
    # $0.002 + $0.0016 + $0.0025 + $0.005 = $0.0111. Pricing the
    # write at the plain input rate would give $0.0106, understating
    # the call that warms the cache.
    cost = router.estimate_cost("cheap", 84_000, config,
                                input_tokens=80_000,
                                output_tokens=4_000,
                                cached_input_tokens=64_000,
                                cache_write_input_tokens=8_000)
    assert cost == 0.0111
    # No declared write price: 1.25x the input rate is assumed.
    del config["models"]["cheap"]["price_per_1m_cache_write_input_usd"]
    assert router.estimate_cost("cheap", 84_000, config,
                                input_tokens=80_000,
                                output_tokens=4_000,
                                cached_input_tokens=64_000,
                                cache_write_input_tokens=8_000) == 0.0111


def test_route_with_cache_write_logs_and_prices_it(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 0, config,
                          str(log), input_tokens=80_000,
                          output_tokens=4_000,
                          cached_input_tokens=64_000,
                          cache_write_input_tokens=8_000)
    assert record["cache_write_input_tokens"] == 8_000
    assert record["estimated_cost_usd"] == 0.0111
    # Strong ($3 in / $0.30 read / $3.75 write / $15 out): $0.1332.
    assert record["saved_vs_strong_usd"] == 0.1221
    assert router.read_log(str(log))[0]["cache_write_input_tokens"] == 8_000


def test_cache_write_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    # Reads plus writes are disjoint subsets of the input.
    with pytest.raises(ValueError, match="cannot pass input_tokens"):
        router.route("fix the typo", 0, config, str(log),
                     input_tokens=10_000, cached_input_tokens=8_000,
                     cache_write_input_tokens=4_000)
    with pytest.raises(ValueError, match="needs --input-tokens"):
        router.route("fix the typo", 0, config, str(log),
                     output_tokens=100, cache_write_input_tokens=50)
    with pytest.raises(ValueError, match="must not be negative"):
        router.route("fix the typo", 0, config, str(log),
                     input_tokens=1_000, cache_write_input_tokens=-1)
    assert router.read_log(str(log)) == []


def test_cache_write_price_bad_value_rejected(config):
    config["models"]["cheap"]["price_per_1m_cache_write_input_usd"] = -1
    with pytest.raises(ValueError, match="cache_write_input"):
        router.validate_config(config)


def test_route_batch_with_cache_write(tmp_path, config):
    log = tmp_path / "log.jsonl"
    result = router.route_batch(
        ["fix the typo in the README"], 0, config, str(log),
        input_tokens=80_000, output_tokens=4_000,
        cached_input_tokens=64_000, cache_write_input_tokens=8_000)
    assert result["failed"] == []
    assert result["routed"][0]["estimated_cost_usd"] == 0.0111
    with pytest.raises(ValueError, match="cache-write-input-tokens"):
        router.route_batch(["fix the typo"], 0, config, str(log),
                           cache_write_input_tokens=10)


def test_cli_cache_write_and_models_price(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README",
               "--input-tokens", "80000",
               "--cached-input-tokens", "64000",
               "--cache-write-input-tokens", "8000",
               "--output-tokens", "4000", "--log", str(log))
    assert out.returncode == 0
    assert "tokens: 80000 in (64000 cached, 8000 cache write) / 4000 out" \
        in out.stdout
    assert "estimated cost: $0.0111" in out.stdout
    out = _cli(tmp_path, "models")
    assert "$0.3125/1M cache write" in out.stdout


def test_estimate_cost_cache_write_1h_ttl_uses_1h_rate(config):
    # Same call as the 5-minute write example, but the write is a
    # one-hour cache: 8k write tokens at $0.50/1M (2x the $0.25
    # input rate) instead of $0.3125, so $0.0126 not $0.0111.
    cost = router.estimate_cost("cheap", 84_000, config,
                                input_tokens=80_000,
                                output_tokens=4_000,
                                cached_input_tokens=64_000,
                                cache_write_input_tokens=8_000,
                                cache_write_ttl="1h")
    assert cost == 0.0126
    # An explicit 5m lifetime keeps the short-lifetime price.
    assert router.estimate_cost("cheap", 84_000, config,
                                input_tokens=80_000,
                                output_tokens=4_000,
                                cached_input_tokens=64_000,
                                cache_write_input_tokens=8_000,
                                cache_write_ttl="5m") == 0.0111
    # No declared 1h price: 2x the input rate is assumed.
    del config["models"]["cheap"][
        "price_per_1m_cache_write_1h_input_usd"]
    assert router.estimate_cost("cheap", 84_000, config,
                                input_tokens=80_000,
                                output_tokens=4_000,
                                cached_input_tokens=64_000,
                                cache_write_input_tokens=8_000,
                                cache_write_ttl="1h") == 0.0126


def test_route_with_cache_write_1h_ttl_logs_and_prices_it(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 0, config,
                          str(log), input_tokens=80_000,
                          output_tokens=4_000,
                          cached_input_tokens=64_000,
                          cache_write_input_tokens=8_000,
                          cache_write_ttl="1h")
    assert record["cache_write_ttl"] == "1h"
    assert record["estimated_cost_usd"] == 0.0126
    # Strong at the 1h write rate ($6/1M): $0.1512, so the saving
    # is priced at the same lifetime on both sides.
    assert record["saved_vs_strong_usd"] == 0.1386
    summary = router.summarise(router.read_log(str(log)))
    assert summary["by_cache_write_ttl"] == {"1h": 1}


def test_cache_write_ttl_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    # A lifetime with no cache write prices nothing.
    with pytest.raises(ValueError, match="cache-write-ttl needs"):
        router.route("fix the typo", 0, config, str(log),
                     input_tokens=1_000, cache_write_ttl="1h")
    with pytest.raises(ValueError, match="cache_write_ttl must be"):
        router.route("fix the typo", 0, config, str(log),
                     input_tokens=1_000,
                     cache_write_input_tokens=500,
                     cache_write_ttl="12h")
    assert router.read_log(str(log)) == []


def test_cache_write_1h_price_bad_value_rejected(config):
    config["models"]["cheap"][
        "price_per_1m_cache_write_1h_input_usd"] = -1
    with pytest.raises(ValueError, match="cache_write_1h_input"):
        router.validate_config(config)


def test_route_batch_with_cache_write_ttl(tmp_path, config):
    log = tmp_path / "log.jsonl"
    result = router.route_batch(
        ["fix the typo in the README"], 0, config, str(log),
        input_tokens=80_000, output_tokens=4_000,
        cached_input_tokens=64_000, cache_write_input_tokens=8_000,
        cache_write_ttl="1h")
    assert result["failed"] == []
    assert result["routed"][0]["estimated_cost_usd"] == 0.0126
    with pytest.raises(ValueError, match="cache-write-ttl needs"):
        router.route_batch(["fix the typo"], 0, config, str(log),
                           cache_write_ttl="1h")


def test_cli_cache_write_ttl_and_models_price(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README",
               "--input-tokens", "80000",
               "--cached-input-tokens", "64000",
               "--cache-write-input-tokens", "8000",
               "--cache-write-ttl", "1h",
               "--output-tokens", "4000", "--log", str(log))
    assert out.returncode == 0
    assert "8000 cache write (1h)" in out.stdout
    assert "estimated cost: $0.0126" in out.stdout
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "cache-write TTLs: 1h 1" in out.stdout
    out = _cli(tmp_path, "models")
    assert "$0.5/1M cache write (1h)" in out.stdout


def test_estimate_cost_audio_tokens_use_audio_rates(config):
    # Cheap: 2k text in x $0.25 + 8k audio in x $2.00 + 1k text
    # out x $1.25 + 1k audio out x $5.00, all per 1M.
    cost = router.estimate_cost(
        "cheap", 12_000, config, input_tokens=10_000,
        output_tokens=2_000, audio_input_tokens=8_000,
        audio_output_tokens=1_000)
    assert cost == 0.02275
    # No declared audio prices: 8x input and 4x output assumed.
    del config["models"]["cheap"]["price_per_1m_audio_input_usd"]
    del config["models"]["cheap"]["price_per_1m_audio_output_usd"]
    assert router.estimate_cost(
        "cheap", 12_000, config, input_tokens=10_000,
        output_tokens=2_000, audio_input_tokens=8_000,
        audio_output_tokens=1_000) == 0.02275


def test_route_with_audio_tokens_logs_and_prices_them(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "fix the typo in the README", 0, config, str(log),
        input_tokens=10_000, output_tokens=2_000,
        audio_input_tokens=8_000, audio_output_tokens=1_000)
    assert record["audio_input_tokens"] == 8_000
    assert record["audio_output_tokens"] == 1_000
    assert record["estimated_cost_usd"] == 0.02275
    # Strong audio rates ($24/$60 per 1M) price the baseline too.
    assert record["saved_vs_strong_usd"] == 0.25025
    summary = router.summarise(router.read_log(str(log)))
    assert summary["audio_input_tokens"] == 8_000
    assert summary["audio_output_tokens"] == 1_000


def test_audio_token_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    with pytest.raises(ValueError, match="audio-input-tokens needs"):
        router.route("fix the typo", 0, config, str(log),
                     audio_input_tokens=100)
    with pytest.raises(ValueError, match="audio-output-tokens needs"):
        router.route("fix the typo", 0, config, str(log),
                     audio_output_tokens=100)
    # Audio input is disjoint from cached reads and writes.
    with pytest.raises(ValueError, match="cannot pass input_tokens"):
        router.route("fix the typo", 0, config, str(log),
                     input_tokens=1_000, cached_input_tokens=600,
                     audio_input_tokens=500)
    with pytest.raises(ValueError, match="cannot pass output_tokens"):
        router.route("fix the typo", 0, config, str(log),
                     output_tokens=100, audio_output_tokens=200)
    with pytest.raises(ValueError, match="must not be negative"):
        router.route("fix the typo", 0, config, str(log),
                     input_tokens=100, audio_input_tokens=-1)
    assert router.read_log(str(log)) == []


def test_audio_price_bad_value_rejected(config):
    config["models"]["cheap"]["price_per_1m_audio_input_usd"] = -1
    with pytest.raises(ValueError, match="audio_input"):
        router.validate_config(config)
    config = router.default_config()
    config["models"]["cheap"]["price_per_1m_audio_output_usd"] = "x"
    with pytest.raises(ValueError, match="audio_output"):
        router.validate_config(config)


def test_route_batch_with_audio_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    result = router.route_batch(
        ["fix the typo in the README"], 0, config, str(log),
        input_tokens=10_000, output_tokens=2_000,
        audio_input_tokens=8_000, audio_output_tokens=1_000)
    assert result["failed"] == []
    assert result["routed"][0]["estimated_cost_usd"] == 0.02275
    with pytest.raises(ValueError, match="audio-output-tokens needs"):
        router.route_batch(["fix the typo"], 0, config, str(log),
                           audio_output_tokens=100)


def test_cli_audio_tokens_and_models_price(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README",
               "--input-tokens", "10000",
               "--audio-input-tokens", "8000",
               "--output-tokens", "2000",
               "--audio-output-tokens", "1000",
               "--log", str(log))
    assert out.returncode == 0
    assert "tokens: 10000 in (8000 audio) / 2000 out (1000 audio)" \
        in out.stdout
    assert "estimated cost: $0.0227" in out.stdout
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "audio tokens: 8000 in / 1000 out" in out.stdout
    out = _cli(tmp_path, "models")
    assert "$2.0/1M audio input, $5.0/1M audio output" in out.stdout


def test_estimate_cost_reasoning_billed_at_output_rate(config):
    # Cheap: 2k in x $0.25 + (1k visible + 4k reasoning) out x $1.25.
    assert router.estimate_cost(
        "cheap", 7_000, config, input_tokens=2_000,
        output_tokens=1_000, reasoning_tokens=4_000) == 0.00675
    # Batch discount stacks on reasoning too.
    assert router.estimate_cost(
        "cheap", 7_000, config, input_tokens=2_000,
        output_tokens=1_000, reasoning_tokens=4_000,
        batch_api=True) == 0.003375


def test_route_with_reasoning_logs_and_prices_it(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 0, config,
                          str(log), input_tokens=2_000,
                          output_tokens=1_000, reasoning_tokens=4_000)
    assert record["reasoning_tokens"] == 4_000
    assert record["tokens"] == 7_000
    assert record["estimated_cost_usd"] == 0.00675
    # Strong: 2k x $3 + 5k x $15 = $0.081.
    assert record["saved_vs_strong_usd"] == 0.07425
    assert router.read_log(str(log))[0]["reasoning_tokens"] == 4_000


def test_reasoning_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    with pytest.raises(ValueError, match="needs --output-tokens"):
        router.route("fix the typo", 0, config, str(log),
                     input_tokens=1_000, reasoning_tokens=500)
    with pytest.raises(ValueError, match="must not be negative"):
        router.route("fix the typo", 0, config, str(log),
                     output_tokens=100, reasoning_tokens=-1)
    assert router.read_log(str(log)) == []


def test_reasoning_counts_toward_token_cap(tmp_path, config):
    log = tmp_path / "log.jsonl"
    config["max_tokens_per_request"] = 5_000
    with pytest.raises(ValueError, match="token cap exceeded"):
        router.route("fix the typo", 0, config, str(log),
                     input_tokens=2_000, output_tokens=1_000,
                     reasoning_tokens=4_000)


def test_route_batch_with_reasoning(tmp_path, config):
    log = tmp_path / "log.jsonl"
    result = router.route_batch(
        ["fix the typo in the README"], 0, config, str(log),
        input_tokens=2_000, output_tokens=1_000,
        reasoning_tokens=4_000)
    assert result["failed"] == []
    assert result["routed"][0]["estimated_cost_usd"] == 0.00675
    with pytest.raises(ValueError, match="reasoning-tokens"):
        router.route_batch(["fix the typo"], 0, config, str(log),
                           reasoning_tokens=10)


def test_cli_reasoning_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README",
               "--input-tokens", "2000", "--output-tokens", "1000",
               "--reasoning-tokens", "4000", "--log", str(log))
    assert out.returncode == 0
    assert "tokens: 2000 in / 1000 out + 4000 reasoning" in out.stdout
    assert "estimated cost: $0.0067" in out.stdout
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "reasoning tokens: 4000" in out.stdout


def test_estimate_cost_service_tier_multipliers(config):
    # Cheap at 2000 tokens is $0.0015 standard (see batch tests).
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="flex") == 0.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="standard") == 0.0015
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority") == 0.003
    # Provider spellings collapse to the same tier.
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="fast") == 0.003
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="default") == 0.0015
    # A provider that charges 1.75x for priority can say so.
    config["service_tier_multipliers"] = {"priority": 1.75}
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority") == 0.002625
    # Tiers not declared in config keep the usual multiplier.
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="flex") == 0.00075


def test_route_service_tier_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), service_tier="fast")
    assert record["service_tier"] == "priority"
    assert record["service_tier_multiplier"] == 2.0
    assert record["estimated_cost_usd"] == 0.003
    # Strong baseline at the same tier: $0.018 standard, so $0.036.
    assert record["saved_vs_strong_usd"] == 0.033
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "service_tier" not in plain


def test_service_tier_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    with pytest.raises(ValueError, match="service_tier must be"):
        router.route("fix the typo", 2000, config, str(log),
                     service_tier="turbo")
    # Batch is its own lane; flex already bills at batch rates.
    with pytest.raises(ValueError, match="cannot combine"):
        router.route("fix the typo", 2000, config, str(log),
                     batch_api=True, service_tier="flex")
    with pytest.raises(ValueError, match="cannot combine"):
        router.route("fix the typo", 2000, config, str(log),
                     batch_api=True, service_tier="priority")
    assert router.read_log(str(log)) == []


def test_service_tier_config_validation(config):
    for bad in ({"priority": 0}, {"priority": -1},
                {"priority": "2"}, {"turbo": 3}, {}, "fast"):
        config["service_tier_multipliers"] = bad
        with pytest.raises(ValueError, match="service_tier"):
            router.validate_config(config)


def test_route_batch_service_tier_and_stats(tmp_path, config):
    log = tmp_path / "log.jsonl"
    result = router.route_batch(
        ["fix the typo in the README", "translate the changelog"],
        2000, config, str(log), service_tier="flex")
    assert result["failed"] == []
    assert all(r["service_tier"] == "flex" for r in result["routed"])
    summary = router.summarise(router.read_log(str(log)))
    assert summary["by_service_tier"] == {"flex": 2}
    assert router.summarise([])["by_service_tier"] == {}
    with pytest.raises(ValueError, match="cannot combine"):
        router.route_batch(["fix the typo"], 2000, config, str(log),
                           batch_api=True, service_tier="priority")


def test_cli_service_tier_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--service-tier", "priority", "--log", str(log))
    assert out.returncode == 0
    assert "service tier: priority (2x standard rate)" in out.stdout
    assert "estimated cost: $0.0030" in out.stdout
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "service tiers: priority 1" in out.stdout
    out = _cli(tmp_path, "route", "--task", "fix the typo",
               "--tokens", "2000", "--batch-api",
               "--service-tier", "flex", "--log", str(log))
    assert out.returncode == 1
    assert "cannot combine" in out.stderr


def test_estimate_cost_web_search_fee(config):
    # Cheap at 2000 tokens is $0.0015; 3 searches at the usual
    # $10 per 1,000 add $0.03, dwarfing the token cost.
    assert router.estimate_cost(
        "cheap", 2000, config, web_searches=3) == 0.0315
    # A provider charging $14 per 1,000 (Gemini grounding) can say so.
    config["web_search_price_per_1k_usd"] = 14
    assert router.estimate_cost(
        "cheap", 2000, config, web_searches=3) == 0.0435
    # Null or 0 means searches carry no per-call fee.
    for free in (None, 0):
        config["web_search_price_per_1k_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config, web_searches=3) == 0.0015
    # No price declared at all keeps the usual $10 rate.
    del config["web_search_price_per_1k_usd"]
    assert router.web_search_cost(config, 1000) == 10.0


def test_web_search_fee_not_discounted_or_multiplied(config):
    # The fee is per search, not per token: batch and priority
    # change the token part only.
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        web_searches=3) == 0.03075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        web_searches=3) == 0.033


def test_route_web_searches_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), web_searches=3)
    assert record["web_searches"] == 3
    assert record["web_search_cost_usd"] == 0.03
    assert record["estimated_cost_usd"] == 0.0315
    # Strong baseline pays the same fee, so the saving is the
    # plain routing saving: $0.018 - $0.0015.
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "web_searches" not in plain


def test_web_search_fee_with_unknown_tokens(tmp_path, config):
    # Searches bill per call even when tokens are unknown, and
    # the fee counts toward the monthly budget.
    log = tmp_path / "log.jsonl"
    record = router.route("research the changelog", 0, config,
                          str(log), web_searches=5)
    assert record["estimated_cost_usd"] == 0.05
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.04
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("research the changelog", 0, config,
                     str(log), web_searches=5)


def test_web_search_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "3", True):
        with pytest.raises(ValueError, match="web_searches"):
            router.route("fix the typo", 2000, config, str(log),
                         web_searches=bad)
        with pytest.raises(ValueError, match="web_searches"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), web_searches=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "10", True):
        config["web_search_price_per_1k_usd"] = bad_price
        with pytest.raises(ValueError, match="web_search_price"):
            router.validate_config(config)


def test_cli_web_searches_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--web-searches", "3", "--log", str(log))
    assert out.returncode == 0
    assert "web searches: 3 ($0.0300 in search fees)" in out.stdout
    assert "estimated cost: $0.0315" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("translate the changelog\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--web-searches", "2",
               "--log", str(log))
    assert out.returncode == 0
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "web searches: 5 ($0.0500 in search fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["web_searches"] == 5
    assert summary["web_search_cost_usd"] == 0.05
    assert router.summarise([])["web_searches"] == 0


def test_estimate_cost_long_context_cliff(config):
    # Strong declares a 200k threshold at 2x input / 1.5x output.
    # At the line the plain rates hold: $0.60 + $0.15.
    assert router.estimate_cost(
        "strong", 210000, config,
        input_tokens=200000, output_tokens=10000) == 0.75
    # Past it the whole request re-rates, not just the excess:
    # 210k input at $6/1M plus 10k output at $22.50/1M.
    assert router.estimate_cost(
        "strong", 220000, config,
        input_tokens=210000, output_tokens=10000) == 1.485
    # Without a split the assumed half is judged: 420k total is
    # 210k assumed input, so the cliff applies there too.
    assert router.estimate_cost("strong", 420000, config) == 5.985


def test_long_context_rerates_cache_and_reasoning(config):
    # Cached reads take the input multiplier and reasoning takes
    # the output one, as providers re-rate every rate.
    assert router.estimate_cost(
        "strong", 230000, config,
        input_tokens=210000, output_tokens=10000,
        cached_input_tokens=100000,
        reasoning_tokens=10000) == 1.17


def test_long_context_flat_and_custom(config):
    # No threshold declared: flat at any length.
    assert router.estimate_cost(
        "cheap", 220000, config,
        input_tokens=210000, output_tokens=10000) == 0.065
    # Custom multipliers, e.g. a 3x/3x provider.
    config["models"]["cheap"]["long_context_threshold_tokens"] = 1000
    config["models"]["cheap"]["long_context_input_multiplier"] = 3
    config["models"]["cheap"]["long_context_output_multiplier"] = 3
    assert router.estimate_cost(
        "cheap", 3000, config,
        input_tokens=2000, output_tokens=1000) == 0.00525
    # A threshold alone defaults to the common 2x / 1.5x.
    del config["models"]["strong"]["long_context_input_multiplier"]
    del config["models"]["strong"]["long_context_output_multiplier"]
    assert router.estimate_cost(
        "strong", 220000, config,
        input_tokens=210000, output_tokens=10000) == 1.485


def test_long_context_config_validation(config):
    for bad in (0, -1, 1.5, "200k", True):
        config["models"]["strong"][
            "long_context_threshold_tokens"] = bad
        with pytest.raises(ValueError, match="long_context_threshold"):
            router.validate_config(config)
    config["models"]["strong"]["long_context_threshold_tokens"] = 200000
    for field in ("long_context_input_multiplier",
                  "long_context_output_multiplier"):
        for bad in (0, -2, "2", True):
            config["models"]["strong"][field] = bad
            with pytest.raises(ValueError, match=field):
                router.validate_config(config)
        config["models"]["strong"][field] = 2.0
    router.validate_config(config)


def test_route_long_context_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "refactor the auth module", 0, config, str(log),
        input_tokens=210000, output_tokens=10000)
    assert record["long_context"] is True
    assert record["long_context_threshold_tokens"] == 200000
    assert record["long_context_input_multiplier"] == 2.0
    assert record["long_context_output_multiplier"] == 1.5
    assert record["estimated_cost_usd"] == 1.485
    # Chosen model is strong, so nothing is saved against itself.
    assert record["saved_vs_strong_usd"] == 0.0
    # A flat-priced cheap tier saves more than headline rates: the
    # strong baseline pays the cliff, cheap does not.
    cheap = router.route(
        "fix the typo in the README", 0, config, str(log),
        input_tokens=210000, output_tokens=10000)
    assert "long_context" not in cheap
    assert cheap["estimated_cost_usd"] == 0.065
    assert cheap["saved_vs_strong_usd"] == 1.42
    summary = router.summarise(router.read_log(str(log)))
    assert summary["long_context_tasks"] == 1
    assert router.summarise([])["long_context_tasks"] == 0


def test_cli_long_context_stats_and_models(tmp_path, config):
    log = tmp_path / "log.jsonl"
    # Dry run: the shipped config caps requests at 100k tokens.
    out = _cli(tmp_path, "route", "--task",
               "refactor the auth module",
               "--input-tokens", "210000",
               "--output-tokens", "10000",
               "--dry-run", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert ("long context: input past 200000 tokens, whole "
            "request re-rated at 2x input / 1.5x output") in out.stdout
    assert "estimated cost: $1.4850" in out.stdout
    router.route("refactor the auth module", 0, config, str(log),
                 input_tokens=210000, output_tokens=10000)
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "long-context tasks: 1" in out.stdout
    out = _cli(tmp_path, "models")
    assert ("long context over 200000 input tokens at "
            "2x input / 1.5x output") in out.stdout


def test_data_residency_cost_maths(config):
    # Global routing is the plain rate; pinning inference to one
    # geography multiplies every token category by 1.1.
    assert router.estimate_cost("cheap", 2000, config) == 0.0015
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True) == 0.00165
    # Cached reads and writes take the uplift too, like the
    # providers' "all token categories" wording.
    split = dict(input_tokens=80000, cached_input_tokens=64000,
                 cache_write_input_tokens=8000, output_tokens=4000)
    plain = router.estimate_cost("cheap", 84000, config, **split)
    pinned = router.estimate_cost(
        "cheap", 84000, config, data_residency=True, **split)
    assert pinned == round(plain * 1.1, 6)
    # It stacks with the batch discount, but the flat web-search
    # fee is not a token rate and is not uplifted.
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        data_residency=True) == 0.000825
    assert router.estimate_cost(
        "cheap", 2000, config, web_searches=3,
        data_residency=True) == 0.03165
    # Unknown tokens: nothing to uplift, search fee still owed.
    assert router.estimate_cost(
        "cheap", 0, config, web_searches=3,
        data_residency=True) == 0.03


def test_data_residency_multiplier_config(config):
    config["data_residency_multiplier"] = 1.25
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True) == 0.001875
    # Null means the provider charges no residency premium.
    config["data_residency_multiplier"] = None
    assert router.data_residency_multiplier(config) == 1.0
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True) == 0.0015
    # Missing key falls back to the usual 1.1.
    del config["data_residency_multiplier"]
    assert router.data_residency_multiplier(config) == 1.1
    for bad in (0, -1.1, "1.1", True):
        config["data_residency_multiplier"] = bad
        with pytest.raises(ValueError,
                           match="data_residency_multiplier"):
            router.validate_config(config)


def test_route_data_residency_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "fix the typo in the README", 2000, config, str(log),
        data_residency=True)
    assert record["data_residency"] is True
    assert record["data_residency_multiplier"] == 1.1
    assert record["estimated_cost_usd"] == 0.00165
    # Baseline pays the same uplift, so the saving is routing only.
    assert record["saved_vs_strong_usd"] == 0.01815
    plain = router.route(
        "fix the typo in the README", 2000, config, str(log))
    assert "data_residency" not in plain
    summary = router.summarise(router.read_log(str(log)))
    assert summary["data_residency_tasks"] == 1
    assert router.summarise([])["data_residency_tasks"] == 0


def test_cli_data_residency_and_stats(tmp_path, config):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "20000",
               "--data-residency", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert ("data residency: inference pinned to one geography, "
            "1.1x token rate") in out.stdout
    assert "estimated cost: $0.0165" in out.stdout
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "data residency tasks: 1" in out.stdout


def test_route_batch_data_residency(tmp_path, config):
    log = tmp_path / "log.jsonl"
    result = router.route_batch(
        ["fix the typo in the README", "rename the helper"],
        2000, config, str(log), data_residency=True)
    assert not result["failed"]
    assert all(r["data_residency"] for r in result["routed"])
    assert all(r["estimated_cost_usd"] == 0.00165
               for r in result["routed"])


def test_max_output_escalates_easy_task(tmp_path, config):
    # Easy task, small input, but a 20k-token answer passes the
    # cheap tier's 16384 output cap: cheapest stronger tier that
    # can write it (medium, 65536), not straight to strong.
    log = tmp_path / "log.jsonl"
    record = router.route(
        "fix the typo in the README", 0, config, str(log),
        input_tokens=1000, output_tokens=20000)
    assert record["difficulty"] == "easy"
    assert record["model"] == "medium-model"
    assert record["output_escalated_from"] == "cheap"
    assert any("max output" in r for r in record["reasons"])
    assert router.read_log(str(log))[0]["model"] == "medium-model"
    summary = router.summarise(router.read_log(str(log)))
    assert summary["output_escalated_tasks"] == 1
    assert router.summarise([])["output_escalated_tasks"] == 0


def test_max_output_counts_reasoning(tmp_path, config):
    # Visible output alone fits the cheap cap; visible plus hidden
    # reasoning does not, and reasoning counts against the cap.
    log = tmp_path / "log.jsonl"
    record = router.route(
        "fix the typo in the README", 0, config, str(log),
        input_tokens=1000, output_tokens=10000)
    assert record["model"] == "cheap-model"
    record = router.route(
        "fix the typo in the README", 0, config, str(log),
        input_tokens=1000, output_tokens=10000,
        reasoning_tokens=10000)
    assert record["model"] == "medium-model"
    assert record["output_escalated_from"] == "cheap"


def test_max_output_left_alone_when_it_fits_or_unknown(tmp_path, config):
    log = tmp_path / "log.jsonl"
    # Exactly at the cap is allowed.
    record = router.route(
        "fix the typo in the README", 0, config, str(log),
        input_tokens=1000, output_tokens=16384)
    assert record["model"] == "cheap-model"
    assert "output_escalated_from" not in record
    # No split: the answer size is unknown, so a big total alone
    # never escalates for output.
    record = router.route(
        "fix the typo in the README", 400000, config, str(log))
    assert record["model"] == "cheap-model"
    # No cap declared: difficulty alone decides.
    for model in config["models"].values():
        model.pop("max_output_tokens", None)
    record = router.route(
        "fix the typo in the README", 0, config, str(log),
        input_tokens=1000, output_tokens=200000)
    assert record["model"] == "cheap-model"


def test_max_output_skips_tiers_and_refuses_when_none_fits(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    # 100k output passes cheap and medium caps, lands on strong.
    record = router.route(
        "fix the typo in the README", 0, config, str(log),
        input_tokens=1000, output_tokens=100000)
    assert record["model"] == "strong-model"
    assert record["output_escalated_from"] == "cheap"
    # Past every cap: refused, nothing logged for that task.
    with pytest.raises(ValueError, match="max output exceeded"):
        router.route(
            "fix the typo in the README", 0, config, str(log),
            input_tokens=1000, output_tokens=200000)
    assert len(router.read_log(str(log))) == 1


def test_max_output_bad_value_rejected(config):
    for bad in (0, -1, 1.5, "16k", True):
        config["models"]["cheap"]["max_output_tokens"] = bad
        with pytest.raises(ValueError, match="max_output_tokens"):
            router.validate_config(config)
    config["models"]["cheap"]["max_output_tokens"] = 16384
    router.validate_config(config)


def test_cli_max_output_escalation_stats_and_models(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README",
               "--input-tokens", "1000",
               "--output-tokens", "20000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "model: medium-model" in out.stdout
    assert "max output: escalated from cheap tier" in out.stdout
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "output-escalated tasks: 1" in out.stdout
    out = _cli(tmp_path, "models")
    assert "16384 max output" in out.stdout
    assert "128000 max output" in out.stdout


def test_estimate_cost_file_search_fee(config):
    # Cheap at 2000 tokens is $0.0015; 4 file searches at the
    # usual $2.50 per 1,000 add $0.01.
    assert router.estimate_cost(
        "cheap", 2000, config, file_searches=4) == 0.0115
    # A provider charging $5 per 1,000 can say so.
    config["file_search_price_per_1k_usd"] = 5
    assert router.estimate_cost(
        "cheap", 2000, config, file_searches=4) == 0.0215
    # Null or 0 means retrieval carries no per-call fee.
    for free in (None, 0):
        config["file_search_price_per_1k_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config, file_searches=4) == 0.0015
    # No price declared at all keeps the usual $2.50 rate.
    del config["file_search_price_per_1k_usd"]
    assert router.file_search_cost(config, 1000) == 2.5


def test_file_search_fee_not_discounted_or_multiplied(config):
    # The fee is per search, not per token: batch, priority and
    # data residency change the token part only.
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        file_searches=4) == 0.01075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        file_searches=4) == 0.013
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        file_searches=4) == 0.01165
    # Web and file search fees stack when a task runs both.
    assert router.estimate_cost(
        "cheap", 2000, config, web_searches=1,
        file_searches=4) == 0.0215


def test_route_file_searches_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), file_searches=4)
    assert record["file_searches"] == 4
    assert record["file_search_cost_usd"] == 0.01
    assert record["estimated_cost_usd"] == 0.0115
    # Strong baseline pays the same fee, so the saving is the
    # plain routing saving: $0.018 - $0.0015.
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "file_searches" not in plain


def test_file_search_fee_with_unknown_tokens(tmp_path, config):
    # Searches bill per call even when tokens are unknown, and
    # the fee counts toward the monthly budget.
    log = tmp_path / "log.jsonl"
    record = router.route("search the handbook", 0, config,
                          str(log), file_searches=8)
    assert record["estimated_cost_usd"] == 0.02
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.015
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("search the handbook", 0, config,
                     str(log), file_searches=8)


def test_file_search_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "4", True):
        with pytest.raises(ValueError, match="file_searches"):
            router.route("fix the typo", 2000, config, str(log),
                         file_searches=bad)
        with pytest.raises(ValueError, match="file_searches"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), file_searches=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "2.5", True):
        config["file_search_price_per_1k_usd"] = bad_price
        with pytest.raises(ValueError, match="file_search_price"):
            router.validate_config(config)


def test_cli_file_searches_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--file-searches", "4", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "file searches: 4 ($0.0100 in search fees)" in out.stdout
    assert "estimated cost: $0.0115" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("translate the changelog\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--file-searches", "2",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "file searches: 6 ($0.0150 in search fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["file_searches"] == 6
    assert summary["file_search_cost_usd"] == 0.015
    assert router.summarise([])["file_searches"] == 0


def test_estimate_cost_code_execution_fee(config):
    # Cheap at 2000 tokens is $0.0015; 20 container minutes at
    # the usual $0.09 per hour add $0.03.
    assert router.estimate_cost(
        "cheap", 2000, config,
        code_execution_minutes=20) == 0.0315
    # A provider at Anthropic's $0.05 per hour can say so.
    config["code_execution_price_per_hour_usd"] = 0.05
    assert router.estimate_cost(
        "cheap", 2000, config,
        code_execution_minutes=60) == 0.0515
    # Null or 0 means execution carries no container fee.
    for free in (None, 0):
        config["code_execution_price_per_hour_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            code_execution_minutes=20) == 0.0015
    # No price declared at all keeps the usual $0.09 rate.
    del config["code_execution_price_per_hour_usd"]
    assert router.code_execution_cost(config, 60) == 0.09


def test_code_execution_five_minute_minimum(config):
    # Both providers bill a 5-minute minimum per session, so a
    # 2-minute run pays for 5; no session bills nothing.
    assert router.code_execution_billed_minutes(2) == 5
    assert router.code_execution_billed_minutes(5) == 5
    assert router.code_execution_billed_minutes(7.5) == 7.5
    assert router.code_execution_billed_minutes(0) == 0
    assert router.code_execution_billed_minutes(None) == 0
    assert router.estimate_cost(
        "cheap", 2000, config,
        code_execution_minutes=2) == 0.009


def test_code_execution_fee_not_discounted_or_multiplied(config):
    # The fee is per container minute, not per token: batch,
    # priority and data residency change the token part only.
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        code_execution_minutes=20) == 0.03075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        code_execution_minutes=20) == 0.033
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        code_execution_minutes=20) == 0.03165
    # Search and container fees stack when a task runs both.
    assert router.estimate_cost(
        "cheap", 2000, config, file_searches=4,
        code_execution_minutes=20) == 0.0415


def test_route_code_execution_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), code_execution_minutes=2)
    assert record["code_execution_minutes"] == 2
    assert record["code_execution_billed_minutes"] == 5
    assert record["code_execution_cost_usd"] == 0.0075
    assert record["estimated_cost_usd"] == 0.009
    # Strong baseline pays the same fee, so the saving is the
    # plain routing saving: $0.018 - $0.0015.
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "code_execution_minutes" not in plain


def test_code_execution_fee_with_unknown_tokens(tmp_path, config):
    # Container time bills even when tokens are unknown, and
    # the fee counts toward the monthly budget.
    log = tmp_path / "log.jsonl"
    record = router.route("analyse the spreadsheet", 0, config,
                          str(log), code_execution_minutes=20)
    assert record["estimated_cost_usd"] == 0.03
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.025
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("analyse the spreadsheet", 0, config,
                     str(log), code_execution_minutes=20)


def test_code_execution_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "20", True):
        with pytest.raises(ValueError, match="code_execution"):
            router.route("fix the typo", 2000, config, str(log),
                         code_execution_minutes=bad)
        with pytest.raises(ValueError, match="code_execution"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), code_execution_minutes=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.09", True):
        config["code_execution_price_per_hour_usd"] = bad_price
        with pytest.raises(ValueError, match="code_execution_price"):
            router.validate_config(config)


def test_cli_code_execution_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--code-execution-minutes", "20", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "code execution: 20 minutes (20 billed, $0.0300 in " \
        "container fees)" in out.stdout
    assert "estimated cost: $0.0315" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("translate the changelog\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--code-execution-minutes", "2",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "code execution: 22 minutes (25 billed, $0.0375 in " \
        "container fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["code_execution_minutes"] == 22
    assert summary["code_execution_billed_minutes"] == 25
    assert summary["code_execution_cost_usd"] == 0.0375
    assert router.summarise([])["code_execution_minutes"] == 0


def test_estimate_cost_vector_storage_rent(config):
    # Cheap at 2000 tokens is $0.0015; an 11 GB store for 30
    # days bills 10 GB after the 1 GB free allowance at
    # $0.10 per GB per day, so $30 of rent.
    assert router.estimate_cost(
        "cheap", 2000, config,
        vector_store_gb=11, vector_store_days=30) == 30.0015
    # Days defaults to one day of rent.
    assert router.estimate_cost(
        "cheap", 2000, config, vector_store_gb=11) == 1.0015
    # A provider with cheaper storage and no free allowance
    # can say so.
    config["vector_storage_price_per_gb_day_usd"] = 0.025
    config["vector_storage_free_gb"] = 0
    assert router.estimate_cost(
        "cheap", 2000, config,
        vector_store_gb=10, vector_store_days=4) == 1.0015
    # Null price means storage carries no rent.
    config["vector_storage_price_per_gb_day_usd"] = None
    assert router.estimate_cost(
        "cheap", 2000, config,
        vector_store_gb=10, vector_store_days=4) == 0.0015
    # No keys declared at all keeps the usual rate and
    # allowance.
    del config["vector_storage_price_per_gb_day_usd"]
    del config["vector_storage_free_gb"]
    assert router.vector_storage_cost(config, 11, 30) == 30.0


def test_vector_storage_free_allowance(config):
    # The first GB is free: at or under it bills nothing,
    # and only the excess rents.
    assert router.vector_store_billed_gb(config, 0.5) == 0
    assert router.vector_store_billed_gb(config, 1) == 0
    assert router.vector_store_billed_gb(config, 3.5) == 2.5
    assert router.vector_store_billed_gb(config, 0) == 0
    assert router.vector_store_billed_gb(config, None) == 0
    assert router.estimate_cost(
        "cheap", 2000, config,
        vector_store_gb=1, vector_store_days=30) == 0.0015
    # Null free allowance means every GB rents.
    config["vector_storage_free_gb"] = None
    assert router.vector_store_billed_gb(config, 11) == 11


def test_vector_storage_not_discounted_or_multiplied(config):
    # Rent is per GB-day, not per token: batch, priority and
    # data residency change the token part only.
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        vector_store_gb=11) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        vector_store_gb=11) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        vector_store_gb=11) == 1.00165
    # File-search calls, container time and storage rent
    # stack: they are three separate meters.
    assert router.estimate_cost(
        "cheap", 2000, config, file_searches=4,
        code_execution_minutes=20,
        vector_store_gb=11) == 1.0415


def test_route_vector_storage_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), vector_store_gb=11,
                          vector_store_days=30)
    assert record["vector_store_gb"] == 11
    assert record["vector_store_days"] == 30
    assert record["vector_store_billed_gb"] == 10
    assert record["vector_storage_cost_usd"] == 30.0
    assert record["estimated_cost_usd"] == 30.0015
    # Strong baseline pays the same rent, so the saving is
    # the plain routing saving: $0.018 - $0.0015.
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "vector_store_gb" not in plain
    # A bare size attributes one day.
    one_day = router.route("fix the typo in the README", 2000,
                           config, str(log), vector_store_gb=2)
    assert one_day["vector_store_days"] == 1
    assert one_day["vector_storage_cost_usd"] == 0.1


def test_vector_storage_with_unknown_tokens(tmp_path, config):
    # Rent bills whether or not the store is searched, and
    # it counts toward the monthly budget.
    log = tmp_path / "log.jsonl"
    record = router.route("answer from the handbook", 0, config,
                          str(log), vector_store_gb=11)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("answer from the handbook", 0, config,
                     str(log), vector_store_gb=11)


def test_vector_storage_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "11", True):
        with pytest.raises(ValueError, match="vector_store_gb"):
            router.route("fix the typo", 2000, config, str(log),
                         vector_store_gb=bad)
        with pytest.raises(ValueError, match="vector_store_gb"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), vector_store_gb=bad)
    for bad_days in (0, -1, "30", True):
        with pytest.raises(ValueError, match="vector_store_days"):
            router.route("fix the typo", 2000, config, str(log),
                         vector_store_gb=11,
                         vector_store_days=bad_days)
    # Days without a size rent nothing and are refused.
    with pytest.raises(ValueError, match="vector-store-days"):
        router.route("fix the typo", 2000, config, str(log),
                     vector_store_days=30)
    with pytest.raises(ValueError, match="vector-store-days"):
        router.route_batch(["fix the typo"], 2000, config,
                           str(log), vector_store_days=30)
    assert router.read_log(str(log)) == []
    for field in ("vector_storage_price_per_gb_day_usd",
                  "vector_storage_free_gb"):
        for bad_value in (-1, "0.10", True):
            config[field] = bad_value
            with pytest.raises(ValueError, match=field):
                router.validate_config(config)
        config[field] = None
        router.validate_config(config)


def test_cli_vector_storage_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--vector-store-gb", "11",
               "--vector-store-days", "7", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "vector storage: 11 GB for 7 days (10 billed GB, " \
        "$7.0000 in storage fees)" in out.stdout
    assert "estimated cost: $7.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("translate the changelog\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--vector-store-gb", "2",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "vector storage: 71 billed GB-days ($7.1000 in " \
        "storage fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["vector_store_billed_gb_days"] == 71
    assert summary["vector_storage_cost_usd"] == 7.1
    assert router.summarise([])["vector_store_billed_gb_days"] == 0


def test_estimate_cost_image_tokens_use_image_rates(config):
    # Cheap: 2k text in x $0.25 + 8k image in x $0.40 + 1k text
    # out x $1.25 + 1k image out x $2.50, all per 1M.
    cost = router.estimate_cost(
        "cheap", 12_000, config, input_tokens=10_000,
        output_tokens=2_000, image_input_tokens=8_000,
        image_output_tokens=1_000)
    assert cost == 0.00745
    # No declared image prices: 1.6x input and 2x output assumed.
    del config["models"]["cheap"]["price_per_1m_image_input_usd"]
    del config["models"]["cheap"]["price_per_1m_image_output_usd"]
    assert router.estimate_cost(
        "cheap", 12_000, config, input_tokens=10_000,
        output_tokens=2_000, image_input_tokens=8_000,
        image_output_tokens=1_000) == 0.00745


def test_route_with_image_tokens_logs_and_prices_them(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "fix the typo in the README", 0, config, str(log),
        input_tokens=10_000, output_tokens=2_000,
        image_input_tokens=8_000, image_output_tokens=1_000)
    assert record["image_input_tokens"] == 8_000
    assert record["image_output_tokens"] == 1_000
    assert record["estimated_cost_usd"] == 0.00745
    # Strong image rates ($4.80/$30 per 1M) price the baseline too.
    assert record["saved_vs_strong_usd"] == 0.08195
    summary = router.summarise(router.read_log(str(log)))
    assert summary["image_input_tokens"] == 8_000
    assert summary["image_output_tokens"] == 1_000


def test_image_token_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    with pytest.raises(ValueError, match="image-input-tokens needs"):
        router.route("fix the typo", 0, config, str(log),
                     image_input_tokens=100)
    with pytest.raises(ValueError, match="image-output-tokens needs"):
        router.route("fix the typo", 0, config, str(log),
                     image_output_tokens=100)
    # Image input is disjoint from cached reads, writes and audio.
    with pytest.raises(ValueError, match="cannot pass input_tokens"):
        router.route("fix the typo", 0, config, str(log),
                     input_tokens=1_000, audio_input_tokens=600,
                     image_input_tokens=500)
    # Image and audio output together cannot pass visible output.
    with pytest.raises(ValueError, match="cannot pass output_tokens"):
        router.route("fix the typo", 0, config, str(log),
                     output_tokens=100, audio_output_tokens=60,
                     image_output_tokens=60)
    with pytest.raises(ValueError, match="must not be negative"):
        router.route("fix the typo", 0, config, str(log),
                     input_tokens=100, image_input_tokens=-1)
    assert router.read_log(str(log)) == []


def test_image_price_bad_value_rejected(config):
    config["models"]["cheap"]["price_per_1m_image_input_usd"] = -1
    with pytest.raises(ValueError, match="image_input"):
        router.validate_config(config)
    config = router.default_config()
    config["models"]["cheap"]["price_per_1m_image_output_usd"] = "x"
    with pytest.raises(ValueError, match="image_output"):
        router.validate_config(config)


def test_route_batch_with_image_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    result = router.route_batch(
        ["fix the typo in the README"], 0, config, str(log),
        input_tokens=10_000, output_tokens=2_000,
        image_input_tokens=8_000, image_output_tokens=1_000)
    assert result["failed"] == []
    assert result["routed"][0]["estimated_cost_usd"] == 0.00745
    with pytest.raises(ValueError, match="image-output-tokens needs"):
        router.route_batch(["fix the typo"], 0, config, str(log),
                           image_output_tokens=100)


def test_cli_image_tokens_and_models_price(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README",
               "--input-tokens", "10000",
               "--image-input-tokens", "8000",
               "--output-tokens", "2000",
               "--image-output-tokens", "1000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "tokens: 10000 in (8000 image) / 2000 out (1000 image)" \
        in out.stdout
    assert "estimated cost: $0.0075" in out.stdout
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "image tokens: 8000 in / 1000 out" in out.stdout
    out = _cli(tmp_path, "models")
    assert "$0.4/1M image input, $2.5/1M image output" in out.stdout


def test_estimate_cost_cache_storage_rent(config):
    # Cheap at 2000 tokens is $0.0015; a 100k-token explicit
    # cache kept 2 hours rents at $0.75 per 1M tokens per
    # hour, so $0.15 of rent on top.
    assert router.estimate_cost(
        "cheap", 2000, config, cache_storage_tokens=100_000,
        cache_storage_hours=2) == 0.1515
    # Hours defaults to one hour of rent.
    assert router.estimate_cost(
        "cheap", 2000, config,
        cache_storage_tokens=100_000) == 0.0765
    # The strong tier rents the same cache at its own rate.
    assert router.cache_storage_cost(
        config, "strong", 100_000, 2) == 1.8
    # No declared storage price: 3x the input rate assumed.
    del config["models"]["cheap"][
        "price_per_1m_cache_storage_hour_usd"]
    assert router.estimate_cost(
        "cheap", 2000, config, cache_storage_tokens=100_000,
        cache_storage_hours=2) == 0.1515
    # A declared rate (Gemini Flash lists $1.00) is used.
    config["models"]["cheap"][
        "price_per_1m_cache_storage_hour_usd"] = 1.0
    assert router.estimate_cost(
        "cheap", 2000, config, cache_storage_tokens=100_000,
        cache_storage_hours=2) == 0.2015
    # Null price means implicit caching: no storage charge.
    config["models"]["cheap"][
        "price_per_1m_cache_storage_hour_usd"] = None
    assert router.estimate_cost(
        "cheap", 2000, config, cache_storage_tokens=100_000,
        cache_storage_hours=2) == 0.0015


def test_cache_storage_not_discounted_or_multiplied(config):
    # Rent is per token-hour, not per token read: batch,
    # priority and data residency change the token part only.
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        cache_storage_tokens=100_000,
        cache_storage_hours=2) == 0.15075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        cache_storage_tokens=100_000,
        cache_storage_hours=2) == 0.153
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        cache_storage_tokens=100_000,
        cache_storage_hours=2) == 0.15165


def test_route_cache_storage_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), cache_storage_tokens=100_000,
                          cache_storage_hours=2)
    assert record["cache_storage_tokens"] == 100_000
    assert record["cache_storage_hours"] == 2
    assert record["cache_storage_cost_usd"] == 0.15
    assert record["estimated_cost_usd"] == 0.1515
    # Strong baseline pays its own rent ($1.80) plus $0.018 of
    # tokens, so keeping the cache on the cheap tier saves
    # rent as well as tokens.
    assert record["saved_vs_strong_usd"] == 1.6665
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "cache_storage_tokens" not in plain
    # A bare size attributes one hour.
    one_hour = router.route("fix the typo in the README", 2000,
                            config, str(log),
                            cache_storage_tokens=100_000)
    assert one_hour["cache_storage_hours"] == 1
    assert one_hour["cache_storage_cost_usd"] == 0.075


def test_cache_storage_with_unknown_tokens(tmp_path, config):
    # Rent bills whether or not the cache is read, counts
    # toward the monthly budget, and the saving against the
    # strong tier's rent is still real with no token count.
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 0, config,
                          str(log), cache_storage_tokens=100_000)
    assert record["estimated_cost_usd"] == 0.075
    assert record["saved_vs_strong_usd"] == 0.825
    config["monthly_budget_usd"] = 0.05
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("fix the typo in the README", 0, config,
                     str(log), cache_storage_tokens=100_000)


def test_cache_storage_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "100000", True, 1.5):
        with pytest.raises(ValueError, match="cache_storage_tokens"):
            router.route("fix the typo", 2000, config, str(log),
                         cache_storage_tokens=bad)
        with pytest.raises(ValueError, match="cache_storage_tokens"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), cache_storage_tokens=bad)
    for bad_hours in (0, -1, "2", True):
        with pytest.raises(ValueError, match="cache_storage_hours"):
            router.route("fix the typo", 2000, config, str(log),
                         cache_storage_tokens=100_000,
                         cache_storage_hours=bad_hours)
    # Hours without a size rent nothing and are refused.
    with pytest.raises(ValueError, match="cache-storage-hours"):
        router.route("fix the typo", 2000, config, str(log),
                     cache_storage_hours=2)
    with pytest.raises(ValueError, match="cache-storage-hours"):
        router.route_batch(["fix the typo"], 2000, config,
                           str(log), cache_storage_hours=2)
    assert router.read_log(str(log)) == []
    for bad_value in (-1, "0.75", True):
        config["models"]["cheap"][
            "price_per_1m_cache_storage_hour_usd"] = bad_value
        with pytest.raises(ValueError, match="cache_storage"):
            router.validate_config(config)
    config["models"]["cheap"][
        "price_per_1m_cache_storage_hour_usd"] = None
    router.validate_config(config)


def test_cli_cache_storage_batch_stats_and_models(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--cache-storage-tokens", "50000",
               "--cache-storage-hours", "2", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "cache storage: 50000 tokens for 2 hours " \
        "($0.0750 in cache rent)" in out.stdout
    assert "estimated cost: $0.0765" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("translate the changelog\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--cache-storage-tokens", "50000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "cache storage: 150000 token-hours ($0.1125 in " \
        "cache rent)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["cache_storage_token_hours"] == 150_000
    assert summary["cache_storage_cost_usd"] == 0.1125
    assert router.summarise([])["cache_storage_token_hours"] == 0
    out = _cli(tmp_path, "models")
    assert "$0.75/1M cache storage/hour" in out.stdout


def test_estimate_cost_request_fee_by_context_size(config):
    # Cheap at 2000 tokens is $0.0015; the shipped Sonar-style
    # schedule adds $5/$8/$12 per 1,000 requests at
    # low/medium/high search context on top.
    assert router.estimate_cost(
        "cheap", 2000, config,
        search_context_size="low") == 0.0065
    assert router.estimate_cost(
        "cheap", 2000, config,
        search_context_size="medium") == 0.0095
    assert router.estimate_cost(
        "cheap", 2000, config,
        search_context_size="high") == 0.0135
    # The strong tier pays its own, higher schedule.
    assert router.request_fee_cost(config, "strong", "high") == 0.014
    # No declared schedule: the Sonar schedule is assumed.
    del config["models"]["cheap"]["request_fee_per_1k_usd"]
    assert router.estimate_cost(
        "cheap", 2000, config,
        search_context_size="medium") == 0.0095
    # A partial schedule prices its own sizes and falls back
    # for the rest.
    config["models"]["cheap"]["request_fee_per_1k_usd"] = {"low": 20}
    assert router.estimate_cost(
        "cheap", 2000, config,
        search_context_size="low") == 0.0215
    assert router.estimate_cost(
        "cheap", 2000, config,
        search_context_size="medium") == 0.0095
    # Null schedule means no per-request fee.
    config["models"]["cheap"]["request_fee_per_1k_usd"] = None
    assert router.estimate_cost(
        "cheap", 2000, config,
        search_context_size="high") == 0.0015


def test_request_fee_not_discounted_or_multiplied(config):
    # The fee is per request, not per token: batch, priority
    # and data residency change the token part only.
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        search_context_size="medium") == 0.00875
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        search_context_size="medium") == 0.011
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        search_context_size="medium") == 0.00965


def test_route_request_fee_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), search_context_size="medium")
    assert record["search_context_size"] == "medium"
    assert record["request_fee_cost_usd"] == 0.008
    assert record["estimated_cost_usd"] == 0.0095
    # Strong baseline pays its own fee ($0.010) plus $0.018 of
    # tokens, so the cheap tier saves on the fee too.
    assert record["saved_vs_strong_usd"] == 0.0185
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "search_context_size" not in plain
    # The size is case-insensitive and logged canonically.
    high = router.route("fix the typo in the README", 2000, config,
                        str(log), search_context_size="HIGH")
    assert high["search_context_size"] == "high"
    assert high["estimated_cost_usd"] == 0.0135


def test_request_fee_with_unknown_tokens(tmp_path, config):
    # The fee bills however short the answer is, counts
    # toward the monthly budget, and the saving against the
    # strong tier's fee is real with no token count.
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 0, config,
                          str(log), search_context_size="medium")
    assert record["estimated_cost_usd"] == 0.008
    assert record["saved_vs_strong_usd"] == 0.002
    config["monthly_budget_usd"] = 0.005
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("fix the typo in the README", 0, config,
                     str(log), search_context_size="medium")


def test_request_fee_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in ("huge", 5, True, ""):
        with pytest.raises(ValueError, match="search_context_size"):
            router.route("fix the typo", 2000, config, str(log),
                         search_context_size=bad)
        with pytest.raises(ValueError, match="search_context_size"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), search_context_size=bad)
    assert router.read_log(str(log)) == []
    for bad_fees in (-1, "8", True, {"huge": 5}, {"low": -1},
                     {"low": "5"}, {"low": True}):
        config["models"]["cheap"]["request_fee_per_1k_usd"] = bad_fees
        with pytest.raises(ValueError, match="request_fee"):
            router.validate_config(config)
    config["models"]["cheap"]["request_fee_per_1k_usd"] = None
    router.validate_config(config)
    config["models"]["cheap"]["request_fee_per_1k_usd"] = {"low": 0}
    router.validate_config(config)


def test_cli_request_fee_batch_stats_and_models(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--search-context-size", "medium",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "search context: medium ($0.0080 per-request fee)" \
        in out.stdout
    assert "estimated cost: $0.0095" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("translate the changelog\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--search-context-size", "low",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "search context sizes: low 1, medium 1 " \
        "($0.0130 in per-request fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["by_search_context_size"] == {
        "low": 1, "medium": 1}
    assert summary["request_fee_cost_usd"] == 0.013
    assert router.summarise([])["by_search_context_size"] == {}
    out = _cli(tmp_path, "models")
    assert "request fee $5/$8/$12 per 1k requests" in out.stdout


def test_estimate_cost_rerank_fee(config):
    # Cheap at 2000 tokens is $0.0015; 5 rerank searches at
    # the usual $2.00 per 1,000 add $0.01.
    assert router.estimate_cost(
        "cheap", 2000, config, rerank_searches=5) == 0.0115
    # A pro reranker at $2.50 per 1,000 can say so.
    config["rerank_price_per_1k_usd"] = 2.5
    assert router.estimate_cost(
        "cheap", 2000, config, rerank_searches=5) == 0.014
    # Null or 0 means reranking carries no per-search fee.
    for free in (None, 0):
        config["rerank_price_per_1k_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config, rerank_searches=5) == 0.0015
    # No price declared at all keeps the usual $2.00 rate.
    del config["rerank_price_per_1k_usd"]
    assert router.rerank_cost(config, 1000) == 2.0


def test_rerank_fee_not_discounted_or_multiplied(config):
    # The fee is per search, not per token: batch, priority
    # and data residency change the token part only.
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        rerank_searches=5) == 0.01075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        rerank_searches=5) == 0.013
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        rerank_searches=5) == 0.01165
    # File search and rerank fees stack: retrieval finds the
    # candidates, reranking orders them.
    assert router.estimate_cost(
        "cheap", 2000, config, file_searches=4,
        rerank_searches=5) == 0.0215


def test_route_rerank_searches_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), rerank_searches=5)
    assert record["rerank_searches"] == 5
    assert record["rerank_cost_usd"] == 0.01
    assert record["estimated_cost_usd"] == 0.0115
    # Strong baseline pays the same fee, so the saving is the
    # plain routing saving: $0.018 - $0.0015.
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "rerank_searches" not in plain


def test_rerank_fee_with_unknown_tokens(tmp_path, config):
    # Reranking bills per search even when tokens are
    # unknown, and the fee counts toward the monthly budget.
    log = tmp_path / "log.jsonl"
    record = router.route("search the handbook", 0, config,
                          str(log), rerank_searches=10)
    assert record["estimated_cost_usd"] == 0.02
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.015
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("search the handbook", 0, config,
                     str(log), rerank_searches=10)


def test_rerank_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "5", True):
        with pytest.raises(ValueError, match="rerank_searches"):
            router.route("fix the typo", 2000, config, str(log),
                         rerank_searches=bad)
        with pytest.raises(ValueError, match="rerank_searches"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), rerank_searches=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "2", True):
        config["rerank_price_per_1k_usd"] = bad_price
        with pytest.raises(ValueError, match="rerank_price"):
            router.validate_config(config)


def test_cli_rerank_searches_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--rerank-searches", "5", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "rerank searches: 5 ($0.0100 in rerank fees)" in out.stdout
    assert "estimated cost: $0.0115" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("translate the changelog\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--rerank-searches", "5",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "rerank searches: 10 ($0.0200 in rerank fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["rerank_searches"] == 10
    assert summary["rerank_cost_usd"] == 0.02
    assert router.summarise([])["rerank_searches"] == 0


def test_estimate_cost_embedding_fee(config):
    # Cheap at 2000 tokens is $0.0015; embedding 500k tokens
    # at the usual $0.02 per 1M adds $0.01.
    assert router.estimate_cost(
        "cheap", 2000, config, embedding_tokens=500000) == 0.0115
    # A large embedding model at $0.13 per 1M can say so.
    config["embedding_price_per_1m_usd"] = 0.13
    assert router.estimate_cost(
        "cheap", 2000, config, embedding_tokens=500000) == 0.0665
    # Null or 0 means embedding carries no fee.
    for free in (None, 0):
        config["embedding_price_per_1m_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            embedding_tokens=500000) == 0.0015
    # No price declared at all keeps the usual $0.02 rate.
    del config["embedding_price_per_1m_usd"]
    assert router.embedding_cost(config, 1000000) == 0.02


def test_embedding_fee_batch_discounted_not_tiered(config):
    # The batch lane halves embedding rates like chat tokens:
    # half of $0.0015 chat plus half of the $0.01 embedding.
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        embedding_tokens=500000) == 0.00575
    # Service tier and data residency are chat-model lanes;
    # the separate embedding model is unchanged by them.
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        embedding_tokens=500000) == 0.013
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        embedding_tokens=500000) == 0.01165
    # Embedding, file search and rerank fees stack: embed the
    # query, search the index, rerank the candidates.
    assert router.estimate_cost(
        "cheap", 2000, config, embedding_tokens=500000,
        file_searches=4, rerank_searches=5) == 0.0315


def test_route_embedding_tokens_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), embedding_tokens=500000)
    assert record["embedding_tokens"] == 500000
    assert record["embedding_cost_usd"] == 0.01
    assert record["estimated_cost_usd"] == 0.0115
    # Strong baseline embeds on the same model, so the saving
    # is the plain routing saving: $0.018 - $0.0015.
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "embedding_tokens" not in plain


def test_embedding_fee_with_unknown_tokens(tmp_path, config):
    # Embedding bills per token embedded even when chat
    # tokens are unknown, and counts toward the budget.
    log = tmp_path / "log.jsonl"
    record = router.route("index the handbook", 0, config,
                          str(log), embedding_tokens=1000000)
    assert record["estimated_cost_usd"] == 0.02
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.015
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("index the handbook", 0, config,
                     str(log), embedding_tokens=1000000)


def test_embedding_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "500", True):
        with pytest.raises(ValueError, match="embedding_tokens"):
            router.route("fix the typo", 2000, config, str(log),
                         embedding_tokens=bad)
        with pytest.raises(ValueError, match="embedding_tokens"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), embedding_tokens=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.02", True):
        config["embedding_price_per_1m_usd"] = bad_price
        with pytest.raises(ValueError, match="embedding_price"):
            router.validate_config(config)


def test_cli_embedding_tokens_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--embedding-tokens", "500000", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "embedding tokens: 500000 ($0.0100 in embedding fees)" \
        in out.stdout
    assert "estimated cost: $0.0115" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("translate the changelog\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--embedding-tokens", "500000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "embedding tokens: 1000000 ($0.0200 in embedding fees)" \
        in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["embedding_tokens"] == 1000000
    assert summary["embedding_cost_usd"] == 0.02
    assert router.summarise([])["embedding_tokens"] == 0


def test_estimate_cost_transcription_fee(config):
    # Cheap at 2000 tokens is $0.0015; transcribing an hour
    # of recorded audio at $0.0045 a minute adds $0.27.
    assert router.estimate_cost(
        "cheap", 2000, config, transcription_minutes=60) == 0.2715
    # A live lane at $0.017 a minute can say so.
    config["transcription_price_per_minute_usd"] = 0.017
    assert router.estimate_cost(
        "cheap", 2000, config, transcription_minutes=60) == 1.0215
    # Null or 0 means transcription carries no fee.
    for free in (None, 0):
        config["transcription_price_per_minute_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            transcription_minutes=60) == 0.0015
    # No price declared keeps the usual $0.0045 rate, and
    # fractional minutes bill pro rata.
    del config["transcription_price_per_minute_usd"]
    assert router.transcription_cost(config, 2.5) == 0.01125


def test_transcription_fee_flat_across_lanes(config):
    # Batch, service tier and data residency move the chat
    # tokens only; the separate transcription model is flat.
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        transcription_minutes=60) == 0.27075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        transcription_minutes=60) == 0.273
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        transcription_minutes=60) == 0.27165
    # Transcription and embedding stack: transcribe the
    # call, then embed the transcript for search.
    assert router.estimate_cost(
        "cheap", 2000, config, transcription_minutes=60,
        embedding_tokens=500000) == 0.2815


def test_route_transcription_minutes_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), transcription_minutes=60)
    assert record["transcription_minutes"] == 60
    assert record["transcription_cost_usd"] == 0.27
    assert record["estimated_cost_usd"] == 0.2715
    # Strong baseline transcribes on the same model, so the
    # saving is the plain routing saving: $0.018 - $0.0015.
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "transcription_minutes" not in plain


def test_transcription_fee_with_unknown_tokens(tmp_path, config):
    # Transcription bills per minute of audio even when chat
    # tokens are unknown, and counts toward the budget.
    log = tmp_path / "log.jsonl"
    record = router.route("transcribe the call", 0, config,
                          str(log), transcription_minutes=60)
    assert record["estimated_cost_usd"] == 0.27
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.2
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("transcribe the call", 0, config,
                     str(log), transcription_minutes=60)


def test_transcription_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "60", True):
        with pytest.raises(ValueError, match="transcription_minutes"):
            router.route("fix the typo", 2000, config, str(log),
                         transcription_minutes=bad)
        with pytest.raises(ValueError, match="transcription_minutes"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), transcription_minutes=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.0045", True):
        config["transcription_price_per_minute_usd"] = bad_price
        with pytest.raises(ValueError, match="transcription_price"):
            router.validate_config(config)


def test_cli_transcription_minutes_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--transcription-minutes", "10", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "transcription minutes: 10 ($0.0450 in " \
        "transcription fees)" in out.stdout
    assert "estimated cost: $0.0465" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("translate the changelog\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--transcription-minutes", "10",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "transcription minutes: 20 ($0.0900 in " \
        "transcription fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["transcription_minutes"] == 20
    assert summary["transcription_cost_usd"] == 0.09
    assert router.summarise([])["transcription_minutes"] == 0


def test_estimate_cost_tts_fee(config):
    # Cheap at 2000 tokens is $0.0015; speaking 200,000
    # characters at $15 per 1M adds $3.00.
    assert router.estimate_cost(
        "cheap", 2000, config, tts_characters=200000) == 3.0015
    # An HD lane at $30 per 1M can say so.
    config["tts_price_per_1m_characters_usd"] = 30
    assert router.estimate_cost(
        "cheap", 2000, config, tts_characters=200000) == 6.0015
    # Null or 0 means speech carries no fee.
    for free in (None, 0):
        config["tts_price_per_1m_characters_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config, tts_characters=200000) == 0.0015
    # No price declared keeps the usual $15 rate.
    del config["tts_price_per_1m_characters_usd"]
    assert router.tts_cost(config, 10000) == 0.15


def test_tts_fee_flat_across_lanes(config):
    # Batch, service tier and data residency move the chat
    # tokens only; the separate speech model is flat.
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        tts_characters=200000) == 3.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        tts_characters=200000) == 3.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        tts_characters=200000) == 3.00165
    # Speech and transcription stack: a voice task listens
    # to the caller, then speaks its reply.
    assert router.estimate_cost(
        "cheap", 2000, config, tts_characters=200000,
        transcription_minutes=60) == 3.2715


def test_route_tts_characters_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), tts_characters=200000)
    assert record["tts_characters"] == 200000
    assert record["tts_cost_usd"] == 3.0
    assert record["estimated_cost_usd"] == 3.0015
    # Strong baseline speaks on the same model, so the
    # saving is the plain routing saving: $0.018 - $0.0015.
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "tts_characters" not in plain


def test_tts_fee_with_unknown_tokens(tmp_path, config):
    # Speech bills per character even when chat tokens are
    # unknown, and counts toward the budget.
    log = tmp_path / "log.jsonl"
    record = router.route("read the report aloud", 0, config,
                          str(log), tts_characters=200000)
    assert record["estimated_cost_usd"] == 3.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 2
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("read the report aloud", 0, config,
                     str(log), tts_characters=200000)


def test_tts_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "200000", True, 1.5):
        with pytest.raises(ValueError, match="tts_characters"):
            router.route("fix the typo", 2000, config, str(log),
                         tts_characters=bad)
        with pytest.raises(ValueError, match="tts_characters"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), tts_characters=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "15", True):
        config["tts_price_per_1m_characters_usd"] = bad_price
        with pytest.raises(ValueError, match="tts_price"):
            router.validate_config(config)


def test_cli_tts_characters_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--tts-characters", "10000", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "tts characters: 10000 ($0.1500 in speech fees)" \
        in out.stdout
    assert "estimated cost: $0.1515" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("translate the changelog\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--tts-characters", "10000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "tts characters: 20000 ($0.3000 in speech fees)" \
        in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["tts_characters"] == 20000
    assert summary["tts_cost_usd"] == 0.3
    assert router.summarise([])["tts_characters"] == 0


def test_estimate_cost_video_fee(config):
    # Cheap at 2000 tokens is $0.0015; generating 30
    # seconds at $0.10 per second adds $3.00.
    assert router.estimate_cost(
        "cheap", 2000, config, video_seconds=30) == 3.0015
    # A flagship lane at $0.40 per second can say so.
    config["video_price_per_second_usd"] = 0.40
    assert router.estimate_cost(
        "cheap", 2000, config, video_seconds=30) == 12.0015
    # Null or 0 means video carries no fee.
    for free in (None, 0):
        config["video_price_per_second_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config, video_seconds=30) == 0.0015
    # No price declared keeps the usual $0.10 rate, and
    # fractional seconds bill pro rata.
    del config["video_price_per_second_usd"]
    assert router.video_cost(config, 8) == 0.8
    assert router.video_cost(config, 2.5) == 0.25


def test_video_fee_flat_across_lanes(config):
    # Batch, service tier and data residency move the chat
    # tokens only; the separate video model is flat.
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        video_seconds=30) == 3.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        video_seconds=30) == 3.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        video_seconds=30) == 3.00165
    # Video and speech stack: a task generates a clip,
    # then narrates it.
    assert router.estimate_cost(
        "cheap", 2000, config, video_seconds=30,
        tts_characters=10000) == 3.1515


def test_route_video_seconds_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), video_seconds=30)
    assert record["video_seconds"] == 30
    assert record["video_cost_usd"] == 3.0
    assert record["estimated_cost_usd"] == 3.0015
    # Strong baseline generates on the same model, so the
    # saving is the plain routing saving: $0.018 - $0.0015.
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "video_seconds" not in plain


def test_video_fee_with_unknown_tokens(tmp_path, config):
    # Video bills per second even when chat tokens are
    # unknown, and counts toward the budget.
    log = tmp_path / "log.jsonl"
    record = router.route("generate the launch clip", 0, config,
                          str(log), video_seconds=30)
    assert record["estimated_cost_usd"] == 3.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 2
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("generate the launch clip", 0, config,
                     str(log), video_seconds=30)


def test_video_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "30", True):
        with pytest.raises(ValueError, match="video_seconds"):
            router.route("fix the typo", 2000, config, str(log),
                         video_seconds=bad)
        with pytest.raises(ValueError, match="video_seconds"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), video_seconds=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.10", True):
        config["video_price_per_second_usd"] = bad_price
        with pytest.raises(ValueError, match="video_price"):
            router.validate_config(config)


def test_cli_video_seconds_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--video-seconds", "8", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "video seconds: 8 ($0.8000 in video fees)" \
        in out.stdout
    assert "estimated cost: $0.8015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("translate the changelog\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--video-seconds", "8",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "video seconds: 16 ($1.6000 in video fees)" \
        in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["video_seconds"] == 16
    assert summary["video_cost_usd"] == 1.6
    assert router.summarise([])["video_seconds"] == 0


def test_estimate_cost_image_generation_fee(config):
    # Cheap at 2000 tokens is $0.0015; generating 25
    # pictures at $0.04 per image adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config, generated_images=25) == 1.0015
    # An ultra lane at $0.06 per image can say so.
    config["image_generation_price_per_image_usd"] = 0.06
    assert router.estimate_cost(
        "cheap", 2000, config, generated_images=25) == 1.5015
    # Null or 0 means image generation carries no fee.
    for free in (None, 0):
        config["image_generation_price_per_image_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config, generated_images=25) == 0.0015
    # No price declared keeps the usual $0.04 rate.
    del config["image_generation_price_per_image_usd"]
    assert router.image_generation_cost(config, 10) == 0.4


def test_image_generation_fee_flat_across_lanes(config):
    # Batch, service tier and data residency move the chat
    # tokens only; the separate image model is flat.
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        generated_images=25) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        generated_images=25) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        generated_images=25) == 1.00165
    # Images and video stack: a task makes the stills,
    # then the clip.
    assert router.estimate_cost(
        "cheap", 2000, config, generated_images=25,
        video_seconds=8) == 1.8015


def test_route_generated_images_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), generated_images=25)
    assert record["generated_images"] == 25
    assert record["image_generation_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    # Strong baseline generates on the same model, so the
    # saving is the plain routing saving: $0.018 - $0.0015.
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "generated_images" not in plain


def test_image_generation_fee_with_unknown_tokens(tmp_path, config):
    # Pictures bill per image even when chat tokens are
    # unknown, and count toward the budget.
    log = tmp_path / "log.jsonl"
    record = router.route("generate the launch stills", 0, config,
                          str(log), generated_images=25)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("generate the launch stills", 0, config,
                     str(log), generated_images=25)


def test_image_generation_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "25", 2.5, True):
        with pytest.raises(ValueError, match="generated_images"):
            router.route("fix the typo", 2000, config, str(log),
                         generated_images=bad)
        with pytest.raises(ValueError, match="generated_images"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), generated_images=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.04", True):
        config["image_generation_price_per_image_usd"] = bad_price
        with pytest.raises(ValueError,
                           match="image_generation_price"):
            router.validate_config(config)


def test_cli_generated_images_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--generated-images", "10", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "generated images: 10 ($0.4000 in " \
        "image generation fees)" in out.stdout
    assert "estimated cost: $0.4015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("translate the changelog\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--generated-images", "10",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "generated images: 20 ($0.8000 in " \
        "image generation fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["generated_images"] == 20
    assert summary["image_generation_cost_usd"] == 0.8
    assert router.summarise([])["generated_images"] == 0

def test_estimate_cost_ocr_fee(config):
    # Cheap at 2000 tokens is $0.0015; reading 250
    # scanned pages at $4 per 1,000 adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config, ocr_pages=250) == 1.0015
    # A plain-text lane at $1.50 per 1,000 can say so.
    config["ocr_price_per_1k_pages_usd"] = 1.5
    assert router.estimate_cost(
        "cheap", 2000, config, ocr_pages=250) == 0.3765
    # Null or 0 means OCR carries no fee.
    for free in (None, 0):
        config["ocr_price_per_1k_pages_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config, ocr_pages=250) == 0.0015
    # No price declared keeps the usual $4 rate.
    del config["ocr_price_per_1k_pages_usd"]
    assert router.ocr_cost(config, 100) == 0.4


def test_ocr_fee_flat_across_lanes(config):
    # Batch, service tier and data residency move the chat
    # tokens only; the separate OCR model is flat.
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        ocr_pages=250) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        ocr_pages=250) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        ocr_pages=250) == 1.00165
    # OCR and embedding stack: read the corpus, then
    # index it (1M embedding tokens at $0.02).
    assert router.estimate_cost(
        "cheap", 2000, config, ocr_pages=250,
        embedding_tokens=1_000_000) == 1.0215


def test_route_ocr_pages_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), ocr_pages=250)
    assert record["ocr_pages"] == 250
    assert record["ocr_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    # Strong baseline reads on the same OCR model, so the
    # saving is the plain routing saving: $0.018 - $0.0015.
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "ocr_pages" not in plain


def test_ocr_fee_with_unknown_tokens(tmp_path, config):
    # Pages bill per page even when chat tokens are
    # unknown, and count toward the budget.
    log = tmp_path / "log.jsonl"
    record = router.route("read the scanned archive", 0, config,
                          str(log), ocr_pages=250)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("read the scanned archive", 0, config,
                     str(log), ocr_pages=250)


def test_ocr_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "250", 2.5, True):
        with pytest.raises(ValueError, match="ocr_pages"):
            router.route("fix the typo", 2000, config, str(log),
                         ocr_pages=bad)
        with pytest.raises(ValueError, match="ocr_pages"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), ocr_pages=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "4", True):
        config["ocr_price_per_1k_pages_usd"] = bad_price
        with pytest.raises(ValueError,
                           match="ocr_price_per_1k_pages"):
            router.validate_config(config)


def test_cli_ocr_pages_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--ocr-pages", "250", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "ocr pages: 250 ($1.0000 in OCR fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("translate the changelog\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--ocr-pages", "250",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "ocr pages: 500 ($2.0000 in OCR fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["ocr_pages"] == 500
    assert summary["ocr_cost_usd"] == 2.0
    assert router.summarise([])["ocr_pages"] == 0

def test_estimate_cost_translation_fee(config):
    # Cheap at 2000 tokens is $0.0015; translating
    # 50,000 source characters at $20 per 1M adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        translation_characters=50_000) == 1.0015
    # A cheaper lane at $10 per 1M can say so.
    config["translation_price_per_1m_characters_usd"] = 10
    assert router.estimate_cost(
        "cheap", 2000, config,
        translation_characters=50_000) == 0.5015
    # Null or 0 means translation carries no fee.
    for free in (None, 0):
        config["translation_price_per_1m_characters_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            translation_characters=50_000) == 0.0015
    # No price declared keeps the usual $20 rate.
    del config["translation_price_per_1m_characters_usd"]
    assert router.translation_cost(config, 100_000) == 2.0


def test_translation_fee_flat_across_lanes(config):
    # Batch, service tier and data residency move the chat
    # tokens only; the separate translation model is flat.
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        translation_characters=50_000) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        translation_characters=50_000) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        translation_characters=50_000) == 1.00165
    # OCR and translation stack: read the document, then
    # translate it (250 pages at $4 per 1,000).
    assert router.estimate_cost(
        "cheap", 2000, config, ocr_pages=250,
        translation_characters=50_000) == 2.0015


def test_route_translation_characters_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("translate the changelog", 2000, config,
                          str(log), translation_characters=50_000)
    assert record["translation_characters"] == 50_000
    assert record["translation_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    # Strong baseline translates on the same model, so the
    # saving is the plain routing saving: $0.018 - $0.0015.
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "translation_characters" not in plain


def test_translation_fee_with_unknown_tokens(tmp_path, config):
    # Characters bill per character even when chat tokens
    # are unknown, and count toward the budget.
    log = tmp_path / "log.jsonl"
    record = router.route("translate the archive", 0, config,
                          str(log), translation_characters=50_000)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("translate the archive", 0, config,
                     str(log), translation_characters=50_000)


def test_translation_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "50000", 2.5, True):
        with pytest.raises(ValueError,
                           match="translation_characters"):
            router.route("fix the typo", 2000, config, str(log),
                         translation_characters=bad)
        with pytest.raises(ValueError,
                           match="translation_characters"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               translation_characters=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "20", True):
        config["translation_price_per_1m_characters_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="translation_price_per_1m_characters"):
            router.validate_config(config)


def test_cli_translation_characters_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--translation-characters", "50000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "translation characters: 50000 " \
        "($1.0000 in translation fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("translate the changelog\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--translation-characters", "50000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "translation characters: 100000 " \
        "($2.0000 in translation fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["translation_characters"] == 100_000
    assert summary["translation_cost_usd"] == 2.0
    assert router.summarise([])["translation_characters"] == 0


def test_estimate_cost_music_fee(config):
    # Cheap at 2000 tokens is $0.0015; generating two
    # minutes of music at $0.15 per minute adds $0.30.
    assert router.estimate_cost(
        "cheap", 2000, config,
        music_minutes=2) == 0.3015
    # Fractional minutes bill pro rata: a 30-second sting.
    assert router.estimate_cost(
        "cheap", 2000, config,
        music_minutes=0.5) == 0.0765
    # A hosted lane at $0.60 per minute can say so.
    config["music_price_per_minute_usd"] = 0.60
    assert router.estimate_cost(
        "cheap", 2000, config,
        music_minutes=2) == 1.2015
    # Null or 0 means music generation carries no fee.
    for free in (None, 0):
        config["music_price_per_minute_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            music_minutes=2) == 0.0015
    # No price declared keeps the usual $0.15 rate.
    del config["music_price_per_minute_usd"]
    assert router.music_cost(config, 2) == 0.3


def test_music_fee_flat_across_lanes(config):
    # Batch, service tier and data residency move the chat
    # tokens only; the separate music model is flat.
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        music_minutes=2) == 0.30075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        music_minutes=2) == 0.303
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        music_minutes=2) == 0.30165
    # Video and music stack: make the clip, then score it
    # (8 seconds at $0.10 per second).
    assert router.estimate_cost(
        "cheap", 2000, config, video_seconds=8,
        music_minutes=2) == 1.1015


def test_route_music_minutes_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), music_minutes=2)
    assert record["music_minutes"] == 2
    assert record["music_cost_usd"] == 0.3
    assert record["estimated_cost_usd"] == 0.3015
    # Strong baseline composes on the same model, so the
    # saving is the plain routing saving: $0.018 - $0.0015.
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "music_minutes" not in plain


def test_music_fee_with_unknown_tokens(tmp_path, config):
    # Music bills per minute even when chat tokens are
    # unknown, and counts toward the budget.
    log = tmp_path / "log.jsonl"
    record = router.route("compose the theme", 0, config,
                          str(log), music_minutes=2)
    assert record["estimated_cost_usd"] == 0.3
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.2
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("compose the theme", 0, config,
                     str(log), music_minutes=2)


def test_music_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "2", True):
        with pytest.raises(ValueError,
                           match="music_minutes"):
            router.route("fix the typo", 2000, config, str(log),
                         music_minutes=bad)
        with pytest.raises(ValueError,
                           match="music_minutes"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               music_minutes=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.15", True):
        config["music_price_per_minute_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="music_price_per_minute"):
            router.validate_config(config)


def test_cli_music_minutes_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--music-minutes", "2",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "music minutes: 2.0 " \
        "($0.3000 in music generation fees)" in out.stdout
    assert "estimated cost: $0.3015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("compose the launch track\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--music-minutes", "2",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "music minutes: 4.0 " \
        "($0.6000 in music generation fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["music_minutes"] == 4.0
    assert summary["music_cost_usd"] == 0.6
    assert router.summarise([])["music_minutes"] == 0

def test_estimate_cost_dubbing_fee(config):
    # Cheap at 2000 tokens is $0.0015; two billed
    # dubbing minutes at $0.50 per minute add $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        dubbing_minutes=2) == 1.0015
    # Fractional minutes bill pro rata.
    assert router.estimate_cost(
        "cheap", 2000, config,
        dubbing_minutes=0.5) == 0.2515
    # An expressive lane at $2.20 per minute can say so.
    config["dubbing_price_per_minute_usd"] = 2.20
    assert router.estimate_cost(
        "cheap", 2000, config,
        dubbing_minutes=2) == 4.4015
    for free in (None, 0):
        config["dubbing_price_per_minute_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            dubbing_minutes=2) == 0.0015
    del config["dubbing_price_per_minute_usd"]
    assert router.dubbing_cost(config, 2) == 1.0


def test_dubbing_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        dubbing_minutes=2) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        dubbing_minutes=2) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        dubbing_minutes=2) == 1.00165
    # Translation and dubbing stack.
    assert router.estimate_cost(
        "cheap", 2000, config,
        translation_characters=50_000,
        dubbing_minutes=2) == 2.0015


def test_route_dubbing_minutes_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), dubbing_minutes=2)
    assert record["dubbing_minutes"] == 2
    assert record["dubbing_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "dubbing_minutes" not in plain


def test_dubbing_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("dub the launch video", 0, config,
                          str(log), dubbing_minutes=2)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("dub the launch video", 0, config,
                     str(log), dubbing_minutes=2)


def test_dubbing_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "2", True):
        with pytest.raises(ValueError,
                           match="dubbing_minutes"):
            router.route("fix the typo", 2000, config, str(log),
                         dubbing_minutes=bad)
        with pytest.raises(ValueError,
                           match="dubbing_minutes"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               dubbing_minutes=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.50", True):
        config["dubbing_price_per_minute_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="dubbing_price_per_minute"):
            router.validate_config(config)


def test_cli_dubbing_minutes_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--dubbing-minutes", "2",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "dubbing minutes: 2.0 " \
        "($1.0000 in dubbing fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("dub the launch video\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--dubbing-minutes", "2",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "dubbing minutes: 4.0 " \
        "($2.0000 in dubbing fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["dubbing_minutes"] == 4.0
    assert summary["dubbing_cost_usd"] == 2.0
    assert router.summarise([])["dubbing_minutes"] == 0


def test_estimate_cost_sound_effect_fee(config):
    # Cheap at 2000 tokens is $0.0015; two sound effect
    # minutes at $0.12 per minute add $0.24.
    assert router.estimate_cost(
        "cheap", 2000, config,
        sound_effect_minutes=2) == 0.2415
    # Fractional minutes bill pro rata.
    assert router.estimate_cost(
        "cheap", 2000, config,
        sound_effect_minutes=0.5) == 0.0615
    # A pricier lane can say so.
    config["sound_effect_price_per_minute_usd"] = 0.60
    assert router.estimate_cost(
        "cheap", 2000, config,
        sound_effect_minutes=2) == 1.2015
    for free in (None, 0):
        config["sound_effect_price_per_minute_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            sound_effect_minutes=2) == 0.0015
    del config["sound_effect_price_per_minute_usd"]
    assert router.sound_effect_cost(config, 2) == 0.24


def test_sound_effect_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        sound_effect_minutes=2) == 0.24075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        sound_effect_minutes=2) == 0.243
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        sound_effect_minutes=2) == 0.24165
    # Music and sound effects stack.
    assert router.estimate_cost(
        "cheap", 2000, config, music_minutes=2,
        sound_effect_minutes=2) == 0.5415


def test_route_sound_effect_minutes_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), sound_effect_minutes=2)
    assert record["sound_effect_minutes"] == 2
    assert record["sound_effect_cost_usd"] == 0.24
    assert record["estimated_cost_usd"] == 0.2415
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "sound_effect_minutes" not in plain


def test_sound_effect_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("make rain sounds", 0, config,
                          str(log), sound_effect_minutes=2)
    assert record["estimated_cost_usd"] == 0.24
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.1
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("make rain sounds", 0, config,
                     str(log), sound_effect_minutes=2)


def test_sound_effect_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "2", True):
        with pytest.raises(ValueError,
                           match="sound_effect_minutes"):
            router.route("fix the typo", 2000, config, str(log),
                         sound_effect_minutes=bad)
        with pytest.raises(ValueError,
                           match="sound_effect_minutes"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               sound_effect_minutes=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.12", True):
        config["sound_effect_price_per_minute_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="sound_effect_price_per_minute"):
            router.validate_config(config)


def test_cli_sound_effect_minutes_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--sound-effect-minutes", "2",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "sound effect minutes: 2.0 " \
        "($0.2400 in sound effect fees)" in out.stdout
    assert "estimated cost: $0.2415" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("make rain sounds\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--sound-effect-minutes", "2",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "sound effect minutes: 4.0 " \
        "($0.4800 in sound effect fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["sound_effect_minutes"] == 4.0
    assert summary["sound_effect_cost_usd"] == 0.48
    assert router.summarise([])["sound_effect_minutes"] == 0


def test_estimate_cost_avatar_fee(config):
    # Cheap at 2000 tokens is $0.0015; one avatar
    # minute at $0.99 per minute adds $0.99.
    assert router.estimate_cost(
        "cheap", 2000, config,
        avatar_minutes=1) == 0.9915
    # Fractional minutes bill pro rata.
    assert router.estimate_cost(
        "cheap", 2000, config,
        avatar_minutes=0.5) == 0.4965
    # A pricier engine can say so.
    config["avatar_price_per_minute_usd"] = 3.00
    assert router.estimate_cost(
        "cheap", 2000, config,
        avatar_minutes=1) == 3.0015
    for free in (None, 0):
        config["avatar_price_per_minute_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            avatar_minutes=1) == 0.0015
    del config["avatar_price_per_minute_usd"]
    assert router.avatar_cost(config, 1) == 0.99


def test_avatar_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        avatar_minutes=1) == 0.99075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        avatar_minutes=1) == 0.993
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        avatar_minutes=1) == 0.99165
    # Avatar and generated clip fees stack.
    assert router.estimate_cost(
        "cheap", 2000, config, video_seconds=8,
        avatar_minutes=1) == 1.7915


def test_route_avatar_minutes_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), avatar_minutes=1)
    assert record["avatar_minutes"] == 1
    assert record["avatar_cost_usd"] == 0.99
    assert record["estimated_cost_usd"] == 0.9915
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "avatar_minutes" not in plain


def test_avatar_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("make a presenter video", 0, config,
                          str(log), avatar_minutes=1)
    assert record["estimated_cost_usd"] == 0.99
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("make a presenter video", 0, config,
                     str(log), avatar_minutes=1)


def test_avatar_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "1", True):
        with pytest.raises(ValueError,
                           match="avatar_minutes"):
            router.route("fix the typo", 2000, config, str(log),
                         avatar_minutes=bad)
        with pytest.raises(ValueError,
                           match="avatar_minutes"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               avatar_minutes=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.99", True):
        config["avatar_price_per_minute_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="avatar_price_per_minute"):
            router.validate_config(config)


def test_cli_avatar_minutes_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--avatar-minutes", "1",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "avatar minutes: 1.0 " \
        "($0.9900 in avatar video fees)" in out.stdout
    assert "estimated cost: $0.9915" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("make a presenter video\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--avatar-minutes", "1",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "avatar minutes: 2.0 " \
        "($1.9800 in avatar video fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["avatar_minutes"] == 2.0
    assert summary["avatar_cost_usd"] == 1.98
    assert router.summarise([])["avatar_minutes"] == 0


def test_estimate_cost_browser_fee(config):
    # Cheap at 2000 tokens is $0.0015; half an hour in
    # a hosted browser at $0.10 per hour adds $0.05.
    assert router.estimate_cost(
        "cheap", 2000, config,
        browser_minutes=30) == 0.0515
    # A session under a minute bills the 1-minute
    # minimum: 1/60 hour at $0.10 is $0.001667.
    assert router.estimate_cost(
        "cheap", 2000, config,
        browser_minutes=0.5) == 0.003167
    assert router.browser_billed_minutes(0) == 0
    assert router.browser_billed_minutes(None) == 0
    # A pricier plan can say so.
    config["browser_price_per_hour_usd"] = 0.12
    assert router.estimate_cost(
        "cheap", 2000, config,
        browser_minutes=30) == 0.0615
    for free in (None, 0):
        config["browser_price_per_hour_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            browser_minutes=30) == 0.0015
    del config["browser_price_per_hour_usd"]
    assert router.browser_cost(config, 60) == 0.10


def test_browser_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        browser_minutes=30) == 0.05075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        browser_minutes=30) == 0.053
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        browser_minutes=30) == 0.05165
    # Browser and code container fees stack.
    assert router.estimate_cost(
        "cheap", 2000, config, code_execution_minutes=20,
        browser_minutes=30) == 0.0815


def test_route_browser_minutes_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), browser_minutes=30)
    assert record["browser_minutes"] == 30
    assert record["browser_billed_minutes"] == 30
    assert record["browser_cost_usd"] == 0.05
    assert record["estimated_cost_usd"] == 0.0515
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "browser_minutes" not in plain


def test_browser_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("check the checkout page", 0, config,
                          str(log), browser_minutes=60)
    assert record["estimated_cost_usd"] == 0.10
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.05
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("check the checkout page", 0, config,
                     str(log), browser_minutes=60)


def test_browser_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "30", True):
        with pytest.raises(ValueError,
                           match="browser_minutes"):
            router.route("fix the typo", 2000, config, str(log),
                         browser_minutes=bad)
        with pytest.raises(ValueError,
                           match="browser_minutes"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               browser_minutes=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.10", True):
        config["browser_price_per_hour_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="browser_price_per_hour"):
            router.validate_config(config)


def test_cli_browser_minutes_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--browser-minutes", "30",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "browser minutes: 30.0 " \
        "(30.0 billed, $0.0500 in " \
        "browser session fees)" in out.stdout
    assert "estimated cost: $0.0515" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("check the checkout page\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--browser-minutes", "30",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "browser minutes: 60.0 " \
        "(60.0 billed, $0.1000 in " \
        "browser session fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["browser_minutes"] == 60.0
    assert summary["browser_billed_minutes"] == 60.0
    assert summary["browser_cost_usd"] == 0.10
    assert router.summarise([])["browser_minutes"] == 0


def test_estimate_cost_voice_call_fee(config):
    # Cheap at 2000 tokens is $0.0015; ten minutes on
    # a voice call at $0.07 per minute adds $0.70.
    assert router.estimate_cost(
        "cheap", 2000, config,
        voice_call_minutes=10) == 0.7015
    # A call under 10 seconds bills the 10-second
    # minimum: 1/6 minute at $0.07 is $0.011667.
    assert router.estimate_cost(
        "cheap", 2000, config,
        voice_call_minutes=0.1) == 0.013167
    assert router.voice_call_billed_minutes(0) == 0
    assert router.voice_call_billed_minutes(None) == 0
    # A pricier all-in lane can say so.
    config["voice_call_price_per_minute_usd"] = 0.12
    assert router.estimate_cost(
        "cheap", 2000, config,
        voice_call_minutes=10) == 1.2015
    for free in (None, 0):
        config["voice_call_price_per_minute_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            voice_call_minutes=10) == 0.0015
    del config["voice_call_price_per_minute_usd"]
    assert router.voice_call_cost(config, 10) == 0.70


def test_voice_call_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        voice_call_minutes=10) == 0.70075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        voice_call_minutes=10) == 0.703
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        voice_call_minutes=10) == 0.70165
    # Voice call and browser session fees stack.
    assert router.estimate_cost(
        "cheap", 2000, config, browser_minutes=30,
        voice_call_minutes=10) == 0.7515


def test_route_voice_call_minutes_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), voice_call_minutes=10)
    assert record["voice_call_minutes"] == 10
    assert record["voice_call_billed_minutes"] == 10
    assert record["voice_call_cost_usd"] == 0.70
    assert record["estimated_cost_usd"] == 0.7015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "voice_call_minutes" not in plain


def test_voice_call_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("call the customer back", 0, config,
                          str(log), voice_call_minutes=10)
    assert record["estimated_cost_usd"] == 0.70
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.50
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("call the customer back", 0, config,
                     str(log), voice_call_minutes=10)


def test_voice_call_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "10", True):
        with pytest.raises(ValueError,
                           match="voice_call_minutes"):
            router.route("fix the typo", 2000, config, str(log),
                         voice_call_minutes=bad)
        with pytest.raises(ValueError,
                           match="voice_call_minutes"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               voice_call_minutes=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.07", True):
        config["voice_call_price_per_minute_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="voice_call_price_per_minute"):
            router.validate_config(config)


def test_cli_voice_call_minutes_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--voice-call-minutes", "10",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "voice call minutes: 10.0 " \
        "(10.0 billed, $0.7000 in " \
        "voice call fees)" in out.stdout
    assert "estimated cost: $0.7015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("call the customer back\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--voice-call-minutes", "10",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "voice call minutes: 20.0 " \
        "(20.0 billed, $1.4000 in " \
        "voice call fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["voice_call_minutes"] == 20.0
    assert summary["voice_call_billed_minutes"] == 20.0
    assert summary["voice_call_cost_usd"] == 1.40
    assert router.summarise([])["voice_call_minutes"] == 0


def test_estimate_cost_sms_fee(config):
    # Cheap at 2000 tokens is $0.0015; 100 SMS segments
    # at $0.0083 per segment adds $0.83.
    assert router.estimate_cost(
        "cheap", 2000, config,
        sms_segments=100) == 0.8315
    # Each segment bills, so one segment is one fee.
    assert router.sms_cost(config, 1) == 0.0083
    assert router.sms_cost(config, 0) == 0.0
    assert router.sms_cost(config, None) == 0.0
    # An all-in lane with the carrier fee can say so.
    config["sms_price_per_segment_usd"] = 0.0125
    assert router.estimate_cost(
        "cheap", 2000, config,
        sms_segments=100) == 1.2515
    for free in (None, 0):
        config["sms_price_per_segment_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            sms_segments=100) == 0.0015
    del config["sms_price_per_segment_usd"]
    assert router.sms_cost(config, 100) == 0.83


def test_sms_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        sms_segments=100) == 0.83075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        sms_segments=100) == 0.833
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        sms_segments=100) == 0.83165
    # SMS and voice call fees stack.
    assert router.estimate_cost(
        "cheap", 2000, config, voice_call_minutes=10,
        sms_segments=100) == 1.5315


def test_route_sms_segments_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), sms_segments=100)
    assert record["sms_segments"] == 100
    assert record["sms_cost_usd"] == 0.83
    assert record["estimated_cost_usd"] == 0.8315
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "sms_segments" not in plain


def test_sms_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("text the customer back", 0, config,
                          str(log), sms_segments=100)
    assert record["estimated_cost_usd"] == 0.83
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.50
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("text the customer back", 0, config,
                     str(log), sms_segments=100)


def test_sms_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "100", True, 1.5):
        with pytest.raises(ValueError,
                           match="sms_segments"):
            router.route("fix the typo", 2000, config, str(log),
                         sms_segments=bad)
        with pytest.raises(ValueError,
                           match="sms_segments"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               sms_segments=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.0083", True):
        config["sms_price_per_segment_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="sms_price_per_segment"):
            router.validate_config(config)


def test_cli_sms_segments_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--sms-segments", "100",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "sms segments: 100 " \
        "($0.8300 in SMS fees)" in out.stdout
    assert "estimated cost: $0.8315" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("text the customer back\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--sms-segments", "100",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "sms segments: 200 " \
        "($1.6600 in SMS fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["sms_segments"] == 200
    assert summary["sms_cost_usd"] == 1.66
    assert router.summarise([])["sms_segments"] == 0


def test_estimate_cost_email_fee(config):
    # Cheap at 2000 tokens is $0.0015; 10,000 email
    # recipients at $0.10 per 1,000 adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        email_sends=10000) == 1.0015
    # Sending bills per recipient, pro rata per 1,000.
    assert router.email_cost(config, 1) == 0.0001
    assert router.email_cost(config, 0) == 0.0
    assert router.email_cost(config, None) == 0.0
    # An Essentials-plan lane can say so.
    config["email_price_per_1k_usd"] = 0.16
    assert router.estimate_cost(
        "cheap", 2000, config,
        email_sends=10000) == 1.6015
    for free in (None, 0):
        config["email_price_per_1k_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            email_sends=10000) == 0.0015
    del config["email_price_per_1k_usd"]
    assert router.email_cost(config, 10000) == 1.0


def test_email_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        email_sends=10000) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        email_sends=10000) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        email_sends=10000) == 1.00165
    # Email and SMS fees stack.
    assert router.estimate_cost(
        "cheap", 2000, config, sms_segments=100,
        email_sends=10000) == 1.8315


def test_route_email_sends_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), email_sends=10000)
    assert record["email_sends"] == 10000
    assert record["email_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "email_sends" not in plain


def test_email_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("email the customer back", 0, config,
                          str(log), email_sends=10000)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.50
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("email the customer back", 0, config,
                     str(log), email_sends=10000)


def test_email_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "10000", True, 1.5):
        with pytest.raises(ValueError,
                           match="email_sends"):
            router.route("fix the typo", 2000, config, str(log),
                         email_sends=bad)
        with pytest.raises(ValueError,
                           match="email_sends"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               email_sends=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.10", True):
        config["email_price_per_1k_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="email_price_per_1k"):
            router.validate_config(config)


def test_cli_email_sends_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--email-sends", "10000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "email sends: 10000 " \
        "($1.0000 in email fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("email the customer back\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--email-sends", "10000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "email sends: 20000 " \
        "($2.0000 in email fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["email_sends"] == 20000
    assert summary["email_cost_usd"] == 2.0
    assert router.summarise([])["email_sends"] == 0


def test_estimate_cost_whatsapp_fee(config):
    # Cheap at 2000 tokens is $0.0015; 1,000 WhatsApp
    # messages at $0.0034 each adds $3.40.
    assert router.estimate_cost(
        "cheap", 2000, config,
        whatsapp_messages=1000) == 3.4015
    # Billing is per delivered message.
    assert router.whatsapp_cost(config, 1) == 0.0034
    assert router.whatsapp_cost(config, 0) == 0.0
    assert router.whatsapp_cost(config, None) == 0.0
    # A marketing lane can say so.
    config["whatsapp_price_per_message_usd"] = 0.025
    assert router.estimate_cost(
        "cheap", 2000, config,
        whatsapp_messages=1000) == 25.0015
    for free in (None, 0):
        config["whatsapp_price_per_message_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            whatsapp_messages=1000) == 0.0015
    del config["whatsapp_price_per_message_usd"]
    assert router.whatsapp_cost(config, 1000) == 3.4


def test_whatsapp_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        whatsapp_messages=1000) == 3.40075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        whatsapp_messages=1000) == 3.403
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        whatsapp_messages=1000) == 3.40165
    # WhatsApp and email fees stack.
    assert router.estimate_cost(
        "cheap", 2000, config, email_sends=10000,
        whatsapp_messages=1000) == 4.4015


def test_route_whatsapp_messages_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), whatsapp_messages=1000)
    assert record["whatsapp_messages"] == 1000
    assert record["whatsapp_cost_usd"] == 3.4
    assert record["estimated_cost_usd"] == 3.4015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "whatsapp_messages" not in plain


def test_whatsapp_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("message the customer back", 0, config,
                          str(log), whatsapp_messages=1000)
    assert record["estimated_cost_usd"] == 3.4
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 1.0
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("message the customer back", 0, config,
                     str(log), whatsapp_messages=1000)


def test_whatsapp_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "1000", True, 1.5):
        with pytest.raises(ValueError,
                           match="whatsapp_messages"):
            router.route("fix the typo", 2000, config, str(log),
                         whatsapp_messages=bad)
        with pytest.raises(ValueError,
                           match="whatsapp_messages"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               whatsapp_messages=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.0034", True):
        config["whatsapp_price_per_message_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="whatsapp_price_per_message"):
            router.validate_config(config)


def test_cli_whatsapp_messages_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--whatsapp-messages", "1000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "whatsapp messages: 1000 " \
        "($3.4000 in WhatsApp fees)" in out.stdout
    assert "estimated cost: $3.4015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("message the customer back\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--whatsapp-messages", "1000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "whatsapp messages: 2000 " \
        "($6.8000 in WhatsApp fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["whatsapp_messages"] == 2000
    assert summary["whatsapp_cost_usd"] == 6.8
    assert router.summarise([])["whatsapp_messages"] == 0


def test_estimate_cost_otp_fee(config):
    # Cheap at 2000 tokens is $0.0015; 100 successful
    # verifications at $0.05 each adds $5.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        otp_verifications=100) == 5.0015
    # Billing is per successful verification.
    assert router.otp_cost(config, 1) == 0.05
    assert router.otp_cost(config, 0) == 0.0
    assert router.otp_cost(config, None) == 0.0
    # A pricier verification lane can say so.
    config["otp_price_per_verification_usd"] = 0.06084
    assert router.estimate_cost(
        "cheap", 2000, config,
        otp_verifications=100) == 6.0855
    for free in (None, 0):
        config["otp_price_per_verification_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            otp_verifications=100) == 0.0015
    del config["otp_price_per_verification_usd"]
    assert router.otp_cost(config, 100) == 5.0


def test_otp_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        otp_verifications=100) == 5.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        otp_verifications=100) == 5.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        otp_verifications=100) == 5.00165
    # The verification fee stacks with the SMS channel
    # fee for sending the codes.
    assert router.estimate_cost(
        "cheap", 2000, config, sms_segments=100,
        otp_verifications=100) == 5.8315


def test_route_otp_verifications_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), otp_verifications=100)
    assert record["otp_verifications"] == 100
    assert record["otp_cost_usd"] == 5.0
    assert record["estimated_cost_usd"] == 5.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "otp_verifications" not in plain


def test_otp_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("verify the new user", 0, config,
                          str(log), otp_verifications=100)
    assert record["estimated_cost_usd"] == 5.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 1.0
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("verify the new user", 0, config,
                     str(log), otp_verifications=100)


def test_otp_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "100", True, 1.5):
        with pytest.raises(ValueError,
                           match="otp_verifications"):
            router.route("fix the typo", 2000, config, str(log),
                         otp_verifications=bad)
        with pytest.raises(ValueError,
                           match="otp_verifications"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               otp_verifications=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.05", True):
        config["otp_price_per_verification_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="otp_price_per_verification"):
            router.validate_config(config)


def test_cli_otp_verifications_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--otp-verifications", "10",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "otp verifications: 10 " \
        "($0.5000 in OTP fees)" in out.stdout
    assert "estimated cost: $0.5015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("verify the new user\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--otp-verifications", "10",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "otp verifications: 20 " \
        "($1.0000 in OTP fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["otp_verifications"] == 20
    assert summary["otp_cost_usd"] == 1.0
    assert router.summarise([])["otp_verifications"] == 0


def test_estimate_cost_geocoding_fee(config):
    # Cheap at 2000 tokens is $0.0015; 200 geocoding
    # requests at $5.00 per 1,000 adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        geocoding_requests=200) == 1.0015
    # Billing is per 1,000 requests, pro rata.
    assert router.geocoding_cost(config, 1) == 0.005
    assert router.geocoding_cost(config, 0) == 0.0
    assert router.geocoding_cost(config, None) == 0.0
    # A cheaper maps lane can say so.
    config["geocoding_price_per_1k_usd"] = 0.5
    assert router.estimate_cost(
        "cheap", 2000, config,
        geocoding_requests=200) == 0.1015
    for free in (None, 0):
        config["geocoding_price_per_1k_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            geocoding_requests=200) == 0.0015
    del config["geocoding_price_per_1k_usd"]
    assert router.geocoding_cost(config, 200) == 1.0


def test_geocoding_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        geocoding_requests=200) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        geocoding_requests=200) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        geocoding_requests=200) == 1.00165
    # The geocoding fee stacks with the OTP fee.
    assert router.estimate_cost(
        "cheap", 2000, config, otp_verifications=100,
        geocoding_requests=200) == 6.0015


def test_route_geocoding_requests_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), geocoding_requests=200)
    assert record["geocoding_requests"] == 200
    assert record["geocoding_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "geocoding_requests" not in plain


def test_geocoding_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("map the customer addresses", 0, config,
                          str(log), geocoding_requests=200)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("map the customer addresses", 0, config,
                     str(log), geocoding_requests=200)


def test_geocoding_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "200", True, 1.5):
        with pytest.raises(ValueError,
                           match="geocoding_requests"):
            router.route("fix the typo", 2000, config, str(log),
                         geocoding_requests=bad)
        with pytest.raises(ValueError,
                           match="geocoding_requests"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               geocoding_requests=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "5.0", True):
        config["geocoding_price_per_1k_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="geocoding_price_per_1k"):
            router.validate_config(config)


def test_cli_geocoding_requests_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--geocoding-requests", "200",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "geocoding requests: 200 " \
        "($1.0000 in geocoding fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("map the customer addresses\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--geocoding-requests", "200",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "geocoding requests: 400 " \
        "($2.0000 in geocoding fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["geocoding_requests"] == 400
    assert summary["geocoding_cost_usd"] == 2.0
    assert router.summarise([])["geocoding_requests"] == 0


def test_estimate_cost_identity_fee(config):
    # Cheap at 2000 tokens is $0.0015; 10 completed
    # identity checks at $1.50 each adds $15.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        identity_checks=10) == 15.0015
    assert router.identity_cost(config, 1) == 1.5
    assert router.identity_cost(config, 0) == 0.0
    assert router.identity_cost(config, None) == 0.0
    # A cheaper identity lane can say so.
    config["identity_price_per_check_usd"] = 0.5
    assert router.estimate_cost(
        "cheap", 2000, config,
        identity_checks=10) == 5.0015
    for free in (None, 0):
        config["identity_price_per_check_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            identity_checks=10) == 0.0015
    del config["identity_price_per_check_usd"]
    assert router.identity_cost(config, 10) == 15.0


def test_identity_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        identity_checks=10) == 15.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        identity_checks=10) == 15.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        identity_checks=10) == 15.00165
    # The identity fee stacks with OTP and geocoding.
    assert router.estimate_cost(
        "cheap", 2000, config, otp_verifications=100,
        geocoding_requests=200,
        identity_checks=10) == 21.0015


def test_route_identity_checks_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), identity_checks=10)
    assert record["identity_checks"] == 10
    assert record["identity_cost_usd"] == 15.0
    assert record["estimated_cost_usd"] == 15.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "identity_checks" not in plain


def test_identity_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("verify the new signups", 0, config,
                          str(log), identity_checks=10)
    assert record["estimated_cost_usd"] == 15.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("verify the new signups", 0, config,
                     str(log), identity_checks=10)


def test_identity_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "10", True, 1.5):
        with pytest.raises(ValueError,
                           match="identity_checks"):
            router.route("fix the typo", 2000, config, str(log),
                         identity_checks=bad)
        with pytest.raises(ValueError,
                           match="identity_checks"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               identity_checks=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "1.5", True):
        config["identity_price_per_check_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="identity_price_per_check"):
            router.validate_config(config)


def test_cli_identity_checks_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--identity-checks", "2",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "identity checks: 2 " \
        "($3.0000 in identity fees)" in out.stdout
    assert "estimated cost: $3.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("verify the new signups\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--identity-checks", "2",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "identity checks: 4 " \
        "($6.0000 in identity fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["identity_checks"] == 4
    assert summary["identity_cost_usd"] == 6.0
    assert router.summarise([])["identity_checks"] == 0


def test_estimate_cost_signature_fee(config):
    # Cheap at 2000 tokens is $0.0015; 10 signature
    # envelopes at $1.25 each adds $12.50.
    assert router.estimate_cost(
        "cheap", 2000, config,
        signature_envelopes=10) == 12.5015
    assert router.signature_cost(config, 1) == 1.25
    assert router.signature_cost(config, 0) == 0.0
    assert router.signature_cost(config, None) == 0.0
    # A cheaper signature lane can say so.
    config["signature_price_per_envelope_usd"] = 0.5
    assert router.estimate_cost(
        "cheap", 2000, config,
        signature_envelopes=10) == 5.0015
    for free in (None, 0):
        config["signature_price_per_envelope_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            signature_envelopes=10) == 0.0015
    del config["signature_price_per_envelope_usd"]
    assert router.signature_cost(config, 10) == 12.5


def test_signature_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        signature_envelopes=10) == 12.50075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        signature_envelopes=10) == 12.503
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        signature_envelopes=10) == 12.50165
    # The signature fee stacks with identity checks.
    assert router.estimate_cost(
        "cheap", 2000, config, identity_checks=10,
        signature_envelopes=10) == 27.5015


def test_route_signature_envelopes_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), signature_envelopes=10)
    assert record["signature_envelopes"] == 10
    assert record["signature_cost_usd"] == 12.5
    assert record["estimated_cost_usd"] == 12.5015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "signature_envelopes" not in plain


def test_signature_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("send the contracts out", 0, config,
                          str(log), signature_envelopes=10)
    assert record["estimated_cost_usd"] == 12.5
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("send the contracts out", 0, config,
                     str(log), signature_envelopes=10)


def test_signature_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "10", True, 1.5):
        with pytest.raises(ValueError,
                           match="signature_envelopes"):
            router.route("fix the typo", 2000, config, str(log),
                         signature_envelopes=bad)
        with pytest.raises(ValueError,
                           match="signature_envelopes"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               signature_envelopes=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "1.25", True):
        config["signature_price_per_envelope_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="signature_price_per_envelope"):
            router.validate_config(config)


def test_cli_signature_envelopes_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--signature-envelopes", "2",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "signature envelopes: 2 " \
        "($2.5000 in signature fees)" in out.stdout
    assert "estimated cost: $2.5015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("send the contracts out\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--signature-envelopes", "2",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "signature envelopes: 4 " \
        "($5.0000 in signature fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["signature_envelopes"] == 4
    assert summary["signature_cost_usd"] == 5.0
    assert router.summarise([])["signature_envelopes"] == 0


def test_estimate_cost_shipping_label_fee(config):
    # Cheap at 2000 tokens is $0.0015; 10 shipping
    # labels at $0.08 each adds $0.80.
    assert router.estimate_cost(
        "cheap", 2000, config,
        shipping_labels=10) == 0.8015
    assert router.shipping_label_cost(config, 1) == 0.08
    assert router.shipping_label_cost(config, 0) == 0.0
    assert router.shipping_label_cost(config, None) == 0.0
    # A cheaper shipping lane can say so.
    config["shipping_label_price_per_label_usd"] = 0.05
    assert router.estimate_cost(
        "cheap", 2000, config,
        shipping_labels=10) == 0.5015
    for free in (None, 0):
        config["shipping_label_price_per_label_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            shipping_labels=10) == 0.0015
    del config["shipping_label_price_per_label_usd"]
    assert router.shipping_label_cost(config, 10) == 0.8


def test_shipping_label_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        shipping_labels=10) == 0.80075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        shipping_labels=10) == 0.803
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        shipping_labels=10) == 0.80165
    # The shipping label fee stacks with signature envelopes.
    assert router.estimate_cost(
        "cheap", 2000, config, signature_envelopes=10,
        shipping_labels=10) == 13.3015


def test_route_shipping_labels_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), shipping_labels=10)
    assert record["shipping_labels"] == 10
    assert record["shipping_label_cost_usd"] == 0.8
    assert record["estimated_cost_usd"] == 0.8015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "shipping_labels" not in plain


def test_shipping_label_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("post the parcels out", 0, config,
                          str(log), shipping_labels=10)
    assert record["estimated_cost_usd"] == 0.8
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("post the parcels out", 0, config,
                     str(log), shipping_labels=10)


def test_shipping_label_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "10", True, 1.5):
        with pytest.raises(ValueError,
                           match="shipping_labels"):
            router.route("fix the typo", 2000, config, str(log),
                         shipping_labels=bad)
        with pytest.raises(ValueError,
                           match="shipping_labels"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               shipping_labels=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.08", True):
        config["shipping_label_price_per_label_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="shipping_label_price_per_label"):
            router.validate_config(config)


def test_cli_shipping_labels_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--shipping-labels", "10",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "shipping labels: 10 " \
        "($0.8000 in shipping label fees)" in out.stdout
    assert "estimated cost: $0.8015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("post the parcels out\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--shipping-labels", "10",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "shipping labels: 20 " \
        "($1.6000 in shipping label fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["shipping_labels"] == 20
    assert summary["shipping_label_cost_usd"] == 1.6
    assert router.summarise([])["shipping_labels"] == 0


def test_estimate_cost_tax_fee(config):
    # Cheap at 2000 tokens is $0.0015; 4 tax
    # transactions at $0.50 each adds $2.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        tax_transactions=4) == 2.0015
    assert router.tax_cost(config, 1) == 0.5
    assert router.tax_cost(config, 0) == 0.0
    assert router.tax_cost(config, None) == 0.0
    # A cheaper tax lane can say so.
    config["tax_price_per_transaction_usd"] = 0.25
    assert router.estimate_cost(
        "cheap", 2000, config,
        tax_transactions=4) == 1.0015
    for free in (None, 0):
        config["tax_price_per_transaction_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            tax_transactions=4) == 0.0015
    del config["tax_price_per_transaction_usd"]
    assert router.tax_cost(config, 4) == 2.0


def test_tax_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        tax_transactions=4) == 2.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        tax_transactions=4) == 2.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        tax_transactions=4) == 2.00165
    # The tax fee stacks with shipping labels.
    assert router.estimate_cost(
        "cheap", 2000, config, shipping_labels=10,
        tax_transactions=4) == 2.8015


def test_route_tax_transactions_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), tax_transactions=4)
    assert record["tax_transactions"] == 4
    assert record["tax_cost_usd"] == 2.0
    assert record["estimated_cost_usd"] == 2.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "tax_transactions" not in plain


def test_tax_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("tax the orders", 0, config,
                          str(log), tax_transactions=4)
    assert record["estimated_cost_usd"] == 2.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 1.0
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("tax the orders", 0, config,
                     str(log), tax_transactions=4)


def test_tax_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "4", True, 1.5):
        with pytest.raises(ValueError,
                           match="tax_transactions"):
            router.route("fix the typo", 2000, config, str(log),
                         tax_transactions=bad)
        with pytest.raises(ValueError,
                           match="tax_transactions"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               tax_transactions=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.50", True):
        config["tax_price_per_transaction_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="tax_price_per_transaction"):
            router.validate_config(config)


def test_cli_tax_transactions_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--tax-transactions", "4",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "tax transactions: 4 " \
        "($2.0000 in tax fees)" in out.stdout
    assert "estimated cost: $2.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("tax the orders\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--tax-transactions", "4",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "tax transactions: 8 " \
        "($4.0000 in tax fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["tax_transactions"] == 8
    assert summary["tax_cost_usd"] == 4.0
    assert router.summarise([])["tax_transactions"] == 0


def test_estimate_cost_address_validation_fee(config):
    # Cheap at 2000 tokens is $0.0015; 100 address
    # validations at $17 per 1,000 adds $1.70.
    assert router.estimate_cost(
        "cheap", 2000, config,
        address_validations=100) == 1.7015
    assert router.address_validation_cost(config, 1000) == 17.0
    assert router.address_validation_cost(config, 0) == 0.0
    assert router.address_validation_cost(config, None) == 0.0
    # A cheaper validation lane can say so.
    config["address_validation_price_per_1k_usd"] = 8.5
    assert router.estimate_cost(
        "cheap", 2000, config,
        address_validations=100) == 0.8515
    for free in (None, 0):
        config["address_validation_price_per_1k_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            address_validations=100) == 0.0015
    del config["address_validation_price_per_1k_usd"]
    assert router.address_validation_cost(config, 100) == 1.7


def test_address_validation_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        address_validations=100) == 1.70075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        address_validations=100) == 1.703
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        address_validations=100) == 1.70165
    # The validation fee stacks with tax transactions.
    assert router.estimate_cost(
        "cheap", 2000, config, tax_transactions=4,
        address_validations=100) == 3.7015


def test_route_address_validations_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), address_validations=100)
    assert record["address_validations"] == 100
    assert record["address_validation_cost_usd"] == 1.7
    assert record["estimated_cost_usd"] == 1.7015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "address_validations" not in plain


def test_address_validation_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("validate the addresses", 0, config,
                          str(log), address_validations=100)
    assert record["estimated_cost_usd"] == 1.7
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 1.0
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("validate the addresses", 0, config,
                     str(log), address_validations=100)


def test_address_validation_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "100", True, 1.5):
        with pytest.raises(ValueError,
                           match="address_validations"):
            router.route("fix the typo", 2000, config, str(log),
                         address_validations=bad)
        with pytest.raises(ValueError,
                           match="address_validations"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               address_validations=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "17", True):
        config["address_validation_price_per_1k_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="address_validation_price_per_1k"):
            router.validate_config(config)


def test_cli_address_validations_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--address-validations", "100",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "address validations: 100 " \
        "($1.7000 in address validation fees)" in out.stdout
    assert "estimated cost: $1.7015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("validate the addresses\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--address-validations", "100",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "address validations: 200 " \
        "($3.4000 in address validation fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["address_validations"] == 200
    assert summary["address_validation_cost_usd"] == 3.4
    assert router.summarise([])["address_validations"] == 0


def test_estimate_cost_email_verification_fee(config):
    # Cheap at 2000 tokens is $0.0015; 100 email
    # verifications at $8 per 1,000 adds $0.80.
    assert router.estimate_cost(
        "cheap", 2000, config,
        email_verifications=100) == 0.8015
    assert router.email_verification_cost(config, 1000) == 8.0
    assert router.email_verification_cost(config, 0) == 0.0
    assert router.email_verification_cost(config, None) == 0.0
    # A cheaper verification lane can say so.
    config["email_verification_price_per_1k_usd"] = 4
    assert router.estimate_cost(
        "cheap", 2000, config,
        email_verifications=100) == 0.4015
    for free in (None, 0):
        config["email_verification_price_per_1k_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            email_verifications=100) == 0.0015
    del config["email_verification_price_per_1k_usd"]
    assert router.email_verification_cost(config, 100) == 0.8


def test_email_verification_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        email_verifications=100) == 0.80075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        email_verifications=100) == 0.803
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        email_verifications=100) == 0.80165
    # The verification fee stacks with email sends:
    # 1,000 sends at $0.10 per 1,000 adds another $0.10.
    assert router.estimate_cost(
        "cheap", 2000, config, email_sends=1000,
        email_verifications=100) == 0.9015


def test_route_email_verifications_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), email_verifications=100)
    assert record["email_verifications"] == 100
    assert record["email_verification_cost_usd"] == 0.8
    assert record["estimated_cost_usd"] == 0.8015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "email_verifications" not in plain


def test_email_verification_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("verify the email list", 0, config,
                          str(log), email_verifications=100)
    assert record["estimated_cost_usd"] == 0.8
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("verify the email list", 0, config,
                     str(log), email_verifications=100)


def test_email_verification_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "100", True, 1.5):
        with pytest.raises(ValueError,
                           match="email_verifications"):
            router.route("fix the typo", 2000, config, str(log),
                         email_verifications=bad)
        with pytest.raises(ValueError,
                           match="email_verifications"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               email_verifications=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "8", True):
        config["email_verification_price_per_1k_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="email_verification_price_per_1k"):
            router.validate_config(config)


def test_cli_email_verifications_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--email-verifications", "100",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "email verifications: 100 " \
        "($0.8000 in email verification fees)" in out.stdout
    assert "estimated cost: $0.8015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("verify the email list\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--email-verifications", "100",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "email verifications: 200 " \
        "($1.6000 in email verification fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["email_verifications"] == 200
    assert summary["email_verification_cost_usd"] == 1.6
    assert router.summarise([])["email_verifications"] == 0


def test_estimate_cost_directions_fee(config):
    # Cheap at 2000 tokens is $0.0015; 200 directions
    # requests at $5 per 1,000 adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        directions_requests=200) == 1.0015
    assert router.directions_cost(config, 1000) == 5.0
    assert router.directions_cost(config, 0) == 0.0
    assert router.directions_cost(config, None) == 0.0
    # A cheaper routing lane can say so.
    config["directions_price_per_1k_usd"] = 2.5
    assert router.estimate_cost(
        "cheap", 2000, config,
        directions_requests=200) == 0.5015
    for free in (None, 0):
        config["directions_price_per_1k_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            directions_requests=200) == 0.0015
    del config["directions_price_per_1k_usd"]
    assert router.directions_cost(config, 200) == 1.0


def test_directions_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        directions_requests=200) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        directions_requests=200) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        directions_requests=200) == 1.00165
    # The directions fee stacks with geocoding:
    # 200 geocoding requests at $5 per 1,000 adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config, geocoding_requests=200,
        directions_requests=200) == 2.0015


def test_route_directions_requests_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), directions_requests=200)
    assert record["directions_requests"] == 200
    assert record["directions_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "directions_requests" not in plain


def test_directions_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("plan the delivery route", 0, config,
                          str(log), directions_requests=200)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("plan the delivery route", 0, config,
                     str(log), directions_requests=200)


def test_directions_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "200", True, 1.5):
        with pytest.raises(ValueError,
                           match="directions_requests"):
            router.route("fix the typo", 2000, config, str(log),
                         directions_requests=bad)
        with pytest.raises(ValueError,
                           match="directions_requests"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               directions_requests=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "5", True):
        config["directions_price_per_1k_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="directions_price_per_1k"):
            router.validate_config(config)


def test_cli_directions_requests_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--directions-requests", "200",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "directions requests: 200 " \
        "($1.0000 in directions fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("plan the delivery route\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--directions-requests", "200",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "directions requests: 400 " \
        "($2.0000 in directions fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["directions_requests"] == 400
    assert summary["directions_cost_usd"] == 2.0
    assert router.summarise([])["directions_requests"] == 0


def test_estimate_cost_places_search_fee(config):
    # Cheap at 2000 tokens is $0.0015; 25 places
    # searches at $32 per 1,000 adds $0.80.
    assert router.estimate_cost(
        "cheap", 2000, config,
        places_searches=25) == 0.8015
    assert router.places_search_cost(config, 1000) == 32.0
    assert router.places_search_cost(config, 0) == 0.0
    assert router.places_search_cost(config, None) == 0.0
    # A cheaper search lane can say so.
    config["places_search_price_per_1k_usd"] = 16
    assert router.estimate_cost(
        "cheap", 2000, config,
        places_searches=25) == 0.4015
    for free in (None, 0):
        config["places_search_price_per_1k_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            places_searches=25) == 0.0015
    del config["places_search_price_per_1k_usd"]
    assert router.places_search_cost(config, 25) == 0.8


def test_places_search_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        places_searches=25) == 0.80075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        places_searches=25) == 0.803
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        places_searches=25) == 0.80165
    # The places search fee stacks with directions:
    # 200 directions requests at $5 per 1,000 adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config, directions_requests=200,
        places_searches=25) == 1.8015


def test_route_places_searches_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), places_searches=25)
    assert record["places_searches"] == 25
    assert record["places_search_cost_usd"] == 0.8
    assert record["estimated_cost_usd"] == 0.8015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "places_searches" not in plain


def test_places_search_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("find cafes near the office", 0, config,
                          str(log), places_searches=25)
    assert record["estimated_cost_usd"] == 0.8
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("find cafes near the office", 0, config,
                     str(log), places_searches=25)


def test_places_search_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "25", True, 1.5):
        with pytest.raises(ValueError,
                           match="places_searches"):
            router.route("fix the typo", 2000, config, str(log),
                         places_searches=bad)
        with pytest.raises(ValueError,
                           match="places_searches"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               places_searches=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "32", True):
        config["places_search_price_per_1k_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="places_search_price_per_1k"):
            router.validate_config(config)


def test_cli_places_searches_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--places-searches", "25",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "places searches: 25 " \
        "($0.8000 in places search fees)" in out.stdout
    assert "estimated cost: $0.8015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("find cafes near the office\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--places-searches", "25",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "places searches: 50 " \
        "($1.6000 in places search fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["places_searches"] == 50
    assert summary["places_search_cost_usd"] == 1.6
    assert router.summarise([])["places_searches"] == 0


def test_estimate_cost_phone_lookup_fee(config):
    # Cheap at 2000 tokens is $0.0015; 100 phone
    # lookups at $0.008 each adds $0.80.
    assert router.estimate_cost(
        "cheap", 2000, config,
        phone_lookups=100) == 0.8015
    assert router.phone_lookup_cost(config, 1000) == 8.0
    assert router.phone_lookup_cost(config, 0) == 0.0
    assert router.phone_lookup_cost(config, None) == 0.0
    # A cheaper lookup lane can say so.
    config["phone_lookup_price_per_lookup_usd"] = 0.004
    assert router.estimate_cost(
        "cheap", 2000, config,
        phone_lookups=100) == 0.4015
    for free in (None, 0):
        config["phone_lookup_price_per_lookup_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            phone_lookups=100) == 0.0015
    del config["phone_lookup_price_per_lookup_usd"]
    assert router.phone_lookup_cost(config, 100) == 0.8


def test_phone_lookup_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        phone_lookups=100) == 0.80075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        phone_lookups=100) == 0.803
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        phone_lookups=100) == 0.80165
    # The phone lookup fee stacks with SMS:
    # 100 SMS segments at $0.0083 adds $0.83.
    assert router.estimate_cost(
        "cheap", 2000, config, sms_segments=100,
        phone_lookups=100) == 1.6315


def test_route_phone_lookups_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), phone_lookups=100)
    assert record["phone_lookups"] == 100
    assert record["phone_lookup_cost_usd"] == 0.8
    assert record["estimated_cost_usd"] == 0.8015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "phone_lookups" not in plain


def test_phone_lookup_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("check these numbers", 0, config,
                          str(log), phone_lookups=100)
    assert record["estimated_cost_usd"] == 0.8
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("check these numbers", 0, config,
                     str(log), phone_lookups=100)


def test_phone_lookup_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "100", True, 1.5):
        with pytest.raises(ValueError,
                           match="phone_lookups"):
            router.route("fix the typo", 2000, config, str(log),
                         phone_lookups=bad)
        with pytest.raises(ValueError,
                           match="phone_lookups"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               phone_lookups=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.008", True):
        config["phone_lookup_price_per_lookup_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="phone_lookup_price_per_lookup"):
            router.validate_config(config)


def test_cli_phone_lookups_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--phone-lookups", "100",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "phone lookups: 100 " \
        "($0.8000 in phone lookup fees)" in out.stdout
    assert "estimated cost: $0.8015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("check these numbers\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--phone-lookups", "100",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "phone lookups: 200 " \
        "($1.6000 in phone lookup fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["phone_lookups"] == 200
    assert summary["phone_lookup_cost_usd"] == 1.6
    assert router.summarise([])["phone_lookups"] == 0


def test_estimate_cost_proxy_fee(config):
    # Cheap at 2000 tokens is $0.0015; 0.1 GB of
    # residential proxy traffic at $8 per GB adds
    # $0.80, fractional gigabytes pro rata.
    assert router.estimate_cost(
        "cheap", 2000, config,
        proxy_gb=0.1) == 0.8015
    assert router.proxy_cost(config, 1) == 8.0
    assert router.proxy_cost(config, 0) == 0.0
    assert router.proxy_cost(config, None) == 0.0
    # A cheaper volume lane can say so.
    config["proxy_price_per_gb_usd"] = 5
    assert router.estimate_cost(
        "cheap", 2000, config,
        proxy_gb=0.1) == 0.5015
    for free in (None, 0):
        config["proxy_price_per_gb_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            proxy_gb=0.1) == 0.0015
    del config["proxy_price_per_gb_usd"]
    assert router.proxy_cost(config, 0.1) == 0.8


def test_proxy_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        proxy_gb=0.1) == 0.80075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        proxy_gb=0.1) == 0.803
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        proxy_gb=0.1) == 0.80165
    # The proxy fee stacks with browser minutes:
    # 30 hosted browser minutes at $0.10/hour adds
    # $0.05 on top of the $0.80 of proxy traffic.
    assert router.estimate_cost(
        "cheap", 2000, config, browser_minutes=30,
        proxy_gb=0.1) == 0.8515


def test_route_proxy_gb_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), proxy_gb=0.1)
    assert record["proxy_gb"] == 0.1
    assert record["proxy_cost_usd"] == 0.8
    assert record["estimated_cost_usd"] == 0.8015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "proxy_gb" not in plain


def test_proxy_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("crawl these pages", 0, config,
                          str(log), proxy_gb=0.1)
    assert record["estimated_cost_usd"] == 0.8
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("crawl these pages", 0, config,
                     str(log), proxy_gb=0.1)


def test_proxy_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-0.1, "0.1", True):
        with pytest.raises(ValueError,
                           match="proxy_gb"):
            router.route("fix the typo", 2000, config, str(log),
                         proxy_gb=bad)
        with pytest.raises(ValueError,
                           match="proxy_gb"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               proxy_gb=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "8", True):
        config["proxy_price_per_gb_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="proxy_price_per_gb"):
            router.validate_config(config)


def test_cli_proxy_gb_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--proxy-gb", "0.1",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "proxy traffic: 0.1 GB " \
        "($0.8000 in proxy fees)" in out.stdout
    assert "estimated cost: $0.8015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("crawl these pages\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--proxy-gb", "0.1",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "proxy traffic: 0.2 GB " \
        "($1.6000 in proxy fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["proxy_gb"] == 0.2
    assert summary["proxy_cost_usd"] == 1.6
    assert router.summarise([])["proxy_gb"] == 0


def test_estimate_cost_meeting_bot_fee(config):
    # Cheap at 2000 tokens is $0.0015; 96 minutes
    # of meeting bot recording at $0.50 per hour
    # adds $0.80, fractional minutes pro rata.
    assert router.estimate_cost(
        "cheap", 2000, config,
        meeting_bot_minutes=96) == 0.8015
    assert router.meeting_bot_cost(config, 60) == 0.5
    assert router.meeting_bot_cost(config, 0) == 0.0
    assert router.meeting_bot_cost(config, None) == 0.0
    # A cheaper startup lane can say so.
    config["meeting_bot_price_per_hour_usd"] = 0.25
    assert router.estimate_cost(
        "cheap", 2000, config,
        meeting_bot_minutes=96) == 0.4015
    for free in (None, 0):
        config["meeting_bot_price_per_hour_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            meeting_bot_minutes=96) == 0.0015
    del config["meeting_bot_price_per_hour_usd"]
    assert router.meeting_bot_cost(config, 96) == 0.8


def test_meeting_bot_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        meeting_bot_minutes=96) == 0.80075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        meeting_bot_minutes=96) == 0.803
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        meeting_bot_minutes=96) == 0.80165
    # The meeting bot fee stacks with transcription:
    # 10 transcription minutes at $0.0045 a minute
    # adds $0.045 on top of the $0.80 of recording.
    assert router.estimate_cost(
        "cheap", 2000, config, transcription_minutes=10,
        meeting_bot_minutes=96) == 0.8465


def test_route_meeting_bot_minutes_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), meeting_bot_minutes=96)
    assert record["meeting_bot_minutes"] == 96
    assert record["meeting_bot_cost_usd"] == 0.8
    assert record["estimated_cost_usd"] == 0.8015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "meeting_bot_minutes" not in plain


def test_meeting_bot_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("summarise this meeting", 0, config,
                          str(log), meeting_bot_minutes=96)
    assert record["estimated_cost_usd"] == 0.8
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("summarise this meeting", 0, config,
                     str(log), meeting_bot_minutes=96)


def test_meeting_bot_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "96", True):
        with pytest.raises(ValueError,
                           match="meeting_bot_minutes"):
            router.route("fix the typo", 2000, config, str(log),
                         meeting_bot_minutes=bad)
        with pytest.raises(ValueError,
                           match="meeting_bot_minutes"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               meeting_bot_minutes=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.5", True):
        config["meeting_bot_price_per_hour_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="meeting_bot_price_per_hour"):
            router.validate_config(config)


def test_cli_meeting_bot_minutes_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--meeting-bot-minutes", "96",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "meeting bot: 96.0 minutes " \
        "($0.8000 in meeting bot fees)" in out.stdout
    assert "estimated cost: $0.8015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("summarise this meeting\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--meeting-bot-minutes", "96",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "meeting bot: 192.0 minutes " \
        "($1.6000 in meeting bot fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["meeting_bot_minutes"] == 192
    assert summary["meeting_bot_cost_usd"] == 1.6
    assert router.summarise([])["meeting_bot_minutes"] == 0


def test_estimate_cost_screenshot_fee(config):
    # Cheap at 2000 tokens is $0.0015; 100 hosted
    # screenshot captures at $8.50 per 1,000 adds
    # $0.85.
    assert router.estimate_cost(
        "cheap", 2000, config,
        screenshot_captures=100) == 0.8515
    assert router.screenshot_cost(config, 1000) == 8.5
    assert router.screenshot_cost(config, 0) == 0.0
    assert router.screenshot_cost(config, None) == 0.0
    # A cheaper capture plan can say so.
    config["screenshot_price_per_1k_usd"] = 5.18
    assert router.estimate_cost(
        "cheap", 2000, config,
        screenshot_captures=100) == 0.5195
    for free in (None, 0):
        config["screenshot_price_per_1k_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            screenshot_captures=100) == 0.0015
    del config["screenshot_price_per_1k_usd"]
    assert router.screenshot_cost(config, 100) == 0.85


def test_screenshot_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        screenshot_captures=100) == 0.85075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        screenshot_captures=100) == 0.853
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        screenshot_captures=100) == 0.85165
    # The screenshot fee stacks with browser time:
    # 30 hosted browser minutes at $0.10 an hour
    # adds $0.05 on top of the $0.85 of captures.
    assert router.estimate_cost(
        "cheap", 2000, config, browser_minutes=30,
        screenshot_captures=100) == 0.9015


def test_route_screenshot_captures_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), screenshot_captures=100)
    assert record["screenshot_captures"] == 100
    assert record["screenshot_cost_usd"] == 0.85
    assert record["estimated_cost_usd"] == 0.8515
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "screenshot_captures" not in plain


def test_screenshot_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("check these pages visually", 0, config,
                          str(log), screenshot_captures=100)
    assert record["estimated_cost_usd"] == 0.85
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("check these pages visually", 0, config,
                     str(log), screenshot_captures=100)


def test_screenshot_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "100", True):
        with pytest.raises(ValueError,
                           match="screenshot_captures"):
            router.route("fix the typo", 2000, config, str(log),
                         screenshot_captures=bad)
        with pytest.raises(ValueError,
                           match="screenshot_captures"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               screenshot_captures=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "8.5", True):
        config["screenshot_price_per_1k_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="screenshot_price_per_1k"):
            router.validate_config(config)


def test_cli_screenshot_captures_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--screenshot-captures", "100",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "screenshot captures: 100 " \
        "($0.8500 in screenshot fees)" in out.stdout
    assert "estimated cost: $0.8515" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("check this page visually\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--screenshot-captures", "100",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "screenshot captures: 200 " \
        "($1.7000 in screenshot fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["screenshot_captures"] == 200
    assert summary["screenshot_cost_usd"] == 1.7
    assert router.summarise([])["screenshot_captures"] == 0


def test_estimate_cost_pdf_fee(config):
    # Cheap at 2000 tokens is $0.0015; 100 hosted
    # PDF documents at $7.80 per 1,000 adds $0.78.
    assert router.estimate_cost(
        "cheap", 2000, config,
        pdf_documents=100) == 0.7815
    assert router.pdf_cost(config, 1000) == 7.8
    assert router.pdf_cost(config, 0) == 0.0
    assert router.pdf_cost(config, None) == 0.0
    # A cheaper rendering plan can say so.
    config["pdf_price_per_1k_usd"] = 3.96
    assert router.estimate_cost(
        "cheap", 2000, config,
        pdf_documents=100) == 0.3975
    for free in (None, 0):
        config["pdf_price_per_1k_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            pdf_documents=100) == 0.0015
    del config["pdf_price_per_1k_usd"]
    assert router.pdf_cost(config, 100) == 0.78


def test_pdf_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        pdf_documents=100) == 0.78075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        pdf_documents=100) == 0.783
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        pdf_documents=100) == 0.78165
    # The PDF fee stacks with screenshot captures:
    # 100 captures at $8.50 per 1,000 adds $0.85
    # on top of the $0.78 of documents.
    assert router.estimate_cost(
        "cheap", 2000, config, screenshot_captures=100,
        pdf_documents=100) == 1.6315


def test_route_pdf_documents_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), pdf_documents=100)
    assert record["pdf_documents"] == 100
    assert record["pdf_cost_usd"] == 0.78
    assert record["estimated_cost_usd"] == 0.7815
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "pdf_documents" not in plain


def test_pdf_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("render these invoices", 0, config,
                          str(log), pdf_documents=100)
    assert record["estimated_cost_usd"] == 0.78
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("render these invoices", 0, config,
                     str(log), pdf_documents=100)


def test_pdf_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "100", True):
        with pytest.raises(ValueError,
                           match="pdf_documents"):
            router.route("fix the typo", 2000, config, str(log),
                         pdf_documents=bad)
        with pytest.raises(ValueError,
                           match="pdf_documents"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               pdf_documents=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "7.8", True):
        config["pdf_price_per_1k_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="pdf_price_per_1k"):
            router.validate_config(config)


def test_cli_pdf_documents_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--pdf-documents", "100",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "pdf documents: 100 " \
        "($0.7800 in pdf fees)" in out.stdout
    assert "estimated cost: $0.7815" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("render this invoice\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--pdf-documents", "100",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "pdf documents: 200 " \
        "($1.5600 in pdf fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["pdf_documents"] == 200
    assert summary["pdf_cost_usd"] == 1.56
    assert router.summarise([])["pdf_documents"] == 0


def test_estimate_cost_weather_fee(config):
    # Cheap at 2000 tokens is $0.0015; 1,000 paid
    # weather calls at $1.50 per 1,000 adds $1.50.
    assert router.estimate_cost(
        "cheap", 2000, config,
        weather_calls=1000) == 1.5015
    assert router.weather_cost(config, 1000) == 1.5
    assert router.weather_cost(config, 0) == 0.0
    assert router.weather_cost(config, None) == 0.0
    # A cheaper weather plan can say so.
    config["weather_price_per_1k_usd"] = 0.75
    assert router.estimate_cost(
        "cheap", 2000, config,
        weather_calls=1000) == 0.7515
    for free in (None, 0):
        config["weather_price_per_1k_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            weather_calls=1000) == 0.0015
    del config["weather_price_per_1k_usd"]
    assert router.weather_cost(config, 1000) == 1.5


def test_weather_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        weather_calls=1000) == 1.50075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        weather_calls=1000) == 1.503
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        weather_calls=1000) == 1.50165
    # The weather fee stacks with geocoding:
    # 100 requests at $5 per 1,000 adds $0.50
    # on top of the $1.50 of weather calls.
    assert router.estimate_cost(
        "cheap", 2000, config, geocoding_requests=100,
        weather_calls=1000) == 2.0015


def test_route_weather_calls_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), weather_calls=1000)
    assert record["weather_calls"] == 1000
    assert record["weather_cost_usd"] == 1.5
    assert record["estimated_cost_usd"] == 1.5015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "weather_calls" not in plain


def test_weather_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("check tomorrow's forecast", 0, config,
                          str(log), weather_calls=1000)
    assert record["estimated_cost_usd"] == 1.5
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 1.0
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("check tomorrow's forecast", 0, config,
                     str(log), weather_calls=1000)


def test_weather_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "1000", True):
        with pytest.raises(ValueError,
                           match="weather_calls"):
            router.route("fix the typo", 2000, config, str(log),
                         weather_calls=bad)
        with pytest.raises(ValueError,
                           match="weather_calls"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               weather_calls=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "1.5", True):
        config["weather_price_per_1k_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="weather_price_per_1k"):
            router.validate_config(config)


def test_cli_weather_calls_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--weather-calls", "1000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "weather calls: 1000 " \
        "($1.5000 in weather fees)" in out.stdout
    assert "estimated cost: $1.5015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("check the forecast\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--weather-calls", "1000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "weather calls: 2000 " \
        "($3.0000 in weather fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["weather_calls"] == 2000
    assert summary["weather_cost_usd"] == 3.0
    assert router.summarise([])["weather_calls"] == 0


def test_estimate_cost_fx_fee(config):
    # Cheap at 2000 tokens is $0.0015; 1,000 paid
    # exchange-rate calls at $1.20 per 1,000 adds $1.20.
    assert router.estimate_cost(
        "cheap", 2000, config,
        fx_calls=1000) == 1.2015
    assert router.fx_cost(config, 1000) == 1.2
    assert router.fx_cost(config, 0) == 0.0
    assert router.fx_cost(config, None) == 0.0
    # A cheaper rates plan can say so.
    config["fx_price_per_1k_usd"] = 0.6
    assert router.estimate_cost(
        "cheap", 2000, config,
        fx_calls=1000) == 0.6015
    for free in (None, 0):
        config["fx_price_per_1k_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            fx_calls=1000) == 0.0015
    del config["fx_price_per_1k_usd"]
    assert router.fx_cost(config, 1000) == 1.2


def test_fx_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        fx_calls=1000) == 1.20075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        fx_calls=1000) == 1.203
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        fx_calls=1000) == 1.20165
    # The fx fee stacks with weather calls:
    # 1,000 at $1.50 per 1,000 adds $1.50
    # on top of the $1.20 of fx calls.
    assert router.estimate_cost(
        "cheap", 2000, config, weather_calls=1000,
        fx_calls=1000) == 2.7015


def test_route_fx_calls_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), fx_calls=1000)
    assert record["fx_calls"] == 1000
    assert record["fx_cost_usd"] == 1.2
    assert record["estimated_cost_usd"] == 1.2015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "fx_calls" not in plain


def test_fx_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("convert the invoice total", 0, config,
                          str(log), fx_calls=1000)
    assert record["estimated_cost_usd"] == 1.2
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 1.0
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("convert the invoice total", 0, config,
                     str(log), fx_calls=1000)


def test_fx_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "1000", True):
        with pytest.raises(ValueError,
                           match="fx_calls"):
            router.route("fix the typo", 2000, config, str(log),
                         fx_calls=bad)
        with pytest.raises(ValueError,
                           match="fx_calls"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               fx_calls=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "1.2", True):
        config["fx_price_per_1k_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="fx_price_per_1k"):
            router.validate_config(config)


def test_cli_fx_calls_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--fx-calls", "1000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "fx calls: 1000 " \
        "($1.2000 in fx fees)" in out.stdout
    assert "estimated cost: $1.2015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("convert the invoice total\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--fx-calls", "1000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "fx calls: 2000 " \
        "($2.4000 in fx fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["fx_calls"] == 2000
    assert summary["fx_cost_usd"] == 2.4
    assert router.summarise([])["fx_calls"] == 0


def test_estimate_cost_ip_lookup_fee(config):
    # Cheap at 2000 tokens is $0.0015; 1,000 paid
    # IP geolocation lookups at $0.30 per 1,000 adds $0.30.
    assert router.estimate_cost(
        "cheap", 2000, config,
        ip_lookups=1000) == 0.3015
    assert router.ip_lookup_cost(config, 1000) == 0.3
    assert router.ip_lookup_cost(config, 0) == 0.0
    assert router.ip_lookup_cost(config, None) == 0.0
    # A cheaper IP data plan can say so.
    config["ip_lookup_price_per_1k_usd"] = 0.15
    assert router.estimate_cost(
        "cheap", 2000, config,
        ip_lookups=1000) == 0.1515
    for free in (None, 0):
        config["ip_lookup_price_per_1k_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            ip_lookups=1000) == 0.0015
    del config["ip_lookup_price_per_1k_usd"]
    assert router.ip_lookup_cost(config, 1000) == 0.3


def test_ip_lookup_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        ip_lookups=1000) == 0.30075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        ip_lookups=1000) == 0.303
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        ip_lookups=1000) == 0.30165
    # The ip lookup fee stacks with fx calls:
    # 1,000 at $1.20 per 1,000 adds $1.20
    # on top of the $0.30 of ip lookups.
    assert router.estimate_cost(
        "cheap", 2000, config, fx_calls=1000,
        ip_lookups=1000) == 1.5015


def test_route_ip_lookups_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), ip_lookups=1000)
    assert record["ip_lookups"] == 1000
    assert record["ip_lookup_cost_usd"] == 0.3
    assert record["estimated_cost_usd"] == 0.3015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "ip_lookups" not in plain


def test_ip_lookup_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("locate the visitor", 0, config,
                          str(log), ip_lookups=1000)
    assert record["estimated_cost_usd"] == 0.3
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.2
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("locate the visitor", 0, config,
                     str(log), ip_lookups=1000)


def test_ip_lookup_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "1000", True):
        with pytest.raises(ValueError,
                           match="ip_lookups"):
            router.route("fix the typo", 2000, config, str(log),
                         ip_lookups=bad)
        with pytest.raises(ValueError,
                           match="ip_lookups"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               ip_lookups=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.3", True):
        config["ip_lookup_price_per_1k_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="ip_lookup_price_per_1k"):
            router.validate_config(config)


def test_cli_ip_lookups_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--ip-lookups", "1000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "ip lookups: 1000 " \
        "($0.3000 in ip lookup fees)" in out.stdout
    assert "estimated cost: $0.3015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("locate the visitor\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--ip-lookups", "1000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "ip lookups: 2000 " \
        "($0.6000 in ip lookup fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["ip_lookups"] == 2000
    assert summary["ip_lookup_cost_usd"] == 0.6
    assert router.summarise([])["ip_lookups"] == 0


def test_estimate_cost_news_fee(config):
    # Cheap at 2000 tokens is $0.0015; 400 paid
    # news calls at $2.50 per 1,000 adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        news_calls=400) == 1.0015
    assert router.news_cost(config, 400) == 1.0
    assert router.news_cost(config, 0) == 0.0
    assert router.news_cost(config, None) == 0.0
    config["news_price_per_1k_usd"] = 1.8
    assert router.estimate_cost(
        "cheap", 2000, config,
        news_calls=1000) == 1.8015
    for free in (None, 0):
        config["news_price_per_1k_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            news_calls=400) == 0.0015
    del config["news_price_per_1k_usd"]
    assert router.news_cost(config, 400) == 1.0


def test_news_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        news_calls=400) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        news_calls=400) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        news_calls=400) == 1.00165
    # News stacks with ip lookups: 1,000 at
    # $0.30 per 1,000 adds $0.30 on top.
    assert router.estimate_cost(
        "cheap", 2000, config, ip_lookups=1000,
        news_calls=400) == 1.3015


def test_route_news_calls_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), news_calls=400)
    assert record["news_calls"] == 400
    assert record["news_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "news_calls" not in plain


def test_news_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("scan the headlines", 0, config,
                          str(log), news_calls=400)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("scan the headlines", 0, config,
                     str(log), news_calls=400)


def test_news_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "400", True):
        with pytest.raises(ValueError,
                           match="news_calls"):
            router.route("fix the typo", 2000, config, str(log),
                         news_calls=bad)
        with pytest.raises(ValueError,
                           match="news_calls"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               news_calls=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "2.5", True):
        config["news_price_per_1k_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="news_price_per_1k"):
            router.validate_config(config)


def test_cli_news_calls_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--news-calls", "400",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "news calls: 400 " \
        "($1.0000 in news fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("scan the headlines\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--news-calls", "400",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "news calls: 800 " \
        "($2.0000 in news fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["news_calls"] == 800
    assert summary["news_cost_usd"] == 2.0
    assert router.summarise([])["news_calls"] == 0


def test_estimate_cost_captcha_fee(config):
    # Cheap at 2000 tokens is $0.0015; 1,000
    # successful solves at $0.80 per 1,000
    # adds $0.80.
    assert router.estimate_cost(
        "cheap", 2000, config,
        captcha_solves=1000) == 0.8015
    assert router.captcha_cost(config, 1000) == 0.8
    assert router.captcha_cost(config, 0) == 0.0
    assert router.captcha_cost(config, None) == 0.0
    config["captcha_price_per_1k_usd"] = 1.2
    assert router.estimate_cost(
        "cheap", 2000, config,
        captcha_solves=1000) == 1.2015
    for free in (None, 0):
        config["captcha_price_per_1k_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            captcha_solves=1000) == 0.0015
    del config["captcha_price_per_1k_usd"]
    assert router.captcha_cost(config, 1000) == 0.8


def test_captcha_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        captcha_solves=1000) == 0.80075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        captcha_solves=1000) == 0.803
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        captcha_solves=1000) == 0.80165
    # Captcha stacks with news calls: 400 at
    # $2.50 per 1,000 adds $1.00 on top.
    assert router.estimate_cost(
        "cheap", 2000, config, news_calls=400,
        captcha_solves=1000) == 1.8015


def test_route_captcha_solves_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), captcha_solves=1000)
    assert record["captcha_solves"] == 1000
    assert record["captcha_cost_usd"] == 0.8
    assert record["estimated_cost_usd"] == 0.8015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "captcha_solves" not in plain


def test_captcha_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("check the form", 0, config,
                          str(log), captcha_solves=1000)
    assert record["estimated_cost_usd"] == 0.8
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.5
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("check the form", 0, config,
                     str(log), captcha_solves=1000)


def test_captcha_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "1000", True):
        with pytest.raises(ValueError,
                           match="captcha_solves"):
            router.route("fix the typo", 2000, config, str(log),
                         captcha_solves=bad)
        with pytest.raises(ValueError,
                           match="captcha_solves"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               captcha_solves=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.8", True):
        config["captcha_price_per_1k_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="captcha_price_per_1k"):
            router.validate_config(config)


def test_cli_captcha_solves_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--captcha-solves", "1000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "captcha solves: 1000 " \
        "($0.8000 in captcha fees)" in out.stdout
    assert "estimated cost: $0.8015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("check the form\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--captcha-solves", "1000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "captcha solves: 2000 " \
        "($1.6000 in captcha fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["captcha_solves"] == 2000
    assert summary["captcha_cost_usd"] == 1.6
    assert router.summarise([])["captcha_solves"] == 0


def test_estimate_cost_market_data_fee(config):
    # Cheap at 2000 tokens is $0.0015; 1,000
    # paid market data calls at $0.50 per
    # 1,000 adds $0.50.
    assert router.estimate_cost(
        "cheap", 2000, config,
        market_data_calls=1000) == 0.5015
    assert router.market_data_cost(config, 1000) == 0.5
    assert router.market_data_cost(config, 0) == 0.0
    assert router.market_data_cost(config, None) == 0.0
    config["market_data_price_per_1k_usd"] = 1.0
    assert router.estimate_cost(
        "cheap", 2000, config,
        market_data_calls=1000) == 1.0015
    for free in (None, 0):
        config["market_data_price_per_1k_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            market_data_calls=1000) == 0.0015
    del config["market_data_price_per_1k_usd"]
    assert router.market_data_cost(config, 1000) == 0.5


def test_market_data_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        market_data_calls=1000) == 0.50075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        market_data_calls=1000) == 0.503
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        market_data_calls=1000) == 0.50165
    # Market data stacks with captcha solves:
    # 1,000 at $0.80 per 1,000 adds $0.80.
    assert router.estimate_cost(
        "cheap", 2000, config, captcha_solves=1000,
        market_data_calls=1000) == 1.3015


def test_route_market_data_calls_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), market_data_calls=1000)
    assert record["market_data_calls"] == 1000
    assert record["market_data_cost_usd"] == 0.5
    assert record["estimated_cost_usd"] == 0.5015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "market_data_calls" not in plain


def test_market_data_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("check the quote", 0, config,
                          str(log), market_data_calls=1000)
    assert record["estimated_cost_usd"] == 0.5
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.4
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("check the quote", 0, config,
                     str(log), market_data_calls=1000)


def test_market_data_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "1000", True):
        with pytest.raises(ValueError,
                           match="market_data_calls"):
            router.route("fix the typo", 2000, config, str(log),
                         market_data_calls=bad)
        with pytest.raises(ValueError,
                           match="market_data_calls"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               market_data_calls=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.5", True):
        config["market_data_price_per_1k_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="market_data_price_per_1k"):
            router.validate_config(config)


def test_cli_market_data_calls_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--market-data-calls", "1000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "market data calls: 1000 " \
        "($0.5000 in market data fees)" in out.stdout
    assert "estimated cost: $0.5015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("check the quote\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--market-data-calls", "1000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "market data calls: 2000 " \
        "($1.0000 in market data fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["market_data_calls"] == 2000
    assert summary["market_data_cost_usd"] == 1.0
    assert router.summarise([])["market_data_calls"] == 0


def test_estimate_cost_egress_fee(config):
    # Cheap at 2000 tokens is $0.0015; 10 paid
    # egress gigabytes at $0.09 per GB adds
    # $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        egress_gb=10) == 0.9015
    assert router.egress_cost(config, 10) == 0.9
    assert router.egress_cost(config, 0) == 0.0
    assert router.egress_cost(config, None) == 0.0
    config["egress_price_per_gb_usd"] = 0.1
    assert router.estimate_cost(
        "cheap", 2000, config,
        egress_gb=10) == 1.0015
    for free in (None, 0):
        config["egress_price_per_gb_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            egress_gb=10) == 0.0015
    del config["egress_price_per_gb_usd"]
    assert router.egress_cost(config, 10) == 0.9


def test_egress_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        egress_gb=10) == 0.90075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        egress_gb=10) == 0.903
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        egress_gb=10) == 0.90165
    # Egress stacks with market data calls:
    # 1,000 at $0.50 per 1,000 adds $0.50.
    assert router.estimate_cost(
        "cheap", 2000, config, market_data_calls=1000,
        egress_gb=10) == 1.4015


def test_route_egress_gb_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), egress_gb=10)
    assert record["egress_gb"] == 10
    assert record["egress_cost_usd"] == 0.9
    assert record["estimated_cost_usd"] == 0.9015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "egress_gb" not in plain


def test_egress_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("ship the dataset", 0, config,
                          str(log), egress_gb=10)
    assert record["estimated_cost_usd"] == 0.9
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.8
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("ship the dataset", 0, config,
                     str(log), egress_gb=10)


def test_egress_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "10", True):
        with pytest.raises(ValueError,
                           match="egress_gb"):
            router.route("fix the typo", 2000, config, str(log),
                         egress_gb=bad)
        with pytest.raises(ValueError,
                           match="egress_gb"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               egress_gb=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.09", True):
        config["egress_price_per_gb_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="egress_price_per_gb"):
            router.validate_config(config)


def test_cli_egress_gb_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--egress-gb", "10",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "egress traffic: 10.0 GB " \
        "($0.9000 in egress fees)" in out.stdout
    assert "estimated cost: $0.9015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("ship the dataset\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--egress-gb", "10",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "egress traffic: 20.0 GB " \
        "($1.8000 in egress fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["egress_gb"] == 20.0
    assert summary["egress_cost_usd"] == 1.8
    assert router.summarise([])["egress_gb"] == 0


def test_estimate_cost_function_fee(config):
    # Cheap at 2000 tokens is $0.0015; 60,000 paid
    # function GB-seconds at $16.666667 per 1M adds
    # $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        function_gb_seconds=60000) == 1.0015
    assert router.function_cost(config, 60000) == 1.0
    assert router.function_cost(config, 0) == 0.0
    assert router.function_cost(config, None) == 0.0
    config["function_price_per_1m_gb_seconds_usd"] = 10
    assert router.estimate_cost(
        "cheap", 2000, config,
        function_gb_seconds=60000) == 0.6015
    for free in (None, 0):
        config["function_price_per_1m_gb_seconds_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            function_gb_seconds=60000) == 0.0015
    del config["function_price_per_1m_gb_seconds_usd"]
    assert router.function_cost(config, 60000) == 1.0


def test_function_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        function_gb_seconds=60000) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        function_gb_seconds=60000) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        function_gb_seconds=60000) == 1.00165
    # Function time stacks with egress: 10 GB at
    # $0.09 per GB adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config, egress_gb=10,
        function_gb_seconds=60000) == 1.9015


def test_route_function_gb_seconds_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), function_gb_seconds=60000)
    assert record["function_gb_seconds"] == 60000
    assert record["function_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "function_gb_seconds" not in plain


def test_function_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("run the backend job", 0, config,
                          str(log), function_gb_seconds=60000)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.9
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("run the backend job", 0, config,
                     str(log), function_gb_seconds=60000)


def test_function_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "60000", True):
        with pytest.raises(ValueError,
                           match="function_gb_seconds"):
            router.route("fix the typo", 2000, config, str(log),
                         function_gb_seconds=bad)
        with pytest.raises(ValueError,
                           match="function_gb_seconds"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               function_gb_seconds=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "16.666667", True):
        config["function_price_per_1m_gb_seconds_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="function_price_per_1m_gb_seconds"):
            router.validate_config(config)


def test_cli_function_gb_seconds_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--function-gb-seconds", "60000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "function time: 60000.0 GB-seconds " \
        "($1.0000 in function fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("run the backend job\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--function-gb-seconds", "60000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "function time: 120000.0 GB-seconds " \
        "($2.0000 in function fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["function_gb_seconds"] == 120000.0
    assert summary["function_cost_usd"] == 2.0
    assert router.summarise([])["function_gb_seconds"] == 0


def test_estimate_cost_storage_fee(config):
    # Cheap at 2000 tokens is $0.0015; 100 paid
    # storage GB-months at $0.023 per GB-month
    # adds $2.30.
    assert router.estimate_cost(
        "cheap", 2000, config,
        storage_gb_months=100) == 2.3015
    assert router.storage_cost(config, 100) == 2.3
    assert router.storage_cost(config, 0) == 0.0
    assert router.storage_cost(config, None) == 0.0
    config["storage_price_per_gb_month_usd"] = 0.01
    assert router.estimate_cost(
        "cheap", 2000, config,
        storage_gb_months=100) == 1.0015
    for free in (None, 0):
        config["storage_price_per_gb_month_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            storage_gb_months=100) == 0.0015
    del config["storage_price_per_gb_month_usd"]
    assert router.storage_cost(config, 100) == 2.3


def test_storage_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        storage_gb_months=100) == 2.30075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        storage_gb_months=100) == 2.303
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        storage_gb_months=100) == 2.30165
    # Storage stacks with function time: 60,000
    # GB-seconds at $16.666667 per 1M adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        function_gb_seconds=60000,
        storage_gb_months=100) == 3.3015


def test_route_storage_gb_months_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), storage_gb_months=100)
    assert record["storage_gb_months"] == 100
    assert record["storage_cost_usd"] == 2.3
    assert record["estimated_cost_usd"] == 2.3015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "storage_gb_months" not in plain


def test_storage_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("keep the dataset", 0, config,
                          str(log), storage_gb_months=100)
    assert record["estimated_cost_usd"] == 2.3
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.9
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("keep the dataset", 0, config,
                     str(log), storage_gb_months=100)


def test_storage_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "100", True):
        with pytest.raises(ValueError,
                           match="storage_gb_months"):
            router.route("fix the typo", 2000, config, str(log),
                         storage_gb_months=bad)
        with pytest.raises(ValueError,
                           match="storage_gb_months"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               storage_gb_months=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.023", True):
        config["storage_price_per_gb_month_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="storage_price_per_gb_month"):
            router.validate_config(config)


def test_cli_storage_gb_months_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--storage-gb-months", "100",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "object storage: 100.0 GB-months " \
        "($2.3000 in storage fees)" in out.stdout
    assert "estimated cost: $2.3015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("keep the dataset\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--storage-gb-months", "100",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "object storage: 200.0 GB-months " \
        "($4.6000 in storage fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["storage_gb_months"] == 200.0
    assert summary["storage_cost_usd"] == 4.6
    assert router.summarise([])["storage_gb_months"] == 0


def test_estimate_cost_api_gateway_fee(config):
    # Cheap at 2000 tokens is $0.0015; 1M paid
    # API gateway requests at $3.50 per 1M
    # adds $3.50.
    assert router.estimate_cost(
        "cheap", 2000, config,
        api_gateway_requests=1000000) == 3.5015
    assert router.api_gateway_cost(
        config, 1000000) == 3.5
    assert router.api_gateway_cost(config, 0) == 0.0
    assert router.api_gateway_cost(config, None) == 0.0
    config["api_gateway_price_per_1m_requests_usd"] = 1.0
    assert router.estimate_cost(
        "cheap", 2000, config,
        api_gateway_requests=1000000) == 1.0015
    for free in (None, 0):
        config["api_gateway_price_per_1m_requests_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            api_gateway_requests=1000000) == 0.0015
    del config["api_gateway_price_per_1m_requests_usd"]
    assert router.api_gateway_cost(config, 1000000) == 3.5


def test_api_gateway_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        api_gateway_requests=1000000) == 3.50075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        api_gateway_requests=1000000) == 3.503
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        api_gateway_requests=1000000) == 3.50165
    # Gateway stacks with storage: 100 GB-months
    # at $0.023 per GB-month adds $2.30.
    assert router.estimate_cost(
        "cheap", 2000, config,
        storage_gb_months=100,
        api_gateway_requests=1000000) == 5.8015


def test_route_api_gateway_requests_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), api_gateway_requests=1000000)
    assert record["api_gateway_requests"] == 1000000
    assert record["api_gateway_cost_usd"] == 3.5
    assert record["estimated_cost_usd"] == 3.5015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "api_gateway_requests" not in plain


def test_api_gateway_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("serve the endpoint", 0, config,
                          str(log), api_gateway_requests=1000000)
    assert record["estimated_cost_usd"] == 3.5
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.9
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("serve the endpoint", 0, config,
                     str(log), api_gateway_requests=1000000)


def test_api_gateway_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "1000000", True, 1.5):
        with pytest.raises(ValueError,
                           match="api_gateway_requests"):
            router.route("fix the typo", 2000, config, str(log),
                         api_gateway_requests=bad)
        with pytest.raises(ValueError,
                           match="api_gateway_requests"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               api_gateway_requests=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "3.5", True):
        config["api_gateway_price_per_1m_requests_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="api_gateway_price_per_1m_requests"):
            router.validate_config(config)


def test_cli_api_gateway_requests_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--api-gateway-requests", "1000000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "api gateway: 1000000 requests " \
        "($3.5000 in gateway fees)" in out.stdout
    assert "estimated cost: $3.5015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("serve the endpoint\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--api-gateway-requests", "1000000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "api gateway: 2000000 requests " \
        "($7.0000 in gateway fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["api_gateway_requests"] == 2000000
    assert summary["api_gateway_cost_usd"] == 7.0
    assert router.summarise([])["api_gateway_requests"] == 0


def test_estimate_cost_queue_fee(config):
    # Cheap at 2000 tokens is $0.0015; 2.5M paid
    # message queue requests at $0.40 per 1M
    # adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        queue_requests=2500000) == 1.0015
    assert router.queue_cost(
        config, 2500000) == 1.0
    assert router.queue_cost(config, 0) == 0.0
    assert router.queue_cost(config, None) == 0.0
    config["queue_price_per_1m_requests_usd"] = 0.5
    assert router.estimate_cost(
        "cheap", 2000, config,
        queue_requests=2500000) == 1.2515
    for free in (None, 0):
        config["queue_price_per_1m_requests_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            queue_requests=2500000) == 0.0015
    del config["queue_price_per_1m_requests_usd"]
    assert router.queue_cost(config, 2500000) == 1.0


def test_queue_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        queue_requests=2500000) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        queue_requests=2500000) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        queue_requests=2500000) == 1.00165
    # Queue stacks with gateway: 1M gateway
    # requests at $3.50 per 1M adds $3.50.
    assert router.estimate_cost(
        "cheap", 2000, config,
        api_gateway_requests=1000000,
        queue_requests=2500000) == 4.5015


def test_route_queue_requests_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), queue_requests=2500000)
    assert record["queue_requests"] == 2500000
    assert record["queue_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "queue_requests" not in plain


def test_queue_fee_with_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("dispatch the jobs", 0, config,
                          str(log), queue_requests=2500000)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.9
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("dispatch the jobs", 0, config,
                     str(log), queue_requests=2500000)


def test_queue_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "2500000", True, 1.5):
        with pytest.raises(ValueError,
                           match="queue_requests"):
            router.route("fix the typo", 2000, config, str(log),
                         queue_requests=bad)
        with pytest.raises(ValueError,
                           match="queue_requests"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log),
                               queue_requests=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.4", True):
        config["queue_price_per_1m_requests_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="queue_price_per_1m_requests"):
            router.validate_config(config)


def test_cli_queue_requests_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--queue-requests", "2500000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "message queue: 2500000 requests " \
        "($1.0000 in queue fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("dispatch the jobs\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--queue-requests", "2500000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "message queue: 5000000 requests " \
        "($2.0000 in queue fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["queue_requests"] == 5000000
    assert summary["queue_cost_usd"] == 2.0
    assert router.summarise([])["queue_requests"] == 0


def test_estimate_cost_log_fee(config):
    # Cheap at 2000 tokens is $0.0015; 2 paid
    # gigabytes of log ingestion at $0.50 per
    # GB adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config, log_gb=2) == 1.0015
    assert router.log_ingestion_cost(config, 2) == 1.0
    assert router.log_ingestion_cost(config, 0) == 0.0
    assert router.log_ingestion_cost(config, None) == 0.0
    config["log_ingestion_price_per_gb_usd"] = 0.25
    assert router.estimate_cost(
        "cheap", 2000, config, log_gb=2) == 0.5015
    for free in (None, 0):
        config["log_ingestion_price_per_gb_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config, log_gb=2) == 0.0015
    del config["log_ingestion_price_per_gb_usd"]
    assert router.log_ingestion_cost(config, 2) == 1.0


def test_log_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        log_gb=2) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        log_gb=2) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        log_gb=2) == 1.00165
    # Logs stack with queue: 2.5M queue requests
    # at $0.40 per 1M adds another $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        queue_requests=2500000, log_gb=2) == 2.0015


def test_route_log_gb_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), log_gb=2)
    assert record["log_gb"] == 2
    assert record["log_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "log_gb" not in plain


def test_log_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("log the run", 0, config,
                          str(log), log_gb=2)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.9
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("log the run", 0, config,
                     str(log), log_gb=2)


def test_log_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "2", True):
        with pytest.raises(ValueError, match="log_gb"):
            router.route("fix the typo", 2000, config, str(log),
                         log_gb=bad)
        with pytest.raises(ValueError, match="log_gb"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), log_gb=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.5", True):
        config["log_ingestion_price_per_gb_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="log_ingestion_price_per_gb"):
            router.validate_config(config)


def test_cli_log_gb_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--log-gb", "2", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "log ingestion: 2.0 GB " \
        "($1.0000 in log fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("log the run\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--log-gb", "2",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "log ingestion: 4.0 GB " \
        "($2.0000 in log fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["log_gb"] == 4.0
    assert summary["log_cost_usd"] == 2.0
    assert router.summarise([])["log_gb"] == 0


def test_estimate_cost_db_write_fee(config):
    # Cheap at 2000 tokens is $0.0015; 1.6M paid
    # database write units at $0.625 per 1M adds
    # $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        db_write_units=1600000) == 1.0015
    assert router.db_write_cost(config, 1600000) == 1.0
    assert router.db_write_cost(config, 0) == 0.0
    assert router.db_write_cost(config, None) == 0.0
    config["db_write_price_per_1m_units_usd"] = 1.25
    assert router.estimate_cost(
        "cheap", 2000, config,
        db_write_units=1600000) == 2.0015
    for free in (None, 0):
        config["db_write_price_per_1m_units_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            db_write_units=1600000) == 0.0015
    del config["db_write_price_per_1m_units_usd"]
    assert router.db_write_cost(config, 1600000) == 1.0


def test_db_write_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        db_write_units=1600000) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        db_write_units=1600000) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        db_write_units=1600000) == 1.00165
    # Writes stack with logs: 2 log GB at $0.50
    # per GB adds another $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        log_gb=2, db_write_units=1600000) == 2.0015


def test_route_db_write_units_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), db_write_units=1600000)
    assert record["db_write_units"] == 1600000
    assert record["db_write_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "db_write_units" not in plain


def test_db_write_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("save the run state", 0, config,
                          str(log), db_write_units=1600000)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.9
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("save the run state", 0, config,
                     str(log), db_write_units=1600000)


def test_db_write_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "1600000", True):
        with pytest.raises(ValueError, match="db_write_units"):
            router.route("fix the typo", 2000, config, str(log),
                         db_write_units=bad)
        with pytest.raises(ValueError, match="db_write_units"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), db_write_units=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.625", True):
        config["db_write_price_per_1m_units_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="db_write_price_per_1m_units"):
            router.validate_config(config)


def test_cli_db_write_units_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--db-write-units", "1600000", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "database writes: 1600000 units " \
        "($1.0000 in database write fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("save the run state\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--db-write-units", "1600000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "database writes: 3200000 units " \
        "($2.0000 in database write fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["db_write_units"] == 3200000
    assert summary["db_write_cost_usd"] == 2.0
    assert router.summarise([])["db_write_units"] == 0


def test_estimate_cost_db_read_fee(config):
    # Cheap at 2000 tokens is $0.0015; 8M paid
    # database read units at $0.125 per 1M adds
    # $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        db_read_units=8000000) == 1.0015
    assert router.db_read_cost(config, 8000000) == 1.0
    assert router.db_read_cost(config, 0) == 0.0
    assert router.db_read_cost(config, None) == 0.0
    # Eventually consistent reads bill half a
    # unit, so fractional units price pro rata.
    assert router.db_read_cost(config, 0.5) == 0.0
    assert router.db_read_cost(config, 4000000.5) == 0.500000
    config["db_read_price_per_1m_units_usd"] = 0.25
    assert router.estimate_cost(
        "cheap", 2000, config,
        db_read_units=8000000) == 2.0015
    for free in (None, 0):
        config["db_read_price_per_1m_units_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            db_read_units=8000000) == 0.0015
    del config["db_read_price_per_1m_units_usd"]
    assert router.db_read_cost(config, 8000000) == 1.0


def test_db_read_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        db_read_units=8000000) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        db_read_units=8000000) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        db_read_units=8000000) == 1.00165
    # Reads stack with writes: 1.6M write units
    # at $0.625 per 1M adds another $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        db_write_units=1600000,
        db_read_units=8000000) == 2.0015


def test_route_db_read_units_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), db_read_units=8000000)
    assert record["db_read_units"] == 8000000
    assert record["db_read_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "db_read_units" not in plain


def test_db_read_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("reload the run state", 0, config,
                          str(log), db_read_units=8000000)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.9
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("reload the run state", 0, config,
                     str(log), db_read_units=8000000)


def test_db_read_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, -0.5, "8000000", True):
        with pytest.raises(ValueError, match="db_read_units"):
            router.route("fix the typo", 2000, config, str(log),
                         db_read_units=bad)
        with pytest.raises(ValueError, match="db_read_units"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), db_read_units=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.125", True):
        config["db_read_price_per_1m_units_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="db_read_price_per_1m_units"):
            router.validate_config(config)


def test_cli_db_read_units_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--db-read-units", "8000000", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "database reads: 8000000.0 units " \
        "($1.0000 in database read fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("reload the run state\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--db-read-units", "8000000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "database reads: 16000000.0 units " \
        "($2.0000 in database read fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["db_read_units"] == 16000000
    assert summary["db_read_cost_usd"] == 2.0
    assert router.summarise([])["db_read_units"] == 0


def test_estimate_cost_dns_fee(config):
    # Cheap at 2000 tokens is $0.0015; 2.5M paid
    # DNS queries at $0.40 per 1M adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        dns_queries=2500000) == 1.0015
    assert router.dns_cost(config, 2500000) == 1.0
    assert router.dns_cost(config, 0) == 0.0
    assert router.dns_cost(config, None) == 0.0
    config["dns_price_per_1m_queries_usd"] = 0.8
    assert router.estimate_cost(
        "cheap", 2000, config,
        dns_queries=2500000) == 2.0015
    for free in (None, 0):
        config["dns_price_per_1m_queries_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            dns_queries=2500000) == 0.0015
    del config["dns_price_per_1m_queries_usd"]
    assert router.dns_cost(config, 2500000) == 1.0


def test_dns_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        dns_queries=2500000) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        dns_queries=2500000) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        dns_queries=2500000) == 1.00165
    # DNS stacks with database reads: 8M read
    # units at $0.125 per 1M adds another $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        db_read_units=8000000,
        dns_queries=2500000) == 2.0015


def test_route_dns_queries_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), dns_queries=2500000)
    assert record["dns_queries"] == 2500000
    assert record["dns_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "dns_queries" not in plain


def test_dns_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("resolve the service names", 0, config,
                          str(log), dns_queries=2500000)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.9
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("resolve the service names", 0, config,
                     str(log), dns_queries=2500000)


def test_dns_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "2500000", True):
        with pytest.raises(ValueError, match="dns_queries"):
            router.route("fix the typo", 2000, config, str(log),
                         dns_queries=bad)
        with pytest.raises(ValueError, match="dns_queries"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), dns_queries=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.4", True):
        config["dns_price_per_1m_queries_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="dns_price_per_1m_queries"):
            router.validate_config(config)


def test_cli_dns_queries_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--dns-queries", "2500000", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "dns queries: 2500000 queries " \
        "($1.0000 in dns fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("resolve the service names\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--dns-queries", "2500000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "dns queries: 5000000 queries " \
        "($2.0000 in dns fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["dns_queries"] == 5000000
    assert summary["dns_cost_usd"] == 2.0
    assert router.summarise([])["dns_queries"] == 0


def test_estimate_cost_event_bus_fee(config):
    # Cheap at 2000 tokens is $0.0015; 1M paid
    # billed events at $1.00 per 1M adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        event_bus_events=1000000) == 1.0015
    assert router.event_bus_cost(config, 1000000) == 1.0
    assert router.event_bus_cost(config, 0) == 0.0
    assert router.event_bus_cost(config, None) == 0.0
    config["event_bus_price_per_1m_events_usd"] = 2.0
    assert router.estimate_cost(
        "cheap", 2000, config,
        event_bus_events=1000000) == 2.0015
    for free in (None, 0):
        config["event_bus_price_per_1m_events_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            event_bus_events=1000000) == 0.0015
    del config["event_bus_price_per_1m_events_usd"]
    assert router.event_bus_cost(config, 1000000) == 1.0


def test_event_bus_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        event_bus_events=1000000) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        event_bus_events=1000000) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        event_bus_events=1000000) == 1.00165
    # Event bus stacks with DNS: 2.5M queries
    # at $0.40 per 1M adds another $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        dns_queries=2500000,
        event_bus_events=1000000) == 2.0015


def test_route_event_bus_events_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), event_bus_events=1000000)
    assert record["event_bus_events"] == 1000000
    assert record["event_bus_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "event_bus_events" not in plain


def test_event_bus_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("publish the run events", 0, config,
                          str(log), event_bus_events=1000000)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.9
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("publish the run events", 0, config,
                     str(log), event_bus_events=1000000)


def test_event_bus_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "1000000", True):
        with pytest.raises(ValueError, match="event_bus_events"):
            router.route("fix the typo", 2000, config, str(log),
                         event_bus_events=bad)
        with pytest.raises(ValueError, match="event_bus_events"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), event_bus_events=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "1.0", True):
        config["event_bus_price_per_1m_events_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="event_bus_price_per_1m_events"):
            router.validate_config(config)


def test_cli_event_bus_events_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--event-bus-events", "1000000", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "event bus events: 1000000 events " \
        "($1.0000 in event bus fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("publish the run events\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--event-bus-events", "1000000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "event bus events: 2000000 events " \
        "($2.0000 in event bus fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["event_bus_events"] == 2000000
    assert summary["event_bus_cost_usd"] == 2.0
    assert router.summarise([])["event_bus_events"] == 0


def test_estimate_cost_push_notification_fee(config):
    # Cheap at 2000 tokens is $0.0015; 2M paid
    # notifications at $0.50 per 1M adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        push_notifications=2000000) == 1.0015
    assert router.push_notification_cost(config, 2000000) == 1.0
    assert router.push_notification_cost(config, 0) == 0.0
    assert router.push_notification_cost(config, None) == 0.0
    config["push_price_per_1m_notifications_usd"] = 1.0
    assert router.estimate_cost(
        "cheap", 2000, config,
        push_notifications=2000000) == 2.0015
    for free in (None, 0):
        config["push_price_per_1m_notifications_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            push_notifications=2000000) == 0.0015
    del config["push_price_per_1m_notifications_usd"]
    assert router.push_notification_cost(config, 2000000) == 1.0


def test_push_notification_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        push_notifications=2000000) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        push_notifications=2000000) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        push_notifications=2000000) == 1.00165
    # Push stacks with the event bus: 1M events
    # at $1.00 per 1M adds another $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        event_bus_events=1000000,
        push_notifications=2000000) == 2.0015


def test_route_push_notifications_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), push_notifications=2000000)
    assert record["push_notifications"] == 2000000
    assert record["push_notification_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "push_notifications" not in plain


def test_push_notification_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("ping the users", 0, config,
                          str(log), push_notifications=2000000)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.9
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("ping the users", 0, config,
                     str(log), push_notifications=2000000)


def test_push_notification_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "2000000", True):
        with pytest.raises(ValueError, match="push_notifications"):
            router.route("fix the typo", 2000, config, str(log),
                         push_notifications=bad)
        with pytest.raises(ValueError, match="push_notifications"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), push_notifications=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.5", True):
        config["push_price_per_1m_notifications_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="push_price_per_1m_notifications"):
            router.validate_config(config)


def test_cli_push_notifications_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--push-notifications", "2000000", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "push notifications: 2000000 notifications " \
        "($1.0000 in push fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("ping the users\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--push-notifications", "2000000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "push notifications: 4000000 notifications " \
        "($2.0000 in push fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["push_notifications"] == 4000000
    assert summary["push_notification_cost_usd"] == 2.0
    assert router.summarise([])["push_notifications"] == 0


def test_estimate_cost_waf_fee(config):
    # Cheap at 2000 tokens is $0.0015; 5M inspected
    # requests at $0.60 per 1M adds $3.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        waf_requests=5000000) == 3.0015
    assert router.waf_cost(config, 5000000) == 3.0
    assert router.waf_cost(config, 0) == 0.0
    assert router.waf_cost(config, None) == 0.0
    config["waf_price_per_1m_requests_usd"] = 1.0
    assert router.estimate_cost(
        "cheap", 2000, config,
        waf_requests=5000000) == 5.0015
    for free in (None, 0):
        config["waf_price_per_1m_requests_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            waf_requests=5000000) == 0.0015
    del config["waf_price_per_1m_requests_usd"]
    assert router.waf_cost(config, 5000000) == 3.0


def test_waf_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        waf_requests=5000000) == 3.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        waf_requests=5000000) == 3.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        waf_requests=5000000) == 3.00165
    # WAF stacks with push: 2M notifications
    # at $0.50 per 1M adds another $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        push_notifications=2000000,
        waf_requests=5000000) == 4.0015


def test_route_waf_requests_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), waf_requests=5000000)
    assert record["waf_requests"] == 5000000
    assert record["waf_cost_usd"] == 3.0
    assert record["estimated_cost_usd"] == 3.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "waf_requests" not in plain


def test_waf_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("serve the endpoint", 0, config,
                          str(log), waf_requests=5000000)
    assert record["estimated_cost_usd"] == 3.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 2.9
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("serve the endpoint", 0, config,
                     str(log), waf_requests=5000000)


def test_waf_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "5000000", True):
        with pytest.raises(ValueError, match="waf_requests"):
            router.route("fix the typo", 2000, config, str(log),
                         waf_requests=bad)
        with pytest.raises(ValueError, match="waf_requests"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), waf_requests=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.6", True):
        config["waf_price_per_1m_requests_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="waf_price_per_1m_requests"):
            router.validate_config(config)


def test_cli_waf_requests_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--waf-requests", "5000000", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "waf requests: 5000000 requests " \
        "($3.0000 in waf fees)" in out.stdout
    assert "estimated cost: $3.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("serve the endpoint\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--waf-requests", "5000000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "waf requests: 10000000 requests " \
        "($6.0000 in waf fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["waf_requests"] == 10000000
    assert summary["waf_cost_usd"] == 6.0
    assert router.summarise([])["waf_requests"] == 0


def test_estimate_cost_workflow_fee(config):
    # Cheap at 2000 tokens is $0.0015; 40,000 paid
    # transitions at $25.00 per 1M adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        workflow_transitions=40000) == 1.0015
    assert router.workflow_cost(config, 40000) == 1.0
    assert router.workflow_cost(config, 0) == 0.0
    assert router.workflow_cost(config, None) == 0.0
    config["workflow_price_per_1m_transitions_usd"] = 50.0
    assert router.estimate_cost(
        "cheap", 2000, config,
        workflow_transitions=40000) == 2.0015
    for free in (None, 0):
        config["workflow_price_per_1m_transitions_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            workflow_transitions=40000) == 0.0015
    del config["workflow_price_per_1m_transitions_usd"]
    assert router.workflow_cost(config, 40000) == 1.0


def test_workflow_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        workflow_transitions=40000) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        workflow_transitions=40000) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        workflow_transitions=40000) == 1.00165
    # Workflow stacks with WAF: 5M inspected requests
    # at $0.60 per 1M adds another $3.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        waf_requests=5000000,
        workflow_transitions=40000) == 4.0015


def test_route_workflow_transitions_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), workflow_transitions=40000)
    assert record["workflow_transitions"] == 40000
    assert record["workflow_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "workflow_transitions" not in plain


def test_workflow_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("run the workflow", 0, config,
                          str(log), workflow_transitions=40000)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.9
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("run the workflow", 0, config,
                     str(log), workflow_transitions=40000)


def test_workflow_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "40000", True):
        with pytest.raises(ValueError, match="workflow_transitions"):
            router.route("fix the typo", 2000, config, str(log),
                         workflow_transitions=bad)
        with pytest.raises(ValueError, match="workflow_transitions"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), workflow_transitions=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "25.0", True):
        config["workflow_price_per_1m_transitions_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="workflow_price_per_1m_transitions"):
            router.validate_config(config)


def test_cli_workflow_transitions_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--workflow-transitions", "40000", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "workflow transitions: 40000 transitions " \
        "($1.0000 in workflow fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("run the workflow\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--workflow-transitions", "40000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "workflow transitions: 80000 transitions " \
        "($2.0000 in workflow fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["workflow_transitions"] == 80000
    assert summary["workflow_cost_usd"] == 2.0
    assert router.summarise([])["workflow_transitions"] == 0


def test_estimate_cost_storage_write_fee(config):
    # Cheap at 2000 tokens is $0.0015; 200,000 write
    # requests at $5.00 per 1M adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        storage_write_requests=200000) == 1.0015
    assert router.storage_write_cost(config, 200000) == 1.0
    assert router.storage_write_cost(config, 0) == 0.0
    assert router.storage_write_cost(config, None) == 0.0
    config["storage_write_price_per_1m_requests_usd"] = 10.0
    assert router.estimate_cost(
        "cheap", 2000, config,
        storage_write_requests=200000) == 2.0015
    for free in (None, 0):
        config["storage_write_price_per_1m_requests_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            storage_write_requests=200000) == 0.0015
    del config["storage_write_price_per_1m_requests_usd"]
    assert router.storage_write_cost(config, 200000) == 1.0


def test_storage_write_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        storage_write_requests=200000) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        storage_write_requests=200000) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        storage_write_requests=200000) == 1.00165
    # Storage writes stack with workflow: 40,000 paid
    # transitions at $25.00 per 1M adds another $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        workflow_transitions=40000,
        storage_write_requests=200000) == 2.0015


def test_route_storage_write_requests_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), storage_write_requests=200000)
    assert record["storage_write_requests"] == 200000
    assert record["storage_write_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "storage_write_requests" not in plain


def test_storage_write_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("write the output files", 0, config,
                          str(log), storage_write_requests=200000)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.9
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("write the output files", 0, config,
                     str(log), storage_write_requests=200000)


def test_storage_write_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "200000", True):
        with pytest.raises(ValueError, match="storage_write_requests"):
            router.route("fix the typo", 2000, config, str(log),
                         storage_write_requests=bad)
        with pytest.raises(ValueError, match="storage_write_requests"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), storage_write_requests=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "5.0", True):
        config["storage_write_price_per_1m_requests_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="storage_write_price_per_1m_requests"):
            router.validate_config(config)


def test_cli_storage_write_requests_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--storage-write-requests", "200000", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "storage write requests: 200000 requests " \
        "($1.0000 in storage write fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("write the output files\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--storage-write-requests", "200000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "storage write requests: 400000 requests " \
        "($2.0000 in storage write fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["storage_write_requests"] == 400000
    assert summary["storage_write_cost_usd"] == 2.0
    assert router.summarise([])["storage_write_requests"] == 0


def test_estimate_cost_storage_read_fee(config):
    # Cheap at 2000 tokens is $0.0015; 2,500,000 read
    # requests at $0.40 per 1M adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        storage_read_requests=2500000) == 1.0015
    assert router.storage_read_cost(config, 2500000) == 1.0
    assert router.storage_read_cost(config, 0) == 0.0
    assert router.storage_read_cost(config, None) == 0.0
    config["storage_read_price_per_1m_requests_usd"] = 0.8
    assert router.estimate_cost(
        "cheap", 2000, config,
        storage_read_requests=2500000) == 2.0015
    for free in (None, 0):
        config["storage_read_price_per_1m_requests_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            storage_read_requests=2500000) == 0.0015
    del config["storage_read_price_per_1m_requests_usd"]
    assert router.storage_read_cost(config, 2500000) == 1.0


def test_storage_read_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        storage_read_requests=2500000) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        storage_read_requests=2500000) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        storage_read_requests=2500000) == 1.00165
    # Storage reads stack with writes: 200,000 write
    # requests at $5.00 per 1M adds another $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        storage_write_requests=200000,
        storage_read_requests=2500000) == 2.0015


def test_route_storage_read_requests_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), storage_read_requests=2500000)
    assert record["storage_read_requests"] == 2500000
    assert record["storage_read_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "storage_read_requests" not in plain


def test_storage_read_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("read the input files", 0, config,
                          str(log), storage_read_requests=2500000)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.9
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("read the input files", 0, config,
                     str(log), storage_read_requests=2500000)


def test_storage_read_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "2500000", True):
        with pytest.raises(ValueError, match="storage_read_requests"):
            router.route("fix the typo", 2000, config, str(log),
                         storage_read_requests=bad)
        with pytest.raises(ValueError, match="storage_read_requests"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), storage_read_requests=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.4", True):
        config["storage_read_price_per_1m_requests_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="storage_read_price_per_1m_requests"):
            router.validate_config(config)


def test_cli_storage_read_requests_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--storage-read-requests", "2500000", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "storage read requests: 2500000 requests " \
        "($1.0000 in storage read fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("read the input files\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--storage-read-requests", "2500000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "storage read requests: 5000000 requests " \
        "($2.0000 in storage read fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["storage_read_requests"] == 5000000
    assert summary["storage_read_cost_usd"] == 2.0
    assert router.summarise([])["storage_read_requests"] == 0


def test_estimate_cost_function_request_fee(config):
    # Cheap at 2000 tokens is $0.0015; 5,000,000 function
    # requests at $0.20 per 1M adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        function_requests=5000000) == 1.0015
    assert router.function_request_cost(config, 5000000) == 1.0
    assert router.function_request_cost(config, 0) == 0.0
    assert router.function_request_cost(config, None) == 0.0
    config["function_request_price_per_1m_requests_usd"] = 0.4
    assert router.estimate_cost(
        "cheap", 2000, config,
        function_requests=5000000) == 2.0015
    for free in (None, 0):
        config["function_request_price_per_1m_requests_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            function_requests=5000000) == 0.0015
    del config["function_request_price_per_1m_requests_usd"]
    assert router.function_request_cost(config, 5000000) == 1.0


def test_function_request_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        function_requests=5000000) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        function_requests=5000000) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        function_requests=5000000) == 1.00165
    # Function requests stack with storage reads: 2,500,000
    # read requests at $0.40 per 1M adds another $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        storage_read_requests=2500000,
        function_requests=5000000) == 2.0015


def test_route_function_requests_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), function_requests=5000000)
    assert record["function_requests"] == 5000000
    assert record["function_request_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "function_requests" not in plain


def test_function_request_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("invoke the workers", 0, config,
                          str(log), function_requests=5000000)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.9
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("invoke the workers", 0, config,
                     str(log), function_requests=5000000)


def test_function_request_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "5000000", True):
        with pytest.raises(ValueError, match="function_requests"):
            router.route("fix the typo", 2000, config, str(log),
                         function_requests=bad)
        with pytest.raises(ValueError, match="function_requests"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), function_requests=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.2", True):
        config["function_request_price_per_1m_requests_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="function_request_price_per_1m_requests"):
            router.validate_config(config)


def test_cli_function_requests_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--function-requests", "5000000", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "function requests: 5000000 requests " \
        "($1.0000 in function request fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("invoke the workers\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--function-requests", "5000000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "function requests: 10000000 requests " \
        "($2.0000 in function request fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["function_requests"] == 10000000
    assert summary["function_request_cost_usd"] == 2.0
    assert router.summarise([])["function_requests"] == 0

def test_estimate_cost_cdn_request_fee(config):
    # Cheap at 2000 tokens is $0.0015; 1,000,000 CDN
    # requests at $1.00 per 1M adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        cdn_requests=1000000) == 1.0015
    assert router.cdn_request_cost(config, 1000000) == 1.0
    assert router.cdn_request_cost(config, 0) == 0.0
    assert router.cdn_request_cost(config, None) == 0.0
    config["cdn_request_price_per_1m_requests_usd"] = 2.0
    assert router.estimate_cost(
        "cheap", 2000, config,
        cdn_requests=1000000) == 2.0015
    for free in (None, 0):
        config["cdn_request_price_per_1m_requests_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            cdn_requests=1000000) == 0.0015
    del config["cdn_request_price_per_1m_requests_usd"]
    assert router.cdn_request_cost(config, 1000000) == 1.0


def test_cdn_request_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        cdn_requests=1000000) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        cdn_requests=1000000) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        cdn_requests=1000000) == 1.00165
    # CDN requests stack with function requests: 5,000,000
    # function requests at $0.20 per 1M adds another $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        function_requests=5000000,
        cdn_requests=1000000) == 2.0015


def test_route_cdn_requests_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), cdn_requests=1000000)
    assert record["cdn_requests"] == 1000000
    assert record["cdn_request_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "cdn_requests" not in plain


def test_cdn_request_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("serve the assets", 0, config,
                          str(log), cdn_requests=1000000)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.9
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("serve the assets", 0, config,
                     str(log), cdn_requests=1000000)


def test_cdn_request_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "1000000", True):
        with pytest.raises(ValueError, match="cdn_requests"):
            router.route("fix the typo", 2000, config, str(log),
                         cdn_requests=bad)
        with pytest.raises(ValueError, match="cdn_requests"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), cdn_requests=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "1.0", True):
        config["cdn_request_price_per_1m_requests_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="cdn_request_price_per_1m_requests"):
            router.validate_config(config)


def test_cli_cdn_requests_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--cdn-requests", "1000000", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "cdn requests: 1000000 requests " \
        "($1.0000 in cdn request fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("serve the assets\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--cdn-requests", "1000000",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "cdn requests: 2000000 requests " \
        "($2.0000 in cdn request fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["cdn_requests"] == 2000000
    assert summary["cdn_request_cost_usd"] == 2.0
    assert router.summarise([])["cdn_requests"] == 0


def test_estimate_cost_load_balancer_fee(config):
    # Cheap at 2000 tokens is $0.0015; 40 load balancer
    # hours at $0.0225 per hour adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        load_balancer_hours=40) == 0.9015
    assert router.load_balancer_cost(config, 40) == 0.9
    assert router.load_balancer_cost(config, 0) == 0.0
    assert router.load_balancer_cost(config, None) == 0.0
    config["load_balancer_price_per_hour_usd"] = 0.045
    assert router.estimate_cost(
        "cheap", 2000, config,
        load_balancer_hours=40) == 1.8015
    for free in (None, 0):
        config["load_balancer_price_per_hour_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            load_balancer_hours=40) == 0.0015
    del config["load_balancer_price_per_hour_usd"]
    assert router.load_balancer_cost(config, 40) == 0.9


def test_load_balancer_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        load_balancer_hours=40) == 0.90075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        load_balancer_hours=40) == 0.903
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        load_balancer_hours=40) == 0.90165
    # Load balancer hours stack with CDN requests:
    # 1,000,000 CDN requests at $1.00 per 1M adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        cdn_requests=1000000,
        load_balancer_hours=40) == 1.9015


def test_route_load_balancer_hours_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), load_balancer_hours=40)
    assert record["load_balancer_hours"] == 40
    assert record["load_balancer_cost_usd"] == 0.9
    assert record["estimated_cost_usd"] == 0.9015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "load_balancer_hours" not in plain


def test_load_balancer_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("serve the assets", 0, config,
                          str(log), load_balancer_hours=40)
    assert record["estimated_cost_usd"] == 0.9
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.8
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("serve the assets", 0, config,
                     str(log), load_balancer_hours=40)


def test_load_balancer_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "40", True):
        with pytest.raises(ValueError, match="load_balancer_hours"):
            router.route("fix the typo", 2000, config, str(log),
                         load_balancer_hours=bad)
        with pytest.raises(ValueError, match="load_balancer_hours"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), load_balancer_hours=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.0225", True):
        config["load_balancer_price_per_hour_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="load_balancer_price_per_hour"):
            router.validate_config(config)


def test_cli_load_balancer_hours_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--load-balancer-hours", "40", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "load balancer hours: 40 hours " \
        "($0.9000 in load balancer fees)" in out.stdout
    assert "estimated cost: $0.9015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("serve the assets\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--load-balancer-hours", "40",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "load balancer hours: 80 hours " \
        "($1.8000 in load balancer fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["load_balancer_hours"] == 80
    assert summary["load_balancer_cost_usd"] == 1.8
    assert router.summarise([])["load_balancer_hours"] == 0


def test_estimate_cost_nat_gateway_fee(config):
    # Cheap at 2000 tokens is $0.0015; 20 NAT gateway
    # hours at $0.045 per hour adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        nat_gateway_hours=20) == 0.9015
    assert router.nat_gateway_cost(config, 20) == 0.9
    assert router.nat_gateway_cost(config, 0) == 0.0
    assert router.nat_gateway_cost(config, None) == 0.0
    config["nat_gateway_price_per_hour_usd"] = 0.09
    assert router.estimate_cost(
        "cheap", 2000, config,
        nat_gateway_hours=20) == 1.8015
    for free in (None, 0):
        config["nat_gateway_price_per_hour_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            nat_gateway_hours=20) == 0.0015
    del config["nat_gateway_price_per_hour_usd"]
    assert router.nat_gateway_cost(config, 20) == 0.9


def test_nat_gateway_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        nat_gateway_hours=20) == 0.90075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        nat_gateway_hours=20) == 0.903
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        nat_gateway_hours=20) == 0.90165
    # NAT gateway hours stack with load balancer hours:
    # 40 load balancer hours at $0.0225 adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        load_balancer_hours=40,
        nat_gateway_hours=20) == 1.8015


def test_route_nat_gateway_hours_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), nat_gateway_hours=20)
    assert record["nat_gateway_hours"] == 20
    assert record["nat_gateway_cost_usd"] == 0.9
    assert record["estimated_cost_usd"] == 0.9015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "nat_gateway_hours" not in plain


def test_nat_gateway_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("call the model API", 0, config,
                          str(log), nat_gateway_hours=20)
    assert record["estimated_cost_usd"] == 0.9
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.8
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("call the model API", 0, config,
                     str(log), nat_gateway_hours=20)


def test_nat_gateway_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "20", True):
        with pytest.raises(ValueError, match="nat_gateway_hours"):
            router.route("fix the typo", 2000, config, str(log),
                         nat_gateway_hours=bad)
        with pytest.raises(ValueError, match="nat_gateway_hours"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), nat_gateway_hours=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.045", True):
        config["nat_gateway_price_per_hour_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="nat_gateway_price_per_hour"):
            router.validate_config(config)


def test_cli_nat_gateway_hours_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--nat-gateway-hours", "20", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "NAT gateway hours: 20 hours " \
        "($0.9000 in NAT gateway fees)" in out.stdout
    assert "estimated cost: $0.9015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("call the model API\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--nat-gateway-hours", "20",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "NAT gateway hours: 40 hours " \
        "($1.8000 in NAT gateway fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["nat_gateway_hours"] == 40
    assert summary["nat_gateway_cost_usd"] == 1.8
    assert router.summarise([])["nat_gateway_hours"] == 0


def test_estimate_cost_public_ipv4_fee(config):
    # Cheap at 2000 tokens is $0.0015; 180 public IPv4
    # hours at $0.005 per hour adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        public_ipv4_hours=180) == 0.9015
    assert router.public_ipv4_cost(config, 180) == 0.9
    assert router.public_ipv4_cost(config, 0) == 0.0
    assert router.public_ipv4_cost(config, None) == 0.0
    config["public_ipv4_price_per_hour_usd"] = 0.01
    assert router.estimate_cost(
        "cheap", 2000, config,
        public_ipv4_hours=180) == 1.8015
    for free in (None, 0):
        config["public_ipv4_price_per_hour_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            public_ipv4_hours=180) == 0.0015
    del config["public_ipv4_price_per_hour_usd"]
    assert router.public_ipv4_cost(config, 180) == 0.9


def test_public_ipv4_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        public_ipv4_hours=180) == 0.90075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        public_ipv4_hours=180) == 0.903
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        public_ipv4_hours=180) == 0.90165
    # Public IPv4 hours stack with NAT gateway hours:
    # 20 NAT gateway hours at $0.045 adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        nat_gateway_hours=20,
        public_ipv4_hours=180) == 1.8015


def test_route_public_ipv4_hours_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), public_ipv4_hours=180)
    assert record["public_ipv4_hours"] == 180
    assert record["public_ipv4_cost_usd"] == 0.9
    assert record["estimated_cost_usd"] == 0.9015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "public_ipv4_hours" not in plain


def test_public_ipv4_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("call the model API", 0, config,
                          str(log), public_ipv4_hours=180)
    assert record["estimated_cost_usd"] == 0.9
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.8
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("call the model API", 0, config,
                     str(log), public_ipv4_hours=180)


def test_public_ipv4_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "180", True):
        with pytest.raises(ValueError, match="public_ipv4_hours"):
            router.route("fix the typo", 2000, config, str(log),
                         public_ipv4_hours=bad)
        with pytest.raises(ValueError, match="public_ipv4_hours"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), public_ipv4_hours=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.005", True):
        config["public_ipv4_price_per_hour_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="public_ipv4_price_per_hour"):
            router.validate_config(config)


def test_cli_public_ipv4_hours_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--public-ipv4-hours", "180", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "public IPv4 hours: 180 hours " \
        "($0.9000 in public IPv4 fees)" in out.stdout
    assert "estimated cost: $0.9015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("call the model API\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--public-ipv4-hours", "180",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "public IPv4 hours: 360 hours " \
        "($1.8000 in public IPv4 fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["public_ipv4_hours"] == 360
    assert summary["public_ipv4_cost_usd"] == 1.8
    assert router.summarise([])["public_ipv4_hours"] == 0


def test_estimate_cost_vpn_connection_fee(config):
    # Cheap at 2000 tokens is $0.0015; 18 VPN connection
    # hours at $0.05 per hour adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        vpn_connection_hours=18) == 0.9015
    assert router.vpn_connection_cost(config, 18) == 0.9
    assert router.vpn_connection_cost(config, 0) == 0.0
    assert router.vpn_connection_cost(config, None) == 0.0
    config["vpn_connection_price_per_hour_usd"] = 0.1
    assert router.estimate_cost(
        "cheap", 2000, config,
        vpn_connection_hours=18) == 1.8015
    for free in (None, 0):
        config["vpn_connection_price_per_hour_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            vpn_connection_hours=18) == 0.0015
    del config["vpn_connection_price_per_hour_usd"]
    assert router.vpn_connection_cost(config, 18) == 0.9


def test_vpn_connection_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        vpn_connection_hours=18) == 0.90075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        vpn_connection_hours=18) == 0.903
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        vpn_connection_hours=18) == 0.90165
    # VPN connection hours stack with public IPv4 hours:
    # 180 public IPv4 hours at $0.005 adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        public_ipv4_hours=180,
        vpn_connection_hours=18) == 1.8015


def test_route_vpn_connection_hours_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), vpn_connection_hours=18)
    assert record["vpn_connection_hours"] == 18
    assert record["vpn_connection_cost_usd"] == 0.9
    assert record["estimated_cost_usd"] == 0.9015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "vpn_connection_hours" not in plain


def test_vpn_connection_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("call the model API", 0, config,
                          str(log), vpn_connection_hours=18)
    assert record["estimated_cost_usd"] == 0.9
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.8
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("call the model API", 0, config,
                     str(log), vpn_connection_hours=18)


def test_vpn_connection_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "18", True):
        with pytest.raises(ValueError, match="vpn_connection_hours"):
            router.route("fix the typo", 2000, config, str(log),
                         vpn_connection_hours=bad)
        with pytest.raises(ValueError, match="vpn_connection_hours"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), vpn_connection_hours=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.05", True):
        config["vpn_connection_price_per_hour_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="vpn_connection_price_per_hour"):
            router.validate_config(config)


def test_cli_vpn_connection_hours_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--vpn-connection-hours", "18", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "VPN connection hours: 18 hours " \
        "($0.9000 in VPN connection fees)" in out.stdout
    assert "estimated cost: $0.9015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("call the model API\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--vpn-connection-hours", "18",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "VPN connection hours: 36 hours " \
        "($1.8000 in VPN connection fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["vpn_connection_hours"] == 36
    assert summary["vpn_connection_cost_usd"] == 1.8
    assert router.summarise([])["vpn_connection_hours"] == 0


def test_estimate_cost_vpc_endpoint_fee(config):
    # Cheap at 2000 tokens is $0.0015; 90 VPC endpoint
    # AZ-hours at $0.01 per hour adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        vpc_endpoint_hours=90) == 0.9015
    assert router.vpc_endpoint_cost(config, 90) == 0.9
    assert router.vpc_endpoint_cost(config, 0) == 0.0
    assert router.vpc_endpoint_cost(config, None) == 0.0
    config["vpc_endpoint_price_per_hour_usd"] = 0.02
    assert router.estimate_cost(
        "cheap", 2000, config,
        vpc_endpoint_hours=90) == 1.8015
    for free in (None, 0):
        config["vpc_endpoint_price_per_hour_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            vpc_endpoint_hours=90) == 0.0015
    del config["vpc_endpoint_price_per_hour_usd"]
    assert router.vpc_endpoint_cost(config, 90) == 0.9


def test_vpc_endpoint_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        vpc_endpoint_hours=90) == 0.90075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        vpc_endpoint_hours=90) == 0.903
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        vpc_endpoint_hours=90) == 0.90165
    # VPC endpoint hours stack with VPN connection hours:
    # 18 VPN connection hours at $0.05 adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        vpn_connection_hours=18,
        vpc_endpoint_hours=90) == 1.8015


def test_route_vpc_endpoint_hours_logs_and_baseline(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("fix the typo in the README", 2000, config,
                          str(log), vpc_endpoint_hours=90)
    assert record["vpc_endpoint_hours"] == 90
    assert record["vpc_endpoint_cost_usd"] == 0.9
    assert record["estimated_cost_usd"] == 0.9015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "vpc_endpoint_hours" not in plain


def test_vpc_endpoint_fee_with_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route("call the model API", 0, config,
                          str(log), vpc_endpoint_hours=90)
    assert record["estimated_cost_usd"] == 0.9
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.8
    with pytest.raises(ValueError, match="monthly budget"):
        router.route("call the model API", 0, config,
                     str(log), vpc_endpoint_hours=90)


def test_vpc_endpoint_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "90", True):
        with pytest.raises(ValueError, match="vpc_endpoint_hours"):
            router.route("fix the typo", 2000, config, str(log),
                         vpc_endpoint_hours=bad)
        with pytest.raises(ValueError, match="vpc_endpoint_hours"):
            router.route_batch(["fix the typo"], 2000, config,
                               str(log), vpc_endpoint_hours=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.01", True):
        config["vpc_endpoint_price_per_hour_usd"] = bad_price
        with pytest.raises(
                ValueError,
                match="vpc_endpoint_price_per_hour"):
            router.validate_config(config)


def test_cli_vpc_endpoint_hours_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--vpc-endpoint-hours", "90", "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "VPC endpoint hours: 90 hours " \
        "($0.9000 in VPC endpoint fees)" in out.stdout
    assert "estimated cost: $0.9015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("call the model API\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000", "--vpc-endpoint-hours", "90",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "VPC endpoint hours: 180 hours " \
        "($1.8000 in VPC endpoint fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["vpc_endpoint_hours"] == 180
    assert summary["vpc_endpoint_cost_usd"] == 1.8
    assert router.summarise([])["vpc_endpoint_hours"] == 0


def test_estimate_cost_transit_gateway_attachment_fee(config):
    # Cheap at 2000 tokens is $0.0015; 18 transit gateway
    # attachment-hours at $0.05 per hour adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        transit_gateway_attachment_hours=18) == 0.9015
    assert router.transit_gateway_attachment_cost(
        config, 18) == 0.9
    assert router.transit_gateway_attachment_cost(
        config, 0) == 0.0
    assert router.transit_gateway_attachment_cost(
        config, None) == 0.0
    config["transit_gateway_attachment_price_per_hour_usd"] = 0.1
    assert router.estimate_cost(
        "cheap", 2000, config,
        transit_gateway_attachment_hours=18) == 1.8015
    for free in (None, 0):
        config[
            "transit_gateway_attachment_price_per_hour_usd"
        ] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            transit_gateway_attachment_hours=18) == 0.0015
    del config["transit_gateway_attachment_price_per_hour_usd"]
    assert router.transit_gateway_attachment_cost(
        config, 18) == 0.9


def test_transit_gateway_attachment_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        transit_gateway_attachment_hours=18) == 0.90075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        transit_gateway_attachment_hours=18) == 0.903
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        transit_gateway_attachment_hours=18) == 0.90165
    # Transit gateway attachment hours stack with VPC
    # endpoint hours: 90 endpoint-AZ-hours at $0.01 adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        vpc_endpoint_hours=90,
        transit_gateway_attachment_hours=18) == 1.8015


def test_route_transit_gateway_attachment_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "fix the typo in the README", 2000, config,
        str(log), transit_gateway_attachment_hours=18)
    assert record["transit_gateway_attachment_hours"] == 18
    assert record[
        "transit_gateway_attachment_cost_usd"] == 0.9
    assert record["estimated_cost_usd"] == 0.9015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "transit_gateway_attachment_hours" not in plain


def test_transit_gateway_attachment_fee_unknown_tokens(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "call the model API", 0, config,
        str(log), transit_gateway_attachment_hours=18)
    assert record["estimated_cost_usd"] == 0.9
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.8
    with pytest.raises(ValueError, match="monthly budget"):
        router.route(
            "call the model API", 0, config,
            str(log), transit_gateway_attachment_hours=18)


def test_transit_gateway_attachment_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "18", True):
        with pytest.raises(
                ValueError,
                match="transit_gateway_attachment_hours"):
            router.route(
                "fix the typo", 2000, config, str(log),
                transit_gateway_attachment_hours=bad)
        with pytest.raises(
                ValueError,
                match="transit_gateway_attachment_hours"):
            router.route_batch(
                ["fix the typo"], 2000, config,
                str(log),
                transit_gateway_attachment_hours=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.05", True):
        config[
            "transit_gateway_attachment_price_per_hour_usd"
        ] = bad_price
        with pytest.raises(
                ValueError,
                match="transit_gateway_attachment_price"):
            router.validate_config(config)


def test_cli_transit_gateway_attachment_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--transit-gateway-attachment-hours", "18",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "transit gateway attachment hours: 18 hours " \
        "($0.9000 in transit gateway attachment fees)" \
        in out.stdout
    assert "estimated cost: $0.9015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("call the model API\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--transit-gateway-attachment-hours", "18",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "transit gateway attachment hours: 36 hours " \
        "($1.8000 in transit gateway attachment fees)" \
        in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["transit_gateway_attachment_hours"] == 36
    assert summary[
        "transit_gateway_attachment_cost_usd"] == 1.8
    assert router.summarise([])[
        "transit_gateway_attachment_hours"] == 0


def test_estimate_cost_eks_cluster_fee(config):
    # Cheap at 2000 tokens is $0.0015; 9 EKS
    # cluster-hours at $0.10 per hour adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        eks_cluster_hours=9) == 0.9015
    assert router.eks_cluster_cost(config, 9) == 0.9
    assert router.eks_cluster_cost(config, 0) == 0.0
    assert router.eks_cluster_cost(config, None) == 0.0
    config["eks_cluster_price_per_hour_usd"] = 0.2
    assert router.estimate_cost(
        "cheap", 2000, config,
        eks_cluster_hours=9) == 1.8015
    for free in (None, 0):
        config["eks_cluster_price_per_hour_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            eks_cluster_hours=9) == 0.0015
    del config["eks_cluster_price_per_hour_usd"]
    assert router.eks_cluster_cost(config, 9) == 0.9


def test_eks_cluster_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        eks_cluster_hours=9) == 0.90075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        eks_cluster_hours=9) == 0.903
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        eks_cluster_hours=9) == 0.90165
    # EKS cluster hours stack with transit gateway
    # attachment hours: 18 at $0.05 adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        transit_gateway_attachment_hours=18,
        eks_cluster_hours=9) == 1.8015


def test_route_eks_cluster_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "fix the typo in the README", 2000, config,
        str(log), eks_cluster_hours=9)
    assert record["eks_cluster_hours"] == 9
    assert record["eks_cluster_cost_usd"] == 0.9
    assert record["estimated_cost_usd"] == 0.9015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "eks_cluster_hours" not in plain


def test_eks_cluster_fee_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "call the model API", 0, config,
        str(log), eks_cluster_hours=9)
    assert record["estimated_cost_usd"] == 0.9
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.8
    with pytest.raises(ValueError, match="monthly budget"):
        router.route(
            "call the model API", 0, config,
            str(log), eks_cluster_hours=9)


def test_eks_cluster_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "9", True):
        with pytest.raises(
                ValueError, match="eks_cluster_hours"):
            router.route(
                "fix the typo", 2000, config, str(log),
                eks_cluster_hours=bad)
        with pytest.raises(
                ValueError, match="eks_cluster_hours"):
            router.route_batch(
                ["fix the typo"], 2000, config,
                str(log), eks_cluster_hours=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.1", True):
        config["eks_cluster_price_per_hour_usd"] = bad_price
        with pytest.raises(
                ValueError, match="eks_cluster_price"):
            router.validate_config(config)


def test_cli_eks_cluster_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--eks-cluster-hours", "9",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "EKS cluster hours: 9 hours " \
        "($0.9000 in EKS cluster fees)" in out.stdout
    assert "estimated cost: $0.9015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("call the model API\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--eks-cluster-hours", "9",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "EKS cluster hours: 18 hours " \
        "($1.8000 in EKS cluster fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["eks_cluster_hours"] == 18
    assert summary["eks_cluster_cost_usd"] == 1.8
    assert router.summarise([])["eks_cluster_hours"] == 0


def test_estimate_cost_secret_fee(config):
    # Cheap at 2000 tokens is $0.0015; 2.25
    # secret-months at $0.40 per month adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        secret_months=2.25) == 0.9015
    assert router.secret_cost(config, 2.25) == 0.9
    assert router.secret_cost(config, 0) == 0.0
    assert router.secret_cost(config, None) == 0.0
    config["secret_price_per_month_usd"] = 0.8
    assert router.estimate_cost(
        "cheap", 2000, config,
        secret_months=2.25) == 1.8015
    for free in (None, 0):
        config["secret_price_per_month_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            secret_months=2.25) == 0.0015
    del config["secret_price_per_month_usd"]
    assert router.secret_cost(config, 2.25) == 0.9


def test_secret_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        secret_months=2.25) == 0.90075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        secret_months=2.25) == 0.903
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        secret_months=2.25) == 0.90165
    # Stored secrets stack with EKS cluster
    # hours: 9 at $0.10 adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        eks_cluster_hours=9,
        secret_months=2.25) == 1.8015


def test_route_secret_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "fix the typo in the README", 2000, config,
        str(log), secret_months=2.25)
    assert record["secret_months"] == 2.25
    assert record["secret_cost_usd"] == 0.9
    assert record["estimated_cost_usd"] == 0.9015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "secret_months" not in plain


def test_secret_fee_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "call the model API", 0, config,
        str(log), secret_months=2.25)
    assert record["estimated_cost_usd"] == 0.9
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.8
    with pytest.raises(ValueError, match="monthly budget"):
        router.route(
            "call the model API", 0, config,
            str(log), secret_months=2.25)


def test_secret_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "2.25", True):
        with pytest.raises(
                ValueError, match="secret_months"):
            router.route(
                "fix the typo", 2000, config, str(log),
                secret_months=bad)
        with pytest.raises(
                ValueError, match="secret_months"):
            router.route_batch(
                ["fix the typo"], 2000, config,
                str(log), secret_months=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.4", True):
        config["secret_price_per_month_usd"] = bad_price
        with pytest.raises(
                ValueError, match="secret_price"):
            router.validate_config(config)


def test_cli_secret_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--secret-months", "2.25",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "Stored secrets: 2.25 secret-months " \
        "($0.9000 in stored secret fees)" in out.stdout
    assert "estimated cost: $0.9015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("call the model API\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--secret-months", "2.25",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "Stored secrets: 4.5 secret-months " \
        "($1.8000 in stored secret fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["secret_months"] == 4.5
    assert summary["secret_cost_usd"] == 1.8
    assert router.summarise([])["secret_months"] == 0


def test_estimate_cost_kms_key_fee(config):
    # Cheap at 2000 tokens is $0.0015; 0.9
    # key-months at $1.00 per month adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        kms_key_months=0.9) == 0.9015
    assert router.kms_key_cost(config, 0.9) == 0.9
    assert router.kms_key_cost(config, 0) == 0.0
    assert router.kms_key_cost(config, None) == 0.0
    config["kms_key_price_per_month_usd"] = 2.0
    assert router.estimate_cost(
        "cheap", 2000, config,
        kms_key_months=0.9) == 1.8015
    for free in (None, 0):
        config["kms_key_price_per_month_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            kms_key_months=0.9) == 0.0015
    del config["kms_key_price_per_month_usd"]
    assert router.kms_key_cost(config, 0.9) == 0.9


def test_kms_key_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        kms_key_months=0.9) == 0.90075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        kms_key_months=0.9) == 0.903
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        kms_key_months=0.9) == 0.90165
    # KMS keys stack with stored secrets:
    # 2.25 secret-months at $0.40 adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        secret_months=2.25,
        kms_key_months=0.9) == 1.8015


def test_route_kms_key_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "fix the typo in the README", 2000, config,
        str(log), kms_key_months=0.9)
    assert record["kms_key_months"] == 0.9
    assert record["kms_key_cost_usd"] == 0.9
    assert record["estimated_cost_usd"] == 0.9015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "kms_key_months" not in plain


def test_kms_key_fee_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "call the model API", 0, config,
        str(log), kms_key_months=0.9)
    assert record["estimated_cost_usd"] == 0.9
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.8
    with pytest.raises(ValueError, match="monthly budget"):
        router.route(
            "call the model API", 0, config,
            str(log), kms_key_months=0.9)


def test_kms_key_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "0.9", True):
        with pytest.raises(
                ValueError, match="kms_key_months"):
            router.route(
                "fix the typo", 2000, config, str(log),
                kms_key_months=bad)
        with pytest.raises(
                ValueError, match="kms_key_months"):
            router.route_batch(
                ["fix the typo"], 2000, config,
                str(log), kms_key_months=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "1.0", True):
        config["kms_key_price_per_month_usd"] = bad_price
        with pytest.raises(
                ValueError, match="kms_key_price"):
            router.validate_config(config)


def test_cli_kms_key_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--kms-key-months", "0.9",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "KMS keys: 0.9 key-months " \
        "($0.9000 in KMS key fees)" in out.stdout
    assert "estimated cost: $0.9015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("call the model API\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--kms-key-months", "0.9",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "KMS keys: 1.8 key-months " \
        "($1.8000 in KMS key fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["kms_key_months"] == 1.8
    assert summary["kms_key_cost_usd"] == 1.8
    assert router.summarise([])["kms_key_months"] == 0


def test_estimate_cost_hosted_zone_fee(config):
    # Cheap at 2000 tokens is $0.0015; 2
    # zone-months at $0.50 per month adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        hosted_zone_months=2) == 1.0015
    assert router.hosted_zone_cost(config, 2) == 1.0
    assert router.hosted_zone_cost(config, 0) == 0.0
    assert router.hosted_zone_cost(config, None) == 0.0
    config["hosted_zone_price_per_month_usd"] = 0.10
    assert router.estimate_cost(
        "cheap", 2000, config,
        hosted_zone_months=2) == 0.2015
    for free in (None, 0):
        config["hosted_zone_price_per_month_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            hosted_zone_months=2) == 0.0015
    del config["hosted_zone_price_per_month_usd"]
    assert router.hosted_zone_cost(config, 2) == 1.0


def test_hosted_zone_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        hosted_zone_months=2) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        hosted_zone_months=2) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        hosted_zone_months=2) == 1.00165
    # Hosted zones stack with KMS keys:
    # 0.9 key-months at $1.00 adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        kms_key_months=0.9,
        hosted_zone_months=2) == 1.9015


def test_route_hosted_zone_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "fix the typo in the README", 2000, config,
        str(log), hosted_zone_months=2)
    assert record["hosted_zone_months"] == 2
    assert record["hosted_zone_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "hosted_zone_months" not in plain


def test_hosted_zone_fee_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "call the model API", 0, config,
        str(log), hosted_zone_months=2)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.8
    with pytest.raises(ValueError, match="monthly budget"):
        router.route(
            "call the model API", 0, config,
            str(log), hosted_zone_months=2)


def test_hosted_zone_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, 1.5, "2", True):
        with pytest.raises(
                ValueError, match="hosted_zone_months"):
            router.route(
                "fix the typo", 2000, config, str(log),
                hosted_zone_months=bad)
        with pytest.raises(
                ValueError, match="hosted_zone_months"):
            router.route_batch(
                ["fix the typo"], 2000, config,
                str(log), hosted_zone_months=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.5", True):
        config["hosted_zone_price_per_month_usd"] = bad_price
        with pytest.raises(
                ValueError, match="hosted_zone_price"):
            router.validate_config(config)


def test_cli_hosted_zone_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--hosted-zone-months", "2",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "DNS hosted zones: 2 zone-months " \
        "($1.0000 in hosted zone fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("call the model API\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--hosted-zone-months", "2",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "DNS hosted zones: 4 zone-months " \
        "($2.0000 in hosted zone fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["hosted_zone_months"] == 4
    assert summary["hosted_zone_cost_usd"] == 2.0
    assert router.summarise([])["hosted_zone_months"] == 0


def test_estimate_cost_volume_fee(config):
    # Cheap at 2000 tokens is $0.0015; 12.5
    # GB-months at $0.08 per GB-month adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        volume_gb_months=12.5) == 1.0015
    assert router.volume_cost(config, 12.5) == 1.0
    assert router.volume_cost(config, 0) == 0.0
    assert router.volume_cost(config, None) == 0.0
    config["volume_price_per_gb_month_usd"] = 0.10
    assert router.estimate_cost(
        "cheap", 2000, config,
        volume_gb_months=12.5) == 1.2515
    for free in (None, 0):
        config["volume_price_per_gb_month_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            volume_gb_months=12.5) == 0.0015
    del config["volume_price_per_gb_month_usd"]
    assert router.volume_cost(config, 12.5) == 1.0


def test_volume_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        volume_gb_months=12.5) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        volume_gb_months=12.5) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        volume_gb_months=12.5) == 1.00165
    # Block volumes stack with hosted zones:
    # 2 zone-months at $0.50 adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        hosted_zone_months=2,
        volume_gb_months=12.5) == 2.0015


def test_route_volume_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "fix the typo in the README", 2000, config,
        str(log), volume_gb_months=12.5)
    assert record["volume_gb_months"] == 12.5
    assert record["volume_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "volume_gb_months" not in plain


def test_volume_fee_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "call the model API", 0, config,
        str(log), volume_gb_months=12.5)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.8
    with pytest.raises(ValueError, match="monthly budget"):
        router.route(
            "call the model API", 0, config,
            str(log), volume_gb_months=12.5)


def test_volume_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "12.5", True):
        with pytest.raises(
                ValueError, match="volume_gb_months"):
            router.route(
                "fix the typo", 2000, config, str(log),
                volume_gb_months=bad)
        with pytest.raises(
                ValueError, match="volume_gb_months"):
            router.route_batch(
                ["fix the typo"], 2000, config,
                str(log), volume_gb_months=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.08", True):
        config["volume_price_per_gb_month_usd"] = bad_price
        with pytest.raises(
                ValueError, match="volume_price"):
            router.validate_config(config)


def test_cli_volume_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--volume-gb-months", "12.5",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "Block volumes: 12.5 GB-months " \
        "($1.0000 in block volume fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("call the model API\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--volume-gb-months", "12.5",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "Block volumes: 25.0 GB-months " \
        "($2.0000 in block volume fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["volume_gb_months"] == 25.0
    assert summary["volume_cost_usd"] == 2.0
    assert router.summarise([])["volume_gb_months"] == 0


def test_estimate_cost_snapshot_fee(config):
    # Cheap at 2000 tokens is $0.0015; 20
    # GB-months at $0.05 per GB-month adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        snapshot_gb_months=20) == 1.0015
    assert router.snapshot_cost(config, 20) == 1.0
    assert router.snapshot_cost(config, 0) == 0.0
    assert router.snapshot_cost(config, None) == 0.0
    config["snapshot_price_per_gb_month_usd"] = 0.0125
    assert router.estimate_cost(
        "cheap", 2000, config,
        snapshot_gb_months=20) == 0.2515
    for free in (None, 0):
        config["snapshot_price_per_gb_month_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            snapshot_gb_months=20) == 0.0015
    del config["snapshot_price_per_gb_month_usd"]
    assert router.snapshot_cost(config, 20) == 1.0


def test_snapshot_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        snapshot_gb_months=20) == 1.00075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        snapshot_gb_months=20) == 1.003
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        snapshot_gb_months=20) == 1.00165
    # Disk snapshots stack with block volumes:
    # 12.5 volume GB-months at $0.08 adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        volume_gb_months=12.5,
        snapshot_gb_months=20) == 2.0015


def test_route_snapshot_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "fix the typo in the README", 2000, config,
        str(log), snapshot_gb_months=20)
    assert record["snapshot_gb_months"] == 20
    assert record["snapshot_cost_usd"] == 1.0
    assert record["estimated_cost_usd"] == 1.0015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "snapshot_gb_months" not in plain


def test_snapshot_fee_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "call the model API", 0, config,
        str(log), snapshot_gb_months=20)
    assert record["estimated_cost_usd"] == 1.0
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.8
    with pytest.raises(ValueError, match="monthly budget"):
        router.route(
            "call the model API", 0, config,
            str(log), snapshot_gb_months=20)


def test_snapshot_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "20", True):
        with pytest.raises(
                ValueError, match="snapshot_gb_months"):
            router.route(
                "fix the typo", 2000, config, str(log),
                snapshot_gb_months=bad)
        with pytest.raises(
                ValueError, match="snapshot_gb_months"):
            router.route_batch(
                ["fix the typo"], 2000, config,
                str(log), snapshot_gb_months=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.05", True):
        config["snapshot_price_per_gb_month_usd"] = bad_price
        with pytest.raises(
                ValueError, match="snapshot_price"):
            router.validate_config(config)


def test_cli_snapshot_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--snapshot-gb-months", "20",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "Disk snapshots: 20.0 GB-months " \
        "($1.0000 in disk snapshot fees)" in out.stdout
    assert "estimated cost: $1.0015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("call the model API\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--snapshot-gb-months", "20",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "Disk snapshots: 40.0 GB-months " \
        "($2.0000 in disk snapshot fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["snapshot_gb_months"] == 40.0
    assert summary["snapshot_cost_usd"] == 2.0
    assert router.summarise([])["snapshot_gb_months"] == 0


def test_estimate_cost_file_storage_fee(config):
    # Cheap at 2000 tokens is $0.0015; 3
    # GB-months at $0.30 per GB-month adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        file_storage_gb_months=3) == 0.9015
    assert router.file_storage_cost(config, 3) == 0.9
    assert router.file_storage_cost(config, 0) == 0.0
    assert router.file_storage_cost(config, None) == 0.0
    config["file_storage_price_per_gb_month_usd"] = 0.16
    assert router.estimate_cost(
        "cheap", 2000, config,
        file_storage_gb_months=3) == 0.4815
    for free in (None, 0):
        config["file_storage_price_per_gb_month_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            file_storage_gb_months=3) == 0.0015
    del config["file_storage_price_per_gb_month_usd"]
    assert router.file_storage_cost(config, 3) == 0.9


def test_file_storage_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        file_storage_gb_months=3) == 0.90075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        file_storage_gb_months=3) == 0.903
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        file_storage_gb_months=3) == 0.90165
    # Shared file storage stacks with disk snapshots:
    # 20 snapshot GB-months at $0.05 adds $1.00.
    assert router.estimate_cost(
        "cheap", 2000, config,
        snapshot_gb_months=20,
        file_storage_gb_months=3) == 1.9015


def test_route_file_storage_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "fix the typo in the README", 2000, config,
        str(log), file_storage_gb_months=3)
    assert record["file_storage_gb_months"] == 3
    assert record["file_storage_cost_usd"] == 0.9
    assert record["estimated_cost_usd"] == 0.9015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "file_storage_gb_months" not in plain


def test_file_storage_fee_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "call the model API", 0, config,
        str(log), file_storage_gb_months=3)
    assert record["estimated_cost_usd"] == 0.9
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.8
    with pytest.raises(ValueError, match="monthly budget"):
        router.route(
            "call the model API", 0, config,
            str(log), file_storage_gb_months=3)


def test_file_storage_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "3", True):
        with pytest.raises(
                ValueError, match="file_storage_gb_months"):
            router.route(
                "fix the typo", 2000, config, str(log),
                file_storage_gb_months=bad)
        with pytest.raises(
                ValueError, match="file_storage_gb_months"):
            router.route_batch(
                ["fix the typo"], 2000, config,
                str(log), file_storage_gb_months=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.30", True):
        config["file_storage_price_per_gb_month_usd"] = bad_price
        with pytest.raises(
                ValueError, match="file_storage_price"):
            router.validate_config(config)


def test_cli_file_storage_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--file-storage-gb-months", "3",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "Shared file storage: 3.0 GB-months " \
        "($0.9000 in shared file storage fees)" in out.stdout
    assert "estimated cost: $0.9015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("call the model API\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--file-storage-gb-months", "3",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "Shared file storage: 6.0 GB-months " \
        "($1.8000 in shared file storage fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["file_storage_gb_months"] == 6.0
    assert summary["file_storage_cost_usd"] == 1.8
    assert router.summarise([])["file_storage_gb_months"] == 0


def test_estimate_cost_registry_storage_fee(config):
    # Cheap at 2000 tokens is $0.0015; 9
    # GB-months at $0.10 per GB-month adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        registry_storage_gb_months=9) == 0.9015
    assert router.registry_storage_cost(config, 9) == 0.9
    assert router.registry_storage_cost(config, 0) == 0.0
    assert router.registry_storage_cost(config, None) == 0.0
    config["registry_storage_price_per_gb_month_usd"] = 0.04
    assert router.estimate_cost(
        "cheap", 2000, config,
        registry_storage_gb_months=9) == 0.3615
    for free in (None, 0):
        config["registry_storage_price_per_gb_month_usd"] = free
        assert router.estimate_cost(
            "cheap", 2000, config,
            registry_storage_gb_months=9) == 0.0015
    del config["registry_storage_price_per_gb_month_usd"]
    assert router.registry_storage_cost(config, 9) == 0.9


def test_registry_storage_fee_flat_across_lanes(config):
    assert router.estimate_cost(
        "cheap", 2000, config, batch_api=True,
        registry_storage_gb_months=9) == 0.90075
    assert router.estimate_cost(
        "cheap", 2000, config, service_tier="priority",
        registry_storage_gb_months=9) == 0.903
    assert router.estimate_cost(
        "cheap", 2000, config, data_residency=True,
        registry_storage_gb_months=9) == 0.90165
    # Registry storage stacks with shared file storage:
    # 3 file storage GB-months at $0.30 adds $0.90.
    assert router.estimate_cost(
        "cheap", 2000, config,
        file_storage_gb_months=3,
        registry_storage_gb_months=9) == 1.8015


def test_route_registry_storage_logs_and_baseline(
        tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "fix the typo in the README", 2000, config,
        str(log), registry_storage_gb_months=9)
    assert record["registry_storage_gb_months"] == 9
    assert record["registry_storage_cost_usd"] == 0.9
    assert record["estimated_cost_usd"] == 0.9015
    assert record["saved_vs_strong_usd"] == 0.0165
    plain = router.route("fix the typo in the README", 2000, config,
                         str(log))
    assert "registry_storage_gb_months" not in plain


def test_registry_storage_fee_unknown_tokens(tmp_path, config):
    log = tmp_path / "log.jsonl"
    record = router.route(
        "call the model API", 0, config,
        str(log), registry_storage_gb_months=9)
    assert record["estimated_cost_usd"] == 0.9
    assert record["saved_vs_strong_usd"] == 0.0
    config["monthly_budget_usd"] = 0.8
    with pytest.raises(ValueError, match="monthly budget"):
        router.route(
            "call the model API", 0, config,
            str(log), registry_storage_gb_months=9)


def test_registry_storage_validation(tmp_path, config):
    log = tmp_path / "log.jsonl"
    for bad in (-1, "9", True):
        with pytest.raises(
                ValueError, match="registry_storage_gb_months"):
            router.route(
                "fix the typo", 2000, config, str(log),
                registry_storage_gb_months=bad)
        with pytest.raises(
                ValueError, match="registry_storage_gb_months"):
            router.route_batch(
                ["fix the typo"], 2000, config,
                str(log), registry_storage_gb_months=bad)
    assert router.read_log(str(log)) == []
    for bad_price in (-1, "0.10", True):
        config["registry_storage_price_per_gb_month_usd"] = bad_price
        with pytest.raises(
                ValueError, match="registry_storage_price"):
            router.validate_config(config)


def test_cli_registry_storage_batch_and_stats(tmp_path):
    log = tmp_path / "log.jsonl"
    out = _cli(tmp_path, "route", "--task",
               "fix the typo in the README", "--tokens", "2000",
               "--registry-storage-gb-months", "9",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    assert "Container registry storage: 9.0 GB-months " \
        "($0.9000 in container registry storage fees)" in out.stdout
    assert "estimated cost: $0.9015" in out.stdout
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("call the model API\n", encoding="utf-8")
    out = _cli(tmp_path, "route-batch", "--file", str(tasks),
               "--tokens", "2000",
               "--registry-storage-gb-months", "9",
               "--log", str(log))
    assert out.returncode == 0, out.stderr
    out = _cli(tmp_path, "stats", "--log", str(log))
    assert "Container registry storage: 18.0 GB-months " \
        "($1.8000 in container registry storage fees)" in out.stdout
    summary = router.summarise(router.read_log(str(log)))
    assert summary["registry_storage_gb_months"] == 18.0
    assert summary["registry_storage_cost_usd"] == 1.8
    assert router.summarise([])["registry_storage_gb_months"] == 0
