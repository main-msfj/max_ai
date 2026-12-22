from __future__ import annotations

import pytest
from pydantic import ValidationError

from max_ai.config import Settings


def test_compaction_settings_defaults():
    settings = Settings(_env_file=None)

    assert settings.compaction_summary_max_share == 0.1
    assert settings.compaction_keep_groups == 2
    assert settings.compaction_live_message_keep_ratio == 0.15


def test_compaction_settings_can_be_overridden_from_env(monkeypatch):
    monkeypatch.setenv("COMPACTION_SUMMARY_MAX_SHARE", "0.05")
    monkeypatch.setenv("COMPACTION_KEEP_GROUPS", "4")
    monkeypatch.setenv("COMPACTION_LIVE_MESSAGE_KEEP_RATIO", "0.22")

    settings = Settings(_env_file=None)

    assert settings.compaction_summary_max_share == 0.05
    assert settings.compaction_keep_groups == 4
    assert settings.compaction_live_message_keep_ratio == 0.22


def test_a_task_runs_at_least_one_second(monkeypatch):
    monkeypatch.setenv("HARNESS_TASK_SECONDS", "0.5")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_background_task_settings(monkeypatch):
    settings = Settings(_env_file=None)
    assert (settings.harness_task_max, settings.harness_task_seconds) == (3, 240)
    assert settings.harness_task_watch_max_seconds == 30
    assert settings.harness_task_output_chars == 100_000

    monkeypatch.setenv("HARNESS_TASK_MAX", "5")
    monkeypatch.setenv("HARNESS_TASK_SECONDS", "120")
    changed = Settings(_env_file=None)
    assert (changed.harness_task_max, changed.harness_task_seconds) == (5, 120)
