"""What every test starts from."""

import pytest

from max_ai.config import setting


@pytest.fixture(autouse=True)
def no_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test asks a real judge: the developer's own .env may name one."""
    monkeypatch.setattr(setting, "harness_judge_model", "")


@pytest.fixture(autouse=True)
def own_home(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """No test writes in the developer's own folder: the CLI keeps its files in one of the test."""
    monkeypatch.setattr(setting, "max_ai_home", tmp_path_factory.mktemp("home"))
