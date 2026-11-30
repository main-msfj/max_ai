"""What every test starts from."""

import pytest

from max_ai.config import setting


@pytest.fixture(autouse=True)
def no_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test asks a real judge: the developer's own .env may name one."""
    monkeypatch.setattr(setting, "harness_judge_model", "")
