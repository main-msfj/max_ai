"""The one secret MCP servers and remote agents share."""

from __future__ import annotations

import pytest

from max_ai.base import Secret
from max_ai.capabilities.a2a import A2AAgentConfig
from max_ai.errors import MissingSecretError, SecretError


def test_a_value_is_looked_up_when_it_is_used_given_first_then_passed_then_the_environment(monkeypatch):
    secret = Secret(type="bearer", keys=["TOKEN"])
    # 1. Nowhere: the error names it.
    monkeypatch.delenv("TOKEN", raising=False)
    with pytest.raises(MissingSecretError) as error:
        secret.values()
    assert error.value.names == ["TOKEN"]
    # 2. The environment, read now and not when the secret was made.
    monkeypatch.setenv("TOKEN", "from-env")
    assert secret.headers() == {"Authorization": "Bearer from-env"}
    # 3. Passed in code wins over the environment; given for the call wins over both.
    passed = Secret(type="bearer", keys={"TOKEN": "from-code"})
    assert passed.values() == {"TOKEN": "from-code"}
    assert passed.values({"TOKEN": "from-call"}) == {"TOKEN": "from-call"}


def test_a_value_passed_in_code_is_never_stored_or_shown():
    secret = Secret(type="api_key", header="x-api-key", keys={"KEY": "sk-value"})
    assert secret.headers() == {"x-api-key": "sk-value"}
    assert secret.model_dump() == {"type": "api_key", "keys": ["KEY"], "header": "x-api-key"}
    assert "sk-value" not in secret.model_dump_json() and "sk-value" not in repr(secret)
    # One already made keeps its value when a config takes it.
    config = A2AAgentConfig(agent_id="billing", url="https://billing.example.com", secret=secret)
    assert config.headers == {"x-api-key": "sk-value"} and "sk-value" not in config.model_dump_json()


def test_an_env_secret_goes_to_a_process_and_never_in_a_header():
    secret = Secret(type="env", keys={"A": "1", "B": "2"})
    assert secret.values() == {"A": "1", "B": "2"}
    with pytest.raises(SecretError):
        secret.headers()
    with pytest.raises(ValueError):
        A2AAgentConfig(agent_id="billing", url="https://billing.example.com", secret=secret)
