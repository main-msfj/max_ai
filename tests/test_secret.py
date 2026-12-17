"""The secrets of MCP servers, remote agents and skills: names only."""

from __future__ import annotations

import pytest

from max_ai.base import A2ASecret, MCPSecret, SkillSecret
from max_ai.errors import MissingSecretError


def test_a_value_comes_only_from_what_is_given_and_never_from_the_environment(monkeypatch):
    monkeypatch.setenv("TOKEN", "from-env")
    secret = MCPSecret(type="bearer", keys=["TOKEN"])
    with pytest.raises(MissingSecretError) as error:
        secret.headers({})
    assert error.value.names == ["TOKEN"]
    assert secret.headers({"TOKEN": "given", "OTHER": "x"}) == {"Authorization": "Bearer given"}
    keyed = A2ASecret(type="api_key", header="x-api-key", keys=["KEY"])
    assert keyed.headers({"KEY": "k"}) == {"x-api-key": "k"}


@pytest.mark.parametrize("kind", [SkillSecret, MCPSecret, A2ASecret])
def test_there_is_nowhere_to_write_a_value(kind):
    with pytest.raises(ValueError) as error:
        kind(type="bearer", keys={"TOKEN": "sk-value"})
    assert "sk-value" not in str(error.value)


def test_an_env_secret_goes_to_a_process_and_never_to_a_remote_agent():
    secret = MCPSecret(type="env", keys=["A", "B"])
    assert secret.values({"A": "1", "B": "2", "C": "3"}) == {"A": "1", "B": "2"}
    with pytest.raises(ValueError, match="process"):
        secret.headers({"A": "1", "B": "2"})
    with pytest.raises(ValueError, match="remote agent"):
        A2ASecret(type="env", keys=["A"])
