"""Each message is tokenized once per counter, and thinking is never counted."""

from __future__ import annotations

import gc
import subprocess
import sys

import pytest

from max_ai.core import tokenizer as module
from max_ai.core.messages import AssistantMessage, ToolCall, UserMessage
from max_ai.core.tokenizer import TokenCounter


class CountingEncoding:
    """Stands in for tiktoken: one token per word, and counts its calls."""

    def __init__(self):
        self.calls = 0

    def encode_ordinary(self, text):
        self.calls += 1
        return text.split()


@pytest.fixture
def encoding(monkeypatch):
    fake = CountingEncoding()
    monkeypatch.setattr(module, "_encoding", lambda name: fake)
    return fake


def test_a_message_is_tokenized_once(encoding):
    counter = TokenCounter()
    message = UserMessage(source="u", content="uno dos tres")
    first = counter.count_message(message)
    assert first == 3 + counter.message_overhead_tokens
    for _ in range(5):
        assert counter.count_message(message) == first
        assert counter.count_messages([message, message]) == 2 * first
    assert encoding.calls == 1


def test_the_cache_forgets_collected_messages(encoding):
    counter = TokenCounter()
    counter.count_message(UserMessage(source="u", content="temporal"))
    gc.collect()
    assert counter._counts == {}


def test_thinking_is_not_counted(encoding):
    counter = TokenCounter()
    call = ToolCall(id="c1", tool_name="search", parameters={"q": "x"})
    plain = AssistantMessage(source="a", content="ok", tool_calls=[call])
    thinking = AssistantMessage(source="a", content="ok", tool_calls=[call],
                                thinking="a very long private chain of thought " * 50)
    assert counter.count_message(thinking) == counter.count_message(plain)
    assert (counter.count_message(thinking.model_copy(update={"tool_calls": []}))
            == counter.count_message(plain.model_copy(update={"tool_calls": []})))


def test_a_text_that_names_a_special_token_is_counted_as_text():
    counter = TokenCounter()
    for text in ("what is <|endoftext|>?", "<|endofprompt|>"):
        assert counter.count_text(text) > 1
        assert counter.decode(counter.encode(text)) == text


def test_importing_and_building_an_agent_reads_no_tokenizer():
    # In a process of its own: this one has it loaded. Any use of it would fail here.
    code = """
import tiktoken
def none(name): raise RuntimeError("the tokenizer was read")
tiktoken.get_encoding = none
from max_ai import Agent, OpenAIChatCompletionClient
Agent("a", "Helps.", "Be brief.", OpenAIChatCompletionClient("m", api_key="k"))
"""
    ran = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert ran.returncode == 0, ran.stderr[-500:]
