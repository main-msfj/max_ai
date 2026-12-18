"""The knowledge: texts the application adds and the model searches with one tool."""

from __future__ import annotations

import json

import pytest
from pydantic import BaseModel

from max_ai.agents import Agent
from max_ai.base.embedding import CoreEmbedding
from max_ai.base.knowledge import CoreKnowledge
from max_ai.capabilities.knowledge import LocalKnowledge
from max_ai.capabilities.tools.knowledge import SearchKnowledgeTool
from max_ai.core.messages import AssistantMessage, ToolCall
from max_ai.core.ranking import Ranking
from max_ai.errors.knowledge import KnowledgeError
from max_ai.types.run_context import RunContext
from tests.middleware.fakes import FakeClient, say


class NoConfig(BaseModel):
    pass


class Meaning(CoreEmbedding):
    """One dimension per idea, whatever the language: enough to rank without a model."""

    component_schema = NoConfig
    IDEAS = {"holiday": ("vacation", "urlaub", "holiday"), "invoice": ("invoice", "rechnung", "bill")}

    def __init__(self, model: str = "meaning") -> None:
        self.model = model

    @property
    def model_id(self) -> str:
        return self.model

    def _to_config(self) -> NoConfig:
        return NoConfig()

    @classmethod
    def _from_config(cls, config: NoConfig) -> Meaning:
        return cls()

    async def _embed(self, texts):
        return [[float(any(word in text.lower() for word in words)) for words in self.IDEAS.values()] for text in texts]


def knowledge(tmp_path, name="hr", **how) -> LocalKnowledge:
    how.setdefault("embedding", Meaning())
    return LocalKnowledge(name, "Vacation and invoice rules.", tmp_path / "kb.sqlite3", **how)


async def test_words_and_meaning_together_find_what_words_alone_miss(tmp_path):
    kb = knowledge(tmp_path)
    await kb.add("Urlaub wird im HR-Portal beantragt.", {"file": "urlaub.md"})
    await kb.add("Die Rechnung ist in 30 Tagen zu bezahlen.", {"file": "billing.md"})
    # No word in common with the German text: only the meaning finds it.
    found = await kb.search("How do I ask for vacation?")
    assert [block.metadata["file"] for block in found] == ["urlaub.md"]
    # What is neither close in meaning nor shares a word is not given.
    assert await kb.search("the weather tomorrow") == []


async def test_a_shared_word_alone_does_not_bring_a_block(tmp_path):
    kb = knowledge(tmp_path)
    await kb.add("The office wifi password changes every month.", {"file": "wifi.md"})
    await kb.add("The vacation is asked in the portal.", {"file": "vacation.md"})
    # "the" is in both texts, but the question means neither of them.
    assert await kb.search("the weather tomorrow") == []
    # Among the blocks the meaning kept, the words still count.
    assert [block.metadata["file"] for block in await kb.search("the vacation")] == ["vacation.md"]


async def test_bm25_compares_words_only_and_says_so(tmp_path):
    with pytest.warns(UserWarning, match="whole words"):
        kb = knowledge(tmp_path, search_type="bm25", embedding=None)
    await kb.add("Urlaub wird im HR-Portal beantragt.")
    await kb.add("The invoice is paid in 30 days. The invoice has a number.")
    await kb.add("An invoice may be late.")
    assert await kb.search("vacation") == []
    assert len(await kb.search("invoice")) == 2
    assert kb.embedding is None and (await kb._stored())[0].vector is None


async def test_the_same_text_twice_is_one_block_and_a_block_can_be_taken_out(tmp_path):
    kb = knowledge(tmp_path)
    first = await kb.add("Vacation is asked in the portal.")
    assert await kb.add("  Vacation is asked in the portal.  ") == first and len(await kb._stored()) == 1
    assert await kb.add("Vacation: 25 days.", id="days") == "days"
    assert await kb.delete("days") and not await kb.delete("days")
    with pytest.raises(KnowledgeError, match="not empty"):
        await kb.add("   ")


async def test_a_closed_source_opens_again_at_the_next_call(tmp_path):
    kb = knowledge(tmp_path)
    await kb.add("The vacation is asked in the portal.", {"file": "vacation.md"})
    await kb.disconnect()
    assert [block.metadata["file"] for block in await kb.search("vacation")] == ["vacation.md"]
    await kb.disconnect()


async def test_two_sources_in_one_file_do_not_mix(tmp_path):
    hr, it = knowledge(tmp_path), knowledge(tmp_path, name="it")
    await hr.add("Vacation is asked in the portal.")
    await it.add("Vacation mode turns the laptop off.")
    assert [block.content for block in await hr.search("vacation")] == ["Vacation is asked in the portal."]


async def test_a_long_block_is_cut_at_its_tokens_and_says_so(tmp_path):
    kb = knowledge(tmp_path, max_tokens=20)
    await kb.add("vacation " * 200)
    (block,) = await kb.search("vacation")
    start = block.content.removesuffix(f"\n{CoreKnowledge.CUT}")
    assert block.cut and start != block.content and kb.tokenizer.count_text(start) <= 20
    # In the file it stays whole.
    (stored,) = await kb._stored()
    assert not stored.cut and stored.tokens > 20


async def test_another_embedding_model_is_never_mixed_until_reembed(tmp_path):
    await knowledge(tmp_path).add("Vacation is asked in the portal.")
    other = knowledge(tmp_path, embedding=Meaning("meaning-2"))
    with pytest.raises(KnowledgeError, match="reembed"):
        await other.search("vacation")
    assert await other.reembed() == 1 and await other.reembed() == 0
    assert len(await other.search("vacation")) == 1


def test_a_source_built_wrong_says_how_to_fix_it(tmp_path):
    for how, said in (
        ({"name": "hr policies"}, "letters, digits"), ({"top_k": 0}, "top_k"),
        ({"search_type": "vector"}, "hybrid"), ({"min_score": 2}, "min_score"), ({"max_tokens": 0}, "max_tokens"),
    ):
        with pytest.raises(KnowledgeError, match=said):
            knowledge(tmp_path, **how)


def test_it_is_stored_without_its_texts_and_built_again(tmp_path, monkeypatch):
    monkeypatch.setenv("MAXAI_ALLOWED_PROVIDERS", f"{Meaning.__module__}.")
    kb = knowledge(tmp_path, top_k=3, min_score=0.5)
    again = CoreKnowledge.deserialize(kb.serialize())
    assert isinstance(again, LocalKnowledge) and (again.name, again.top_k, again.min_score) == ("hr", 3, 0.5)
    assert again.path == kb.path and isinstance(again.embedding, Meaning)


def test_fusion_puts_first_what_is_high_in_both_orders():
    assert Ranking.fuse(["a", "b", "c"], ["b", "a"]) == ["a", "b", "c"]
    assert Ranking.fuse(["a", "b"], ["b", "c"]) == ["b", "a", "c"]
    assert Ranking.bm25(["tax"], {"x": ["no", "match"]}) == {}


# -------- THE TOOL AND THE AGENT ------------------------------------------------------------

def asks(source: str, query: str) -> AssistantMessage:
    return AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id="c1", tool_name="search_knowledge", parameters={"knowledge": source, "query": query}),
    ])


async def run(one: Agent, said: str = "go") -> tuple[RunContext, list[dict]]:
    """One turn; the conversation and what the model was sent first."""
    sent: list[list[dict]] = []
    complete = one.client.complete

    async def watched(messages, tools, output_format):
        sent.append(messages)
        return await complete(messages, tools, output_format)

    one.client.complete = watched  # type: ignore[method-assign]
    ctx = RunContext(user_id="u", session_id="s")
    await one.run(said, ctx)
    return ctx, sent[0]


def answer(ctx: RunContext) -> str:
    return [message for message in ctx.messages if message.role == "tool"][0].text()


async def test_an_agent_with_knowledge_searches_it_with_one_tool(tmp_path):
    hr, it = knowledge(tmp_path), knowledge(tmp_path, name="it")
    await hr.add("Urlaub wird im HR-Portal beantragt.", {"file": "urlaub.md"})
    one = Agent("a", "d", "i", FakeClient(asks("hr", "vacation"), say("In the HR portal.")), knowledge=[hr, it])
    ctx, sent = await run(one, "How do I ask for vacation?")
    # One tool that names both sources, and the prompt says when to search.
    (tool,) = [tool for tool in one.tools if tool.name == "search_knowledge"]
    assert "- hr: Vacation" in tool.description and "- it: Vacation" in tool.description
    assert tool.parameters["properties"]["knowledge"]["enum"] == ["hr", "it"] and tool.read_only
    assert "<KNOWLEDGE>" in str(sent[0]) and "`search_knowledge`" in str(sent[0])
    # Where it comes from goes before the text.
    assert json.loads(answer(ctx)) == [
        {"metadata": {"file": "urlaub.md"}, "content": "Urlaub wird im HR-Portal beantragt."},
    ]
    assert ctx.messages[-1].text() == "In the HR portal."


async def test_an_agent_without_knowledge_has_no_tool_and_no_prompt_for_it():
    one = Agent("a", "d", "i", FakeClient())
    _, sent = await run(one)
    assert "search_knowledge" not in [tool.name for tool in one.tools] and "<KNOWLEDGE>" not in str(sent[0])


async def test_what_the_model_hears_when_nothing_matches_or_the_search_fails(tmp_path):
    hr = knowledge(tmp_path)
    await hr.add("Vacation is asked in the portal.")
    ctx, _ = await run(Agent("a", "d", "i", FakeClient(asks("hr", "weather")), knowledge=[hr]))
    assert "Nothing in hr matches" in answer(ctx)
    # The embedding changed: the reason stays in the log, the model is not told it.
    hr.embedding = Meaning("meaning-2")
    ctx, _ = await run(Agent("a", "d", "i", FakeClient(asks("hr", "vacation")), knowledge=[hr]))
    assert "could not be searched right now" in answer(ctx) and "reembed" not in answer(ctx)


def test_two_sources_with_one_name_are_refused(tmp_path):
    with pytest.raises(KnowledgeError, match="same name"):
        SearchKnowledgeTool([knowledge(tmp_path), knowledge(tmp_path)])
