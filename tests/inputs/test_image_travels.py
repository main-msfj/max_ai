"""An image from where it enters to what each provider is sent."""

import asyncio
import base64
import io
from types import SimpleNamespace

import pytest
from PIL import Image

from max_ai.agents import Agent
from max_ai.capabilities.clients.anthropic import AnthropicClient
from max_ai.capabilities.clients.openai import OpenAIChatCompletionClient, OpenAIResponsesClient
from max_ai.capabilities.compaction.summary import SummaryCompaction
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.core.inputs.image import ImagePart
from max_ai.core.messages import TextPart, ToolMessage, UserMessage
from max_ai.core.model.llm import ModelConfig
from max_ai.core.tokenizer import TokenCounter
from max_ai.core.tool import ToolDispatcher
from max_ai.core.tool.hook import ToolHook
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import ToolCallRecord, ToolFile, ToolResult
from tests.middleware.fakes import FakeClient, say


def picture(size=(60, 40)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, "red").save(out, "PNG")
    return out.getvalue()


# -------- THE USER ---------------------------------------------------------------
async def test_the_run_takes_text_and_an_image_and_the_session_keeps_them():
    agent = Agent("a", "d", "i", FakeClient(say("red")))
    ctx = RunContext(user_id="u")
    await agent.run(["what colour?", ImagePart(data=picture((2400, 100)))], ctx)
    told = ctx.messages[0]
    assert [part.type for part in told.parts()] == ["text", "image", "text"]
    assert Image.open(io.BytesIO(told.parts()[1].data)).size == (1200, 50)
    again = RunContext.model_validate_json(ctx.model_dump_json())
    assert again.messages[0] == told
    await agent.close()


async def test_an_image_said_while_a_turn_runs_waits_in_the_inbox_and_is_saved():
    agent = Agent("a", "d", "i", FakeClient(say("ok")))
    ctx = RunContext(user_id="u")
    await agent.say(ctx, ImagePart(data=picture()))
    ctx = RunContext.model_validate_json(ctx.model_dump_json())
    await agent.run(None, ctx)
    assert ctx.inbox == [] and ctx.messages[0].parts()[0].type == "image"
    await agent.close()


async def test_a_model_without_vision_and_a_damaged_image_fail_and_keep_nothing():
    client = FakeClient(say("ok"))
    agent, ctx = Agent("a", "d", "i", client), RunContext(user_id="u")
    with pytest.raises(ValueError, match="cannot be read"):
        await agent.run(["look", ImagePart(data=b"broken")], ctx)
    client.config.supports_vision = False
    with pytest.raises(ValueError, match="does not read images"):
        await agent.run(["look", ImagePart(data=picture())], ctx)
    assert ctx.inbox == [] and ctx.messages == []
    await agent.close()


async def test_an_image_of_the_user_is_saved_in_the_sandbox_and_the_model_knows_where(tmp_path):
    agent = Agent("a", "d", "i", FakeClient(say("ok")), sandbox=LocalSandbox(root=str(tmp_path)))
    ctx, data = RunContext(user_id="u", session_id="s1"), picture((2400, 100))
    await agent.run(["keep it", ImagePart(data=data)], ctx)
    path = ctx.messages[0].parts()[2].text.removeprefix("[harness] The image above is saved at ")
    assert path.startswith(str(tmp_path / ".agent/workspace/s1/images")) and path.endswith(".png")
    box = LocalSandbox(root=str(tmp_path)).bind("u")
    assert await box.download_file("s1", path) == data
    await agent.close()


async def test_a_sandbox_that_fails_does_not_stop_what_the_user_said(tmp_path, monkeypatch):
    async def broken(*_: object, **__: object) -> str:
        raise RuntimeError("no disk")

    monkeypatch.setattr(LocalSandbox, "upload_file", broken)
    agent = Agent("a", "d", "i", FakeClient(say("ok")), sandbox=LocalSandbox(root=str(tmp_path)))
    ctx = RunContext(user_id="u", session_id="s1")
    await agent.run(ImagePart(data=picture()), ctx)
    assert "not saved as a file" in ctx.messages[0].parts()[1].text
    await agent.close()


# -------- A TOOL -----------------------------------------------------------------
async def kept(*files: ToolFile, success: bool = True) -> tuple[ToolCallRecord, ToolResult]:
    record = ToolCallRecord(id="c1", tool_name="chart")
    result = ToolResult(
        success=success, result="Done." if success else None, error=None if success else "Broke.",
        tool_call_id="c1", files=list(files),
    )
    tool_ctx = SimpleNamespace(sandbox=None, session_id="s")
    return record, await ToolHook().keep_files(record, tool_ctx, result)


async def test_the_image_of_a_tool_goes_in_its_message_and_not_in_the_record():
    record, result = await kept(ToolFile(data=picture(), mime_type="image/png"))
    message = ToolDispatcher.tool_message(record, result)
    assert [part.type for part in message.parts()] == ["text", "image"]
    assert "not saved in a file" in message.text()
    assert "images" not in result.model_dump_json()


async def test_a_damaged_image_another_file_and_a_failed_call_stay_as_text():
    _, damaged = await kept(ToolFile(data=b"broken", mime_type="image/png"))
    _, pdf = await kept(ToolFile(data=b"%PDF", mime_type="application/pdf"))
    record, failed = await kept(ToolFile(data=picture(), mime_type="image/png"), success=False)
    assert damaged.images == pdf.images == failed.images == []
    assert isinstance(ToolDispatcher.tool_message(record, failed).content, str)


async def test_only_the_first_images_of_one_result_are_shown():
    _, result = await kept(*[ToolFile(data=picture(), mime_type="image/png")] * 7)
    assert len(result.images) == ToolHook.max_images and "7 file(s)" in result.result


# -------- WHAT EACH PROVIDER IS SENT -----------------------------------------------
def told(client_type, vision: bool):
    client = client_type("m", api_key="none", config=ModelConfig(supports_vision=vision))
    answer = ToolMessage(
        source="chart", tool_call_id="c1", tool_name="chart", success=True,
        content=[TextPart(text="Saved at /x.png"), ImagePart(data=b"png")],
    )
    return client.build_api_messages([answer])[0]


async def test_each_client_sends_the_image_of_a_tool_in_its_own_format():
    data = base64.b64encode(b"png").decode()
    url = f"data:image/png;base64,{data}"
    assert told(OpenAIResponsesClient, True)["output"] == [
        {"type": "input_text", "text": "Saved at /x.png"}, {"type": "input_image", "image_url": url},
    ]
    assert told(AnthropicClient, True)["content"][0]["content"][1] == {
        "type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data},
    }


async def test_a_model_without_vision_gets_only_the_text_of_the_tool():
    assert told(OpenAIChatCompletionClient, False)["content"] == "Saved at /x.png"
    assert told(OpenAIResponsesClient, False)["output"] == "Saved at /x.png"
    assert told(AnthropicClient, False)["content"][0]["content"] == "Saved at /x.png"


async def test_in_chat_completions_the_images_go_after_all_the_answers_of_the_round():
    def answer(call: str) -> ToolMessage:
        parts = [TextPart(text="Done."), ImagePart(data=b"png")]
        return ToolMessage(source=call, tool_call_id=call, tool_name=call, success=True, content=parts)

    client = OpenAIChatCompletionClient("m", api_key="none")
    round_of_two = [answer("map"), answer("chart")]
    sent = client.build_api_messages([*round_of_two, UserMessage(source="u", content="and?")])
    assert [message["role"] for message in sent] == ["tool", "tool", "user", "user"]
    assert sent[0]["content"] == "Done."  # a tool answers only with text
    assert [part["type"] for part in sent[2]["content"]] == ["text", "image_url"] * 2
    assert "map" in sent[2]["content"][0]["text"] and "chart" in sent[2]["content"][2]["text"]
    # The round may be the last thing said: that is what the next call sends.
    assert [m["role"] for m in client.build_api_messages(round_of_two)] == ["tool", "tool", "user"]


# -------- TOKENS AND COMPACTION ------------------------------------------------------
async def test_an_image_counts_the_same_in_a_user_and_in_a_tool_message():
    small, large = ImagePart(data=b"x"), ImagePart(data=b"x" * 300_000)
    for image in (small, large):
        user = UserMessage(source="u", content=[TextPart(text="hi"), image])
        tool = ToolMessage(source="t", tool_call_id="c", tool_name="t", success=True, content=[TextPart(text="hi"), image])
        for message in (user, tool):
            assert 1500 < TokenCounter().count_message(message) < 1700


async def test_the_summary_is_told_where_an_image_was():
    message = UserMessage(source="u", content=[TextPart(text="look"), ImagePart(data=b"x")])
    assert SummaryCompaction().transcript([message]) == "user: look\n[image]"


async def test_closing_waits_for_an_image_being_saved_and_then_takes_no_more(tmp_path, monkeypatch):
    going, go = asyncio.Event(), asyncio.Event()
    prepare = LocalSandbox.prepare

    async def slow(self: LocalSandbox) -> None:
        going.set()
        await go.wait()
        await prepare(self)

    monkeypatch.setattr(LocalSandbox, "prepare", slow)
    agent = Agent("a", "d", "i", FakeClient(say("ok")), sandbox=LocalSandbox(root=str(tmp_path)))
    ctx = RunContext(user_id="u", session_id="s1")
    saying = asyncio.create_task(agent.say(ctx, ImagePart(data=picture())))
    await going.wait()
    closing = asyncio.create_task(agent.close())
    await asyncio.sleep(0.05)
    assert not closing.done()
    go.set()
    await asyncio.gather(saying, closing)
    assert agent._boxes == {}
    with pytest.raises(RuntimeError):
        await agent.say(ctx, "more")
