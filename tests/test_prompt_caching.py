#!/usr/bin/env python3
"""
Tests for the prompt-caching / cost changes:

- the conversation is sent as one content block per message (not one flat string),
  so the prompt cache can match the earlier blocks when a conversation grows
- client-tool requests run a single turn
- the CLI's nonessential traffic (Haiku session titles) is disabled by default
"""

import asyncio
import os
import tempfile
from unittest.mock import patch

import pytest

from src.claude_cli import (
    DISABLE_NONESSENTIAL_TRAFFIC_ENV,
    TOOL_SEARCH_ENV,
    ClaudeCodeCLI,
    build_prompt_input,
)
from src.message_adapter import EMPTY_CONTENT_FALLBACK, MessageAdapter
from src.models import Message


def _conversation(rounds: int):
    messages = [Message(role="system", content="sys"), Message(role="user", content="go")]
    for i in range(rounds):
        messages.append(
            Message(
                role="assistant",
                content=None,
                tool_calls=[{"id": f"c{i}", "function": {"name": "lookup", "arguments": "{}"}}],
            )
        )
        messages.append(Message(role="tool", tool_call_id=f"c{i}", content=f"result {i}"))
    return messages


class TestMessagesToParts:
    def test_one_part_per_message_system_excluded(self):
        parts, system = MessageAdapter.messages_to_parts(_conversation(2))
        assert system == "sys"
        assert len(parts) == 5  # user + 2 * (assistant call, tool result)
        assert parts[0] == "Human: go"
        assert parts[1].startswith("Assistant:") and "lookup" in parts[1]
        assert parts[2] == "Tool result (id c0): result 0"

    def test_prompt_is_the_joined_parts(self):
        messages = _conversation(3)
        parts, _ = MessageAdapter.messages_to_parts(messages)
        prompt, _ = MessageAdapter.messages_to_prompt(messages)
        assert prompt == "\n\n".join(parts)

    def test_growing_conversation_keeps_earlier_parts_identical(self):
        """What lets the cache hit: request N+1 starts with exactly request N's parts."""
        short, _ = MessageAdapter.messages_to_parts(_conversation(3))
        long, _ = MessageAdapter.messages_to_parts(_conversation(4))
        assert long[: len(short)] == short
        assert len(long) == len(short) + 2

    def test_trailing_assistant_adds_continue_part(self):
        parts, _ = MessageAdapter.messages_to_parts(
            [Message(role="user", content="hi"), Message(role="assistant", content="yo")]
        )
        assert parts[-1] == "Human: Please continue."


class TestFilterParts:
    def test_filters_each_part(self):
        out = MessageAdapter.filter_parts(["Human: a<thinking>x</thinking>", "Assistant: b"])
        assert out == ["Human: a", "Assistant: b"]

    def test_drops_empty_parts_without_injecting_fallback(self):
        out = MessageAdapter.filter_parts(["Human: a", "<thinking>only</thinking>", "  "])
        assert out == ["Human: a"]

    def test_fallback_only_when_everything_is_empty(self):
        assert MessageAdapter.filter_parts(["<thinking>x</thinking>", ""]) == [
            EMPTY_CONTENT_FALLBACK
        ]

    def test_filter_content_behaviour_unchanged(self):
        assert MessageAdapter.filter_content("<thinking>x</thinking>") == EMPTY_CONTENT_FALLBACK
        assert MessageAdapter.filter_content("") == ""
        assert MessageAdapter.filter_content("hello") == "hello"


class TestBuildPromptInput:
    def test_string_passes_through(self):
        assert build_prompt_input("hello") == "hello"

    def test_single_part_becomes_string(self):
        assert build_prompt_input(["only"]) == "only"

    def test_parts_become_one_user_message_with_a_block_each(self):
        stream = build_prompt_input(["a", "b", "c"])

        async def collect():
            return [m async for m in stream]

        (msg,) = asyncio.run(collect())
        assert msg["type"] == "user"
        assert msg["message"]["role"] == "user"
        assert msg["message"]["content"] == [
            {"type": "text", "text": "a"},
            {"type": "text", "text": "b"},
            {"type": "text", "text": "c"},
        ]

    def test_empty_parts_are_skipped(self):
        assert build_prompt_input(["a", "", ""]) == "a"


class TestRunCompletionOptions:
    @pytest.fixture
    def cli(self):
        with tempfile.TemporaryDirectory() as d:
            with patch("src.auth.validate_claude_code_auth", return_value=(True, {})):
                with patch("src.auth.auth_manager") as mock_auth:
                    mock_auth.get_claude_code_env_vars.return_value = {}
                    yield ClaudeCodeCLI(cwd=d)

    def _run(self, cli, prompt, **kwargs):
        captured = {}

        async def mock_query(prompt, options):
            captured["prompt"], captured["options"] = prompt, options
            yield {"type": "assistant"}

        async def go():
            with patch("src.claude_cli.query", mock_query):
                return [m async for m in cli.run_completion(prompt, **kwargs)]

        asyncio.run(go())
        return captured

    def test_nonessential_traffic_disabled_by_default(self, cli):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(DISABLE_NONESSENTIAL_TRAFFIC_ENV, None)
            captured = self._run(cli, "hi")
        assert captured["options"].env[DISABLE_NONESSENTIAL_TRAFFIC_ENV] == "1"

    def test_explicit_environment_setting_wins(self, cli):
        with patch.dict(os.environ, {DISABLE_NONESSENTIAL_TRAFFIC_ENV: "0"}):
            captured = self._run(cli, "hi")
        assert DISABLE_NONESSENTIAL_TRAFFIC_ENV not in captured["options"].env

    def test_tool_search_disabled_for_client_tools(self, cli):
        tools = [{"type": "function", "function": {"name": "lookup"}}]
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(TOOL_SEARCH_ENV, None)
            captured = self._run(cli, "hi", client_tools=tools)
        assert captured["options"].env[TOOL_SEARCH_ENV] == "false"

    def test_tool_search_untouched_without_client_tools(self, cli):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(TOOL_SEARCH_ENV, None)
            captured = self._run(cli, "hi")
        assert TOOL_SEARCH_ENV not in captured["options"].env

    def test_no_builtin_tools_for_client_tools(self, cli):
        # With max_turns=1 any built-in tool call ends the run in error_max_turns.
        tools = [{"type": "function", "function": {"name": "lookup"}}]
        captured = self._run(cli, "hi", client_tools=tools)
        assert captured["options"].tools == []

    def test_builtin_tools_untouched_without_client_tools(self, cli):
        captured = self._run(cli, "hi")
        assert captured["options"].tools is None

    def test_parts_are_streamed_as_blocks(self, cli):
        captured = self._run(cli, ["a", "b"])
        assert not isinstance(captured["prompt"], str)


class TestClientToolsSingleTurn:
    def test_client_tools_use_one_turn(self):
        from src.main import apply_client_tools

        class Req:
            tools = [{"type": "function", "function": {"name": "lookup"}}]
            tool_choice = "auto"

        opts = {}
        assert apply_client_tools(Req(), opts) is True
        assert opts["max_turns"] == 1
