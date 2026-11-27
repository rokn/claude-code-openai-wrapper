from typing import List, Optional, Dict, Any
from src.models import Message
import re


EMPTY_CONTENT_FALLBACK = "I understand you're testing the system. How can I help you today?"


class MessageAdapter:
    """Converts between OpenAI message format and Claude Code prompts."""

    @staticmethod
    def messages_to_parts(messages: List[Message]) -> tuple[List[str], Optional[str]]:
        """
        Convert OpenAI messages to one text part per conversation message.
        Returns (parts, system_prompt).

        Parts are sent to Claude as separate content blocks so the prompt cache can
        match a conversation's earlier blocks when the next request appends to it.
        Flattening everything into one growing string defeats that: a block that
        changes is never a cache hit, so the whole transcript is re-written each turn.
        """
        system_prompt = None
        parts = []

        for message in messages:
            if message.role == "system":
                # Use the last system message as the system prompt
                system_prompt = message.content
            elif message.role == "user":
                parts.append(f"Human: {message.content}")
            elif message.role == "assistant":
                text = message.content or ""
                for call in message.tool_calls or []:
                    fn = call.get("function", {})
                    text += (
                        f"\n[Called tool {fn.get('name')} with arguments "
                        f"{fn.get('arguments')} (id {call.get('id')})]"
                    )
                parts.append(f"Assistant: {text.strip()}")
            elif message.role == "tool":
                parts.append(f"Tool result (id {message.tool_call_id}): {message.content or ''}")

        # If the last message wasn't from the user, add a prompt for assistant
        if messages and messages[-1].role not in ("user", "tool"):
            parts.append("Human: Please continue.")

        return parts, system_prompt

    @staticmethod
    def messages_to_prompt(messages: List[Message]) -> tuple[str, Optional[str]]:
        """
        Convert OpenAI messages to a single Claude Code prompt string.
        Returns (prompt, system_prompt)
        """
        parts, system_prompt = MessageAdapter.messages_to_parts(messages)
        return "\n\n".join(parts), system_prompt

    @staticmethod
    def filter_parts(parts: List[str]) -> List[str]:
        """Filter each part like filter_content, dropping parts left empty.

        Empty text blocks are rejected by the API, and filter_content's fallback text
        must not be injected per part, so it is only used when nothing is left at all.
        """
        filtered = [f for f in (MessageAdapter._strip_content(p) for p in parts) if f]
        return filtered or [EMPTY_CONTENT_FALLBACK]

    @staticmethod
    def filter_content(content: str) -> str:
        """
        Filter content for unsupported features and tool usage.
        Remove thinking blocks, tool calls, and image references.
        """
        if not content:
            return content

        content = MessageAdapter._strip_content(content)

        # If content is now empty or only whitespace, provide a fallback
        if not content or content.isspace():
            return EMPTY_CONTENT_FALLBACK

        return content

    @staticmethod
    def _strip_content(content: str) -> str:
        """filter_content without the empty-content fallback."""
        if not content:
            return content

        # Remove thinking blocks (common when tools are disabled but Claude tries to think)
        thinking_pattern = r"<thinking>.*?</thinking>"
        content = re.sub(thinking_pattern, "", content, flags=re.DOTALL)

        # Extract content from attempt_completion blocks (these contain the actual user response)
        attempt_completion_pattern = r"<attempt_completion>(.*?)</attempt_completion>"
        attempt_matches = re.findall(attempt_completion_pattern, content, flags=re.DOTALL)
        if attempt_matches:
            # Use the content from the attempt_completion block
            extracted_content = attempt_matches[0].strip()

            # If there's a <result> tag inside, extract from that
            result_pattern = r"<result>(.*?)</result>"
            result_matches = re.findall(result_pattern, extracted_content, flags=re.DOTALL)
            if result_matches:
                extracted_content = result_matches[0].strip()

            if extracted_content:
                content = extracted_content
        else:
            # Remove other tool usage blocks (when tools are disabled but Claude tries to use them)
            tool_patterns = [
                r"<read_file>.*?</read_file>",
                r"<write_file>.*?</write_file>",
                r"<bash>.*?</bash>",
                r"<search_files>.*?</search_files>",
                r"<str_replace_editor>.*?</str_replace_editor>",
                r"<args>.*?</args>",
                r"<ask_followup_question>.*?</ask_followup_question>",
                r"<attempt_completion>.*?</attempt_completion>",
                r"<question>.*?</question>",
                r"<follow_up>.*?</follow_up>",
                r"<suggest>.*?</suggest>",
            ]

            for pattern in tool_patterns:
                content = re.sub(pattern, "", content, flags=re.DOTALL)

        # Pattern to match image references or base64 data
        image_pattern = r"\[Image:.*?\]|data:image/.*?;base64,.*?(?=\s|$)"

        def replace_image(match):
            return "[Image: Content not supported by Claude Code]"

        content = re.sub(image_pattern, replace_image, content)

        # Clean up extra whitespace and newlines
        content = re.sub(r"\n\s*\n\s*\n", "\n\n", content)  # Multiple newlines to double
        return content.strip()

    @staticmethod
    def format_claude_response(
        content: str, model: str, finish_reason: str = "stop"
    ) -> Dict[str, Any]:
        """Format Claude response for OpenAI compatibility."""
        return {
            "role": "assistant",
            "content": content,
            "finish_reason": finish_reason,
            "model": model,
        }

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """
        Rough estimation of token count.
        OpenAI's rule of thumb: ~4 characters per token for English text.
        """
        return len(text) // 4
