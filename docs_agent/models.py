"""Access to the local models that Ollama runs."""

import ast
import json
from typing import Any

from openai import OpenAI
from smolagents import ChatMessage, MessageRole, OpenAIModel, TokenUsage, Tool
from smolagents.models import ChatMessageToolCall, ChatMessageToolCallFunction, get_tool_json_schema

from docs_agent.config import CHAT_MODEL, EMBEDDING_MODEL, OLLAMA_URL

# Ollama offers the same API as OpenAI, under /v1. It needs no key, but the client requires a value.
_API_BASE = f"{OLLAMA_URL}/v1"
_API_KEY = "ollama"

# Stops the model if it starts to repeat itself.
MAX_REPLY_TOKENS = 500

_CALLS_LABEL = "Calling tools:\n"
_RESULT_LABEL = "Observation:\n"


def _text(message: ChatMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    return "\n".join(part["text"] for part in message.content or [] if part["type"] == "text")


def native_messages(messages: list[ChatMessage | dict[str, Any]]) -> list[dict[str, Any]]:
    """Turn the chat history of smolagents into the tool format that the model was trained on.

    smolagents writes earlier tool calls and their results as plain text ("Calling tools: ...",
    "Observation: ..."). A small model copies that text instead of calling a tool or answering, and because
    "Observation:" is also a stop sequence of smolagents, its reply ends up empty.
    """
    native: list[dict[str, Any]] = []
    waiting: list[str] = []  # ids of the tool calls that have no result yet
    for message in messages:
        if isinstance(message, dict):
            message = ChatMessage(role=MessageRole(message["role"]), content=message["content"])
        text = _text(message)
        if message.role == MessageRole.TOOL_CALL:
            calls = ast.literal_eval(text.removeprefix(_CALLS_LABEL))
            for call in calls:
                call["function"]["arguments"] = json.dumps(call["function"]["arguments"], ensure_ascii=False)
            native.append({"role": "assistant", "content": "", "tool_calls": calls})
            waiting = [call["id"] for call in calls]
        elif message.role == MessageRole.TOOL_RESPONSE and waiting:
            # smolagents joins the results of all calls of a step into one text.
            result = text.removeprefix(_RESULT_LABEL)
            for call_id in waiting:
                native.append({"role": "tool", "tool_call_id": call_id, "content": result})
                result = "See the result above."
            waiting = []
        elif text:
            role = "user" if message.role == MessageRole.TOOL_RESPONSE else str(message.role.value)
            native.append({"role": role, "content": text})
    return native


class OllamaModel(OpenAIModel):
    """An OpenAI-compatible model that gets the tool history in its native format."""

    def generate(
        self,
        messages: list[ChatMessage | dict[str, Any]],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs: Any,
    ) -> ChatMessage:
        """Return the next reply. A reply without a tool call counts as the final answer."""
        # The stop sequences are left out: they only belong to the plain text format.
        request = {"model": self.model_id, "messages": native_messages(messages), **self.kwargs, **kwargs}
        if tools_to_call_from:
            request["tools"] = [
                get_tool_json_schema(t) for t in tools_to_call_from if t.name != "final_answer"
            ]
        response = self.client.chat.completions.create(**request)
        reply = response.choices[0].message
        tool_calls = [
            ChatMessageToolCall(
                id=call.id,
                type="function",
                function=ChatMessageToolCallFunction(
                    name=call.function.name, arguments=call.function.arguments
                ),
            )
            for call in reply.tool_calls or []
        ]
        if tools_to_call_from and not tool_calls:
            answer = ChatMessageToolCallFunction(
                name="final_answer", arguments={"answer": reply.content or ""}
            )
            tool_calls = [ChatMessageToolCall(id=response.id, type="function", function=answer)]
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=reply.content if not tools_to_call_from else "",
            tool_calls=tool_calls or None,
            raw=response,
            token_usage=TokenUsage(response.usage.prompt_tokens, response.usage.completion_tokens),
        )


def chat_model() -> OllamaModel:
    """Return the chat model that the agent uses."""
    # Temperature 0 makes the answers as repeatable as possible.
    return OllamaModel(
        model_id=CHAT_MODEL,
        api_base=_API_BASE,
        api_key=_API_KEY,
        temperature=0,
        max_tokens=MAX_REPLY_TOKENS,
        client_kwargs={"timeout": 120, "max_retries": 0},
    )


def embed(texts: list[str]) -> list[list[float]]:
    """Turn each text into a vector. Texts with a similar meaning get similar vectors."""
    client = OpenAI(base_url=_API_BASE, api_key=_API_KEY)
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]
