"""Chainlit UI for the Azure AI Architect Bot.

Auth: simple username/password gate before the chat UI loads. Credentials are
read from `APP_USERNAME` / `APP_PASSWORD` (env vars / Container Apps secrets);
Chainlit signs session cookies with `CHAINLIT_AUTH_SECRET`.


Drives the orchestrator's function-call loop step-by-step so the user sees each
specialist run live: a `cl.Step` opens for the Recommendation Agent, then for
each delegated specialist (with MCP doc lookups visible), then the artifact
appears before the next step starts.

Mermaid architecture diagrams are rendered via the public mermaid.ink service
(SVG over HTTP) — see https://mermaid.ink — and attached as a `cl.Image`.

Run with:
    chainlit run app/chainlit_app.py -h --port 8500
"""
from __future__ import annotations

import asyncio
import base64
import hmac
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import chainlit as cl
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT))

from app.agent_client import (  # noqa: E402
    MAX_FUNCTION_CALL_ROUNDS,
    AgentRunner,
    function_calls,
)
from app.agent_client import _output_text  # noqa: E402

WELCOME = (
    "**Azure AI Architect Bot** — describe the system you want to build, "
    "optionally attach a sketch or screenshot, and I'll design an Azure "
    "architecture and walk you through a step-by-step setup plan.\n\n"
    "You can keep chatting afterwards: ask questions, swap services, expand "
    "specific steps. I'll only regenerate the architecture or the plan when "
    "you ask me to."
)

MERMAID_RE = re.compile(r"```mermaid\s*\n(.*?)\n```", re.DOTALL)
MERMAID_INK_BASE = "https://mermaid.ink/svg/"

SPECIALIST_LABEL = {
    "delegate_to_clarifier": "Clarifier",
    "delegate_to_designer": "Architecture Designer",
    "delegate_to_planner": "Implementation Planner",
}


# ---------------------------------------------------------------------------
# Helpers


def _runner() -> AgentRunner:
    return cl.user_session.get("runner")  # type: ignore[return-value]


def _extract_image_bytes(message: cl.Message) -> bytes | None:
    for element in message.elements or []:
        content = getattr(element, "content", None)
        if isinstance(content, (bytes, bytearray)):
            return bytes(content)
        path = getattr(element, "path", None)
        if path:
            try:
                return Path(path).read_bytes()
            except OSError:
                continue
    return None


def _format_args(args: dict[str, Any]) -> str:
    pieces = []
    for k, v in args.items():
        if v:
            v_str = str(v)
            if len(v_str) > 140:
                v_str = v_str[:137] + "…"
            pieces.append(f"{k}: {v_str}")
    return "\n".join(pieces) if pieces else "(initial call)"


def _mermaid_to_url(mermaid_code: str) -> str:
    """Encode mermaid graph as a mermaid.ink URL.

    mermaid.ink accepts the URL-safe base64 of the raw mermaid source.
    """
    cleaned = mermaid_code.strip()
    encoded = base64.urlsafe_b64encode(cleaned.encode("utf-8")).decode("ascii")
    return f"{MERMAID_INK_BASE}{encoded}"


def _split_architecture(text: str) -> tuple[str | None, str]:
    """Pull the first ```mermaid block out of the architecture text.

    Returns (mermaid_code, text_with_block_replaced). The mermaid block is
    replaced with a small caption so the bullet list immediately following
    still reads naturally.
    """
    m = MERMAID_RE.search(text)
    if not m:
        return None, text
    code = m.group(1)
    placeholder = "_(diagram above)_"
    new_text = text[: m.start()] + placeholder + text[m.end() :]
    return code, new_text


# ---------------------------------------------------------------------------
# Auth: simple shared-credential gate


@cl.password_auth_callback
def _password_auth(username: str, password: str) -> cl.User | None:
    expected_user = os.environ.get("APP_USERNAME", "")
    expected_pass = os.environ.get("APP_PASSWORD", "")
    if not expected_user or not expected_pass:
        # If credentials aren't configured on the server, fail closed.
        return None
    # Constant-time comparison to defeat timing attacks on the password.
    ok_user = hmac.compare_digest(username.encode(), expected_user.encode())
    ok_pass = hmac.compare_digest(password.encode(), expected_pass.encode())
    if ok_user and ok_pass:
        return cl.User(
            identifier=username,
            metadata={"role": "user", "provider": "credentials"},
        )
    return None


# ---------------------------------------------------------------------------
# Lifecycle


@cl.on_chat_start
async def on_chat_start() -> None:
    runner = AgentRunner()
    cl.user_session.set("runner", runner)
    await cl.Message(content=WELCOME).send()


@cl.on_chat_end
async def on_chat_end() -> None:
    runner = cl.user_session.get("runner")
    if runner:
        try:
            runner.close()  # type: ignore[union-attr]
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Per-message handler — drives the orchestrator loop step-by-step


@cl.on_message
async def on_message(message: cl.Message) -> None:
    runner = _runner()
    image_bytes = _extract_image_bytes(message)

    # 1) First call into the orchestrator.
    async with cl.Step(name="Recommendation Agent", type="run", show_input=False) as step:
        step.input = (
            message.content[:140] + ("…" if len(message.content) > 140 else "")
            + (" · +image" if image_bytes else "")
        )
        response = await asyncio.to_thread(
            runner.send_user_turn, message.content, image_bytes
        )
        calls = function_calls(response)
        step.output = _describe_next_action(calls)

    # 2) Function-call loop — run specialists, surface their artifacts, submit
    #    outputs back to the orchestrator.
    for _ in range(MAX_FUNCTION_CALL_ROUNDS):
        calls = function_calls(response)
        if not calls:
            break

        outputs: list[dict[str, Any]] = []
        for call in calls:
            try:
                args = json.loads(call.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            label = SPECIALIST_LABEL.get(call.name, call.name)

            async with cl.Step(name=label, type="tool", show_input=True) as step:
                step.input = _format_args(args)
                spec_result = await asyncio.to_thread(
                    runner.execute_function_call, call
                )
                mcp_hits = sum(
                    1
                    for c in spec_result.inner_tool_calls
                    if (c.get("type") or "").startswith("mcp")
                    or "microsoft" in ((c.get("name") or "").lower())
                )
                parts = [
                    f"{spec_result.completion_tokens} tokens",
                    f"{spec_result.duration_s:.1f}s",
                ]
                if mcp_hits:
                    parts.append(f"{mcp_hits} doc lookups")
                step.output = " · ".join(parts)

            # Render the artifact immediately so the user sees it while the
            # next specialist (if any) starts working.
            if call.name == "delegate_to_designer":
                await _render_architecture(spec_result.output_text)
            elif call.name == "delegate_to_planner":
                await _render_plan(spec_result.output_text)

            outputs.append(
                {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": spec_result.output_text,
                }
            )

        # Hand outputs back to the orchestrator.
        async with cl.Step(name="Recommendation Agent", type="run", show_input=False) as step:
            step.input = f"Synthesising {len(outputs)} specialist response(s)"
            response = await asyncio.to_thread(
                runner.submit_function_outputs, outputs, response.id
            )
            next_calls = function_calls(response)
            step.output = _describe_next_action(next_calls)

    # 3) Orchestrator's final conversational reply.
    final_text = _output_text(response)
    runner.finalize_turn(response, final_text)
    if final_text:
        await cl.Message(content=final_text).send()


# ---------------------------------------------------------------------------
# Step description + artifact renderers


def _describe_next_action(calls: list[Any]) -> str:
    if not calls:
        return "Answering the user directly."
    labels = [SPECIALIST_LABEL.get(c.name, c.name) for c in calls]
    if len(labels) == 1:
        return f"Delegating to {labels[0]}."
    return "Delegating to: " + ", ".join(labels)


async def _render_architecture(architecture_md: str) -> None:
    """Send the architecture as a Chainlit message with the Mermaid diagram
    rendered as an inline SVG image via mermaid.ink.
    """
    mermaid_code, cleaned = _split_architecture(architecture_md)
    elements: list[Any] = []
    if mermaid_code:
        url = _mermaid_to_url(mermaid_code)
        elements.append(
            cl.Image(
                name="architecture-diagram",
                url=url,
                display="inline",
                size="large",
            )
        )
    await cl.Message(
        author="Architecture Designer",
        content=cleaned,
        elements=elements,
    ).send()


async def _render_plan(plan_md: str) -> None:
    """The plan already uses `<details>` for accordion sections; Chainlit renders
    those when `unsafe_allow_html = true` in `.chainlit/config.toml`.
    """
    await cl.Message(
        author="Implementation Planner",
        content=plan_md,
    ).send()
