"""Orchestration over the four Foundry agents.

The user-facing entry point is `AgentRunner.chat(user_message, image_bytes)`. It
runs the function-call loop on the **Orchestrator** Foundry agent — the orchestrator's
LLM decides per turn whether to answer directly (using Microsoft Docs MCP for facts) or
delegate to Clarifier / Designer / Planner via function tools. When a function call is
emitted, this module catches it, executes the corresponding specialist agent via the
same Responses API, and submits the output back to the orchestrator. The loop continues
until the orchestrator returns plain text — that's what the user sees.
"""
from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

from azure.ai.projects import AIProjectClient
from azure.identity import ClientSecretCredential

REQUIREMENTS_OK_SENTINEL = "REQUIREMENTS_OK"
MAX_FUNCTION_CALL_ROUNDS = 6  # safety bound per user turn


@dataclass
class AgentCall:
    """One observation of a specialist agent being invoked by the orchestrator."""

    name: str
    args: dict[str, Any]
    output_text: str
    prompt_tokens: int
    completion_tokens: int
    duration_s: float
    inner_tool_calls: list[dict[str, Any]]  # e.g. microsoft_docs_search hits


@dataclass
class ChatResult:
    """Returned to the UI for one user turn."""

    text: str  # the orchestrator's final reply (what the chat shows)
    response_id: str  # use as previous_response_id on the next turn
    trace: list[AgentCall] = field(default_factory=list)
    orchestrator_prompt_tokens: int = 0
    orchestrator_completion_tokens: int = 0
    architecture: str | None = None  # latest Designer output, if updated this turn
    plan: str | None = None  # latest Planner output, if updated this turn


def _multimodal_user_input(text: str, image_bytes: bytes | None) -> Any:
    """Wrap the text (and optional image) in the Responses API input format."""
    if not image_bytes:
        return text
    b64 = base64.b64encode(image_bytes).decode("ascii")
    data_url = f"data:image/png;base64,{b64}"
    return [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": text},
                {"type": "input_image", "image_url": data_url},
            ],
        }
    ]


def _output_text(response: Any) -> str:
    """Pull the final assistant text out of a Responses API result."""
    direct = getattr(response, "output_text", "") or ""
    if direct.strip():
        return direct.strip()
    parts: list[str] = []
    for item in getattr(response, "output", []) or []:
        if getattr(item, "type", None) == "message":
            for c in getattr(item, "content", []) or []:
                if getattr(c, "type", None) in ("output_text", "text"):
                    txt = getattr(c, "text", None)
                    if txt:
                        parts.append(txt)
    return "\n".join(parts).strip()


def function_calls(response: Any) -> list[Any]:
    """Public: pull function_call items from a Responses API result."""
    return [
        item
        for item in (getattr(response, "output", []) or [])
        if getattr(item, "type", None) == "function_call"
    ]


# Backwards-compatible private alias
_function_calls = function_calls


def _tool_call_summary(response: Any) -> list[dict[str, Any]]:
    """Pull *non-function* tool calls (e.g. MCP doc searches) for trace display."""
    out: list[dict[str, Any]] = []
    for item in (getattr(response, "output", []) or []):
        t = getattr(item, "type", None)
        if not t or t == "message" or t == "function_call":
            continue
        if t.endswith("_call") or "tool" in t or "mcp" in t:
            out.append(
                {
                    "type": t,
                    "name": getattr(item, "name", None)
                    or getattr(item, "server_label", None),
                    "arguments": getattr(item, "arguments", None),
                }
            )
    return out


def _tokens(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    if not usage:
        return 0, 0
    return (
        getattr(usage, "input_tokens", 0) or 0,
        getattr(usage, "output_tokens", 0) or 0,
    )


class AgentRunner:
    """Stateful session driver for one user / conversation.

    State held here (vs. relying on the server-side conversation):
    - the original user brief + any image
    - the conversational log (used to brief the specialists)
    - the latest architecture text (so Planner has it; so Designer can refine it)
    - the latest plan text (so Planner can refine it)
    - the latest orchestrator response_id (for previous_response_id chaining)
    """

    def __init__(self) -> None:
        self.orchestrator_name = os.environ["AZURE_AI_AGENT_NAME_ORCHESTRATOR"]
        self.clarifier_name = os.environ["AZURE_AI_AGENT_NAME_CLARIFIER"]
        self.designer_name = os.environ["AZURE_AI_AGENT_NAME_DESIGNER"]
        self.planner_name = os.environ["AZURE_AI_AGENT_NAME_PLANNER"]
        self.model = os.environ["AZURE_AI_MODEL_DEPLOYMENT"]

        self._credential = ClientSecretCredential(
            tenant_id=os.environ["AZURE_TENANT_ID"],
            client_id=os.environ["AZURE_CLIENT_ID"],
            client_secret=os.environ["AZURE_CLIENT_SECRET"],
        )
        self._project = AIProjectClient(
            endpoint=os.environ["AZURE_AI_PROJECT_ENDPOINT"],
            credential=self._credential,
        )
        self._openai = self._project.get_openai_client()

        # Session state
        self.problem: str = ""
        self.image_bytes: bytes | None = None
        self.conversation_log: list[tuple[str, str]] = []  # [(role, text), ...]
        self.architecture: str | None = None
        self.plan: str | None = None
        self.last_response_id: str | None = None

    def close(self) -> None:
        try:
            self._project.close()
        finally:
            self._credential.close()

    def reset(self) -> None:
        """Start a new conversation."""
        self.problem = ""
        self.image_bytes = None
        self.conversation_log = []
        self.architecture = None
        self.plan = None
        self.last_response_id = None

    # ----- Primitives for step-by-step driving (used by Chainlit UI) -------

    def send_user_turn(
        self, user_message: str, image_bytes: bytes | None = None
    ) -> Any:
        """First call after the user sends a message.

        Updates session state (problem on first turn, conversation log every turn)
        and returns the raw Responses API response. The caller inspects the
        response for function_calls and drives the loop themselves.
        """
        if not self.problem:
            self.problem = user_message
            self.image_bytes = image_bytes
        self.conversation_log.append(("user", user_message))
        # Image only on first turn — afterwards the orchestrator has the context.
        first_image = image_bytes if self.last_response_id is None else None
        payload = _multimodal_user_input(user_message, first_image)
        return self._call_orchestrator(
            payload, previous_response_id=self.last_response_id
        )

    def execute_function_call(self, call: Any) -> AgentCall:
        """Run one specialist for a given function_call item.

        Also updates session state (latest architecture / plan) so future
        delegations see the right context.
        """
        spec = self._dispatch(call)
        if call.name == "delegate_to_designer":
            self.architecture = spec.output_text
        elif call.name == "delegate_to_planner":
            self.plan = spec.output_text
        return spec

    def submit_function_outputs(
        self, outputs: list[dict[str, Any]], previous_response_id: str
    ) -> Any:
        """Hand the executed function outputs back to the orchestrator."""
        return self._call_orchestrator(
            outputs, previous_response_id=previous_response_id
        )

    def finalize_turn(self, response: Any, final_text: str) -> None:
        """Record the assistant's final reply and pin previous_response_id."""
        self.last_response_id = response.id
        self.conversation_log.append(("assistant", final_text))

    # ----- High-level chat (used by smoke tests and headless callers) -------

    def chat(self, user_message: str, image_bytes: bytes | None = None) -> ChatResult:
        """Process one user message. Drives the orchestrator function-call loop."""
        # First user turn captures the brief + optional image.
        if not self.problem:
            self.problem = user_message
            self.image_bytes = image_bytes

        self.conversation_log.append(("user", user_message))

        trace: list[AgentCall] = []
        orch_in_tokens = 0
        orch_out_tokens = 0
        architecture_this_turn: str | None = None
        plan_this_turn: str | None = None

        # 1) Send the user's message to the orchestrator. Image only on first turn,
        #    after that we rely on the chained conversation context.
        first_call_image = image_bytes if self.last_response_id is None else None
        input_payload = _multimodal_user_input(user_message, first_call_image)

        response = self._call_orchestrator(input_payload, previous_response_id=self.last_response_id)
        in_t, out_t = _tokens(response)
        orch_in_tokens += in_t
        orch_out_tokens += out_t

        # 2) Function-call loop: as long as the orchestrator emits function_calls,
        #    execute them via the right specialist and submit outputs back.
        for _ in range(MAX_FUNCTION_CALL_ROUNDS):
            calls = _function_calls(response)
            if not calls:
                break

            outputs = []
            for call in calls:
                spec_call = self._dispatch(call)
                trace.append(spec_call)
                outputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": call.call_id,
                        "output": spec_call.output_text,
                    }
                )
                # Capture artifacts updated by specialists this turn
                if call.name == "delegate_to_designer":
                    architecture_this_turn = spec_call.output_text
                    self.architecture = spec_call.output_text
                elif call.name == "delegate_to_planner":
                    plan_this_turn = spec_call.output_text
                    self.plan = spec_call.output_text

            response = self._call_orchestrator(
                outputs, previous_response_id=response.id
            )
            in_t, out_t = _tokens(response)
            orch_in_tokens += in_t
            orch_out_tokens += out_t

        final_text = _output_text(response)
        self.last_response_id = response.id
        self.conversation_log.append(("assistant", final_text))

        return ChatResult(
            text=final_text,
            response_id=response.id,
            trace=trace,
            orchestrator_prompt_tokens=orch_in_tokens,
            orchestrator_completion_tokens=orch_out_tokens,
            architecture=architecture_this_turn,
            plan=plan_this_turn,
        )

    # ----- Internal: orchestrator call -------------------------------------

    def _create_with_retry(self, **kwargs: Any) -> Any:
        """Call the Responses API, retrying transient 429 rate limits.

        The Designer and Planner each make several MCP round-trips, so a single
        user turn can burst against the deployment's tokens-per-minute ceiling.
        Exponential backoff lets the minute window roll over and the turn
        continue instead of failing.
        """
        delays = [6, 15, 30, 45]  # seconds between attempts (~96s total budget)
        for attempt in range(len(delays) + 1):
            try:
                return self._openai.responses.create(**kwargs)
            except Exception as exc:  # noqa: BLE001
                status = getattr(exc, "status_code", None)
                is_rate_limit = status == 429 or "rate_limit" in str(exc).lower()
                if not is_rate_limit or attempt == len(delays):
                    raise
                time.sleep(delays[attempt])

    def _call_orchestrator(
        self, input_payload: Any, *, previous_response_id: str | None
    ) -> Any:
        kwargs: dict[str, Any] = {
            "input": input_payload,
            "extra_body": {
                "agent_reference": {
                    "name": self.orchestrator_name,
                    "type": "agent_reference",
                }
            },
        }
        if previous_response_id:
            kwargs["previous_response_id"] = previous_response_id
        return self._create_with_retry(**kwargs)

    # ----- Internal: specialist dispatch -----------------------------------

    def _dispatch(self, call: Any) -> AgentCall:
        try:
            args = json.loads(call.arguments or "{}")
        except json.JSONDecodeError:
            args = {}

        if call.name == "delegate_to_clarifier":
            return self._run_clarifier(args)
        if call.name == "delegate_to_designer":
            return self._run_designer(args)
        if call.name == "delegate_to_planner":
            return self._run_planner(args)
        # Unknown function — return an error string so orchestrator can recover.
        return AgentCall(
            name=call.name,
            args=args,
            output_text=f"Error: unknown function `{call.name}`.",
            prompt_tokens=0,
            completion_tokens=0,
            duration_s=0.0,
            inner_tool_calls=[],
        )

    def _run_specialist(self, agent_name: str, prompt: str, *, with_image: bool) -> Any:
        """Run a specialist via Responses API. Returns the raw response."""
        payload = (
            _multimodal_user_input(prompt, self.image_bytes if with_image else None)
            if with_image
            else prompt
        )
        return self._create_with_retry(
            input=payload,
            extra_body={
                "agent_reference": {"name": agent_name, "type": "agent_reference"}
            },
        )

    def _build_clarifier_prompt(self, reason: str) -> str:
        log = "\n".join(f"{role.upper()}: {text}" for role, text in self.conversation_log)
        return (
            f"REASON FOR CLARIFICATION: {reason}\n\n"
            f"CONVERSATION SO FAR:\n{log}\n\n"
            "Decide whether the user's brief is now clear enough to recommend an Azure "
            "architecture. If yes, output exactly REQUIREMENTS_OK. If not, ask 1-3 "
            "follow-up questions."
        )

    def _build_designer_prompt(self, refinement_request: str) -> str:
        sections = [f"USER BRIEF:\n{self.problem}"]
        if len(self.conversation_log) > 1:
            log = "\n".join(
                f"{role.upper()}: {text}" for role, text in self.conversation_log
            )
            sections.append(f"\nFULL CONVERSATION SO FAR:\n{log}")
        if self.architecture:
            sections.append(f"\nPREVIOUS ARCHITECTURE:\n{self.architecture}")
        if refinement_request:
            sections.append(f"\nUSER REFINEMENT REQUEST:\n{refinement_request}")
            sections.append(
                "\nProduce an UPDATED architecture. If the refinement only changes "
                "part of the system, keep the rest stable; do not re-justify unchanged "
                "services."
            )
        else:
            sections.append("\nProduce the initial recommended architecture.")
        return "\n".join(sections)

    def _build_planner_prompt(self, focus_request: str) -> str:
        if not self.architecture:
            return (
                "ERROR_PRECONDITION: There is no architecture yet. Tell the orchestrator "
                "to delegate_to_designer first."
            )
        sections = [f"CURRENT ARCHITECTURE:\n{self.architecture}"]
        if self.plan:
            sections.append(f"\nPREVIOUS PLAN:\n{self.plan}")
        if focus_request:
            sections.append(f"\nUSER REQUEST:\n{focus_request}")
            sections.append(
                "\nProduce an UPDATED plan focused on the user's request. Keep the "
                "overall structure intact."
            )
        else:
            sections.append("\nProduce the initial implementation plan.")
        return "\n".join(sections)

    def _run_clarifier(self, args: dict[str, Any]) -> AgentCall:
        prompt = self._build_clarifier_prompt(args.get("reason", ""))
        t0 = time.perf_counter()
        resp = self._run_specialist(self.clarifier_name, prompt, with_image=True)
        in_t, out_t = _tokens(resp)
        return AgentCall(
            name="delegate_to_clarifier",
            args=args,
            output_text=_output_text(resp),
            prompt_tokens=in_t,
            completion_tokens=out_t,
            duration_s=time.perf_counter() - t0,
            inner_tool_calls=_tool_call_summary(resp),
        )

    def _run_designer(self, args: dict[str, Any]) -> AgentCall:
        prompt = self._build_designer_prompt(args.get("refinement_request", ""))
        t0 = time.perf_counter()
        # Image is most useful on first design; on refinement it's already been
        # interpreted into the conversation, no need to resend.
        resp = self._run_specialist(
            self.designer_name, prompt, with_image=self.architecture is None
        )
        in_t, out_t = _tokens(resp)
        return AgentCall(
            name="delegate_to_designer",
            args=args,
            output_text=_output_text(resp),
            prompt_tokens=in_t,
            completion_tokens=out_t,
            duration_s=time.perf_counter() - t0,
            inner_tool_calls=_tool_call_summary(resp),
        )

    def _run_planner(self, args: dict[str, Any]) -> AgentCall:
        prompt = self._build_planner_prompt(args.get("focus_request", ""))
        t0 = time.perf_counter()
        resp = self._run_specialist(self.planner_name, prompt, with_image=False)
        in_t, out_t = _tokens(resp)
        return AgentCall(
            name="delegate_to_planner",
            args=args,
            output_text=_output_text(resp),
            prompt_tokens=in_t,
            completion_tokens=out_t,
            duration_s=time.perf_counter() - t0,
            inner_tool_calls=_tool_call_summary(resp),
        )
