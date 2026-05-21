"""Create / update the four Foundry agents for the Azure AI Architect Bot.

- orchestrator (recommendation-agent): user-facing. MCP + function tools to delegate to
  the three specialists. Drives the conversation.
- clarifier: asks 1-3 questions until requirements are crisp. No tools.
- architecture-designer: produces a Mermaid + service list. MCP.
- implementation-planner: produces accordion-style setup steps. MCP.

Idempotent: every run creates a new version of each agent.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import FunctionTool, MCPTool, PromptAgentDefinition
from azure.identity import ClientSecretCredential
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT))
from app.prompts import CLARIFIER, DESIGNER, ORCHESTRATOR, PLANNER  # noqa: E402


def _orchestrator_function_tools() -> list[FunctionTool]:
    """The three delegation tools the orchestrator's LLM can call.

    Our app catches each function_call event, executes by routing to the matching
    specialist agent, and submits the output back to the orchestrator.
    """
    return [
        FunctionTool(
            name="delegate_to_clarifier",
            description=(
                "Hand off to the Clarifier specialist when the user's brief is too "
                "vague to design against, or when new context has materially changed "
                "the requirements. The Clarifier will ask 1-3 follow-up questions or "
                "return the sentinel REQUIREMENTS_OK if the brief is now sufficient."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "One sentence describing why clarification is needed.",
                    }
                },
                "required": ["reason"],
            },
        ),
        FunctionTool(
            name="delegate_to_designer",
            description=(
                "Hand off to the Architecture Designer to produce (or regenerate) the "
                "recommended Azure architecture. Use when there is no architecture yet, "
                "or when the user explicitly asks to swap, replace, add, or remove "
                "services, or redesign for a different scale or constraint."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "refinement_request": {
                        "type": "string",
                        "description": (
                            "Empty string for the initial design. For refinements, the "
                            "user's exact change request (e.g. 'swap Cosmos for Azure "
                            "SQL', 'add disaster recovery in West US 2')."
                        ),
                    }
                },
                "required": ["refinement_request"],
            },
        ),
        FunctionTool(
            name="delegate_to_planner",
            description=(
                "Hand off to the Implementation Planner to produce (or regenerate) the "
                "step-by-step setup plan. Use after an architecture exists and the user "
                "asks for implementation, or when the user wants the plan changed or "
                "expanded for specific steps."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "focus_request": {
                        "type": "string",
                        "description": (
                            "Empty string for the initial plan. For refinements, the "
                            "user's exact request (e.g. 'expand step 3', 'add a "
                            "post-deployment validation section')."
                        ),
                    }
                },
                "required": ["focus_request"],
            },
        ),
    ]


def main() -> None:
    endpoint = os.environ["AZURE_AI_PROJECT_ENDPOINT"]
    model = os.environ["AZURE_AI_MODEL_DEPLOYMENT"]
    mcp_url = os.environ["MICROSOFT_DOCS_MCP_URL"]

    orchestrator_name = os.environ["AZURE_AI_AGENT_NAME_ORCHESTRATOR"]
    clarifier_name = os.environ["AZURE_AI_AGENT_NAME_CLARIFIER"]
    designer_name = os.environ["AZURE_AI_AGENT_NAME_DESIGNER"]
    planner_name = os.environ["AZURE_AI_AGENT_NAME_PLANNER"]

    mcp_tool = MCPTool(
        server_label="microsoft_learn",
        server_url=mcp_url,
        require_approval="never",
    )

    orchestrator_tools = [mcp_tool, *_orchestrator_function_tools()]

    credential = ClientSecretCredential(
        tenant_id=os.environ["AZURE_TENANT_ID"],
        client_id=os.environ["AZURE_CLIENT_ID"],
        client_secret=os.environ["AZURE_CLIENT_SECRET"],
    )

    with credential, AIProjectClient(endpoint=endpoint, credential=credential) as project:
        specs = [
            (orchestrator_name, ORCHESTRATOR, orchestrator_tools),
            (clarifier_name, CLARIFIER, []),
            (designer_name, DESIGNER, [mcp_tool]),
            (planner_name, PLANNER, [mcp_tool]),
        ]
        for name, instructions, tools in specs:
            agent = project.agents.create_version(
                agent_name=name,
                definition=PromptAgentDefinition(
                    model=model,
                    instructions=instructions,
                    tools=tools,
                ),
            )
            print(
                f"  ok  {name:25s}  id={agent.id}  v={agent.version}  "
                f"tools={[type(t).__name__ for t in tools] or 'none'}"
            )


if __name__ == "__main__":
    main()
