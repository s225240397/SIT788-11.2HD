# SIT788 Task 11.2HD — Azure AI Architect Bot

A sequential, multimodal recommendation agent built on **Azure AI Foundry**.
Given a problem described in text (optionally with an attached screenshot or
sketch), the bot clarifies the requirements through a short Q&A, then recommends
an Azure AI architecture and a step-by-step implementation plan, every choice
grounded in live Microsoft Learn documentation.

The system is genuinely agentic: a user-facing **orchestrator** agent decides,
on every turn, whether to answer directly or to delegate to one of three
specialist agents (Clarifier, Architecture Designer, Implementation Planner)
via function tools.

## Project layout

```
app/
  chainlit_app.py     Chainlit chat UI; drives the orchestration loop, renders artifacts
  agent_client.py     AgentRunner — the only module that talks to Azure; the function-call loop
  prompts.py          System prompts for the four agents (used at build time)
scripts/
  create_agents.py    Creates/updates the four agents in the Foundry project
.chainlit/
  config.toml         Chainlit configuration (HTML rendering enabled for diagrams/accordion)
requirements.txt
.env.example          Template — copy to .env and fill in
```

## Prerequisites

- Python 3.13
- An **Azure AI Foundry project** with a `gpt-5.4-mini` model deployment
- A Microsoft Entra ID **service principal** with the *Foundry User* role on the
  Foundry project (used for non-interactive authentication)

## Setup

```bash
# 1. Install dependencies
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Copy the env template and fill in the blanks
cp .env.example .env
#    - AZURE_AI_PROJECT_ENDPOINT       (the Foundry project endpoint)
#    - AZURE_TENANT_ID / CLIENT_ID / CLIENT_SECRET   (service principal)
#    - APP_USERNAME / APP_PASSWORD     (login for the chat UI)
#    - CHAINLIT_AUTH_SECRET            (python -c "import secrets; print(secrets.token_urlsafe(48))")

# 3. Create the four agents in the Foundry project
python scripts/create_agents.py
```

## Run the application

```bash
chainlit run app/chainlit_app.py -h --host 0.0.0.0 --port 8500
```

Then open `http://localhost:8500` and sign in with the configured credentials.

## How it works

1. The Chainlit UI sends each user message to the **orchestrator** agent through
   the Azure AI Foundry Responses API.
2. The orchestrator's LLM decides whether to answer directly (using the
   Microsoft Docs MCP tool) or to delegate by emitting a `function_call`.
3. `agent_client.py` catches each `function_call`, runs the matching specialist
   agent, and submits the result back — looping until the orchestrator returns a
   plain reply.
4. The Architecture Designer's Mermaid diagram and the Implementation Planner's
   accordion plan are rendered inline in the chat.

## Deployment

The application is deployed as Python source code to **Azure App Service**
(Linux, Python 3.13, Free F1 tier), with WebSockets enabled for Chainlit and all
secrets supplied as encrypted App Service application settings. No container is
used.

## Notes

- `.env` contains secrets and is intentionally excluded from this source bundle.
  Use `.env.example` as the template.
- On macOS, if a fork-safety crash occurs when launching Chainlit locally,
  prefix the command with `OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES`.
