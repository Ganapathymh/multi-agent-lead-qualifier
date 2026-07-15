# Multi-Agent Lead Qualification System

Three AI agents collaborate to process incoming sales leads — built with LangChain + Groq + FastAPI.

## Architecture

```
Raw lead message
      ↓
🕵️  Agent 1: INTAKE      → extracts structured data (name, goal, budget, timeline)
      ↓  JSON handoff
⚖️  Agent 2: QUALIFIER   → scores the lead: HOT / WARM / COLD with reasoning
      ↓  JSON handoff
✉️  Agent 3: RESPONDER   → drafts a personalized reply email matched to the score
      ↓
Structured result + full agent trace
```

## What makes this multi-agent (vs single agent with tools)

| Single agent (tool calling) | This project (multi-agent) |
|---|---|
| One LLM decides between tools | Three LLM agents, one role each |
| One system message | Each agent has its own system message |
| ReAct loop | Sequential pipeline with JSON handoffs |
| Intelligence in one brain | Intelligence in the pipeline design |

## Key concepts demonstrated

1. **Role specialization** — each agent has one job and its own system prompt
2. **Agent handoff** — output of one agent becomes input of the next
3. **Structured output** — agents communicate via JSON, not free text
4. **Orchestration** — a deterministic Python pipeline runs agents in order and records a full trace

## Stack

- **LangChain** — agent/message abstractions
- **Groq** — llama-3.3-70b-versatile (free tier)
- **FastAPI** — REST API + built-in test UI

## Run it

```bash
pip install -r requirements.txt
cp backend/.env.example backend/.env   # add your GROQ_API_KEY
cd backend
uvicorn main:app --port 8003
```

Open http://127.0.0.1:8003 — the test UI has sample HOT / WARM / COLD leads built in.

## API

```bash
curl -X POST http://127.0.0.1:8003/qualify \
  -H "Content-Type: application/json" \
  -d '{"message": "Hi, I am Sarah. I want to lose 10kg before my wedding in June. Budget 5000 AED/month. sarah@email.com"}'
```

Response:

```json
{
  "lead":          { "name": "Sarah", "goal": "lose 10kg", "budget": "5000 AED/month", ... },
  "qualification": { "score": "HOT", "confidence": 95, "reasoning": "..." },
  "email":         { "subject": "...", "body": "...", "next_action": "..." },
  "trace":         [ ...each agent's output in order... ]
}
```
