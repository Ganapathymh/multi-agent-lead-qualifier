"""
Multi-Agent Lead Qualification System
======================================
New concepts introduced here (not in langchain-agent):

  Concept 1  — Multiple agents, one job each
               langchain-agent had ONE LLM deciding between 3 tools.
               Here we have THREE separate agents. Each has its own
               system message (role), and does exactly one job:
                 IntakeAgent    → extract structured data from raw text
                 QualifierAgent → score the lead (HOT / WARM / COLD)
                 ResponderAgent → write a personalized reply email

  Concept 2  — Agent handoff (sequential pipeline)
               The output of one agent becomes the input of the next.
               Intake's JSON → Qualifier reads it → Qualifier's score
               → Responder reads both. This chain is the simplest
               multi-agent pattern: a sequential pipeline.

  Concept 3  — Structured output (JSON between agents)
               Agents can't pass "vibes" to each other — they pass JSON.
               We tell each agent to reply ONLY in JSON, then parse it.
               This is how agents communicate reliably.

  Concept 4  — The Orchestrator
               A plain Python class that runs agents in order, collects
               each agent's output, and handles failures. The orchestrator
               is NOT an LLM — it is deterministic code. (In advanced
               systems like LangGraph, the orchestrator can itself be
               a graph with branching.)
"""

import os
import re
import json
from dotenv import load_dotenv

load_dotenv(override=True)

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

GROQ_MODEL = "llama-3.3-70b-versatile"


def extract_json(text: str) -> dict:
    """
    Agents sometimes wrap JSON in markdown fences or add extra words.
    This finds the first {...} block and parses it.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in agent output: {text[:200]}")
    return json.loads(match.group(0))


# ══════════════════════════════════════════════════════════════════════════════
# Base agent — every agent is: system message + LLM call + JSON parse
# ══════════════════════════════════════════════════════════════════════════════
class BaseAgent:
    """
    Concept 1 — one agent = one role = one system message.

    Unlike langchain-agent (which used bind_tools and a ReAct loop),
    these agents don't need tools — each one does a single LLM call.
    The intelligence is in the PIPELINE, not in one big agent.
    """

    name        = "base"
    system_text = ""

    def __init__(self, llm: ChatGroq):
        self.llm = llm

    def run(self, user_text: str) -> dict:
        messages = [
            SystemMessage(content=self.system_text),
            HumanMessage(content=user_text),
        ]
        response = self.llm.invoke(messages)
        return extract_json(response.content)


# ══════════════════════════════════════════════════════════════════════════════
# Agent 1 — Intake: raw message → structured lead data
# ══════════════════════════════════════════════════════════════════════════════
class IntakeAgent(BaseAgent):
    name = "intake"
    system_text = (
        "You are the Intake Agent for a premium personal training company in Dubai.\n"
        "Your ONLY job: read a raw lead message and extract structured data.\n\n"
        "Reply ONLY with JSON in exactly this format (no other text):\n"
        "{\n"
        '  "name": "person\'s name or null",\n'
        '  "goal": "their fitness goal or null",\n'
        '  "budget": "budget mentioned or null",\n'
        '  "timeline": "when they want results or null",\n'
        '  "contact": "phone/email if mentioned or null",\n'
        '  "location": "city/area if mentioned or null",\n'
        '  "notes": "anything else important"\n'
        "}\n\n"
        "If a field is not mentioned, use null. Never invent data."
    )


# ══════════════════════════════════════════════════════════════════════════════
# Agent 2 — Qualifier: structured data → HOT / WARM / COLD score
# ══════════════════════════════════════════════════════════════════════════════
class QualifierAgent(BaseAgent):
    name = "qualifier"
    system_text = (
        "You are the Qualifier Agent for a premium personal training company in Dubai.\n"
        "You receive structured lead data (JSON) from the Intake Agent.\n"
        "Your ONLY job: score the lead.\n\n"
        "Scoring rules:\n"
        "- HOT: clear goal + timeline + (budget or contact info). Ready to buy.\n"
        "- WARM: clear goal but missing timeline or budget. Interested, needs nurturing.\n"
        "- COLD: vague goal, no timeline, no budget. Just browsing.\n\n"
        "Reply ONLY with JSON in exactly this format:\n"
        "{\n"
        '  "score": "HOT" | "WARM" | "COLD",\n'
        '  "confidence": 0-100,\n'
        '  "reasoning": "one or two sentences explaining the score",\n'
        '  "missing_info": ["list of fields we still need to ask about"]\n'
        "}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Agent 3 — Responder: lead data + score → personalized reply email
# ══════════════════════════════════════════════════════════════════════════════
class ResponderAgent(BaseAgent):
    name = "responder"
    system_text = (
        "You are the Response Agent for a premium personal training company in Dubai.\n"
        "You receive lead data AND its qualification score.\n"
        "Your ONLY job: draft a short, personalized reply email.\n\n"
        "Tone rules by score:\n"
        "- HOT: enthusiastic, propose a specific next step (free consultation call).\n"
        "- WARM: friendly, answer their interest, ask ONE question to fill missing info.\n"
        "- COLD: polite and light, share a useful tip, invite them to reply when ready.\n\n"
        "Keep it under 120 words. Use their name if known.\n\n"
        "Reply ONLY with JSON in exactly this format:\n"
        "{\n"
        '  "subject": "email subject line",\n'
        '  "body": "the email text",\n'
        '  "next_action": "what the sales team should do next"\n'
        "}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Orchestrator — runs the pipeline: Intake → Qualifier → Responder
# ══════════════════════════════════════════════════════════════════════════════
class LeadPipeline:
    """
    Concept 4 — the Orchestrator.

    Plain Python, no LLM. It:
      1. Runs each agent in order
      2. Passes each agent's output to the next (Concept 2 — handoff)
      3. Records every step so the API can show the full trace
    """

    def __init__(self):
        api_key = os.environ.get("GROQ_API_KEY", "")
        if not api_key:
            raise ValueError("No Groq API key. Add GROQ_API_KEY to backend/.env")

        llm = ChatGroq(api_key=api_key, model=GROQ_MODEL, temperature=0)

        self.intake    = IntakeAgent(llm)
        self.qualifier = QualifierAgent(llm)
        self.responder = ResponderAgent(llm)

    def process(self, raw_message: str) -> dict:
        trace = []  # record of what each agent did — like Agent Thoughts

        # ── Step 1: Intake extracts structured data ──────────────────────────
        lead = self.intake.run(raw_message)
        trace.append({"agent": "intake", "output": lead})

        # ── Step 2: Qualifier scores it (handoff: lead JSON as input) ────────
        qualification = self.qualifier.run(
            f"Lead data from Intake Agent:\n{json.dumps(lead, indent=2)}"
        )
        trace.append({"agent": "qualifier", "output": qualification})

        # ── Step 3: Responder writes the email (handoff: lead + score) ───────
        email = self.responder.run(
            f"Lead data:\n{json.dumps(lead, indent=2)}\n\n"
            f"Qualification:\n{json.dumps(qualification, indent=2)}"
        )
        trace.append({"agent": "responder", "output": email})

        return {
            "lead"         : lead,
            "qualification": qualification,
            "email"        : email,
            "trace"        : trace,
        }
