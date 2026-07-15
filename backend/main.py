"""
FastAPI server for the Multi-Agent Lead Qualification System.
Serves a built-in test UI at / and the API at /qualify.
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agents import LeadPipeline

app = FastAPI(title="Multi-Agent Lead Qualifier")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = LeadPipeline()


class LeadRequest(BaseModel):
    message: str


@app.post("/qualify")
def qualify(req: LeadRequest):
    """Run the full pipeline: Intake → Qualifier → Responder."""
    if not req.message.strip():
        raise HTTPException(400, "Message cannot be empty.")
    try:
        return pipeline.process(req.message)
    except Exception as e:
        raise HTTPException(500, f"Pipeline error: {e}")


@app.get("/health")
def health():
    return {"status": "ok"}


# ── Built-in test UI ────────────────────────────────────────────────────────────
TEST_UI = """<!DOCTYPE html>
<html>
<head>
<title>Multi-Agent Lead Qualifier</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { --bg:#0f1117; --card:#1a1e33; --border:#2a2f45; --text:#e2e6f0;
          --muted:#7a82a0; --accent:#7c6fff; --green:#3ecf8e; --amber:#f5a623; --red:#f56565; }
  * { box-sizing:border-box; margin:0; padding:0; font-family:system-ui,sans-serif; }
  body { background:var(--bg); color:var(--text); padding:32px 20px; }
  .wrap { max-width:760px; margin:0 auto; }
  h1 { font-size:22px; margin-bottom:4px; }
  .sub { color:var(--muted); font-size:13px; margin-bottom:24px; }
  textarea { width:100%; height:110px; background:var(--card); border:1px solid var(--border);
             border-radius:10px; color:var(--text); padding:14px; font-size:14px; resize:vertical; }
  button { margin-top:12px; background:var(--accent); border:none; color:#fff; font-weight:600;
           padding:11px 26px; border-radius:8px; font-size:14px; cursor:pointer; }
  button:disabled { opacity:.4; }
  .samples { display:flex; gap:8px; flex-wrap:wrap; margin-top:10px; }
  .chip { font-size:12px; background:var(--card); border:1px solid var(--border); color:var(--muted);
          border-radius:16px; padding:5px 12px; cursor:pointer; }
  .chip:hover { color:var(--text); border-color:var(--accent); }
  .agent-card { background:var(--card); border:1px solid var(--border); border-radius:12px;
                padding:16px; margin-top:16px; }
  .agent-head { font-size:13px; font-weight:700; margin-bottom:10px; }
  pre { font-size:12px; color:var(--muted); white-space:pre-wrap; line-height:1.6;
        font-family:ui-monospace,monospace; }
  .score { display:inline-block; padding:3px 12px; border-radius:6px; font-weight:700; font-size:13px; }
  .HOT   { background:#2e0f0f; color:var(--red); }
  .WARM  { background:#2e1f05; color:var(--amber); }
  .COLD  { background:#0f1f3a; color:#60a5fa; }
  .email-body { background:#12152a; border-radius:8px; padding:14px; margin-top:8px;
                font-size:13px; line-height:1.7; white-space:pre-wrap; }
  .loading { color:var(--muted); font-size:13px; margin-top:16px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>🤝 Multi-Agent Lead Qualifier</h1>
  <div class="sub">Intake Agent → Qualifier Agent → Responder Agent</div>

  <textarea id="msg" placeholder="Paste a lead message here..."></textarea>
  <div class="samples">
    <span class="chip" onclick="fill(0)">Hot lead sample</span>
    <span class="chip" onclick="fill(1)">Warm lead sample</span>
    <span class="chip" onclick="fill(2)">Cold lead sample</span>
  </div>
  <button id="btn" onclick="run()">Qualify Lead</button>

  <div id="out"></div>
</div>

<script>
const samples = [
  "Hi, I'm Sarah. I want to lose 10kg before my wedding in June. I live in Dubai Marina and my budget is around 5000 AED per month. You can reach me at sarah@email.com",
  "Hello, I've been thinking about getting a personal trainer to build some muscle. What are your packages like?",
  "how much"
];
function fill(i){ document.getElementById('msg').value = samples[i]; }

async function run(){
  const msg = document.getElementById('msg').value.trim();
  if(!msg) return;
  const btn = document.getElementById('btn');
  const out = document.getElementById('out');
  btn.disabled = true;
  out.innerHTML = '<div class="loading">⏳ Running 3 agents...</div>';
  try{
    const res = await fetch('/qualify', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({message: msg})
    });
    const data = await res.json();
    if(!res.ok) throw new Error(data.detail || 'Server error');
    render(data);
  }catch(e){
    out.innerHTML = '<div class="agent-card" style="border-color:var(--red)"><pre>'+e+'</pre></div>';
  }finally{
    btn.disabled = false;
  }
}

function render(d){
  const q = d.qualification;
  document.getElementById('out').innerHTML = `
    <div class="agent-card">
      <div class="agent-head">🕵️ Agent 1 — Intake <span style="color:var(--muted);font-weight:400">extracted lead data</span></div>
      <pre>${JSON.stringify(d.lead, null, 2)}</pre>
    </div>
    <div class="agent-card">
      <div class="agent-head">⚖️ Agent 2 — Qualifier
        <span class="score ${q.score}">${q.score}</span>
        <span style="color:var(--muted);font-weight:400">${q.confidence}% confidence</span>
      </div>
      <pre>${q.reasoning}</pre>
      ${q.missing_info && q.missing_info.length ? '<pre style="margin-top:8px">Missing: '+q.missing_info.join(', ')+'</pre>' : ''}
    </div>
    <div class="agent-card">
      <div class="agent-head">✉️ Agent 3 — Responder <span style="color:var(--muted);font-weight:400">drafted reply</span></div>
      <pre><b style="color:var(--text)">Subject:</b> ${d.email.subject}</pre>
      <div class="email-body">${d.email.body}</div>
      <pre style="margin-top:10px"><b style="color:var(--text)">Next action:</b> ${d.email.next_action}</pre>
    </div>`;
}
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def test_ui():
    return TEST_UI
