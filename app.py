"""
app.py — MOVYA Attendance Intelligence — Flask Web App
Run: python app.py   →   http://localhost:5000

Drop this single file next to rag_engine.py, metadata.pkl, tfidf_index.pkl.
No templates/ folder required — HTML is embedded below.
"""
from __future__ import annotations
import json, os, pickle, time
from threading import Lock
from flask import Flask, jsonify, request, Response

app = Flask(__name__)
_SETTINGS_FILE = "settings.json"
_SETTINGS_DEFAULTS = {
    "show_context": True, "use_memory": True,
    "k_retrieve": 50, "k_rerank": 20, "max_context_len": 8000,
}
_engine      = None
_engine_lock = Lock()
_init_error  = None


def _load_settings():
    cfg = dict(_SETTINGS_DEFAULTS)
    try:
        if os.path.exists(_SETTINGS_FILE):
            with open(_SETTINGS_FILE) as f: cfg.update(json.load(f))
    except Exception: pass
    return cfg

def _save_settings(cfg):
    with open(_SETTINGS_FILE, "w") as f: json.dump(cfg, f, indent=2)

def _get_engine():
    global _engine, _init_error
    if _engine is not None: return _engine, None
    with _engine_lock:
        if _engine is not None: return _engine, None
        try:
            from rag_engine import RAGEngine
            _engine = RAGEngine()
            _init_error = None
        except Exception as exc:
            _init_error = str(exc)
            return None, _init_error
    return _engine, None

if os.path.exists("metadata.pkl"):
    _get_engine()


# ── inline HTML (no templates/ folder needed) ─────────────────────────────────

_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>MOVYA Attendance Intelligence</title>
<style>
:root{--primary:#1a73e8;--primary-dark:#1557b0;--bg:#f8f9fb;--sidebar:#ffffff;--border:#e0e4ea;--text:#1e293b;--muted:#64748b;--success:#16a34a;--warning:#d97706;--error:#dc2626;--radius:12px;--shadow:0 1px 4px rgba(0,0,0,.08)}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:var(--bg);color:var(--text);display:flex;height:100vh;overflow:hidden}
.sidebar{width:272px;background:var(--sidebar);border-right:1px solid var(--border);display:flex;flex-direction:column;flex-shrink:0;overflow-y:auto}
.sb-head{padding:18px 16px 14px;background:linear-gradient(135deg,#1a73e8,#4f8fef);border-bottom:1px solid var(--border)}
.sb-head h1{font-size:1.05rem;font-weight:700;color:#fff}.sb-head p{font-size:.72rem;color:rgba(255,255,255,.8);margin-top:2px}
.sb-sec{padding:12px 14px;border-bottom:1px solid var(--border)}
.sb-sec h3{font-size:.68rem;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.07em;margin-bottom:9px}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:5px;flex-shrink:0}
.dot.ok{background:var(--success)}.dot.warn{background:var(--warning)}.dot.err{background:var(--error)}
.srow{display:flex;align-items:center;font-size:.8rem;margin-bottom:4px}
.nav-btn{width:100%;background:none;border:none;text-align:left;padding:8px 10px;border-radius:8px;cursor:pointer;font-size:.83rem;color:var(--muted);transition:all .15s;display:flex;align-items:center;gap:7px;margin-bottom:2px}
.nav-btn:hover,.nav-btn.active{background:#eff6ff;color:var(--primary)}
.stat-row{display:flex;justify-content:space-between;font-size:.78rem;padding:4px 0;border-bottom:1px solid var(--border)}
.stat-row:last-child{border:none}.stat-k{color:var(--muted)}.stat-v{font-weight:600}
.tog-row{display:flex;align-items:center;justify-content:space-between;margin-bottom:9px;font-size:.81rem}
.toggle{position:relative;display:inline-block;width:34px;height:18px}
.toggle input{opacity:0;width:0;height:0}
.sl{position:absolute;inset:0;background:#cbd5e1;border-radius:18px;cursor:pointer;transition:.2s}
.sl:before{content:"";position:absolute;width:12px;height:12px;left:3px;bottom:3px;background:#fff;border-radius:50%;transition:.2s}
input:checked+.sl{background:var(--primary)}input:checked+.sl:before{transform:translateX(16px)}
.main{flex:1;display:flex;flex-direction:column;overflow:hidden}
.tab-bar{display:flex;background:var(--sidebar);border-bottom:1px solid var(--border);padding:0 18px;flex-shrink:0}
.tab{padding:11px 18px;cursor:pointer;font-size:.85rem;font-weight:500;color:var(--muted);border-bottom:2px solid transparent;transition:all .15s;white-space:nowrap}
.tab:hover{color:var(--primary)}.tab.active{color:var(--primary);border-bottom-color:var(--primary)}
#view-chat{display:flex;flex-direction:column;flex:1;overflow:hidden}
.qbtns{padding:10px 18px;background:var(--sidebar);border-bottom:1px solid var(--border);display:flex;gap:7px;flex-wrap:wrap;flex-shrink:0}
.qbtn{padding:5px 13px;border-radius:20px;border:1px solid var(--border);background:#fff;font-size:.77rem;cursor:pointer;color:var(--muted);transition:all .15s;white-space:nowrap}
.qbtn:hover{background:var(--primary);color:#fff;border-color:var(--primary)}
.msgs{flex:1;overflow-y:auto;padding:18px;display:flex;flex-direction:column;gap:14px}
.msg{display:flex;gap:9px;max-width:88%;animation:fi .2s}
.msg.user{align-self:flex-end;flex-direction:row-reverse}.msg.ai{align-self:flex-start}
@keyframes fi{from{opacity:0;transform:translateY(5px)}to{opacity:1}}
.av{width:32px;height:32px;border-radius:50%;flex-shrink:0;display:flex;align-items:center;justify-content:center;font-size:.95rem}
.msg.user .av{background:var(--primary);color:#fff}.msg.ai .av{background:#e2e8f0}
.bub{padding:9px 14px;border-radius:var(--radius);line-height:1.55;font-size:.86rem;box-shadow:var(--shadow);word-break:break-word}
.msg.user .bub{background:var(--primary);color:#fff;border-bottom-right-radius:3px}
.msg.ai   .bub{background:#fff;border-bottom-left-radius:3px}
.mmeta{font-size:.7rem;color:var(--muted);margin-top:3px}
.ctx-tog{font-size:.73rem;color:var(--primary);cursor:pointer;margin-top:5px;user-select:none}
.ctx-pan{background:#f8f9fb;border-radius:7px;padding:9px;margin-top:5px;font-size:.74rem;color:var(--muted);line-height:1.5;display:none}
.ctx-pan.open{display:block}
.mbadge{display:inline-flex;align-items:center;gap:3px;font-size:.72rem;background:#eff6ff;color:var(--primary);border-radius:12px;padding:2px 8px;margin-top:5px;border:1px solid #bfdbfe}
.typing{display:flex;align-items:center;gap:5px;padding:9px 13px;background:#fff;border-radius:var(--radius);box-shadow:var(--shadow)}
.td{width:6px;height:6px;border-radius:50%;background:var(--primary);animation:pu 1.2s ease-in-out infinite}
.td:nth-child(2){animation-delay:.2s}.td:nth-child(3){animation-delay:.4s}
@keyframes pu{0%,80%,100%{transform:scale(.6);opacity:.4}40%{transform:scale(1);opacity:1}}
.inp-row{padding:12px 18px;background:var(--sidebar);border-top:1px solid var(--border);display:flex;gap:9px;align-items:flex-end;flex-shrink:0}
#chat-input{flex:1;border:1.5px solid var(--border);border-radius:22px;padding:9px 16px;font-size:.88rem;resize:none;max-height:110px;outline:none;font-family:inherit;line-height:1.4;transition:border-color .15s}
#chat-input:focus{border-color:var(--primary)}
.sbtn{width:40px;height:40px;border-radius:50%;background:var(--primary);border:none;color:#fff;font-size:1rem;cursor:pointer;display:flex;align-items:center;justify-content:center;transition:background .15s;flex-shrink:0}
.sbtn:hover{background:var(--primary-dark)}.sbtn:disabled{background:#94a3b8;cursor:not-allowed}
#view-analytics{display:none;flex:1;overflow-y:auto;padding:22px}
#view-info{display:none;flex:1;overflow-y:auto;padding:22px}
.ag{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:13px;margin-bottom:22px}
.mc{background:#fff;border-radius:var(--radius);padding:16px;box-shadow:var(--shadow);border-left:4px solid var(--primary)}
.ml{font-size:.72rem;color:var(--muted);text-transform:uppercase;letter-spacing:.05em;margin-bottom:5px}
.mv{font-size:1.7rem;font-weight:700}
.cc{background:#fff;border-radius:var(--radius);padding:18px;box-shadow:var(--shadow);margin-bottom:18px}
.ct{font-size:.92rem;font-weight:600;margin-bottom:14px}
.bc{display:flex;flex-direction:column;gap:7px}
.br{display:flex;align-items:center;gap:9px}
.bl{width:140px;font-size:.78rem;color:var(--muted);text-align:right;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;flex-shrink:0}
.bw{flex:1;background:#f1f5f9;border-radius:5px;height:20px}
.bf{height:100%;border-radius:5px;background:linear-gradient(90deg,var(--primary),#4f8fef);display:flex;align-items:center;padding-left:7px;transition:width .6s}
.bv{font-size:.73rem;color:#fff;font-weight:600;white-space:nowrap}
.pg{display:flex;flex-wrap:wrap;gap:9px}
.pi{display:flex;align-items:center;gap:7px}
.pd{width:11px;height:11px;border-radius:3px;flex-shrink:0}
.pt{font-size:.8rem}
.ig{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px}
.ic{background:#fff;border-radius:var(--radius);padding:16px;box-shadow:var(--shadow)}
.ic h3{font-size:.87rem;font-weight:600;margin-bottom:11px}
.ir{display:flex;justify-content:space-between;font-size:.8rem;padding:5px 0;border-bottom:1px solid var(--border)}
.ir:last-child{border:none}.ik{color:var(--muted)}.iv{font-weight:500;text-align:right;max-width:58%;word-break:break-all}
.eq{background:#fff;border-radius:var(--radius);padding:16px;box-shadow:var(--shadow);margin-top:14px}
.eq h3{font-size:.87rem;font-weight:600;margin-bottom:10px}
.eq-q{display:inline-block;margin:3px;padding:4px 11px;border-radius:18px;background:#eff6ff;color:var(--primary);font-size:.78rem;cursor:pointer;border:1px solid #bfdbfe;transition:all .15s}
.eq-q:hover{background:var(--primary);color:#fff}
::-webkit-scrollbar{width:5px}::-webkit-scrollbar-track{background:transparent}::-webkit-scrollbar-thumb{background:#cbd5e1;border-radius:3px}
.sep{text-align:center;font-size:.72rem;color:var(--muted);padding:5px 0}
</style>
</head>
<body>
<aside class="sidebar">
  <div class="sb-head"><h1>🤖 MOVYA</h1><p>Attendance Intelligence v2.0</p></div>

  <div class="sb-sec">
    <h3>Status</h3>
    <div class="srow" id="eng-status"><span class="dot warn"></span><span>Loading…</span></div>
    <div class="srow" id="idx-status"><span class="dot warn"></span><span>Checking…</span></div>
    <div id="eng-err" style="font-size:.73rem;color:var(--error);margin-top:5px;display:none"></div>
  </div>

  <div class="sb-sec" id="stats-section" style="display:none">
    <h3>Index Stats</h3>
    <div id="stats-rows"></div>
  </div>

  <div class="sb-sec">
    <h3>Settings</h3>
    <div class="tog-row"><label>Conversation Memory</label>
      <label class="toggle"><input type="checkbox" id="tog-memory" checked onchange="saveSetting('use_memory',this.checked)"><span class="sl"></span></label></div>
    <div class="tog-row"><label>Show Context</label>
      <label class="toggle"><input type="checkbox" id="tog-context" checked onchange="saveSetting('show_context',this.checked)"><span class="sl"></span></label></div>
    <div style="font-size:.78rem;color:var(--muted);margin-top:2px">
      K retrieve: <input type="number" id="k-retrieve" value="50" min="10" max="150" style="width:50px;padding:2px 4px;border:1px solid var(--border);border-radius:4px;font-size:.78rem" onchange="saveSetting('k_retrieve',parseInt(this.value))">
    </div>
  </div>

  <div class="sb-sec">
    <h3>Navigation</h3>
    <button class="nav-btn active" id="nav-chat"      onclick="switchTab('chat')">     <span>💬</span> Chat Assistant</button>
    <button class="nav-btn"        id="nav-analytics" onclick="switchTab('analytics')"><span>📈</span> Analytics</button>
    <button class="nav-btn"        id="nav-info"      onclick="switchTab('info')">     <span>ℹ️</span> System Info</button>
  </div>

  <div class="sb-sec" style="margin-top:auto">
    <button class="nav-btn" onclick="clearMemory()" style="color:var(--warning)"><span>🧠</span> Clear Memory</button>
    <button class="nav-btn" onclick="clearChat()"   style="color:var(--error)">  <span>🗑️</span> Clear Chat</button>
  </div>
</aside>

<main class="main">
  <!-- CHAT -->
  <div id="view-chat">
    <div class="qbtns">
      <button class="qbtn" onclick="sendQuick(this)">📋 Today's Attendance</button>
      <button class="qbtn" onclick="sendQuick(this)">🏖️ Pending Leaves</button>
      <button class="qbtn" onclick="sendQuick(this)">👥 Active Employees</button>
      <button class="qbtn" onclick="sendQuick(this)">⏱️ Most Hours Worked</button>
      <button class="qbtn" onclick="sendQuick(this)">📊 Leave Statistics</button>
    </div>
    <div class="msgs" id="chat-messages">
      <div class="msg ai">
        <div class="av">🤖</div>
        <div><div class="bub">👋 Hi! I'm MOVYA, your attendance intelligence assistant.<br><br>Ask about employee attendance, leaves, working hours, or user profiles. I remember context — ask about someone, then follow up with <em>"what's his email?"</em> or <em>"show her leaves"</em>.</div></div>
      </div>
    </div>
    <div class="inp-row">
      <textarea id="chat-input" rows="1" placeholder="Ask about attendance, leaves, users…" onkeydown="handleKey(event)" oninput="autoResize(this)"></textarea>
      <button class="sbtn" id="send-btn" onclick="sendMessage()">➤</button>
    </div>
  </div>

  <!-- ANALYTICS -->
  <div id="view-analytics">
    <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:18px">
      <h2 style="font-size:1.15rem;font-weight:700">📈 Analytics Dashboard</h2>
      <button onclick="loadAnalytics()" style="padding:7px 16px;background:var(--primary);color:#fff;border:none;border-radius:8px;cursor:pointer;font-size:.82rem">↻ Refresh</button>
    </div>
    <div class="ag" id="a-metrics"></div>
    <div id="a-charts"></div>
  </div>

  <!-- INFO -->
  <div id="view-info">
    <h2 style="font-size:1.15rem;font-weight:700;margin-bottom:18px">ℹ️ System Information</h2>
    <div class="ig" id="info-grid"></div>
    <div class="eq">
      <h3>💡 Example Queries — click to try</h3>
      <span class="eq-q" onclick="tryEx(this)">Who is Yash Parmar?</span>
      <span class="eq-q" onclick="tryEx(this)">What's his email?</span>
      <span class="eq-q" onclick="tryEx(this)">Show Yash's attendance on 13/02/2026</span>
      <span class="eq-q" onclick="tryEx(this)">How many hours did he work?</span>
      <span class="eq-q" onclick="tryEx(this)">List all active employees</span>
      <span class="eq-q" onclick="tryEx(this)">Show all pending leave requests</span>
      <span class="eq-q" onclick="tryEx(this)">Who worked the most hours?</span>
      <span class="eq-q" onclick="tryEx(this)">Who has the most leaves?</span>
      <span class="eq-q" onclick="tryEx(this)">Average working hours</span>
      <span class="eq-q" onclick="tryEx(this)">Show today's attendance</span>
    </div>
  </div>
</main>

<script>
const QUICK = {
  "📋 Today's Attendance":  "Show me today's attendance summary",
  "🏖️ Pending Leaves":      "Show all pending leave requests",
  "👥 Active Employees":    "List all active employees",
  "⏱️ Most Hours Worked":   "Who worked the most hours?",
  "📊 Leave Statistics":    "Who has the most leaves?",
};
let sending = false;

// ── init status ──────────────────────────────────────────────────────────────
async function initStatus() {
  try {
    const d = await (await fetch('/api/status')).json();
    const es = document.getElementById('eng-status');
    const is = document.getElementById('idx-status');
    const ee = document.getElementById('eng-err');
    if (d.engine_ready) {
      es.innerHTML = '<span class="dot ok"></span><span>RAG Engine Ready</span>';
    } else {
      es.innerHTML = '<span class="dot err"></span><span>Engine Not Ready</span>';
      if (d.engine_error) { ee.textContent = d.engine_error; ee.style.display='block'; }
    }
    if (d.metadata_exists) {
      is.innerHTML = '<span class="dot ok"></span><span>Index Available</span>';
    } else {
      is.innerHTML = '<span class="dot warn"></span><span>No Index — run ingest.py</span>';
    }
    const s = d.ingestion_stats;
    if (s && s.total_documents) {
      document.getElementById('stats-section').style.display = 'block';
      document.getElementById('stats-rows').innerHTML = [
        ['Total docs', s.total_documents],
        ['Users',      s.users],
        ['Attendance', s.attendances],
        ['Leaves',     s.leaves],
        ['Last run',   (s.ingestion_timestamp||'').substring(0,10)],
        ['Model',      s.model||'N/A'],
      ].map(([k,v])=>`<div class="stat-row"><span class="stat-k">${k}</span><span class="stat-v">${v}</span></div>`).join('');
    }
    // Sync settings toggles
    const cfg = await (await fetch('/api/settings')).json();
    document.getElementById('tog-memory').checked  = !!cfg.use_memory;
    document.getElementById('tog-context').checked = !!cfg.show_context;
    document.getElementById('k-retrieve').value    = cfg.k_retrieve || 50;
    // Populate info grid
    buildInfoGrid(d, s);
  } catch(e) { console.warn('status', e); }
}

function buildInfoGrid(d, s) {
  const eg = [
    ['Status',      d.engine_ready ? '✅ Ready' : '❌ Not Ready'],
    ['Total Docs',  d.engine_stats?.total_documents ?? '—'],
    ['Vocab Size',  d.engine_stats?.embedding_dimension ?? '—'],
    ['Reranking',   d.engine_stats?.reranking_enabled ? '✅ On' : 'Off'],
  ];
  const sg = s ? [
    ['Timestamp',   (s.ingestion_timestamp||'').substring(0,16)],
    ['Duration',    (s.duration_seconds||0)+'s'],
    ['Total Docs',  s.total_documents||'—'],
    ['Model',       s.model||'—'],
    ['Emb Dim',     s.embedding_dimension||'—'],
  ] : [['','Run python ingest.py to populate']];
  const tk = [
    ['Retrieval',      'TF-IDF + Cosine Similarity'],
    ['Reranking',      'Keyword Boost'],
    ['Generation',     'Structured Extractor'],
    ['Database',       'MongoDB'],
    ['Web Framework',  'Flask 3.x'],
  ];
  document.getElementById('info-grid').innerHTML = [
    card('🔧 Engine',    eg),
    card('📦 Ingestion', sg),
    card('⚙️ Tech Stack', tk),
  ].join('');
}
function card(title, rows) {
  return `<div class="ic"><h3>${title}</h3>${rows.map(([k,v])=>`<div class="ir"><span class="ik">${k}</span><span class="iv">${v}</span></div>`).join('')}</div>`;
}

// ── tab switching ────────────────────────────────────────────────────────────
function switchTab(tab) {
  ['chat','analytics','info'].forEach(t => {
    document.getElementById('view-'+t).style.display = t===tab ? (t==='chat'?'flex':'block') : 'none';
    document.getElementById('nav-'+t).classList.toggle('active', t===tab);
  });
  if (tab==='analytics') loadAnalytics();
}

// ── send message ─────────────────────────────────────────────────────────────
function handleKey(e) { if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();sendMessage();} }
function autoResize(el) { el.style.height='auto'; el.style.height=Math.min(el.scrollHeight,110)+'px'; }
function sendQuick(btn) { const q=QUICK[btn.textContent.trim()]||btn.textContent.trim(); document.getElementById('chat-input').value=q; sendMessage(); }
function tryEx(el) { switchTab('chat'); document.getElementById('chat-input').value=el.textContent; sendMessage(); }

async function sendMessage() {
  if (sending) return;
  const inp = document.getElementById('chat-input');
  const msg = inp.value.trim();
  if (!msg) return;
  sending=true; inp.value=''; inp.style.height='auto';
  document.getElementById('send-btn').disabled=true;
  appendMsg('user', msg);
  const ty = appendTyping();
  try {
    const res  = await fetch('/api/query',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:msg})});
    const data = await res.json();
    ty.remove();
    if (data.error) appendMsg('ai','❌ '+data.error);
    else appendMsg('ai', data.answer, data.context, data.elapsed, data.memory_person);
  } catch(e) { ty.remove(); appendMsg('ai','❌ Network error — is the server running?'); }
  sending=false; document.getElementById('send-btn').disabled=false; inp.focus();
}

function appendMsg(role, text, ctx, elapsed, memPerson) {
  const wrap = document.getElementById('chat-messages');
  const div  = document.createElement('div');
  div.className = 'msg '+role;
  const av = document.createElement('div'); av.className='av'; av.textContent=role==='user'?'👤':'🤖';
  const body = document.createElement('div');
  const bub  = document.createElement('div'); bub.className='bub'; bub.innerHTML=fmt(text); body.appendChild(bub);
  if (role==='ai') {
    if (elapsed) { const m=document.createElement('div'); m.className='mmeta'; m.textContent=`⏱ ${elapsed}s`; body.appendChild(m); }
    if (memPerson) { const b=document.createElement('div'); b.className='mbadge'; b.innerHTML=`💭 Remembering: <strong>${memPerson}</strong>`; body.appendChild(b); }
    if (ctx&&ctx.length) {
      const tog=document.createElement('div'); tog.className='ctx-tog'; tog.textContent=`🔍 Show ${ctx.length} sources`;
      const pan=document.createElement('div'); pan.className='ctx-pan';
      ctx.forEach((c,i)=>{ const p=document.createElement('p'); p.style.marginBottom='5px'; p.innerHTML=`<b>${i+1}.</b> ${esc(c.substring(0,200))}${c.length>200?'…':''}`; pan.appendChild(p); });
      tog.onclick=()=>{ pan.classList.toggle('open'); tog.textContent=pan.classList.contains('open')?`▲ Hide sources`:`🔍 Show ${ctx.length} sources`; };
      body.appendChild(tog); body.appendChild(pan);
    }
  }
  div.appendChild(av); div.appendChild(body);
  wrap.appendChild(div); wrap.scrollTop=wrap.scrollHeight; return div;
}

function appendTyping() {
  const wrap=document.getElementById('chat-messages');
  const div=document.createElement('div'); div.className='msg ai';
  div.innerHTML='<div class="av">🤖</div><div><div class="typing"><div class="td"></div><div class="td"></div><div class="td"></div></div></div>';
  wrap.appendChild(div); wrap.scrollTop=wrap.scrollHeight; return div;
}

function fmt(t) {
  let s=esc(t);
  s=s.replace(/\*\*(.+?)\*\*/g,'<strong>$1</strong>');
  s=s.replace(/^• (.+)$/gm,'<div style="display:flex;gap:5px;margin:2px 0"><span>•</span><span>$1</span></div>');
  s=s.replace(/\n/g,'<br>'); return s;
}
function esc(t){ return t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }

// ── controls ─────────────────────────────────────────────────────────────────
async function clearMemory() {
  await fetch('/api/clear_memory',{method:'POST'});
  const sep=document.createElement('div'); sep.className='sep'; sep.textContent='— Memory cleared —';
  const w=document.getElementById('chat-messages'); w.appendChild(sep); w.scrollTop=w.scrollHeight;
}
function clearChat() {
  document.getElementById('chat-messages').innerHTML=''; clearMemory();
}
async function saveSetting(k,v) { await fetch('/api/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({[k]:v})}); }

// ── analytics ────────────────────────────────────────────────────────────────
async function loadAnalytics() {
  const mc=document.getElementById('a-metrics'); const cc=document.getElementById('a-charts');
  mc.innerHTML='<div style="color:var(--muted);font-size:.83rem">Loading…</div>'; cc.innerHTML='';
  try {
    const d=await (await fetch('/api/analytics')).json();
    if(d.error){mc.innerHTML=`<div style="color:var(--error)">${d.error}</div>`;return;}
    mc.innerHTML=[
      ['👥 Total Users',        d.total_users],
      ['📅 Attendance Records', d.total_attendances],
      ['🏖️ Leave Requests',     d.total_leaves],
    ].map(([l,v])=>`<div class="mc"><div class="ml">${l}</div><div class="mv">${v}</div></div>`).join('');

    if(d.status_counts&&Object.keys(d.status_counts).length){
      cc.innerHTML+=barChart('📅 Attendance by Status', d.status_counts, 'linear-gradient(90deg,var(--primary),#4f8fef)');
    }
    if(d.top_hours&&d.top_hours.length){
      const obj={}; d.top_hours.forEach(x=>obj[x.name]=x.hours);
      cc.innerHTML+=barChart('⏱️ Top 5 by Total Hours', obj, 'linear-gradient(90deg,#16a34a,#4ade80)');
    }
    if(d.leave_type&&Object.keys(d.leave_type).length){
      const cols=['#3b82f6','#10b981','#f59e0b','#ef4444','#8b5cf6','#06b6d4'];
      const ents=Object.entries(d.leave_type).sort((a,b)=>b[1]-a[1]);
      const tot=ents.reduce((s,[,v])=>s+v,0);
      const pills=ents.map(([k,v],i)=>`<div class="pi"><div class="pd" style="background:${cols[i%cols.length]}"></div><div class="pt">${esc(k)}: <b>${v}</b> (${Math.round(v/tot*100)}%)</div></div>`).join('');
      cc.innerHTML+=`<div class="cc"><div class="ct">🏖️ Leave Requests by Type</div><div class="pg">${pills}</div></div>`;
    }
    if(d.leave_status&&Object.keys(d.leave_status).length){
      const scol={'approved':'#16a34a','rejected':'#dc2626','pending':'#d97706'};
      const ents=Object.entries(d.leave_status).sort((a,b)=>b[1]-a[1]);
      const maxV=Math.max(...ents.map(([,v])=>v));
      const bars=ents.map(([k,v])=>`<div class="br"><div class="bl">${esc(k)}</div><div class="bw"><div class="bf" style="width:${Math.max(4,v/maxV*100)}%;background:${scol[k.toLowerCase()]||'var(--primary)'}"><span class="bv">${v}</span></div></div></div>`).join('');
      cc.innerHTML+=`<div class="cc"><div class="ct">📋 Leave by Status</div><div class="bc">${bars}</div></div>`;
    }
  } catch(e){mc.innerHTML=`<div style="color:var(--error)">Error: ${e.message}</div>`;}
}

function barChart(title, obj, grad) {
  const ents=Object.entries(obj).sort((a,b)=>b[1]-a[1]);
  const maxV=Math.max(...ents.map(([,v])=>+v));
  const bars=ents.map(([k,v])=>`<div class="br"><div class="bl">${esc(String(k))}</div><div class="bw"><div class="bf" style="width:${Math.max(4,(+v)/maxV*100)}%;background:${grad}"><span class="bv">${v}</span></div></div></div>`).join('');
  return `<div class="cc"><div class="ct">${title}</div><div class="bc">${bars}</div></div>`;
}

// ── boot ──────────────────────────────────────────────────────────────────────
initStatus();
document.getElementById('chat-input').focus();
</script>
</body>
</html>"""


# ── routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return Response(_HTML, mimetype="text/html")


@app.route("/api/query", methods=["POST"])
def api_query():
    data     = request.get_json(force=True)
    user_msg = (data.get("message") or "").strip()
    cfg      = _load_settings()
    if not user_msg: return jsonify({"error": "Empty query"}), 400
    engine, err = _get_engine()
    if engine is None: return jsonify({"error": f"RAG Engine not ready: {err}"}), 503
    try:
        t0 = time.time()
        answer, context = engine.query(
            user_msg,
            k        = int(cfg.get("k_retrieve", 50)),
            rerank_k = int(cfg.get("k_rerank",   20)),
            use_conversation_context=bool(cfg.get("use_memory", True)),
        )
        return jsonify({
            "answer":        answer,
            "context":       context if cfg.get("show_context") else [],
            "elapsed":       round(time.time() - t0, 2),
            "memory_person": engine.context_entities.get("last_mentioned_person"),
            "history_count": len(engine.conversation_history),
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/clear_memory", methods=["POST"])
def api_clear_memory():
    engine, _ = _get_engine()
    if engine: engine.clear_conversation_history()
    return jsonify({"ok": True})


@app.route("/api/settings", methods=["GET", "POST"])
def api_settings():
    if request.method == "GET": return jsonify(_load_settings())
    cfg = _load_settings()
    cfg.update(request.get_json(force=True))
    _save_settings(cfg)
    return jsonify({"ok": True, "settings": cfg})


@app.route("/api/status")
def api_status():
    engine, err = _get_engine()
    stats = {}
    if os.path.exists("ingestion_stats.json"):
        with open("ingestion_stats.json") as f: stats = json.load(f)
    return jsonify({
        "engine_ready":    engine is not None,
        "engine_error":    err,
        "engine_stats":    engine.get_statistics() if engine else {},
        "ingestion_stats": stats,
        "index_exists":    os.path.exists("faiss_index.bin"),
        "metadata_exists": os.path.exists("metadata.pkl"),
    })


@app.route("/api/analytics")
def api_analytics():
    if not os.path.exists("metadata.pkl"):
        return jsonify({"error": "metadata.pkl not found — run ingest.py first"}), 503
    try:
        with open("metadata.pkl", "rb") as f: all_docs, _ = pickle.load(f)
        def _parse(doc):
            r = {}; parts = [p.strip() for p in doc.split(" | ")]
            if parts: r["_type"] = parts[0]
            for p in parts[1:]:
                if ": " in p: k, v = p.split(": ", 1); r[k.strip()] = v.strip()
            return r
        parsed = [_parse(d) for d in all_docs]
        atts   = [d for d in parsed if d.get("_type") == "Attendance Record" and d.get("Employee","?") not in ("?","Unknown")]
        leaves = [d for d in parsed if d.get("_type") == "Leave Request"     and d.get("Employee","?") not in ("?","Unknown")]
        users  = [d for d in parsed if d.get("_type") == "User Profile"]
        sc: dict = {}
        for a in atts: s = a.get("Status","unknown"); sc[s] = sc.get(s,0)+1
        ls: dict = {}; lt: dict = {}
        for lv in leaves:
            s = lv.get("Status","unknown"); t = lv.get("Leave Type","unknown")
            ls[s] = ls.get(s,0)+1; lt[t] = lt.get(t,0)+1
        by: dict = {}
        for a in atts:
            try: emp=a.get("Employee","?"); h=float(a.get("Total Working Hours","0") or 0); by[emp]=by.get(emp,0)+h
            except Exception: pass
        top = sorted(by.items(), key=lambda x: x[1], reverse=True)[:5]
        return jsonify({
            "total_users": len(users), "total_attendances": len(atts), "total_leaves": len(leaves),
            "status_counts": sc, "leave_status": ls, "leave_type": lt,
            "top_hours": [{"name": n, "hours": round(h,1)} for n,h in top],
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  MOVYA Attendance Intelligence")
    print("  Open:  http://localhost:5000")
    print("  Stop:  Ctrl+C")
    print("="*60 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False)