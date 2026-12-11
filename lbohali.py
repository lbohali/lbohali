import argparse
import hashlib
import json
import os
import re
import sqlite3
import time
from typing import Any, Dict, List

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
import uvicorn

CONFIG_PATH = "lbohali_config.json"

STOP_WORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "what", "when",
    "where", "which", "who", "whom", "whose", "why", "how", "look", "back", "only",
    "was", "were", "are", "been", "being", "has", "had", "does", "did", "will",
    "would", "shall", "should", "can", "could", "may", "might", "must", "just",
    "rewrite", "change", "edit", "update", "make", "give", "tell", "show", "find",
    "not", "any", "other", "all", "some", "into", "onto", "upon", "about", "after",
    "before", "above", "below", "between", "under", "again", "further", "then",
    "once", "here", "there", "both", "each", "few", "more", "most", "such", "than",
    "too", "very", "exact", "rules", "triggers", "degrees", "cooler", "repeat"
}

def load_saved_config() -> Dict[str, Any]:
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}

saved_cfg = load_saved_config()

parser = argparse.ArgumentParser(description="lbohali - Local L1/L2 Context-Cleaner Proxy")
parser.add_argument("--port", type=int, default=int(os.getenv("LBOHALI_PORT", 8085)), help="Proxy listening port (default: 8085)")
parser.add_argument("--host", type=str, default=os.getenv("LBOHALI_HOST", "127.0.0.1"), help="Proxy bind host (default: 127.0.0.1)")
parser.add_argument("--backend", type=str, default=os.getenv("LBOHALI_BACKEND", saved_cfg.get("backend_url", "http://127.0.0.1:8080/v1")), help="Target OpenAI-compatible backend URL")
parser.add_argument("--db", type=str, default=os.getenv("LBOHALI_DB", "lbohali_memory.db"), help="Path to SQLite memory database")
parser.add_argument("--chunk-size", type=int, default=int(os.getenv("LBOHALI_CHUNK_SIZE", saved_cfg.get("max_chunk_chars", 2200))), help="Max characters per stored chunk (default: 2200)")
parser.add_argument("--top-k", type=int, default=int(os.getenv("LBOHALI_TOP_K", saved_cfg.get("top_k_chunks", 3))), help="Number of isolated chunks injected per turn (default: 3)")
args, _ = parser.parse_known_args()

PROXY_PORT = args.port
PROXY_HOST = args.host
DB_PATH = args.db

STATE: Dict[str, Any] = {
    "backend_url": args.backend.rstrip("/"),
    "max_chunk_chars": args.chunk_size,
    "top_k_chunks": args.top_k,
}

def save_config():
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(STATE, f, indent=2)
    except Exception:
        pass

save_config()

app = FastAPI(title="lbohali Context-Cleaner Proxy", version="1.2.0")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY,
            source_type TEXT,
            header TEXT,
            content TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    c.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            id UNINDEXED,
            header,
            content
        )
    """)
    conn.commit()
    conn.close()

init_db()

def reset_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM chunks")
    c.execute("DELETE FROM chunks_fts")
    conn.commit()
    conn.close()

def get_db_stats() -> Dict[str, Any]:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COUNT(*), COALESCE(SUM(LENGTH(content)), 0) FROM chunks")
    count, total_chars = c.fetchone()
    conn.close()
    db_bytes = os.path.getsize(DB_PATH) if os.path.exists(DB_PATH) else 0
    return {
        "chunks": count,
        "stored_chars": total_chars,
        "approx_tokens": total_chars // 4,
        "db_kb": round(db_bytes / 1024, 2),
        "backend_url": STATE["backend_url"],
        "max_chunk_chars": STATE["max_chunk_chars"],
        "top_k_chunks": STATE["top_k_chunks"],
        "proxy_url": f"http://{PROXY_HOST}:{PROXY_PORT}/v1",
    }

def split_by_sections(text: str) -> List[str]:
    """Splits text along Markdown headings, numbered top-level sections, or code def/class blocks."""
    lines = text.splitlines(keepends=True)
    sections: List[str] = []
    current: List[str] = []
    header_pattern = re.compile(r"^(#{1,4}\s+|\d+\.\s+[A-Z0-9_]{3,}|def\s+\w+|class\s+\w+)")

    for line in lines:
        if header_pattern.match(line.strip()) and current:
            sections.append("".join(current))
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append("".join(current))
    return sections

def chunk_text(text: str, max_chars: int) -> List[str]:
    if len(text) <= max_chars:
        return [text]

    sections = split_by_sections(text)
    chunks: List[str] = []
    current = ""

    for sec in sections:
        if len(current) + len(sec) <= max_chars:
            current += sec
        else:
            if current.strip():
                chunks.append(current)
            if len(sec) > max_chars:
                blocks = sec.split("\n\n")
                sub = ""
                for block in blocks:
                    if len(sub) + len(block) + 2 <= max_chars:
                        sub += ("\n\n" if sub else "") + block
                    else:
                        if sub.strip():
                            chunks.append(sub)
                        if len(block) > max_chars:
                            for i in range(0, len(block), max_chars):
                                chunks.append(block[i:i + max_chars])
                            sub = ""
                        else:
                            sub = block
                current = sub
            else:
                current = sec

    if current.strip():
        chunks.append(current)
    return chunks

def extract_header(piece: str) -> str:
    for line in piece.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:120]
    return ""

def store_in_db(text: str, source_type: str = "context"):
    if len(text.strip()) < 150:
        return

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    for piece in chunk_text(text, STATE["max_chunk_chars"]):
        piece_hash = hashlib.sha256(piece.encode("utf-8")).hexdigest()
        c.execute("SELECT 1 FROM chunks WHERE id = ?", (piece_hash,))
        if not c.fetchone():
            hdr = extract_header(piece)
            c.execute(
                "INSERT INTO chunks (id, source_type, header, content) VALUES (?, ?, ?, ?)",
                (piece_hash, source_type, hdr, piece),
            )
            c.execute(
                "INSERT INTO chunks_fts (id, header, content) VALUES (?, ?, ?)",
                (piece_hash, hdr, piece),
            )
    conn.commit()
    conn.close()

def retrieve_relevant_chunks(query: str, limit: int) -> List[str]:
    raw_tokens = re.findall(r"[A-Za-z0-9_]{3,}", query)
    if not raw_tokens:
        return []

    # Prioritize uppercase identifiers/headers (e.g., MODULE, ALPHA, PIN) and filter stop words
    uppercase_terms = []
    normal_terms = []
    seen = set()

    for tok in raw_tokens:
        low = tok.lower()
        if low in STOP_WORDS or low in seen:
            continue
        seen.add(low)
        if tok.isupper() or "_" in tok:
            uppercase_terms.append(tok)
        else:
            normal_terms.append(tok)

    prioritized = (uppercase_terms + normal_terms)[:12]
    if not prioritized:
        prioritized = raw_tokens[:8]

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    results: List[str] = []

    # First pass: try exact header/phrase match for uppercase identifiers (e.g., "MODULE" AND "ALPHA")
    if len(uppercase_terms) >= 2:
        and_query = " AND ".join(f'"{t}"' for t in uppercase_terms[:4])
        try:
            c.execute(
                """
                SELECT content FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY bm25(chunks_fts, 5.0, 1.0)
                LIMIT ?
                """,
                (and_query, limit),
            )
            results = [row[0] for row in c.fetchall()]
        except sqlite3.OperationalError:
            results = []

    # Second pass: weighted OR search across prioritized terms (header weighted 5x over body)
    if len(results) < limit:
        or_query = " OR ".join(f'"{t}"' for t in prioritized)
        try:
            c.execute(
                """
                SELECT content FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY bm25(chunks_fts, 5.0, 1.0)
                LIMIT ?
                """,
                (or_query, limit),
            )
            for row in c.fetchall():
                if row[0] not in results:
                    results.append(row[0])
                if len(results) >= limit:
                    break
        except sqlite3.OperationalError:
            pass

    conn.close()
    return results

CONTINUATION_PHRASES = {
    "continue", "go on", "keep going", "proceed", "next", "more",
    "finish", "finish that", "carry on", "resume", "yes", "do it"
}

def build_clean_messages(incoming_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not incoming_messages:
        return incoming_messages

    system_msgs = [m for m in incoming_messages if m.get("role") == "system"]
    chat_msgs = [m for m in incoming_messages if m.get("role") != "system"]

    if not chat_msgs:
        return incoming_messages

    for msg in chat_msgs[:-1]:
        content = msg.get("content", "")
        if isinstance(content, str):
            store_in_db(content, source_type=msg.get("role", "history"))

    latest_msg = chat_msgs[-1]
    latest_text = latest_msg.get("content", "") if isinstance(latest_msg.get("content"), str) else ""
    clean_latest = latest_text.strip().lower().rstrip(".!?")

    # If user says "continue", inherit the previous user prompt's search keywords
    is_continuation = clean_latest in CONTINUATION_PHRASES or len(clean_latest.split()) <= 2
    search_query = latest_text
    if is_continuation and len(chat_msgs) >= 3:
        prev_user = chat_msgs[-3].get("content", "")
        if isinstance(prev_user, str) and prev_user.strip():
            search_query = f"{prev_user} {latest_text}"

    max_chunk = STATE["max_chunk_chars"]
    if len(latest_text) > max_chunk:
        store_in_db(latest_text, source_type="user_paste")

    isolated_chunks = retrieve_relevant_chunks(search_query, limit=STATE["top_k_chunks"])

    cleaned_messages: List[Dict[str, Any]] = []
    base_system = system_msgs[0]["content"] if system_msgs else "You are a precise AI assistant."
    cleaner_instruction = (
        "\n\n[LBOHALI CONTEXT MANAGER ACTIVE]: Long history has been offloaded to disk. "
        "Below are ONLY the isolated relevant sections retrieved for your current step. "
        "Keep reasoning concise and focus strictly on answering or continuing from these isolated sections."
    )
    cleaned_messages.append({"role": "system", "content": base_system + cleaner_instruction})

    if isolated_chunks:
        context_block = "\n\n---\n\n".join(isolated_chunks)
        cleaned_messages.append({
            "role": "system",
            "content": (
                "### ISOLATED RELEVANT CONTEXT FROM DATABASE ###\n"
                f"{context_block}\n"
                "### END ISOLATED CONTEXT ###"
            ),
        })

    # Preserve more of the immediate previous assistant turn if continuing an unfinished reply
    if len(chat_msgs) >= 2:
        prev = chat_msgs[-2]
        prev_content = str(prev.get("content", ""))
        keep_limit = 1800 if is_continuation else 500
        if len(prev_content) > keep_limit:
            half = keep_limit // 2
            prev_content = prev_content[:half] + "\n...[trimmed]...\n" + prev_content[-half:]
        cleaned_messages.append({"role": prev.get("role", "assistant"), "content": prev_content})

    if len(latest_text) > max_chunk * 1.5:
        compact_prompt = (
            f"[Note: Your pasted text ({len(latest_text)} chars) was indexed to disk; "
            "the relevant sections are injected above.]\n\n"
            f"Current Request:\n{latest_text[:600]}\n...\n{latest_text[-600:]}"
        )
        cleaned_messages.append({"role": "user", "content": compact_prompt})
    else:
        cleaned_messages.append(latest_msg)

    return cleaned_messages

def build_clean_messages(incoming_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not incoming_messages:
        return incoming_messages

    system_msgs = [m for m in incoming_messages if m.get("role") == "system"]
    chat_msgs = [m for m in incoming_messages if m.get("role") != "system"]

    if not chat_msgs:
        return incoming_messages

    for msg in chat_msgs[:-1]:
        content = msg.get("content", "")
        if isinstance(content, str):
            store_in_db(content, source_type=msg.get("role", "history"))
    latest_msg = chat_msgs[-1]
    latest_text = latest_msg.get("content", "") if isinstance(latest_msg.get("content"), str) else ""

    max_chunk = STATE["max_chunk_chars"]
    if len(latest_text) > max_chunk:
        store_in_db(latest_text, source_type="user_paste")

    isolated_chunks = retrieve_relevant_chunks(latest_text, limit=STATE["top_k_chunks"])

    cleaned_messages: List[Dict[str, Any]] = []
    base_system = system_msgs[0]["content"] if system_msgs else "You are a precise AI assistant."
    cleaner_instruction = (
        "\n\n[LBOHALI CONTEXT MANAGER ACTIVE]: Long history has been offloaded to disk. "
        "Below are ONLY the isolated relevant sections retrieved for your current step. "
        "Focus strictly on editing or answering based on these isolated sections."
    )
    cleaned_messages.append({"role": "system", "content": base_system + cleaner_instruction})

    if isolated_chunks:
        context_block = "\n\n---\n\n".join(isolated_chunks)
        cleaned_messages.append({
            "role": "system",
            "content": (
                "### ISOLATED RELEVANT CONTEXT FROM DATABASE ###\n"
                f"{context_block}\n"
                "### END ISOLATED CONTEXT ###"
            ),
        })

    if len(chat_msgs) >= 2:
        prev = chat_msgs[-2]
        prev_content = str(prev.get("content", ""))
        if len(prev_content) > 500:
            prev_content = prev_content[:250] + "\n...[trimmed]...\n" + prev_content[-250:]
        cleaned_messages.append({"role": prev.get("role", "assistant"), "content": prev_content})

    if len(latest_text) > max_chunk * 1.5:
        compact_prompt = (
            f"[Note: Your pasted text ({len(latest_text)} chars) was indexed to disk; "
            "the relevant sections are injected above.]\n\n"
            f"Current Request:\n{latest_text[:600]}\n...\n{latest_text[-600:]}"
        )
        cleaned_messages.append({"role": "user", "content": compact_prompt})
    else:
        cleaned_messages.append(latest_msg)

    return cleaned_messages

def make_local_reply(text: str, model: str, stream: bool):
    created = int(time.time())
    if stream:
        async def cmd_stream():
            chunk = {
                "id": f"chatcmpl-lbohali-{created}",
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
            }
            done_chunk = {
                "id": f"chatcmpl-lbohali-{created}",
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            yield f"data: {json.dumps(done_chunk)}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(cmd_stream(), media_type="text/event-stream")
    return JSONResponse(content={
        "id": f"chatcmpl-lbohali-{created}",
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
    })

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>lbohali â€” Context-Cleaner Control Panel</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 32px 16px; }
  .container { max-width: 680px; margin: 0 auto; background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 28px; box-shadow: 0 10px 25px rgba(0,0,0,0.4); }
  h1 { margin: 0 0 6px; font-size: 1.6rem; color: #38bdf8; }
  p.sub { margin: 0 0 24px; color: #94a3b8; font-size: 0.95rem; }
  .card { background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 16px; margin-bottom: 20px; }
  label { display: block; font-size: 0.85rem; font-weight: 600; color: #cbd5e1; margin-bottom: 6px; }
  input[type="text"], input[type="number"] { width: 100%; box-sizing: border-box; background: #1e293b; border: 1px solid #475569; color: #f8fafc; padding: 10px 12px; border-radius: 6px; font-size: 0.95rem; margin-bottom: 14px; }
  .row { display: flex; gap: 14px; }
  .row > div { flex: 1; }
  button { background: #0284c7; color: #fff; border: none; padding: 10px 18px; border-radius: 6px; font-weight: 600; cursor: pointer; font-size: 0.95rem; }
  button:hover { background: #0369a1; }
  button.danger { background: #dc2626; }
  button.danger:hover { background: #b91c1c; }
  .stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; text-align: center; }
  .stat-box { background: #1e293b; padding: 12px; border-radius: 6px; border: 1px solid #334155; }
  .stat-val { font-size: 1.25rem; font-weight: 700; color: #38bdf8; }
  .stat-lbl { font-size: 0.78rem; color: #94a3b8; margin-top: 4px; }
  .badge { display: inline-block; background: #065f46; color: #6ee7b7; padding: 3px 8px; border-radius: 4px; font-size: 0.8rem; font-family: monospace; }
  #msg { margin-top: 12px; font-size: 0.9rem; color: #4ade80; min-height: 20px; }
</style>
</head>
<body>
<div class="container">
  <h1>lbohali Control Panel</h1>
  <p class="sub">Zero-VRAM L1/L2 Context-Window Middleware &bull; Point your UI to <span class="badge" id="proxyUrl">http://127.0.0</span></p>

  <div class="card">
    <label for="backendUrl">Upstream Model Server URL (Strata / LM Studio / Ollama / llama.cpp)</label>
    <input type="text" id="backendUrl" placeholder="http://127.0.0">

    <div class="row">
      <div>
        <label for="chunkSize">Chunk Size (chars)</label>
        <input type="number" id="chunkSize" min="200" max="8000" step="100">
      </div>
      <div>
        <label for="topK">Isolated Chunks per Turn (Top-K)</label>
        <input type="number" id="topK" min="1" max="10">
      </div>
    </div>

    <button onclick="saveConfig()">Save &amp; Apply Settings</button>
    <div id="msg"></div>
  </div>

  <div class="card">
    <div class="stats">
      <div class="stat-box"><div class="stat-val" id="stChunks">0</div><div class="stat-lbl">Stored Chunks</div></div>
      <div class="stat-box"><div class="stat-val" id="stTokens">0</div><div class="stat-lbl">Offloaded Tokens</div></div>
      <div class="stat-box"><div class="stat-val" id="stSize">0 KB</div><div class="stat-lbl">SQLite DB Size</div></div>
    </div>
    <div style="margin-top: 16px; display: flex; justify-content: space-between; align-items: center;">
      <button onclick="loadStats()" style="background:#334155;">Refresh Stats</button>
      <button class="danger" onclick="resetDb()">Wipe Memory Database</button>
    </div>
  </div>
</div>

<script>
async function loadStats() {
  const res = await fetch('/api/status');
  const data = await res.json();
  document.getElementById('backendUrl').value = data.backend_url;
  document.getElementById('chunkSize').value = data.max_chunk_chars;
  document.getElementById('topK').value = data.top_k_chunks;
  document.getElementById('proxyUrl').innerText = data.proxy_url;
  document.getElementById('stChunks').innerText = data.chunks;
  document.getElementById('stTokens').innerText = data.approx_tokens.toLocaleString();
  document.getElementById('stSize').innerText = data.db_kb + ' KB';
}

async function saveConfig() {
  const payload = {
    backend_url: document.getElementById('backendUrl').value.trim(),
    max_chunk_chars: parseInt(document.getElementById('chunkSize').value, 10),
    top_k_chunks: parseInt(document.getElementById('topK').value, 10)
  };
  const res = await fetch('/api/config', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  if (res.ok) {
    document.getElementById('msg').innerText = 'Saved! Routing cleaned prompts to ' + payload.backend_url;
    loadStats();
  }
}

async function resetDb() {
  if (!confirm('Clear all stored chunks from lbohali_memory.db?')) return;
  await fetch('/api/reset', { method: 'POST' });
  document.getElementById('msg').innerText = 'Database wiped clean.';
  loadStats();
}

loadStats();
</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def web_dashboard():
    return DASHBOARD_HTML

@app.get("/api/status")
async def api_status():
    return JSONResponse(content=get_db_stats())

@app.post("/api/config")
async def api_update_config(request: Request):
    data = await request.json()
    if "backend_url" in data and data["backend_url"]:
        STATE["backend_url"] = str(data["backend_url"]).rstrip("/")
    if "max_chunk_chars" in data:
        STATE["max_chunk_chars"] = max(200, int(data["max_chunk_chars"]))
    if "top_k_chunks" in data:
        STATE["top_k_chunks"] = max(1, int(data["top_k_chunks"]))
    save_config()
    print(f"[lbohali] Config updated via Web UI -> Backend: {STATE['backend_url']}")
    return JSONResponse(content={"ok": True, "state": STATE})

@app.post("/api/reset")
async def api_reset_db():
    reset_db()
    print("[lbohali] Memory database wiped via Web UI.")
    return JSONResponse(content={"ok": True})

@app.get("/v1/models")
async def proxy_models():
    backend = STATE["backend_url"]
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(f"{backend}/models")
        return JSONResponse(content=resp.json(), status_code=resp.status_code)

@app.post("/v1/chat/completions")
async def proxy_chat_completions(request: Request):
    body = await request.json()
    original_msgs = body.get("messages", [])
    is_stream = body.get("stream", False)
    model_name = body.get("model", "local-model")
    backend = STATE["backend_url"]

    if original_msgs:
        last_content = str(original_msgs[-1].get("content", "")).strip().lower()
        if last_content == "/reset":
            reset_db()
            print("[lbohali] Memory database wiped via /reset command.")
            return make_local_reply("**[lbohali]** Local memory database cleared (`0` chunks stored). Ready for a fresh task.", model_name, is_stream)
        if last_content == "/stats":
            st = get_db_stats()
            msg = (
                f"**[lbohali Memory Stats]**\n"
                f"- Stored Chunks: `{st['chunks']}`\n"
                f"- Offloaded Characters: `{st['stored_chars']:,}` (~`{st['approx_tokens']:,}` tokens)\n"
                f"- Database Size: `{st['db_kb']} KB`\n"
                f"- Backend Target: `{backend}`"
            )
            return make_local_reply(msg, model_name, is_stream)

    cleaned_msgs = build_clean_messages(original_msgs)
    body["messages"] = cleaned_msgs

    orig_chars = sum(len(str(m.get("content", ""))) for m in original_msgs)
    clean_chars = sum(len(str(m.get("content", ""))) for m in cleaned_msgs)
    print(f"[lbohali] Pruned payload: {orig_chars} chars -> {clean_chars} chars")

    if is_stream:
        async def event_stream():
            collected_reply = []
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("POST", f"{backend}/chat/completions", json=body) as response:
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        yield f"{line}\n\n"
                        if line.startswith("data: ") and line != "data: [DONE]":
                            try:
                                data = json.loads(line[6:])
                                delta = data.get("choices", [{}]).get("delta", {}).get("content", "")
                                if delta:
                                    collected_reply.append(delta)
                            except Exception:
                                pass
            full_reply = "".join(collected_reply)
            if full_reply:
                store_in_db(full_reply, source_type="assistant_output")

        return StreamingResponse(event_stream(), media_type="text/event-stream")
    else:
        async with httpx.AsyncClient(timeout=None) as client:
            resp = await client.post(f"{backend}/chat/completions", json=body)
            data = resp.json()
            reply = data.get("choices", [{}]).get("message", {}).get("content", "")
            if reply:
                store_in_db(reply, source_type="assistant_output")
            return JSONResponse(content=data, status_code=resp.status_code)

if __name__ == "__main__":
    print(f"[lbohali] Web Control Panel -> http://{PROXY_HOST}:{PROXY_PORT}/")
    print(f"[lbohali] OpenAI Proxy API  -> http://{PROXY_HOST}:{PROXY_PORT}/v1")
    print(f"[lbohali] Upstream Backend  -> {STATE['backend_url']}")
    uvicorn.run(app, host=PROXY_HOST, port=PROXY_PORT)