# lbohali
**A zero-VRAM, single-file L1/L2 context-window manager & web dashboard for local LLMs.**

`lbohali` is an OpenAI-compatible proxy that sits transparently between your chat interface (LM Studio, Open WebUI, Cline, SillyTavern) and your local inference engine (Strata, `llama.cpp`, Ollama, vLLM). Instead of letting your conversation history bloat until prompt evaluation slows to a crawl, `lbohali` offloads heavy inputs and past turns to a local SQLite FTS5 database on disk, retrieves only the isolated sections relevant to your current step, and wipes the rest of the active context window.

---
### Active Prompt Token Growth Across Turns
![lbohali Benchmarks — 35B MoE @ 60K Context Window](benchmark.png)
```mermaid
xychart-beta
    title "Active Prompt Tokens Sent to GPU per Turn (60K Session)"
    x-axis ["Turn 1 (Dump)", "Turn 2 (Follow-up)", "Turn 3 (Iteration)", "Turn 4 (Edit)"]
    y-axis "Tokens Processed by GPU" 0 --> 55000
    line "Raw Qwen 4 (Direct)" [16384, 24500, 36000, 48000]
    line "Qwen 4 + lbohali" [16384, 650, 720, 680]
```

## End-to-End Setup Workflow

```text
+-------------------------------------------------------------------------+

| STEP 1: Install Inference Engine & Download Model                       |
|  * Install Strata (or llama.cpp / Ollama / vLLM)                        |
|  * Download your local GGUF / quantized model weights                   |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+

| STEP 2: Start Your Model Server (Port 8080)                             |
|  * Launch Strata / llama.cpp server exposing an OpenAI-compatible API   |
|  * Example Endpoint: http://localhost:8080/v1               |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+

| STEP 3: Start lbohali Middleware (Port 8085)                            |
|  * Run start_windows.bat (or python lbohali.py)                         |
|  * Open http://localhost:8085/in your browser & paste your Step 2 URL   |
|  * lbohali stores long history in SQLite & prunes bloated prompts       |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+

| STEP 4: Connect Your Chat UI to lbohali (Port 8085)                     |
|  * Open LM Studio / Open WebUI / Cline                                  |
|  * Set Custom OpenAI Base URL to: http://localhost:8085/v1              |
+-------------------------------------------------------------------------+
```

---

## Quickstart (30 Seconds)

### 1. Start Your Model Server
Launch your Strata, `llama.cpp`, or Ollama server first (for example on `http://localhost:8080/v1`).

### 2. Launch `lbohali`
* **Windows:** Double-click `start_windows.bat`
* **Linux / macOS:** Run `./start_unix.sh`
* **Manual:**
```bash
pip install -r requirements.txt
python lbohali.py
```

### 3. Configure via Browser UI (No Code Edits Needed)
Open http://localhost:8085/ in your web browser:
1. Paste your model server URL (e.g. http://localhost:8080/v1) into Upstream Model Server URL.
2. Click **Save & Apply Settings** (automatically saved to `lbohali_config.json`).

### 4. Connect LM Studio / Open WebUI
Point your client's OpenAI-compatible Base URL to:
```text
http://localhost:8085/v1
```

---

## Built-In Chat Commands & Web Controls
You can manage memory either from the **Web Control Panel (http://localhost:8085/) or directly inside your chat box:
* **`/stats`** — Displays stored chunk count, offloaded token totals, and database size.
* **`/reset`** — Wipes the SQLite memory store clean when switching to a brand-new project.

## CLI Options (Optional)

| Flag | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--port` | `LBOHALI_PORT` | `8085` | Port for Web UI & OpenAI Proxy API |
| `--host` | `LBOHALI_HOST` | `127.0.0.1` | Bind host address (localhost-only by default) |
| `--backend` | `LBOHALI_BACKEND` | `http://localhost:8080/v1` | Upstream OpenAI-compatible LLM URL |
| `--db` | `LBOHALI_DB` | `lbohali_memory.db` | Path to SQLite database file |
| `--chunk-size` | `LBOHALI_CHUNK_SIZE` | `2200` | Max characters per stored chunk |
| `--top-k` | `LBOHALI_TOP_K` | `3` | Number of isolated chunks injected per turn |

## Build a Standalone `.exe` (Optional)
```bash
pip install pyinstaller
pyinstaller --onefile --name lbohali lbohali.py
```

## Credits & Attribution
* **Project Concept, Testing & Management:** **lbohali** — conceived the L1/L2 context-pruning architecture, hardware benchmarking, and local LLM workflow design.
* **Code Implementation:** Written and coded in collaboration with **Google Gemini** (AI assistant).

## License
MIT
