# EscalateAI

A customer asks Northstar Store whether a handwritten gift note can go in a parcel. The store has no policy on gift notes, so EscalateAI opens a ticket. An agent writes the answer once. The customer sees it in their chat, and the next shopper who asks about a gift message can get an answer backed by that agent-approved source.

EscalateAI is a local Python 3.11 hackathon app for the **Smart Automation & Agentic AI** theme. The three Streamlit tabs are Customer chat, Agent inbox and Insights. It includes seven fictional store policies and 15 synthetic orders.

## Run on Windows

1. Install 64-bit Python 3.11 and extract the ZIP.
2. Open the extracted **escalateai** folder in VS Code. In its PowerShell terminal, confirm that `dir app.py` finds the entry point.
3. Run these commands. Using the virtual environment's Python directly also works when PowerShell script activation is restricted.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open **http://localhost:8501**. On subsequent launches, only the last command is needed. Leave the key blank to start the local demo. After dependency installation, this mode works offline.

On macOS or Linux, run the following from the same folder.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
.venv/bin/python -m streamlit run app.py
```

## Enable Gemini

Enter your own key beside `GEMINI_API_KEY=` in **.env** and restart Streamlit. The default model is `gemini-2.5-flash`. Set `GEMINI_MODEL` to an enabled Flash model with JSON output if your account has different model access. The app uses the requested `google-generativeai` SDK. The only provider-specific code is `call_model(instructions, data)` in **llm.py**. [Google AI Studio API keys](https://aistudio.google.com/apikey) · [Gemini model information](https://ai.google.dev/gemini-api/docs/models)

| Setting | Behavior |
| --- | --- |
| `ESCALATEAI_MODE=auto` | A configured key selects Gemini for triage, FAQ verification, handoff drafting and translation. A blank key selects the local demo. |
| `ESCALATEAI_MODE=demo` | Forces the deterministic demo even if a key exists. |
| `ESCALATEAI_EMBEDDINGS=auto` | Gemini uses CPU MiniLM sentence embeddings. Demo mode uses download-free, bilingual word and phrase vectors. |
| `ESCALATEAI_EMBEDDINGS=local` | Keeps the download-free vectors with either answer provider. Useful when a venue blocks model downloads. |
| `ESCALATEAI_EMBEDDINGS=minilm` | Uses Chroma's ONNX all-MiniLM-L6-v2 model with either answer provider. Allow the one-time model download before presenting. |
| `ESCALATEAI_STATE_DIR` | Optional path to a separate workspace for a rehearsal. Defaults to **runtime/** beside the code. |

The UI shows **Local demo** or **Gemini live** in Customer chat. The local demo matches the included English/Hinglish policy examples and approved Q&A. It also contains Hindi response templates. Gemini handles free-form language and text-based PDFs. An invalid key, model error, or invalid JSON after retry produces a low-confidence handoff. If Gemini is unavailable, handoff drafting and translation use local fallback text.

## Two-minute judge walkthrough

Use a fresh workspace for the first run. To rehearse again without changing previous data, set `$env:ESCALATEAI_STATE_DIR = "runtime-rehearsal-2"` in PowerShell before launch.

| Step | What to do | What the judges see |
| --- | --- | --- |
| 1 | In **Customer chat**, click **Ask in Hinglish**. | The reply explains the ₹999 free-shipping threshold and ₹59 fee in Hinglish. Expand the source to see the policy passage. |
| 2 | Type **Track my order**, then **ORD-1001**. | The bot asks for the missing ID and reads the order ledger. The in-transit order has an estimated delivery date of 2026-12-10. |
| 3 | Click **Ask about gift notes**. | The policies provide no gift-note answer. A ticket opens with the conversation, reason, two-line summary and suggested reply. |
| 4 | Open **Agent inbox** and edit the reply to **Yes. Select Gift options at checkout to add a free gift note.** Keep **Reuse this answer in other chats** selected and click **Send & Learn**. | The ticket closes. The agent's answer appears in the original chat. |
| 5 | Click **New conversation** and ask **Can I add a gift message?** | The bot reuses the answer. Expanding **Source · Agent-approved answer** shows the approved Q&A. |
| 6 | Open **Insights**. | The metrics and activity list show the escalation, the agent resolution and the subsequent bot answer. |

For a two-window demo, leave the customer chat open and open the app in a second window for the agent. Click **Refresh inbox** for new tickets. The original chat checks for replies every five seconds. Copy the conversation URL to return to its history after a refresh.

### More scenarios

| Customer message | Expected behavior |
| --- | --- |
| `Please refund ORD-1002` | Initiates a mock refund and returns an RF reference. Repeating the request returns the same reference. |
| `Please refund ORD-1003` | The order is ineligible. A human receives the ticket and the tool failure reason. |
| `Track order ORD-9999` | The lookup fails and opens a ticket. |
| `Please reset my password` followed by `sam@example.com` | Asks for the registered email, then confirms the simulated reset. |
| `I’m furious. Connect me to a human.` | Opens a ticket before any store action. |
| Send another message while a ticket is open. | The agent sees the additional detail in the same case. |

## How a turn works

1. Retrieve up to three Chroma passages and their cosine similarity scores. Include the last six messages in the Gemini prompt.
2. Parse the JSON decision and validate all six fields, types, enum values and the confidence range. Strip optional code fences and retry once if parsing, validation or the provider call fails.
3. Check the escalation rules. Confidence below 0.6, angry sentiment, an unsupported intent or an explicit request for a person opens a ticket. A handoff takes precedence over a refund or reset.
4. For a live FAQ, check the proposed answer against the retrieved passages and require a verifiable excerpt. The customer can inspect the cited source. For a tool request, collect a missing parameter or run the mock tool. A tool failure also opens a ticket.
5. Save the turn to SQLite. The ticket includes the customer message, full transcript, reason, sentiment, suggested reply, status and UTC timestamps. Insights reads actual saved events.

### Learning and recovery

**Send & Learn** commits the resolution and customer-visible agent reply in one SQLite transaction. It then upserts the approved Q&A into Chroma with `source="human_agent"`. A stable question-and-scope ID prevents duplicates. If indexing is interrupted, the app retries the pending approval on refresh. On startup it reconciles approved replies with the active embedding index.

Agents can limit a reply to the current conversation. Transactional escalations and replies containing detected order IDs, email addresses or refund references are scoped automatically. Approve cross-chat reuse for general store guidance. Learning updates the retrieval collection immediately and requires no model training.

The collection uses 300-word chunks with a 40-word overlap and keeps page numbers for PDFs. Add UTF-8 TXT files or text-based PDFs to **kb/** and restart the Streamlit process to re-index. File hashes identify changed and removed material. Scanned image-only PDFs require text extraction or OCR first.

## Project files

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit customer chat, agent review form and analytics |
| `agent_logic.py` | Conversation routing, escalation, tool result rendering and learning |
| `llm.py` | Gemini provider boundary, JSON validation/retry, FAQ verification and handoff generation |
| `rag.py` | TXT/PDF chunking, persistent Chroma, embeddings and approved Q&A |
| `tools.py` | Mock order lookup, idempotent refund and password reset |
| `db.py` | SQLite chat logs, tickets, turn decisions and learning state |
| `demo.py`, `text_utils.py`, `settings.py` | Offline answer matching, local language support and configuration |
| `data/orders.json`, `kb/` | 15 fictional orders and seven store policies |
| `tests/` | Automated workflow, UI, provider-contract and recovery checks |

### Where the data lives

- **runtime/support.sqlite3** contains the `messages`, `tickets` and `turns` tables. Open it with a SQLite viewer to inspect a demo.
- **runtime/chroma/** contains persistent indexes. Live and local embedding spaces are kept separately.
- **runtime/orders.json** is the writable copy of the 15-order fixture. Eligible refunds change this file under a lock and use atomic replacement.
- **.env** holds your key and is ignored by Git. Live Gemini requests send the current customer message, recent history and relevant passages to Google. All three tabs are accessible in this local hackathon workspace. Use synthetic customer data for demonstrations.

## Run checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests use isolated temporary state, real SQLite, real Chroma and Streamlit's AppTest. They cover policy retrieval, PDF ingestion, confidence thresholds, failed tools, concurrent refunds, retry recovery, scoped learning and the complete **Send & Learn** flow. Provider-contract tests exercise the actual Gemini SDK request format with a simulated transport. Testing a live Gemini response requires your own key.

## Deploy

- **Streamlit Community Cloud:** Point the app to `app.py` and Python 3.11/3.12. Leave Secrets empty for **Local demo** mode, or add `GEMINI_API_KEY` (and optional `GEMINI_MODEL`, `ESCALATEAI_MODE`, `ESCALATEAI_EMBEDDINGS`) in Streamlit **Secrets** — `settings.py` reads environment variables first and falls back to `st.secrets`.
- **Docker / Render / Railway / Cloud Run:** Build and run with the included `Dockerfile` (listens on `0.0.0.0:${PORT:-8501}` with a `/_stcore/health` health check). Mount a persistent volume and set `ESCALATEAI_STATE_DIR` to that mount path if you want SQLite tickets, Chroma indexes, and `orders.json` to survive restarts.
