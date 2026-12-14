# Faye

A chat assistant for your MySQL data and your PDFs. Each person who signs in sees only their own records. Every chat is saved in MongoDB under their name. Documents and database rows are searchable through a ChromaDB index.

## Project layout

```
.env.example              all settings, copy to .env
requirements.txt          runtime packages
requirements-dev.txt      adds test packages
data/pdfs/                put your PDF files here
faye/
  config.py               reads every setting from .env
  db.py                   MySQL access, table discovery, per-user query builder, login lookup
  tools.py                the tools the model can call (records, documents, optional web search)
  rag.py                  ChromaDB index: PDF and database ingestion, filtered search
  ingest.py               command that builds or refreshes the index
  models.py               builds the chat model and embedding model (Amazon Bedrock or Ollama) from .env
  check.py                command that tests every connection and says what works
  store.py                MongoDB conversation storage
  auth.py                 signed login tokens, login rate limiter
  agent.py                builds the agent per user, turns a run into status and answer events
  server.py               FastAPI app: login, chat stream, past chats, serves the UI
  prompts/system_prompt.txt   Faye's instructions, edit freely
  static/                 index.html, style.css, app.js (the chat interface)
tests/                    52 tests (isolation, RAG, MongoDB, server, agent loop, model settings)
```

## Setup

1. Install Python 3.10 or newer and have a MongoDB (local or Atlas).
2. `pip install -r requirements.txt`
3. Give your computer AWS credentials that can call Bedrock. Either run `aws configure`, or set `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` as environment variables. In the Bedrock console, make sure model access is enabled for your chat model and your embedding model in `AWS_REGION`.
4. Copy `.env.example` to `.env`. Fill in the required lines: the model lines, database, `USER_TABLE`, `USER_ID_COLUMN`, `MONGO_URI`, `APP_SECRET`.
5. Check everything: `python -m faye.check`. It tests MongoDB, MySQL, the embedding model, the chat model, and whether the chat model can call tools. Fix any line marked FAIL before going on.
6. Put PDFs in `data/pdfs/`, then build the index: `python -m faye.ingest`
7. Start Faye: `python -m faye` and open http://127.0.0.1:8000

### Models

- **Chat model:** `LLM_PROVIDER=bedrock` and `LLM_MODEL=global.amazon.ergo-1.0` (the id Amazon lists for Ergo 1.0). Use the exact id shown in your Bedrock console if it differs.
- **Embedding model:** Ergo is a chat model and cannot create embeddings, so search needs a separate Bedrock embedding model, for example `amazon.titan-embed-text-v2:0`. Pick one your account can use.
- **Tool calling matters.** Faye finds your data by letting the model call tools. Sources disagree on whether Ergo accepts tools (one listing says yes, another says no), and I could not confirm it from AWS's own page. `python -m faye.check` tests it directly. If that step fails, set `LLM_MODEL` to another Bedrock model that supports tools and nothing else changes.
- Ollama still works: set both providers to `ollama`, install `langchain-ollama`, and use `OLLAMA_BASE_URL` if needed.
- Changing the embedding model later means rebuilding the index: `python -m faye.ingest --reset`.

Run `python -m faye.ingest` again whenever PDFs change. Add `--source pdf` or `--source database` to refresh one side, or `--reset` to start the index over.

## How a person only sees their own details

Three layers, all enforced in code and none left to the model's good behaviour:

- **Login.** The browser gets a signed token. Every request is tied to the user inside it, never to an id sent in the request body.
- **SQL.** The model never writes SQL. It asks for a table, columns and filters. `db.py` builds a parameterised SELECT and always adds `owner_column = <signed-in user>`. The user is held in the tool itself, so the model has no argument it could change.
- **Search.** Every database row in ChromaDB is stored with its owner. Every search carries a filter: shared material, or rows owned by this exact user.

Tables are found from your live schema. A table is exposed only if it has the `USER_ID_COLUMN` column (or an entry in `OWNER_COLUMN_MAP`), or you list it in `SHARED_TABLES`. All other tables stay hidden. Columns whose names look secret (password, token, otp, hash, pin, cvv and similar) are never shown or indexed. You can change that list with `SENSITIVE_COLUMN_PATTERNS`.

## What was hard-coded before, and where it lives now

| Before | Now |
|---|---|
| Stopword list and name/ID regexes that decided what to search | Removed. The model chooses the lookup, the code scopes it |
| `user_management` named inside the prompt | `USER_TABLE` and `USER_ID_COLUMN` in `.env`. Tables and columns are listed into the prompt from the live schema |
| Prompt text inside the Python file | `faye/prompts/system_prompt.txt` |
| Model name, folders, thread id, ports, limits | `.env` settings with plain defaults |
| One shared `THREAD_ID` for everyone | One chat session per person and per tab, stored in MongoDB |
| Name guessing from the first word typed | Name comes from your user table |
| UI text, colours, starter questions | `BOT_NAME`, `BOT_TAGLINE`, `UI_ACCENT_COLOR`, `SUGGESTED_PROMPTS`, `GREETING_TEMPLATE` |

## MongoDB document shape

One document per person and chat session in the `conversations` collection:

```
{ user_id, user_name, session_id, title, created_at, updated_at,
  messages: [ { role, content, at, tools_used? } ] }
```

Find someone's chats with `db.conversations.find({ user_name: "Asha Rao" })`.

## Things to know

- **Sign in is only as strong as what you ask for.** With only a user id, anyone who guesses an id can sign in as that person. Set `AUTH_VERIFY_COLUMN` (email or phone) so a second value is required, or connect your real login system. Failed logins are rate limited per process.
- **Chats contain personal data.** Secure MongoDB (login, network rules, backups) and decide how long to keep chats.
- **Exact lookups are live, search is a snapshot.** The records tool reads MySQL on every question. The ChromaDB index only updates when you run `python -m faye.ingest`.
- **Scanned PDFs need OCR first.** The ingest command tells you which files had no text.
- **Replies arrive whole.** The page shows live status while Faye works ("Checking your records") and then types the answer out. Word-by-word streaming from the model is a possible later step.
- **Web search is optional.** It turns on only when `TAVILY_API_KEY` is set. Queries that contain the user's id or name are blocked before they leave your server.

## Tests

`pip install -r requirements-dev.txt`, then `python -m pytest`. The tests use SQLite, an in-memory MongoDB, and fake embeddings and model, so they need no running services and no AWS account.
