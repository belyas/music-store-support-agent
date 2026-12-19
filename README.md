<p align="center">
  <img src="assets/banner.svg" alt="Music Store Support Agent: a support chat where a refund for a double charge waits for staff approval" width="100%">
  [M8ven Score](https://m8ven.ai/badge/mcp/belyas-music-store-support-agent-w7d4hj?v=211b4462412b3f39e9ee9533c9f21d61)
</p>

# Music Store Support Agent

[![M8ven Score](https://m8ven.ai/badge/mcp/belyas-music-store-support-agent-w7d4hj?v=211b4462412b3f39e9ee9533c9f21d61)](https://m8ven.ai/mcp/belyas-music-store-support-agent-w7d4hj?s=readme)

A customer support agent for **Chinook Music**, an online store that sells digital tracks
and albums. Customers chat with **Riff**, the assistant. Riff answers catalog questions,
looks up the signed-in customer's own orders, quotes store policy from the handbook,
reads uploaded receipts and opens support tickets. A refund or an email to a customer
only happens after a support rep approves it on the staff page.

The app was built one feature at a time, and the git history keeps that order: each
commit adds one LangChain or LangGraph concept to the same product (see
[Built step by step](#built-step-by-step)).

## What it does

**For customers** (`/`)
- Ask about tracks, albums, artists, genres, prices and best sellers (live SQL over the Chinook data).
- After signing in: profile, invoices and invoice lines, always limited to their own account.
- Policy answers grounded in the handbook (RAG over pgvector), with the section named.
- Artist background from the web, checked against what the store actually sells.
- Upload a receipt, bank statement or error screenshot; the model reads it.
- Ask for a refund or a written confirmation: the request waits for a rep, then the chat continues with the outcome.
- Support tickets kept by a separate MCP server.

**For support reps** (`/staff`)
- A live queue of actions waiting for approval, pushed over Server-Sent Events.
- Approve, edit the arguments, or reject with a reason the assistant passes on.
- In the chat, reps can look up any customer (a tool customers never get).

## Architecture

```mermaid
flowchart LR
    subgraph Browser
        chat["Customer chat /"]
        staff["Staff console /staff"]
    end

    subgraph API["FastAPI"]
        auth["Sign-in and sessions"]
        chatapi["POST /api/chat"]
        staffapi["Staff API and SSE"]
    end

    subgraph Agent["LangChain agent"]
        coordinator["Coordinator Riff, with middleware"]
        billing["Billing specialist"]
        catalog["Catalog specialist"]
        policy["Policy specialist"]
    end

    subgraph Postgres["PostgreSQL 18 + pgvector"]
        chinook[("Chinook store data")]
        vectors[("Policy embeddings")]
        checkpoints[("Saved chats: LangGraph checkpoints")]
        apptables[("Approvals, tickets, refunds, emails")]
    end

    subgraph Redis["Redis"]
        sessions[("Sessions")]
        limits[("Rate limits")]
        cache[("LLM and tool cache")]
        pubsub(["Approval pub/sub"])
        locks[("One run per chat lock")]
    end

    mcp["MCP ticket server, stdio"]
    llm["Chat model: Gemini or any provider"]
    web["Tavily web search"]

    chat --> auth & chatapi
    staff --> staffapi
    auth --> sessions
    chatapi --> limits
    chatapi --> locks
    chatapi --> coordinator
    staffapi --> coordinator
    coordinator --> billing & catalog & policy
    coordinator --> mcp
    coordinator --> checkpoints
    coordinator --> apptables
    billing --> chinook
    catalog --> chinook
    catalog --> web
    policy --> vectors
    mcp --> apptables
    Agent --> llm
    Agent --> cache
    chatapi --> pubsub
    pubsub --> staffapi
```

### One turn, from message to reply

Every request carries a `SupportContext` (guest, customer or rep, plus their id) built from
the Redis session. The model never sees or sets it, so a prompt like *"show me customer 7's
invoices"* cannot change whose data a tool reads.

```mermaid
flowchart TD
    msg["Customer message, optional image"] --> rl{"Rate limit OK?"}
    rl -- no --> r429["429 Too Many Requests"]
    rl -- yes --> triage["Triage once per turn: category, urgency, sentiment"]
    triage --> summ["Summarize old turns if the chat is long"]
    summ --> roles["Role-based tools and prompt"]
    roles --> router{"Angry, urgent or long chat?"}
    router -- yes --> strong["Stronger model"]
    router -- no --> fast["Fast model"]
    strong & fast --> trim["Drop old tool output and images, call the model"]
    trim --> tools{"Tool call?"}
    tools -- "specialist, ticket, search" --> run["Run tool"] --> summ
    tools -- "refund or email" --> pause["Pause: approval saved in Postgres, pushed to staff over Redis"]
    tools -- none --> reply["Reply saved to Postgres"]
```

### Refunds wait for a person

```mermaid
sequenceDiagram
    actor C as Customer
    participant API as FastAPI
    participant A as Agent
    participant P as Postgres
    participant R as Redis
    actor S as Support rep

    C->>API: I was charged twice for invoice 382
    API->>A: run turn as this customer
    A->>A: policy and billing specialists check the claim
    A-->>API: interrupt before issue_refund
    API->>P: save approval with the interrupt id
    API->>R: publish "created"
    R-->>S: SSE event, card appears on /staff
    API-->>C: A rep needs to approve this
    S->>API: approve, edit or reject
    API->>P: claim the approval, one rep wins
    API->>A: resume that exact interrupt, as the customer, holding the chat lock
    A-->>API: outcome message
    API->>P: mark resolved
    API->>R: publish "resolved"
    C->>API: chat polls history until the thread is idle
```

## Built step by step

Each step is one commit. Check one out to see the app at that stage, or diff two
neighbors to see exactly what a concept adds.

| Step | Concept | What the store gets |
|---|---|---|
| 0 | Project setup | Chinook copied from SQLite into Postgres with keys and sequences |
| 1 | Chat models, system prompt | FastAPI `/api/chat` with the Riff persona and a configurable model |
| 2 | Production basics | Per-user rate limit in Redis |
| 3 | Structured output | Every message triaged into a typed `TicketClassification` |
| 4 | Tools | Catalog search, album details, best sellers, genres over SQL |
| 5 | Memory | Conversations saved as LangGraph checkpoints in Postgres |
| 6 | Runtime context | Sign-in, Redis sessions, account tools scoped to the session |
| 7 | Agent state | Triage and escalation kept in state, `Command` updates from tools |
| 8 | RAG | Policy handbook chunked, embedded with Gemini, searched with pgvector |
| 9 | Caching | Redis cache for tool results and model responses |
| 10 | Web search | Cached Tavily search for artist and album background |
| 11 | MCP | Ticket server over stdio; an interceptor injects the caller's identity |
| 12 | Multi-agent | Coordinator delegating to billing, catalog and policy specialists |
| 13 | Human in the loop | Refunds and emails wait for staff approval, pushed with Redis pub/sub |
| 14 | Dynamic prompt and tools | Different tools and instructions for guests, customers and reps |
| 15 | Dynamic model | Stronger model for angry, urgent or long chats |
| 16 | Context management | Long chats summarized, old tool output trimmed |
| 17 | Multimodal input | Receipts and screenshots read by the model |
| 18 | Docs and CI | This README, diagrams, GitHub Actions with Postgres and Redis |

## Quick start

You need Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/), PostgreSQL 18 with
pgvector, and Redis. On macOS with Homebrew:

```bash
brew install postgresql@18 pgvector redis
brew services start postgresql@18
brew services start redis
createdb music_support
```

Then:

```bash
uv sync
cp .env.example .env          # add GOOGLE_API_KEY (and TAVILY_API_KEY for web search)
uv run python -m music_support.db.seed      # load the Chinook store data (--reset later also clears refunds, tickets and saved chats)
uv run python -m music_support.rag.ingest   # embed the policy handbook
uv run uvicorn music_support.api.app:app --reload
```

Open <http://localhost:8000> for the customer chat and <http://localhost:8000/staff> for the
staff console. The app creates its own tables (chat checkpoints, tickets, refunds) on startup.

**Demo accounts** (Chinook sample data; the "account number" is the record id). Sign-in
only works with `DEMO_LOGIN=true` (set in `.env.example`), and reps must be one of the
three sales support agents:

| Role | Email | Number |
|---|---|---|
| Customer | `luisg@embraer.com.br` | `1` |
| Support rep | `jane@chinookcorp.com` | `3` |

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `postgresql://localhost/music_support` | Postgres with pgvector |
| `REDIS_URL` | `redis://localhost:6379/0` | Sessions, limits, cache, pub/sub |
| `LC_MODEL` | `google_genai:gemini-3.5-flash-lite` | Main chat model, any `provider:model` LangChain knows |
| `LC_STRONG_MODEL` | `google_genai:gemini-3.5-flash` | Used for angry, urgent or long chats |
| `GOOGLE_API_KEY` | none | Gemini chat and embeddings |
| `GROQ_API_KEY` | none | Only if a model is set to `groq:...` |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Policy embeddings (768 dimensions) |
| `TAVILY_API_KEY` | none | Web search; without it the tool says it is unavailable |
| `RATE_LIMIT_PER_MINUTE` | `20` | Chat messages per user per minute |
| `DEMO_LOGIN` | `false` | Allow demo sign-in with an email and record id. Sample data only |

Image uploads need a chat model that accepts images (Gemini does).

### The MCP ticket server

The app starts the ticket server itself. It is a normal MCP server, so other MCP clients
can use it too:

```bash
uv run python -m music_support.mcp_tickets
```

## Security notes

- **Identity never comes from the model.** Account tools take no customer id; they read it
  from the session-backed runtime context. The MCP interceptor overwrites any
  `customer_id` the model sends.
- **Hidden is not the same as safe.** Tools are hidden per role, and each sensitive tool
  also checks the role itself.
- **Demo sign-in is opt-in.** An email plus a record id is not a secret, so sign-in is off
  unless `DEMO_LOGIN=true`. Put real auth (password hashes or an identity provider) in
  `auth.py` before using real customer data.
- **Refunds and emails need a person.** They pause the graph until a rep decides. A rep
  can change a refund's arguments but not turn it into another action. Postgres enforces
  one refund per invoice. An approved refund is recorded for billing to pay out and an
  approved email goes into an outbox table; there is no payment or mail integration.
- **A decision settles only its own request.** Approvals live in Postgres with the id of the
  exact pause they answer. If that pause is gone, the approval is marked stale instead of
  being applied to whatever the chat is waiting on now. A claim that is never finished
  (a crash) opens up again after 10 minutes.
- **One run per chat.** New messages and rep decisions take the same Redis lock, so two
  tabs can't write competing branches of one conversation.
- **Chats can't be opened by guessing ids.** Thread ids are namespaced by the session
  owner, so a stolen or guessed thread id shows nothing.
- **Uploads are checked.** Type, file signature and size are validated before an image
  reaches the model.
- **Model output is never HTML.** The pages render it with DOM nodes and `textContent`.

## Known limits

This is a teaching app. These are known and left as they are:

- **An approved action that breaks off is not retried.** If the server fails after a rep
  decided but before the refund or email ran, the approval is marked `failed`, the
  assistant tells the customer it didn't go through, and they can ask again.
- **Image checks are structural.** Uploads must be complete PNG, JPEG or WebP files of
  3 MB or less, but they are not decoded. A crafted file can pass and then be rejected
  by the model provider. Add a real decoder (for example Pillow) to change that.
- **A slow reply can undo a sign-in.** Every response renews the session cookie. If a
  guest signs in while an earlier request is still running, that request's late
  response can put the guest cookie back. Signing in again fixes it.
- **Lost chat locks are only logged.** A run renews its chat lock while it works. If
  Redis loses the key anyway (a restart or eviction), the run carries on and a second
  run on the same chat could overlap it.
- **Staff feed cleanup on disconnect is best effort.** If a client drops at the exact
  moment the server is closing its Redis subscription, that cleanup can be cut short.
- **Tests share the local database.** They only delete rows they created, but two test
  runs at the same time against one database can still trip over each other's refunds.

## Tests

```bash
uv run pytest
```

The tests use scripted fake models and fake embeddings, so they need no API keys and
cost nothing. Tests marked `needs_postgres` or `needs_redis` use the local services
from the quick start and are skipped when those aren't running. In CI they always run.

CI (`.github/workflows/ci.yml`) starts `pgvector/pgvector:pg18` and `redis:8`, loads the
Chinook data, then runs ruff and pytest.

## Project layout

```text
src/music_support/
├── agent/          coordinator, specialists, prompts, middleware, state, context
├── api/            FastAPI app, session deps, staff API, attachments
├── db/             connection pool, Chinook seed, app tables, approvals
├── mcp_tickets/    MCP ticket server and the client wiring
├── rag/            handbook chunking, ingest and pgvector search
├── redis_ops/      sessions, rate limits, cache, chat locks, approval events
├── tools/          catalog, account, policies, web, actions, staff, escalation
└── static/         customer chat and staff console (plain HTML, CSS, JS)
data/               Chinook SQLite source and the policy handbook
tests/              pytest suite with fake models and embeddings
```

## License

MIT, see [LICENSE](LICENSE). The store data is the
[Chinook sample database](https://github.com/lerocha/chinook-database).
