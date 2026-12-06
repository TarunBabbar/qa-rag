# QA Copilot: multi-source hybrid RAG for QA engineers

Ask one question, get one **cited** answer grounded in the team's Selenium and
Playwright frameworks, test case repository, Jira bugs, requirement documents,
meeting notes, Lucid charts and Jenkins logs.

This build runs on **free / hosted services** — no local models, no local vector
database — so the same code runs on your machine and as a Vercel Function:

| Layer | Choice | Cost |
|---|---|---|
| Embeddings | OpenRouter `qwen/qwen3-embedding-4b`, Matryoshka-truncated to 1024-d | ~$0.02 / M tokens (whole corpus ≈ $0.003) |
| Vector DB | Pinecone serverless, one index, dense + sparse per record | Free tier |
| Reranker | Jina Reranker v2 (hosted) | Free 10M-token grant |
| Answer LLM | Command Code provider `deepseek/deepseek-v4-flash` (OpenAI-compatible) | Command Code plan |
| Hosting | One Python FastAPI app on Vercel + React UI | Free / Pro |

> Command Code serves the answer LLM through its OpenAI-compatible provider API
> (`https://api.commandcode.ai/provider/v1`). It has no embedding models and no
> `/embeddings` endpoint, so embeddings stay on OpenRouter.

## Quick start (local)

```bash
cp .env.example .env      # then set CMD_API_KEY + OPENROUTER_API_KEY (embeddings) + PINECONE_API_KEY, JINA_API_KEY
./run.sh                  # installs deps, ingests if empty, builds the UI, serves :8300
```

Windows (PowerShell):

```powershell
Copy-Item .env.example .env   # fill in CMD_API_KEY + OPENROUTER_API_KEY (embeddings), PINECONE_API_KEY, JINA_API_KEY
.\run.ps1
```

The first ingest embeds the whole corpus into Pinecone and auto-creates the index
(`dotproduct`, 1024-d, aws/us-east-1) if it does not exist. Re-runs are incremental
(a sha256 manifest in `.index/`).

## Deploy to Vercel

1. Push this repo to GitHub, then **Vercel → Add New → Project → Import** it.
2. In **Settings → Environment Variables**, add:
   `CMD_API_KEY`, `LLM_PROVIDER=commandcode`, `LLM_MODEL=deepseek/deepseek-v4-flash`,
   `OPENROUTER_API_KEY` (embeddings), `PINECONE_API_KEY`, `PINECONE_INDEX`,
   `EMBED_PROVIDER=openrouter`, `EMBED_MODEL=qwen/qwen3-embedding-4b`, `EMBED_DIM=1024`,
   `RERANK_PROVIDER=jina`, `JINA_API_KEY`.
   `CMD_API_KEY` is the key the Command Code CLI already stores in
   `~/.commandcode/auth.json` → `apiKey`; never commit it. If an older
   `LLM_MODEL` (the retired OpenRouter `:free` list) is still set, replace it.
3. Deploy. Vercel detects FastAPI (`pyproject.toml` → `qabuddy.vercel:app`), builds the
   UI, and serves the app from one function. Ingestion stays local
   (`python -m qabuddy ingest`); the hosted app only reads the shared Pinecone index.

`vercel.json` sets `maxDuration: 60` for the function and bundles `sources.yaml` /
`glossary.yaml`. `ui/dist` is served through the function, identical to local.

## How it works

```
INGEST (local)    data/ + Jira ─► source-aware chunkers ─► OpenRouter embeddings (1024-d)
                                          └─ code-aware BM25 (sparse, uint32)  ─► Pinecone

ASK (local or Vercel)
  question ─► embed ─► Pinecone dense + sparse ─► client-side RRF ─► Jina rerank
           ─► select (dedupe, per-source cap, quotas, token budget) ─► DeepSeek V4 Flash (SSE) ─► cited answer
```

Two deliberate differences from a Qdrant-based design:

* **Pinecone has no server-side RRF.** The dense and sparse queries run separately and are
  fused client-side (reciprocal rank fusion) — which also gives the UI each side's rank.
* **Pinecone applies no IDF.** The sparse side carries BM25 TF saturation + length
  normalisation only; the dense side supplies the semantic signal and ranks are fused.

## Knowledge sources

`sources.yaml` is the whole model: each entry declares a provider, its JQL (Jira) or path
filters (GitHub), and the `kind` that picks the chunker **and** the icon the UI shows. No
source is copied to disk as a source of truth — API-backed sources are staged into a
transient `data/_staging` tree for one ingest run and deleted afterwards; only the vectors
persist.

| Source | Provider | What it holds | Chunks |
|---|---|---|---|
| `jira-stories` | Jira · `project = QAB AND issuetype = "Story"` | what the product should do | 10 |
| `jira-testcases` | Jira · `issuetype = "Test Case"` | the manual test cases | 61 |
| `jira-bugs` | Jira · `issuetype = "Bug"` | defects, severity, repro notes | 20 |
| `ui-automation` | GitHub · `src/pages/*`, `src/fixtures/ui.ts`, `tests/ui/*` | Playwright UI specs + page objects | 5 |
| `api-automation` | GitHub · `src/api/*`, `src/data/*`, `src/fixtures/api.ts`, `tests/api/*` | API client, fixtures, specs | 9 |
| `test-framework` | GitHub · `playwright.config.ts`, `package.json`, `tsconfig.json`, `.github/workflows/*`, `README.md` | how the suite is wired and run | 9 |

The three GitHub sources share one repository: the tarball is fetched **once per
(repo, ref) per run** and each source keeps only the files its `paths` match. That is what
lets the automation code be searched as UI automation, API automation or framework/config
independently — a question about page objects never has to wade through API fixtures.

Those ids are also the retrieval filter: the checkboxes in the UI and every mode's
`sources=` list are these ids. Per-source counts come from the ingest manifest where
ingestion ran, and from the index metadata on the read-only deployment.

## Chunking rules (per source)

The rule: **chunk along the unit a QA engineer asks about**, never by character count alone.

| Source | Chunk unit | Target | Overlap | Why |
|---|---|---|---|---|
| Test cases | one row | ~190 tokens | none | a test case is already atomic |
| + inventory | repository summary + one per module | ≤800 | none | "which features have no tests?" asks about absence |
| Jira | summary + description; each comment separately | ≤500 | 1 paragraph | comments carry the root cause |
| Docs (PDF/MD) | heading-aware section | 500 (max 700) | ~15% | answers live in a section |
| + outline | one per long document | ≤900 | none | lets an answer enumerate every requirement |
| Transcripts | speaker turns | ~400 | 1 turn | a hand-off is never cut |
| Lucid charts | one diagram page as nodes + flows | ≤600 | none | flows reference their nodes |
| Jenkins logs | build summary + one chunk per failure window | ≤40 lines | none | 95% of a log is noise |
| Source code | AST node (class, method, `test(...)`) | ≤1500 chars | none | tree-sitter never cuts a method |

## Modes

| Mode | Searches | Shapes the answer as |
|---|---|---|
| Ask anything | everything | onboarding / KB answer |
| Failure analysis (RCA) | Jenkins, Jira, meetings, code, diagrams, docs | symptom, root cause, flaky or real, tickets, fix |
| Test design & gaps | requirements, test cases, Jira, docs, meetings | covered vs gaps table, new cases in team format |
| Bug triage | Jira, test cases, requirements, docs | duplicates, severity, priority, affected tests |
| Framework coding help | both frameworks + standards | code in the team's own classes and helpers |
| Traceability (RTM) | requirements, test cases, Jira | requirement → test ids → automated → bugs |

## CLI

```bash
python -m qabuddy ingest [--full] [--source jira]   # build/update the Pinecone index
python -m qabuddy ask "Why did vwo-selenium-regression #142 fail?" --mode rca
python -m qabuddy search "Is VWO-33 a duplicate?"   # retrieval only, with the trace
python -m qabuddy eval                              # retrieval ablations (dense/BM25/hybrid/full)
python -m qabuddy sync-jira --jql "project = VWO"   # pull tickets, then ingest
python -m qabuddy serve                             # API + built UI on :8300
```

## Tests

18 regression tests pin the chunkers, tokenizer, citation parsing and secret redaction.
No services required:

```bash
python -m pytest -q tests
```

## Configuration

All settings live in `.env` (see `.env.example`): embeddings, Pinecone, reranker, LLM
fallback list, retrieval knobs (`PREFETCH_K`, `RERANK_CANDIDATES`, `FINAL_K`,
`CONTEXT_TOKENS`) and optional Jira credentials. Provider switches:
`EMBED_PROVIDER=openrouter|openai|ollama`, `RERANK_PROVIDER=jina|local|none`,
`LLM_PROVIDER=commandcode|openrouter|groq|openai|ollama` (default `commandcode`
with `deepseek/deepseek-v4-flash`; set `CMD_API_KEY`).

## Known limits

* The answer LLM runs on the Command Code provider with `deepseek/deepseek-v4-flash`;
  a comma-separated `LLM_MODEL` list still falls through to the next id on 404/429.
* Reasoning-style free models spend part of the token budget on hidden reasoning, so
  answers are slower (tens of seconds); the mode budgets are set generously for this.
* Pinecone free tier: one serverless index, ~2 GB.
* Grounding rules reduce, but do not eliminate, model errors: answers cite sources so a
  human can check them, and the UI flags any answer without citations.

## License

**Tarun Kumar Babbar License** — licensed to Tarun Kumar Babbar. See [LICENSE](LICENSE).

Built on the original chapter-12 blueprint (multi-source hybrid RAG), reworked to run
entirely on hosted/free services.
