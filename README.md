# Podcast Summarizer: Backend API

FastAPI service for the **Automatic Podcast Summarization System**. It accepts podcast audio (uploads, direct audio links or RSS episodes), transcribes it with timestamps and speaker labels, and produces grounded AI summaries: short and detailed summaries, key takeaways, chapters, keywords, quotes checked against the transcript, and actionable insights labelled by source.

The frontend lives in a separate repository (`podcast-summarizer-frontend`).

## Features

- **Authentication.** Register, sign in, sign out everywhere, change password and delete account. Passwords are hashed with Argon2id. Sessions are JWTs (HS256), revoked through a per-user token version. Sign-in attempts are rate-limited.
- **Ingestion**
  - Streamed uploads with checks on extension, size and magic bytes, plus duplicate detection by SHA-256.
  - Public audio links, RSS 2.0 and Atom feeds, and Apple Podcasts show links (resolved through the iTunes lookup API to the show's public RSS feed).
  - An SSRF-safe fetcher: public IP addresses only, each redirect re-validated, and size caps.
  - YouTube, Spotify and other DRM or ToS-restricted platforms are refused.
- **Processing pipeline.** Stages are validate → preprocess → transcribe → summarize. It runs as a Postgres-backed job queue with:
  - an atomic job claim, heartbeats and recovery of stale jobs
  - automatic retries with backoff
  - rate-limit deferral that doesn't consume an attempt
  - checkpoints, so a retry resumes from the last finished stage
- **Speech-to-text**
  - Deepgram Nova-3 (default) gives speaker diarization and utterances.
  - Groq Whisper is the alternative; long audio is split into chunks with per-chunk checkpoints.
- **Summarization**
  - Uses Gemini (default, with a model fallback chain) or any OpenAI-compatible API.
  - Single pass for transcripts up to about 100K tokens; longer ones use resumable map-reduce.
  - Output uses a strict JSON schema.
- **Faithfulness checks**
  - Every quote is fuzzy-matched against the transcript; unverifiable quotes are dropped.
  - Chapter times come from real segments.
  - Insights citing invalid segments are relabelled as AI suggestions.
  - Statistics on what was removed are stored with the summary.
- **Playback.** Signed, expiring audio URLs with HTTP Range support for seeking. Local storage is used in development; Cloudflare R2 (or any S3-compatible store) in production.
- **Search.** Library filtering, sorting and pagination, plus full-text search across all of a user's transcripts.
- **Operations**
  - OpenAPI/Swagger docs and a consistent error envelope (`{"error": {code, message, details}}`).
  - Request IDs, structured logging, and a health check that verifies the database.

## Tech stack

| Concern | Choice |
|---|---|
| Framework | FastAPI 0.168 · Starlette · Uvicorn |
| Database | SQLAlchemy 2.1 · Alembic · PostgreSQL (Neon) in production, SQLite locally |
| Auth | PyJWT · argon2-cffi |
| Audio | FFmpeg (bundled via `imageio-ffmpeg`, no system install needed) |
| HTTP | httpx · defusedxml (safe RSS parsing) |
| Storage | Local disk or S3-compatible (boto3 → Cloudflare R2) |
| Tests | pytest (95 tests) |

## Getting started

Requirements: **Python 3.14** (3.12+ works). FFmpeg is installed automatically as a Python package.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

cp .env.example .env        # then fill in the API keys (see below)
alembic upgrade head        # creates the SQLite database in ./data
uvicorn app.main:create_app --factory --reload
```

- API: http://localhost:8000
- Interactive docs (Swagger UI): http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

The app is created by a factory (`create_app`), so always pass `--factory` to Uvicorn.

### API keys

All providers have free tiers. Put the keys in `.env`; never commit that file.

| Variable | Where to get it | Needed for |
|---|---|---|
| `DEEPGRAM_API_KEY` | https://console.deepgram.com (comes with free credit) | Transcription (default provider) |
| `GROQ_API_KEY` | https://console.groq.com/keys | Transcription when `TRANSCRIPTION_PROVIDER=groq` |
| `GEMINI_API_KEY` | https://aistudio.google.com/apikey | Summaries (default provider) |
| `OPENAI_API_KEY` | Any OpenAI-compatible provider | Summaries when `LLM_PROVIDER=openai_compatible` |

Without keys the API still runs. Jobs then fail at the transcription or summarization step with a clear "not configured" message, and `GET /api/meta` reports `transcription_configured` / `llm_configured` so the frontend can warn users before they upload.

Every setting is documented in [.env.example](.env.example).

## Running tests

```bash
pytest                      # 95 tests, SQLite, providers replaced with fakes
```

The suite covers:

- auth and per-user isolation
- upload validation and duplicate detection
- the full pipeline, including retries, deferral, stale-job recovery and checkpoint resume
- Deepgram, Groq and Gemini request and response handling (mocked HTTP)
- SSRF protection and RSS/Atom parsing
- grounding of quotes, chapters and insights
- Alembic migrations

To run the same tests against PostgreSQL:

```bash
TEST_DATABASE_URL=postgresql://user:pass@localhost:5432/podtest pytest --deselect tests/test_migrations.py
```

## Project structure

```
app/
  main.py              # create_app() factory: middleware, routers, lifespan (starts the worker)
  dependencies.py      # Container: settings, DB, storage, provider factories
  core/                # config, database, security (JWT/Argon2), errors, logging, rate limiting
  models/              # SQLAlchemy models: User, Podcast, ProcessingJob, Transcript, Summary, ...
  schemas/             # Pydantic request/response models
  api/routes/          # auth, users, podcasts, misc (search, media, health, meta)
  services/
    ingestion.py       # SSRF-safe fetcher, RSS/Atom/Apple Podcasts resolution
    audio.py           # ffmpeg probe / normalize / split
    storage.py         # local + S3/R2 storage
    transcription/     # Deepgram, Groq Whisper
    llm/               # Gemini, OpenAI-compatible
    summarization/     # prompts, map-reduce summarizer, grounding (faithfulness checks)
    podcasts.py        # upload / URL intake, status building, deletion
  workers/
    queue.py           # Postgres job queue (claim, heartbeat, recovery)
    pipeline.py        # JobRunner: stages, checkpoints, error handling
    runner.py          # WorkerManager (in-process threads) + standalone worker entry point
alembic/               # database migrations
tests/                 # pytest suite
```

## API overview

All endpoints are under `/api`. Full schemas are at `/docs`.

| Method | Path | Purpose |
|---|---|---|
| POST | `/auth/register`, `/auth/login` | Create account / sign in (returns a JWT) |
| GET | `/auth/me` | Current user |
| POST | `/auth/logout` | Sign out on all devices |
| PATCH, DELETE | `/users/me` | Update profile / delete account |
| POST | `/users/me/password` | Change password (returns a fresh token) |
| GET, PUT | `/users/me/settings` | Theme, summary language, playback speed |
| GET | `/podcasts` | Library (search, status/source filter, sort, pagination) |
| GET | `/podcasts/stats` | Dashboard statistics |
| POST | `/podcasts/upload` | Upload an audio file (multipart) |
| POST | `/sources/inspect` | Inspect a link: audio file or feed with episodes |
| POST | `/podcasts/process-url` | Process an audio link or RSS episode |
| GET, PATCH, DELETE | `/podcasts/{id}` | Read / rename / delete |
| GET | `/podcasts/{id}/status` | Live processing status with stage timeline |
| POST | `/podcasts/{id}/retry` | Retry a failed job (resumes from checkpoints) |
| GET | `/podcasts/{id}/transcript` | Timestamped, speaker-labelled transcript |
| GET | `/podcasts/{id}/summary` | Structured summary |
| GET | `/podcasts/{id}/audio-url` | Short-lived playback URL |
| GET | `/search?q=` | Search across all transcripts |
| GET | `/health`, `/meta` | Health check, public configuration |

## Deployment (Render)

The service is designed for the **Render free plan** (512 MB RAM, sleeps after 15 minutes idle, ephemeral disk):

- **Database:** use [Neon](https://neon.tech) free Postgres. Render's free Postgres expires after 30 days.
- **Audio storage:** use [Cloudflare R2](https://developers.cloudflare.com/r2/) (10 GB free, no egress fees). Render's disk is wiped on every deploy and restart, so `STORAGE_BACKEND=local` loses audio in production.
- **Processing:** runs in a background thread inside the web service (`RUN_WORKER_IN_PROCESS=true`), because Render has no free background workers. Jobs are stored in Postgres, so a job interrupted by a restart or spin-down is picked up again automatically.

Steps:

1. Create a Neon project and copy its connection string.
2. Create an R2 bucket. Create an R2 API token with *Object Read & Write* on that bucket. Note the account ID, access key ID and secret.
3. Push this repository to GitHub. In Render choose **New → Blueprint** and select the repo; [render.yaml](render.yaml) defines the service.
4. In the Render dashboard, fill in the secret values marked `sync: false`:
   - `DATABASE_URL`
   - `CORS_ORIGINS` (your Cloudflare Pages URL)
   - `PUBLIC_BASE_URL`
   - `S3_ENDPOINT_URL` (`https://<ACCOUNT_ID>.r2.cloudflarestorage.com`), `S3_BUCKET`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`
   - `DEEPGRAM_API_KEY`, `GEMINI_API_KEY`

   `JWT_SECRET` is generated by Render.
5. Deploy. The start command runs `alembic upgrade head` before starting Uvicorn. Check `https://<service>.onrender.com/api/health`.

In production the app refuses to start with a weak or default `JWT_SECRET`.

## Security notes

- Secrets come only from environment variables. `.env` is git-ignored and `.env.example` contains no real values.
- Passwords use Argon2id. Login timing is equalized for unknown emails. Sign-in is rate-limited per IP and email.
- Every podcast query is scoped to the authenticated user; other users' IDs return 404.
- URL fetching blocks private, loopback and link-local addresses (SSRF), re-checks every redirect, and limits response sizes.
- Uploads are verified by content (magic bytes) as well as by extension.
- The service does not download from DRM-protected or ToS-restricted platforms (YouTube, Spotify, …) and only reads public RSS feeds and direct audio files.
