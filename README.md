# LinkedIn AI Auto-Posting Agent

An automated Python agent that collects daily AI and emerging technology news, generates a professional LinkedIn post and accompanying image, tracks history in SQLite to avoid duplicates, and publishes one post per day to a personal LinkedIn profile via GitHub Actions.

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python (`>=3.11`) |
| Package & Environment Manager | `uv` |
| News Collection | RSS + `feedparser` |
| Post Generation | Groq API |
| Image Generation | Gemini API |
| Storage & Deduplication | SQLite |
| Publishing | Official LinkedIn REST API |
| Automation | GitHub Actions |

---

## Current Progress

- [x] **LinkedIn Developer App & OAuth:** Configured `Share on LinkedIn` and `Sign In with LinkedIn using OpenID Connect` (`openid profile w_member_social`), retrieved member ID (`sub`), and verified text-only publishing (`201 Created` on `POST https://api.linkedin.com/rest/posts`, `LinkedIn-Version: 202610`).
- [x] **Python + `uv` Setup:** Initialized project (`pyproject.toml`, `uv.lock`) with Python `3.11` and installed core packages (`requests`, `python-dotenv`, `feedparser`, `groq`).
- [x] **Secret Hygiene:** Added `.gitignore` and `.env.example` template.
- [x] **RSS News Collection:** Fetch, filter, and deduplicate AI/tech articles.
- [x] **Groq Integration:** Generate concise, professional LinkedIn posts with verified source links.
- [ ] **Gemini Image Generation:** Generate a relevant image/poster per post.
- [x] **SQLite Integration:** Persist fetched articles and published post history.
- [ ] **LinkedIn Image Upload & Post:** Upload generated images and publish image posts.
- [ ] **GitHub Actions Automation:** Daily scheduled workflow.

---

## Project Files (Current)

- `pyproject.toml` — Project metadata, Python version constraint, and direct dependencies.
- `uv.lock` — Locked dependency versions for reproducible local and CI installs.
- `.gitignore` — Excludes `.env`, `.venv/`, caches, local SQLite databases, and temporary outputs.
- `.env.example` — Template listing required environment variables.
- `linkedin_agent/rss_collector.py` — RSS news fetcher, AI relevance scorer, deduplicator, and URL verifier.
- `linkedin_agent/storage.py` — SQLite persistence for articles, post history, daily 1-post limit, and error logging.
- `linkedin_agent/post_generator.py` — Groq LLM LinkedIn post generator and plain-text/URL validator.
- `tests/test_rss_collector.py` — Unit tests for the RSS collector module.
- `tests/test_storage.py` — Unit tests for the SQLite storage module.
- `tests/test_post_generator.py` — Unit tests for the Groq post generator module.

---

## Local Setup

1. **Install dependencies with `uv`:**
   ```bash
   uv sync
   ```
2. **Verify the dependency tree:**
   ```bash
   uv tree
   ```
3. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your credentials locally (never commit `.env`):
   - `GROQ_API_KEY`
   - `GEMINI_API_KEY`
   - `LINKEDIN_ACCESS_TOKEN`
   - `LINKEDIN_MEMBER_ID`
