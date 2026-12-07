# LinkedIn AI Auto-Posting Agent

An automated Python agent that collects daily AI and emerging technology news, generates a professional LinkedIn post and accompanying poster image, tracks history in SQLite to avoid duplicates, and publishes one post per day to a personal LinkedIn profile via GitHub Actions.

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python (`>=3.11`) |
| Package & Environment Manager | `uv` |
| News Collection | RSS + `feedparser` |
| Post Generation | Groq API (`openai/gpt-oss-120b` + fallbacks) |
| Image Generation | Cloudflare Workers AI (`@cf/black-forest-labs/flux-1-schnell`, primary) + Gemini Image API (optional) |
| Storage & Deduplication | SQLite (`data/agent.db`) |
| Publishing | Official LinkedIn REST API (`LinkedIn-Version: 202610`) |
| Automation | GitHub Actions (`15:30 UTC` / `9:00 PM IST` daily + `17:30 UTC` backup) |

---

## Progress

- [x] **LinkedIn Developer App & OAuth:** Configured `Share on LinkedIn` and `Sign In with LinkedIn using OpenID Connect` (`openid profile w_member_social`), retrieved member ID (`sub`), and verified publishing (`LinkedIn-Version: 202610`).
- [x] **Python + `uv` Setup:** Initialized project (`pyproject.toml`, `uv.lock`) with Python `3.11` and installed core packages (`requests`, `python-dotenv`, `feedparser`, `groq`).
- [x] **Secret Hygiene:** Added `.gitignore` and `.env.example` template.
- [x] **RSS News Collection:** Fetch, filter, deduplicate, and URL-verify AI/tech articles (`linkedin_agent/rss_collector.py`).
- [x] **SQLite Integration:** Persist articles, post history, daily 1-post limit, and error logs (`linkedin_agent/storage.py`).
- [x] **Groq Integration:** Generate and validate plain-text LinkedIn posts + visual prompts (`linkedin_agent/post_generator.py`).
- [x] **Image Generation:** Generate and validate JPEG/PNG poster images via Cloudflare Workers AI free tier, with optional Gemini fallback (`linkedin_agent/image_generator.py`).
- [x] **LinkedIn Image Upload & Post:** Register upload, `PUT` binary image, and publish to personal feed (`linkedin_agent/linkedin_publisher.py`).
- [x] **Daily Pipeline & GitHub Actions:** End-to-end runner (`linkedin_agent/main.py`) and scheduled workflow (`.github/workflows/daily_post.yml`).

---

## Project Structure

- `linkedin_agent/rss_collector.py` — RSS news fetcher, AI relevance scorer, deduplicator, and HTTP link verifier.
- `linkedin_agent/storage.py` — SQLite persistence (`data/agent.db`), daily 1-post limit, and error tracking.
- `linkedin_agent/post_generator.py` — Groq post generator with plain-text sanitization and URL/content validation.
- `linkedin_agent/image_generator.py` — Cloudflare Flux Schnell / Gemini image generator with magic-byte format validation.
- `linkedin_agent/linkedin_publisher.py` — LinkedIn REST 3-step image upload & post publisher (`LinkedIn-Version: 202610`).
- `linkedin_agent/main.py` — Daily orchestrator (`--dry-run` and live publish modes).
- `.github/workflows/daily_post.yml` — Automated daily GitHub Actions workflow (`15:30 UTC` / `9:00 PM IST` primary, `17:30 UTC` backup) with SQLite commit-back.
- `tests/` — Unit tests covering all modules (`uv run python -m unittest discover -s tests -v`).

---

## Local Usage

1. **Install dependencies with `uv`:**
   ```bash
   uv sync
   ```
2. **Configure `.env` locally (never commit `.env`):**
   Copy `.env.example` to `.env` and fill in:
   - `GROQ_API_KEY`
   - `CLOUDFLARE_ACCOUNT_ID`
   - `CLOUDFLARE_API_TOKEN`
   - `GEMINI_API_KEY` *(optional fallback if billing/free-tier is enabled on your Google Cloud project)*
   - `LINKEDIN_ACCESS_TOKEN`
   - `LINKEDIN_MEMBER_ID`
3. **Run unit tests:**
   ```bash
   uv run python -m unittest discover -s tests -v
   ```
4. **Test the full pipeline safely without posting:**
   ```bash
   uv run python -m linkedin_agent.main --dry-run
   ```
5. **Run a live post (publishes to LinkedIn at most once per UTC day):**
   ```bash
   uv run python -m linkedin_agent.main
   ```

---

## GitHub Actions Setup (Automated Daily Posting)

1. In your GitHub repository, open **Settings → Secrets and variables → Actions → New repository secret** and add:
   - `GROQ_API_KEY`
   - `CLOUDFLARE_ACCOUNT_ID`
   - `CLOUDFLARE_API_TOKEN`
   - `LINKEDIN_ACCESS_TOKEN`
   - `LINKEDIN_MEMBER_ID`
   - *(Optional)* `GEMINI_API_KEY`
2. Open the **Actions** tab → **Daily LinkedIn AI Post** → **Run workflow** with `dry_run: true` first to verify cloud execution.
3. **Token expiry reminder:** Standard LinkedIn 3-legged OAuth access tokens expire after 60 days; regenerate `LINKEDIN_ACCESS_TOKEN` and update the GitHub Secret before expiry.
