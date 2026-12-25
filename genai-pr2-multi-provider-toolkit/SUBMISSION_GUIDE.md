# PR 2 - plan (3 days x 2 hours)

| Day | Do |
|---|---|
| 1 | Setup + keys (Task 1), chat client + streaming (Task 2), pricing table (Task 3) |
| 2 | JSON modes + Pydantic retries (Tasks 4-5), templates / sentiment / translation (Task 6), run the 3 text tools (Task 7) |
| 3 | Story chain (Task 8), vision + invoices (Task 9), app log analysis (Task 10), README, video, GitHub |

## First 15 minutes (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env          # add GEMINI_API_KEY + GROQ_API_KEY, then Cloudflare token + account id
python test_offline.py          # must print ALL TESTS PASSED (no keys needed)
git init
git add .gitignore
git commit -m "Add .gitignore"
git status                      # .env must NOT appear
```

## Cloudflare (free image generation)
1. dash.cloudflare.com -> sign up (free)
2. Workers AI -> "Use REST API" -> **Create API token** (Workers AI template)
3. Copy the **Account ID**. Put both in `.env`. If the call fails, follow Cloudflare's current FLUX.1 schnell docs.

## Model IDs (the brief says: they change!)
Open each provider's models page, copy a CURRENT text model and a vision model into `.env`, and write the date in
`MODEL_IDS_DATE_CHECKED`. If Groq says a model does not support `json_schema` or a parameter, copy the error into
your notebook - it counts as a finding.

## Commits (3+ meaningful)
1. `.gitignore` + project skeleton
2. llm_client + schemas + notebook experiments + results CSVs
3. app + story chain + invoice extractor
4. README + screenshots + calls_log.csv

## Before you push
```powershell
git grep -i "AIza"
git grep -i "gsk_"
```
Both must print nothing. Run the notebook with **Restart & Run All**, then File -> Download as HTML, and add it to the repo.

## What the markers look for
- Video: face visible all the time, never open `.env` on screen; live demo of provider switch, quiz maker, story chain and invoice extraction.
- Explain in your own words: tokens/cost (why Gujarati costs more), stateless chat, JSON mode vs schema, Pydantic retry example, chaining + failure handling, how vision gets images, provider comparison and your pick.
- 6 invoices: 3 fake (`make_sample_invoices.py`) + 3 public templates you add to `samples/` and type the ground truth for in `samples/ground_truth.json`.
