# Generative AI - PR 2: Multi-Provider AI Toolkit
Red & White Skill Education | Name: _your name_ | GRID: _your id_ | Date: _date_

One Streamlit app with a **provider switcher (Gemini / Groq / optional OpenAI)** and five tools that return
**validated structured output**: WhatsApp Reply Assistant, JSON Generator, Notes Quiz Maker, Story Image Creator,
Invoice Extractor.

**Video:** _paste Drive / YouTube (unlisted) link_ (file `GenAI_PR2_YourName_GRID.mp4`)

## Setup (100% free path)
```bash
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env           # Mac/Linux: cp .env.example .env   -> add your keys
streamlit run app.py
```
Free keys: Gemini (aistudio.google.com/apikey), Groq (console.groq.com/keys), Cloudflare Workers AI
(API token + Account ID for FLUX image generation). OpenAI is optional (needs prepaid billing) - not used.

## Models used (copied from provider docs on ____ 2026)
| Provider | Text model | Vision model |
|---|---|---|
| Gemini | | |
| Groq | | |
| Cloudflare | `@cf/black-forest-labs/flux-1-schnell` | - |

## Results
### Token study (Task 1)
_Paste `results/token_study.csv` table + 1 line on why Hindi/Gujarati cost more._
### Provider comparison + cost (Task 3)
_Paste table. Monthly cost of 1,000 WhatsApp replies/day. Sources + date checked._
### JSON reliability, 20 runs each (Task 4)
_Paste `results/json_modes.csv` (parse-success %, schema-valid %)._
### Pydantic retry statistics (Task 5)
_Paste `results/retry_stats.csv` (success on attempt 1 / 2 / 3 / fail)._
### Invoice extractor accuracy (Task 9)
_Paste `results/invoice_accuracy.csv` summary: per-field accuracy, flagged invoices, where it fails._
### Provider log analysis (Task 10)
_Paste `results/provider_log_summary.csv`: fastest, cheapest, most valid JSON._

## Screenshots
`screenshots/` - 6 app screenshots (provider switch, reply assistant, JSON generator, quiz, story/storybook, invoice + log).

## Files
`app.py` `llm_client.py` `schemas.py` `story_chain.py` `eval_invoices.py` `make_sample_invoices.py`
`chatbot_cli.py` `stream_demo.py` `test_offline.py` `GenAI_PR2.ipynb` (+ `.html` export) `calls_log.csv`
`requirements.txt` `.env.example` `pricing.json` `samples/` `results/`

## Privacy
Only made-up chats, my own study notes and fake / public sample invoices were used. Free tiers may use data.

## AI-use declaration
I used AI (Claude) for: ____ (e.g. starter code scaffolding, debugging). I read and understood all code, and all
explanations in the notebook and video are in my own words.
