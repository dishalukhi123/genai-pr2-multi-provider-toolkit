"""Multi-Provider AI Toolkit - Streamlit app.   Run:  streamlit run app.py

Sidebar: provider + model switcher, per-call tokens / latency / cost, call-log summary.
Tabs: Reply Assistant | JSON Generator | Quiz Maker | Story Image Creator | Invoice Extractor
"""
import json
import re
import time

import pandas as pd
import streamlit as st

import llm_client as lc
import schemas
import story_chain

st.set_page_config(page_title="AI Toolkit", page_icon="🧰", layout="wide")
st.title("🧰 Multi-Provider AI Toolkit")

# ------------------------------------------------------------------- sidebar
providers = lc.available_providers()
with st.sidebar:
    st.header("⚙️ Provider")
    if not providers:
        st.error("No API key found. Copy .env.example to .env and add GEMINI_API_KEY or GROQ_API_KEY.")
        st.stop()
    provider = st.selectbox("Provider", providers)
    model = st.text_input("Text model ID", lc.get_model(provider))
    vmodel = st.text_input("Vision model ID", lc.get_model(provider, vision=True))
    mode_label = st.radio("JSON mode", ["json_object (JSON mode)", "schema (response_schema)", "prompt only"], index=0,
                          help="Groq: json_object needs the word JSON in the prompt (added for you). "
                               "Strict schemas work only on some models.")
    mode = {"json": "json_object", "sche": "schema", "prom": "prompt"}[mode_label[:4]]
    st.session_state.setdefault("last_stats", None)
    st.divider()
    st.subheader("Last call")
    stats_box = st.empty()
    st.divider()
    with st.expander("📈 Call log summary"):
        if lc.LOG_FILE.exists():
            log = pd.read_csv(lc.LOG_FILE)
            st.write(f"{len(log)} calls logged")
            g = log.groupby("provider").agg(calls=("success", "size"), ok_rate=("success", "mean"),
                                            avg_latency=("latency_s", "mean"),
                                            tokens=("total_tokens", "sum")).round(2)
            st.dataframe(g)
        else:
            st.caption("calls_log.csv appears after the first call.")


def show_stats(label, latency, pt, ct, cost=None, retries=0):
    cost_txt = f"${cost:.6f}" if cost is not None else "n/a (fill pricing.json)"
    st.session_state.last_stats = (f"**{label}**  \n⏱ {latency}s  \n🔤 in {pt} / out {ct} tokens  \n"
                                   f"💰 est. {cost_txt}  \n🔁 retries {retries}")
    stats_box.markdown(st.session_state.last_stats)


if st.session_state.last_stats:
    stats_box.markdown(st.session_state.last_stats)


def show_error(msg):
    st.error(msg)


def run_structured(model_cls, messages, tool, context=None, m=None, **kw):
    """Call get_structured with the sidebar choices and update the sidebar stats."""
    r = lc.get_structured(model_cls, messages, provider=provider, mode=m or mode, context=context,
                          tool=tool, model=kw.pop("model", model), **kw)
    last = r.last
    show_stats(tool, round(r.latency_s, 2), r.prompt_tokens, r.completion_tokens,
               lc.estimate_cost(provider, r.prompt_tokens, r.completion_tokens), r.attempts - 1)
    if not r.success:
        if last is not None and not last.ok:
            show_error(last.friendly_error)
        else:
            show_error(f"Validation failed after {r.attempts} attempts: {r.errors[-1] if r.errors else ''}")
    return r


tab1, tab2, tab3, tab4, tab5 = st.tabs(["💬 Reply Assistant", "🧾 JSON Generator", "📝 Quiz Maker",
                                        "📖 Story Image Creator", "🧮 Invoice Extractor"])

# ======================================================= 1. WhatsApp Reply Assistant
with tab1:
    st.subheader("WhatsApp Reply Assistant")
    st.caption("Use made-up messages only - never real chats or personal data.")
    msg = st.text_area("Incoming message", "Bhai kal ki meeting cancel ho gayi, tu aaj free hai kya?", height=90)
    c1, c2, c3, c4 = st.columns(4)
    relationship = c1.selectbox("Relationship", ["friend", "family", "boss", "colleague", "teacher", "stranger"])
    tone = c2.selectbox("Tone", ["friendly", "formal", "funny", "apologetic", "firm", "warm"])
    language = c3.selectbox("Language", ["English", "Hindi", "Gujarati", "Hinglish"])
    length = c4.selectbox("Length", ["very short", "short", "medium"])
    if st.button("Suggest replies", type="primary"):
        if not msg.strip():
            st.warning("Type a message first.")
        else:
            prompt = (f"You help reply to a WhatsApp message.\nIncoming message: \"{msg}\"\n"
                      f"Relationship to sender: {relationship}\nTone: {tone}\nLanguage: {language}\n"
                      f"Length: {length}\nGive exactly 3 different reply options and the sentiment of the "
                      "incoming message (positive/neutral/negative). "
                      'Return JSON: {"incoming_sentiment": "...", "replies": ["...", "...", "..."]}')
            with st.spinner("Thinking..."):
                r = run_structured(schemas.ReplyOptions, [{"role": "user", "content": prompt}], "reply_assistant")
            if r.success:
                icon = {"positive": "🟢", "neutral": "🟡", "negative": "🔴"}[r.obj.incoming_sentiment]
                st.markdown(f"Incoming sentiment: {icon} **{r.obj.incoming_sentiment}**")
                for i, rep in enumerate(r.obj.replies, 1):
                    st.info(f"**Option {i}:** {rep}")

# ============================================================ 2. JSON Generator
with tab2:
    st.subheader("JSON Generator")
    desc = st.text_area("Describe the dataset", "Students with name, age (17-25), city in Gujarat, and marks out of 100", height=80)
    n_rows = st.slider("Row count", 1, 30, 5)
    if st.button("Generate JSON", type="primary"):
        prompt = (f"Generate a JSON object with a key \"rows\" holding an array of exactly {n_rows} objects. "
                  f"Dataset: {desc}. Use made-up data only. All rows must have the same keys.")
        with st.spinner("Generating..."):
            # dict[str, Any] cannot be a strict response_schema -> use JSON mode for this tool
            r = run_structured(schemas.DatasetRows, [{"role": "user", "content": prompt}], "json_generator",
                               context={"n": n_rows}, m="json_object" if mode == "schema" else None)
        if r.success:
            st.session_state.json_rows = r.obj.rows
    if st.session_state.get("json_rows"):
        rows = st.session_state.json_rows
        st.success(f"✅ Valid JSON array with {len(rows)} rows")
        st.dataframe(pd.DataFrame(rows))
        st.download_button("⬇️ Download JSON", json.dumps(rows, indent=2, ensure_ascii=False),
                           file_name="dataset.json", mime="application/json")

# ================================================================= 3. Quiz Maker
with tab3:
    st.subheader("Notes Quiz Maker")
    notes = st.text_area("Paste your study notes (200-800 words)", height=220, key="notes")
    words = len(notes.split())
    st.caption(f"{words} words")
    n_q = st.slider("Number of questions", 3, 10, 5)
    if st.button("Make quiz", type="primary"):
        if words < 200 or words > 800:
            st.warning("Please paste between 200 and 800 words of notes.")
        else:
            prompt = (f"Using ONLY the notes below, write exactly {n_q} multiple-choice questions. Each has 4 "
                      "options, correct_index (0-3) and a short explanation. Every question must be answerable "
                      f"from the notes.\nReturn JSON like {{\"questions\": [{{\"question\": \"...\", "
                      f"\"options\": [\"a\",\"b\",\"c\",\"d\"], \"correct_index\": 0, \"explanation\": \"...\"}}]}}"
                      f"\n\nNOTES:\n{notes}")
            with st.spinner("Writing questions..."):
                r = run_structured(schemas.Quiz, [{"role": "user", "content": prompt}], "quiz_maker",
                                   context={"n": n_q})
            if r.success:
                st.session_state.quiz = r.obj.model_dump()
                st.session_state.quiz_done = False
    if st.session_state.get("quiz"):
        quiz = st.session_state.quiz
        with st.form("quiz_form"):
            answers = []
            for i, q in enumerate(quiz["questions"]):
                answers.append(st.radio(f"Q{i+1}. {q['question']}", q["options"], index=None, key=f"q{i}"))
            submitted = st.form_submit_button("Submit answers")
        if submitted:
            score = 0
            for i, (q, a) in enumerate(zip(quiz["questions"], answers)):
                correct = q["options"][q["correct_index"]]
                if a == correct:
                    score += 1
                    st.success(f"Q{i+1} ✅ {correct} - {q['explanation']}")
                else:
                    st.error(f"Q{i+1} ❌ your answer: {a}. Correct: {correct} - {q['explanation']}")
            st.metric("Score", f"{score} / {len(quiz['questions'])}")

# ====================================================== 4. Story Image Creator
with tab4:
    st.subheader("Story Image Creator")
    st.caption("Chain: idea+style → story JSON → image prompts → FLUX.1 images (Cloudflare) → storybook")
    idea = st.text_input("Story idea", "a shy robot who learns to fly a kite")
    style = st.text_input("Art style", "soft watercolor children's book illustration")
    resume_id = st.text_input("Resume run ID (optional)", "", help="Paste an earlier run ID to continue from its checkpoint")
    if st.button("Create storybook", type="primary"):
        status_box = st.container()
        lines = {}

        def on_status(step, status, detail=""):
            icon = {"running": "⏳", "done": "✅", "failed": "❌"}[status]
            lines[step] = f"{icon} **{step}** {detail}"
            status_box.empty()
            with status_box:
                for v in lines.values():
                    st.markdown(v)

        with st.spinner("Running the chain (images can take a little while)..."):
            state = story_chain.run_story_chain(idea, style, provider, run_id=resume_id.strip() or None,
                                                on_status=on_status, mode="json_object" if mode == "schema" else mode)
        st.session_state.story_state = state
    state = st.session_state.get("story_state")
    if state:
        st.caption(f"Run ID: `{state['run_id']}` (use it to resume if a step failed)")
        if state.get("story"):
            st.header(state["story"]["title"])
            for sc, img in zip(state["story"]["scenes"], state.get("images", [])):
                st.image(img, width=600, caption=f"Scene {sc['number']}")
                st.write(sc["text"])
            if state.get("placeholders"):
                st.warning(f"Placeholders used for scenes {list(state['placeholders'])}. Fix the issue and resume with the run ID.")
        if not state.get("done"):
            st.error("Chain stopped early: " + "; ".join(f"{k}: {v}" for k, v in state["status"].items() if "FAILED" in v))
        with st.expander("Per-step status / checkpoint"):
            st.json(state["status"])

# =============================================================== 5. Invoice Extractor
with tab5:
    st.subheader("Invoice Extractor")
    st.caption("Use fake or public sample invoices only. Needs a vision model (set in the sidebar).")
    files = st.file_uploader("Upload invoice images", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
    if files and st.button("Extract", type="primary"):
        rows, details = [], {}
        for f in files:
            mime = "image/jpeg" if f.name.lower().endswith(("jpg", "jpeg")) else "image/png"
            data = f.getvalue()
            with st.spinner(f"Reading {f.name}..."):
                msgs = [lc.image_message("Extract the invoice data from this image. Numbers only (no currency "
                                         "symbols). Dates as YYYY-MM-DD.", [data], mime)]
                r = run_structured(schemas.Invoice, msgs, "invoice_extractor", model=vmodel)
            row = {"file": f.name, "status": "OK" if r.success else "NEEDS HUMAN REVIEW", "attempts": r.attempts}
            if r.success:
                o = r.obj
                row.update(vendor=o.vendor, number=o.number, date=o.date, currency=o.currency,
                           subtotal=o.subtotal, tax=o.tax, total=o.total, n_lines=len(o.line_items), flag_reason="")
                details[f.name] = o.model_dump()
            else:
                row["flag_reason"] = (r.errors[-1] if r.errors else "unknown")[:200]
            rows.append(row)
        st.session_state.inv_df = pd.DataFrame(rows)
        st.session_state.inv_details = details
    if st.session_state.get("inv_df") is not None:
        df = st.session_state.inv_df
        st.dataframe(df)
        bad = (df["status"] != "OK").sum()
        (st.warning if bad else st.success)(f"{bad} invoice(s) flagged for human review" if bad else "All invoices passed the arithmetic checks")
        st.download_button("⬇️ Export CSV", df.to_csv(index=False), file_name="invoices.csv", mime="text/csv")
        for name, d in st.session_state.inv_details.items():
            with st.expander(f"Line items - {name}"):
                st.dataframe(pd.DataFrame(d["line_items"]))
