"""Task 2 streaming demo with st.write_stream.  Run: streamlit run stream_demo.py"""
import streamlit as st
import llm_client as lc

st.title("Streaming demo")
provider = st.selectbox("Provider", lc.available_providers() or ["groq"])
prompt = st.text_input("Prompt", "Explain what a token is in 3 sentences.")
if st.button("Stream"):
    s = lc.chat(provider, [{"role": "user", "content": prompt}], stream=True, tool="stream_demo")
    st.write_stream(s)               # text appears piece by piece
    r = s.result()
    if r.error:
        st.error(r.friendly_error)
    else:
        st.caption(f"time to first token: {r.ttft_s}s | total: {r.latency_s}s | tokens in/out: {r.prompt_tokens}/{r.completion_tokens}")
