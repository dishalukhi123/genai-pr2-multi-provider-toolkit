"""Task 2: terminal chatbot with system/user/assistant history.
Run: python chatbot_cli.py [gemini|groq|openai]
Commands: /trim N (keep last N turns), /show (print history), /quit
The model is STATELESS: every call re-sends the whole history list."""
import sys
import llm_client as lc

provider = sys.argv[1] if len(sys.argv) > 1 else (lc.available_providers() or ["groq"])[0]
history = [{"role": "system", "content": "You are a friendly tutor. Keep answers short."}]
max_turns = None
print(f"Chatting with {provider} / {lc.get_model(provider)}. Type /quit to stop.")
while True:
    user = input("you> ").strip()
    if user == "/quit":
        break
    if user.startswith("/trim"):
        max_turns = int(user.split()[1]); print(f"(keeping last {max_turns} turns)"); continue
    if user == "/show":
        for m in history: print(f"  [{m['role']}] {m['content'][:80]}")
        continue
    history.append({"role": "user", "content": user})
    sent = lc.trim_history(history, max_turns) if max_turns else history
    print("bot> ", end="", flush=True)
    s = lc.chat(provider, sent, stream=True, tool="cli_chat")
    for piece in s:
        print(piece, end="", flush=True)
    r = s.result()
    print(f"\n     [sent {len(sent)} msgs | tokens in/out {r.prompt_tokens}/{r.completion_tokens} | "
          f"first token {r.ttft_s}s | total {r.latency_s}s]")
    if r.error:
        print("ERROR:", r.friendly_error); history.pop(); continue
    history.append({"role": "assistant", "content": r.text})
