"""Offline tests (no API keys needed). Run: python test_offline.py
They use FAKE model replies to prove the retry loop, validators, story chain and invoice scoring work."""
import json, os, shutil, tempfile
from pathlib import Path
import llm_client as lc
import schemas

def fake(replies):
    """chat_fn that returns the given replies one by one."""
    it = iter(replies); calls = []
    def f(provider, msgs, model=None, tool="", json_mode=None, schema=None, log=False, **p):
        calls.append(msgs); return lc.LLMResult(text=next(it), provider=provider, model="fake",
                                                prompt_tokens=10, completion_tokens=5, latency_s=0.01)
    f.calls = calls
    return f

GOOD_QUIZ = json.dumps({"questions": [{"question": "What is 2+2?", "options": ["3", "4", "5", "6"],
                                       "correct_index": 1, "explanation": "basic maths"}]})

def test_retry_loop():
    os.chdir(tempfile.mkdtemp())
    # fails twice (bad JSON, bad schema) then succeeds -> attempt 3, and error was sent back
    f = fake(["not json at all", json.dumps({"questions": [{"question": "x?"}]}), "```json\n" + GOOD_QUIZ + "\n```"])
    r = lc.get_structured(schemas.Quiz, [{"role": "user", "content": "q"}], chat_fn=f, mode="prompt")
    assert r.success and r.attempts == 3, (r.success, r.attempts)
    assert "invalid" in f.calls[2][-1]["content"].lower()      # validation error was sent back
    f2 = fake(["bad", "bad", "bad"])
    r2 = lc.get_structured(schemas.Quiz, [{"role": "user", "content": "q"}], chat_fn=f2, mode="prompt")
    assert not r2.success and r2.outcome == "fail"
    assert Path("calls_log.csv").exists()
    print("ok retry loop")

def test_validators():
    good = dict(vendor="A", number="1", date="2026-01-01", currency="USD",
                line_items=[dict(description="x", quantity=2, unit_price=5, amount=10)], subtotal=10, tax=1, total=11)
    schemas.Invoice.model_validate(good)
    for bad in (dict(good, subtotal=11), dict(good, total=12)):
        try: schemas.Invoice.model_validate(bad); raise SystemExit("should fail")
        except ValueError: pass
    try: schemas.ImagePrompts.model_validate({"prompts": ["a cat"]}, context={"n": 1, "character": "red fox"}); raise SystemExit("x")
    except ValueError: pass
    schemas.ImagePrompts.model_validate({"prompts": ["a Red Fox runs"]}, context={"n": 1, "character": "red fox"})
    try: schemas.DatasetRows.model_validate({"rows": [{"a": 1}]}, context={"n": 2}); raise SystemExit("x")
    except ValueError: pass
    s = schemas.strict_schema(schemas.Invoice.model_json_schema())
    assert s["additionalProperties"] is False
    print("ok validators")

def test_story_chain_and_resume():
    import story_chain
    os.chdir(tempfile.mkdtemp())
    story = {"title": "Robo Kite", "character_description": "a small blue robot with round yellow eyes",
             "scenes": [{"number": i, "text": f"Scene {i} happens here today.", "visual": f"visual {i}"} for i in (1, 2, 3)]}
    ch = story["character_description"]
    prompts = {"prompts": [f"watercolor, {ch}, scene {i}" for i in (1, 2, 3)]}
    f = fake([json.dumps(story), json.dumps(prompts)])
    calls = {"n": 0}
    def img(prompt):
        calls["n"] += 1
        if calls["n"] == 2: return dict(image=None, error="HTTP 429 rate limit", retries=3)
        return dict(image=lc.placeholder_image("ok"), error=None, retries=0)
    st = story_chain.run_story_chain("idea", "watercolor", "groq", run_id="t1", chat_fn=f, image_fn=img)
    assert st["done"] and "2" in st["placeholders"] and len(st["images"]) == 3
    assert Path(st["storybook"]).exists()
    # resume: story+prompts come from the checkpoint (no LLM calls: fake() would raise StopIteration)
    st2 = story_chain.run_story_chain("idea", "watercolor", "groq", run_id="t1", chat_fn=fake([]), image_fn=img)
    assert st2["done"]
    print("ok story chain + checkpoint resume + placeholder")

def test_invoice_eval():
    import eval_invoices
    shutil.rmtree("samples", ignore_errors=True)
    os.system(f"python {Path(__file__).parent / 'make_sample_invoices.py'} > /dev/null")
    gt = json.loads(Path("samples/ground_truth.json").read_text())
    names = list(gt)
    replies = [json.dumps(gt[n]) for n in names]
    replies[1] = json.dumps(dict(gt[names[1]], total=999))          # wrong total x3 attempts -> flagged
    replies = [replies[0]] + [replies[1]] * 3 + [replies[2]]
    df = eval_invoices.evaluate("groq", chat_fn=fake(replies))
    assert df.loc[0, "field_accuracy"] == 1.0 and bool(df.loc[1, "flag_for_review"]) and df.loc[2, "field_accuracy"] == 1.0
    print("ok invoice eval + flagging")

if __name__ == "__main__":
    here = os.getcwd()
    for t in (test_retry_loop, test_validators, test_story_chain_and_resume):
        os.chdir(here); t()
    os.chdir(here)
    import sys; sys.path.insert(0, here)
    # invoice test needs samples in a temp dir
    d = tempfile.mkdtemp(); os.chdir(d); test_invoice_eval()
    print("ALL TESTS PASSED")
