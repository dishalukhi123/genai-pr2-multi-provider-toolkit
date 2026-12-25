"""story_chain.py - Task 8: idea + style -> story JSON -> image prompts -> images -> storybook.

Error handling (required by the brief):
  * every step is VALIDATED (Pydantic models in schemas.py)
  * API calls are RETRIED with backoff (chat retries + generate_image backoff)
  * a CHECKPOINT JSON is written after every step, so a failed run can RESUME
  * if an image fails, a PLACEHOLDER image is used and the failure is logged
  * a status callback reports per-step status to the UI
"""
import json
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

import llm_client as lc
import schemas

CHECKPOINT_DIR = Path("checkpoints")
OUTPUT_DIR = Path("outputs")


def _noop(step, status, detail=""):
    pass


def save_checkpoint(state: dict):
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    (CHECKPOINT_DIR / f"{state['run_id']}.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


def load_checkpoint(run_id: str) -> Optional[dict]:
    p = CHECKPOINT_DIR / f"{run_id}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def build_storybook_html(state: dict, out_dir: Path) -> Path:
    story = state["story"]
    parts = [f"<html><head><meta charset='utf-8'><title>{story['title']}</title></head>"
             "<body style='font-family:Georgia;max-width:760px;margin:auto'>",
             f"<h1>{story['title']}</h1><p><i>Style: {state['style']}</i></p>"]
    for sc, img in zip(story["scenes"], state["images"]):
        flag = " (placeholder)" if state.get("placeholders", {}).get(str(sc["number"])) else ""
        parts.append(f"<h3>Scene {sc['number']}{flag}</h3><img src='{Path(img).name}' width='700'>"
                     f"<p>{sc['text']}</p>")
    parts.append("</body></html>")
    html = out_dir / "storybook.html"
    html.write_text("\n".join(parts), encoding="utf-8")
    return html


def run_story_chain(idea: str, style: str, provider: str, run_id: Optional[str] = None,
                    on_status: Callable = _noop, chat_fn: Optional[Callable] = None,
                    image_fn: Optional[Callable] = None, mode: str = "json_object") -> dict:
    """Run (or RESUME, if run_id has a checkpoint) the whole chain. Returns the state dict."""
    image_fn = image_fn or lc.generate_image
    state = (load_checkpoint(run_id) if run_id else None) or {
        "run_id": run_id or uuid.uuid4().hex[:8], "idea": idea, "style": style,
        "provider": provider, "story": None, "prompts": None, "images": [],
        "placeholders": {}, "status": {}, "done": False}
    out_dir = OUTPUT_DIR / state["run_id"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- step 1: story JSON ------------------------------------------------
    if state["story"] is None:
        on_status("1 story", "running")
        sr = lc.get_structured(
            schemas.Story,
            [{"role": "user", "content":
              f"Write a short children's story (3 or 4 scenes) about: {idea}. Visual style: {style}. "
              "Give the main character ONE fixed visual description (at least 20 characters) "
              "that stays the same in every picture."}],
            provider=provider, mode=mode, tool="story_step1", chat_fn=chat_fn)
        if not sr.success:
            state["status"]["1 story"] = "FAILED: " + (sr.errors[-1] if sr.errors else "unknown")
            on_status("1 story", "failed", state["status"]["1 story"])
            save_checkpoint(state)
            return state
        state["story"] = sr.obj.model_dump()
        state["status"]["1 story"] = f"ok (attempt {sr.attempts})"
        save_checkpoint(state)
    on_status("1 story", "done", state["status"].get("1 story", ""))

    story = state["story"]
    n, ch = len(story["scenes"]), story["character_description"]

    # ---- step 2: image prompts (same character description in each) ---------
    if state["prompts"] is None:
        on_status("2 prompts", "running")
        scenes_txt = "\n".join(f"Scene {s['number']}: {s['visual']}" for s in story["scenes"])
        pr = lc.get_structured(
            schemas.ImagePrompts,
            [{"role": "user", "content":
              f"Write {n} image-generation prompts, one per scene, in this style: {style}.\n"
              f"Every prompt MUST contain this exact character description word-for-word: \"{ch}\"\n"
              f"Scenes:\n{scenes_txt}\nReturn JSON like {{\"prompts\": [\"...\"]}}"}],
            provider=provider, mode=mode, context={"n": n, "character": ch},
            tool="story_step2", chat_fn=chat_fn)
        if pr.success:
            state["prompts"] = pr.obj.prompts
            state["status"]["2 prompts"] = f"ok (attempt {pr.attempts})"
        else:  # fallback: build prompts from a template so the chain can continue
            state["prompts"] = [f"{style}. {ch}. {s['visual']}" for s in story["scenes"]]
            state["status"]["2 prompts"] = "fallback template (LLM prompts failed validation)"
        save_checkpoint(state)
    on_status("2 prompts", "done", state["status"].get("2 prompts", ""))

    # ---- step 3: images (resume: skip images already saved) -----------------
    for i, prompt in enumerate(state["prompts"]):
        key = f"3 image {i+1}"
        if i < len(state["images"]) and Path(state["images"][i]).exists():
            on_status(key, "done", "resumed from checkpoint")
            continue
        on_status(key, "running")
        res = image_fn(prompt)
        path = out_dir / f"scene_{i+1}.png"
        if res.get("image"):
            path.write_bytes(res["image"])
            state["status"][key] = f"ok (retries: {res.get('retries', 0)})"
        else:
            path.write_bytes(lc.placeholder_image(f"scene {i+1}: {res.get('error')}"))
            state["placeholders"][str(i + 1)] = res.get("error")
            state["status"][key] = "PLACEHOLDER: " + str(res.get("error"))[:120]
            lc.log_call(tool="story_placeholder", provider="cloudflare", success=False,
                        error_kind="image_failed", error=str(res.get("error"))[:200])
        state["images"] = state["images"][:i] + [str(path)]
        save_checkpoint(state)
        on_status(key, "done" if res.get("image") else "failed", state["status"][key])

    # ---- step 4: storybook page ----------------------------------------------
    html = build_storybook_html(state, out_dir)
    state["storybook"] = str(html)
    state["done"] = True
    state["status"]["4 storybook"] = "ok"
    save_checkpoint(state)
    on_status("4 storybook", "done", str(html))
    return state
