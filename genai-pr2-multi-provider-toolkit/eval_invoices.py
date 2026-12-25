"""Task 9: field-level accuracy of the Invoice Extractor vs hand-typed ground truth.
Run: python eval_invoices.py [provider]   -> results_invoice_accuracy.csv"""
import json, sys
from pathlib import Path
import pandas as pd
import llm_client as lc
import schemas

FIELDS = ["vendor", "number", "date", "currency", "subtotal", "tax", "total", "n_line_items"]


def extract_invoice(provider, image_bytes, mime="image/png", mode="json_object", chat_fn=None):
    msgs = [lc.image_message("Extract the invoice data from this image. Use numbers (no currency symbols). "
                             "Dates as YYYY-MM-DD.", [image_bytes], mime)]
    return lc.get_structured(schemas.Invoice, msgs, provider=provider, mode=mode,
                             model=lc.get_model(provider, vision=True), tool="invoice", chat_fn=chat_fn)


def field_match(name, pred, truth):
    if name in ("subtotal", "tax", "total"):
        return abs(float(pred) - float(truth)) <= 0.01
    if name == "n_line_items":
        return pred == truth
    return str(pred).strip().lower() == str(truth).strip().lower()


def evaluate(provider, folder="samples", mode="json_object", chat_fn=None):
    truth = json.loads((Path(folder) / "ground_truth.json").read_text())
    rows = []
    for fname, t in truth.items():
        p = Path(folder) / fname
        if not p.exists():
            continue
        r = extract_invoice(provider, p.read_bytes(), "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png", mode, chat_fn)
        row = {"file": fname, "provider": provider, "valid": r.success, "attempts": r.attempts,
               "flag_for_review": not r.success, "flag_reason": "" if r.success else (r.errors[-1][:150] if r.errors else "")}
        pred = r.obj.model_dump() if r.success else {}
        if pred:
            pred["n_line_items"] = len(pred.get("line_items", []))
        t = dict(t); t["n_line_items"] = len(t["line_items"])
        for f in FIELDS:
            row[f] = bool(pred) and field_match(f, pred.get(f), t[f])
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df["field_accuracy"] = df[FIELDS].mean(axis=1).round(3)
    return df


if __name__ == "__main__":
    prov = sys.argv[1] if len(sys.argv) > 1 else "groq"
    df = evaluate(prov)
    df.to_csv("results_invoice_accuracy.csv", index=False)
    print(df.to_string()); print("\nper-field accuracy:\n", df[FIELDS].mean().round(2))
