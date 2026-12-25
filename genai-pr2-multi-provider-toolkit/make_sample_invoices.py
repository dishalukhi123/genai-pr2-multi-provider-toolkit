"""Creates 3 FAKE invoices (PNG) + hand-typed ground truth. Run: python make_sample_invoices.py
Then add 3 public sample invoice templates yourself (search 'sample invoice template' - download,
save in samples/ as invoice_4.png ... and type their truth into samples/ground_truth.json)."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path("samples"); OUT.mkdir(exist_ok=True)

INVOICES = [
    dict(vendor="Blue Lotus Stationery", number="BL-1001", date="2026-03-04", currency="INR",
         items=[("A4 paper ream", 5, 320.00), ("Gel pens (box)", 3, 150.00), ("Stapler", 1, 245.50)], tax_rate=0.18),
    dict(vendor="Sunrise Cafe", number="SC-2077", date="2026-05-19", currency="USD",
         items=[("Cappuccino", 4, 3.50), ("Veg sandwich", 2, 6.25), ("Brownie", 3, 2.80)], tax_rate=0.08),
    dict(vendor="Orbit Computers", number="OC-5590", date="2026-08-30", currency="USD",
         items=[("USB-C cable", 2, 9.99), ("Wireless mouse", 1, 24.50), ("Laptop stand", 1, 39.00)], tax_rate=0.05),
]


def font(size):
    for f in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except Exception:
            pass
    return ImageFont.load_default()


truth = {}
for i, inv in enumerate(INVOICES, 1):
    img = Image.new("RGB", (800, 900), "white"); d = ImageDraw.Draw(img)
    d.text((40, 30), inv["vendor"], fill="black", font=font(34))
    d.text((40, 90), f"INVOICE  #{inv['number']}", fill="black", font=font(24))
    d.text((40, 125), f"Date: {inv['date']}", fill="black", font=font(20))
    d.text((40, 155), f"Currency: {inv['currency']}", fill="black", font=font(20))
    y = 230
    d.text((40, y), "Description", fill="black", font=font(20)); d.text((380, y), "Qty", fill="black", font=font(20))
    d.text((470, y), "Unit price", fill="black", font=font(20)); d.text((650, y), "Amount", fill="black", font=font(20))
    d.line([(40, y + 30), (760, y + 30)], fill="black", width=2)
    y += 50; li = []; subtotal = 0.0
    for name, q, p in inv["items"]:
        amt = round(q * p, 2); subtotal += amt
        d.text((40, y), name, fill="black", font=font(20)); d.text((380, y), str(q), fill="black", font=font(20))
        d.text((470, y), f"{p:.2f}", fill="black", font=font(20)); d.text((650, y), f"{amt:.2f}", fill="black", font=font(20))
        li.append(dict(description=name, quantity=q, unit_price=p, amount=amt)); y += 40
    subtotal = round(subtotal, 2); tax = round(subtotal * inv["tax_rate"], 2); total = round(subtotal + tax, 2)
    y += 30
    for label, val in (("Subtotal", subtotal), ("Tax", tax), ("TOTAL", total)):
        d.text((470, y), f"{label}:", fill="black", font=font(22)); d.text((650, y), f"{val:.2f}", fill="black", font=font(22)); y += 36
    name = f"invoice_{i}.png"; img.save(OUT / name)
    truth[name] = dict(vendor=inv["vendor"], number=inv["number"], date=inv["date"], currency=inv["currency"],
                       line_items=li, subtotal=subtotal, tax=tax, total=total)

gt = OUT / "ground_truth.json"
existing = json.loads(gt.read_text()) if gt.exists() else {}
existing.update(truth); gt.write_text(json.dumps(existing, indent=2))
print("Created", list(truth), "and updated", gt)
