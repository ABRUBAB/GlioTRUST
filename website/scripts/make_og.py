"""Social preview image (1200x630) and touch icon, drawn from the hero scan. python website/scripts/make_og.py"""
import json, re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

SITE = Path(__file__).resolve().parents[1]
FONTS = SITE / "public" / "fonts"
s = json.loads((SITE / "src" / "data" / "site.json").read_text(encoding="utf-8"))
W, H = 1200, 630
og = Image.new("RGB", (W, H), (15, 17, 19))
mri = Image.open(SITE / "src" / "assets" / "hero" / "mri.png").convert("RGB")
k = 560 / mri.width
mri = mri.resize((560, 560), Image.LANCZOS)
d = ImageDraw.Draw(mri)
for sh in s["hero"]["shells"]:
    c = (212, 97, 74) if sh["mm"] < 0 else (246, 236, 214) if sh["mm"] == 0 else (233, 162, 59)
    for p in sh["d"].split("Z"):
        pts = [tuple(float(v) * k for v in q.split(",")) for q in re.split("[ML]", p) if q.strip()]
        if len(pts) > 2:
            d.line(pts + [pts[0]], fill=c, width=2)
mask = Image.new("L", (560, 560), 0)
ImageDraw.Draw(mask).rounded_rectangle((0, 0, 559, 559), 34, fill=255)
og.paste(mri, (W - 560 - 35, 35), mask)
g = ImageDraw.Draw(og)
disp = ImageFont.truetype(str(FONTS / "fraunces-latin-opsz-normal.woff2"), 74) if False else None
try:
    disp = ImageFont.truetype("georgia.ttf", 70)
    mono = ImageFont.truetype("consola.ttf", 22)
    sans = ImageFont.truetype("arial.ttf", 26)
except OSError:
    disp = mono = sans = ImageFont.load_default()
g.text((60, 70), "PRE-OPERATIVE MRI · WHO CNS5", font=mono, fill=(163, 158, 149))
g.text((60, 120), "GlioTRUST", font=disp, fill=(237, 231, 220))
for i, line in enumerate(["Molecular typing of glioma", "from the MRI it already has."]):
    g.text((60, 220 + i * 40), line, font=sans, fill=(200, 194, 184))
g.text((60, 410), "0.966", font=disp, fill=(233, 162, 59))
g.text((60, 495), "IDH AUROC at held-out hospitals", font=mono, fill=(163, 158, 149))
g.text((60, 545), "Answers or refers · open code, model and demo", font=mono, fill=(111, 107, 101))
og.save(SITE / "public" / "og.png", optimize=True)
icon = Image.new("RGB", (180, 180), (15, 17, 19))
di = ImageDraw.Draw(icon)
di.ellipse((28, 28, 152, 152), outline=(90, 88, 84), width=4)
di.ellipse((48, 48, 132, 132), outline=(233, 162, 59), width=6)
di.ellipse((68, 68, 112, 112), fill=(233, 162, 59))
icon.save(SITE / "public" / "apple-touch-icon.png", optimize=True)
print("og.png and apple-touch-icon.png written")
