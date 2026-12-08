"""Cover illustration: top-down highway, stopped car ahead, sampled rollouts fanning from the ego.
Dead rollouts (hit the stopped car) fade in red; survivors curve around it in teal; the chosen plan is bold.
  python presentation/final/build/make_cover.py  ->  presentation/final/media/cover/cover_road.png
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parents[1] / "media" / "cover" / "cover_road.png"
S = 3                                   # supersampling
W, H = 1500, 2250                       # 5.0 x 7.5 in at 300 dpi
w, h = W * S, H * S
BG = (17, 20, 24)
ROAD = (38, 44, 52)
TEAL, RED, AMBER, WHITE = (79, 195, 209), (215, 38, 61), (242, 169, 0), (230, 234, 240)

img = Image.new("RGBA", (w, h), BG + (255,))
d = ImageDraw.Draw(img, "RGBA")
lane = 0.20 * w
road_l, road_r = 0.5 * w - 1.5 * lane, 0.5 * w + 1.5 * lane
d.rectangle([road_l, 0, road_r, h], fill=ROAD + (255,))
for x in (road_l, road_r):
    d.line([(x, 0), (x, h)], fill=(150, 158, 170, 255), width=6 * S)
for x in (road_l + lane, road_l + 2 * lane):
    for y in np.arange(-40 * S, h, 110 * S):
        d.line([(x, y), (x, y + 55 * S)], fill=(200, 206, 214, 170), width=5 * S)

ego = np.array([0.5 * w, 0.83 * h])
obs = np.array([0.5 * w, 0.34 * h])
ow, oh = 0.075 * w, 0.075 * h


def car(c, col, glow=False):
    x, y = c
    if glow:
        for r, a in ((0.11 * w, 40), (0.085 * w, 60)):
            d.ellipse([x - r, y - r * 1.25, x + r, y + r * 1.25], outline=col + (a,), width=4 * S)
    d.rounded_rectangle([x - ow / 2, y - oh / 2, x + ow / 2, y + oh / 2], radius=14 * S, fill=col + (255,))
    d.rounded_rectangle([x - ow / 2 + 10 * S, y - oh / 2 + 22 * S, x + ow / 2 - 10 * S, y - oh / 2 + 55 * S],
                        radius=6 * S, fill=(20, 24, 30, 160))


def smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


rng = np.random.default_rng(7)
t = np.linspace(0, 1, 300)
paths = []
for k in range(46):
    side = rng.uniform(-1.2, 1.2) * lane
    bend = rng.uniform(0.35, 0.95)
    xs = ego[0] + side * smooth(t / bend)
    ys = ego[1] - t * (ego[1] - 0.04 * h)
    hit = np.flatnonzero((abs(xs - obs[0]) < ow * 0.75) & (abs(ys - obs[1]) < oh * 0.75))
    paths.append((xs, ys, hit[0] if len(hit) else None))
layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
ld = ImageDraw.Draw(layer, "RGBA")
for xs, ys, hit in paths:                           # dead first
    if hit is not None:
        pts = list(zip(xs[:hit], ys[:hit]))
        ld.line(pts, fill=RED + (120,), width=4 * S, joint="curve")
        ld.ellipse([xs[hit] - 9 * S, ys[hit] - 9 * S, xs[hit] + 9 * S, ys[hit] + 9 * S], fill=RED + (170,))
for xs, ys, hit in paths:
    if hit is None:
        ld.line(list(zip(xs, ys)), fill=TEAL + (110,), width=4 * S, joint="curve")
# chosen plan: around the left
xs = ego[0] - 1.0 * lane * smooth(t / 0.55)
ys = ego[1] - t * (ego[1] - 0.04 * h)
glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
ImageDraw.Draw(glow).line(list(zip(xs, ys)), fill=TEAL + (200,), width=26 * S, joint="curve")
layer = Image.alpha_composite(glow.filter(ImageFilter.GaussianBlur(14 * S)), layer)
ImageDraw.Draw(layer).line(list(zip(xs, ys)), fill=(170, 238, 245, 255), width=10 * S, joint="curve")
img = Image.alpha_composite(img, layer)
d = ImageDraw.Draw(img, "RGBA")
car(obs, RED, glow=True)
car(ego, TEAL)

# fade the top/bottom and the left edge into the slide background
fade = Image.new("L", (w, h), 255)
fd = ImageDraw.Draw(fade)
for i in range(int(0.12 * h)):
    a = int(255 * i / (0.12 * h))
    fd.line([(0, i), (w, i)], fill=a)
    fd.line([(0, h - 1 - i), (w, h - 1 - i)], fill=a)
edge = Image.new("L", (w, h), 255)
ed = ImageDraw.Draw(edge)
for i in range(int(0.22 * w)):
    ed.line([(i, 0), (i, h)], fill=int(255 * i / (0.22 * w)))
alpha = Image.fromarray(np.minimum(np.asarray(fade), np.asarray(edge)))
img.putalpha(alpha)
img.resize((W, H), Image.LANCZOS).save(OUT)
print("wrote", OUT)
