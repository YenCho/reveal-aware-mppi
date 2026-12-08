"""Top-down sketches of the three test families (H1 main line, H2a merge, H2b exit)
and the two-frame reveal illustration (plan before / 50 ms after the stopped car appears).
Writes ../media/scenes/{h1,h2a,h2b}.svg. Travel is left to right."""
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "media" / "scenes"
W, H = 640, 300
ASPH, MARK, GRASS = "#4A525C", "#FFFFFF", "#E7EEE4"
EGO, HAZ, OTHER, ROUTE = "#1B9AAA", "#D7263D", "#B8C0CC", "#F2A900"


def car(x, y, fill, rot=0, w=46, h=24):
    return (f'<g transform="translate({x},{y}) rotate({rot})">'
            f'<rect x="{-w/2}" y="{-h/2}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="#1B1F24" stroke-width="1.5"/>'
            f'<rect x="{w/2-15}" y="{-h/2+4}" width="8" height="{h-8}" rx="2" fill="#FFFFFF" opacity="0.55"/></g>')


def hazard(x, y):
    # stopped car + warning triangle above it
    return (car(x, y, HAZ) +
            f'<g transform="translate({x},{y-36})"><path d="M0 -15 L14 10 L-14 10 Z" fill="{HAZ}" stroke="#FFFFFF" stroke-width="2.5" stroke-linejoin="round"/>'
            f'<rect x="-1.6" y="-7" width="3.2" height="9" fill="#FFFFFF"/><circle cx="0" cy="5.5" r="1.8" fill="#FFFFFF"/></g>')


def route(d):
    return (f'<path d="{d}" fill="none" stroke="{ROUTE}" stroke-width="5" stroke-dasharray="12 8" '
            f'stroke-linecap="round" marker-end="url(#ah)"/>')


def dash(x1, y1, x2, y2):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{MARK}" stroke-width="3" stroke-dasharray="22 16"/>'


def solid(x1, y1, x2, y2):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{MARK}" stroke-width="3"/>'


def svg(body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W*2}" height="{H*2}" viewBox="0 0 {W} {H}">'
            f'<defs><marker id="ah" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="3.2" markerHeight="3.2" orient="auto-start-reverse">'
            f'<path d="M0 0 L10 5 L0 10 Z" fill="{ROUTE}"/></marker></defs>'
            f'<rect width="{W}" height="{H}" fill="{GRASS}"/>{body}</svg>')


def h1():
    top, lane = 60, 60
    b = f'<rect x="0" y="{top}" width="{W}" height="{3*lane}" fill="{ASPH}"/>'
    b += solid(0, top + 2, W, top + 2) + solid(0, top + 3 * lane - 2, W, top + 3 * lane - 2)
    b += dash(0, top + lane, W, top + lane) + dash(0, top + 2 * lane, W, top + 2 * lane)
    cy = top + 1.5 * lane
    b += route(f"M 120 {cy} L 400 {cy}")
    b += car(80, cy, EGO) + car(300, top + 2.5 * lane, OTHER) + car(200, top + 0.5 * lane, OTHER)
    b += hazard(470, cy)
    return svg(b)


def h2a():
    top, lane = 40, 60
    main_bot = top + 2 * lane            # 160
    acc_y = main_bot + lane / 2          # accel-lane centre 190
    b = f'<rect x="0" y="{top}" width="{W}" height="{2*lane}" fill="{ASPH}"/>'
    # on-ramp from bottom-left into the acceleration lane, which tapers out at the right
    b += f'<path d="M -40 330 C 80 300, 120 {acc_y}, 230 {acc_y} L 500 {acc_y}" fill="none" stroke="{ASPH}" stroke-width="{lane}"/>'
    b += f'<path d="M 500 {main_bot} L 500 {main_bot+lane} L 600 {main_bot} Z" fill="{ASPH}"/>'
    b += solid(0, top + 2, W, top + 2) + dash(0, top + lane, W, top + lane)
    b += solid(0, main_bot, 230, main_bot) + dash(230, main_bot, 600, main_bot) + solid(600, main_bot, W, main_bot)
    b += route(f"M 205 {acc_y-6} C 300 {acc_y-6}, 330 {top+1.5*lane}, 420 {top+1.5*lane}")
    b += car(165, acc_y, EGO, rot=-12) + car(90, top + 1.5 * lane, OTHER) + car(330, top + 0.5 * lane, OTHER)
    b += hazard(475, acc_y)
    return svg(b)


def h2b():
    top, lane = 40, 60
    main_bot = top + 2 * lane            # 160
    dec_y = main_bot + lane / 2          # decel-lane centre 190
    b = f'<rect x="0" y="{top}" width="{W}" height="{2*lane}" fill="{ASPH}"/>'
    # deceleration lane opens with a taper, then the ramp bends away to the bottom-right
    b += f'<path d="M 110 {main_bot} L 200 {main_bot} L 200 {main_bot+lane} Z" fill="{ASPH}"/>'
    b += f'<path d="M 198 {dec_y} L 400 {dec_y} C 470 {dec_y}, 520 250, 580 340" fill="none" stroke="{ASPH}" stroke-width="{lane}"/>'
    b += solid(0, top + 2, W, top + 2) + dash(0, top + lane, W, top + lane)
    b += solid(0, main_bot, 110, main_bot) + dash(110, main_bot, 420, main_bot) + solid(420, main_bot, W, main_bot)
    b += route(f"M 110 {top+1.5*lane} C 180 {top+1.5*lane}, 190 {dec_y}, 270 {dec_y}")
    b += car(70, top + 1.5 * lane, EGO) + car(260, top + 0.5 * lane, OTHER) + car(520, top + 1.5 * lane, OTHER)
    b += hazard(345, dec_y)
    return svg(b)


PLAN_OK, PLAN_BAD = "#2E9E5B", "#D7263D"


def plan_line(x1, x2, y, color, dashed=False, marker="ok"):
    da = ' stroke-dasharray="14 9"' if dashed else ""
    return (f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{color}" stroke-width="7" stroke-linecap="round"{da} '
            f'marker-end="url(#{marker})"/>')


def reveal_svg(after: bool):
    top, lane = 60, 60
    cy = top + 1.5 * lane
    defs = (f'<marker id="ok" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="3" markerHeight="3" orient="auto">'
            f'<path d="M0 0 L10 5 L0 10 Z" fill="{PLAN_OK}"/></marker>')
    b = f'<rect x="0" y="{top}" width="{W}" height="{3*lane}" fill="{ASPH}"/>'
    b += solid(0, top + 2, W, top + 2) + solid(0, top + 3 * lane - 2, W, top + 3 * lane - 2)
    b += dash(0, top + lane, W, top + lane) + dash(0, top + 2 * lane, W, top + 2 * lane)
    b += car(250, top + 0.5 * lane, OTHER) + car(180, top + 2.5 * lane, OTHER)
    if not after:
        b += plan_line(110, 600, cy, PLAN_OK)
    else:
        hx = 440
        b += f'<line x1="{hx+30}" y1="{cy}" x2="600" y2="{cy}" stroke="{PLAN_BAD}" stroke-width="7" stroke-dasharray="14 9" opacity="0.35"/>'
        b += plan_line(110, hx - 32, cy, PLAN_BAD, dashed=True, marker="bad")
        b += hazard(hx, cy)
        # collision burst at the hazard's rear
        bx = hx - 30
        b += (f'<g transform="translate({bx},{cy})"><path d="M0 -22 L6 -8 L20 -14 L11 -2 L24 6 L8 7 L10 22 L0 11 L-10 22 L-8 7 '
              f'L-24 6 L-11 -2 L-20 -14 L-6 -8 Z" fill="#FFD23F" stroke="{PLAN_BAD}" stroke-width="2.5" stroke-linejoin="round"/></g>')
        defs += (f'<marker id="bad" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="3" markerHeight="3" orient="auto">'
                 f'<path d="M0 0 L10 5 L0 10 Z" fill="{PLAN_BAD}"/></marker>')
    b += car(70, cy, EGO)
    out = svg(b).replace("</defs>", defs + "</defs>", 1)
    # crop the grass margins: keep y 40..260 of the 640x300 canvas
    return out.replace(f'width="{W*2}" height="{H*2}" viewBox="0 0 {W} {H}"', f'width="{W*2}" height="440" viewBox="0 40 {W} 220"', 1)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("h1", h1), ("h2a", h2a), ("h2b", h2b),
                     ("reveal_before", lambda: reveal_svg(False)), ("reveal_after", lambda: reveal_svg(True))):
        (OUT / f"{name}.svg").write_text(fn())
        print("wrote", OUT / f"{name}.svg")
