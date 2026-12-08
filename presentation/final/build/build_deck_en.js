// Final presentation deck (EN), Team MPPIlot. English twin of build_deck.js (same layout). Build:
//   cd presentation/final/build && node build_deck_en.js
// Inputs: ../media/*_en.mp4 (BEV clips), deck_data_en.json (numbers, notes).
// Output: ../MPPIlot_final_en.pptx
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("./apply_theme.js");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_data_en.json"), "utf8"));
const MEDIA = path.join(__dirname, "..", "media");
const OUT = path.join(__dirname, "..", "MPPIlot_final_en.pptx");

const THEME = {
  name: "MPPIlot Asphalt",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1F24", lt1: "FFFFFF", dk2: "3A4450", lt2: "EEF1F4",
    accent1: "F2A900", // lane-marking amber (VERIFIED_STOP)
    accent2: "1B9AAA", // L1 (ours)
    accent3: "8A94A6", // B1 (baseline)
    accent4: "2E9E5B", // OK
    accent5: "D7263D", // INFEASIBLE / failure
    accent6: "6B7A8F", // L2 ablation
    hlink: "1B9AAA", folHlink: "6B7A8F",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.author = "Team MPPIlot";
pres.title = "Reveal-Aware MPPI: final presentation";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333;

const FOOT = "Team MPPIlot · Smart Autonomous Driving System Control · Fall 2026";
function footer(dark) {
  return [
    { text: { text: FOOT, options: { x: 0.6, y: 7.0, w: 9, h: 0.3, fontSize: 10, color: dark ? "9AA5B4" : "6B7A8F", margin: 0 } } },
  ];
}
pres.defineSlideMaster({
  title: "DARK_TITLE",
  background: { color: HEX.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.7, w: 11.7, h: 1.4, fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.35, w: 11.7, h: 0.8, fontSize: 20, color: "C9D1DB", valign: "top", align: "left", margin: 0 }, text: "" } },
    ...footer(true),
  ],
});
pres.defineSlideMaster({
  title: "LIGHT",
  background: { color: HEX.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 30, bold: true, color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    ...footer(false),
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: "6B7A8F", align: "right" },
});
pres.defineSlideMaster({
  title: "DARK",
  background: { color: "111418" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 30, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    ...footer(true),
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: "9AA5B4", align: "right" },
});

// ---------- helpers ----------
const STATUS = [
  ["OK", HEX.accent4],
  ["VERIFIED_STOP", HEX.accent1],
  ["INFEASIBLE", HEX.accent5],
];
function chip(slide, text, x, y, fill, opts = {}) {
  const w = opts.w || Math.max(0.9, 0.12 * text.length + 0.35);
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h: opts.h || 0.36, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: "chip " + text,
  });
  slide.addText(text, {
    x, y, w, h: opts.h || 0.36, fontSize: opts.fontSize || 12, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true,
  });
  return w;
}
function statusLegend(slide, x, y, dark) {
  let cx = x;
  const widths = { OK: 0.55, VERIFIED_STOP: 1.45, INFEASIBLE: 1.15 };
  for (const [t, c] of STATUS) cx += chip(slide, t, cx, y, c, { w: widths[t], h: 0.32, fontSize: 10 }) + 0.08;
  slide.addText("Path and strip colour = planner status", {
    x, y: y + 0.4, w: 3.8, h: 0.3, fontSize: 11, color: dark ? "9AA5B4" : "6B7A8F", margin: 0, isTextBox: true,
  });
}
function card(slide, x, y, w, h, fill, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1, fill: { color: fill }, line: { color: fill }, objectName: name });
}
function arrow(slide, x1, y1, x2, y2, color, opts = {}) {
  slide.addShape(pres.shapes.LINE, {
    x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    flipH: x2 < x1, flipV: y2 < y1,
    line: { color, width: opts.width || 2, dashType: opts.dash || "solid", endArrowType: opts.head === false ? undefined : "triangle" },
    objectName: opts.name || "arrow",
  });
}
function numDot(slide, n, x, y, fill, d = 0.42) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: "step " + n });
  slide.addText(String(n), { x, y, w: d, h: d, fontSize: 15, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true });
}
function video(slide, clip, x, y, h) {
  const meta = D.clips[clip];
  const w = h * meta.aspect;
  const cover = "data:image/jpeg;base64," + fs.readFileSync(path.join(MEDIA, meta.poster)).toString("base64");
  slide.addMedia({ type: "video", path: path.join(MEDIA, meta.file), cover, x, y, w, h, objectName: "video " + clip });
  return w;
}

// ---------- 1. Title ----------
pres.defineSlideMaster({
  title: "COVER",
  background: { color: "111418" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.85, w: 7.4, h: 1.15, fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
  ],
});
{
  const s = pres.addSlide({ masterName: "COVER" });
  s.addImage({ path: path.join(MEDIA, "cover", "cover_road.png"), x: W - 5.0, y: 0, w: 5.0, h: 7.5, objectName: "cover road" });
  s.addText("Smart Autonomous Driving System Control", { x: 0.8, y: 2.3, w: 7.2, h: 0.4, fontSize: 16, color: "9AA5B4", valign: "middle", margin: 0, isTextBox: true });
  s.addText("Reveal-Aware MPPI", { placeholder: "title" });
  s.addText("Yeonwoo Cho · Junhyeong Kwon", { x: 0.8, y: 4.25, w: 7.2, h: 0.5, fontSize: 20, color: "E6EAF0", valign: "top", margin: 0, isTextBox: true });
  s.addNotes(D.notes[0]);
}

// ---------- 2. Problem framing: one picture, one sentence ----------
{
  const s = pres.addSlide({ masterName: "LIGHT" });
  s.addText("The problem", { placeholder: "title" });
  const pw = 5.95, ph = pw * 220 / 640, py = 1.85;
  [["reveal_before", "Just before", HEX.accent4], ["reveal_after", "50 ms later · a stopped car appears", HEX.accent5]].forEach(([f, lab, col], i) => {
    const x = 0.6 + i * (pw + 0.2);
    s.addText(lab, { x, y: py - 0.5, w: pw, h: 0.4, fontSize: 18, bold: true, color: col, margin: 0, isTextBox: true });
    s.addImage({ path: path.join(MEDIA, "scenes", f + ".png"), x, y: py, w: pw, h: ph, objectName: "reveal " + f });
  });
  s.addText("The good plan of 50 ms ago now collides", { x: 0.6, y: py + ph + 0.55, w: 12.1, h: 0.8, fontSize: 36, bold: true, color: C.text1, align: "center", valign: "middle", margin: 0, isTextBox: true });
  s.addText("Plain MPPI cannot notice that its previous plan just became invalid", { x: 0.6, y: py + ph + 1.4, w: 12.1, h: 0.5, fontSize: 22, bold: true, color: HEX.accent5, align: "center", valign: "middle", margin: 0, isTextBox: true });
  s.addText("At 90 km/h, 50 ms = 1.25 m", { x: 0.6, y: py + ph + 2.0, w: 12.1, h: 0.4, fontSize: 16, color: "6B7A8F", align: "center", margin: 0, isTextBox: true });
  s.addNotes(D.notes[1]);
}

// ---------- 2. Problem ----------
{
  const s = pres.addSlide({ masterName: "LIGHT" });
  s.addText("Why it is hard: MPPI searches near its last plan", { placeholder: "title" });
  // top: MPPI in three steps (one line)
  const steps = ["Sample (up to 512)", "Roll out 2.5 s, score", "Weighted mean → act"];
  steps.forEach((t, i) => {
    const x = 0.6 + i * 4.1;
    numDot(s, i + 1, x, 1.45, HEX.dk2, 0.4);
    s.addText(t, { x: x + 0.52, y: 1.45, w: 3.3, h: 0.4, fontSize: 17, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
    if (i < 2) arrow(s, x + 3.45, 1.65, x + 3.95, 1.65, "8A94A6", { width: 2 });
  });
  s.addText("Repeated every 50 ms", { x: 0.6, y: 1.95, w: 6, h: 0.3, fontSize: 12, color: "6B7A8F", margin: 0, isTextBox: true });

  // reveal sketch, large
  const rx = 0.6, ry = 2.55, rw = 12.1, rh = 3.2;
  s.addShape(pres.shapes.RECTANGLE, { x: rx, y: ry, w: rw, h: rh, fill: { color: "DDE2E8" }, line: { color: "DDE2E8" }, objectName: "road" });
  for (const ly of [ry + rh / 3, ry + 2 * rh / 3]) {
    s.addShape(pres.shapes.LINE, { x: rx, y: ly, w: rw, h: 0, line: { color: "FFFFFF", width: 2, dashType: "dash" }, objectName: "lane line" });
  }
  const laneY = (k) => ry + rh * (k + 0.5) / 3;
  const ex = rx + 0.6, ey = laneY(1);
  const hx = rx + 8.0;
  [-0.4, -0.26, -0.13, 0, 0.13, 0.26, 0.4].forEach((dy) => {
    arrow(s, ex + 0.8, ey, hx, ey + dy, "E8A3AC", { width: 1.5, head: false, name: "colliding sample" });
  });
  arrow(s, ex + 0.8, ey, rx + 8.6, laneY(0), HEX.accent4, { width: 2.5, name: "left escape" });
  arrow(s, ex + 0.8, ey, rx + 8.6, laneY(2), HEX.accent4, { width: 2.5, name: "right escape" });
  arrow(s, ex + 0.8, ey, hx - 0.05, ey, HEX.accent5, { width: 3.5, dash: "dash", name: "average plan" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: ex, y: ey - 0.22, w: 0.8, h: 0.44, rectRadius: 0.06, fill: { color: HEX.accent2 }, line: { color: HEX.accent2 }, objectName: "ego" });
  s.addShape(pres.shapes.RECTANGLE, { x: hx, y: ey - 0.3, w: 0.6, h: 0.6, fill: { color: HEX.accent5 }, line: { color: HEX.accent5 }, objectName: "hazard" });
  s.addText("Stopped car", { x: hx + 0.7, y: ey - 0.18, w: 1.4, h: 0.36, fontSize: 15, bold: true, color: HEX.accent5, margin: 0, isTextBox: true });
  s.addText("Escape left", { x: rx + 8.7, y: laneY(0) - 0.18, w: 1.6, h: 0.36, fontSize: 15, bold: true, color: HEX.accent4, margin: 0, isTextBox: true });
  s.addText("Escape right", { x: rx + 8.7, y: laneY(2) - 0.18, w: 1.6, h: 0.36, fontSize: 15, bold: true, color: HEX.accent4, margin: 0, isTextBox: true });
  s.addText("Ego", { x: ex, y: ey + 0.26, w: 0.9, h: 0.3, fontSize: 13, color: "3A4450", margin: 0, isTextBox: true });
  s.addText("Mean → straight", { x: ex + 2.6, y: ey + 0.45, w: 2.6, h: 0.36, fontSize: 15, bold: true, color: HEX.accent5, margin: 0, isTextBox: true });
  s.addText("B0 = pure MPPI · B1 = baseline (prior work, 4 maneuvers) · L1 = ours · L2 = learned comparison", {
    x: 0.6, y: 6.1, w: 12.1, h: 0.35, fontSize: 13, color: "6B7A8F", margin: 0, isTextBox: true,
  });
  s.addNotes(D.notes[2]);
}

// ---------- 3. Control loop: where B1 / L1 / L2 differ ----------
{
  const s = pres.addSlide({ masterName: "LIGHT" });
  s.addText("One control cycle: where B0, B1, L1 and L2 differ", { placeholder: "title" });
  const L2C = "7B6CB0", L2BG = "ECE9F5", TEAL_BG = "E3F3F5";
  const x0 = 2.05, gap = 0.14, ncol = 6;
  const cw = (12.73 - x0 - gap * (ncol - 1)) / ncol;
  const cx = (i) => x0 + i * (cw + gap);
  // group labels
  const gy = 1.3;
  s.addShape(pres.shapes.LINE, { x: cx(0), y: gy + 0.32, w: cx(4) + cw - cx(0), h: 0, line: { color: "8A94A6", width: 1.5 }, objectName: "planner span" });
  s.addText("MPPI planner (every 50 ms)", { x: cx(0), y: gy, w: 5, h: 0.3, fontSize: 12, bold: true, color: "6B7A8F", margin: 0, isTextBox: true });
  s.addShape(pres.shapes.LINE, { x: cx(5), y: gy + 0.32, w: cw, h: 0, line: { color: "8A94A6", width: 1.5 }, objectName: "harness span" });
  s.addText("harness → CARLA", { x: cx(5), y: gy, w: cw, h: 0.3, fontSize: 12, bold: true, color: "6B7A8F", margin: 0, isTextBox: true });
  // stage headers
  const hy = 1.75, hh = 0.55;
  const heads = ["Detect", "Propose\n(centres)", "Allocate\n(shares)", "Roll out\n→ average", "Safety check", "Execute"];
  s.addText("Observe →", { x: 0.6, y: hy, w: 1.35, h: hh, fontSize: 14, bold: true, color: "3A4450", valign: "middle", margin: 0, isTextBox: true });
  heads.forEach((h, i) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: cx(i), y: hy, w: cw, h: hh, rectRadius: 0.06, fill: { color: HEX.dk2 }, line: { color: HEX.dk2 }, objectName: "stage " + i });
    s.addText(h, { x: cx(i), y: hy, w: cw, h: hh, fontSize: 13, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true });
  });
  // controller rows (only stages 1-3 differ). Cell style: base = B0/B1 plain, same = "same as B1", own = differs from B1
  const ry = (r) => 2.5 + r * 0.82, rh = 0.72;
  const rows = [
    ["B0", "pure MPPI", "6B7A8F", null, [["base", "none"], ["base", "previous plan only"], ["base", "no maneuvers"]]],
    ["B1", "prior work · baseline", HEX.dk2, null, [["base", "none"], ["base", "previous plan +\n4 maneuver centres"], ["base", "fixed 4-way"]]],
    ["L1", "ours · rule-based", HEX.accent2, TEAL_BG, [["own", "obstacle detection"], ["own", "reset +\n2× wider"], ["own", "more to\nworking ones"]]],
    ["L2", "learned", L2C, L2BG, [["same", "same as B1"], ["own", "network\npredicts centres"], ["same", "same as B1"]]],
  ];
  rows.forEach(([name, sub, col, bg, cells], r) => {
    const y = ry(r);
    s.addText([{ text: name, options: { fontSize: 19, bold: true, color: col, breakLine: true } }, { text: sub, options: { fontSize: 10, color: "6B7A8F" } }],
      { x: 0.6, y, w: 1.4, h: rh, valign: "middle", margin: 0, isTextBox: true });
    cells.forEach(([kind, txt], i) => {
      const fill = kind === "own" ? bg : kind === "base" && name === "B1" ? HEX.lt2 : "FFFFFF";
      const line = kind === "own" ? col : kind === "base" && name === "B1" ? HEX.lt2 : "D5DBE2";
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: cx(i), y, w: cw, h: rh, rectRadius: 0.06, fill: { color: fill }, line: { color: line, width: kind === "own" ? 1.5 : 0.75 }, objectName: name + " cell " + i });
      s.addText(txt, { x: cx(i), y, w: cw, h: rh, fontSize: 13, bold: kind === "own", color: kind === "own" ? col : kind === "same" ? "9AA5B4" : C.text1, align: "center", valign: "middle", margin: 0.04, isTextBox: true });
    });
  });
  // shared block for stages 4-6
  const sy = ry(0), sh = ry(rows.length - 1) + rh - sy;
  [["as many as fit\nin 50 ms", null], ["collision · road\n+ stop proof", null], ["", "exec"]].forEach(([txt, kind], k) => {
    const i = 3 + k;
    card(s, cx(i), sy, cw, sh, HEX.lt2, "shared " + i);
    if (kind !== "exec") {
      s.addText(txt, { x: cx(i), y: sy, w: cw, h: sh * 0.6, fontSize: 14, bold: true, color: C.text1, align: "center", valign: "middle", margin: 0.04, isTextBox: true });
    } else {
      const outs = [["OK", HEX.accent4, "follow plan"], ["VERIFIED_STOP", HEX.accent1, "proven braking"], ["INFEASIBLE", HEX.accent5, "hold steering\n+ full brake"]];
      outs.forEach(([t, c, d], j) => {
        const yy = sy + 0.2 + j * 1.05;
        chip(s, t, cx(i) + 0.1, yy, c, { w: cw - 0.2, h: 0.3, fontSize: 10 });
        s.addText(d, { x: cx(i) + 0.05, y: yy + 0.32, w: cw - 0.1, h: 0.5, fontSize: 12, bold: j === 2, color: j === 2 ? HEX.accent5 : C.text1, align: "center", valign: "top", margin: 0, isTextBox: true });
      });
    }
  });
  s.addText("identical for all", { x: cx(3), y: sy + sh - 0.5, w: cx(4) + cw - cx(3), h: 0.4, fontSize: 14, bold: true, color: "6B7A8F", align: "center", valign: "middle", margin: 0, isTextBox: true });
  // feedback loop: execute -> next cycle's detect
  const ly = sy + sh + 0.25;
  arrow(s, cx(5) + cw / 2, sy + sh, cx(5) + cw / 2, ly, "8A94A6", { head: false, dash: "dash", name: "loop down" });
  arrow(s, cx(5) + cw / 2, ly, cx(0) + cw / 2, ly, "8A94A6", { head: false, dash: "dash", name: "loop across" });
  arrow(s, cx(0) + cw / 2, ly, cx(0) + cw / 2, sy + sh + 0.02, "8A94A6", { dash: "dash", name: "loop up" });
  s.addText("next cycle (50 ms later)", { x: cx(1), y: ly + 0.05, w: 4, h: 0.3, fontSize: 12, color: "6B7A8F", margin: 0, isTextBox: true });
  s.addText([
    { text: "Teal / purple cells", options: { bold: true, color: C.text1 } },
    { text: " = differ from B1 · Town12 dev H1 contacts: B0 15 runs vs B1 2 runs → B1 is the baseline", options: { color: "3A4450" } },
  ], { x: 0.6, y: 6.4, w: 12.1, h: 0.35, fontSize: 13, margin: 0, isTextBox: true });
  s.addNotes(D.notes[3]);
}

// ---------- 4. Protocol ----------
{
  const s = pres.addSlide({ masterName: "LIGHT" });
  s.addText("Validation: 3 situations, unseen map, fixed criteria", { placeholder: "title" });
  // scene sketches first, so they don't sit under a particular map
  s.addText("Three situations (same on both maps)", { x: 0.6, y: 1.3, w: 6, h: 0.38, fontSize: 17, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
  const lgy = 1.3;
  [["EGO", HEX.accent2, "Ego"], ["HAZ", HEX.accent5, "Hazard"]].forEach(([k, col, t], j) => {
    const x = 7.0 + j * 1.6;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: lgy + 0.08, w: 0.42, h: 0.22, rectRadius: 0.04, fill: { color: col }, line: { color: "1B1F24", width: 0.75 }, objectName: "legend " + k });
    s.addText(t, { x: x + 0.5, y: lgy, w: 1.0, h: 0.38, fontSize: 13, color: "3A4450", valign: "middle", margin: 0, isTextBox: true });
  });
  s.addShape(pres.shapes.LINE, { x: 10.2, y: lgy + 0.19, w: 0.55, h: 0, line: { color: HEX.accent1, width: 3, dashType: "dash" }, objectName: "legend route" });
  s.addText("Intended route", { x: 10.85, y: lgy, w: 1.5, h: 0.38, fontSize: 13, color: "3A4450", valign: "middle", margin: 0, isTextBox: true });

  const fams = [["h1", "H1 · mainline", "main test", true], ["h2a", "H2a · merge", "no worse", false], ["h2b", "H2b · exit", "no worse", false]];
  const fw = 3.9, fg = 0.2, fh = fw * 300 / 640, iy = 1.8;
  fams.forEach(([f, h, tag, main], i) => {
    const x = 0.6 + i * (fw + fg);
    s.addImage({ path: path.join(MEDIA, "scenes", f + ".png"), x, y: iy, w: fw, h: fh, objectName: "scene " + f });
    if (main) s.addShape(pres.shapes.RECTANGLE, { x, y: iy, w: fw, h: fh, fill: { type: "none" }, line: { color: HEX.accent2, width: 3 }, objectName: "main family frame" });
    s.addText([
      { text: h + "   ", options: { bold: true, fontSize: 17, color: main ? HEX.accent2 : C.text1 } },
      { text: tag, options: { fontSize: 13, color: "6B7A8F" } },
    ], { x, y: iy + fh + 0.08, w: fw, h: 0.4, valign: "middle", margin: 0, isTextBox: true });
  });

  // map split: one full-width bar
  const my = 4.45;
  card(s, 0.6, my, 12.1, 0.7, HEX.lt2, "maps");
  s.addText([
    { text: "Town12", options: { bold: true, color: C.text1 } },
    { text: " for tuning   →   ", options: { color: "3A4450" } },
    { text: "Town13 (unseen map)", options: { bold: true, color: HEX.accent2 } },
    { text: " for test · 120 scenes × 3 seeds × 3 methods = 1,080 runs", options: { color: "3A4450" } },
  ], { x: 0.85, y: my, w: 11.7, h: 0.7, fontSize: 14.5, valign: "middle", margin: 0, isTextBox: true });

  s.addText("Pass criteria (L1 vs B1)", { x: 0.6, y: 5.3, w: 5, h: 0.36, fontSize: 15, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
  const gates = [["Contacts", "fewer (p < 0.05)"], ["Road departures", "0"], ["Completions", "≥ B1"], ["Compute time", "p99 ≤ 50 ms"]];
  const gw = 2.875, gg = 0.2;
  gates.forEach(([h, b], i) => {
    const x = 0.6 + i * (gw + gg);
    card(s, x, 5.72, gw, 0.9, HEX.lt2, "gate " + h);
    s.addText([{ text: h, options: { fontSize: 13, color: "6B7A8F", breakLine: true } }, { text: b, options: { fontSize: 19, bold: true, color: C.text1 } }],
      { x: x + 0.2, y: 5.72, w: gw - 0.4, h: 0.9, align: "center", valign: "middle", margin: 0, isTextBox: true });
  });
  s.addNotes(D.notes[4]);
}

// ---------- 5. Real data check (highD / exiD) ----------
{
  const s = pres.addSlide({ masterName: "LIGHT" });
  s.addText("Real data: is constant-velocity prediction OK?", { placeholder: "title" });
  const R = D.realdata;
  s.addText("1-s position prediction error (95th percentile)", { x: 0.6, y: 1.4, w: 6.8, h: 0.4, fontSize: 16, bold: true, color: C.text1, margin: 0, isTextBox: true });
  const bx = 2.5, scale = 3.9, maxM = 1.2;              // inches per metre
  const rows = [["H1", "mainline", "highD"], ["H2a", "merge", "exiD"], ["H2b", "exit", "exiD"]];
  const by = (i) => 2.15 + i * 1.05, bh = 0.62;
  rows.forEach(([f, ko, src], i) => {
    const r = R[f], col = r.holds ? HEX.accent4 : HEX.accent5;
    s.addText([{ text: f + " ", options: { bold: true, fontSize: 17, color: C.text1 } }, { text: ko, options: { fontSize: 14, color: "3A4450", breakLine: true } },
               { text: src, options: { fontSize: 11, color: "6B7A8F" } }],
      { x: 0.6, y: by(i), w: 1.8, h: bh, valign: "middle", margin: 0, isTextBox: true });
    s.addShape(pres.shapes.RECTANGLE, { x: bx, y: by(i), w: r.p95 * scale, h: bh, fill: { color: col }, line: { color: col }, objectName: "bar " + f });
    s.addText(r.p95.toFixed(2) + " m", { x: bx + Math.max(r.p95, R.threshold) * scale + 0.15, y: by(i), w: 1.2, h: bh, fontSize: 18, bold: true, color: col, valign: "middle", margin: 0, isTextBox: true });
  });
  const tx = bx + R.threshold * scale;
  s.addShape(pres.shapes.LINE, { x: tx, y: 1.95, w: 0, h: by(2) + bh + 0.15 - 1.95, line: { color: HEX.dk1, width: 2, dashType: "dash" }, objectName: "threshold" });
  s.addText("limit " + R.threshold + " m", { x: tx - 0.7, y: by(2) + bh + 0.2, w: 1.4, h: 0.3, fontSize: 12, bold: true, color: HEX.dk1, align: "center", margin: 0, isTextBox: true });

  // consequence
  const cx = 8.2, cw = 4.5;
  card(s, cx, 2.15, cw, 1.15, "EAF6EF", "h1 ok");
  s.addText([{ text: "H1 mainline → as is", options: { bold: true, fontSize: 19, color: HEX.accent4, breakLine: true } },
             { text: "constant velocity is enough", options: { fontSize: 14, color: C.text1 } }],
    { x: cx + 0.25, y: 2.15, w: cw - 0.5, h: 1.15, valign: "middle", margin: 0, isTextBox: true });
  card(s, cx, 3.5, cw, 1.85, "FBE9EC", "h2 margin");
  s.addText([{ text: "H2a/H2b → margin", options: { bold: true, fontSize: 19, color: HEX.accent5, breakLine: true } },
             { text: "enlarge other cars by the\nmeasured error when checking", options: { fontSize: 14, color: C.text1 } }],
    { x: cx + 0.25, y: 3.5, w: 2.75, h: 1.85, valign: "middle", margin: 0, isTextBox: true });
  // mini icon: car with enlarged dashed footprint
  const ix = cx + 3.25, iy = 4.12;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: ix - 0.18, y: iy - 0.2, w: 1.16, h: 0.8, rectRadius: 0.12, fill: { type: "none" }, line: { color: HEX.accent5, width: 1.75, dashType: "dash" }, objectName: "enlarged footprint" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: ix, y: iy, w: 0.8, h: 0.4, rectRadius: 0.06, fill: { color: "B8C0CC" }, line: { color: HEX.dk1, width: 1 }, objectName: "other car" });

  s.addText(`highD ${R.H1.n_rec} recordings (mainline) · exiD ${R.H2a.n_rec} recordings (merge, exit) · adjacent-lane speed and gap ranges also set from these`, {
    x: 0.6, y: 6.25, w: 12.1, h: 0.35, fontSize: 12, color: "6B7A8F", margin: 0, isTextBox: true,
  });
  s.addNotes(D.notes[5]);
}

// ---------- Video slides ----------
function videoSlide(title, clip, lines, notes) {
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText(title, { placeholder: "title" });
  const w = video(s, clip, 0.6, 1.4, 5.3);
  const x = 0.6 + w + 0.4, tw = W - 0.6 - x;
  s.addText(D.clips[clip].scene_label.split(" · ")[0] + " · re-run · 0.5× speed", { x, y: 1.45, w: tw, h: 0.35, fontSize: 12, color: "9AA5B4", margin: 0, isTextBox: true });
  s.addText(lines.map(([who, txt, col], i) => [
    { text: who + "  ", options: { bold: true, color: col } },
    { text: txt, options: { color: "E6EAF0", breakLine: i < lines.length - 1 } },
  ]).flat(), { x, y: 2.0, w: tw, h: 3.2, fontSize: 20, valign: "top", paraSpaceAfter: 18, margin: 0, isTextBox: true });
  statusLegend(s, x, 5.65, true);
  s.addNotes(notes);
  return s;
}
const B1C = "B8C0CC", L1C = "4FC3D1";
videoSlide("Success 1: L1 swerves past", "win1", [
  ["B1", "INFEASIBLE → road departure", B1C],
  ["L1", "stays OK → avoids", L1C],
  ["seeds 3/3", "same outcome", HEX.accent1],
], D.notes[6]);
videoSlide("Success 2: L1 stops before the obstacle", "win2", [
  ["B1", "INFEASIBLE → road departure", B1C],
  ["L1", "slows → safe stop", L1C],
  ["seeds 3/3", "same outcome", HEX.accent1],
], D.notes[7]);

// ---------- 7. Quantitative ----------
{
  const s = pres.addSlide({ masterName: "LIGHT" });
  s.addText("Results: fewer departures, criteria not met", { placeholder: "title" });
  const H = D.h1;
  s.addChart([{ type: pres.charts.BAR, data: [
    { name: "B1 (baseline)", labels: ["Contacts", "Departures", "Completions"], values: [H.b1.contact, H.b1.departure, H.b1.completed] },
    { name: "L1 (ours)", labels: ["Contacts", "Departures", "Completions"], values: [H.l1.contact, H.l1.departure, H.l1.completed] },
    { name: "L2 (learned)", labels: ["Contacts", "Departures", "Completions"], values: [H.l2.contact, H.l2.departure, H.l2.completed] },
  ] }], {
    x: 0.6, y: 1.3, w: 6.6, h: 4.75, barDir: "col", barGapWidthPct: 60,
    chartColors: [HEX.accent3, HEX.accent2, "C3CAD4"],
    showTitle: true, title: "H1 mainline (40 scenes × 3 seeds = 120 runs)", titleFontSize: 14, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 13, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
    catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 14, valAxisLabelFontSize: 11,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    valGridLine: { color: "E3E7EC", size: 0.5 }, catGridLine: { style: "none" },
    showLegend: true, legendPos: "b", legendFontSize: 13, legendFontFace: "+mn-lt", legendColor: HEX.dk1,
  });
  const stats = [
    [`${H.b1.departure} → ${H.l1.departure}`, "road departures −41%", HEX.accent2],
    [`${H.b1.completed} → ${H.l1.completed}`, "completions (stops more)", HEX.accent5],
    [`${H.l1.p99.toFixed(0)} ms`, "compute p99 > 50 ms", HEX.accent5],
  ];
  stats.forEach(([big, small, col], i) => {
    const y = 1.3 + i * 0.95;
    s.addText(big, { x: 7.6, y, w: 2.6, h: 0.6, fontSize: 30, bold: true, color: col, valign: "middle", margin: 0, isTextBox: true });
    s.addText(small, { x: 10.2, y, w: 2.5, h: 0.6, fontSize: 15, color: "3A4450", valign: "middle", margin: 0, isTextBox: true });
  });
  const fams = ["H1", "H2a", "H2b"], gates = ["Contact", "Depart.", "Compl.", "Latency"];
  const gx = 7.6, gy = 4.25, cw = 1.0, ch = 0.34;
  gates.forEach((g, j) => s.addText(g, { x: gx + 0.7 + j * (cw + 0.08), y: gy, w: cw, h: ch, fontSize: 12, bold: true, color: "3A4450", align: "center", margin: 0, isTextBox: true }));
  fams.forEach((f, i) => {
    const y = gy + 0.38 + i * (ch + 0.08);
    s.addText(f, { x: gx, y, w: 0.65, h: ch, fontSize: 13, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
    D.gates[f].forEach((ok, j) => chip(s, ok ? "pass" : "fail", gx + 0.7 + j * (cw + 0.08), y, ok ? HEX.accent4 : HEX.accent5, { w: cw, h: ch, fontSize: 11 }));
  });
  card(s, 0.6, 6.2, 12.1, 0.55, HEX.lt2, "evaluated scenes");
  s.addText([
    { text: "Evaluated  ", options: { bold: true, color: HEX.dk1 } },
    { text: `Town13 120 scenes × 3 seeds × 3 methods = 1,080 runs  ·  H1 contacts: ${D.h1_sign.differing} scenes differ, L1 ${D.h1_sign.wins}–${D.h1_sign.losses} (p = ${D.h1_sign.p.toFixed(2)})`, options: { color: "3A4450" } },
  ], { x: 0.85, y: 6.2, w: 11.7, h: 0.55, fontSize: 13, valign: "middle", margin: 0, isTextBox: true });
  s.addNotes(D.notes[8]);
}

// ---------- 8. Failure video ----------
videoSlide("Failure: L1 loses its stop proof and departs", "fail1", [
  ["B1", "VERIFIED_STOP → stops", B1C],
  ["L1", "INFEASIBLE → departs", L1C],
  ["17 of 22", "new L1 failures", HEX.accent1],
], D.notes[9]);

// ---------- 9. Failure analysis ----------
{
  const s = pres.addSlide({ masterName: "LIGHT" });
  s.addText("Cause: departures only after ≥ 1 s INFEASIBLE", { placeholder: "title" });
  const heads = ["Large swerve", "Stop proof fails", "Hold-steer braking ≥ 1 s", "Road departure"];
  const subs = ["B1 16° vs L1 31°", "", "", ""];
  const fills = D.chain.map((c) => c.fill);
  const bw = 2.75, gap = 0.37, y = 1.45, bh = 1.0;
  heads.forEach((h, i) => {
    const x = 0.6 + i * (bw + gap);
    const f = fills[i];
    card(s, x, y, bw, bh, f === "red" ? "FBE9EC" : f === "amber" ? "FDF3DC" : HEX.lt2, "chain " + i);
    numDot(s, i + 1, x + 0.18, y + (bh - 0.38) / 2, f === "red" ? HEX.accent5 : f === "amber" ? "C98A00" : HEX.dk2, 0.38);
    s.addText(subs[i] ? [{ text: h, options: { bold: true, breakLine: true } }, { text: subs[i], options: { fontSize: 12, color: "3A4450" } }] : h,
      { x: x + 0.68, y, w: bw - 0.78, h: bh, fontSize: 15, bold: true, color: f === "red" ? HEX.accent5 : C.text1, valign: "middle", margin: 0, isTextBox: true });
    if (i < heads.length - 1) arrow(s, x + bw + 0.05, y + bh / 2, x + bw + gap - 0.05, y + bh / 2, "8A94A6", { width: 2.5 });
  });
  const B = D.bins;
  s.addChart([{ type: pres.charts.BAR, data: [{ name: "departure rate", labels: B.labels.map((l) => l + " cyc."), values: B.rate }] }], {
    x: 0.6, y: 2.85, w: 7.0, h: 3.85, barDir: "col", barGapWidthPct: 50,
    chartColors: [HEX.accent5],
    showTitle: true, title: "Departure rate by INFEASIBLE streak (1,080 runs)", titleFontSize: 14, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0%", dataLabelFontSize: 14, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
    valAxisLabelFormatCode: "0%", valAxisMaxVal: 0.6, valAxisMinVal: 0,
    catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 13, valAxisLabelFontSize: 11,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    valGridLine: { color: "E3E7EC", size: 0.5 }, catGridLine: { style: "none" }, showLegend: false,
    catAxisTitle: "20 cycles = 1 s", showCatAxisTitle: true, catAxisTitleFontSize: 12, catAxisTitleColor: HEX.dk2, catAxisTitleFontFace: "+mn-lt",
  });
  card(s, 8.0, 3.3, 4.7, 1.3, HEX.lt2, "b1 contrast");
  s.addText([{ text: "Under 1 s", options: { bold: true, fontSize: 24, color: C.text1, breakLine: true } }, { text: "0 departures", options: { fontSize: 16, color: "3A4450" } }],
    { x: 8.25, y: 3.3, w: 4.3, h: 1.3, valign: "middle", margin: 0, isTextBox: true });
  card(s, 8.0, 4.85, 4.7, 1.5, "E3F3F5", "takeaway");
  s.addText("The same large swerve makes\nboth L1's successes and failures", { x: 8.25, y: 4.85, w: 4.3, h: 1.5, fontSize: 17, bold: true, color: HEX.accent2, valign: "middle", margin: 0, isTextBox: true });
  s.addNotes(D.notes[10]);
}

// ---------- 10a. Why it failed: hypothesis 1 (dead maneuvers) ----------
function verdict(slide, x, y, text) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 1.7, h: 0.75, rectRadius: 0.1, rotate: -6,
    fill: { color: "FFFFFF", transparency: 100 }, line: { color: HEX.accent5, width: 4 }, objectName: "verdict " + text });
  slide.addText(text, { x, y, w: 1.7, h: 0.75, rotate: -6, fontSize: 21, bold: true, color: HEX.accent5, align: "center", valign: "middle", margin: 0, isTextBox: true });
}
{
  const s = pres.addSlide({ masterName: "LIGHT" });
  s.addText("Why it failed 1: dead maneuvers never come back?", { placeholder: "title" });
  const H = D.hyp1;
  const steps = [
    ["Idea", "Dead maneuvers never\nreturn → hard steering", HEX.lt2, HEX.dk2],
    ["Fix", "Reset dead maneuvers\n+ cap lateral 3 m/s²", "E3F3F5", HEX.accent2],
  ];
  const bw = 3.75, by = 1.5, bh = 1.6;
  steps.forEach(([h, t, fill, col], i) => {
    const x = 0.6 + i * (bw + 0.45);
    card(s, x, by, bw, bh, fill, "hyp1 " + h);
    chip(s, h, x + 0.25, by + 0.22, col, { w: 0.9, h: 0.38, fontSize: 14 });
    s.addText(t, { x: x + 0.25, y: by + 0.7, w: bw - 0.4, h: 0.8, fontSize: 16, color: C.text1, valign: "top", margin: 0, isTextBox: true });
    arrow(s, x + bw + 0.05, by + bh / 2, x + bw + 0.4, by + bh / 2, "8A94A6", { width: 2.5 });
  });
  const rx = 0.6 + 2 * (bw + 0.45);
  card(s, rx, by, bw, bh, "FBE9EC", "hyp1 result");
  chip(s, "Result", rx + 0.25, by + 0.22, HEX.accent5, { w: 0.9, h: 0.38, fontSize: 14 });
  s.addText("Fired every time,\nfailures unchanged", { x: rx + 0.25, y: by + 0.7, w: bw - 0.4, h: 0.8, fontSize: 16, bold: true, color: HEX.accent5, valign: "top", margin: 0, isTextBox: true });
  s.addChart([{ type: pres.charts.BAR, data: [{ name: "failed runs", labels: H.labels, values: H.fails }] }], {
    x: 0.6, y: 3.45, w: 7.6, h: 3.3, barDir: "col", barGapWidthPct: 60,
    chartColors: [HEX.accent3, HEX.accent2, HEX.accent2], varyColors: false,
    showTitle: true, title: H.title, titleFontSize: 14, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 16, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
    valAxisMinVal: 0, valAxisMaxVal: H.ymax, valAxisLabelFontSize: 11, catAxisLabelFontSize: 14,
    catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    valGridLine: { color: "E3E7EC", size: 0.5 }, catGridLine: { style: "none" }, showLegend: false,
  });
  s.addText(H.caption, { x: 8.6, y: 3.7, w: 4.1, h: 1.6, fontSize: 14, color: "3A4450", valign: "top", margin: 0, isTextBox: true });
  verdict(s, 9.6, 5.4, "Rejected");
  s.addNotes(D.notes[11]);
}

// ---------- 10b. Why it failed: hypothesis 2 (vehicle model grip) + comparison clip ----------
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("Why it failed 2: vehicle model ≠ real car?", { placeholder: "title" });
  const H = D.hyp2;
  const w = video(s, "hyp2", 0.6, 1.35, 4.9);
  const x = 0.6 + w + 0.4, tw = W - 0.6 - x;
  s.addText(D.clips.hyp2.scene_label, { x: 0.6, y: 6.3, w, h: 0.3, fontSize: 11, color: "9AA5B4", margin: 0, isTextBox: true });
  const rows = [
    ["Measured", H.measure, HEX.accent1],
    ["This scene", H.scene, L1C],
    ["80 scenes", H.dev, "B8C0CC"],
  ];
  s.addText(rows.map(([who, txt, col], i) => [
    { text: who + "  ", options: { bold: true, color: col } },
    { text: txt, options: { color: "E6EAF0", breakLine: i < rows.length - 1 } },
  ]).flat(), { x, y: 1.45, w: tw, h: 3.3, fontSize: 17, valign: "top", paraSpaceAfter: 16, margin: 0, isTextBox: true });
  verdict(s, x + 0.2, 4.55, "Rejected");
  s.addShape(pres.shapes.RECTANGLE, { x: x, y: 5.6, w: tw, h: 0.75, fill: { color: HEX.accent5 }, line: { color: HEX.accent5 }, objectName: "both rejected" });
  s.addText("Both hypotheses rejected", { x: x, y: 5.6, w: tw, h: 0.75, fontSize: 22, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true });
  s.addNotes(D.notes[12]);
}

// ---------- 10. Conclusion ----------
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("Conclusion: keep B1; next, fix the fallback", { placeholder: "title" });
  const cols = [
    ["Claim", HEX.accent4, ["Fewer H1 road departures (29 → 17)", "Departures follow ≥ 1 s of INFEASIBLE"]],
    ["Not claimed", HEX.accent5, ["Fewer contacts", "Better completion or latency"]],
    ["Next steps", HEX.accent1, ["Fallback that brakes along the lane", "Compute p99 ≤ 50 ms"]],
  ];
  cols.forEach(([h, col, items], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.5, 3.85, 3.0, "1F252D", "concl " + h);
    chip(s, h, x + 0.25, 1.75, col, { w: 1.8, h: 0.42, fontSize: 15 });
    s.addText(items.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < items.length - 1 } })), {
      x: x + 0.25, y: 2.45, w: 3.35, h: 1.9, fontSize: 17, color: "E6EAF0", valign: "top", paraSpaceAfter: 12, margin: 0, isTextBox: true,
    });
  });
  s.addText("Thank you", { x: 0.6, y: 5.3, w: 6, h: 0.5, fontSize: 22, bold: true, color: "FFFFFF", margin: 0, isTextBox: true });
  s.addNotes(D.notes[13]);
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote " + OUT);
})();
