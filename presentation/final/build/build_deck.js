// Final presentation deck (KO), Team MPPIlot. Build:
//   cd presentation/final/build && node build_deck.js
// Inputs: ../media/*.mp4 + *_poster.png (BEV clips), deck_data.json (numbers).
// Output: ../MPPIlot_final_ko.pptx
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("./apply_theme.js");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_data.json"), "utf8"));
const MEDIA = path.join(__dirname, "..", "media");
const OUT = path.join(__dirname, "..", "MPPIlot_final_ko.pptx");

const THEME = {
  name: "MPPIlot Asphalt",
  headFontFace: "Malgun Gothic",
  bodyFontFace: "Malgun Gothic",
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
pres.title = "Reveal-Aware MPPI — 최종 발표";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333;

const FOOT = "Team MPPIlot · Smart Autonomous Driving System Control · 2026 가을";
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
  slide.addText("궤적·하단 띠 색 = planner 상태", {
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
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.85, w: 7.4, h: 1.15, fontSize: 50, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
  ],
});
{
  const s = pres.addSlide({ masterName: "COVER" });
  s.addImage({ path: path.join(MEDIA, "cover", "cover_road.png"), x: W - 5.0, y: 0, w: 5.0, h: 7.5, objectName: "cover road" });
  s.addText("Smart Autonomous Driving System Control", { x: 0.8, y: 2.3, w: 7.2, h: 0.4, fontSize: 16, color: "9AA5B4", valign: "middle", margin: 0, isTextBox: true });
  s.addText("Reveal-Aware MPPI", { placeholder: "title" });
  s.addText("조연우 · 권준형", { x: 0.8, y: 4.25, w: 7.2, h: 0.5, fontSize: 20, color: "E6EAF0", valign: "top", margin: 0, isTextBox: true });
  s.addNotes(D.notes[0]);
}

// ---------- 2. Problem framing: one picture, one sentence ----------
{
  const s = pres.addSlide({ masterName: "LIGHT" });
  s.addText("문제의식", { placeholder: "title" });
  const pw = 5.95, ph = pw * 220 / 640, py = 1.85;
  [["reveal_before", "방금 전", HEX.accent4], ["reveal_after", "50 ms 뒤 · 멈춘 차가 보임", HEX.accent5]].forEach(([f, lab, col], i) => {
    const x = 0.6 + i * (pw + 0.2);
    s.addText(lab, { x, y: py - 0.5, w: pw, h: 0.4, fontSize: 18, bold: true, color: col, margin: 0, isTextBox: true });
    s.addImage({ path: path.join(MEDIA, "scenes", f + ".png"), x, y: py, w: pw, h: ph, objectName: "reveal " + f });
  });
  s.addText("50 ms 전의 좋은 계획이, 지금은 충돌 경로다", { x: 0.6, y: py + ph + 0.55, w: 12.1, h: 0.8, fontSize: 36, bold: true, color: C.text1, align: "center", valign: "middle", margin: 0, isTextBox: true });
  s.addText("기본 MPPI에는 '직전 계획이 무효가 됐다'를 알아채는 기능이 없다", { x: 0.6, y: py + ph + 1.4, w: 12.1, h: 0.5, fontSize: 22, bold: true, color: HEX.accent5, align: "center", valign: "middle", margin: 0, isTextBox: true });
  s.addText("90 km/h에서 50 ms = 1.25 m", { x: 0.6, y: py + ph + 2.0, w: 12.1, h: 0.4, fontSize: 16, color: "6B7A8F", align: "center", margin: 0, isTextBox: true });
  s.addNotes(D.notes[1]);
}

// ---------- 2. Problem ----------
{
  const s = pres.addSlide({ masterName: "LIGHT" });
  s.addText("왜 어려운가: MPPI는 직전 계획 주변만 뒤진다", { placeholder: "title" });
  // top: MPPI in three steps (one line)
  const steps = ["후보 뽑기 (최대 512개)", "2.5초 굴려 채점", "가중평균 → 실행"];
  steps.forEach((t, i) => {
    const x = 0.6 + i * 4.1;
    numDot(s, i + 1, x, 1.45, HEX.dk2, 0.4);
    s.addText(t, { x: x + 0.52, y: 1.45, w: 3.3, h: 0.4, fontSize: 17, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
    if (i < 2) arrow(s, x + 3.45, 1.65, x + 3.95, 1.65, "8A94A6", { width: 2 });
  });
  s.addText("50 ms마다 반복", { x: 0.6, y: 1.95, w: 6, h: 0.3, fontSize: 12, color: "6B7A8F", margin: 0, isTextBox: true });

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
  s.addText("멈춘 차", { x: hx + 0.7, y: ey - 0.18, w: 1.4, h: 0.36, fontSize: 15, bold: true, color: HEX.accent5, margin: 0, isTextBox: true });
  s.addText("왼쪽 회피", { x: rx + 8.7, y: laneY(0) - 0.18, w: 1.6, h: 0.36, fontSize: 15, bold: true, color: HEX.accent4, margin: 0, isTextBox: true });
  s.addText("오른쪽 회피", { x: rx + 8.7, y: laneY(2) - 0.18, w: 1.6, h: 0.36, fontSize: 15, bold: true, color: HEX.accent4, margin: 0, isTextBox: true });
  s.addText("내 차", { x: ex, y: ey + 0.26, w: 0.9, h: 0.3, fontSize: 13, color: "3A4450", margin: 0, isTextBox: true });
  s.addText("평균 = 다시 직진", { x: ex + 2.6, y: ey + 0.45, w: 2.6, h: 0.36, fontSize: 15, bold: true, color: HEX.accent5, margin: 0, isTextBox: true });
  s.addText("B0 = pure MPPI · B1 = 기준선 (선행연구, 4기동) · L1 = 우리 방법 · L2 = 학습형 비교군", {
    x: 0.6, y: 6.1, w: 12.1, h: 0.35, fontSize: 13, color: "6B7A8F", margin: 0, isTextBox: true,
  });
  s.addNotes(D.notes[2]);
}

// ---------- 3. Control loop: where B1 / L1 / L2 differ ----------
{
  const s = pres.addSlide({ masterName: "LIGHT" });
  s.addText("한 주기 제어 루프: B0 · B1 · L1 · L2는 어디가 다른가", { placeholder: "title" });
  const L2C = "7B6CB0", L2BG = "ECE9F5", TEAL_BG = "E3F3F5";
  const x0 = 2.05, gap = 0.14, ncol = 6;
  const cw = (12.73 - x0 - gap * (ncol - 1)) / ncol;
  const cx = (i) => x0 + i * (cw + gap);
  // group labels
  const gy = 1.3;
  s.addShape(pres.shapes.LINE, { x: cx(0), y: gy + 0.32, w: cx(4) + cw - cx(0), h: 0, line: { color: "8A94A6", width: 1.5 }, objectName: "planner span" });
  s.addText("MPPI planner (50 ms마다)", { x: cx(0), y: gy, w: 5, h: 0.3, fontSize: 12, bold: true, color: "6B7A8F", margin: 0, isTextBox: true });
  s.addShape(pres.shapes.LINE, { x: cx(5), y: gy + 0.32, w: cw, h: 0, line: { color: "8A94A6", width: 1.5 }, objectName: "harness span" });
  s.addText("harness → CARLA", { x: cx(5), y: gy, w: cw, h: 0.3, fontSize: 12, bold: true, color: "6B7A8F", margin: 0, isTextBox: true });
  // stage headers
  const hy = 1.75, hh = 0.55;
  const heads = ["감지", "제안\n(후보 중심)", "배분\n(기동별 개수)", "굴려 채점\n→ 평균", "안전 검증", "실행"];
  s.addText("관측 →", { x: 0.6, y: hy, w: 1.35, h: hh, fontSize: 14, bold: true, color: "3A4450", valign: "middle", margin: 0, isTextBox: true });
  heads.forEach((h, i) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: cx(i), y: hy, w: cw, h: hh, rectRadius: 0.06, fill: { color: HEX.dk2 }, line: { color: HEX.dk2 }, objectName: "stage " + i });
    s.addText(h, { x: cx(i), y: hy, w: cw, h: hh, fontSize: 13, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true });
  });
  // controller rows (only stages 1-3 differ). Cell style: base = B0/B1 plain, same = "B1과 같음", own = differs from B1
  const ry = (r) => 2.5 + r * 0.82, rh = 0.72;
  const rows = [
    ["B0", "pure MPPI", "6B7A8F", null, [["base", "없음"], ["base", "직전 계획 주변만"], ["base", "기동 구분 없음"]]],
    ["B1", "선행연구 · 기준선", HEX.dk2, null, [["base", "없음"], ["base", "직전 계획 +\n4기동 중심"], ["base", "4기동 고정"]]],
    ["L1", "ours · 규칙", HEX.accent2, TEAL_BG, [["own", "장애물 감지"], ["own", "리셋 +\n2배 넓게"], ["own", "잘 되는\n기동에 더"]]],
    ["L2", "학습형", L2C, L2BG, [["same", "B1과 같음"], ["own", "신경망이\n중심 예측"], ["same", "B1과 같음"]]],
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
  [["50 ms 안에\n되는 만큼 굴림", null], ["충돌 · 이탈\n+ 정지 증명", null], ["", "exec"]].forEach(([txt, kind], k) => {
    const i = 3 + k;
    card(s, cx(i), sy, cw, sh, HEX.lt2, "shared " + i);
    if (kind !== "exec") {
      s.addText(txt, { x: cx(i), y: sy, w: cw, h: sh * 0.6, fontSize: 14, bold: true, color: C.text1, align: "center", valign: "middle", margin: 0.04, isTextBox: true });
    } else {
      const outs = [["OK", HEX.accent4, "계획대로"], ["VERIFIED_STOP", HEX.accent1, "증명된 제동"], ["INFEASIBLE", HEX.accent5, "조향 그대로\n+ 최대 제동"]];
      outs.forEach(([t, c, d], j) => {
        const yy = sy + 0.2 + j * 1.05;
        chip(s, t, cx(i) + 0.1, yy, c, { w: cw - 0.2, h: 0.3, fontSize: 10 });
        s.addText(d, { x: cx(i) + 0.05, y: yy + 0.32, w: cw - 0.1, h: 0.5, fontSize: 12, bold: j === 2, color: j === 2 ? HEX.accent5 : C.text1, align: "center", valign: "top", margin: 0, isTextBox: true });
      });
    }
  });
  s.addText("모두 동일", { x: cx(3), y: sy + sh - 0.5, w: cx(4) + cw - cx(3), h: 0.4, fontSize: 14, bold: true, color: "6B7A8F", align: "center", valign: "middle", margin: 0, isTextBox: true });
  // feedback loop: execute -> next cycle's detect
  const ly = sy + sh + 0.25;
  arrow(s, cx(5) + cw / 2, sy + sh, cx(5) + cw / 2, ly, "8A94A6", { head: false, dash: "dash", name: "loop down" });
  arrow(s, cx(5) + cw / 2, ly, cx(0) + cw / 2, ly, "8A94A6", { head: false, dash: "dash", name: "loop across" });
  arrow(s, cx(0) + cw / 2, ly, cx(0) + cw / 2, sy + sh + 0.02, "8A94A6", { dash: "dash", name: "loop up" });
  s.addText("다음 주기 (50 ms 뒤)", { x: cx(1), y: ly + 0.05, w: 4, h: 0.3, fontSize: 12, color: "6B7A8F", margin: 0, isTextBox: true });
  s.addText([
    { text: "청록 · 보라 칸", options: { bold: true, color: C.text1 } },
    { text: " = B1과 다른 부분 · Town12 개발 세트 H1 충돌: B0 15 run vs B1 2 run → 기준선은 B1", options: { color: "3A4450" } },
  ], { x: 0.6, y: 6.4, w: 12.1, h: 0.35, fontSize: 13, margin: 0, isTextBox: true });
  s.addNotes(D.notes[3]);
}

// ---------- 4. Protocol ----------
{
  const s = pres.addSlide({ masterName: "LIGHT" });
  s.addText("검증: 세 가지 상황, 처음 보는 맵, 미리 정한 기준", { placeholder: "title" });
  // scene sketches first, so they don't sit under a particular map
  s.addText("세 가지 상황 (두 맵 모두 같은 구성)", { x: 0.6, y: 1.3, w: 6, h: 0.38, fontSize: 17, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
  const lgy = 1.3;
  [["EGO", HEX.accent2, "내 차"], ["HAZ", HEX.accent5, "멈춘 차"]].forEach(([k, col, t], j) => {
    const x = 7.0 + j * 1.6;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: lgy + 0.08, w: 0.42, h: 0.22, rectRadius: 0.04, fill: { color: col }, line: { color: "1B1F24", width: 0.75 }, objectName: "legend " + k });
    s.addText(t, { x: x + 0.5, y: lgy, w: 1.0, h: 0.38, fontSize: 13, color: "3A4450", valign: "middle", margin: 0, isTextBox: true });
  });
  s.addShape(pres.shapes.LINE, { x: 10.2, y: lgy + 0.19, w: 0.55, h: 0, line: { color: HEX.accent1, width: 3, dashType: "dash" }, objectName: "legend route" });
  s.addText("가려던 길", { x: 10.85, y: lgy, w: 1.5, h: 0.38, fontSize: 13, color: "3A4450", valign: "middle", margin: 0, isTextBox: true });

  const fams = [["h1", "H1 · 본선", "주 시험", true], ["h2a", "H2a · 합류", "악화만 없으면", false], ["h2b", "H2b · 진출", "악화만 없으면", false]];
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
    { text: "에서 튜닝   →   ", options: { color: "3A4450" } },
    { text: "Town13 (처음 보는 맵)", options: { bold: true, color: HEX.accent2 } },
    { text: "에서 시험 · 120 장면 × 3 seed × 3 방법 = 1,080 run", options: { color: "3A4450" } },
  ], { x: 0.85, y: my, w: 11.7, h: 0.7, fontSize: 16, valign: "middle", margin: 0, isTextBox: true });

  s.addText("통과 조건 (L1 vs B1)", { x: 0.6, y: 5.3, w: 5, h: 0.36, fontSize: 15, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
  const gates = [["충돌", "유의하게 감소"], ["도로 이탈", "0"], ["완주", "B1 이상"], ["계산 시간", "p99 ≤ 50 ms"]];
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
  s.addText("실데이터 확인: 다른 차를 '등속'으로 예측해도 되나?", { placeholder: "title" });
  const R = D.realdata;
  s.addText("1초 뒤 위치 예측 오차 (95%)", { x: 0.6, y: 1.4, w: 6.8, h: 0.4, fontSize: 16, bold: true, color: C.text1, margin: 0, isTextBox: true });
  const bx = 2.5, scale = 3.9, maxM = 1.2;              // inches per metre
  const rows = [["H1", "본선", "highD"], ["H2a", "합류", "exiD"], ["H2b", "진출", "exiD"]];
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
  s.addText("기준 " + R.threshold + " m", { x: tx - 0.7, y: by(2) + bh + 0.2, w: 1.4, h: 0.3, fontSize: 12, bold: true, color: HEX.dk1, align: "center", margin: 0, isTextBox: true });

  // consequence
  const cx = 8.2, cw = 4.5;
  card(s, cx, 2.15, cw, 1.15, "EAF6EF", "h1 ok");
  s.addText([{ text: "H1 본선 → 그대로", options: { bold: true, fontSize: 19, color: HEX.accent4, breakLine: true } },
             { text: "등속 예측으로 충분", options: { fontSize: 14, color: C.text1 } }],
    { x: cx + 0.25, y: 2.15, w: cw - 0.5, h: 1.15, valign: "middle", margin: 0, isTextBox: true });
  card(s, cx, 3.5, cw, 1.85, "FBE9EC", "h2 margin");
  s.addText([{ text: "H2a·H2b → 여유 추가", options: { bold: true, fontSize: 19, color: HEX.accent5, breakLine: true } },
             { text: "다른 차를 측정 오차만큼\n크게 잡고 검사", options: { fontSize: 14, color: C.text1 } }],
    { x: cx + 0.25, y: 3.5, w: 2.75, h: 1.85, valign: "middle", margin: 0, isTextBox: true });
  // mini icon: car with enlarged dashed footprint
  const ix = cx + 3.25, iy = 4.12;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: ix - 0.18, y: iy - 0.2, w: 1.16, h: 0.8, rectRadius: 0.12, fill: { type: "none" }, line: { color: HEX.accent5, width: 1.75, dashType: "dash" }, objectName: "enlarged footprint" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: ix, y: iy, w: 0.8, h: 0.4, rectRadius: 0.06, fill: { color: "B8C0CC" }, line: { color: HEX.dk1, width: 1 }, objectName: "other car" });

  s.addText(`highD ${R.H1.n_rec} recording (본선) · exiD ${R.H2a.n_rec} recording (합류·진출) · 옆 차선 속도·차간거리 범위도 여기서 설정`, {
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
  s.addText(D.clips[clip].scene_label.split(" · ")[0] + " · 재실행 · 0.5배속", { x, y: 1.45, w: tw, h: 0.35, fontSize: 12, color: "9AA5B4", margin: 0, isTextBox: true });
  s.addText(lines.map(([who, txt, col], i) => [
    { text: who + "  ", options: { bold: true, color: col } },
    { text: txt, options: { color: "E6EAF0", breakLine: i < lines.length - 1 } },
  ]).flat(), { x, y: 2.0, w: tw, h: 3.2, fontSize: 20, valign: "top", paraSpaceAfter: 18, margin: 0, isTextBox: true });
  statusLegend(s, x, 5.65, true);
  s.addNotes(notes);
  return s;
}
const B1C = "B8C0CC", L1C = "4FC3D1";
videoSlide("잘 된 경우 ①: L1은 피해서 지나간다", "win1", [
  ["B1", "INFEASIBLE → 도로 이탈", B1C],
  ["L1", "OK 유지 → 회피 성공", L1C],
  ["seed 3/3", "같은 결과", HEX.accent1],
], D.notes[6]);
videoSlide("잘 된 경우 ②: L1은 장애물 앞에서 멈춘다", "win2", [
  ["B1", "INFEASIBLE → 도로 이탈", B1C],
  ["L1", "감속 → 안전 정지", L1C],
  ["seed 3/3", "같은 결과", HEX.accent1],
], D.notes[7]);

// ---------- 7. Quantitative ----------
{
  const s = pres.addSlide({ masterName: "LIGHT" });
  s.addText("정량 결과: 이탈은 줄었지만 기준은 통과 못 함", { placeholder: "title" });
  const H = D.h1;
  s.addChart([{ type: pres.charts.BAR, data: [
    { name: "B1 (기준선)", labels: ["충돌", "도로 이탈", "완주"], values: [H.b1.contact, H.b1.departure, H.b1.completed] },
    { name: "L1 (ours)", labels: ["충돌", "도로 이탈", "완주"], values: [H.l1.contact, H.l1.departure, H.l1.completed] },
    { name: "L2 (학습형)", labels: ["충돌", "도로 이탈", "완주"], values: [H.l2.contact, H.l2.departure, H.l2.completed] },
  ] }], {
    x: 0.6, y: 1.3, w: 6.6, h: 4.75, barDir: "col", barGapWidthPct: 60,
    chartColors: [HEX.accent3, HEX.accent2, "C3CAD4"],
    showTitle: true, title: "H1 본선 (40장면 × 3 seed = 120 run)", titleFontSize: 14, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 13, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
    catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 14, valAxisLabelFontSize: 11,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    valGridLine: { color: "E3E7EC", size: 0.5 }, catGridLine: { style: "none" },
    showLegend: true, legendPos: "b", legendFontSize: 13, legendFontFace: "+mn-lt", legendColor: HEX.dk1,
  });
  const stats = [
    [`${H.b1.departure} → ${H.l1.departure}`, "도로 이탈 −41%", HEX.accent2],
    [`${H.b1.completed} → ${H.l1.completed}`, "완주 (더 자주 멈춤)", HEX.accent5],
    [`${H.l1.p99.toFixed(0)} ms`, "계산 p99 > 50 ms", HEX.accent5],
  ];
  stats.forEach(([big, small, col], i) => {
    const y = 1.3 + i * 0.95;
    s.addText(big, { x: 7.6, y, w: 2.6, h: 0.6, fontSize: 30, bold: true, color: col, valign: "middle", margin: 0, isTextBox: true });
    s.addText(small, { x: 10.2, y, w: 2.5, h: 0.6, fontSize: 15, color: "3A4450", valign: "middle", margin: 0, isTextBox: true });
  });
  const fams = ["H1", "H2a", "H2b"], gates = ["충돌", "이탈", "완주", "지연"];
  const gx = 7.6, gy = 4.25, cw = 1.0, ch = 0.34;
  gates.forEach((g, j) => s.addText(g, { x: gx + 0.7 + j * (cw + 0.08), y: gy, w: cw, h: ch, fontSize: 12, bold: true, color: "3A4450", align: "center", margin: 0, isTextBox: true }));
  fams.forEach((f, i) => {
    const y = gy + 0.38 + i * (ch + 0.08);
    s.addText(f, { x: gx, y, w: 0.65, h: ch, fontSize: 13, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
    D.gates[f].forEach((ok, j) => chip(s, ok ? "통과" : "실패", gx + 0.7 + j * (cw + 0.08), y, ok ? HEX.accent4 : HEX.accent5, { w: cw, h: ch, fontSize: 11 }));
  });
  card(s, 0.6, 6.2, 12.1, 0.55, HEX.lt2, "evaluated scenes");
  s.addText([
    { text: "평가 규모  ", options: { bold: true, color: HEX.dk1 } },
    { text: `Town13 120장면 (상황별 40) × seed 3 × 방법 3 = 1,080 run  ·  H1 충돌: 결과 갈린 장면 ${D.h1_sign.differing}개, L1 ${D.h1_sign.wins}승 ${D.h1_sign.losses}패 (p = ${D.h1_sign.p.toFixed(2)})`, options: { color: "3A4450" } },
  ], { x: 0.85, y: 6.2, w: 11.7, h: 0.55, fontSize: 13, valign: "middle", margin: 0, isTextBox: true });
  s.addNotes(D.notes[8]);
}

// ---------- 8. Failure video ----------
videoSlide("실패 사례: L1은 제동 증명을 잃고 벗어난다", "fail1", [
  ["B1", "VERIFIED_STOP → 정지", B1C],
  ["L1", "INFEASIBLE → 이탈", L1C],
  ["22 중 17", "L1 새 실패가 이 패턴", HEX.accent1],
], D.notes[9]);

// ---------- 9. Failure analysis ----------
{
  const s = pres.addSlide({ masterName: "LIGHT" });
  s.addText("실패 원인: 이탈은 1초 이상 INFEASIBLE 뒤에만", { placeholder: "title" });
  const heads = ["크게 꺾어 회피", "정지 증명 실패", "조향 유지 제동 ≥ 1초", "도로 이탈"];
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
  s.addChart([{ type: pres.charts.BAR, data: [{ name: "도로 이탈 비율", labels: B.labels.map((l) => l + "주기"), values: B.rate }] }], {
    x: 0.6, y: 2.85, w: 7.0, h: 3.85, barDir: "col", barGapWidthPct: 50,
    chartColors: [HEX.accent5],
    showTitle: true, title: "INFEASIBLE 연속 길이별 도로 이탈 비율 (1,080 run)", titleFontSize: 14, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0%", dataLabelFontSize: 14, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
    valAxisLabelFormatCode: "0%", valAxisMaxVal: 0.6, valAxisMinVal: 0,
    catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 13, valAxisLabelFontSize: 11,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    valGridLine: { color: "E3E7EC", size: 0.5 }, catGridLine: { style: "none" }, showLegend: false,
    catAxisTitle: "20주기 = 1초", showCatAxisTitle: true, catAxisTitleFontSize: 12, catAxisTitleColor: HEX.dk2, catAxisTitleFontFace: "+mn-lt",
  });
  card(s, 8.0, 3.3, 4.7, 1.3, HEX.lt2, "b1 contrast");
  s.addText([{ text: "1초 미만", options: { bold: true, fontSize: 24, color: C.text1, breakLine: true } }, { text: "이탈 0건", options: { fontSize: 16, color: "3A4450" } }],
    { x: 8.25, y: 3.3, w: 4.3, h: 1.3, valign: "middle", margin: 0, isTextBox: true });
  card(s, 8.0, 4.85, 4.7, 1.5, "E3F3F5", "takeaway");
  s.addText("같은 '큰 회피'가\nL1의 성공과 실패를 함께 만든다", { x: 8.25, y: 4.85, w: 4.3, h: 1.5, fontSize: 17, bold: true, color: HEX.accent2, valign: "middle", margin: 0, isTextBox: true });
  s.addNotes(D.notes[10]);
}

// ---------- 10a. Why it failed: hypothesis 1 (dead maneuvers) ----------
function verdict(slide, x, y, text) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 1.7, h: 0.75, rectRadius: 0.1, rotate: -6,
    fill: { color: "FFFFFF", transparency: 100 }, line: { color: HEX.accent5, width: 4 }, objectName: "verdict " + text });
  slide.addText(text, { x, y, w: 1.7, h: 0.75, rotate: -6, fontSize: 30, bold: true, color: HEX.accent5, align: "center", valign: "middle", margin: 0, isTextBox: true });
}
{
  const s = pres.addSlide({ masterName: "LIGHT" });
  s.addText("안 된 이유 분석 ①: 죽은 기동이 안 돌아와서?", { placeholder: "title" });
  const H = D.hyp1;
  const steps = [
    ["가설", "한쪽 기동 후보가 다 죽으면\n다시 안 나온다 → 크게 꺾임", HEX.lt2, HEX.dk2],
    ["수정", "0.25초 죽으면 기동 중심 리셋\n+ 쏠림·횡가속 3 m/s² 제한", "E3F3F5", HEX.accent2],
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
  chip(s, "결과", rx + 0.25, by + 0.22, HEX.accent5, { w: 0.9, h: 0.38, fontSize: 14 });
  s.addText("장치는 매번 작동했지만\n실패 수는 그대로", { x: rx + 0.25, y: by + 0.7, w: bw - 0.4, h: 0.8, fontSize: 16, bold: true, color: HEX.accent5, valign: "top", margin: 0, isTextBox: true });
  s.addChart([{ type: pres.charts.BAR, data: [{ name: "실패 run", labels: H.labels, values: H.fails }] }], {
    x: 0.6, y: 3.45, w: 7.6, h: 3.3, barDir: "col", barGapWidthPct: 60,
    chartColors: [HEX.accent3, HEX.accent2, HEX.accent2], varyColors: false,
    showTitle: true, title: H.title, titleFontSize: 14, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 16, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
    valAxisMinVal: 0, valAxisMaxVal: H.ymax, valAxisLabelFontSize: 11, catAxisLabelFontSize: 14,
    catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    valGridLine: { color: "E3E7EC", size: 0.5 }, catGridLine: { style: "none" }, showLegend: false,
  });
  s.addText(H.caption, { x: 8.6, y: 3.7, w: 4.1, h: 1.6, fontSize: 14, color: "3A4450", valign: "top", margin: 0, isTextBox: true });
  verdict(s, 9.6, 5.4, "기각");
  s.addNotes(D.notes[11]);
}

// ---------- 10b. Why it failed: hypothesis 2 (vehicle model grip) + comparison clip ----------
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("안 된 이유 분석 ②: 차량 모델이 실제와 달라서?", { placeholder: "title" });
  const H = D.hyp2;
  const w = video(s, "hyp2", 0.6, 1.35, 4.9);
  const x = 0.6 + w + 0.4, tw = W - 0.6 - x;
  s.addText(D.clips.hyp2.scene_label, { x: 0.6, y: 6.3, w, h: 0.3, fontSize: 11, color: "9AA5B4", margin: 0, isTextBox: true });
  const rows = [
    ["측정", H.measure, HEX.accent1],
    ["이 장면", H.scene, L1C],
    ["80장면", H.dev, "B8C0CC"],
  ];
  s.addText(rows.map(([who, txt, col], i) => [
    { text: who + "  ", options: { bold: true, color: col } },
    { text: txt, options: { color: "E6EAF0", breakLine: i < rows.length - 1 } },
  ]).flat(), { x, y: 1.45, w: tw, h: 3.3, fontSize: 17, valign: "top", paraSpaceAfter: 16, margin: 0, isTextBox: true });
  verdict(s, x + 0.2, 4.55, "기각");
  s.addShape(pres.shapes.RECTANGLE, { x: x, y: 5.6, w: tw, h: 0.75, fill: { color: HEX.accent5 }, line: { color: HEX.accent5 }, objectName: "both rejected" });
  s.addText("두 가설 모두 기각", { x: x, y: 5.6, w: tw, h: 0.75, fontSize: 22, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true });
  s.addNotes(D.notes[12]);
}

// ---------- 10. Conclusion ----------
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("결론: B1 유지, 다음은 '대체 동작' 수정", { placeholder: "title" });
  const cols = [
    ["주장", HEX.accent4, ["H1 도로 이탈 감소 (29 → 17)", "이탈 원인 = 1초 이상 INFEASIBLE"]],
    ["주장 안 함", HEX.accent5, ["충돌 개선", "완주·계산 시간 개선"]],
    ["다음 단계", HEX.accent1, ["차로 따라 제동하는 대체 동작", "계산 p99 ≤ 50 ms"]],
  ];
  cols.forEach(([h, col, items], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.5, 3.85, 3.0, "1F252D", "concl " + h);
    chip(s, h, x + 0.25, 1.75, col, { w: 1.8, h: 0.42, fontSize: 15 });
    s.addText(items.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < items.length - 1 } })), {
      x: x + 0.25, y: 2.45, w: 3.35, h: 1.9, fontSize: 17, color: "E6EAF0", valign: "top", paraSpaceAfter: 12, margin: 0, isTextBox: true,
    });
  });
  s.addText("감사합니다", { x: 0.6, y: 5.3, w: 6, h: 0.5, fontSize: 22, bold: true, color: "FFFFFF", margin: 0, isTextBox: true });
  s.addNotes(D.notes[13]);
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote " + OUT);
})();
