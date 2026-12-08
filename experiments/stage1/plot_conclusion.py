"""One-figure summary of Stage 1 for the team: doc braking assumption vs CARLA.

Reads results/calibration_Town12.json and the full-brake 25 m/s trial logs;
writes results/stage1_conclusion.png.
Usage: python -I experiments/stage1/plot_conclusion.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
DOC_A, DOC_TD = 8.0, 0.1
MEAS, DOC = "#2a78d6", "#eb6834"          # validated pair (blue / orange)
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "font.family": ["Noto Sans CJK KR", "DejaVu Sans"], "font.size": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "lines.linewidth": 2,
})


def doc_stop(v):
    return v * DOC_TD + v ** 2 / (2 * DOC_A)


def main():
    cal = json.loads((RES / "calibration_Town12.json").read_text())
    full = sorted([r for r in cal["brake_map"] if r["brake"] == 1.0], key=lambda r: r["v0"])
    v_pts = np.array([r["v_step"] for r in full])        # actual speed at the step, not the nominal v0
    d_pts = np.array([r["stop_dist_m"] for r in full])
    a_m = float(np.mean([r["decel_ss"] for r in full if r["v0"] == 25]))
    td_m = float(np.mean([r["equiv_delay_s"] for r in full if r["v0"] == 25]))
    meas_stop = lambda vv: vv * td_m + vv ** 2 / (2 * a_m)   # noqa: E731

    fig, ax = plt.subplots(1, 3, figsize=(16, 5.0))

    # A. stopping distance vs speed + key cases
    v = np.linspace(19, 31, 100)
    a = ax[0]
    a.plot(v, doc_stop(v), color=DOC, ls="--", label="문서 가정 (8 m/s², 지연 0.1 s)")
    a.plot(v, meas_stop(v), color=MEAS, label=f"CARLA 실측 모델 ({a_m:.1f} m/s², 지연 {td_m:.2f} s)")
    a.plot(v_pts, d_pts, ls="", color=MEAS, marker="o", ms=8, label="CARLA 시행 (실제 시작 속도)")
    a.annotate(f"실측 {meas_stop(25):.1f} m\n문서 {doc_stop(25):.1f} m", (25, meas_stop(25)), xytext=(-120, 22),
               textcoords="offset points", color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    for d, txt in ((75, "사례 1: hazard 75 m → 정지 가능"), (37.5, "사례 2: hazard 37.5 m → 회피 필요")):
        a.plot([25], [d], marker="D", color=INK, ms=7)
        a.annotate(txt, (25, d), xytext=(10, 0), textcoords="offset points", ha="left", va="center", color=INK)
    a.set(xlabel="속도 [m/s]", ylabel="정지 거리 [m]", title="A. 25 m/s 정지 거리: 문서 41.6 m, 실측 43.0 m",
          ylim=(0, 85), xlim=(18.5, 31.5))
    a.legend(loc="lower right", frameon=False)

    # B. speed trace, full brake from 25 m/s
    b = ax[1]
    trials = json.loads((RES / "calib" / "Town12" / "trials.json").read_text())
    picks = [t for t in trials if t["kind"] == "brake" and t["v0"] == 25 and t["brake"] == 1.0 and not t["abort"]]
    for i, t in enumerate(picks):
        df = pd.read_csv(RES / "calib" / "Town12" / t["csv"])
        test = df[df.phase == "test"]
        v0 = df[df.phase == "settle"].v_fwd.iloc[-1]
        tt = np.r_[0.0, (np.arange(len(test)) + 1) * 0.05]
        b.plot(tt, np.r_[v0, test.v_fwd.to_numpy()], color=MEAS, lw=2 if i == 0 else 1, alpha=1 if i == 0 else 0.5,
               label="CARLA 실측 (2회)" if i == 0 else None)
    v0s = float(np.mean([r["v_step"] for r in full if r["v0"] == 25]))
    tm = np.linspace(0, 3.8, 300)
    vm = np.where(tm < DOC_TD, v0s, np.maximum(0, v0s - DOC_A * (tm - DOC_TD)))
    b.plot(tm, vm, color=DOC, ls="--", label=f"문서 가정 (같은 {v0s:.1f} m/s에서 시작)")
    b.annotate("7 m/s 아래에서 CARLA가 급정지\n(저속 제동 특성, 거리 영향은 작음)",
               (2.85, 3.0), xytext=(0.15, 4.0), color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    b.set(xlabel="제동 후 시간 [s]", ylabel="속도 [m/s]", title=f"B. '25 m/s' 완전 제동 (실제 시작 {v0s:.1f} m/s)",
          xlim=(0, 3.8))
    b.legend(loc="upper right", frameon=False)

    # C. braking-only boundary in TTC vs H1 range
    c = ax[2]
    c.axhspan(1.2, 3.0, color=GRID, alpha=0.6, lw=0)
    c.text(30.8, 2.95, "H1 TTC 범위 1.2–3.0 s", ha="right", va="top", color=INK2)
    c.plot(v, doc_stop(v) / v, color=DOC, ls="--", label="문서 가정")
    c.plot(v, meas_stop(v) / v, color=MEAS, label="CARLA 실측 모델")
    c.plot(v_pts, d_pts / v_pts, ls="", color=MEAS, marker="o", ms=8, label="CARLA 시행")
    c.text(19.2, 1.08, "선 아래: 제동만으로는 충돌 → 회피 필요", color=INK2)
    c.set(xlabel="속도 [m/s]", ylabel="제동만으로 멈출 수 있는 최소 TTC [s]",
          title=f"C. 제동 경계 (25 m/s): 문서 {doc_stop(25)/25:.2f} s, 실측 {meas_stop(25)/25:.2f} s",
          ylim=(1.0, 3.1), xlim=(18.5, 31.5))
    c.legend(loc="upper left", frameon=False)

    fig.suptitle("Stage 1 결론: 제동 지연 0.1 s는 맞고, 최대 감속만 8 → 7.7 m/s² (Town12, lincoln.mkz_2020)",
                 color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RES / "stage1_conclusion.png", dpi=130)


if __name__ == "__main__":
    main()
