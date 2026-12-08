"""Assemble deck_data.json (numbers + speaker notes) for build_deck.js.

Sources: locked Town13 runs/gate reports (outputs/stage2) and the Stage 5
re-run trace analysis (outputs/stage5_media/analysis.json).

  python presentation/final/build/make_deck_data.py
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).with_name("deck_data.json")
MEDIA = ROOT / "presentation" / "final" / "media"


def jl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def clip_meta(name: str) -> dict:
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height:format=duration", "-of", "json", str(MEDIA / f"{name}.mp4")],
                           check=True, capture_output=True, text=True)
    info = json.loads(probe.stdout)
    st = info["streams"][0]
    return {"file": f"{name}.mp4", "poster": f"{name}_poster.jpg", "aspect": st["width"] / st["height"],
            "duration_s": round(float(info["format"]["duration"]), 1)}


def trace_fails(folder: Path, ctrl: str | None = None) -> tuple[int, int]:
    """(failed runs, runs) in a record-scenes trace folder; failed = contact or road departure."""
    recs = [json.loads(f.read_text())["record"] for f in sorted(folder.glob("*.json"))]
    recs = [r for r in recs if ctrl is None or r["controller"] == ctrl]
    return sum(bool(r["contact"] or r["road_departure"]) for r in recs), len(recs)


def trace_departures(folder: Path, ctrl: str) -> int:
    recs = [json.loads(f.read_text())["record"] for f in sorted(folder.glob("*.json"))]
    return sum(bool(r["road_departure"]) for r in recs if r["controller"] == ctrl)


def main() -> int:
    runs = jl(ROOT / "outputs" / "stage2" / "stage2_test_runs.jsonl")
    gate = json.loads((ROOT / "outputs" / "stage2" / "stage4_gate_report.json").read_text())
    ana = json.loads((ROOT / "outputs" / "stage5_media" / "analysis.json").read_text())

    def fam_stats(ctrl: str, fam: str = "H1") -> dict:
        rs = [r for r in runs if r["controller"] == ctrl and r["family"] == fam]
        lat = sorted(x for r in rs for x in r["cycle_latencies_ms"])
        p99 = lat[min(len(lat) - 1, int(round(0.99 * (len(lat) - 1))))]
        return {"departure": sum(r["road_departure"] for r in rs), "completed": sum(r["completed"] for r in rs),
                "p99": p99, "miss": 100.0 * sum(x > 50.0 for x in lat) / len(lat)}

    h1g = gate["families"]["H1"]
    h1 = {c: fam_stats(c) for c in ("b1", "l1", "l2")}
    h1["b1"]["contact"] = h1g["contact_runs_baseline"]
    h1["l1"]["contact"] = h1g["contact_runs_candidate"]
    l2g = json.loads((ROOT / "outputs" / "stage2" / "stage4_l2_gate_report.json").read_text())
    h1["l2"]["contact"] = l2g["families"]["H1"]["contact_runs_candidate"]
    st = h1g["contact_sign_test"]
    h1["sign"] = {"w": st["wins"], "l": st["losses"], "t": st["ties"], "p": st["p_value_one_sided"]}
    gates = {f: [v["contact_gate_passed"], v["road_departure_gate_passed"], v["completion_gate_passed"],
                 v["latency_gate_passed"]] for f, v in gate["families"].items()}

    # Departure rate by INFEASIBLE-cycle bins (all 1,080 locked runs).
    bins = [(0, 9, "0–9"), (10, 19, "10–19"), (20, 29, "20–29"), (30, 10**6, "30+")]
    labels, rate, counts = [], [], []
    for lo, hi, lab in bins:
        b = [r for r in runs if lo <= r["infeasible_cycles"] <= hi]
        d = sum(r["road_departure"] for r in b)
        labels.append(lab)
        rate.append(round(d / len(b), 4))
        counts.append(f"{d}/{len(b)}")
    n_dep = sum(r["road_departure"] for r in runs)
    n_short = sum(r["infeasible_cycles"] < 20 for r in runs)

    S = ana["summary"]
    rr = ana["runs"]

    def reason_share(ctrl: str) -> float:
        rs = S[ctrl]["infeasible_cycles_by_reason"]
        tot = sum(rs.values())
        return 100.0 * rs.get("stop_proof_failed", 0) / tot if tot else 0.0

    def med(xs):
        from statistics import median

        xs = [x for x in xs if x is not None]
        return median(xs) if xs else None

    dep = {c: [r for r in rr if r["controller"] == c and r["outcome"] == "departure"] for c in ("b1", "l1")}
    n_pairs = len({(r["scene_id"], r["seed"]) for r in rr})
    match = {c: (S[c]["locked_outcome_match"], S[c]["runs"]) for c in ("b1", "l1")}
    vs_cycles = {c: S[c]["stop_proof_outcomes_when_no_task_plan"].get("verified_stop", 0) for c in ("b1", "l1")}

    # Paired groups from the locked test: newly failing (B1 ok, L1 fail) / newly fixed (B1 fail, L1 ok).
    locked = {(r["scene_id"], r["controller"], r["seed"]): r for r in runs}
    bad = lambda r: r["contact"] or r["road_departure"]
    R = {(r["scene_id"], r["seed"], r["controller"]): r for r in rr}
    groups = {"fail": [], "fix": []}
    for (sid, sd, c) in R:
        if c != "b1" or (sid, sd, "l1") not in R:
            continue
        b, l = locked[(sid, "b1", sd)], locked[(sid, "l1", sd)]
        if not bad(b) and bad(l):
            groups["fail"].append((sid, sd))
        elif bad(b) and not bad(l):
            groups["fix"].append((sid, sd))

    def gmed(g, c, key):
        return med([R[(sid, sd, c)][key] for sid, sd in groups[g]])

    def gvs(g, c):
        return med([R[(sid, sd, c)]["status_counts"]["VERIFIED_STOP"] for sid, sd in groups[g]])

    G = {
        "n_fail": len(groups["fail"]), "n_fix": len(groups["fix"]),
        "yaw": {g: {c: gmed(g, c, "max_yaw_change_deg") for c in ("b1", "l1")} for g in groups},
        "v1s": {g: {c: gmed(g, c, "speed_1s_after_reveal_mps") for c in ("b1", "l1")} for g in groups},
        "vs": {g: {c: gvs(g, c) for c in ("b1", "l1")} for g in groups},
        "streak": {g: {c: gmed(g, c, "longest_streak") for c in ("b1", "l1")} for g in groups},
        "repro_fail_l1": sum(R[(sid, sd, "l1")]["outcome"] in ("contact", "departure") for sid, sd in groups["fail"]),
        "repro_fix_b1": sum(R[(sid, sd, "b1")]["outcome"] in ("contact", "departure") for sid, sd in groups["fix"]),
    }
    Y, VS, SK = G["yaw"], G["vs"], G["streak"]

    # Failure mechanism as a left-to-right chain (L1), plus the B1 contrast shown beside it.
    chain = [
        {"head": "더 크게 꺾는 회피",
         "body": f"최대 방향 변화 중앙값\nB1 {Y['fail']['b1']:.0f}° vs L1 {Y['fail']['l1']:.0f}°\n(감속은 비슷)",
         "fill": "grey"},
        {"head": "회피가 끊기면 정지 증명 실패",
         "body": f"꺾인 채로는 안전하게 설 제동 계획이 없음. INFEASIBLE의 {reason_share('l1'):.0f}%가 증명 실패 (시간 부족 아님)",
         "fill": "amber"},
        {"head": "조향 유지 제동 1초 이상",
         "body": f"harness 대체 동작이 꺾인 조향 그대로 제동 (최장 INFEASIBLE 중앙값 {SK['fail']['l1']:.0f}주기)",
         "fill": "amber"},
        {"head": "도로 이탈",
         "body": f"1초 미만이면 이탈 0/{n_short} run, 이탈 {n_dep}건은 모두 1초 이상 뒤",
         "fill": "red"},
    ]
    b1_contrast = (f"같은 순간 B1은 차로 안에서 검증된 정지(VERIFIED_STOP)로 빠진다: "
                   f"VERIFIED_STOP 주기 중앙값 B1 {VS['fail']['b1']:.0f} vs L1 {VS['fail']['l1']:.0f} (새 실패 {G['n_fail']}쌍)")

    clips = {
        "win1": {**clip_meta("win1_h1-023_s303_graph"), "scene_label": "test-h1-023 · H1 · seed 303 · 0.5배속",
                 "points": ["B1: 장애물이 보이자 검증된 계획을 잃고(빨강) 차로 밖으로",
                            "L1: 후보를 회피 쪽으로 옮겨 OK(초록) 유지, 옆으로 지나감",
                            "seed 3개 모두 같은 결과 (B1 이탈 3/3, L1 이탈 0/3)"]},
        "win2": {**clip_meta("win2_h1-014_s202_graph"), "headline": "B1은 이탈, L1은 장애물 앞에서 멈춘다",
                 "scene_label": "test-h1-014 · H1 · seed 202 · 0.5배속",
                 "points": ["B1: 정지(노랑) 뒤 INFEASIBLE(빨강)이 이어지며 이탈",
                            "L1: OK를 유지하며 감속, 장애물 앞에서 안전하게 정지",
                            f"seed 3개: B1 이탈 3/3, L1 이탈 0/3 · H1 전체 이탈 {h1['b1']['departure']} → {h1['l1']['departure']} run"]},
        "fail1": {**clip_meta("fail1_h2b-026_s303_graph"), "scene_label": "test-h2b-026 · H2b 진출 램프 · seed 303 · 0.5배속",
                  "points": ["B1: 곧바로 검증된 정지(노랑)로 바꿔 멈춤",
                             "L1: OK 유지 → 검증된 정지 없이 INFEASIBLE(빨강) 22주기",
                             "harness가 꺾인 조향 그대로 제동 → 휘어져 이탈",
                             "L1이 새로 실패한 22 run 중 17 run이 이 패턴"]},
    }

    footnote = (f"재실행 분석: 잠긴 결과가 B1과 L1에서 갈린 {n_pairs}개 장면·seed를 매 주기 기록과 함께 다시 실행. "
                f"PhysX 잡음으로 잠긴 결과 재현률 B1 {match['b1'][0]}/{match['b1'][1]}, L1 {match['l1'][0]}/{match['l1'][1]}. "
                "판정은 잠긴 기록만 사용.")

    notes = [
        # 1 title
        "안녕하세요, Team MPPIlot입니다. 저희 질문은 고속도로에서 멈춘 차가 갑자기 보일 때, 기존 방법인 B1 대신 저희가 만든 "
        "L1을 써도 되느냐였습니다. 결과를 보기 전에 정한 기준으로 판정한 답은 '아니오, B1 유지'입니다. 어디서 잘 됐고, "
        "왜 기준을 통과하지 못했는지 보여드리겠습니다.",
        # 2 problem framing
        "저희가 타겟으로 하는 장면은 고속도로에서 낙석이나 차량 사고 등으로 갑자기 멈춘 장애물이 보이는 상황입니다. "
        "고속도로에서는 예를 들어 시속 90킬로미터로 가고 있는 차량의 경우 제어 1틱당 움직이는 거리가 1.25미터로 크기 때문에, "
        "장애물을 감지하자마자 바로 경로를 수정해야 합니다. 하지만 기존 pure MPPI에는 '직전 계획이 무효가 됐다'를 "
        "알아채는 기능이 없습니다.",
        # 3 why MPPI struggles
        "MPPI가 작동하는 방법은 직전 계획 주변에서 후보를 뽑고, 각각을 2.5초 앞까지 굴려 점수를 매긴 후 가중평균하여 "
        "경로를 도출하는 것입니다. 일반적인 상황에서는 장애물을 피하는 경로 쪽으로 천천히 평균이 이동합니다. 하지만 갑자기 "
        "장애물이 생긴 경우 중앙 쪽 후보가 한 번에 전멸하고, 왼쪽과 오른쪽에 조금씩 남은 후보를 평균하면 다시 중앙, 즉 "
        "장애물로 돌진하는 해가 나오게 됩니다.",
        # 4 control loop
        "이 문제를 해결하기 위해 기존 pure MPPI인 B0와 선행연구에서 제시된 B1을 비교 대상으로 두고, 저희는 L1과 L2를 "
        "제안하였습니다. B1은 직전 계획만 proposal하는 것이 아니라 직진, 제동, 왼쪽, 오른쪽에 일정한 비율을 주고 각각의 "
        "주변에서 경로를 탐색하는 방법입니다. L1은 매 주기 직전 계획을 새 관측으로 다시 채점해서, 비용이 2배 넘게 뛰거나, "
        "충돌·이탈 경로가 되거나, 살아남은 후보가 10퍼센트 미만이 되면 장애물 감지, 즉 직전 계획이 무효가 됐다고 판단합니다. "
        "그러면 proposal을 리셋한 후 3주기 동안 두 배 넓게 재탐색하고, 잘 되는 기동에 비율을 높여 샘플링합니다. 단, 기동마다 "
        "최소 8개는 남깁니다. L2는 B1을 바탕으로, proposal 자체를 offline에서 학습시킨 MLP 신경망으로 개선하는 방법입니다. "
        "신경망이 기동별 후보 중심을 예측하고, Town12에서만 학습했습니다.",
        # 5 protocol
        "이를 검증하기 위한 설계로, 본선, 합류, 진출 세 상황을 다룬 CARLA의 Town12를 training set으로, Town13을 test set으로 "
        "사용하였습니다. 본선은 가장 기본이 되는 상황이고, 합류와 진출은 도로가 휘고 다른 차가 차로를 바꿔 들어와서 피할 공간도 "
        "좁고 예측도 어려운 상황이라 함께 골랐습니다. 통과 조건은 충돌이 유의수준 5퍼센트에서 통계적으로 유의미하게 감소하고, 도로 이탈이 없으며, 완주가 "
        "B1보다 낮지 않고, 계산 시간의 p99가 50밀리초, 즉 1틱 이하로 잡았습니다.",
        # 6 real data
        "또한 가정 한 가지를 사용하였는데, 주변 차량이 지금 속도와 방향 그대로 간다고, 즉 등속으로 가정한 것입니다. 이를 "
        "검증하기 위해 독일 아헨공대 ika 연구소에서 제공하는 exiD, highD 데이터를 이용하여 1초 뒤 예측 오차를 계산해 보았습니다. "
        "이때 H1은 가정을 만족하고 H2는 만족하지 않아, H2의 경우 측정 오차만큼 다른 차량에 충돌 margin을 주는 방식으로 "
        "수정하였습니다.",
        # 7 win 1
        "L1이 잘 작동하는 경우입니다. 영상 아래 그래프는 매 주기 살아남은 후보 수이고, L1 쪽 맨 아래 띠는 기동별로 나눠 준 "
        "후보 비율입니다. 장애물이 보이자 B1은 살아남은 후보가 거의 0으로 떨어지고, 빨강, 즉 INFEASIBLE로 빠지면서 결국 "
        "차로를 벗어납니다. L1은 바로 그 주기에 계획이 무효가 된 걸 알아채고 후보를 제동과 왼쪽 기동으로 몰아줍니다. 그래서 "
        "살아남은 후보가 계속 유지되고, 초록, 즉 OK를 지키며 장애물을 피해서 지나갑니다. seed 세 개 모두 같은 결과였습니다.",
        # 8 win 2
        "두 번째 장면입니다. 여기서도 B1은 세 seed 모두 차로를 벗어났고, L1은 감속해서 장애물 앞에서 안전하게 멈췄습니다. "
        f"이렇게 H1 전체에서 도로 이탈은 {h1['b1']['departure']}번에서 {h1['l1']['departure']}번으로 41퍼센트 줄었습니다.",
        # 9 quantitative
        f"하지만 기준은 통과하지 못했습니다. 충돌은 H1에서 결과가 갈린 장면이 {st['wins'] + st['losses']}개뿐이고, "
        f"L1이 {st['wins']}번, B1이 {st['losses']}번 이겨서 줄었다고 말할 수 없습니다. 도로 이탈은 줄었지만 0은 아니고, "
        f"완주는 {h1['b1']['completed']}번에서 {h1['l1']['completed']}번으로 오히려 줄었습니다. L1이 장애물 앞에서 더 자주 "
        f"멈추기 때문입니다. 계산 시간도 p99가 {h1['l1']['p99']:.0f}밀리초로 50밀리초를 넘었습니다. 학습형 L2도 B1을 "
        "이기지 못해서, 결론은 B1 유지입니다.",
        # 10 failure video
        "반대로 L1이 실패한 경우입니다. 진출 램프에서 B1은 장애물이 보이자 곧바로 노랑, 즉 검증된 정지로 바꿔서 멈춥니다. "
        "L1은 초록을 유지하며 크게 피하다가, 검증된 정지 없이 빨강으로 떨어지고, 꺾인 조향 그대로 제동되면서 휘어져 나갑니다. "
        "L1이 새로 실패한 22번 중 17번이 이 패턴이었습니다.",
        # 11 failure analysis
        f"그래서 1,080번 주행 전체를 INFEASIBLE이 이어진 길이로 나눠 보았습니다. 1초 미만이면 이탈이 한 번도 없었고, 이탈 "
        f"{n_dep}건은 모두 1초 넘게 INFEASIBLE이 이어진 뒤였습니다. 즉 이탈은 계획 자체가 아니라, 계획이 실패했을 때 조향을 "
        f"그대로 두고 제동하는 대체 동작에서 나옵니다. L1은 회피를 크게 해서 방향 변화가 약 {Y['fail']['l1']:.0f}도로 B1의 두 배 "
        "가까이 되는데, 그 회피가 끊기면 꺾인 채로 이 대체 동작에 들어갑니다. 같은 큰 회피가 L1의 성공과 실패를 함께 만드는 것입니다.",
        # 12 hypothesis 1
        "그럼 왜 안 됐는지 가설 두 개를 세워 확인했습니다. 첫 번째 가설은 한쪽 기동의 후보가 전부 죽으면 그 기동이 다시 "
        "나오지 않아 크게 꺾인다는 것입니다. 죽은 기동을 되살리고 쏠림을 제한하는 장치를 넣었더니 장치는 매번 작동했지만, "
        "실패 수는 그대로였습니다. 그래서 기각했습니다.",
        # 13 hypothesis 2
        "두 번째 가설은 차량 모델이 실제와 다르다는 것입니다. CARLA에서 직접 재 보니 실제 차의 접지력이 모델보다 높았고, "
        "모델을 보정하자 아까 그 실패 장면이 오른쪽처럼 멈췄습니다. 다만 세 번 중 두 번만 그랬고, Town12 80개 장면 전체에서는 "
        "이탈 수가 잡음 범위 안에서만 움직였습니다. 그래서 두 가설 모두 기각했습니다.",
        # 14 conclusion
        "정리하겠습니다. 저희가 주장하는 것은 L1이 H1에서 도로 이탈을 줄였고, 이탈의 원인이 대체 동작에 있다는 것까지입니다. "
        "충돌 개선과 실제 교통으로의 일반화는 주장하지 않습니다. 다음 단계는 대체 동작을 차로를 따라가는 제동으로 바꾸고, "
        "L1이 회피하는 동안에도 설 수 있는 속도 여유를 남기며, 계산을 50밀리초 안으로 줄이는 것입니다. 감사합니다.",
    ]

    conclusion = {
        "claim": ["H1에서 L1이 도로 이탈을 줄였다 (29 → 17 run)",
                  "이탈은 1초 이상의 INFEASIBLE 대체 제동 뒤에만 발생 (1,080 run)",
                  "모든 판정은 사전 고정 기준·잠긴 기록 기준"],
        "noclaim": ["충돌 개선 (3승 2패, p = 0.50)",
                    "완주·지연 개선 (완주 44 → 15, p99 69 ms)",
                    "반응하는 실제 교통으로의 일반화"],
        "next": ["대체 동작: 조향 유지 → 차로 추종 제동",
                 "L1: 회피 중에도 정지 증명 가능한 속도 여유 유지",
                 "지연 p99 ≤ 50 ms (L1 기본 비용 +6 ms)"],
    }

    sg = ROOT / "outputs" / "l1_safeguards"
    h1f = {t: trace_fails(sg / t / "test" / "traces") for t in ("base", "recover", "recover_margin")}
    hyp1 = {"labels": ["원래 L1", "+ 회복", "+ 회복·마진"], "fails": [h1f[t][0] for t in ("base", "recover", "recover_margin")],
            "title": f"L1이 새로 실패한 {h1f['base'][1]} run 재실행: 실패 수", "ymax": h1f["base"][1],
            "caption": f"원래 L1도 재실행하면 {h1f['base'][1]} 중 {h1f['base'][0]}만 실패 (시뮬레이터 잡음)\n→ 1 run 차이는 잡음 범위"}
    g6 = ROOT / "outputs" / "stage6_grip"
    dep6 = {(t, c): trace_departures(g6 / t / "traces", c) for t in ("mu095", "mu170") for c in ("b1", "l1")}
    grip = json.loads((ROOT / "experiments" / "stage6_grip" / "results" / "Town12_large" / "grip_fit.json").read_text())["fits"]
    hyp2 = {"measure": "CARLA 실제 접지력 ≈ 모델의 1.8배 (마찰 1.7 vs 0.95)",
            "scene": "보정하면 이 장면은 멈춘다 — 단 3번 중 2번 (원래는 3번 모두 이탈)",
            "dev": f"Town12 80장면 이탈: B1 {dep6[('mu095','b1')]} → {dep6[('mu170','b1')]}, "
                   f"L1 {dep6[('mu095','l1')]} → {dep6[('mu170','l1')]} — 잡음 범위"}
    clips["hyp2"] = {**clip_meta("hyp2_h2b-026_s303_compare"),
                     "scene_label": "test-h2b-026 · seed 303 · 왼쪽 원래 L1 | 오른쪽 모델 보정 L1 · 재실행 · 0.5배속"}

    hyp = json.loads((ROOT / "experiments" / "realdata" / "results" / "hyp_a.json").read_text())
    realdata = {f: {"p95": round(hyp[f]["euclid_1s"]["p95"], 2), "n_rec": hyp[f]["n_recordings"],
                    "holds": hyp[f]["decision"]["hypothesis_A_holds"]} for f in ("H1", "H2a", "H2b")}
    realdata["threshold"] = hyp["H1"]["decision"]["threshold_m"]

    data = {
        "h1": h1, "gates": gates, "h1_sign": {"wins": st["wins"], "losses": st["losses"], "differing": st["wins"] + st["losses"], "p": st["p_value_one_sided"]}, "realdata": realdata, "hyp1": hyp1, "hyp2": hyp2,
        "bins": {"labels": labels, "rate": rate, "counts": counts,
                 "caption": f"막대 위 비율의 분모: {', '.join(f'{l}주기 {c}' for l, c in zip(labels, counts))}. "
                            f"이탈 {n_dep}건 전부 INFEASIBLE ≥ 20주기 (≥ 1 s)."},
        "chain": chain, "b1_contrast": b1_contrast, "clips": clips, "analysis_footnote": footnote, "notes": notes, "conclusion": conclusion,
        "debug": {"groups": G, "vs_cycles": vs_cycles, "match": match},
    }
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    write_script(notes, clips)

    # English deck (build_deck_en.js): same numbers, English strings and *_en clips.
    clips_en = {k: {**clip_meta(v["file"][:-4] + "_en"), "scene_label": v["scene_label"]} for k, v in clips.items()
                if k in ("win1", "win2", "fail1", "hyp2")}
    clips_en["win1"]["scene_label"] = "test-h1-023 · H1 · seed 303 · 0.5× speed"
    clips_en["win2"]["scene_label"] = "test-h1-014 · H1 · seed 202 · 0.5× speed"
    clips_en["fail1"]["scene_label"] = "test-h2b-026 · H2b exit ramp · seed 303 · 0.5× speed"
    clips_en["hyp2"]["scene_label"] = ("test-h2b-026 s303 · left original, right calibrated · re-run · 0.5×")
    n_h1f = h1f["base"][1]
    hyp1_en = {**hyp1, "labels": ["original L1", "+ recovery", "+ recovery, margin"],
               "title": f"Re-running the {n_h1f} runs L1 newly failed: failures",
               "caption": f"Re-running original L1 alone fails only {h1f['base'][0]} of {n_h1f} (simulator noise)\n"
                          "→ a 1-run difference is noise"}
    hyp2_en = {"measure": "CARLA grip ≈ 1.8× the model's (friction 1.7 vs 0.95)",
               "scene": "Calibrated, this scene stops, but only 2 of 3 times (original: 3/3 departed)",
               "dev": f"Town12 80-scene departures: B1 {dep6[('mu095','b1')]} → {dep6[('mu170','b1')]}, "
                      f"L1 {dep6[('mu095','l1')]} → {dep6[('mu170','l1')]}: within noise"}
    notes_en = english_notes(h1, st, n_dep, Y)
    data_en = {**data, "clips": clips_en, "hyp1": hyp1_en, "hyp2": hyp2_en, "notes": notes_en}
    OUT.with_name("deck_data_en.json").write_text(json.dumps(data_en, ensure_ascii=False, indent=1))
    write_script_en(notes_en, clips_en)

    # Numbers for the LaTeX final report (design_doc/final_report/numbers.tex).
    def reason_counts(ctrl: str) -> dict:
        rs = S[ctrl]["infeasible_cycles_by_reason"]
        return {"failed": rs.get("stop_proof_failed", 0), "deadline": rs.get("deadline", 0),
                "notatt": sum(v for k, v in rs.items() if k.startswith("stop_proof_not_attempted")),
                "total": sum(rs.values())}
    rc = {c: reason_counts(c) for c in ("b1", "l1")}
    dep_n = {c: len(dep[c]) for c in ("b1", "l1")}
    gap = {c: med([r["streak_start_hazard_gap_m"] for r in dep[c]]) for c in ("b1", "l1")}
    need = {c: med([r["streak_start_stopping_distance_m"] for r in dep[c]]) for c in ("b1", "l1")}
    ok_modes = {c: S[c]["ok_cycle_selected_modes"] for c in ("b1", "l1")}
    h1011 = [r for r in rr if r["scene_id"] == "test-h1-011" and r["controller"] == "l1"]
    macros = {
        "NDep": n_dep, "NShort": n_short, "NPairs": n_pairs,
        "MatchBone": match["b1"][0], "RunsBone": match["b1"][1], "MatchLone": match["l1"][0], "RunsLone": match["l1"][1],
        "VSBone": vs_cycles["b1"], "VSLone": vs_cycles["l1"],
        "DepBone": dep_n["b1"], "DepLone": dep_n["l1"],
        "NFail": G["n_fail"], "NFix": G["n_fix"],
        "YawFailB": f"{Y['fail']['b1']:.0f}", "YawFailL": f"{Y['fail']['l1']:.0f}",
        "YawFixB": f"{Y['fix']['b1']:.0f}", "YawFixL": f"{Y['fix']['l1']:.0f}",
        "VFailB": f"{G['v1s']['fail']['b1']:.1f}", "VFailL": f"{G['v1s']['fail']['l1']:.1f}",
        "VFixB": f"{G['v1s']['fix']['b1']:.1f}", "VFixL": f"{G['v1s']['fix']['l1']:.1f}",
        "VSFailB": f"{VS['fail']['b1']:.0f}", "VSFailL": f"{VS['fail']['l1']:.0f}",
        "SkFailB": f"{SK['fail']['b1']:.0f}", "SkFailL": f"{SK['fail']['l1']:.0f}",
        "ReproFailL": G["repro_fail_l1"], "ReproFixB": G["repro_fix_b1"],
        "GapBone": f"{gap['b1']:.1f}" if gap["b1"] else "--", "GapLone": f"{gap['l1']:.1f}" if gap["l1"] else "--",
        "NeedBone": f"{need['b1']:.1f}" if need["b1"] else "--", "NeedLone": f"{need['l1']:.1f}" if need["l1"] else "--",
        "FailShareBone": f"{100 * rc['b1']['failed'] / max(1, rc['b1']['total']):.0f}",
        "FailShareLone": f"{100 * rc['l1']['failed'] / max(1, rc['l1']['total']):.0f}",
        "InfBone": rc["b1"]["total"], "InfLone": rc["l1"]["total"],
        "DeadBone": rc["b1"]["deadline"], "DeadLone": rc["l1"]["deadline"],
        "NotAttBone": rc["b1"]["notatt"], "NotAttLone": rc["l1"]["notatt"],
        "BrakeOkBone": ok_modes["b1"].get("brake", 0), "BrakeOkLone": ok_modes["l1"].get("brake", 0),
        "OkCycBone": sum(ok_modes["b1"].values()), "OkCycLone": sum(ok_modes["l1"].values()),
        "HElevenContact": sum(r["outcome"] == "contact" for r in h1011), "HElevenRuns": len(h1011),
        # Follow-up experiments (after the locked test; mechanism checks, not gate evidence)
        "HypOneN": h1f["base"][1], "HypOneBase": h1f["base"][0], "HypOneRec": h1f["recover"][0],
        "HypOneRecM": h1f["recover_margin"][0],
        "GripRmsCfg": f"{grip['planner/braking']['rms_heading_err_1s_deg']['0.95']:.2f}",
        "GripRmsFit": f"{grip['planner/braking']['rms_heading_err_1s_deg']['1.7']:.2f}",
        "GripDevBzero": dep6[("mu095", "b1")], "GripDevBfit": dep6[("mu170", "b1")],
        "GripDevLzero": dep6[("mu095", "l1")], "GripDevLfit": dep6[("mu170", "l1")],
    }
    tex = ["% Generated by presentation/final/build/make_deck_data.py -- do not edit by hand."]
    tex += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    rep = ROOT / "design_doc" / "final_report" / "numbers.tex"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text("\n".join(tex) + "\n")
    data["debug"]["report_macros"] = macros
    print(json.dumps(data["debug"], indent=1))
    print(f"wrote {OUT}")
    return 0


TITLES_EN = ["Title", "The problem (picture)", "Why MPPI struggles", "Control loop: B0, B1, L1, L2", "Validation design",
             "Real-data check (highD, exiD)", "Success 1 (video)", "Success 2 (video)", "Quantitative results",
             "Failure case (video)", "Failure cause", "Why it failed 1: hypothesis 1", "Why it failed 2: hypothesis 2 (video)",
             "Conclusion"]
WORDS_PER_MIN = 140


def english_notes(h1: dict, st: dict, n_dep: int, Y: dict) -> list[str]:
    return [
        "Hello, we are Team MPPIlot. Our question was: when a stopped car suddenly becomes visible on a highway, can our "
        "method L1 replace the existing method B1? Judged by criteria we fixed before seeing any result, the answer is "
        "no, keep B1. We will show where L1 worked and why it still did not pass.",
        "Our target is a stopped obstacle, for example after a rockfall or a crash, that suddenly appears on the highway. "
        "At 90 km/h the car moves 1.25 metres per 50 ms control tick, so the plan has to change the moment the obstacle "
        "is seen. Plain MPPI has no way to notice that its previous plan has just become invalid.",
        "MPPI samples candidates around its previous plan, rolls each one 2.5 seconds ahead, scores it, and takes the "
        "weighted average. Normally the average slides smoothly towards an avoiding path. But when an obstacle appears "
        "all at once, the centre samples die together, and averaging the few survivors on the left and right gives the "
        "centre again, straight into the obstacle.",
        "We compare pure MPPI, B0, and the prior work B1, with our two proposals L1 and L2. B1 does not only sample "
        "around the previous plan; it gives fixed shares to keep, brake, left and right and searches around each. "
        "L1 re-scores the previous plan with the new observation every cycle. If its cost more than doubles, it becomes "
        "a colliding or departing path, or fewer than 10 percent of samples survive, L1 decides an obstacle was detected. "
        "It then resets the proposal, searches twice as wide for 3 cycles, and gives more samples to the maneuvers that "
        "work, keeping at least 8 for each. L2 keeps B1 but lets an MLP trained offline on Town12 predict the maneuver centres.",
        "To validate this we used three situations, mainline, merge and exit, with CARLA Town12 for development and "
        "Town13, a map never seen during tuning, for the test. The mainline is the basic case; merge and exit have "
        "curved roads and cars cutting in, so there is less room to escape and prediction is harder. To pass, contacts "
        "must drop significantly at the 5 percent level, there must be no road departure, completion must be at least "
        "B1's, and the p99 computation time must be at most 50 ms, one tick.",
        "We also assumed that other cars keep their current speed and heading, a constant-velocity prediction. We "
        "checked this on the highD and exiD datasets from ika at RWTH Aachen by measuring the 1-second prediction error. "
        "It held on the mainline but not on merges and exits, so there we enlarged the other cars by the measured error.",
        "This is a case where L1 works. The graph under the video is the number of valid samples per cycle, and the bar "
        "at the bottom of the L1 side is the share given to each maneuver. When the obstacle appears, B1's valid samples "
        "drop to almost zero, it turns red, INFEASIBLE, and it leaves the lane. L1 notices in that very cycle that its "
        "plan is invalid and moves its samples to brake and left. Valid samples stay up, it stays green, OK, and it "
        "passes the obstacle. All three seeds gave the same result.",
        "In the second scene B1 again left the road in all three seeds, while L1 slowed down and stopped safely in "
        f"front of the obstacle. Over all of H1, road departures fell from {h1['b1']['departure']} to "
        f"{h1['l1']['departure']} runs, 41 percent fewer.",
        f"But it did not pass the criteria. For contacts, only {st['wins'] + st['losses']} H1 scenes had different "
        f"outcomes: L1 won {st['wins']} and B1 won {st['losses']}, so we cannot say contacts dropped. Departures fell but "
        f"not to zero, and completions fell from {h1['b1']['completed']} to {h1['l1']['completed']} because L1 stops in "
        f"front of the obstacle more often. The p99 computation time was {h1['l1']['p99']:.0f} ms, over 50. The learned "
        "L2 did not beat B1 either, so the decision is to keep B1.",
        "Here is a case where L1 fails. On an exit ramp, B1 switches straight to yellow, a verified stop, and stops. "
        "L1 stays green and swerves widely, then drops to red without a verified stop, brakes with the steering still "
        "turned, and curves off the road. 17 of the 22 runs L1 newly failed follow this pattern.",
        f"So we split all 1,080 runs by how long INFEASIBLE lasted. Below one second there was not a single departure; "
        f"all {n_dep} departures came after more than one second of INFEASIBLE. Departures come not from the plan itself "
        "but from the fallback that brakes while holding the steering when planning fails. L1 swerves harder, about "
        f"{Y['fail']['l1']:.0f} degrees of heading change, nearly twice B1, and if that swerve is cut short it enters "
        "the fallback while turned. The same large swerve makes both L1's successes and its failures.",
        "We then tested two hypotheses for why. The first: when all samples of one maneuver die, that maneuver never "
        "comes back, which leads to hard steering. We added a mechanism that revives dead maneuvers and limits the "
        "imbalance. It fired every time, but the number of failures stayed the same. Rejected.",
        "The second: the vehicle model differs from the real car. Measuring in CARLA, the real car had more grip than "
        "the model, and with a calibrated model the failure scene stopped, as on the right. But only two times out of "
        "three, and over 80 Town12 scenes departures moved only within noise. Both hypotheses are rejected.",
        "To sum up: we claim that L1 reduced road departures on H1 and that departures come from the fallback. We do "
        "not claim fewer contacts or generalisation to real traffic. Next we would change the fallback to brake while "
        "following the lane, keep a speed margin so L1 can still prove a stop while swerving, and bring computation "
        "under 50 ms. Thank you.",
    ]


def write_script_en(notes: list[str], clips: dict) -> None:
    path = Path(__file__).resolve().parents[1] / "script_en.md"
    fmt = lambda s: f"{int(s // 60)}:{int(round(s % 60)):02d}"
    secs = [len(n.split()) / WORDS_PER_MIN * 60.0 for n in notes]
    total = sum(secs)
    lines = ["# Final presentation script (EN)", "",
             f"Target: 10-minute hard limit, finish within 9. Estimated total **{fmt(total)}** at {WORDS_PER_MIN} words "
             "per minute; slide changes, video clicks and pauses usually add 30-40 %. Same content as the speaker notes "
             "of `MPPIlot_final_en.pptx`; generated by `presentation/final/build/make_deck_data.py`.", "",
             "| # | Slide | Time | Cumulative | Words |", "|---|---|---|---|---|"]
    cum = 0.0
    for i, (t, n, s) in enumerate(zip(TITLES_EN, notes, secs), start=1):
        cum += s
        lines.append(f"| {i} | {t} | {fmt(s)} | {fmt(cum)} | {len(n.split())} |")
    lines.append("")
    cum = 0.0
    for i, (t, n, s) in enumerate(zip(TITLES_EN, notes, secs), start=1):
        cum += s
        lines += [f"## {i}. {t} ({fmt(s)}, → {fmt(cum)})", n, ""]
    path.write_text("\n".join(lines))


TITLES = ["제목", "문제의식: 장애물 감지 (그림)", "문제: MPPI가 흔들리는 이유", "제어 루프: B0·B1·L1·L2 (도식)", "검증 설계", "실데이터 확인 (highD·exiD)", "잘 된 경우 ① (영상)", "잘 된 경우 ② (영상)",
          "정량 결과", "실패 사례 (영상)", "실패 원인 (도식)", "안 된 이유 ① 가설 1", "안 된 이유 ② 가설 2 (영상)", "결론"]
SYLL_PER_MIN = 300  # same speaking-rate basis as presentation/v1/script_ko.md


def spoken_syllables(text: str) -> int:
    """Rough spoken-syllable count: Hangul syllables + Latin/number tokens read aloud."""
    import re

    n = sum(1 for ch in text if "가" <= ch <= "힣")
    for tok in re.findall(r"[A-Za-z_]+|\d+(?:[.,]\d+)?", text):
        if tok.isdigit() or tok.replace(".", "").replace(",", "").isdigit():
            n += 2 * len(tok.replace(",", "").replace(".", ""))
        elif tok.isupper() and len(tok) <= 5:
            n += 2 * len(tok)          # spelled acronyms: MPPI, ESS, OK ...
        else:
            n += max(1, round(len(tok) / 2))
    return n


def write_script(notes: list[str], clips: dict) -> None:
    path = Path(__file__).resolve().parents[1] / "script_ko.md"
    rows, total = [], 0.0
    for i, (title, note) in enumerate(zip(TITLES, notes), start=1):
        sec = spoken_syllables(note) / SYLL_PER_MIN * 60.0
        total += sec
        rows.append((i, title, sec, total, spoken_syllables(note)))
    fmt = lambda s: f"{int(s // 60)}:{int(round(s % 60)):02d}"
    lines = [
        "# 최종 발표 대본 (KO)",
        "",
        f"목표: 10분 제한, 9분 안에 끝내기. 추정 합계 **{fmt(total)}** (분당 약 {SYLL_PER_MIN}음절 기준, "
        "영문 약어는 읽는 소리로 대략 계산). 영상 세 개는 말하는 동안 재생되므로 별도 시간을 더하지 않았다. 슬라이드 전환·영상 클릭·쉼으로 실제 발표는 보통 30–40% 길어져 "
        f"약 {fmt(total * 1.3)}–{fmt(total * 1.4)}를 예상한다. 리허설에서 9분을 넘으면 4번 L1 설명과 7번 영상 설명을 한 문장씩 줄인다. "
        f"영상 길이: ①{clips['win1']['duration_s']}s ②{clips['win2']['duration_s']}s 실패 {clips['fail1']['duration_s']}s (0.5배속).",
        "",
        "`MPPIlot_final_ko.pptx`의 발표자 노트와 같은 내용이다. 이 파일은 "
        "`presentation/final/build/make_deck_data.py`가 생성한다.",
        "",
        "| # | 슬라이드 | 시간 | 누적 | 음절 |",
        "|---|---|---|---|---|",
    ]
    lines += [f"| {i} | {t} | {fmt(s)} | {fmt(c)} | {n} |" for i, t, s, c, n in rows]
    lines += ["", "영상 슬라이드에서는 슬라이드가 열리자마자 영상을 재생(클릭)하고 말을 시작한다.", ""]
    for (i, t, s, c, _), note in zip(rows, notes):
        lines += [f"## {i}. {t} — {fmt(s)} (→ {fmt(c)})", note, ""]
    lines += [
        "## 질문 대비 (대본에서 뺀 내용)",
        "- **재실행 영상이 잠긴 결과와 같은가?** 영상은 같은 장면·seed를 다시 돌린 것이다. CARLA PhysX 잡음 때문에 "
        "모든 재실행이 같지는 않아, 영상에는 B1과 L1 모두 잠긴 기록과 결과가 같은 쌍만 썼다. 판정은 잠긴 기록만 쓴다.",
        "- **h1-033에서 L1이 이긴 것 아닌가?** 충돌 run은 3 → 1로 줄었지만 나머지 두 seed는 도로 이탈이었다. 충돌 gate는 "
        "충돌만 세므로 승으로 집계됐으나, 영상 예시로는 쓰지 않았다.",
        "- **지연 실패 원인?** H1 마감 초과의 79%(114/144)가 한 장면(test-h1-011)에서 나왔다. 이 장면을 빼면 p99 44.3 ms, "
        "초과율 0.37%로 기준 안이다. 재실행 3 seed에서는 이 장면의 충돌이 재현되지 않아 부하에 민감한 현상으로 본다. "
        "L1의 기본 주기 비용(p50)이 B1보다 6.2 ms 크다.",
        "- **도로 이탈 0 기준은 너무 엄격하지 않나?** B1도 H1에서 29 run 이탈했다. 이탈이 대체 동작에서 나오므로, 설계 "
        "문서의 기준 자체보다 harness 대체 동작 명세가 먼저 고쳐져야 한다(최종 보고서의 Spec defect 항목).",
        "- **L2는?** Town12에서만 학습한 L2도 Town13에서 2승 2패(p = 1.00), H1 이탈 35, p99 59.8 ms로 B1을 이기지 못했다.",
        "",
    ]
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    raise SystemExit(main())
