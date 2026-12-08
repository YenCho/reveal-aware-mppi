# highD / exiD results

Protocol: [`PROTOCOL.md`](PROTOCOL.md). Raw numbers: [`results/hyp_a.json`](results/hyp_a.json),
[`results/traffic_ranges.json`](results/traffic_ranges.json). H1 (`highD`) first computed
2026-11-17; full H1 / H2a / H2b (`exiD` v2.1, 93 recordings across 7 locations) completed
2026-11-29.

## Hypothesis A: CV prediction error at 1 s

| Family | Data | Tracks | Origins | p50 | **p95** (95% CI, by recording) | p99 | A holds (p95 <= 0.5 m) |
|---|---|---:|---:|---:|---|---:|---|
| H1 | highD, 60 rec. | 110,243 | 1,367,238 | 0.108 m | **0.360 m** (0.340–0.381) | 0.595 m | **yes** |
| H2a | exiD, 93 rec. | 9,625 | 159,663 | 0.337 m | **1.091 m** (1.028–1.130) | 1.355 m | **no** |
| H2b | exiD, 93 rec. | 6,123 | 95,314 | 0.217 m | **0.733 m** (0.656–0.811) | 1.097 m | **no** |

### Descriptive breakdowns (1 s p95, do not decide)

- **H1** (`highD`): longitudinal 0.350 m, lateral 0.100 m; cars 0.382 m, trucks 0.230 m;
  lane-keeping 0.350 m, lane-changing 0.420 m. Sensitivities: velocity from past positions
  only 0.492 m; track ends (1 s) trimmed 0.352 m (change log 1: track ends carry a position
  artefact that bends the curve below 0.6 s).
- **H2a** (`exiD`, merge): longitudinal 0.638 m, lateral 1.016 m (curved on-ramps plus merge
  manoeuvre); cars 1.114 m, vans 0.969 m, trucks 0.697 m; lane-keeping 0.745 m, lane-changing
  1.094 m. Sensitivities: backward velocity 1.333 m; track ends trimmed 1.088 m; strict
  `onramp=yes` (excluding `interchange=yes`) 1.091 m (9,580 tracks).
- **H2b** (`exiD`, exit): longitudinal 0.633 m, lateral 0.432 m (deceleration plus off-ramp
  curvature); cars 0.749 m, vans 0.732 m, trucks 0.575 m; lane-keeping 0.669 m, lane-changing
  0.739 m. Sensitivities: backward velocity 0.926 m; track ends trimmed 0.668 m; strict
  `offramp=yes` (excluding `interchange=yes`) 0.745 m (5,780 tracks).

### Consequence for M0 / Stage 2

By the pre-registered design-doc rule (*"if the 95th-percentile error at 1 s exceeds 0.5 m in
any family, the checked footprint is enlarged by the measured error per step"*), **Hypothesis A
holds in H1 (0.360 m <= 0.5 m) and fails in H2a (1.091 m) and H2b (0.733 m)**. The interpolated
50 ms per-step p95 curves (`p95_euclid_per_planner_step` in [`results/hyp_a.json`](results/hyp_a.json))
give the measured per-step enlargement schedule up to 2.5 s (also confirming on CARLA dev
scenes at M0).

**Beyond the 1 s threshold in H1.** With track ends trimmed, H1 p95 error reaches 0.50 m at
1.2 s, 1.34 m at 2.0 s, and 1.91 m at 2.4 s (longitudinal dominates; lateral p95 ~0.56 m at
2.5 s). Whether H1 checks over the far part of the horizon also use a margin remains a team
decision at M0.

![p95 curve](results/hyp_a_p95_curve.png)

## Adjacent-traffic ranges (proposed = p5–p95)

| Family | Lane-flow band | Samples (with leader) | Speed (p5–p95) | Distance headway (p5–p95) | Time headway (p5–p95) |
|---|---|---:|---|---|---|
| H1 | 20–30 m/s | 807,830 (651,418) | 21.6–32.0 m/s | 15.3–160.6 m | 0.60–6.19 s |
| H2a | 10–25 m/s | 256,164 (193,669) | 14.3–26.0 m/s | 10.9–164.4 m | 0.57–7.81 s |
| H2b | 10–25 m/s | 203,558 (133,032) | 15.2–25.8 m/s | 11.3–164.7 m | 0.58–7.56 s |
