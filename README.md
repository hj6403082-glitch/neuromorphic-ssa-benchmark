# Neuromorphic SSA Benchmark: Spiking Conv-LIF & Hybrid RSO Tracking

## Findings and Limitations

* **Synthetic benchmark (`v2` & `v3`):** On `v2` (`test60`), **SNN v2 + Sliding `1.0 s` Track-Before-Detect (TBD)** outperforms `SNN v2 + KF` (`76.7 [72.8, 80.7]` vs. `63.5 [57.5, 68.9]`) and all frame proxies with non-overlapping 95% CIs. On realistic-statistics `v3` (`v3_test60`), `SNN v2 + TBD` (`57.4 [51.9, 62.9]`) beats the `v3`-retuned `30/60/200 fps` proxies (`38.9–41.4`) with non-overlapping 95% CIs without retraining on `v3`, while its 95% CI overlaps with `v3`-retuned `SNN v2 + KF` (`52.7 [48.4, 57.4]`).
* **Real-sky ATIS transfer (blind test, 5 recordings, 17 targets):** The main real-sky gain comes from **TBD clutter suppression**, not the SNN alone—`Raw Events + TBD` already reaches `5/17` at `<=2` FP, and `SNN v2 + TBD` adds a directional margin of `+1` to `+2` targets in the `6–10` FP range (`7/17` at `<=6` FP, `8/17` at `<=10` FP, tying `30 fps` at `<=10` FP). With only 5 recordings (`17` targets), the 1–2 target margin is directional rather than established, and recording-level bootstrap intervals are indicative only.
* **Calibration & negative results:** Frame-by-frame `SNN v2 + KF` has fragile real-sky threshold calibration (`ISS_2_td` drops from `2/2` to `0/2` at `pt=0.45` because peak probabilities sit in `[0.35, 0.45]`). Multi-donor leave-one-recording-out background-transplant fine-tuning (`BG-Tx LORO`) suppressed real-sky clutter but over-suppressed faint targets (`0/17` on the blind set).
* **LODR handoff budget:** Sliding `1.0 s` TBD trades `5.5 ms` streaming latency for clutter suppression during acquisition, handing off `(x(T), v)` over `dt_handoff = 0.15 s`. Meeting the `100 m` gate at `800 km` requires `0.3°` fine-tracking optics (`79.3–82.1 m`), which is a **plate-scale scaling assumption** (assuming `~6 px` centroiding error carries over without re-simulating angular speed in `px/s`, PSF, or per-pixel SNR).
* **Future work:** Hardware deployment and energy measurement on BrainChip Akida (not yet performed), live event-camera optical validation, and evaluation on a larger labeled real-sky dataset.

A reproducible benchmark for event-based Space Situational Awareness (SSA) comparing Spiking Neural Networks (SNNs), Sliding `1.0 s` Track-Before-Detect (TBD) clutter suppression, and frame-based proxies across synthetic (`v2`, `v3`) and real-sky ATIS recordings (EBSSA), paired with a velocity-aided Laser Orbital Debris Removal (LODR) handoff error budget.

## Architecture Overview

1. **Event Representation:** Raw asynchronous ON/OFF events are binned into 5 ms frames on an `86 × 65` spatial grid (4× downsampling of `346 × 260`) with `log1p` count compression.
2. **Spiking Conv-LIF Front-End (`models/snn_tracker.py`):** Three `Conv2d → BatchNorm2d → snn.Leaky` (LIF) layers with learnable membrane decay ($\beta$) and `fast_sigmoid` surrogate gradients. Uncorrelated shot noise decays out while coherent Resident Space Object (RSO) trajectories integrate membrane potential and spike at **6%–16% mean sparsity**.
3. **Differentiable 2D Spatial Soft-Argmax + Spread Readout:** A `1 × 1` head converts final-layer spikes and membrane potential into a spatial probability map $p_i$, outputting continuous `(x, y)` coordinates and spatial spread:
   $$\sigma_{xy} = \sqrt{\sum_i p_i \left((x_i - \hat{x})^2 + (y_i - \hat{y})^2\right)}$$
4. **Uncertainty-Gated Hybrid SNN+KF (`eval/eval_hybrid_tracker.py`):** Feeds SNN detections into a gated 2D Constant-Velocity Kalman Filter only when $\sigma_{xy} \le 35\text{ px}$, rejecting soft-argmax jumps during silent windows while avoiding fragile clustering initialization.
5. **Multi-Peak + Kalman MOT (`eval/eval_mot_iss.py`):** Extracts NMS local maxima from the spatial probability map and associates detections across active tracks using Hungarian/gated distance assignment with a 2D Constant-Velocity Kalman Filter.

---

## Benchmark Results

### 1. [v1 Legacy — Single-Target] Synthetic `benchmark_v2` (Unseen Test Split — 9 Passes)
Evaluated across three calibrated regimes (`easy_staring`, `medium_clutter`, `hard_ebssa`) with 30 train / 9 val / 9 test passes:

| Regime | Kalman Baseline | SNN v2 (`β=0.85`) | Hybrid v2 (SNN+KF) | SNN v3 (`β=0.95` + HM) | Hybrid v3 (SNN+KF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`easy_staring`** | 1.89 px | **1.25 px** *(6.8% spk)* | 2.79 px | 3.02 px *(12.2% spk)* | 4.47 px |
| **`medium_clutter`** | 2.40 px | 2.08 px *(12.9% spk)* | **2.02 px** | 4.73 px *(14.0% spk)* | 4.95 px |
| **`hard_ebssa`** | **5.89 px** | 42.22 px *(16.5% spk)* | 32.21 px | 21.32 px *(14.4% spk)* | 21.25 px |

### 2. [v1 Legacy — Single-Target] Zero-Shot Real-Sky EBSSA Transfer (3 DAVIS Passes)
Models trained **exclusively on synthetic data** evaluated zero-shot on real telescope recordings from `labelled_ebssa.h5` (2.0 s windows):

| Real-Sky Recording | Kalman Baseline | SNN v2 (Zero-Shot) | Hybrid v2 (SNN+KF) | SNN v3 (Zero-Shot) |
| :--- | :---: | :---: | :---: | :---: |
| **`20170214-20-58_22285_SL-16RB`** | 10.48 px *(9.91 med)* | 37.39 px *(8.88 med)* | **6.00 px** *(4.71 med)* | 81.31 px |
| **`cosmos_1848_davis_td`** | 216.92 px *(1.2% upd)* | 35.20 px *(32.82 med)* | 35.20 px | **30.22 px** |
| **`SL14RB_leap_1933_davis_td`** | 170.36 px *(1.4% upd)* | **106.26 px** *(105.06 med)* | **106.26 px** | 106.78 px |

### 3. [v2 Benchmark] Phase 4: Multi-Object Tracking (`sigmoid` + Focal Loss)

Evaluated **on the synthetic v2 benchmark** (`benchmark_mot_v2_test60`: **60 unseen synthetic passes, 189 targets**, `1000`-resample bootstrap 95% CIs). All trackers were tuned on an independent 30-pass validation split (`benchmark_mot_v2_val30`, `89` targets) by maximizing `F1@40` and locked before test evaluation, with per-radius Hungarian gating (`cost > r` masked prior to `linear_sum_assignment`).

| Tracker (val30-locked) | R@40 [95% CI] | P@40 [95% CI] | F1@40 [95% CI] | FP/pass | IDSW | Mean RMSE | Common-Subset RMSE (`n=44`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SNN v2 + Sliding 1.0 s TBD` (`z=10.0`)** | **68.8% [63.6, 74.1]** | **86.7% [81.9, 91.9]** | **76.7 [72.8, 80.7]** | **0.33** | **12** | 5.75 px | — |
| `SNN v2` + KF (`pt=0.45, mm=30, mh=15`, 3×3 sub-cell) | 59.8% [52.4, 66.8] | 67.7% [60.3, 75.3] | 63.5 [57.5, 68.9] | 0.90 | 46 | 5.92 px | **5.42 px** |
| `30 fps proxy` (`t=2, c=6, h=4`) | 29.1% [22.5, 34.7] | 60.4% [53.2, 68.3] | 39.3 [32.7, 44.7] | **0.60** | **40** | **3.49 px** | 3.37 px |
| `60 fps proxy` (`t=1, c=6, h=6`) | 54.0% [47.1, 60.6] | 24.8% [21.1, 29.0] | 33.9 [29.5, 38.6] | 5.17 | 168 | 6.58 px | **3.15 px** |
| `200 fps proxy` (`t=1, c=3, h=6`) | 33.9% [25.4, 42.0] | 17.4% [14.9, 20.3] | 23.0 [19.5, 26.5] | 5.07 | 348 | 6.69 px | 3.60 px |

> **Matched-subset RMSE note:** The `30 fps` proxy's low overall RMSE (`3.49 px`) is a survivor-bias artifact of matching only the easiest `29.1%` of targets. On the `44 / 189` targets matched by all four trackers, all three frame proxies cluster at `3.15–3.60 px` (`60 fps` leads at `3.15 px`), while `SNN v2` is `5.57 px` (bounded by its `86×65` coarse grid).

#### Recall vs. Target Event Density (`benchmark_mot_v2_test60`, `N=189` targets, 95% Bootstrap CI)

| Density Bin (`ev / 5 ms`) | `n` | `SNN v2` | `30 fps proxy` | `60 fps proxy` | `200 fps proxy` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `[0.75, 1.50)` | 33 | 12.1% [3.0, 24.2] | 0.0% [0.0, 0.0] | 12.1% [3.0, 24.2] | 6.1% [0.0, 15.2] |
| **`[1.50, 3.00)`** (`ISS_2_td` band) | **63** | **54.0% [41.3, 66.7]** | 3.2% [0.0, 7.9] | 25.4% [15.9, 36.5] | 12.7% [4.8, 22.2] |
| `[3.00, 4.50)` | 44 | 63.6% [50.0, 77.3] | 15.9% [6.8, 27.3] | 75.0% [61.4, 86.4] | 25.0% [13.6, 38.6] |
| `[4.50, 6.00)` | 20 | 95.0% [85.0, 100.0] | 85.0% [70.0, 100.0] | 100.0% [100.0, 100.0] | 70.0% [50.0, 90.0] |
| `[6.00, 9.50)` | 29 | 96.6% [89.7, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] |

![Recall vs SNR](results/recall_vs_snr.png)

#### Real-Sky ATIS Evaluation (`304×240`, Unified `eval/eval_real_sky.py`, `min_gt_pts=5`)

All five trackers are evaluated with `val30`-locked configs and the exact same ground-truth filter (`min_gt_pts=5`, `hot_pixel_hz=30.0` for SNNs):

| Recording / Window | Role | `SNN v2` (`pt=0.45`) | `BG-Tx v2` (`pt=0.45`) | `30 fps` | `60 fps` | `200 fps` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `archenar_leos_1149_atis_td` (`59.0–63.0 s`) | New window | `1/2` (`10` pred, `12.72 px`) | `0/2` (`0` pred) | `0/2` | `0/2` | **`1/2`** (`1` pred, `5.92 px`) |
| `canopus_leos_11_26_atis_td` (`29.5–32.5 s`) | Holdout | `0/2` (`8` pred) | `0/2` (`0` pred) | `0/2` | `0/2` | `0/2` |
| `canopus_leos_11_26_atis_td` (`69.0–73.0 s`) | Holdout | `1/2` (`3` pred, `22.09 px`) | `0/2` (`0` pred) | `0/2` | `0/2` | `0/2` |
| `sl3rb_00877_1940_atis_td` (`40.0–44.0 s`) | Holdout | `0/1` (`0` pred) | `0/1` (`0` pred) | `0/1` | `0/1` | `0/1` |
| **4-Window Total** | **Real sky** | **`2/7`** (`21` pred — clutter-heavy) | **`0/7`** (`0` pred) | **`0/7`** | **`0/7`** | **`1/7`** (`1` pred) |
| `ISS_2_td` (`91.5–94.0 s`) | Calibrated ref | `0/2` (`0` pred) | `0/2` (`0` pred) | `0/2` | `0/2` | `0/2` |
| `ISS_2_td` (`78.0–80.0 s`) | Fainter ref | `0/1` (`0` pred) | `0/1` (`0` pred) | `0/1` | `0/1` | `0/1` |

#### Track-Before-Detect (TBD) on Real Sky & Raw-Event Ablation (`eval/eval_tbd_real_sky.py`)

Integrating the SNN's spatiotemporal probability volume over sliding `1.0 s` windows (stride `0.5 s`) across a two-tier velocity grid (slow `0–12 px/s` for tracked targets + fast `16–220 px/s` for crossing targets) pulls real ATIS targets out of single-frame background clutter. Comparing against the exact same TBD applied to raw event counts confirms the SNN provides genuine spatiotemporal filtering:

| Method (4 Real ATIS Holdout/New Windows, `min_gt_pts=5`) | Threshold | Matched (`R@40`) | Total Preds | Precision | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`SNN v2` + Sliding 1.0 s TBD** (`val30`-locked) | `z = 10.0` | `2/7` (`28.6%`) | **`3`** | **`66.7%`** | `canopus 29.5s` (`4.68 px`), `sl3rb` (`10.62 px`) |
| `Raw Event Counts` + Sliding 1.0 s TBD | `z = 10.0` | `3/7` (`42.9%`) | `13` | `23.1%` | Misses `sl3rb`; 4.3× more preds |
| **`SNN v2` + Sliding 1.0 s TBD** (sensitivity point) | `z = 8.0` | **`5/7` (`71.4%`)** | `12` | **`41.7%`** | Hits all 4 windows (`2/2`, `1/2`, `1/2`, `1/1`) |
| `Raw Event Counts` + Sliding 1.0 s TBD | `z = 8.0` | `3/7` (`42.9%`) | `16` | `18.8%` | Misses `sl3rb` and 2nd `archenar` target |
| `BG-Tx LORO` + Sliding 1.0 s TBD (8-donor mixed, `lr=1e-4`) | `z = 10.0` | `1/7` (`14.3%`) | **`1`** | **`100.0%`** | `canopus 69.0s` (`6.27 px`); zero false positives |
| `BG-Tx LORO` + Sliding 1.0 s TBD (8-donor mixed, `lr=1e-4`) | `z = 8.0` | `2/7` (`28.6%`) | `5` | `40.0%` | Cuts clutter >2× vs. `SNN v2`, but lowers recall (`2/7` vs. `5/7`) |

#### Frozen Blind Real-Sky Test & Matched-FP FROC (`eval/eval_real_sky_blind.py`, 5 Untouched ATIS Recordings, `N=17` Targets)

All parameters were frozen prior to evaluation, and `4.0 s` windows were selected deterministically from `Obj` timestamps alone (`archenar_leos_1152`, `archenar_leos_11_33`, `canopus_leos_1320`, `canopus_streaks_1558`, `refslew_2106`). All frame proxies and `SNN v2 + KF` use consistent `v3_val30`-tuned configs (fixing the `v2`-locked `0/7` tuning artifact); intervals report `[95% Wilson / 95% recording-level bootstrap]`:

| Method (Frozen, Consistent `v3`-tuned) | Matched (`R@40`) | Recall [Wilson / Boot] | Total FP | Precision [Wilson / Boot] | Mean RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`SNN v2 + TBD` (`val30`-locked `z=10.0`)** | `5/17` | 29.4% [13.3–53.1 / 15.4–50.0] | **2** | **71.4% [35.9–91.8 / 37.5–100.0]** | 5.93 px |
| **`SNN v2 + TBD` (`dev`-FROC `z=8.5`)** | `7/17` | 41.2% [21.6–64.0 / 27.3–57.1] | 6 | 53.8% [29.1–76.8 / 42.9–70.0] | 9.78 px |
| `Raw Events + TBD` (`z=10.0`) | `6/17` | 35.3% [17.3–58.7 / 20.0–53.3] | 7 | 46.2% [23.2–70.9 / 18.8–87.5] | 10.62 px |
| `Raw Events + TBD` (`z=8.5`) | `6/17` | 35.3% [17.3–58.7 / —] | 9 | 40.0% [19.8–64.3 / —] | 10.62 px |
| `BG-Tx LORO + TBD` (`z=10.0 / 8.5`, negative result) | `0/17` | 0.0% [0.0–18.4 / —] | 2 | 0.0% [0.0–65.8 / —] | — |
| `SNN v2 + KF` (`v3`-tuned `0.55, 15`) | `3/17` | 17.6% [6.2–41.0 / 0.0–37.5] | 10 | 23.1% [8.2–50.3 / 0.0–66.7] | 9.48 px |
| `30 fps` proxy (`v3`-tuned `t=1,c=3,h=4`) | `12/17` | 70.6% [46.9–86.7 / 42.9–87.5] | 45 | 21.1% [12.5–33.3 / 17.1–25.6] | **4.97 px** |
| `60 fps` proxy (`v3`-tuned `t=1,c=1,h=4`, **flooding**) | `17/17` | 100.0% (degenerate) | 5532 | 0.3% [0.2–0.5 / 0.2–0.4] | 8.29 px |
| `200 fps` proxy (`v3`-tuned `t=1,c=1,h=2`, **flooding**) | `16/17` | 94.1% (degenerate) | 6359 | 0.3% [0.2–0.4 / 0.2–0.3] | 7.40 px |

**Post-Hoc Threshold-Free FROC (`results/real_sky_blind_froc.png`):** Each method's best operating point per FP budget was selected **post hoc** on the 5 blind recordings (so this is a threshold-free comparison, not a frozen-protocol result; sweep grids: 12 `z` values in `[6.0, 14.0]` for TBD, 6 `pt` values in `[0.25, 0.75]` for `SNN v2 + KF`, and 6–8 `(t, c, h)` configs for each frame proxy). Because `c=1` causes `60/200 fps` to flood real data, use this FROC for fair comparison. The main gain comes from TBD (`Raw Events + TBD` reaches `5/17` at `<=2` FP); `SNN v2 + TBD` adds a directional `+1` to `+2` target margin at `6–10` FP (tying `30 fps` at `<=10` FP and `Raw Events + TBD` at `<=2` FP):

| Tracker (Pareto Envelope, 5 Blind Recordings) | Recall @ `<= 2` FP | Recall @ `<= 6` FP | Recall @ `<= 10` FP |
| :--- | :---: | :---: | :---: |
| **`SNN v2 + TBD`** | **`5/17` (29.4%)** | **`7/17` (41.2%)** | **`8/17` (47.1%)** |
| `Raw Events + TBD` | `5/17` (29.4%) | `5/17` (29.4%) | `6/17` (35.3%) |
| `30 fps` proxy | `4/17` (23.5%) | `6/17` (35.3%) | `8/17` (47.1%) |
| `60 fps` proxy | `4/17` (23.5%) | `4/17` (23.5%) | `4/17` (23.5%) |
| `SNN v2 + KF` | `2/17` (11.8%) | `2/17` (11.8%) | `3/17` (17.6%) |
| `200 fps` proxy | `2/17` (11.8%) | `2/17` (11.8%) | `2/17` (11.8%) |

> **Consistent `v3`-tuned Dev Windows (`4` windows, `7` targets):** With `v3`-tuned configs, `30 fps` reaches `6/7` (`12` FP, `33.3%` prec) while `60/200 fps` explode to `4,200 / 4,143` FP (`0.1–0.2%` prec) and `SNN v2 + KF (0.55,15)` gets `0/7` (`2` FP); `SNN v2 + TBD` stays at `2/7` (`1` FP, `66.7%` prec) at `z=10.0` and `5/7` (`6` FP, `45.5%` prec) at `z=8.5`.
>
> **Note on `ISS_2_td (91.5s)` threshold sensitivity:** Locking `eval_real_sky.py` to `pt=0.45` (`hp=30 Hz`) suppressed `ISS_2_td (91.5s)` from `2/2` to `0/2` (`0` preds) because its peak sigmoid probabilities sit in `[0.35, 0.45]` (`pt=0.35` recovers `1/2` with `1` pred)—indicating fragile real-sky probability calibration for frame-by-frame KF decoding.
>
> **Updated LODR Handoff Budget (`analysis/lodr_error_budget.py`):** Sliding `1.0 s` TBD trades `5.5 ms` streaming latency for clutter suppression during acquisition, handing off state `(x(T), v)` extrapolated over `dt_handoff = 0.15 s`. At `800 km` slant range (`<= 100 m` gate), wide-field `1.5°` acquisition optics fail (`396–411 m`) and `0.4°` optics are borderline (`106–110 m`). Under a **plate-scale scaling assumption** (assuming the `~6 px` centroiding error carries over without re-simulating angular speed in `px/s`, PSF size, or per-pixel SNR at the narrower plate scale), `0.3°` fine-tracking optics would meet the gate (`79.3 m` on `test60`, `82.1 m` on blind ATIS).

#### Diagnosing the Sim-to-Real Gap (Measured Target Statistics & SNN Heatmap Probe)

Measuring events within `10 px` of labeled GT trajectories explains why both synthetic-only and background-transplant models fail on real ATIS holdouts:

| Domain | Event Rate (`ev/5 ms`) | Spatial Spread (`r_rms`) | Polarity (`ON%`) | Burstiness (`CV`) |
| :--- | :---: | :---: | :---: | :---: |
| **Real ATIS (6 windows)** | **`0.37–2.06`** | **`5.50–7.17 px`** | **`66.7–90.6%`** (`34.0%` on `sl3rb`) | **`1.01–2.08`** |
| **Synthetic `test60` (15 passes)** | `3.66` | `3.61 px` | `50.2%` | `0.60` |

* **SNN heatmap probe (`snn_mot_best.pt`):** The detector is **not blind**—on `archenar` and `canopus`, raw sigmoid probability at the true GT cell reaches `p90 = 0.513–0.655` (`max = 0.748–0.786`), but `99.9th`-percentile background clutter reaches `0.615–0.694`, preventing clean separation at any single threshold.
* **Background-transplant ablation (`v1` & `v2`):** Updating `sim/gen_bg_transplant.py` to match the measured PSF (`sigma = 3.2–5.0 px`), polarity asymmetry (`30–92% ON`), and Gamma-Poisson burstiness (`v2`) still overfit after Epoch 1 (`val_loss = 2.31 -> 7.44`) on 2 donor backgrounds and scored `0/6` on the 4 real windows (`1/2` @ `5.26 px` on `ISS_2_td` at `pt=0.30`).

> **Real-sky transfer status:** Frame-by-frame MOT transfer remains weak (`SNN v2` + KF: `2/7` with `21` clutter tracks; `30/60/200 fps`: `0/7`, `0/7`, `1/7`), but **sliding `1.0 s` two-tier TBD** on the SNN probability volume reaches **`2/7` at `66.7%` precision** (`z=10.0`, `val30`-locked) and **`5/7` at `41.7%` precision** (`z=8.0`), outperforming raw-event TBD (`3/7` at `18.8%` precision).

#### [v3 Benchmark] Realistic-Statistics Stress Test (`benchmark_mot_v3_test60`, `N=184` targets)

Built from the measured real-sky ATIS statistics (`0.3–2.5 ev/5 ms`, `sigma = 3–5 px`, ON-polarity asymmetry, Gamma-Poisson bursts, static star clutter; `v2` left unchanged). Evaluated zero-shot with `val30`-locked configs:

| Tracker (`v2`-locked vs. `v3_val30`-retuned) | R@40 [95% CI] | P@40 [95% CI] | F1@40 [95% CI] | FP/pass | IDSW | Mean RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SNN v2 + TBD` (`v2`-locked `z=10.0`)** | 52.7% [47.6, 57.8] | 63.0% [55.8, 70.0] | **57.4 [51.9, 62.9]** | 0.95 | 28 | 6.40 px |
| **`SNN v2 + TBD` (`v3`-tuned `z=12.0`)** | 46.7% [41.2, 52.3] | **69.4% [61.8, 77.3]** | 55.8 [50.3, 61.4] | **0.63** | **18** | 6.24 px |
| `SNN v2 + KF` (`v3`-tuned `pt=0.55, mh=15`) | **58.2% [51.4, 64.8]** | 48.2% [43.5, 53.7] | 52.7 [48.4, 57.4] | 1.92 | 83 | 8.02 px |
| `200 fps` proxy (`v3`-tuned `t=1,c=1,h=2`) | 34.8% [27.6, 41.5] | 51.2% [41.7, 62.0] | 41.4 [34.8, 47.0] | 1.02 | 61 | **6.04 px** |
| `30 fps` proxy (`v3`-tuned `t=1,c=3,h=4`) | 45.7% [38.5, 52.9] | 35.7% [30.1, 42.4] | 40.1 [34.8, 45.7] | 2.52 | 123 | 11.35 px |
| `60 fps` proxy (`v3`-tuned `t=1,c=1,h=4`) | 48.9% [42.3, 55.7] | 32.3% [27.8, 37.4] | 38.9 [34.5, 43.3] | 3.15 | 227 | 9.37 px |
| `30 / 60 / 200 fps` proxies (`v2`-locked, zero-shot) | 0.0% | 0.0% | 0.0 | 0.00 | 0 | — |

#### Tuning Provenance & Reproducibility
- **Validation split & criterion:** `benchmark_mot_v2_val30` (`30` passes, `89` targets, seed `101`), maximizing `F1@40`. Grid sizes: SNN (`pt ∈ {0.35, 0.45, 0.55}`, `mm ∈ {20, 30}`, `mh ∈ {10, 15}` — 12 configs); each frame proxy (`pix_thr ∈ {1, 2}`, `min_cluster ∈ {3, 6}`, `min_hits ∈ {4, 6}` — 8 configs per frame rate).
- **Reproducibility:** See `./reproduce.sh` for clean-clone synthetic generation (`sim/gen_mot_dataset.py`), training into `checkpoints/reproduced/`, bootstrap evaluation, and LODR budget scripts. For real-sky scripts, place the Western Sydney University EBSSA dataset at `data/ebssa/labelled_ebssa.h5`.

## Real-Sky Trajectory Comparison (`SL-16RB`)

![Zero-Shot Real-Sky Tracking on SL-16RB](results/hybrid_ebssa_20170214-20-58_22285_SL-16RB.png)

---

## Compute & Neuromorphic Efficiency (`SpikingConvLIFTracker v2`)

* **Model Footprint:** `20,356` parameters (`79.5 KB` FP32)
* **Real-Time Latency (5 ms bin budget):** `0.474 ms/step` on RTX 5070 Laptop GPU (`10.6×` real-time) | `2.212 ms/step` on CPU (`2.3×` real-time)

| Dataset / Regime | Input Non-Zero | Mean Spike Rate | Dense MACs / Step | Sparse SynOps / Step | Op Reduction | Est. 45 nm Energy / Step |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`easy_staring`** | 0.54% | 6.79% | 112.16M | 4.92M | **22.8×** | **4.61 µJ** *(112.0× less)* |
| **`medium_clutter`** | 1.78% | 12.92% | 112.16M | 10.61M | **10.6×** | **10.14 µJ** *(50.9× less)* |
| **`hard_ebssa`** | 2.70% | 16.47% | 112.16M | 13.72M | **8.2×** | **13.24 µJ** *(39.0× less)* |
| **`EBSSA SL-16RB` (Real-Sky)** | 0.57% | 6.16% | 112.16M | 4.43M | **25.3×** | **4.17 µJ** *(123.7× less)* |

*Energy estimated using standard 45 nm CMOS figures (Horowitz, 2014: 4.6 pJ/FP32 MAC, 0.9 pJ/FP32 AC). Run `python eval/profile_snn.py` to reproduce.*

---

## Quickstart

~~~bash
# 1. Generate the 48-pass calibrated synthetic benchmark
python sim/gen_dataset.py --out_root data/benchmark_v2 --num_train 30 --num_val 9 --num_test 9

# 2. Train the Spiking Conv-LIF tracker (v2 champion settings)
python models/train_snn.py --manifest data/benchmark_v2/manifest.csv --beta 0.85 --hm_weight 0.0 --out_ckpt checkpoints/snn_tracker_v2_best.pt

# 3. Run paired synthetic + zero-shot real-sky EBSSA Hybrid evaluation
python eval/eval_hybrid_tracker.py

# 4. Profile latency and SynOps, or run the ISS_2_td multi-object evaluation
python eval/profile_snn.py
# 5. Generate, train, and evaluate the Phase 4 multi-object SNN (sigmoid + Focal Loss)
python sim/gen_mot_dataset.py
python models/train_snn_mot.py --epochs 25
python eval/eval_mot_synth.py
python eval/eval_mot_iss.py --recording ISS_2_td --duration_s 2.0 --start_offset_s 92.87 --ckpt checkpoints/snn_mot_best.pt --mode sigmoid --prob_thresh 0.25
~~~

---

## Repository Structure

~~~text
neuromorphic-ssa-benchmark/
├── sim/
│   └── gen_dataset.py              # Multi-regime synthetic event-stream generator
├── baselines/
│   ├── kalman_tracker.py           # 2D Constant-Velocity Kalman Filter + clustering
│   └── eval_kalman_benchmark.py    # Multi-regime Kalman benchmark runner
├── models/
│   ├── snn_tracker.py              # SpikingConvLIFTracker (snnTorch + spatial soft-argmax)
│   └── train_snn.py                # Training loop with H/V flip augmentation & heatmap loss
├── eval/
│   ├── eval_ebssa_zeroshot.py      # Zero-shot real-sky EBSSA evaluator
│   ├── eval_hybrid_tracker.py      # Uncertainty-gated Hybrid SNN+KF benchmark
│   ├── eval_mot_iss.py             # Multi-peak + Kalman MOT evaluator on ISS_2_td
│   └── profile_snn.py              # Step latency, sparsity, and SynOps profiler
└── results/
    ├── hybrid_ebssa_*.png          # Real-sky trajectory comparison plots
    └── mot_ISS_2_td.png            # Multi-object tracking diagnostic plot
~~~

## Laser Orbital Debris Removal (LODR) Error Budget

Rebuilt against the **Phipps et al. (2012)** architecture at `800 km` LEO (`31.0 µrad/px`, passive twilight/dawn acquisition mode).

### 1. Coarse Acquisition & Handoff Analysis (`benchmark_mot_v2_test60`, `31.0 µrad/px`)

- **Coarse FOV (Phipps 2012):** `3 km` @ `1000 km` (`±1,500 µrad`).
- **Fine Handoff Circle (Phipps 2012):** `100 m` @ `1000 km` (`±50 µrad`).
- **Variant A:** Uncompensated latency lower bound. **Variant B:** Kalman motion prediction (`90%` latency lag removed). `P_capture = Recall × P(offset < window)`.

| Tracker (`test60`) | R@40 | Off (A) | Off (B) | `P_cap` 3 km (A) | `P_cap` 100 m (A) | `P_cap` 100 m (B) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SNN v2` (`5.5 ms`)** | **59.8%** | **201.0 µrad** | 194.4 µrad | **59.8%** | **3.6%** | 3.8% |
| `200 fps v2` (`5.0 ms`) | 33.9% | 212.6 µrad | 207.4 µrad | 33.9% | 1.9% | 1.9% |
| `60 fps v2` (`16.7 ms`) | 54.0% | 256.6 µrad | 204.6 µrad | 54.0% | 1.8% | 3.2% |
| `30 fps v2` (`33.3 ms`) | 29.1% | 328.7 µrad | **112.6 µrad** | 29.1% | 0.0% | **5.2%** |

> **Key finding:** Against the `3 km` (`±1,500 µrad`) coarse FOV, `P_in = 100%` for all trackers so `P_capture = Recall` (`SNN v2` leads at **59.8%**). Against the `100 m` (`±50 µrad`) fine-handoff circle, `~6.27 px` (`~194 µrad`) RMSE misses for **all** trackers even with Kalman prediction—closing the `100 m` handoff directly requires `<= 7.5 µrad/px` optics or an intermediate tracking stage. (Note: `30 fps` Variant B's `112.6 µrad` / `5.2%` reflects its `29.1%` easy-target survivor bias.)

### 2. Reference 13 m AO Coupling (`w = 0.155 µrad`, `1000` pulses/pass)

Hohmann `800 -> 200 km` requires `164.6 m/s` (Phipps 2012 notes `~100–150 m/s` for single-pass re-entry).

| Coupling `C_m` (`µN·s/J`) | `Φ_0 = 53 kJ/m²` (Text / Fig. 5, on-axis) | `Φ_0 = 75 kJ/m²` (Table 1, on-axis) |
| :---: | :---: | :---: |
| `50` | `79.5 m/s` | `112.5 m/s` |
| `75` (illustrative) | `119.2 m/s` | `168.7 m/s` |
| `150` | `238.5 m/s` | `337.5 m/s` |
| `320` | `508.8 m/s` | `720.0 m/s` |

#### Fine-Pointing Error vs. Delivered `Δv` (`C_m = 75 µN·s/J`, `w = 0.155 µrad`, Gaussian beam)

| Fine-Pointing Error `θ` (`µrad`) | Coupling Factor `exp(-2(θ/w)²)` | `Δv` (`Φ_0 = 53 kJ/m²`) | `Δv` (`Φ_0 = 75 kJ/m²`) |
| :---: | :---: | :---: | :---: |
| `0.00` (on-axis) | `1.000` | `119.2 m/s` | `168.7 m/s` |
| `0.05` | `0.812` | `96.8 m/s` | `137.0 m/s` |
| `0.10` | `0.435` | `51.8 m/s` | `73.4 m/s` |
| `0.155` (`1w`) | `0.135` | `16.1 m/s` | `22.8 m/s` |
| `0.25` | `0.0055` | `0.7 m/s` | `0.9 m/s` |

![LODR Design Curve](results/lodr_design_curve.png)
