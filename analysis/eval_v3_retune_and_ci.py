import os, sys, csv
import numpy as np
import torch

sys.path.insert(0, os.path.abspath("models"))
sys.path.insert(0, os.path.abspath("eval"))
sys.path.insert(0, os.path.abspath("baselines"))

from eval_mot_iss import run_mot_snn_kf
from eval_mot_synth import load_synth_mot, eval_pass_metrics
from eval_frame_mot import run_frame_proxy
from eval_real_sky import load_snn
from eval_tbd_real_sky import infer_snn_heatmap_volume, run_tbd


def load_split(manifest_path, split):
    with open(manifest_path) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    return [load_synth_mot(r["events_h5"], r["ground_truth_csv"]) for r in rows]


def bootstrap_ci(per_pass_stats, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(per_pass_stats)
    recs, precs, f1s = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        tp = sum(per_pass_stats[i]["tp"] for i in idx)
        fp = sum(per_pass_stats[i]["fp"] for i in idx)
        gt = sum(per_pass_stats[i]["gt"] for i in idx)
        r = tp / max(1, gt)
        p = tp / max(1, tp + fp)
        f1 = 2 * r * p / max(1e-9, r + p)
        recs.append(r * 100.0); precs.append(p * 100.0); f1s.append(f1 * 100.0)
    return (
        (np.percentile(recs, 2.5), np.percentile(recs, 97.5)),
        (np.percentile(precs, 2.5), np.percentile(precs, 97.5)),
        (np.percentile(f1s, 2.5), np.percentile(f1s, 97.5)),
    )


def eval_tracker_ci(dataset, pred_fn):
    stats = []
    rmses = []
    tot_tp = tot_fp = tot_gt = tot_idsw = 0
    for i, d in enumerate(dataset):
        m = eval_pass_metrics(pred_fn(i, d), d["gt_tracks"], radii=(40.0,))
        tp, fp, gt = m["radii"][40.0]["tp"], m["radii"][40.0]["fp"], m["n_gt"]
        tot_tp += tp; tot_fp += fp; tot_gt += gt; tot_idsw += m["idsw"]
        stats.append({"tp": tp, "fp": fp, "gt": gt})
        if not np.isnan(m["radii"][40.0]["rmse"]):
            rmses.append(m["radii"][40.0]["rmse"])
    r = tot_tp / max(1, tot_gt) * 100.0
    p = tot_tp / max(1, tot_tp + tot_fp) * 100.0
    f1 = 2 * r * p / max(1e-9, r + p)
    ci_r, ci_p, ci_f1 = bootstrap_ci(stats)
    mean_rmse = float(np.mean(rmses)) if rmses else float("nan")
    return r, ci_r, p, ci_p, f1, ci_f1, tot_fp / len(dataset), tot_idsw, mean_rmse


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_snn("checkpoints/snn_mot_best.pt", dev)

    v3_val = load_split("data/benchmark_mot_v3_val30/manifest.csv", "val")
    v3_test = load_split("data/benchmark_mot_v3_test60/manifest.csv", "test")
    v3_val_vols = [infer_snn_heatmap_volume(model, d, dev, hot_pixel_hz=0.0) for d in v3_val]
    v3_test_vols = [infer_snn_heatmap_volume(model, d, dev, hot_pixel_hz=0.0) for d in v3_test]

    # --- 1. Retune on v3_val30 ---
    print("=== 1. Retuning on benchmark_mot_v3_val30 (30 passes) ===")
    best_tbd = max(
        [(z, eval_tracker_ci(v3_val, lambda i, d, z=z: run_tbd(v3_val_vols[i], d["duration_s"], z_thresh=z))[4])
         for z in [6.0, 7.0, 8.0, 9.0, 10.0, 12.0]],
        key=lambda x: x[1],
    )
    print(f"  Best SNN v2 + TBD: z={best_tbd[0]} (val F1@40={best_tbd[1]:.1f})")

    best_kf = max(
        [((pt, mh), eval_tracker_ci(v3_val, lambda i, d, pt=pt, mh=mh: run_mot_snn_kf(model, d, dev, gate_px=35.0, max_missed=30, min_hits_to_report=mh, mode="sigmoid", prob_thresh=pt))[4])
         for pt in [0.45, 0.55, 0.65] for mh in [15, 25, 35]],
        key=lambda x: x[1],
    )
    print(f"  Best SNN v2 + KF : pt={best_kf[0][0]}, mh={best_kf[0][1]} (val F1@40={best_kf[1]:.1f})")

    best_proxies = {}
    for fps in [30, 60, 200]:
        cands = []
        for pix_thr in [1, 2]:
            for min_c in [1, 2, 3, 4]:
                for min_h in [2, 3, 4, 6]:
                    f1 = eval_tracker_ci(v3_val, lambda i, d, f=fps, pt=pix_thr, mc=min_c, mh=min_h: run_frame_proxy(d, fps=f, pix_thr=pt, min_cluster=mc, min_hits=mh))[4]
                    cands.append(((pix_thr, min_c, min_h), f1))
        best_proxies[fps] = max(cands, key=lambda x: x[1])
        pt, mc, mh = best_proxies[fps][0]
        print(f"  Best {fps:3d} fps proxy: t={pt}, c={mc}, h={mh} (val F1@40={best_proxies[fps][1]:.1f})")

    # --- 2. Evaluate v3-retuned on v3_test60 with 95% CIs ---
    print("\n=== 2. benchmark_mot_v3_test60 (60 passes, 1000-resample 95% CI) ===")
    print(f"{'Tracker':<32} | {'R@40 [95% CI]':<19} | {'P@40 [95% CI]':<19} | {'F1@40 [95% CI]':<19} | {'FP/p':>5} | {'IDSW':>4} | {'RMSE':>6}")
    print("-" * 120)

    z_best = best_tbd[0]
    kf_pt, kf_mh = best_kf[0]
    rows_v3 = [
        (f"SNN v2 + TBD (v2-locked z=10)", lambda i, d: run_tbd(v3_test_vols[i], d["duration_s"], z_thresh=10.0)),
        (f"SNN v2 + TBD (v3-tuned z={z_best})", lambda i, d: run_tbd(v3_test_vols[i], d["duration_s"], z_thresh=z_best)),
        (f"SNN v2 + KF (v3-tuned {kf_pt},{kf_mh})", lambda i, d: run_mot_snn_kf(model, d, dev, gate_px=35.0, max_missed=30, min_hits_to_report=kf_mh, mode="sigmoid", prob_thresh=kf_pt)),
    ]
    for fps in [30, 60, 200]:
        pt, mc, mh = best_proxies[fps][0]
        rows_v3.append((f"{fps} fps proxy (v3 t={pt},c={mc},h={mh})", lambda i, d, f=fps, pt=pt, mc=mc, mh=mh: run_frame_proxy(d, fps=f, pix_thr=pt, min_cluster=mc, min_hits=mh)))

    for name, fn in rows_v3:
        r, cr, p, cp, f1, cf1, fpp, idsw, rmse = eval_tracker_ci(v3_test, fn)
        print(f"{name:<32} | {r:5.1f} [{cr[0]:4.1f},{cr[1]:4.1f}] | {p:5.1f} [{cp[0]:4.1f},{cp[1]:4.1f}] | {f1:5.1f} [{cf1[0]:4.1f},{cf1[1]:4.1f}] | {fpp:5.2f} | {idsw:4d} | {rmse:5.2f}px")

    # --- 3. v2_test60: 95% CIs for SNN v2 + TBD + updated common-subset RMSE ---
    v2_test = load_split("data/benchmark_mot_v2_test60/manifest.csv", "test")
    v2_vols = [infer_snn_heatmap_volume(model, d, dev, hot_pixel_hz=0.0) for d in v2_test]
    r, cr, p, cp, f1, cf1, fpp, idsw, rmse = eval_tracker_ci(v2_test, lambda i, d: run_tbd(v2_vols[i], d["duration_s"], z_thresh=10.0))
    print("\n=== 3. benchmark_mot_v2_test60: SNN v2 + TBD (z=10.0) 95% CI ===")
    print(f"  SNN v2 + TBD (z=10.0) | R@40={r:.1f}% [{cr[0]:.1f},{cr[1]:.1f}] | P@40={p:.1f}% [{cp[0]:.1f},{cp[1]:.1f}] | F1@40={f1:.1f} [{cf1[0]:.1f},{cf1[1]:.1f}] | FP/p={fpp:.2f} | IDSW={idsw} | RMSE={rmse:.2f}px")


if __name__ == "__main__":
    main()
