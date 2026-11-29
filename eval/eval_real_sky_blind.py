import os, sys, math, h5py
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath("models"))
sys.path.insert(0, os.path.abspath("eval"))
sys.path.insert(0, os.path.abspath("baselines"))

from eval_mot_iss import ORIG_W, ORIG_H, GRID_W, GRID_H, DT_STEP, run_mot_snn_kf
from eval_mot_synth import eval_pass_metrics
from eval_frame_mot import run_frame_proxy
from eval_real_sky import EBSSA_H5, WINDOWS, load_ebssa_window, load_snn
from eval_tbd_real_sky import infer_snn_heatmap_volume, run_tbd

BLIND_RECORDINGS = [
    "archenar_leos_1152_atis_td",
    "archenar_leos_11_33_atis_td",
    "canopus_leos_1320_atis_td",
    "canopus_streaks_1558_atis_td",
    "refslew_2106_atis_td",
]


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0)


def recording_bootstrap_ci(per_rec_stats, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(per_rec_stats)
    recs, precs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        tp = sum(per_rec_stats[i]["tp"] for i in idx)
        fp = sum(per_rec_stats[i]["fp"] for i in idx)
        gt = sum(per_rec_stats[i]["gt"] for i in idx)
        recs.append(tp / max(1, gt) * 100.0)
        precs.append(tp / max(1, tp + fp) * 100.0 if (tp + fp) > 0 else 0.0)
    return (
        (float(np.percentile(recs, 2.5)), float(np.percentile(recs, 97.5))),
        (float(np.percentile(precs, 2.5)), float(np.percentile(precs, 97.5))),
    )


def pick_window_from_gt_only(rec: str, win_dur: float = 4.0, min_gt_pts: int = 5):
    with h5py.File(EBSSA_H5, "r") as f:
        t0 = float(f[rec]["TD"]["ts"][:].ravel().min()) * 1e-6
        t_max = float(f[rec]["TD"]["ts"][:].ravel().max()) * 1e-6 - t0
        ot = f[rec]["Obj"]["ts"][:].ravel().astype(np.float64) * 1e-6 - t0
        oid = f[rec]["Obj"]["id"][:].ravel().astype(np.int64)
    best_off, best_cnt = 0.0, -1
    for off in np.arange(0.0, max(0.5, t_max - win_dur), 1.0):
        m = (ot >= off) & (ot < off + win_dur)
        if not np.any(m):
            continue
        _, cnts = np.unique(oid[m], return_counts=True)
        n_valid = int(np.sum(cnts >= min_gt_pts))
        if n_valid > best_cnt:
            best_cnt = n_valid
            best_off = float(off)
    return best_off, win_dur


def raw_event_volume(data, dev, hot_pixel_hz=30.0):
    dur = data["duration_s"]
    t_ev, x_ev, y_ev = data["t_ev"], data["x_ev"], data["y_ev"]
    if hot_pixel_hz > 0 and len(t_ev) > 0:
        px_id = y_ev.astype(np.int64) * ORIG_W + x_ev.astype(np.int64)
        counts = np.bincount(px_id, minlength=ORIG_W * ORIG_H)
        keep = counts[px_id] <= (hot_pixel_hz * dur)
        t_ev, x_ev, y_ev = t_ev[keep], x_ev[keep], y_ev[keep]
    n_steps = int(round(dur / DT_STEP))
    vol = np.zeros((n_steps, GRID_H, GRID_W), dtype=np.float32)
    bi = np.clip((t_ev / DT_STEP).astype(np.int64), 0, n_steps - 1)
    gx_i = np.clip((x_ev * GRID_W / ORIG_W).astype(np.int64), 0, GRID_W - 1)
    gy_i = np.clip((y_ev * GRID_H / ORIG_H).astype(np.int64), 0, GRID_H - 1)
    np.add.at(vol, (bi, gy_i, gx_i), 1.0)
    return torch.from_numpy(vol).to(dev)


def eval_suite(datasets, methods, title):
    n_gt_total = sum(len(d["gt_tracks"]) for d in datasets)
    print(f"\n=== {title} ({len(datasets)} windows, {n_gt_total} targets) ===")
    print(f"{'Method':<34} | {'TP/GT':>6} | {'Recall [Wilson / Boot]':<28} | {'FP':>5} | {'Prec [Wilson / Boot]':<28} | {'RMSE':>6}")
    print("-" * 122)
    for name, fn in methods:
        stats, rmses = [], []
        tot_tp = tot_fp = 0
        for i, d in enumerate(datasets):
            m = eval_pass_metrics(fn(i, d), d["gt_tracks"], radii=(40.0,))
            tp, fp, gt = m["radii"][40.0]["tp"], m["radii"][40.0]["fp"], m["n_gt"]
            tot_tp += tp; tot_fp += fp
            stats.append({"tp": tp, "fp": fp, "gt": gt})
            if not np.isnan(m["radii"][40.0]["rmse"]):
                rmses.append(m["radii"][40.0]["rmse"])
        rec = tot_tp / max(1, n_gt_total) * 100.0
        prec = tot_tp / max(1, tot_tp + tot_fp) * 100.0 if (tot_tp + tot_fp) > 0 else 0.0
        w_r = wilson_ci(tot_tp, n_gt_total)
        w_p = wilson_ci(tot_tp, tot_tp + tot_fp)
        b_r, b_p = recording_bootstrap_ci(stats)
        mean_rmse = float(np.mean(rmses)) if rmses else float("nan")
        r_str = f"{rec:4.1f}% [{w_r[0]:4.1f}-{w_r[1]:4.1f} / {b_r[0]:4.1f}-{b_r[1]:4.1f}]"
        p_str = f"{prec:4.1f}% [{w_p[0]:4.1f}-{w_p[1]:4.1f} / {b_p[0]:4.1f}-{b_p[1]:4.1f}]"
        print(f"{name:<34} | {tot_tp:2d}/{n_gt_total:<3d} | {r_str:<28} | {tot_fp:5d} | {p_str:<28} | {mean_rmse:5.2f}px")


def pareto_frontier(points):
    """Given list of (fp, tp), return upper-left envelope sorted by fp ascending."""
    pts = sorted(points, key=lambda x: (x[0], -x[1]))
    env = []
    best_tp = -1
    for fp, tp in pts:
        if tp > best_tp:
            env.append((fp, tp))
            best_tp = tp
    return env


def best_tp_at_fp(points, max_fp):
    valid = [tp for fp, tp in points if fp <= max_fp]
    return max(valid) if valid else 0


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    snn_v2 = load_snn("checkpoints/snn_mot_best.pt", dev)

    # --- A. 4 Dev Windows (consistent v3-tuned proxies + SNN) ---
    dev_wins = [w for w in WINDOWS if w[0] != "ISS_2_td"]
    dev_ds = [load_ebssa_window(w[0], w[1], w[2], min_gt_pts=5) for w in dev_wins]
    dev_v2 = [infer_snn_heatmap_volume(snn_v2, d, dev, hot_pixel_hz=30.0) for d in dev_ds]
    dev_raw = [raw_event_volume(d, dev, hot_pixel_hz=30.0) for d in dev_ds]

    dev_methods = [
        ("SNN v2 + TBD (val30 z=10.0)",     lambda i, d: run_tbd(dev_v2[i], d["duration_s"], z_thresh=10.0)),
        ("SNN v2 + TBD (dev-FROC z=8.5)",   lambda i, d: run_tbd(dev_v2[i], d["duration_s"], z_thresh=8.5)),
        ("Raw Events + TBD (z=10.0)",       lambda i, d: run_tbd(dev_raw[i], d["duration_s"], z_thresh=10.0)),
        ("SNN v2 + KF (v3-tuned 0.55,15)",  lambda i, d: run_mot_snn_kf(snn_v2, d, dev, gate_px=35.0, max_missed=30, min_hits_to_report=15, mode="sigmoid", prob_thresh=0.55, hot_pixel_hz=30.0)),
        ("30 fps proxy (v3 t=1,c=3,h=4)",   lambda i, d: run_frame_proxy(d, fps=30,  pix_thr=1, min_cluster=3, min_hits=4)),
        ("60 fps proxy (v3 t=1,c=1,h=4)",   lambda i, d: run_frame_proxy(d, fps=60,  pix_thr=1, min_cluster=1, min_hits=4)),
        ("200 fps proxy (v3 t=1,c=1,h=2)",  lambda i, d: run_frame_proxy(d, fps=200, pix_thr=1, min_cluster=1, min_hits=2)),
    ]
    eval_suite(dev_ds, dev_methods, "DEV WINDOWS (Consistent v3-tuned configs)")

    # --- B. 5 Blind Untouched ATIS Recordings (consistent v3-tuned proxies + SNN) ---
    blind_ds = []
    for rec in BLIND_RECORDINGS:
        off, dur = pick_window_from_gt_only(rec, win_dur=4.0, min_gt_pts=5)
        blind_ds.append(load_ebssa_window(rec, off, dur, min_gt_pts=5))
    blind_v2 = [infer_snn_heatmap_volume(snn_v2, d, dev, hot_pixel_hz=30.0) for d in blind_ds]
    blind_raw = [raw_event_volume(d, dev, hot_pixel_hz=30.0) for d in blind_ds]
    n_gt_blind = sum(len(d["gt_tracks"]) for d in blind_ds)

    blind_methods = [
        ("SNN v2 + TBD (val30 z=10.0)",     lambda i, d: run_tbd(blind_v2[i], d["duration_s"], z_thresh=10.0)),
        ("SNN v2 + TBD (dev-FROC z=8.5)",   lambda i, d: run_tbd(blind_v2[i], d["duration_s"], z_thresh=8.5)),
        ("Raw Events + TBD (z=10.0)",       lambda i, d: run_tbd(blind_raw[i], d["duration_s"], z_thresh=10.0)),
        ("SNN v2 + KF (v3-tuned 0.55,15)",  lambda i, d: run_mot_snn_kf(snn_v2, d, dev, gate_px=35.0, max_missed=30, min_hits_to_report=15, mode="sigmoid", prob_thresh=0.55, hot_pixel_hz=30.0)),
        ("30 fps proxy (v3 t=1,c=3,h=4)",   lambda i, d: run_frame_proxy(d, fps=30,  pix_thr=1, min_cluster=3, min_hits=4)),
        ("60 fps proxy (v3 t=1,c=1,h=4)",   lambda i, d: run_frame_proxy(d, fps=60,  pix_thr=1, min_cluster=1, min_hits=4)),
        ("200 fps proxy (v3 t=1,c=1,h=2)",  lambda i, d: run_frame_proxy(d, fps=200, pix_thr=1, min_cluster=1, min_hits=2)),
    ]
    eval_suite(blind_ds, blind_methods, "FROZEN BLIND TEST (5 Untouched ATIS Recordings, Consistent v3-tuned)")

    # --- C. Matched-FP FROC Curve on the 5 Blind Recordings (All Trackers) ---
    sweeps = {}

    def eval_pts(fn):
        tp = fp = 0
        for i, d in enumerate(blind_ds):
            m = eval_pass_metrics(fn(i, d), d["gt_tracks"], radii=(40.0,))
            tp += m["radii"][40.0]["tp"]; fp += m["radii"][40.0]["fp"]
        return (fp, tp)

    sweeps["SNN v2 + TBD"] = [eval_pts(lambda i, d, z=z: run_tbd(blind_v2[i], d["duration_s"], z_thresh=z))
                              for z in [6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 11.0, 12.0, 14.0]]
    sweeps["Raw Events + TBD"] = [eval_pts(lambda i, d, z=z: run_tbd(blind_raw[i], d["duration_s"], z_thresh=z))
                                  for z in [6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 11.0, 12.0, 14.0]]
    sweeps["SNN v2 + KF"] = [eval_pts(lambda i, d, pt=pt: run_mot_snn_kf(snn_v2, d, dev, gate_px=35.0, max_missed=30, min_hits_to_report=15, mode="sigmoid", prob_thresh=pt, hot_pixel_hz=30.0))
                             for pt in [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]]

    for fps, cfgs in [
        (30,  [(1,3,4), (1,4,4), (1,5,4), (1,6,4), (1,8,4), (2,3,4), (2,4,4), (2,6,4)]),
        (60,  [(1,2,4), (1,3,4), (1,4,6), (1,6,6), (2,2,4), (2,3,4), (2,4,6)]),
        (200, [(1,2,4), (1,3,6), (1,4,6), (1,5,6), (2,2,4), (2,3,6)]),
    ]:
        sweeps[f"{fps} fps proxy"] = [
            eval_pts(lambda i, d, f=fps, pt=pt, mc=mc, mh=mh: run_frame_proxy(d, fps=f, pix_thr=pt, min_cluster=mc, min_hits=mh))
            for (pt, mc, mh) in cfgs
        ]

    print(f"\n=== Matched-FP Recall on 5 Blind Recordings (N={n_gt_blind} targets) ===")
    print(f"{'Tracker':<20} | {'Recall @ <=2 FP':>16} | {'Recall @ <=6 FP':>16} | {'Recall @ <=10 FP':>16}")
    print("-" * 76)
    for name, pts in sweeps.items():
        r2, r6, r10 = best_tp_at_fp(pts, 2), best_tp_at_fp(pts, 6), best_tp_at_fp(pts, 10)
        print(f"{name:<20} | {r2:2d}/{n_gt_blind} ({r2/n_gt_blind*100:5.1f}%) | {r6:2d}/{n_gt_blind} ({r6/n_gt_blind*100:5.1f}%) | {r10:2d}/{n_gt_blind} ({r10/n_gt_blind*100:5.1f}%)")

    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=160)
    styles = {
        "SNN v2 + TBD":     ("#1f77b4", "o-",  2.4),
        "Raw Events + TBD": ("#d62728", "^:",  2.0),
        "SNN v2 + KF":      ("#9467bd", "s--", 1.8),
        "30 fps proxy":     ("#ff7f0e", "D-.", 1.7),
        "60 fps proxy":     ("#2ca02c", "P-.", 1.7),
        "200 fps proxy":    ("#8c564b", "X-.", 1.7),
    }
    for name, pts in sweeps.items():
        env = pareto_frontier([(fp, tp) for fp, tp in pts if fp <= 25])
        if not env:
            continue
        col, fmt, lw = styles[name]
        ax.plot([p[0] for p in env], [p[1] / n_gt_blind * 100.0 for p in env], fmt, color=col, linewidth=lw, markersize=5, label=name)
    for xline in [2, 6, 10]:
        ax.axvline(xline, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlim(-0.5, 22)
    ax.set_ylim(-5, 85)
    ax.set_xlabel("Total False Positive Tracks (5 Blind ATIS Recordings)")
    ax.set_ylabel("Recall@40px (%)")
    ax.set_title("Blind Real-Sky FROC (Pareto Envelope, All Trackers, N=17 Targets)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="lower right")
    plt.tight_layout()
    plt.savefig("results/real_sky_blind_froc.png")
    print("Saved results/real_sky_blind_froc.png")


if __name__ == "__main__":
    main()
