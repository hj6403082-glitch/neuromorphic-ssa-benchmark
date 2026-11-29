import os, sys
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath("models"))
sys.path.insert(0, os.path.abspath("eval"))
sys.path.insert(0, os.path.abspath("baselines"))

from eval_mot_iss import ORIG_W, ORIG_H, GRID_W, GRID_H, DT_STEP
from eval_mot_synth import eval_pass_metrics
from eval_frame_mot import run_frame_proxy
from eval_real_sky import WINDOWS, load_ebssa_window, load_snn
from eval_tbd_real_sky import infer_snn_heatmap_volume, run_tbd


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


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    snn_v2 = load_snn("checkpoints/snn_mot_best.pt", dev)
    snn_loro = load_snn("checkpoints/snn_mot_bg_tx_loro.pt", dev)

    dev_wins = [w for w in WINDOWS if w[0] != "ISS_2_td"]
    datasets = [(w, load_ebssa_window(w[0], w[1], w[2], min_gt_pts=5)) for w in dev_wins]
    n_gt = sum(len(d["gt_tracks"]) for _, d in datasets)

    vols_v2 = [infer_snn_heatmap_volume(snn_v2, d, dev, hot_pixel_hz=30.0) for _, d in datasets]
    vols_loro = [infer_snn_heatmap_volume(snn_loro, d, dev, hot_pixel_hz=30.0) for _, d in datasets]
    vols_raw = [raw_event_volume(d, dev, hot_pixel_hz=30.0) for _, d in datasets]

    z_grid = [5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 11.0, 12.0, 14.0]
    curves = {"SNN v2 + TBD": [], "BG-Tx LORO + TBD": [], "Raw Events + TBD": []}

    print(f"=== Real-Sky Dev Windows FROC Sweep ({len(datasets)} windows, {n_gt} targets) ===")
    print(f"{'z':>5} | {'SNN v2 (TP/FP)':>15} | {'LORO (TP/FP)':>15} | {'Raw Ev (TP/FP)':>15}")
    print("-" * 60)

    for z in z_grid:
        row_str = f"{z:5.1f}"
        for name, vols in [("SNN v2 + TBD", vols_v2), ("BG-Tx LORO + TBD", vols_loro), ("Raw Events + TBD", vols_raw)]:
            tp = fp = 0
            for (w, d), vol in zip(datasets, vols):
                m = eval_pass_metrics(run_tbd(vol, d["duration_s"], z_thresh=z), d["gt_tracks"], radii=(40.0,))
                tp += m["radii"][40.0]["tp"]
                fp += m["radii"][40.0]["fp"]
            curves[name].append((fp, tp / n_gt * 100.0, tp, z))
            row_str += f" | {tp:2d}/{n_gt} ({fp:2d} FP)  "
        print(row_str)

    # Frame proxy operating points (v3-retuned)
    proxy_pts = []
    for label, fps, pt, mc, mh in [
        ("30 fps (v3-tuned)", 30, 1, 3, 4),
        ("60 fps (v3-tuned)", 60, 1, 1, 4),
        ("200 fps (v3-tuned)", 200, 1, 1, 2),
        ("200 fps (v2-locked)", 200, 1, 3, 6),
    ]:
        tp = fp = 0
        for _, d in datasets:
            m = eval_pass_metrics(run_frame_proxy(d, fps=fps, pix_thr=pt, min_cluster=mc, min_hits=mh), d["gt_tracks"], radii=(40.0,))
            tp += m["radii"][40.0]["tp"]
            fp += m["radii"][40.0]["fp"]
        proxy_pts.append((label, fp, tp / n_gt * 100.0, tp))
        print(f"  Proxy {label:20s}: {tp}/{n_gt} ({fp} FP)")

    # Plot FROC
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=160)
    styles = {
        "SNN v2 + TBD": ("#1f77b4", "o-", 2.2),
        "BG-Tx LORO + TBD": ("#2ca02c", "s--", 1.8),
        "Raw Events + TBD": ("#d62728", "^:", 2.0),
    }
    for name, pts in curves.items():
        fps_x = [p[0] for p in pts]
        rec_y = [p[1] for p in pts]
        col, fmt, lw = styles[name]
        ax.plot(fps_x, rec_y, fmt, color=col, linewidth=lw, markersize=5, label=name)
        for fp_v, rec_v, tp_v, zv in pts:
            if zv in (8.0, 10.0, 12.0):
                ax.annotate(f"z={int(zv)}", (fp_v, rec_v), textcoords="offset points", xytext=(4, 4), fontsize=7.5, color=col)

    markers = ["D", "P", "X", "*"]
    for (label, fp_v, rec_v, _), mk in zip(proxy_pts, markers):
        ax.scatter([fp_v], [rec_v], marker=mk, s=70, zorder=5, label=label)

    ax.set_xlabel("Total False Positive Tracks (4 Real ATIS Dev Windows)")
    ax.set_ylabel("Recall@40px (%)")
    ax.set_title("Real-Sky FROC: Recall vs. False Positives Across Threshold z")
    ax.set_ylim(-5, 100)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/real_sky_froc.png")
    print("Saved results/real_sky_froc.png")


if __name__ == "__main__":
    main()
