import os, sys, h5py
import numpy as np
import torch

sys.path.insert(0, os.path.abspath("models"))
sys.path.insert(0, os.path.abspath("eval"))
sys.path.insert(0, os.path.abspath("baselines"))

from eval_mot_iss import ORIG_W, ORIG_H, GRID_W, GRID_H, DT_STEP
from eval_mot_synth import eval_pass_metrics
from eval_frame_mot import run_frame_proxy
from eval_real_sky import EBSSA_H5, load_ebssa_window, load_snn
from eval_tbd_real_sky import infer_snn_heatmap_volume, run_tbd

BLIND_RECORDINGS = [
    "archenar_leos_1152_atis_td",
    "archenar_leos_11_33_atis_td",
    "canopus_leos_1320_atis_td",
    "canopus_streaks_1558_atis_td",
    "refslew_2106_atis_td",
]


def pick_window_from_gt_only(rec: str, win_dur: float = 4.0, min_gt_pts: int = 5):
    """Deterministically pick the first 4.0 s window with maximum active GT objects (zero event inspection)."""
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
        ids, cnts = np.unique(oid[m], return_counts=True)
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


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    snn_v2 = load_snn("checkpoints/snn_mot_best.pt", dev)
    snn_loro = load_snn("checkpoints/snn_mot_bg_tx_loro.pt", dev)

    datasets = []
    print("=== Programmatically Selected Blind ATIS Windows (GT-only selection) ===")
    for rec in BLIND_RECORDINGS:
        off, dur = pick_window_from_gt_only(rec, win_dur=4.0, min_gt_pts=5)
        d = load_ebssa_window(rec, off, dur, min_gt_pts=5)
        datasets.append((rec, off, dur, d))
        print(f"  {rec:32s} | offset={off:5.1f}s | dur={dur:.1f}s | GT targets={len(d['gt_tracks'])}")

    n_gt_total = sum(len(d["gt_tracks"]) for _, _, _, d in datasets)
    vols_v2 = [infer_snn_heatmap_volume(snn_v2, d, dev, hot_pixel_hz=30.0) for _, _, _, d in datasets]
    vols_loro = [infer_snn_heatmap_volume(snn_loro, d, dev, hot_pixel_hz=30.0) for _, _, _, d in datasets]
    vols_raw = [raw_event_volume(d, dev, hot_pixel_hz=30.0) for _, _, _, d in datasets]

    methods = [
        ("SNN v2 + TBD (val30-locked z=10.0)", lambda i, d: run_tbd(vols_v2[i], d["duration_s"], z_thresh=10.0)),
        ("SNN v2 + TBD (dev-FROC z=8.5)",      lambda i, d: run_tbd(vols_v2[i], d["duration_s"], z_thresh=8.5)),
        ("BG-Tx LORO + TBD (z=10.0)",          lambda i, d: run_tbd(vols_loro[i], d["duration_s"], z_thresh=10.0)),
        ("BG-Tx LORO + TBD (z=8.5)",           lambda i, d: run_tbd(vols_loro[i], d["duration_s"], z_thresh=8.5)),
        ("Raw Events + TBD (z=10.0)",          lambda i, d: run_tbd(vols_raw[i], d["duration_s"], z_thresh=10.0)),
        ("Raw Events + TBD (z=8.5)",           lambda i, d: run_tbd(vols_raw[i], d["duration_s"], z_thresh=8.5)),
        ("30 fps proxy (v3-tuned t=1,c=3,h=4)",lambda i, d: run_frame_proxy(d, fps=30,  pix_thr=1, min_cluster=3, min_hits=4)),
        ("200 fps proxy (v2-locked t=1,c=3)",  lambda i, d: run_frame_proxy(d, fps=200, pix_thr=1, min_cluster=3, min_hits=6)),
    ]

    print(f"\n=== FROZEN BLIND TEST RESULTS ({len(datasets)} untouched ATIS recordings, {n_gt_total} targets) ===")
    print(f"{'Method (frozen)':<36} | {'TP/GT':>6} | {'Recall':>6} | {'FP':>5} | {'Prec':>6} | {'RMSE':>7}")
    print("-" * 80)
    for name, fn in methods:
        tp = fp = 0
        rmses = []
        for i, (_, _, _, d) in enumerate(datasets):
            m = eval_pass_metrics(fn(i, d), d["gt_tracks"], radii=(40.0,))
            tp += m["radii"][40.0]["tp"]
            fp += m["radii"][40.0]["fp"]
            if not np.isnan(m["radii"][40.0]["rmse"]):
                rmses.append(m["radii"][40.0]["rmse"])
        rec = tp / max(1, n_gt_total) * 100.0
        prec = tp / max(1, tp + fp) * 100.0
        mean_rmse = float(np.mean(rmses)) if rmses else float("nan")
        print(f"{name:<36} | {tp:2d}/{n_gt_total:<3d} | {rec:5.1f}% | {fp:5d} | {prec:5.1f}% | {mean_rmse:6.2f}px")


if __name__ == "__main__":
    main()
