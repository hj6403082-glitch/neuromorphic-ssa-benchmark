import os, sys, h5py
import numpy as np
import torch

sys.path.insert(0, os.path.abspath("models"))
sys.path.insert(0, os.path.abspath("eval"))
sys.path.insert(0, os.path.abspath("baselines"))

from snn_tracker import SpikingConvLIFTracker
from eval_mot_iss import ORIG_W, ORIG_H, GRID_W, GRID_H, run_mot_snn_kf
from eval_mot_synth import eval_pass_metrics
from eval_frame_mot import run_frame_proxy

EBSSA_H5 = "data/ebssa/labelled_ebssa.h5"
WINDOWS = [
    ("archenar_leos_1149_atis_td", 59.0, 4.0, "New window"),
    ("canopus_leos_11_26_atis_td", 29.5, 3.0, "Holdout"),
    ("canopus_leos_11_26_atis_td", 69.0, 4.0, "Holdout"),
    ("sl3rb_00877_1940_atis_td",   40.0, 4.0, "Holdout"),
    ("ISS_2_td",                   91.5, 2.5, "Calibrated ref"),
    ("ISS_2_td",                   78.0, 2.0, "Fainter ref"),
]


def load_ebssa_window(rec, t_off, dur, min_gt_pts=5):
    with h5py.File(EBSSA_H5, "r") as f:
        g = f[rec]
        td = g["TD"]
        t_all = td["ts"][:].ravel().astype(np.float64) * 1e-6
        t0 = t_all.min()
        t_rel = t_all - t0
        m = (t_rel >= t_off) & (t_rel < t_off + dur)
        t_ev = t_rel[m] - t_off
        x_ev = np.clip(td["x"][:].ravel()[m].astype(np.float32), 0, ORIG_W - 1)
        y_ev = np.clip(td["y"][:].ravel()[m].astype(np.float32), 0, ORIG_H - 1)
        p_ev = (td["p"][:].ravel()[m].astype(np.int8) > 0).astype(np.int64)
        order = np.argsort(t_ev)

        obj = g["Obj"]
        ot = obj["ts"][:].ravel().astype(np.float64) * 1e-6 - t0
        ox = obj["x"][:].ravel().astype(np.float32)
        oy = obj["y"][:].ravel().astype(np.float32)
        oid = obj["id"][:].ravel().astype(np.int64)
        gt_tracks = {}
        for gid in np.unique(oid):
            gm = (oid == gid) & (ot >= t_off) & (ot <= t_off + dur)
            if np.sum(gm) >= min_gt_pts:
                idx = np.argsort(ot[gm])
                gt_tracks[int(gid)] = {
                    "t": ot[gm][idx] - t_off,
                    "x": ox[gm][idx],
                    "y": oy[gm][idx],
                }
    return {
        "x_max": ORIG_W, "y_max": ORIG_H, "duration_s": dur,
        "t_ev": t_ev[order], "x_ev": x_ev[order],
        "y_ev": y_ev[order], "p_ev": p_ev[order],
        "gt_tracks": gt_tracks,
    }


def load_snn(ckpt_path, dev):
    model = SpikingConvLIFTracker(2, 32, 0.85, ORIG_W, ORIG_H, GRID_W, GRID_H).to(dev)
    ck = torch.load(ckpt_path, map_location=dev, weights_only=True)
    model.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck)
    model.eval()
    return model


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    snn_v2 = load_snn("checkpoints/snn_mot_best.pt", dev)
    snn_tx = load_snn("checkpoints/snn_mot_bg_transplant_v2.pt", dev)

    trackers = [
        ("SNN v2 (pt=0.45)",      lambda d: run_mot_snn_kf(snn_v2, d, dev, gate_px=35.0, max_missed=30, min_hits_to_report=15, mode="sigmoid", prob_thresh=0.45, hot_pixel_hz=30.0)),
        ("BG-Tx v2 (pt=0.45)",    lambda d: run_mot_snn_kf(snn_tx, d, dev, gate_px=35.0, max_missed=30, min_hits_to_report=15, mode="sigmoid", prob_thresh=0.45, hot_pixel_hz=30.0)),
        ("30 fps (t=2,c=6,h=4)",  lambda d: run_frame_proxy(d, fps=30,  pix_thr=2, min_cluster=6, min_hits=4)),
        ("60 fps (t=1,c=6,h=6)",  lambda d: run_frame_proxy(d, fps=60,  pix_thr=1, min_cluster=6, min_hits=6)),
        ("200 fps (t=1,c=3,h=6)", lambda d: run_frame_proxy(d, fps=200, pix_thr=1, min_cluster=3, min_hits=6)),
    ]

    datasets = [(w, load_ebssa_window(w[0], w[1], w[2], min_gt_pts=5)) for w in WINDOWS]
    print("=== Unified Real-Sky ATIS Evaluation (min_gt_pts=5 for ALL trackers) ===")
    for name, fn in trackers:
        h_tp = h_gt = 0
        print(f"\n--- {name} ---")
        for (rec, off, dur, role), d in datasets:
            m = eval_pass_metrics(fn(d), d["gt_tracks"], radii=(40.0,))
            tp, ngt, rmse = m["radii"][40.0]["tp"], m["n_gt"], m["radii"][40.0]["rmse"]
            if rec != "ISS_2_td":
                h_tp += tp; h_gt += ngt
            print(f"  {rec:28s} ({off:4.1f}s) | {tp}/{ngt} | Pred: {m['n_pred']:2d} | RMSE: {rmse:5.2f}px")
        print(f"  >> 4-Window Holdout Total: {h_tp}/{h_gt}")


if __name__ == "__main__":
    main()
