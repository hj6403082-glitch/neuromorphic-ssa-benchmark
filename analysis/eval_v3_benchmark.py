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

MANIFEST = "data/benchmark_mot_v3_test60/manifest.csv"


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_snn("checkpoints/snn_mot_best.pt", dev)

    with open(MANIFEST) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    dataset = [load_synth_mot(r["events_h5"], r["ground_truth_csv"]) for r in rows]
    n_gt_total = sum(len(d["gt_tracks"]) for d in dataset)

    # Precompute SNN heatmap volumes once for TBD
    vols = [infer_snn_heatmap_volume(model, d, dev, hot_pixel_hz=0.0) for d in dataset]

    trackers = [
        ("SNN v2 + TBD (z=10.0)",    lambda i, d: run_tbd(vols[i], d["duration_s"], z_thresh=10.0)),
        ("SNN v2 + TBD (z=8.0)",     lambda i, d: run_tbd(vols[i], d["duration_s"], z_thresh=8.0)),
        ("SNN v2 + KF (pt=0.45)",    lambda i, d: run_mot_snn_kf(model, d, dev, gate_px=35.0, max_missed=30, min_hits_to_report=15, mode="sigmoid", prob_thresh=0.45)),
        ("30 fps proxy (t=2,c=6)",   lambda i, d: run_frame_proxy(d, fps=30,  pix_thr=2, min_cluster=6, min_hits=4)),
        ("60 fps proxy (t=1,c=6)",   lambda i, d: run_frame_proxy(d, fps=60,  pix_thr=1, min_cluster=6, min_hits=6)),
        ("200 fps proxy (t=1,c=3)",  lambda i, d: run_frame_proxy(d, fps=200, pix_thr=1, min_cluster=3, min_hits=6)),
    ]

    print(f"=== Zero-Shot Evaluation on benchmark_mot_v3_test60 ({len(dataset)} passes, {n_gt_total} targets) ===")
    print(f"{'Tracker (val30-locked)':<26} | {'R@40':>6} | {'P@40':>6} | {'F1@40':>6} | {'FP/p':>5} | {'IDSW':>4} | {'RMSE':>6}")
    print("-" * 76)

    for name, fn in trackers:
        tp = fp = gt = idsw = 0
        rmses = []
        for i, d in enumerate(dataset):
            m = eval_pass_metrics(fn(i, d), d["gt_tracks"], radii=(40.0,))
            tp += m["radii"][40.0]["tp"]
            fp += m["radii"][40.0]["fp"]
            gt += m["n_gt"]
            idsw += m["idsw"]
            if not np.isnan(m["radii"][40.0]["rmse"]):
                rmses.append(m["radii"][40.0]["rmse"])
        rec = tp / max(1, gt)
        prec = tp / max(1, tp + fp)
        f1 = 2 * rec * prec / max(1e-9, rec + prec)
        mean_rmse = float(np.mean(rmses)) if rmses else float("nan")
        print(f"{name:<26} | {rec*100:5.1f}% | {prec*100:5.1f}% | {f1*100:6.1f} | {fp/len(dataset):5.2f} | {idsw:4d} | {mean_rmse:5.2f}px")


if __name__ == "__main__":
    main()
