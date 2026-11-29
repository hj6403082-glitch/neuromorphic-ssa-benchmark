import argparse
import csv
import os
import h5py
import numpy as np

from gen_mot_dataset_v3 import ORIG_W, ORIG_H, DURATION_S, DT_BIN, generate_mot_pass_v3

EBSSA_H5 = "data/ebssa/labelled_ebssa.h5"

# Strictly disjoint from evaluation recordings (archenar_1149, canopus_11_26, sl3rb_00877, ISS_2_td)
TRAIN_DONORS = [
    "SL14RB_leap_1933_atis_td",
    "SL8RB_1921_atis_td",
    "SL8RB_1957_atis_td",
    "beidu_2001_atis_td",
    "cosmos_1848_atis_td",
    "geo_abs6_25924_2017_atis_td",
    "iridium76_sat_atis_td",
    "optusc1d2_stare_2028_atis_td",
]
VAL_DONORS = [
    "resursdk1_atis_td",
    "ariane_1946_atis_td",
    "SL3RB_leap_atis_td",
]


def sample_donor_bg(h5_file, rec: str, rng: np.random.Generator, hot_pixel_hz: float = 30.0):
    """Extract a random 2.0 s real ATIS background window, masking labeled donor objects and hot pixels."""
    g = h5_file[rec]
    td = g["TD"]
    t_all = td["ts"][:].ravel().astype(np.float64) * 1e-6
    t0 = t_all.min()
    t_rel = t_all - t0
    dur_rec = float(t_rel.max())
    t_off = float(rng.uniform(2.0, max(2.1, dur_rec - DURATION_S - 2.0)))

    m = (t_rel >= t_off) & (t_rel < t_off + DURATION_S)
    t_bg = t_rel[m] - t_off
    x_bg = np.clip(td["x"][:].ravel()[m].astype(np.float32), 0, ORIG_W - 1)
    y_bg = np.clip(td["y"][:].ravel()[m].astype(np.float32), 0, ORIG_H - 1)
    p_raw = td["p"][:].ravel()[m].astype(np.int8)
    p_bg = np.where(p_raw > 0, 1, -1).astype(np.int8)

    # Apply same hot-pixel filter used at inference
    if hot_pixel_hz > 0 and len(t_bg) > 0:
        px_id = y_bg.astype(np.int64) * ORIG_W + x_bg.astype(np.int64)
        counts = np.bincount(px_id, minlength=ORIG_W * ORIG_H)
        keep = counts[px_id] <= (hot_pixel_hz * DURATION_S)
        t_bg, x_bg, y_bg, p_bg = t_bg[keep], x_bg[keep], y_bg[keep], p_bg[keep]

    # Mask out labeled donor objects (15 px radius) so they don't act as false-negative clutter
    if "Obj" in g and len(t_bg) > 0:
        obj = g["Obj"]
        ot = obj["ts"][:].ravel().astype(np.float64) * 1e-6 - t0
        ox = obj["x"][:].ravel().astype(np.float32)
        oy = obj["y"][:].ravel().astype(np.float32)
        oid = obj["id"][:].ravel().astype(np.int64)
        keep_obj = np.ones(len(t_bg), dtype=bool)
        for gid in np.unique(oid):
            gm = (oid == gid) & (ot >= t_off) & (ot <= t_off + DURATION_S)
            if np.sum(gm) >= 2:
                idx = np.argsort(ot[gm])
                gt_t = ot[gm][idx] - t_off
                gt_x, gt_y = ox[gm][idx], oy[gm][idx]
                in_span = (t_bg >= gt_t[0]) & (t_bg <= gt_t[-1])
                if np.any(in_span):
                    ix = np.interp(t_bg[in_span], gt_t, gt_x)
                    iy = np.interp(t_bg[in_span], gt_t, gt_y)
                    dist = np.hypot(x_bg[in_span] - ix, y_bg[in_span] - iy)
                    mask_idx = np.where(in_span)[0][dist < 15.0]
                    keep_obj[mask_idx] = False
        t_bg, x_bg, y_bg, p_bg = t_bg[keep_obj], x_bg[keep_obj], y_bg[keep_obj], p_bg[keep_obj]

    return t_bg, x_bg, y_bg, p_bg


def inject_v3_targets_only(rng: np.random.Generator, n_targets: int = 3):
    """Generate only the v3 moving RSO events + GT rows (no synthetic background)."""
    n_bins = int(round(DURATION_S / DT_BIN))
    t_all, x_all, y_all, p_all, gt_rows = [], [], [], [], []
    for tid in range(n_targets):
        speed = float(rng.uniform(0.5, 12.0)) if rng.random() < 0.4 else float(rng.uniform(20.0, 180.0))
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        vx, vy = speed * np.cos(angle), speed * np.sin(angle)
        x_mid = float(rng.uniform(40.0, ORIG_W - 40.0))
        y_mid = float(rng.uniform(35.0, ORIG_H - 35.0))
        t_mid = float(rng.uniform(0.4, DURATION_S - 0.4))

        ev_per_bin = float(rng.uniform(0.4, 2.5))
        sigma_px = float(rng.uniform(3.0, 5.0))
        p_on = float(rng.uniform(0.65, 0.92)) if rng.random() < 0.8 else float(rng.uniform(0.28, 0.42))
        gamma_k = float(rng.uniform(0.35, 1.2))

        for b in range(n_bins):
            tb = (b + 0.5) * DT_BIN
            xt = x_mid + vx * (tb - t_mid)
            yt = y_mid + vy * (tb - t_mid)
            if not (0.0 <= xt < ORIG_W and 0.0 <= yt < ORIG_H):
                continue
            gt_rows.append([round(tb, 5), tid, round(xt, 3), round(yt, 3)])
            lam = ev_per_bin * rng.gamma(shape=gamma_k, scale=1.0 / gamma_k)
            n_ev = int(rng.poisson(lam))
            if n_ev > 0:
                t_all.append(rng.uniform(b * DT_BIN, (b + 1) * DT_BIN, size=n_ev))
                x_all.append(np.clip(rng.normal(xt, sigma_px, size=n_ev), 0.0, ORIG_W - 1))
                y_all.append(np.clip(rng.normal(yt, sigma_px, size=n_ev), 0.0, ORIG_H - 1))
                p_all.append(rng.choice([-1, 1], size=n_ev, p=[1.0 - p_on, p_on]))

    if not t_all:
        return np.array([]), np.array([]), np.array([]), np.array([], dtype=np.int8), gt_rows
    return np.concatenate(t_all), np.concatenate(x_all), np.concatenate(y_all), np.concatenate(p_all).astype(np.int8), gt_rows


def save_pass(split_dir, pass_id, t, x, y, p, gt_rows):
    h5_path = os.path.join(split_dir, f"{pass_id}.h5")
    gt_path = os.path.join(split_dir, f"{pass_id}_gt.csv")
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("t", data=t.astype(np.float64))
        f.create_dataset("x", data=x.astype(np.float32))
        f.create_dataset("y", data=y.astype(np.float32))
        f.create_dataset("p", data=p.astype(np.int8))
    with open(gt_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "id", "x", "y"])
        w.writerows(gt_rows)
    return h5_path, gt_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", type=str, default="data/benchmark_mot_bg_tx_loro")
    ap.add_argument("--num_train_tx", type=int, default=30)
    ap.add_argument("--num_train_synth", type=int, default=30)
    ap.add_argument("--num_val_tx", type=int, default=16)
    ap.add_argument("--seed", type=int, default=888)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    manifest_rows = []

    with h5py.File(EBSSA_H5, "r") as hf:
        # 1. Mixed train split: real-BG transplants + clean v3 synthetic passes
        tr_dir = os.path.join(args.out_root, "train")
        os.makedirs(tr_dir, exist_ok=True)
        for i in range(args.num_train_tx):
            rec = TRAIN_DONORS[i % len(TRAIN_DONORS)]
            n_t = int(rng.integers(2, 5))
            tb, xb, yb, pb = sample_donor_bg(hf, rec, rng)
            tt, xt, yt, pt, gt_rows = inject_v3_targets_only(rng, n_targets=n_t)
            t = np.concatenate([tb, tt]); x = np.concatenate([xb, xt])
            y = np.concatenate([yb, yt]); p = np.concatenate([pb, pt])
            order = np.argsort(t)
            pid = f"train_tx_{i:03d}_{n_t}obj"
            h5p, gtp = save_pass(tr_dir, pid, t[order], x[order], y[order], p[order], gt_rows)
            manifest_rows.append({"pass_id": pid, "split": "train", "n_targets": n_t, "events_h5": h5p, "ground_truth_csv": gtp})

        for i in range(args.num_train_synth):
            n_t = int(rng.integers(2, 5))
            t, x, y, p, gt_rows = generate_mot_pass_v3(rng, n_targets=n_t)
            pid = f"train_v3_{i:03d}_{n_t}obj"
            h5p, gtp = save_pass(tr_dir, pid, t, x, y, p, gt_rows)
            manifest_rows.append({"pass_id": pid, "split": "train", "n_targets": n_t, "events_h5": h5p, "ground_truth_csv": gtp})

        # 2. Val split: strictly held-out real ATIS donor recordings (for early stopping)
        va_dir = os.path.join(args.out_root, "val")
        os.makedirs(va_dir, exist_ok=True)
        for i in range(args.num_val_tx):
            rec = VAL_DONORS[i % len(VAL_DONORS)]
            n_t = int(rng.integers(2, 5))
            tb, xb, yb, pb = sample_donor_bg(hf, rec, rng)
            tt, xt, yt, pt, gt_rows = inject_v3_targets_only(rng, n_targets=n_t)
            t = np.concatenate([tb, tt]); x = np.concatenate([xb, xt])
            y = np.concatenate([yb, yt]); p = np.concatenate([pb, pt])
            order = np.argsort(t)
            pid = f"val_tx_{i:03d}_{n_t}obj"
            h5p, gtp = save_pass(va_dir, pid, t[order], x[order], y[order], p[order], gt_rows)
            manifest_rows.append({"pass_id": pid, "split": "val", "n_targets": n_t, "events_h5": h5p, "ground_truth_csv": gtp})

    mpath = os.path.join(args.out_root, "manifest.csv")
    with open(mpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pass_id", "split", "n_targets", "events_h5", "ground_truth_csv"])
        w.writeheader()
        w.writerows(manifest_rows)
    print(f"Generated LORO mixed dataset ({len(manifest_rows)} passes) at {mpath}")


if __name__ == "__main__":
    main()
