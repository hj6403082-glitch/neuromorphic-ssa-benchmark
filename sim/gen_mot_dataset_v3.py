import argparse
import csv
import os
import h5py
import numpy as np

ORIG_W, ORIG_H = 304, 240
DURATION_S = 2.0
DT_BIN = 0.005  # 5 ms


def generate_mot_pass_v3(rng: np.random.Generator, n_targets: int = 3):
    """
    Generate a 2.0 s synthetic ATIS multi-object pass matching measured real-sky statistics:
      - Target rate: 0.3–2.5 ev / 5 ms
      - Spatial spread: sigma = 3.0–5.0 px (r_rms ~ 4.2–7.1 px)
      - Polarity asymmetry: 65–92% ON (80% of targets) or 28–42% ON (20% of targets)
      - Burstiness: Gamma-Poisson (CV ~ 1.0–2.1)
      - Kinematics: mix of tracked/slow (0.5–12 px/s) and crossing (20–180 px/s)
      - Background: uniform shot noise + 3–8 static star/clutter sources
    """
    n_bins = int(round(DURATION_S / DT_BIN))
    t_all, x_all, y_all, p_all = [], [], [], []
    gt_rows = []

    # 1. Background uniform shot noise (realistic ATIS clutter floor: ~15-35 kHz)
    bg_rate_hz = float(rng.uniform(15000.0, 35000.0))
    n_bg = int(rng.poisson(bg_rate_hz * DURATION_S))
    if n_bg > 0:
        t_all.append(rng.uniform(0.0, DURATION_S, size=n_bg))
        x_all.append(rng.uniform(0.0, ORIG_W - 1, size=n_bg))
        y_all.append(rng.uniform(0.0, ORIG_H - 1, size=n_bg))
        p_all.append(rng.choice([-1, 1], size=n_bg, p=[0.48, 0.52]))

    # 2. Static background stars / persistent clutter (3–8 sources)
    n_stars = int(rng.integers(3, 9))
    for _ in range(n_stars):
        sx = float(rng.uniform(15.0, ORIG_W - 15.0))
        sy = float(rng.uniform(15.0, ORIG_H - 15.0))
        star_ev_bin = float(rng.uniform(0.2, 1.0))
        star_sig = float(rng.uniform(1.5, 3.0))
        star_p_on = float(rng.uniform(0.4, 0.7))
        n_s = int(rng.poisson(star_ev_bin * n_bins))
        if n_s > 0:
            t_all.append(rng.uniform(0.0, DURATION_S, size=n_s))
            x_all.append(np.clip(rng.normal(sx, star_sig, size=n_s), 0.0, ORIG_W - 1))
            y_all.append(np.clip(rng.normal(sy, star_sig, size=n_s), 0.0, ORIG_H - 1))
            p_all.append(rng.choice([-1, 1], size=n_s, p=[1.0 - star_p_on, star_p_on]))

    # 3. Moving RSO targets with real-sky measured statistics
    for tid in range(n_targets):
        # 40% slow/tracked (0.5–12 px/s), 60% fast-crossing (20–180 px/s)
        if rng.random() < 0.4:
            speed = float(rng.uniform(0.5, 12.0))
        else:
            speed = float(rng.uniform(20.0, 180.0))
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        vx, vy = speed * np.cos(angle), speed * np.sin(angle)

        # Pick midpoint inside central frame so target is visible for a meaningful span
        x_mid = float(rng.uniform(40.0, ORIG_W - 40.0))
        y_mid = float(rng.uniform(35.0, ORIG_H - 35.0))
        t_mid = float(rng.uniform(0.4, DURATION_S - 0.4))

        ev_per_bin = float(rng.uniform(0.3, 2.5))
        sigma_px = float(rng.uniform(3.0, 5.0))
        # ON-polarity asymmetry (80% ON-heavy like archenar/canopus, 20% OFF-heavy like sl3rb)
        p_on = float(rng.uniform(0.65, 0.92)) if rng.random() < 0.8 else float(rng.uniform(0.28, 0.42))
        # Gamma-Poisson burstiness: shape k in [0.35, 1.2] -> CV ~ 1.0–2.1
        gamma_k = float(rng.uniform(0.35, 1.2))

        for b in range(n_bins):
            tb = (b + 0.5) * DT_BIN
            xt = x_mid + vx * (tb - t_mid)
            yt = y_mid + vy * (tb - t_mid)
            if not (0.0 <= xt < ORIG_W and 0.0 <= yt < ORIG_H):
                continue

            gt_rows.append([round(tb, 5), tid, round(xt, 3), round(yt, 3)])

            # Gamma-modulated Poisson event count for this 5 ms bin
            lam = ev_per_bin * rng.gamma(shape=gamma_k, scale=1.0 / gamma_k)
            n_ev = int(rng.poisson(lam))
            if n_ev > 0:
                t_all.append(rng.uniform(b * DT_BIN, (b + 1) * DT_BIN, size=n_ev))
                x_all.append(np.clip(rng.normal(xt, sigma_px, size=n_ev), 0.0, ORIG_W - 1))
                y_all.append(np.clip(rng.normal(yt, sigma_px, size=n_ev), 0.0, ORIG_H - 1))
                p_all.append(rng.choice([-1, 1], size=n_ev, p=[1.0 - p_on, p_on]))

    t = np.concatenate(t_all)
    x = np.concatenate(x_all)
    y = np.concatenate(y_all)
    p = np.concatenate(p_all)
    order = np.argsort(t)
    return t[order], x[order], y[order], p[order], gt_rows


def main():
    ap = argparse.ArgumentParser(description="Generate v3 realistic-statistics multi-object SSA dataset.")
    ap.add_argument("--out_root", type=str, default="data/benchmark_mot_v3")
    ap.add_argument("--num_train", type=int, default=0)
    ap.add_argument("--num_val", type=int, default=0)
    ap.add_argument("--num_test", type=int, default=60)
    ap.add_argument("--seed", type=int, default=303)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_root, exist_ok=True)
    splits = [("train", args.num_train), ("val", args.num_val), ("test", args.num_test)]
    manifest_rows = []

    for split, count in splits:
        if count <= 0:
            continue
        split_dir = os.path.join(args.out_root, split)
        os.makedirs(split_dir, exist_ok=True)
        for i in range(count):
            n_targets = int(rng.integers(2, 5))
            pass_id = f"{split}_{i:03d}_mot_v3_{n_targets}obj"
            h5_path = os.path.join(split_dir, f"{pass_id}.h5")
            gt_path = os.path.join(split_dir, f"{pass_id}_gt.csv")

            t, x, y, p, gt_rows = generate_mot_pass_v3(rng, n_targets=n_targets)
            with h5py.File(h5_path, "w") as f:
                f.create_dataset("t", data=t.astype(np.float64))
                f.create_dataset("x", data=x.astype(np.float32))
                f.create_dataset("y", data=y.astype(np.float32))
                f.create_dataset("p", data=p.astype(np.int8))

            with open(gt_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "id", "x", "y"])
                w.writerows(gt_rows)

            manifest_rows.append({
                "pass_id": pass_id,
                "split": split,
                "n_targets": n_targets,
                "events_h5": h5_path,
                "ground_truth_csv": gt_path,
            })

    manifest_path = os.path.join(args.out_root, "manifest.csv")
    with open(manifest_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pass_id", "split", "n_targets", "events_h5", "ground_truth_csv"])
        w.writeheader()
        w.writerows(manifest_rows)

    print(f"Generated {len(manifest_rows)} v3 passes in {args.out_root} (manifest: {manifest_path})")


if __name__ == "__main__":
    main()
