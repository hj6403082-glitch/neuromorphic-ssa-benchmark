import csv, os
import h5py
import numpy as np

EBSSA_H5 = "data/ebssa/labelled_ebssa.h5"
DONORS = ["SL14RB_leap_1933_atis_td", "SL8RB_1921_atis_td"]
OUT_ROOT = "data/benchmark_mot_bg_transplant"
W, H = 304, 240
DUR_S = 2.0
DT_GT = 0.005


def load_donors():
    pool = []
    with h5py.File(EBSSA_H5, "r") as f:
        for name in DONORS:
            td = f[name]["TD"]
            t = td["ts"][:].ravel().astype(np.float64) * 1e-6
            t -= t.min()
            x = np.clip(td["x"][:].ravel().astype(np.float32), 0, W - 1)
            y = np.clip(td["y"][:].ravel().astype(np.float32), 0, H - 1)
            p = (td["p"][:].ravel().astype(np.int8) > 0).astype(np.int8)
            pool.append((name, t, x, y, p, float(t.max())))
    return pool


def inject_targets(rng, t_bg, x_bg, y_bg, p_bg, n_targets):
    t_list, x_list, y_list, p_list = [t_bg], [x_bg], [y_bg], [p_bg]
    gt_rows = []
    ts_gt = np.arange(0.0, DUR_S + 1e-9, DT_GT)
    n_bins = int(round(DUR_S / DT_GT))

    for tid in range(n_targets):
        # Match measured real ATIS target statistics:
        # fainter rates (0.5-3.5 ev/5ms), wider PSF (sigma 3.2-5.0 px),
        # polarity asymmetry (30-92% ON), and super-Poisson burstiness (Gamma-Poisson)
        ev_per_bin = float(np.exp(rng.uniform(np.log(0.50), np.log(3.50))))
        psf_sigma = float(rng.uniform(3.2, 5.0))
        p_on = float(rng.uniform(0.30, 0.92))
        burst_k = float(rng.uniform(0.4, 1.2))

        speed = float(rng.uniform(10.0, 75.0))
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        vx, vy = speed * np.cos(angle), speed * np.sin(angle)

        x0 = float(rng.uniform(max(12.0, 12.0 - vx * DUR_S), min(W - 12.0, W - 12.0 - vx * DUR_S)))
        y0 = float(rng.uniform(max(12.0, 12.0 - vy * DUR_S), min(H - 12.0, H - 12.0 - vy * DUR_S)))

        for tg in ts_gt:
            gt_rows.append([f"{tg:.4f}", tid, f"{x0 + vx * tg:.2f}", f"{y0 + vy * tg:.2f}"])

        # Gamma-Poisson bursty arrival counts per 5 ms bin
        rates = rng.gamma(shape=burst_k, scale=ev_per_bin / burst_k, size=n_bins)
        counts = rng.poisson(rates)
        bin_idx = np.repeat(np.arange(n_bins), counts)
        if len(bin_idx) < 10:
            bin_idx = rng.integers(0, n_bins, size=10)

        te = np.sort((bin_idx + rng.uniform(0.0, 1.0, size=len(bin_idx))) * DT_GT)
        n_ev = len(te)
        xe = np.clip(x0 + vx * te + rng.normal(0.0, psf_sigma, size=n_ev), 0.0, W - 1.0).astype(np.float32)
        ye = np.clip(y0 + vy * te + rng.normal(0.0, psf_sigma, size=n_ev), 0.0, H - 1.0).astype(np.float32)
        pe = (rng.uniform(0.0, 1.0, size=n_ev) < p_on).astype(np.int8)

        t_list.append(te); x_list.append(xe); y_list.append(ye); p_list.append(pe)

    t_all = np.concatenate(t_list)
    order = np.argsort(t_all)
    return (
        t_all[order].astype(np.float64),
        np.concatenate(x_list)[order].astype(np.float32),
        np.concatenate(y_list)[order].astype(np.float32),
        np.concatenate(p_list)[order].astype(np.int8),
        gt_rows,
    )


def main():
    rng = np.random.default_rng(777)
    pool = load_donors()
    os.makedirs(OUT_ROOT, exist_ok=True)
    manifest_rows = []

    for split, count in [("train", 48), ("val", 12)]:
        sdir = os.path.join(OUT_ROOT, split)
        os.makedirs(sdir, exist_ok=True)
        for i in range(count):
            _, t_d, x_d, y_d, p_d, tmax = pool[int(rng.integers(0, len(pool)))]
            t0 = float(rng.uniform(0.0, max(0.1, tmax - DUR_S - 0.1)))
            m = (t_d >= t0) & (t_d < t0 + DUR_S)
            t_bg = t_d[m] - t0
            x_bg, y_bg, p_bg = x_d[m], y_d[m], p_d[m]

            n_targets = int(rng.integers(2, 5))
            pid = f"{split}_{i:03d}_bgtx_{n_targets}obj"
            h5_path = os.path.join(sdir, f"{pid}.h5")
            gt_path = os.path.join(sdir, f"{pid}_gt.csv")

            t, x, y, p, gt_rows = inject_targets(rng, t_bg, x_bg, y_bg, p_bg, n_targets)
            with h5py.File(h5_path, "w") as f:
                f.create_dataset("t", data=t)
                f.create_dataset("x", data=x)
                f.create_dataset("y", data=y)
                f.create_dataset("p", data=p)
            with open(gt_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "id", "x", "y"])
                w.writerows(gt_rows)

            manifest_rows.append({
                "pass_id": pid,
                "split": split,
                "n_targets": n_targets,
                "events_h5": h5_path,
                "ground_truth_csv": gt_path,
            })

    mpath = os.path.join(OUT_ROOT, "manifest.csv")
    with open(mpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pass_id", "split", "n_targets", "events_h5", "ground_truth_csv"])
        w.writeheader()
        w.writerows(manifest_rows)
    print(f"Generated {len(manifest_rows)} ATIS background-transplant passes in {OUT_ROOT}")


if __name__ == "__main__":
    main()
