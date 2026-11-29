import os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath("models"))
sys.path.insert(0, os.path.abspath("eval"))

from eval_mot_iss import ORIG_W, ORIG_H, GRID_W, GRID_H, DT_STEP
from eval_mot_synth import eval_pass_metrics
from eval_real_sky import WINDOWS, load_ebssa_window, load_snn


def infer_snn_heatmap_volume(model, data, dev, hot_pixel_hz=30.0):
    dur = data["duration_s"]
    t_ev, x_ev, y_ev, p_ev = data["t_ev"], data["x_ev"], data["y_ev"], data["p_ev"]

    if hot_pixel_hz > 0 and len(t_ev) > 0:
        px_id = y_ev.astype(np.int64) * ORIG_W + x_ev.astype(np.int64)
        counts = np.bincount(px_id, minlength=ORIG_W * ORIG_H)
        keep = counts[px_id] <= (hot_pixel_hz * dur)
        t_ev, x_ev, y_ev, p_ev = t_ev[keep], x_ev[keep], y_ev[keep], p_ev[keep]

    n_steps = int(round(dur / DT_STEP))
    bins = np.zeros((n_steps, 2, GRID_H, GRID_W), dtype=np.float32)
    bi = np.clip((t_ev / DT_STEP).astype(np.int64), 0, n_steps - 1)
    gx_i = np.clip((x_ev * GRID_W / ORIG_W).astype(np.int64), 0, GRID_W - 1)
    gy_i = np.clip((y_ev * GRID_H / ORIG_H).astype(np.int64), 0, GRID_H - 1)
    np.add.at(bins, (bi, p_ev.astype(np.int64), gy_i, gx_i), 1.0)
    inp = torch.from_numpy((bins > 0).astype(np.float32)).to(dev)

    mem1 = model.lif1.init_leaky()
    mem2 = model.lif2.init_leaky()
    mem3 = model.lif3.init_leaky()
    probs = torch.empty((n_steps, GRID_H, GRID_W), dtype=torch.float32, device=dev)
    with torch.inference_mode():
        for step in range(n_steps):
            x_t = inp[step:step + 1]
            spk1, mem1 = model.lif1(model.bn1(model.conv1(x_t)), mem1)
            spk2, mem2 = model.lif2(model.bn2(model.conv2(spk1)), mem2)
            spk3, mem3 = model.lif3(model.bn3(model.conv3(spk2)), mem3)
            probs[step] = torch.sigmoid(model.head(spk3 + 0.25 * mem3)[0, 0])
    return probs


def build_velocity_grid():
    # Tier 1: fine grid for tracked / slow targets (0 to 12 px/s)
    slow = np.arange(-12.0, 12.1, 2.0)
    hyps = [(vx, vy) for vx in slow for vy in slow if np.hypot(vx, vy) <= 12.5]
    # Tier 2: coarse grid for fast crossing targets (16 to 220 px/s)
    fast = np.arange(-216.0, 216.1, 12.0)
    hyps += [(vx, vy) for vx in fast for vy in fast if 14.0 <= np.hypot(vx, vy) <= 220.0]
    return hyps


V_HYPS = build_velocity_grid()


def run_tbd(
    probs_thw: torch.Tensor,
    dur: float,
    bin_k: int = 10,
    win_s: float = 1.0,
    stride_s: float = 0.5,
    z_thresh: float = 6.5,
    max_tracks: int = 4,
    nms_px: float = 25.0,
):
    T, H, W = probs_thw.shape
    n_frames = T // bin_k
    vol = probs_thw[:n_frames * bin_k].reshape(n_frames, bin_k, H, W).mean(dim=1)  # (F, H, W)

    # Subtract per-frame spatial median (preserves tracked stationary targets, removes uniform floor)
    sp_med = vol.flatten(1).median(dim=1).values.view(-1, 1, 1)
    vol_clean = torch.clamp(vol - sp_med, min=0.0)

    dt_f = bin_k * DT_STEP
    f_win = max(4, int(round(win_s / dt_f)))
    f_stride = max(2, int(round(stride_s / dt_f)))
    sx_to_grid = W / ORIG_W
    sy_to_grid = H / ORIG_H

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, H, device=vol.device),
        torch.linspace(-1.0, 1.0, W, device=vol.device),
        indexing="ij",
    )
    base_grid = torch.stack([xx, yy], dim=-1).unsqueeze(0)

    tracklets = []
    starts = list(range(0, max(1, n_frames - f_win + 1), f_stride))
    if starts[-1] + f_win < n_frames:
        starts.append(max(0, n_frames - f_win))

    with torch.inference_mode():
        for s_idx in starts:
            e_idx = min(n_frames, s_idx + f_win)
            sub = vol_clean[s_idx:e_idx].unsqueeze(1)  # (Fw, 1, H, W)
            fw = sub.shape[0]
            ts_sub = (torch.arange(s_idx, e_idx, device=vol.device, dtype=torch.float32) + 0.5) * dt_f
            t_mid = float(0.5 * (ts_sub[0] + ts_sub[-1]))
            dt_rel = ts_sub - t_mid

            win_cands = []
            for vx, vy in V_HYPS:
                dx_norm = (vx * dt_rel * sx_to_grid) * (2.0 / max(1, W - 1))
                dy_norm = (vy * dt_rel * sy_to_grid) * (2.0 / max(1, H - 1))
                shift = torch.stack([dx_norm, dy_norm], dim=-1).view(fw, 1, 1, 2)
                aligned = F.grid_sample(sub, base_grid + shift, mode="bilinear", padding_mode="zeros", align_corners=True)
                acc = aligned.squeeze(1).mean(dim=0)

                mu = float(acc.mean())
                sd = float(acc.std()) + 1e-6
                z_map = (acc - mu) / sd
                peak_z = float(z_map.max())
                if peak_z >= z_thresh:
                    iy, ix = divmod(int(z_map.argmax()), W)
                    y0, y1 = max(0, iy - 1), min(H, iy + 2)
                    x0, x1 = max(0, ix - 1), min(W, ix + 2)
                    patch = acc[y0:y1, x0:x1].cpu().numpy()
                    py, px = np.mgrid[y0:y1, x0:x1]
                    wsum = float(patch.sum()) + 1e-8
                    gx = float((patch * px).sum() / wsum)
                    gy = float((patch * py).sum() / wsum)
                    x_mid = ((gx + 0.5) / W) * ORIG_W
                    y_mid = ((gy + 0.5) / H) * ORIG_H
                    win_cands.append((peak_z, t_mid, s_idx * dt_f, e_idx * dt_f, x_mid, y_mid, vx, vy))

            win_cands.sort(key=lambda c: -c[0])
            kept_w = []
            for c in win_cands:
                if all(np.hypot(c[4] - k[4], c[5] - k[5]) > nms_px for k in kept_w):
                    kept_w.append(c)
                    if len(kept_w) >= 2:
                        break
            tracklets.extend(kept_w)

    # Merge consistent tracklets across sub-windows
    tracklets.sort(key=lambda c: -c[0])
    merged = []
    for c in tracklets:
        z, tm, t0, t1, xm, ym, vx, vy = c
        found = False
        for m in merged:
            # Compare predicted position of m at time tm
            px_m = m["xm"] + m["vx"] * (tm - m["tm"])
            py_m = m["ym"] + m["vy"] * (tm - m["tm"])
            if np.hypot(px_m - xm, py_m - ym) <= nms_px:
                m["t0"] = min(m["t0"], t0)
                m["t1"] = max(m["t1"], t1)
                m["score"] = max(m["score"], z)
                found = True
                break
        if not found:
            merged.append({"score": z, "tm": tm, "t0": t0, "t1": t1, "xm": xm, "ym": ym, "vx": vx, "vy": vy})
            if len(merged) >= max_tracks:
                break

    preds = []
    for m in merged:
        t_out = np.arange(m["t0"], min(dur, m["t1"]), DT_STEP)
        x_tr = m["xm"] + m["vx"] * (t_out - m["tm"])
        y_tr = m["ym"] + m["vy"] * (t_out - m["tm"])
        in_b = (x_tr >= 0) & (x_tr < ORIG_W) & (y_tr >= 0) & (y_tr < ORIG_H)
        if in_b.sum() >= 10:
            preds.append({"t": t_out[in_b], "x": x_tr[in_b], "y": y_tr[in_b], "score": m["score"]})
    return preds


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_snn("checkpoints/snn_mot_best.pt", dev)
    datasets = [(w, load_ebssa_window(w[0], w[1], w[2], min_gt_pts=5)) for w in WINDOWS]

    for z_thr in [6.5, 8.0, 10.0]:
        h_tp = h_gt = h_pred = 0
        print(f"\n=== SNN v2 + Sliding 1.0s Two-Tier TBD (z_thresh={z_thr}) ===")
        for (rec, off, dur, role), d in datasets:
            vol = infer_snn_heatmap_volume(model, d, dev, hot_pixel_hz=30.0)
            preds = run_tbd(vol, dur, z_thresh=z_thr)
            m = eval_pass_metrics(preds, d["gt_tracks"], radii=(40.0,))
            tp, ngt, npred, rmse = m["radii"][40.0]["tp"], m["n_gt"], m["n_pred"], m["radii"][40.0]["rmse"]
            if rec != "ISS_2_td":
                h_tp += tp; h_gt += ngt; h_pred += npred
            print(f"  {rec:28s} ({off:4.1f}s) | {tp}/{ngt} | Pred: {npred:2d} | RMSE: {rmse:5.2f}px")
        print(f"  >> 4-Window Holdout Total: {h_tp}/{h_gt} (Total Preds: {h_pred})")


if __name__ == "__main__":
    main()
