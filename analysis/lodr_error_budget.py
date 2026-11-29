import math
import numpy as np

# Sensor & nominal LEO debris geometry
ORIG_W, ORIG_H = 304, 240
RANGE_KM = 800.0          # Slant range to LEO debris (km)
HANDOFF_GATE_M = 100.0    # Required 1-sigma handoff gate at 800 km (m)
V_GRID_STEP_SLOW = 2.0    # px/s (TBD tier-1 velocity quantization)
V_GRID_STEP_FAST = 12.0   # px/s (TBD tier-2 velocity quantization)


def print_budget(label: str, fov_deg: float, pos_rmse_px: float, v_err_px_s: float, dt_handoff_s: float):
    ifov_rad = math.radians(fov_deg) / ORIG_W
    m_per_px = RANGE_KM * 1000.0 * ifov_rad
    extrap_px = v_err_px_s * dt_handoff_s
    total_px = math.hypot(pos_rmse_px, extrap_px)
    total_m = total_px * m_per_px
    status = "PASS" if total_m <= HANDOFF_GATE_M else "FAIL"
    print(
        f"  {label:<38} | FOV={fov_deg:4.1f}° ({m_per_px:5.1f} m/px) | "
        f"pos={pos_rmse_px:4.2f}px + v*dt={extrap_px:4.2f}px -> {total_px:4.2f}px ({total_m:6.1f} m) [{status}]"
    )


def main():
    print("=== LODR Handoff Error Budget at 800 km Slant Range (Target <= 100 m) ===")
    print("Note: Sliding 1.0 s TBD trades 5.5 ms low-latency streaming for clutter suppression")
    print("during acquisition; handoff uses TBD state (x(T), v) extrapolated over dt_handoff.\n")

    # Assume 1-sigma velocity error ~ grid_step / sqrt(12) + finite-window noise (~1.5 px/s slow, ~4.0 px/s fast)
    # and 0.15 s downstream gimbal/acquisition handoff delay after window end T.
    dt_h = 0.15
    print("--- Wide-field ATIS acquisition optics (FOV = 1.5 deg, ~68.9 m/px) ---")
    print_budget("SNN v2 + KF (test60, 5.5ms)",          1.5, 5.92, 0.0, 0.0055)
    print_budget("SNN v2 + TBD (test60, 1.0s win, slow)",1.5, 5.75, 1.5, dt_h)
    print_budget("SNN v2 + TBD (blind ATIS, 1.0s win)",  1.5, 5.93, 4.0, dt_h)

    print("\n--- Narrow-field handoff optics (FOV = 0.4 deg, ~18.4 m/px) ---")
    print_budget("SNN v2 + TBD (test60, 1.0s win, slow)",0.4, 5.75, 1.5, dt_h)
    print_budget("SNN v2 + TBD (blind ATIS, 1.0s win)",  0.4, 5.93, 4.0, dt_h)

    print("\n--- Fine-tracking handoff optics (FOV = 0.3 deg, ~13.8 m/px) [SCALING ASSUMPTION: assumes ~6 px error carries over; angular speed in px/s, PSF, and per-pixel SNR are not re-simulated at 0.3 deg] ---")
    print_budget("SNN v2 + TBD (test60, 1.0s win, slow)",0.3, 5.75, 1.5, dt_h)
    print_budget("SNN v2 + TBD (blind ATIS, 1.0s win)",  0.3, 5.93, 4.0, dt_h)


if __name__ == "__main__":
    main()
