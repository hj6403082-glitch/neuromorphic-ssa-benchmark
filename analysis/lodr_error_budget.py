import numpy as np
import matplotlib.pyplot as plt

# --- 1. Orbital & Sensor Constants ---
MU_EARTH = 3.986004418e14   # m^3 / s^2 [Standard]
R_EARTH = 6.371e6           # m [Standard]
IFOV_URAD = 31.0            # 6.4"/px [Assumed: wide-FOV SSA optical setup]

# --- 2. Phipps et al. (2012, arXiv:1110.3835) Reference Acquisition & AO Design ---
# Passive twilight/dawn acquisition (~2 hr/day) -> coarse FOV 3 km @ 1000 km -> fine-track circle 100 m @ 1000 km
COARSE_FOV_RAD_URAD = 1500.0   # 3 km diameter @ 1000 km -> +/-1500 urad radius [Phipps 2012]
FINE_HANDOFF_RAD_URAD = 50.0   # 100 m diameter @ 1000 km -> +/-50 urad radius [Phipps 2012]

# 13 m AO mirror -> 0.31 m spot @ 1000 km, E_p = 7.3 kJ.
# NOTE: 0.155 urad Gaussian 1/e^2 radius is an approximation to Phipps' 31 cm spot size
# (diameter in text/Table 1, "radius" in Fig. 5 caption) and index-6 hypergaussian beam.
W_REF_URAD = 0.155          # Gaussian 1/e^2 approximation [Approx. to Phipps 2012]
PHI_TEXT = 53.0             # kJ/m^2 (5 ns pulse on Al, text & Fig. 5) [Phipps 2012]
PHI_TABLE1 = 75.0           # kJ/m^2 (on-target fluence in Table 1) [Phipps 2012]
PHI_TH = 15.0               # kJ/m^2 (plasma ignition cutoff) [Assumed]
CM_ILLUST = 75.0            # uN*s/J illustrative Al coupling [Phipps 2012, range 50-320]
CM_SWEEP = (50.0, 75.0, 150.0, 320.0)
ETA_C = 0.30                # tumbling/shape efficiency [Phipps 2012]
AREAL_MASS = 10.0           # kg/m^2 representative debris [Phipps 2012]
PULSES_PER_PASS = 1000      # pulses/pass (~100-150 m/s re-entry in 1 pass) [Phipps 2012]

# --- 3. Validation-Tuned, Test60-Locked Trackers (benchmark_mot_v2_test60) ---
# (Label, Test60 RMSE_px, Latency LB ms, R@40%, P@40%, Color, Marker)
TRACKERS = [
    ("SNN v2 (test60, 5.5ms)",     6.27,  5.5, 59.8, 67.7, "#00d4ff", "o"),
    ("200 fps v2 (test60, 5.0ms)", 6.69,  5.0, 33.9, 17.4, "#f59e0b", "^"),
    ("60 fps v2 (test60, 16.7ms)", 6.58, 16.7, 54.0, 24.8, "#fb7185", "D"),
    ("30 fps v2 (test60, 33.3ms)", 3.49, 33.3, 29.1, 60.4, "#ef4444", "X"),
]


def leo_zenith_rate(alt_km):
    h = alt_km * 1e3
    v = np.sqrt(MU_EARTH / (R_EARTH + h))
    omega_rad_s = v / h
    return v, omega_rad_s * 1e3, (omega_rad_s * 1e6) / IFOV_URAD


def capture_prob(rmse_px, lag_urad, recall_pct, window_rad_urad, rng, n_mc=50000):
    """P_capture = Recall * P(total_offset < window_rad_urad) under isotropic 2D spatial error + directional lag."""
    sigma_1d = (rmse_px * IFOV_URAD) / np.sqrt(2.0)
    dx = rng.normal(lag_urad, sigma_1d, size=n_mc)
    dy = rng.normal(0.0, sigma_1d, size=n_mc)
    p_in = float(np.mean(np.hypot(dx, dy) <= window_rad_urad))
    return (recall_pct / 100.0) * p_in * 100.0, p_in * 100.0


def delivered_fluence(err_urad, w_urad=W_REF_URAD, phi0=PHI_TEXT):
    return phi0 * np.exp(-2.0 * (err_urad / w_urad) ** 2)


def expected_dv_per_pass_m_s(err_urad, w_urad=W_REF_URAD, phi0=PHI_TEXT, cm=CM_ILLUST):
    phi = delivered_fluence(err_urad, w_urad, phi0)
    dv_pulse_m_s = (ETA_C * (cm * 1e-6) * (phi * 1e3)) / AREAL_MASS
    return np.where(phi >= PHI_TH, dv_pulse_m_s * PULSES_PER_PASS, 0.0)


def print_tables():
    rng = np.random.default_rng(0)
    _, _, px_s_800 = leo_zenith_rate(800)
    rate_800_urad_ms = (px_s_800 * IFOV_URAD) * 1e-3  # 9.32 urad/ms

    print("=== 1. Phipps et al. (2012) Handoff Analysis @ 800 km LEO (31.0 urad/px, Passive Twilight/Dawn Mode) ===")
    print("Coarse FOV = 3 km @ 1000 km (+/-1500 urad) | Fine Handoff Circle = 100 m @ 1000 km (+/-50 urad)")
    print("Variant A: Uncompensated latency LB | Variant B: Kalman prediction (90% latency lag removed)")
    print(f"{'Tracker':<27} | {'R@40':>5} | {'Off(A)':>7} | {'Off(B)':>7} | {'Pcap 3km(A)':>11} | {'Pcap 100m(A)':>12} | {'Pcap 100m(B)':>12}")
    print("-" * 98)
    for name, rmse, lat, r40, _, _, _ in TRACKERS:
        lag_a = rate_800_urad_ms * lat
        lag_b = 0.10 * lag_a
        off_a = np.hypot(rmse * IFOV_URAD, lag_a)
        off_b = np.hypot(rmse * IFOV_URAD, lag_b)
        pc_3k_a, _ = capture_prob(rmse, lag_a, r40, COARSE_FOV_RAD_URAD, rng)
        pc_100_a, _ = capture_prob(rmse, lag_a, r40, FINE_HANDOFF_RAD_URAD, rng)
        pc_100_b, _ = capture_prob(rmse, lag_b, r40, FINE_HANDOFF_RAD_URAD, rng)
        print(
            f"{name:<27} | {r40:4.1f}% | {off_a:5.1f} u | {off_b:5.1f} u | "
            f"{pc_3k_a:10.1f}% | {pc_100_a:11.1f}% | {pc_100_b:11.1f}%"
        )

    print("\nNote: Against 3 km (+/-1500 urad), P_in = 100% for all trackers -> P_capture = Recall.")
    print("      Against 100 m (+/-50 urad), 6.27 px RMSE (~194 urad) misses for ALL trackers even with prediction;")
    print("      closing the 100 m handoff directly requires <= 7.5 urad/px optics or an intermediate tracking stage.")

    r1, r2 = R_EARTH + 800e3, R_EARTH + 200e3
    dv_hohmann = np.sqrt(MU_EARTH / r1) - np.sqrt(MU_EARTH * (2.0 / r1 - 2.0 / (r1 + r2)))
    print(f"\n=== 2. Reference 13 m AO Coupling (Gaussian 1/e^2 approx. w={W_REF_URAD} urad, 1000 pulses/pass) ===")
    print(f"Hohmann 800->200 km = {dv_hohmann:.1f} m/s (Phipps 2012 notes ~100-150 m/s for single-pass re-entry).")
    print(f"{'C_m (uN*s/J)':<14} | {'Phi_0=53 (Text/Fig5) on-axis':>28} | {'Phi_0=75 (Table 1) on-axis':>26}")
    print("-" * 76)
    for cm in CM_SWEEP:
        dv53 = float(expected_dv_per_pass_m_s(0.0, W_REF_URAD, PHI_TEXT, cm))
        dv75 = float(expected_dv_per_pass_m_s(0.0, W_REF_URAD, PHI_TABLE1, cm))
        tag = " (illustrative)" if cm == CM_ILLUST else ""
        print(f"{cm:6.0f}{tag:<8} | {dv53:24.1f} m/s | {dv75:22.1f} m/s")


def make_figure():
    rng = np.random.default_rng(0)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=200)
    plt.rcParams.update({"font.size": 9.2})

    # Panel A: Uncompensated vs. Motion-Predicted Offset against Phipps 3 km & 100 m stages
    alts = np.array([450, 800, 1000])
    for label, rmse_px, lat_ms, r40, p40, col, mk in TRACKERS:
        errs_a = [np.hypot(rmse_px, leo_zenith_rate(a)[2] * (lat_ms * 1e-3)) * IFOV_URAD for a in alts]
        errs_b = [np.hypot(rmse_px, leo_zenith_rate(a)[2] * (0.10 * lat_ms * 1e-3)) * IFOV_URAD for a in alts]
        ax1.plot(alts, errs_a, marker=mk, lw=2.2, ms=6.5, color=col, label=f"{label} (uncomp., R={r40:.0f}%)")
        ax1.plot(alts, errs_b, marker=mk, lw=1.3, ms=4.5, ls="--", color=col, alpha=0.65)

    ax1.axhline(COARSE_FOV_RAD_URAD, color="#22c55e", ls="-.", lw=1.4, label="Phipps coarse FOV (±1500 µrad, 3 km @ 1000 km)")
    ax1.axhline(FINE_HANDOFF_RAD_URAD, color="#f43f5e", ls=":", lw=1.6, label="Phipps fine handoff (±50 µrad, 100 m @ 1000 km)")
    ax1.set_yscale("log")
    ax1.set_ylim(25, 3000)
    ax1.set_xticks(alts)
    ax1.set_xlabel("Circular LEO Altitude (km)")
    ax1.set_ylabel("Pointing Offset (µrad, log) — Solid: Uncomp., Dashed: 90% Pred.")
    ax1.set_title("A. Handoff Offset vs. Phipps 3 km & 100 m Stages (31.0 µrad/px)")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=7.2, loc="center left")

    # Panel B: Reference 13 m AO Loop with C_m (50-320) band and Phi_0 = 53 vs 75 kJ/m^2
    err_u = np.linspace(0.0, 0.22, 300)
    dv53_75 = expected_dv_per_pass_m_s(err_u, W_REF_URAD, PHI_TEXT, 75.0)
    dv75_75 = expected_dv_per_pass_m_s(err_u, W_REF_URAD, PHI_TABLE1, 75.0)
    dv53_lo = expected_dv_per_pass_m_s(err_u, W_REF_URAD, PHI_TEXT, 50.0)
    dv53_hi = expected_dv_per_pass_m_s(err_u, W_REF_URAD, PHI_TEXT, 320.0)

    ax2.fill_between(err_u, dv53_lo, dv53_hi, color="#00d4ff", alpha=0.14, label="C_m ∈ [50, 320] µN·s/J (Φ₀=53 kJ/m²)")
    ax2.plot(err_u, dv53_75, lw=2.4, color="#00d4ff", label="Φ₀ = 53 kJ/m² (Text/Fig. 5), C_m = 75")
    ax2.plot(err_u, dv75_75, lw=2.0, color="#facc15", ls="--", label="Φ₀ = 75 kJ/m² (Table 1), C_m = 75")
    ax2.axvline(W_REF_URAD, color="#a855f7", ls=":", lw=1.6, label=f"Gaussian approx. w={W_REF_URAD} µrad (31 cm spot)")
    ax2.axhspan(100.0, 150.0, color="#ef4444", alpha=0.12, label="100–150 m/s single-pass re-entry band")

    ax2.set_xlabel("Fine-Track Pointing Error θ_err (µrad) [Gaussian 1/e² Approx.]")
    ax2.set_ylabel("Expected Δv per 1000-Pulse Pass (m/s)")
    ax2.set_title("B. 13 m AO Loop: Δv vs. Pointing Error (C_m & Φ₀ Sweeps)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=7.6, loc="upper right")

    plt.tight_layout()
    out_path = "results/lodr_design_curve.png"
    plt.savefig(out_path, dpi=200)
    print(f"\nSaved updated Phipps reference-design figure to {out_path}")


if __name__ == "__main__":
    print_tables()
    make_figure()
