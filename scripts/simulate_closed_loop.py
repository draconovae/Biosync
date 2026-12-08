import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biosync_core import BioSyncController
from metrics import circular_std


def load_cfg() -> dict:
    cfg_path = ROOT / "config" / "biosync_config.yaml"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def run_condition(mode: str, cfg: dict, duration_s: float = 90.0, seed: int = 42):
    fs = float(cfg.get("sampling_rate_hz", 125.0))
    rng = np.random.default_rng(seed)
    dt = 1.0 / fs
    n_samples = int(duration_s * fs)
    t = np.arange(n_samples) * dt

    omega_r = 2.0 * np.pi * (0.24 + 0.03 * np.sin(2.0 * np.pi * t / 60.0))
    omega_m = 2.0 * np.pi * (0.28 + 0.04 * np.cos(2.0 * np.pi * t / 45.0))

    phi_r_true = np.zeros(n_samples)
    phi_m_true = np.zeros(n_samples)
    delta_phi_log = np.zeros(n_samples)
    plv_log = np.zeros(n_samples)
    cue_log = np.zeros(n_samples, dtype=int)

    ctrl = BioSyncController.from_config(cfg)

    cal_len = int(20.0 * fs)
    resp_cal = np.sin(2.0 * np.pi * 0.25 * t[:cal_len]) + 0.05 * rng.standard_normal(cal_len)
    motor_cal = np.sin(2.0 * np.pi * 0.28 * t[:cal_len]) + 0.05 * rng.standard_normal(cal_len)
    ctrl.calibrate_baseline(resp_cal, motor_cal)

    for i in range(n_samples):
        if i > 0:
            coupling_pull = 0.0
            if mode == "fixed_metronome":
                target_dphi = (2.0 * np.pi * 0.25 * t[i]) - phi_m_true[i - 1]
                coupling_pull = 0.35 * np.sin(target_dphi)
            elif mode == "biosync_closed_loop":
                err = (
                    ctrl.n_ratio * phi_m_true[i - 1]
                    - ctrl.m_ratio * phi_r_true[i - 1]
                    + np.pi
                ) % (2.0 * np.pi) - np.pi
                if abs(err) > ctrl.tol_rad:
                    coupling_pull = -1.6 * np.sin(err)

            phi_r_true[i] = (
                phi_r_true[i - 1] + omega_r[i] * dt + 0.01 * rng.standard_normal()
            ) % (2.0 * np.pi)
            phi_m_true[i] = (
                phi_m_true[i - 1]
                + (omega_m[i] + coupling_pull) * dt
                + 0.015 * rng.standard_normal()
            ) % (2.0 * np.pi)

        resp_sig = np.sin(phi_r_true[i]) + 0.06 * rng.standard_normal()
        motor_sig = np.sin(phi_m_true[i]) + 0.05 * rng.standard_normal()
        motor_vel = omega_m[i] * np.cos(phi_m_true[i])

        res = ctrl.step(resp_sig, motor_sig, motor_vel)
        delta_phi_log[i] = res["delta_phi"]
        plv_log[i] = res["plv"]
        cue_log[i] = int(res["cue_active"])

    eval_slice = slice(cal_len, n_samples)
    return {
        "mode": mode,
        "mean_plv": float(np.mean(plv_log[eval_slice])),
        "final_plv": float(plv_log[-1]),
        "phase_error_circ_std_rad": circular_std(delta_phi_log[eval_slice]),
        "cue_rate_pct": float(100.0 * np.mean(cue_log[eval_slice])),
        "t": t,
        "plv_series": plv_log,
    }


def main():
    parser = argparse.ArgumentParser(description="Simulate BioSync closed-loop coordination.")
    parser.add_argument("--out-tables", default=str(ROOT / "outputs" / "tables"))
    parser.add_argument("--out-figs", default=str(ROOT / "outputs" / "figures"))
    args = parser.parse_args()

    cfg = load_cfg()
    tables_dir = Path(args.out_tables)
    figs_dir = Path(args.out_figs)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    modes = ["unpaced", "fixed_metronome", "biosync_closed_loop"]
    results = {m: run_condition(m, cfg) for m in modes}

    summary_rows = []
    for m in modes:
        r = results[m]
        summary_rows.append({
            "condition": m,
            "mean_plv": round(r["mean_plv"], 4),
            "final_plv": round(r["final_plv"], 4),
            "phase_error_circ_std_rad": round(r["phase_error_circ_std_rad"], 4),
            "cue_rate_pct": round(r["cue_rate_pct"], 2),
        })

    df = pd.DataFrame(summary_rows)
    csv_path = tables_dir / "closed_loop_simulation.csv"
    df.to_csv(csv_path, index=False)
    print(df.to_string(index=False))

    plt.figure(figsize=(8, 4.5))
    for m, label in [
        ("unpaced", "Unpaced Baseline"),
        ("fixed_metronome", "Fixed Metronome"),
        ("biosync_closed_loop", "BioSync Adaptive Closed-Loop"),
    ]:
        plt.plot(results[m]["t"], results[m]["plv_series"], label=label, linewidth=1.8)
    plt.axvline(20.0, linestyle="--", linewidth=1.0, color="gray", label="Calibration End (20s)")
    plt.xlabel("Time (s)")
    plt.ylabel("Phase-Locking Value (PLV)")
    plt.title("Respiratory-Motor PLV Across Control Modes (Simulation)")
    plt.ylim(0.0, 1.05)
    plt.legend(loc="lower right")
    plt.tight_layout()
    fig_path = figs_dir / "biosync_closed_loop.png"
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Saved metrics to {csv_path} and plot to {fig_path}")


if __name__ == "__main__":
    main()