from pathlib import Path
import numpy as np
import pandas as pd


def load_bidmc_record(bidmc_dir: str, record_id: str):
    """
    Loads a BIDMC record (e.g. '01') returning resp_signal (125 Hz)
    and ground-truth breath peak indices from _Breaths.csv.
    """
    base = Path(bidmc_dir)
    sig_path = base / f"bidmc_{record_id}_Signals.csv"
    breath_path = base / f"bidmc_{record_id}_Breaths.csv"

    sig_df = pd.read_csv(sig_path)
    resp_col = next(
        (c for c in sig_df.columns if "RESP" in c.upper()),
        sig_df.select_dtypes(include=[np.number]).columns[0],
    )
    resp = sig_df[resp_col].to_numpy(dtype=float)

    breath_indices = []
    if breath_path.exists():
        b_df = pd.read_csv(breath_path)
        for col in b_df.columns:
            vals = b_df[col].dropna().to_numpy(dtype=int)
            if len(vals) > 0:
                breath_indices = vals
                break

    return resp, np.asarray(breath_indices, dtype=int)


def load_nist_respiration(csv_path: str, column_hint: str = "resp"):
    """Loads a numeric respiration time-series column from a NIST CSV file."""
    df = pd.read_csv(csv_path)
    col = next(
        (c for c in df.columns if column_hint.lower() in c.lower()),
        df.select_dtypes(include=[np.number]).columns[0],
    )
    return df[col].to_numpy(dtype=float)


def load_custom_session_csv(csv_path: str):
    """
    Loads a session CSV containing respiration and upper-limb motor channels.
    Expected/flexible column names:
      - resp / respiration / chest / airflow
      - motor / arm / angle / acc_z
      - motor_vel / vel / gyro / omega (optional; derived if omitted)
    """
    df = pd.read_csv(csv_path)
    cols_lower = {c.lower(): c for c in df.columns}

    resp_key = next(
        (k for k in cols_lower if any(tok in k for tok in ("resp", "breath", "chest", "flow"))),
        None,
    )
    motor_key = next(
        (k for k in cols_lower if any(tok in k for tok in ("motor", "arm", "angle", "flex", "acc"))),
        None,
    )
    vel_key = next(
        (k for k in cols_lower if any(tok in k for tok in ("vel", "gyro", "omega", "speed"))),
        None,
    )

    if resp_key is None or motor_key is None:
        raise ValueError(
            f"Could not identify respiration and motor columns in {csv_path}. Found: {list(df.columns)}"
        )

    resp = df[cols_lower[resp_key]].to_numpy(dtype=float)
    motor_pos = df[cols_lower[motor_key]].to_numpy(dtype=float)
    if vel_key is not None:
        motor_vel = df[cols_lower[vel_key]].to_numpy(dtype=float)
    else:
        motor_vel = np.gradient(motor_pos)

    return resp, motor_pos, motor_vel


def generate_synthetic_coupled_trial(
    duration_s: float = 60.0,
    fs: float = 125.0,
    resp_freq_hz: float = 0.25,
    motor_freq_hz: float = 0.25,
    seed: int = 42,
):
    """Generates synthetic respiration, upper-limb angle, and angular velocity."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration_s, 1.0 / fs)
    resp_phase_true = 2.0 * np.pi * resp_freq_hz * t
    motor_phase_true = 2.0 * np.pi * motor_freq_hz * t + 0.4

    resp = np.sin(resp_phase_true) + 0.08 * rng.standard_normal(len(t))
    motor_pos = np.sin(motor_phase_true) + 0.05 * rng.standard_normal(len(t))
    motor_vel = 2.0 * np.pi * motor_freq_hz * np.cos(motor_phase_true)
    return t, resp, motor_pos, motor_vel