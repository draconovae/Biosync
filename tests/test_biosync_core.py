import numpy as np
from src.biosync_core import CausalBandpassFilter, CausalPhaseTracker, BioSyncController
from src.data_loaders import generate_synthetic_coupled_trial


def test_causal_filter_and_phase_bounds():
    fs = 125.0
    _, resp, _, _ = generate_synthetic_coupled_trial(duration_s=15.0, fs=fs, resp_freq_hz=0.25)
    flt = CausalBandpassFilter(0.10, 0.80, fs)
    tracker = CausalPhaseTracker(fs, min_half_period_s=0.60)

    phases = np.array([tracker.step(flt.step(val)) for val in resp])
    assert len(phases) == len(resp)
    assert np.all(phases >= 0.0)
    assert np.all(phases < 2.0 * np.pi)
    assert len(tracker.detected_peaks) >= 2


def test_controller_calibration_and_step():
    fs = 125.0
    _, r_cal, m_cal, _ = generate_synthetic_coupled_trial(
        duration_s=30.0, fs=fs, resp_freq_hz=0.25, motor_freq_hz=0.25, seed=10
    )
    ctrl = BioSyncController(fs=fs)
    ctrl.calibrate_baseline(r_cal, m_cal)

    assert ctrl.ratio == "1:1"
    assert 0.20 <= ctrl.tol_rad <= 0.45

    _, r_run, m_run, v_run = generate_synthetic_coupled_trial(
        duration_s=10.0, fs=fs, resp_freq_hz=0.25, motor_freq_hz=0.25, seed=20
    )
    out = ctrl.step(r_run[0], m_run[0], v_run[0])
    assert set(out.keys()) == {
        "phi_r",
        "phi_m",
        "delta_phi",
        "plv",
        "cue_active",
        "tau_shift_s",
        "ratio",
    }
    assert -np.pi <= out["delta_phi"] < np.pi
    assert 0.0 <= out["plv"] <= 1.0