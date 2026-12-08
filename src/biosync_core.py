from collections import deque
import numpy as np
from scipy.signal import butter, lfilter, lfilter_zi


class CausalBandpassFilter:
    """Real-time sample-by-sample Butterworth bandpass filter."""

    def __init__(self, lowcut: float, highcut: float, fs: float, order: int = 2):
        nyq = 0.5 * fs
        self.b, self.a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
        self.zi = lfilter_zi(self.b, self.a)
        self.initialized = False

    def step(self, x: float) -> float:
        if not self.initialized:
            self.zi = self.zi * float(x)
            self.initialized = True
        y, self.zi = lfilter(self.b, self.a, [float(x)], zi=self.zi)
        return float(y[0])


class CausalPhaseTracker:
    """
    Strictly causal instantaneous phase estimator in [0, 2*pi)
    using online extrema detection and EWMA half-period prediction.
    """

    def __init__(self, fs: float, min_half_period_s: float = 0.4, alpha: float = 0.25):
        self.fs = fs
        self.min_samples = max(1, int(min_half_period_s * fs))
        self.alpha = alpha

        self.prev_x = None
        self.prev_slope = 0.0
        self.last_extrema_idx = 0
        self.state = "rising"  # 'rising' -> [0, pi), 'falling' -> [pi, 2*pi)

        self.est_rise_samples = float(1.5 * fs)
        self.est_fall_samples = float(2.0 * fs)
        self.sample_idx = 0
        self.detected_peaks = []
        self.detected_troughs = []

    def step(self, x: float) -> float:
        val = float(x)
        if self.prev_x is None:
            self.prev_x = val
            self.sample_idx += 1
            return 0.0

        slope = val - self.prev_x
        elapsed = self.sample_idx - self.last_extrema_idx

        if self.prev_slope > 0.0 and slope <= 0.0 and elapsed >= self.min_samples:
            if self.state == "rising":
                self.est_rise_samples = (
                    (1.0 - self.alpha) * self.est_rise_samples + self.alpha * elapsed
                )
            self.state = "falling"
            self.last_extrema_idx = self.sample_idx
            self.detected_peaks.append(self.sample_idx)
            elapsed = 0

        elif self.prev_slope < 0.0 and slope >= 0.0 and elapsed >= self.min_samples:
            if self.state == "falling":
                self.est_fall_samples = (
                    (1.0 - self.alpha) * self.est_fall_samples + self.alpha * elapsed
                )
            self.state = "rising"
            self.last_extrema_idx = self.sample_idx
            self.detected_troughs.append(self.sample_idx)
            elapsed = 0

        self.prev_x = val
        self.prev_slope = slope
        self.sample_idx += 1

        if self.state == "rising":
            frac = min(elapsed / max(self.est_rise_samples, 1.0), 1.0 - 1e-9)
            return float(np.pi * frac)

        frac = min(elapsed / max(self.est_fall_samples, 1.0), 1.0 - 1e-9)
        return float(np.pi + np.pi * frac)


class CausalAdaptiveTracker(CausalPhaseTracker):
    """
    Causal phase tracker with O(1) sliding-window amplitude scaling,
    excursion hysteresis, and candidate-extrema timestamp recording.
    """

    def __init__(
        self,
        fs: float,
        min_half_period_s: float = 0.85,
        alpha: float = 0.25,
        norm_window_s: float = 15.0,
        min_excursion_frac: float = 0.20,
    ):
        super().__init__(fs=fs, min_half_period_s=min_half_period_s, alpha=alpha)
        self.norm_window = max(10, int(norm_window_s * fs))
        self.min_excursion_frac = min_excursion_frac

        self.hist = deque(maxlen=self.norm_window)
        self.last_extrema_val = None

        self.peak_candidate_idx = 0
        self.peak_candidate_val = -np.inf
        self.trough_candidate_idx = 0
        self.trough_candidate_val = np.inf

    def step(self, x: float) -> float:
        val = float(x)
        self.hist.append(val)
        span = max(np.ptp(self.hist), 1e-6) if len(self.hist) >= 5 else 1.0
        norm_val = val / span

        if self.prev_x is None:
            self.prev_x = norm_val
            self.last_extrema_val = norm_val
            self.peak_candidate_idx = self.sample_idx
            self.peak_candidate_val = norm_val
            self.trough_candidate_idx = self.sample_idx
            self.trough_candidate_val = norm_val
            self.sample_idx += 1
            return 0.0

        slope = norm_val - self.prev_x
        elapsed = self.sample_idx - self.last_extrema_idx

        if self.state == "rising":
            if norm_val >= self.peak_candidate_val:
                self.peak_candidate_val = norm_val
                self.peak_candidate_idx = self.sample_idx

            excursion = self.peak_candidate_val - (
                self.last_extrema_val if self.last_extrema_val is not None else norm_val
            )
            if (
                self.prev_slope > 0.0
                and slope <= 0.0
                and elapsed >= self.min_samples
                and excursion >= self.min_excursion_frac
            ):
                peak_idx = int(self.peak_candidate_idx)
                rise_len = max(1, peak_idx - self.last_extrema_idx)
                self.est_rise_samples = (
                    (1.0 - self.alpha) * self.est_rise_samples + self.alpha * rise_len
                )
                self.state = "falling"
                self.last_extrema_idx = peak_idx
                self.last_extrema_val = self.peak_candidate_val
                self.detected_peaks.append(peak_idx)
                self.trough_candidate_idx = self.sample_idx
                self.trough_candidate_val = norm_val
                elapsed = max(0, self.sample_idx - self.last_extrema_idx)

        else:
            if norm_val <= self.trough_candidate_val:
                self.trough_candidate_val = norm_val
                self.trough_candidate_idx = self.sample_idx

            excursion = (
                self.last_extrema_val if self.last_extrema_val is not None else norm_val
            ) - self.trough_candidate_val
            if (
                self.prev_slope < 0.0
                and slope >= 0.0
                and elapsed >= self.min_samples
                and excursion >= self.min_excursion_frac
            ):
                trough_idx = int(self.trough_candidate_idx)
                fall_len = max(1, trough_idx - self.last_extrema_idx)
                self.est_fall_samples = (
                    (1.0 - self.alpha) * self.est_fall_samples + self.alpha * fall_len
                )
                self.state = "rising"
                self.last_extrema_idx = trough_idx
                self.last_extrema_val = self.trough_candidate_val
                self.detected_troughs.append(trough_idx)
                self.peak_candidate_idx = self.sample_idx
                self.peak_candidate_val = norm_val
                elapsed = max(0, self.sample_idx - self.last_extrema_idx)

        self.prev_x = norm_val
        self.prev_slope = slope
        self.sample_idx += 1

        if self.state == "rising":
            frac = min(elapsed / max(self.est_rise_samples, 1.0), 1.0 - 1e-9)
            return float(np.pi * frac)

        frac = min(elapsed / max(self.est_fall_samples, 1.0), 1.0 - 1e-9)
        return float(np.pi + np.pi * frac)


class BioSyncController:
    """Personalized movement-contingent closed-loop biofeedback engine."""

    def __init__(
        self,
        fs: float = 125.0,
        window_sec: float = 10.0,
        kp: float = 0.08,
        kd: float = 0.015,
        vel_threshold: float = 0.15,
        base_tol_rad: float = 0.35,
        max_tau_shift_s: float = 0.35,
        ratio_candidates=None,
        resp_band=(0.10, 0.80),
        motor_band=(0.20, 3.00),
        filter_order: int = 2,
        resp_min_hp_s: float = 0.60,
        motor_min_hp_s: float = 0.35,
        ewma_alpha: float = 0.25,
        use_adaptive_tracker: bool = False,
        norm_window_s: float = 15.0,
        min_excursion_frac: float = 0.20,
    ):
        self.fs = fs
        self.resp_filter = CausalBandpassFilter(resp_band[0], resp_band[1], fs, order=filter_order)
        self.motor_filter = CausalBandpassFilter(motor_band[0], motor_band[1], fs, order=filter_order)

        if use_adaptive_tracker:
            self.resp_tracker = CausalAdaptiveTracker(
                fs,
                min_half_period_s=resp_min_hp_s,
                alpha=ewma_alpha,
                norm_window_s=norm_window_s,
                min_excursion_frac=min_excursion_frac,
            )
            self.motor_tracker = CausalAdaptiveTracker(
                fs,
                min_half_period_s=motor_min_hp_s,
                alpha=ewma_alpha,
                norm_window_s=norm_window_s,
                min_excursion_frac=min_excursion_frac,
            )
        else:
            self.resp_tracker = CausalPhaseTracker(fs, min_half_period_s=resp_min_hp_s, alpha=ewma_alpha)
            self.motor_tracker = CausalPhaseTracker(fs, min_half_period_s=motor_min_hp_s, alpha=ewma_alpha)

        self.n_ratio = 1
        self.m_ratio = 1
        self.kp = kp
        self.kd = kd
        self.vel_threshold = vel_threshold
        self.tol_rad = base_tol_rad
        self.max_tau_shift_s = max_tau_shift_s
        self.ratio_candidates = [
            tuple(r) for r in (ratio_candidates or [(1, 1), (1, 2), (2, 1), (1, 3)])
        ]

        win_len = max(10, int(window_sec * fs))
        self.phase_err_buf = deque(maxlen=win_len)
        self.prev_phase_err = 0.0

    @classmethod
    def from_config(cls, cfg: dict) -> "BioSyncController":
        fs = float(cfg.get("sampling_rate_hz", 125.0))
        flt = cfg.get("filters", {})
        pt = cfg.get("phase_tracker", {})
        ctrl = cfg.get("controller", {})
        return cls(
            fs=fs,
            window_sec=float(ctrl.get("window_sec", 10.0)),
            kp=float(ctrl.get("kp", 0.08)),
            kd=float(ctrl.get("kd", 0.015)),
            vel_threshold=float(ctrl.get("vel_threshold", 0.15)),
            base_tol_rad=float(ctrl.get("base_tol_rad", 0.35)),
            max_tau_shift_s=float(ctrl.get("max_tau_shift_s", 0.35)),
            ratio_candidates=ctrl.get("ratio_candidates", [(1, 1), (1, 2), (2, 1), (1, 3)]),
            resp_band=(
                float(flt.get("resp_lowcut_hz", 0.10)),
                float(flt.get("resp_highcut_hz", 0.80)),
            ),
            motor_band=(
                float(flt.get("motor_lowcut_hz", 0.20)),
                float(flt.get("motor_highcut_hz", 3.00)),
            ),
            filter_order=int(flt.get("order", 2)),
            resp_min_hp_s=float(pt.get("resp_min_half_period_s", 0.60)),
            motor_min_hp_s=float(pt.get("motor_min_half_period_s", 0.35)),
            ewma_alpha=float(pt.get("ewma_alpha", 0.25)),
            use_adaptive_tracker=bool(pt.get("use_adaptive_tracker", False)),
            norm_window_s=float(pt.get("norm_window_s", 15.0)),
            min_excursion_frac=float(pt.get("min_excursion_frac", 0.20)),
        )

    @property
    def ratio(self) -> str:
        return f"{self.n_ratio}:{self.m_ratio}"

    def calibrate_baseline(self, resp_cal: np.ndarray, motor_cal: np.ndarray):
        for r, m in zip(resp_cal, motor_cal):
            self.resp_tracker.step(self.resp_filter.step(float(r)))
            self.motor_tracker.step(self.motor_filter.step(float(m)))

        t_resp = (
            self.resp_tracker.est_rise_samples + self.resp_tracker.est_fall_samples
        ) / self.fs
        t_motor = (
            self.motor_tracker.est_rise_samples + self.motor_tracker.est_fall_samples
        ) / self.fs

        ratio = t_resp / max(t_motor, 0.1)
        self.n_ratio, self.m_ratio = min(
            self.ratio_candidates,
            key=lambda nm: abs(ratio - (nm[0] / nm[1])),
        )

        baseline_plv = self.compute_plv()
        self.tol_rad = float(np.clip(0.45 * (1.0 - 0.4 * baseline_plv), 0.20, 0.45))

    def compute_plv(self) -> float:
        if len(self.phase_err_buf) < 10:
            return 0.0
        complex_vec = np.exp(1j * np.array(self.phase_err_buf))
        return float(np.abs(np.mean(complex_vec)))

    def step(self, resp_raw: float, motor_raw: float, motor_vel: float) -> dict:
        r_filt = self.resp_filter.step(resp_raw)
        m_filt = self.motor_filter.step(motor_raw)

        phi_r = self.resp_tracker.step(r_filt)
        phi_m = self.motor_tracker.step(m_filt)

        raw_err = (self.n_ratio * phi_m) - (self.m_ratio * phi_r)
        delta_phi = float((raw_err + np.pi) % (2.0 * np.pi) - np.pi)
        d_delta_phi = (delta_phi - self.prev_phase_err) * self.fs
        self.prev_phase_err = delta_phi

        self.phase_err_buf.append(delta_phi)
        plv = self.compute_plv()

        movement_active = abs(float(motor_vel)) > self.vel_threshold
        error_exceeded = abs(delta_phi) > self.tol_rad
        cue_active = bool(movement_active and error_exceeded)

        tau_shift_s = 0.0
        if cue_active:
            raw_shift = -(self.kp * delta_phi + self.kd * d_delta_phi)
            tau_shift_s = float(
                np.clip(raw_shift, -self.max_tau_shift_s, self.max_tau_shift_s)
            )

        return {
            "phi_r": phi_r,
            "phi_m": phi_m,
            "delta_phi": delta_phi,
            "plv": plv,
            "cue_active": cue_active,
            "tau_shift_s": tau_shift_s,
            "ratio": self.ratio,
        }