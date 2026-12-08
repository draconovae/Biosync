import argparse
from pathlib import Path
import sys
import time
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biosync_core import CausalAdaptiveTracker, CausalBandpassFilter, CausalPhaseTracker
from data_loaders import load_bidmc_record
from metrics import evaluate_peak_detection


def main():
    parser = argparse.ArgumentParser(description="Ablation check on low-F1 BIDMC records.")
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw" / "bidmc"))
    parser.add_argument("--out-dir", default=str(ROOT / "outputs" / "tables"))
    parser.add_argument("--fs", type=float, default=125.0)
    parser.add_argument("--tol-s", type=float, default=0.35)
    parser.add_argument("--records", nargs="+", default=["05", "14", "27", "33", "44"])
    args = parser.parse_args()

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    configs = [
        ("baseline_0.60s", lambda: CausalPhaseTracker(args.fs, min_half_period_s=0.60)),
        ("hp_1.00s_only", lambda: CausalPhaseTracker(args.fs, min_half_period_s=1.00)),
        (
            "adaptive_hp0.85s_hyst0.20",
            lambda: CausalAdaptiveTracker(
                args.fs,
                min_half_period_s=0.85,
                norm_window_s=15.0,
                min_excursion_frac=0.20,
            ),
        ),
        (
            "adaptive_hp1.00s_hyst0.25",
            lambda: CausalAdaptiveTracker(
                args.fs,
                min_half_period_s=1.00,
                norm_window_s=15.0,
                min_excursion_frac=0.25,
            ),
        ),
    ]

    rows = []
    for rec_id in args.records:
        resp, ref_peaks = load_bidmc_record(args.data_dir, rec_id)
        for cfg_name, make_tracker in configs:
            flt = CausalBandpassFilter(0.10, 0.80, args.fs)
            tracker = make_tracker()

            t0 = time.perf_counter()
            for s in resp:
                tracker.step(flt.step(s))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            us_per_sample = (elapsed_ms * 1000.0) / max(len(resp), 1)

            sc = evaluate_peak_detection(
                tracker.detected_peaks, ref_peaks, fs=args.fs, tol_s=args.tol_s
            )
            rows.append({
                "record_id": rec_id,
                "variant": cfg_name,
                "f1": round(sc["f1"], 4),
                "precision": round(sc["precision"], 4),
                "recall": round(sc["recall"], 4),
                "det_peaks": len(tracker.detected_peaks),
                "ref_peaks": len(ref_peaks),
                "us_per_sample": round(us_per_sample, 2),
            })

    df = pd.DataFrame(rows)
    out_csv = out_path / "bidmc_ablation_low_f1.csv"
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    print("\nMean F1 and step latency by variant:")
    print(df.groupby("variant")[["f1", "us_per_sample"]].mean().round(4))
    print(f"\nSaved ablation table to {out_csv}")


if __name__ == "__main__":
    main()