import argparse
from pathlib import Path
import sys
import time
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biosync_core import CausalBandpassFilter, CausalPhaseTracker
from data_loaders import load_bidmc_record
from metrics import evaluate_peak_detection


def main():
    parser = argparse.ArgumentParser(description="Verify BioSync causal phase tracker on BIDMC.")
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw" / "bidmc"))
    parser.add_argument("--out-dir", default=str(ROOT / "outputs" / "tables"))
    parser.add_argument("--fs", type=float, default=125.0)
    args = parser.parse_args()

    bidmc_path = Path(args.data_dir)
    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    signal_files = sorted(bidmc_path.glob("bidmc_*_Signals.csv"))
    if not signal_files:
        print(f"No bidmc_*_Signals.csv found in {bidmc_path}. Place BIDMC CSVs there first.")
        return

    rows = []
    for sig_file in signal_files:
        rec_id = sig_file.name.split("_")[1]
        resp, ref_peaks = load_bidmc_record(str(bidmc_path), rec_id)

        flt = CausalBandpassFilter(0.10, 0.80, args.fs)
        tracker = CausalPhaseTracker(args.fs, min_half_period_s=0.60)

        t0 = time.perf_counter()
        for sample in resp:
            tracker.step(flt.step(sample))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_sample_us = (elapsed_ms * 1000.0) / max(len(resp), 1)

        scores = evaluate_peak_detection(tracker.detected_peaks, ref_peaks, fs=args.fs)
        rows.append({
            "record_id": rec_id,
            "samples": len(resp),
            "f1": round(scores["f1"], 4),
            "precision": round(scores["precision"], 4),
            "recall": round(scores["recall"], 4),
            "total_ms": round(elapsed_ms, 2),
            "us_per_sample": round(per_sample_us, 2),
        })

    df = pd.DataFrame(rows)
    csv_out = out_path / "bidmc_phase_verification.csv"
    df.to_csv(csv_out, index=False)
    print(df.to_string(index=False))
    print(f"\nMean F1: {df['f1'].mean():.4f} | Mean step latency: {df['us_per_sample'].mean():.2f} us/sample")
    print(f"Saved table to {csv_out}")


if __name__ == "__main__":
    main()